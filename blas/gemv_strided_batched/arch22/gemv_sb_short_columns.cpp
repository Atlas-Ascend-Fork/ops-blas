/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "kernel_operator.h"
#include "gemv_sb_device.h"
#include "gemv_strided_batched_kernel.h"
using namespace AscendC;

namespace {
template <class O>
static __aicore__ inline void ScatterShortColumns(
    GlobalTensor<O>& yg, unsigned count, LocalTensor<std::conditional_t<sizeof(O) == 2, half, float>>& out,
    LocalTensor<int32_t> map, LocalTensor<O>& previous, LocalTensor<O>& update, unsigned length, uint64_t dst)
{
    using YBits = std::conditional_t<sizeof(O) == 2, half, float>;
    DataCopyExtParams cp{1, uint32_t(length * sizeof(O)), 0, 0, 0};
    DataCopyPadExtParams<O> pp{false, 0, 0, O(0)};
    DataCopyPad(previous, yg[dst], cp, pp);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID3);
    ArithProgression(map, 0, 1, length);
    PipeBarrier<PIPE_V>();
    ShiftRight(map, map, 1, length);
    PipeBarrier<PIPE_V>();
    Muls(map, map, -int32_t(sizeof(O)), length);
    PipeBarrier<PIPE_V>();
    Adds(map, map, int32_t((count - 1) * sizeof(O)), length);
    PipeBarrier<PIPE_V>();
    Gather(update.template ReinterpretCast<YBits>(), out, map.template ReinterpretCast<uint32_t>(), 0, length);
    PipeBarrier<PIPE_V>();
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID3);
    uint64_t mask[2] = {0x5555555555555555ULL, sizeof(O) == 2 ? 0x5555555555555555ULL : 0};
    if constexpr (sizeof(O) == 2)
        Or(previous.template ReinterpretCast<uint16_t>(), update.template ReinterpretCast<uint16_t>(),
           update.template ReinterpretCast<uint16_t>(), mask, 1, BinaryRepeatParams{1, 1, 1, 8, 8, 8});
    else
        Adds(
            previous.template ReinterpretCast<float>(), update.template ReinterpretCast<float>(), 0.f, mask,
            (length + 63) / 64, UnaryRepeatParams{1, 1, 8, 8});
    SetFlag<HardEvent::V_MTE3>(EVENT_ID3);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID3);
    DataCopyPad(yg[dst], previous, cp);
    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID3);
    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID3);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID3);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID3);
}

template <class O>
static __aicore__ inline void StoreShortColumnsOutput(
    GlobalTensor<O>& yg, LocalTensor<std::conditional_t<sizeof(O) == 2, half, float>>& expanded, unsigned dy,
    unsigned count, LocalTensor<std::conditional_t<sizeof(O) == 2, half, float>>& out, uint64_t dst)
{
    if (dy == 1) {
        SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
        DataCopyPad(
            yg[dst], out.template ReinterpretCast<O>(), DataCopyExtParams{1, uint32_t(count * sizeof(O)), 0, 0, 0});
    } else {
        Brcb(expanded, out, (count + 7) / 8, BrcbRepeatParams{1, 8});
        SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
        DataCopyPad(
            yg[dst], expanded.template ReinterpretCast<O>(),
            DataCopyExtParams{uint16_t(count), sizeof(O), 0, uint32_t((dy - 1) * sizeof(O)), 0});
    }
    SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
    SetFlag<HardEvent::V_MTE2>(EVENT_ID2);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
}

template <class I, unsigned k>
static __aicore__ inline void AccumulateShortColumnsLanes(
    LocalTensor<I>& rawX, LocalTensor<I>& xx, LocalTensor<float>& coef, LocalTensor<int32_t>& idx)
{
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    PipeBarrier<PIPE_V>();
    if constexpr (sizeof(I) == 4) {
        Gather(coef, rawX.template ReinterpretCast<float>(), idx.template ReinterpretCast<uint32_t>(), 0, k);
    } else {
        Gather(
            xx.template ReinterpretCast<half>(), rawX.template ReinterpretCast<half>(),
            idx.template ReinterpretCast<uint32_t>(), 0, k);
        PipeBarrier<PIPE_V>();
        Cast(coef, xx, RoundMode::CAST_NONE, k);
    }
    PipeBarrier<PIPE_V>();
}

template <class I, class O, unsigned k>
struct ShortColumnsBuffers {
    static constexpr unsigned align = 32 / sizeof(I);
    static constexpr unsigned span = (k + align - 1) / align * align;
    static constexpr unsigned rows = 64;
    LocalTensor<I> ma{TPosition::VECCALC, 0, rows * span};
    LocalTensor<I> rawX{TPosition::VECCALC, 16384, 8192 / sizeof(I)};
    LocalTensor<I> xx{TPosition::VECCALC, 24576, 64};
    LocalTensor<float> mat{TPosition::VECCALC, 25600, rows * span};
    LocalTensor<float> coef{TPosition::VECCALC, 42240, rows * span};
    LocalTensor<float> tmp{TPosition::VECCALC, 58880, 256};
    LocalTensor<float> sum{TPosition::VECCALC, 59904, 64};
    LocalTensor<int32_t> idx{TPosition::VECCALC, 60160, 64};
    LocalTensor<O> cast{TPosition::VECCALC, 60416, 64};
    LocalTensor<O> reverse{TPosition::VECCALC, 60672, 64};
};

template <class I, class O, unsigned k>
static __aicore__ inline void BuildShortColumnsOffsets(
    const GemvStridedBatchedTilingData& t, GlobalTensor<I>& xg, ShortColumnsBuffers<I, O, k>& buffers, unsigned dx,
    unsigned b)
{
    const unsigned spanX = (k - 1) * dx + 1;
    const bool pack = spanX * sizeof(I) > 8192;
    DataCopyPadExtParams<I> pad{false, 0, 0, I(0)};
    if (pack)
        DataCopyPad(
            buffers.rawX, xg[uint64_t(b) * t.stridex],
            DataCopyExtParams{k, sizeof(I), uint32_t((dx - 1) * sizeof(I)), 0, 0}, pad);
    else
        DataCopyPad(
            buffers.rawX, xg[uint64_t(b) * t.stridex], DataCopyExtParams{1, uint32_t(spanX * sizeof(I)), 0, 0, 0}, pad);
    const int step = pack ? 32 : int(dx * sizeof(I));
    ArithProgression(buffers.idx, t.incx < 0 ? int(k - 1) * step : 0, t.incx < 0 ? -step : step, k);
}

template <class I, class O, unsigned k>
__aicore__ inline void WriteShortColumnTile(const GemvStridedBatchedTilingData& t, GlobalTensor<O>& yg,
    ShortColumnsBuffers<I, O, k>& buffers, unsigned b, unsigned col, unsigned count)
{
    constexpr unsigned rows = 64;
    using YBits = std::conditional_t<sizeof(O) == 2, half, float>;
    LocalTensor<YBits> expanded(TPosition::VECCALC, 60928, 1024);
    const unsigned dy = t.incy < 0 ? -t.incy : t.incy;
    auto out = buffers.sum.template ReinterpretCast<YBits>();
    if constexpr (sizeof(O) == 2) {
        Cast(buffers.cast, buffers.sum, RoundMode::CAST_RINT, count);
        PipeBarrier<PIPE_V>();
        out = buffers.cast.template ReinterpretCast<YBits>();
    }
    if (dy == 2 && t.incy < 0) {
        constexpr unsigned ioWidth = 2 * rows;
        LocalTensor<int32_t> map(TPosition::VECCALC, 65024, ioWidth);
        LocalTensor<O> previous(TPosition::VECCALC, 65536, ioWidth);
        LocalTensor<O> update(TPosition::VECCALC, 66048, ioWidth);
        const unsigned length = (count - 1) * 2 + 1;
        const uint64_t dst = uint64_t(b) * t.stridey + uint64_t(t.n - col - count) * 2;
        ScatterShortColumns<O>(yg, count, out, map, previous, update, length, dst);
        return;
    }
    if (t.incy < 0) {
        ArithProgression(buffers.idx, int32_t((count - 1) * sizeof(O)), -int32_t(sizeof(O)), count);
        PipeBarrier<PIPE_V>();
        Gather(
            buffers.reverse.template ReinterpretCast<YBits>(), out,
            buffers.idx.template ReinterpretCast<uint32_t>(), 0, count);
        PipeBarrier<PIPE_V>();
        out = buffers.reverse.template ReinterpretCast<YBits>();
    }
    const uint64_t dst = uint64_t(b) * t.stridey + uint64_t(t.incy < 0 ? t.n - col - count : col) * dy;
    StoreShortColumnsOutput<O>(yg, expanded, dy, count, out, dst);
}

template <class I, class O, unsigned k>
__aicore__ inline void LoadShortColumnWeights(const GemvStridedBatchedTilingData& t, GlobalTensor<I>& xg,
    ShortColumnsBuffers<I, O, k>& buffers, unsigned dx, unsigned b)
{
    constexpr unsigned align = 32 / sizeof(I);
    constexpr unsigned span = (k + align - 1) / align * align;
    constexpr unsigned rows = 64;
    BuildShortColumnsOffsets<I, O, k>(t, xg, buffers, dx, b);
    Duplicate(buffers.coef, 0.f, span);
    AccumulateShortColumnsLanes<I, k>(buffers.rawX, buffers.xx, buffers.coef, buffers.idx);
    if constexpr (k != 33) {
        for (unsigned repeat = 1; repeat < rows; repeat *= 2) {
            DataCopy(buffers.coef[repeat * span], buffers.coef, repeat * span);
            PipeBarrier<PIPE_V>();
        }
    }
}

template <class I, class O, unsigned k>
__aicore__ inline void ShortColumns(GM_ADDR a, GM_ADDR x, GM_ADDR y, const GemvStridedBatchedTilingData& t)
{
    constexpr unsigned align = 32 / sizeof(I);
    constexpr unsigned span = (k + align - 1) / align * align;
    constexpr unsigned rows = 64;
    TPipe pipe;
    auto ag = gemv_sb::BindGlobalTensor<I>(a);
    auto xg = gemv_sb::BindGlobalTensor<I>(x);
    auto yg = gemv_sb::BindGlobalTensor<O>(y);
    ShortColumnsBuffers<I, O, k> buffers;
    const unsigned dx = t.incx < 0 ? -t.incx : t.incx;
    const unsigned tiles = (t.n + rows - 1) / rows;
    int resident = -1;
    for (unsigned job = GetBlockIdx(); job < tiles * t.batchCount; job += GetBlockNum()) {
        const unsigned b = job / tiles;
        const unsigned col = (job % tiles) * rows;
        const unsigned count = t.n - col < rows ? t.n - col : rows;
        if (int(b) != resident) {
            LoadShortColumnWeights(t, xg, buffers, dx, b);
            resident = b;
        }
        // Clear padding on the final half tile before full-vector reduction.
        DataCopyPad(
            buffers.ma, ag[uint64_t(b) * t.strideA + uint64_t(col) * t.lda],
            DataCopyExtParams{uint16_t(count), uint32_t(k * sizeof(I)), uint32_t((t.lda - k) * sizeof(I)), 0, 0},
            DataCopyPadExtParams<I>{true, 0, span - k, I(0)});
        SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
        if constexpr (sizeof(I) == 4)
            buffers.mat = buffers.ma.template ReinterpretCast<float>();
        else
            Cast(buffers.mat, buffers.ma, RoundMode::CAST_NONE, span * count);
        PipeBarrier<PIPE_V>();
        if constexpr (k == 33)
            Mul(buffers.mat, buffers.mat, buffers.coef, span, count,
                BinaryRepeatParams{1, 1, 1, span / 8, span / 8, 0});
        else
            Mul(buffers.mat, buffers.mat, buffers.coef, span * count);
        PipeBarrier<PIPE_V>();
        WholeReduceSum(buffers.sum, buffers.mat, span, count, 1, 1, span / 8);
        PipeBarrier<PIPE_V>();
        WriteShortColumnTile<I, O, k>(t, yg, buffers, b, col, count);
    }
}
} // namespace
// Pack independent small dense matrices by batch, padding only the reduction axis.
static __aicore__ inline void BuildDenseAddOffsets(
    const GemvStridedBatchedTilingData& t, LocalTensor<int32_t> offsets, LocalTensor<int32_t> rows)
{
    constexpr unsigned width = 32;
    ArithProgression(offsets, 0, 1, width * width);
    PipeBarrier<PIPE_V>();
    ShiftRight(rows, offsets, 5, width * width);
    PipeBarrier<PIPE_V>();
    Muls(rows, rows, int32_t(width - t.m), width * width);
    PipeBarrier<PIPE_V>();
    Sub(offsets, offsets, rows, width * width);
    PipeBarrier<PIPE_V>();
    Muls(offsets, offsets, 2, width * width);
}

template <class I>
struct DenseBatchAddBuffers {
    static constexpr unsigned width = 32;
    static constexpr unsigned group = 8;
    LocalTensor<I> raw{TPosition::VECCALC, 0, group * width * width};
    LocalTensor<I> padded{TPosition::VECCALC, 16384, group * width * width};
    LocalTensor<I> rx{TPosition::VECCALC, 32768, 256};
    LocalTensor<I> ry{TPosition::VECCALC, 33280, 256};
    LocalTensor<float> mat{TPosition::VECCALC, 33792, 8192};
    LocalTensor<float> vx{TPosition::VECCALC, 66560, 256};
    LocalTensor<float> sums{TPosition::VECCALC, 67584, 256};
    LocalTensor<float> prior{TPosition::VECCALC, 68608, 256};
    LocalTensor<int32_t> offsets{TPosition::VECCALC, 69632, 1024};
    LocalTensor<int32_t> rows{TPosition::VECCALC, 73728, 1024};
};

template <class I>
static __aicore__ inline void AccumulateDenseBatch(
    const GemvStridedBatchedTilingData& t, GlobalTensor<I>& coeff, GlobalTensor<I>& output,
    DenseBatchAddBuffers<I>& buffers, DataCopyPadExtParams<I>& pad, unsigned first, unsigned count)
{
    constexpr unsigned width = 32;
    DataCopyExtParams xv{uint16_t(count), uint32_t(t.m * 2), uint32_t((t.stridex - t.m) * 2), 0, 0};
    DataCopyExtParams yv{uint16_t(count), uint32_t(t.n * 2), uint32_t((t.stridey - t.n) * 2), 0, 0};
    DataCopyPad(buffers.rx, coeff[uint64_t(first) * t.stridex], xv, pad);
    DataCopyPad(buffers.ry, output[uint64_t(first) * t.stridey], yv, pad);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    for (unsigned b = 0; b < count; ++b)
        Gather(
            buffers.padded[b * width * width].template ReinterpretCast<half>(),
            buffers.raw[b * width * width].template ReinterpretCast<half>(),
            buffers.offsets.template ReinterpretCast<uint32_t>(), 0, t.n * width);
    PipeBarrier<PIPE_V>();
    Cast(buffers.mat, buffers.padded, RoundMode::CAST_NONE, count * width * width);
    Cast(buffers.vx, buffers.rx, RoundMode::CAST_NONE, count * width);
    Cast(buffers.prior, buffers.ry, RoundMode::CAST_NONE, count * width);
    PipeBarrier<PIPE_V>();
    for (unsigned b = 0; b < count; ++b) {
        auto tile = buffers.mat[b * width * width];
        Mul(tile, tile, buffers.vx[b * width], t.m, t.n, BinaryRepeatParams{1, 1, 1, 4, 4, 0});
    }
    PipeBarrier<PIPE_V>();
    for (unsigned b = 0; b < count; ++b)
        WholeReduceSum(buffers.sums[b * width], buffers.mat[b * width * width], t.m, t.n, 1, 1, 4);
    PipeBarrier<PIPE_V>();
    Add(buffers.sums, buffers.sums, buffers.prior, count * width);
    PipeBarrier<PIPE_V>();
    Cast(buffers.ry, buffers.sums, RoundMode::CAST_RINT, count * width);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
    DataCopyPad(
        output[uint64_t(first) * t.stridey], buffers.ry,
        DataCopyExtParams{uint16_t(count), uint32_t(t.n * 2), 0, uint32_t((t.stridey - t.n) * 2), 0});
    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID2);
    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID2);
    SetFlag<HardEvent::V_MTE2>(EVENT_ID2);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
}

template <class I>
static __aicore__ inline void StoreDenseBatchAddOutput(
    const GemvStridedBatchedTilingData& t, GlobalTensor<I>& matrix, GlobalTensor<I>& coeff, GlobalTensor<I>& output,
    DenseBatchAddBuffers<I>& buffers, DataCopyPadExtParams<I>& pad, unsigned firstBatch)
{
    constexpr unsigned width = 32;
    constexpr unsigned group = 8;
    const unsigned lastBatch = uint64_t(t.batchCount) * (GetBlockIdx() + 1) / GetBlockNum();
    const unsigned area = t.m * t.n;
    const unsigned padBlocks = (width * width - (area + 15) / 16 * 16) / 16;
    BuildDenseAddOffsets(t, buffers.offsets, buffers.rows);
    for (unsigned first = firstBatch; first < lastBatch; first += group) {
        const unsigned count = lastBatch - first < group ? lastBatch - first : group;
        DataCopyPad(
            buffers.raw, matrix[uint64_t(first) * t.strideA],
            DataCopyExtParams{uint16_t(count), area * 2, uint32_t((t.strideA - area) * 2), padBlocks, 0}, pad);
        AccumulateDenseBatch<I>(t, coeff, output, buffers, pad, first, count);
    }
}

template <class I>
__aicore__ inline void DenseBatchAdd(GM_ADDR a, GM_ADDR x, GM_ADDR y, const GemvStridedBatchedTilingData& t)
{
    TPipe pipe;
    GlobalTensor<I> matrix;
    GlobalTensor<I> coeff;
    GlobalTensor<I> output;
    matrix.SetGlobalBuffer(reinterpret_cast<__gm__ I*>(a));
    coeff.SetGlobalBuffer(reinterpret_cast<__gm__ I*>(x));
    output.SetGlobalBuffer(reinterpret_cast<__gm__ I*>(y));
    DenseBatchAddBuffers<I> buffers;
    DataCopyPadExtParams<I> pad{false, 0, 0, I(0)};
    const unsigned firstBatch = uint64_t(t.batchCount) * GetBlockIdx() / GetBlockNum();
    StoreDenseBatchAddOutput<I>(t, matrix, coeff, output, buffers, pad, firstBatch);
}

// Rows are tightly packed in GM. Transfer a full tile before padding its reduction lanes in UB.
static __aicore__ inline void BuildReverseColumnOffsets(LocalTensor<int32_t> offset, LocalTensor<int32_t> row)
{
    constexpr unsigned tile = 208;
    constexpr unsigned pitch = 32;
    ArithProgression(offset, 0, 1, tile * pitch);
    PipeBarrier<PIPE_V>();
    ShiftRight(row, offset, 5, tile * pitch);
    PipeBarrier<PIPE_V>();
    Sub(offset, offset, row, tile * pitch);
    PipeBarrier<PIPE_V>();
    Muls(offset, offset, 4, tile * pitch);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
}

struct PackedReverse31Buffers {
    static constexpr unsigned tile = 208;
    static constexpr unsigned pitch = 32;
    LocalTensor<float> raw{TPosition::VECCALC, 0, 2 * tile * pitch};
    LocalTensor<float> prod{TPosition::VECCALC, 53248, tile * pitch};
    LocalTensor<int32_t> offset{TPosition::VECCALC, 79872, tile * pitch};
    LocalTensor<int32_t> row{TPosition::VECCALC, 106496, tile * pitch};
    LocalTensor<float> xx{TPosition::VECCALC, 133120, 32};
    LocalTensor<float> weights{TPosition::VECCALC, 133248, 32};
    LocalTensor<float> sums{TPosition::VECCALC, 133376, tile};
    LocalTensor<float> ordered{TPosition::VECCALC, 134208, tile};
    LocalTensor<int32_t> reverse{TPosition::VECCALC, 135040, tile};
    LocalTensor<int32_t> xmap{TPosition::VECCALC, 135872, 32};
};

static __aicore__ inline void ReducePackedReverse31Tile(
    const GemvStridedBatchedTilingData& t, GlobalTensor<float> matrix, GlobalTensor<float> out,
    PackedReverse31Buffers& buffers, DataCopyPadExtParams<float> pad, unsigned b, unsigned start, unsigned end)
{
    constexpr unsigned tile = 208;
    constexpr unsigned k = 31;
    constexpr unsigned pitch = 32;
    for (unsigned col = start; col < end; col += 2 * tile) {
        const unsigned batch = end - col < 2 * tile ? end - col : 2 * tile;
        const unsigned first = batch < tile ? batch : tile;
        DataCopyPad(
            buffers.raw, matrix[uint64_t(b) * t.strideA + uint64_t(col) * k],
            DataCopyExtParams{1, first * k * 4, 0, 0, 0}, pad);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
        if (batch > first) {
            DataCopyPad(
                buffers.raw[tile * pitch], matrix[uint64_t(b) * t.strideA + uint64_t(col + tile) * k],
                DataCopyExtParams{1, (batch - first) * k * 4, 0, 0, 0}, pad);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
        }
        if (col == start) {
            ArithProgression(buffers.xmap, 120, -4, k);
            BuildReverseColumnOffsets(buffers.offset, buffers.row);
            Gather(buffers.weights, buffers.xx, buffers.xmap.ReinterpretCast<uint32_t>(), 0, k);
            PipeBarrier<PIPE_V>();
        }
        for (unsigned sub = 0; sub < batch; sub += tile) {
            const unsigned count = batch - sub < tile ? batch - sub : tile;
            WaitFlag<HardEvent::MTE2_V>(sub ? EVENT_ID2 : EVENT_ID1);
            ArithProgression(buffers.reverse, int32_t((count - 1) * 4), -4, count);
            Gather(
                buffers.prod, buffers.raw[sub * pitch], buffers.offset.ReinterpretCast<uint32_t>(), 0, count * pitch);
            PipeBarrier<PIPE_V>();
            Mul(buffers.prod, buffers.prod, buffers.weights, k, count, BinaryRepeatParams{1, 1, 1, 4, 4, 0});
            PipeBarrier<PIPE_V>();
            WholeReduceSum(buffers.sums, buffers.prod, k, count, 1, 1, 4);
            PipeBarrier<PIPE_V>();
            Gather(buffers.ordered, buffers.sums, buffers.reverse.ReinterpretCast<uint32_t>(), 0, count);
            PipeBarrier<PIPE_V>();
            SetFlag<HardEvent::V_MTE3>(EVENT_ID3);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID3);
            DataCopyPad(
                out[uint64_t(b) * t.stridey + t.n - col - sub - count], buffers.ordered,
                DataCopyExtParams{1, count * 4, 0, 0, 0});
            SetFlag<HardEvent::MTE3_V>(EVENT_ID3);
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID3);
        }
        SetFlag<HardEvent::V_MTE2>(EVENT_ID3);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID3);
    }
}

__aicore__ inline void PackedReverse31(GM_ADDR a, GM_ADDR x, GM_ADDR y, const GemvStridedBatchedTilingData& t)
{
    constexpr unsigned k = 31;
    TPipe pipe;
    GlobalTensor<float> matrix;
    GlobalTensor<float> vector;
    GlobalTensor<float> out;
    matrix.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(a));
    vector.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(x));
    out.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(y));
    PackedReverse31Buffers buffers;
    const unsigned cores = GetBlockNum();
    const unsigned core = GetBlockIdx();
    const unsigned part = core / t.batchCount;
    DataCopyPadExtParams<float> pad{false, 0, 0, 0};
    for (unsigned b = core % t.batchCount; b < t.batchCount; b += cores) {
        const unsigned parts = t.batchCount >= cores ? 1 : (cores - 1 - b) / t.batchCount + 1;
        const unsigned start = t.n * part / parts;
        const unsigned end = t.n * (part + 1) / parts;
        DataCopyPad(buffers.xx, vector[uint64_t(b) * t.stridex], DataCopyExtParams{1, k * 4, 0, 0, 0}, pad);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        ReducePackedReverse31Tile(t, matrix, out, buffers, pad, b, start, end);
    }
}

// Spread each batch evenly across the vector cores and gather short, unaligned rows in UB.
template <typename Output>
static __aicore__ inline void AccumulatePackedSparseColumnsLanes(
    LocalTensor<float>& sum, LocalTensor<float>& spread, LocalTensor<float>& window, LocalTensor<int32_t> outIndex,
    unsigned count, unsigned length)
{
    const unsigned full = length / 64;
    const unsigned tail = length % 64;
    uint64_t even[2] = {0x5555555555555555ULL, 0};
    uint64_t last[2] = {even[0] & ((uint64_t(1) << tail) - 1), 0};
    if constexpr (sizeof(Output) == 2) {
        auto rounded = spread.template ReinterpretCast<Output>();
        Cast(rounded, sum, RoundMode::CAST_RINT, count);
        PipeBarrier<PIPE_V>();
        auto bits = window.template ReinterpretCast<half>();
        auto values = rounded.template ReinterpretCast<half>();
        for (unsigned i = 0; i < full; i++)
            Gather(bits[i * 64], values, outIndex[i * 64].ReinterpretCast<uint32_t>(), 0, even, 1, 8);
        if (tail)
            Gather(bits[full * 64], values, outIndex[full * 64].ReinterpretCast<uint32_t>(), 0, last, 1, 8);
    } else {
        if (full)
            Gather(window, sum, outIndex.ReinterpretCast<uint32_t>(), 0, even, full, 8);
        if (tail)
            Gather(window[full * 64], sum, outIndex[full * 64].ReinterpretCast<uint32_t>(), 0, last, 1, 8);
    }
    SetFlag<HardEvent::V_MTE3>(EVENT_ID2);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID2);
}

template <bool reverse, typename Input, unsigned k>
static __aicore__ inline void BuildPackedSparseColumnsOffsets(
    const GemvStridedBatchedTilingData& t, LocalTensor<Input>& xraw, LocalTensor<Input>& coeff,
    LocalTensor<float>& weight, LocalTensor<int32_t>& offsets, LocalTensor<int32_t> rows, unsigned dx)
{
    constexpr unsigned width = k == 33 ? 144 : (reverse ? 64 : 192);
    constexpr unsigned pitch = k == 33 ? (sizeof(Input) == 4 ? 40 : 48) : 32;
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    ArithProgression(offsets, 0, 1, width * pitch);
    PipeBarrier<PIPE_V>();
    ShiftRight(rows, offsets, k == 33 ? 6 : 5, width * pitch);
    if constexpr (k == 33) {
        PipeBarrier<PIPE_V>();
        Muls(rows, rows, int32_t(pitch - k), width * pitch);
    }
    PipeBarrier<PIPE_V>();
    Sub(offsets, offsets, rows, width * pitch);
    PipeBarrier<PIPE_V>();
    Muls(offsets, offsets, 4, width * pitch);
    ArithProgression(
        rows, t.incx < 0 ? int32_t((k - 1) * dx * sizeof(Input)) : 0, t.incx * int32_t(sizeof(Input)), k);
    PipeBarrier<PIPE_V>();
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    if constexpr (sizeof(Input) == 4) {
        Gather(weight, xraw.template ReinterpretCast<float>(), rows.template ReinterpretCast<uint32_t>(), 0, k);
    } else {
        Gather(
            coeff.template ReinterpretCast<half>(), xraw.template ReinterpretCast<half>(),
            rows.template ReinterpretCast<uint32_t>(), 0, k);
        PipeBarrier<PIPE_V>();
        Cast(weight, coeff, RoundMode::CAST_NONE, k);
    }
}

template <typename Input, unsigned k>
static __aicore__ inline void ReducePackedSparseColumnsTile(
    LocalTensor<Input>& raw, LocalTensor<float> dense, LocalTensor<float> product, LocalTensor<float> weight,
    LocalTensor<int32_t> offsets, LocalTensor<float>& sum, unsigned count)
{
    constexpr unsigned pitch = k == 33 ? (sizeof(Input) == 4 ? 40 : 48) : 32;
    SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
    if constexpr (k == 33) {
        if constexpr (sizeof(Input) != 4)
            Cast(product, raw, RoundMode::CAST_NONE, count * pitch);
    } else if constexpr (sizeof(Input) == 4) {
        Gather(
            product, raw.template ReinterpretCast<float>(), offsets.template ReinterpretCast<uint32_t>(), 0,
            count * pitch);
    } else {
        Cast(dense, raw, RoundMode::CAST_NONE, count * k);
        PipeBarrier<PIPE_V>();
        Gather(product, dense, offsets.template ReinterpretCast<uint32_t>(), 0, count * pitch);
    }
    PipeBarrier<PIPE_V>();
    Mul(product, product, weight, k, count, BinaryRepeatParams{1, 1, 1, pitch / 8, pitch / 8, 0});
    PipeBarrier<PIPE_V>();
    WholeReduceSum(sum, product, k, count, 1, 1, pitch / 8);
    PipeBarrier<PIPE_V>();
}

template <bool reverse, typename Input, unsigned k >
struct PackedSparseColumnsBuffers {
    static constexpr unsigned width = k == 33 ? 144 : (reverse ? 64 : 192);
    static constexpr unsigned pitch = k == 33 ? (sizeof(Input) == 4 ? 40 : 48) : 32;
    LocalTensor<Input> raw{TPosition::VECCALC, 0, width * pitch};
    LocalTensor<Input> xraw{TPosition::VECCALC, k == 33 ? 28672 : 12288, k == 33 ? 64 : 4096};
    LocalTensor<Input> coeff{TPosition::VECCALC, k == 33 ? 130560 : 20480, pitch};
    LocalTensor<float> dense{TPosition::VECCALC, 20544, width * pitch};
    LocalTensor<float> product{TPosition::VECCALC, 45120, width * pitch};
    LocalTensor<float> weight{TPosition::VECCALC, k == 33 ? 130816 : 69696, pitch};
    LocalTensor<int32_t> offsets{TPosition::VECCALC, 69824, width * pitch};
    LocalTensor<int32_t> rows{TPosition::VECCALC, 94400, width * pitch};
    LocalTensor<float> sum{TPosition::VECCALC, 118976, width};
    LocalTensor<float> spread{TPosition::VECCALC, 119744, width * 8};
    LocalTensor<float> window{TPosition::VECCALC, 126016, 2 * width};
    LocalTensor<int32_t> outIndex{TPosition::VECCALC, 128000, 2 * width};
};

template <bool reverse, typename Input, typename Output, unsigned k>
static __aicore__ inline void StorePackedSparseColumnsOutput(
    const GemvStridedBatchedTilingData& t, GlobalTensor<Output>& yg,
    PackedSparseColumnsBuffers<reverse, Input, k>& buffers, unsigned b, unsigned col, unsigned count)
{
    if constexpr (reverse) {
        const unsigned length = 2 * count - 1;
        const uint64_t dst = uint64_t(b) * t.stridey + uint64_t(t.n - col - count) * 2;
        DataCopyPad(
            buffers.window.template ReinterpretCast<Output>(), yg[dst],
            DataCopyExtParams{1, uint32_t(length * sizeof(Output)), 0, 0, 0},
            DataCopyPadExtParams<Output>{false, 0, 0, Output(0)});
        ArithProgression(buffers.outIndex, int32_t((count - 1) * sizeof(Output)), -int32_t(sizeof(Output) / 2), length);
    }
    ReducePackedSparseColumnsTile<Input, k>(
        buffers.raw, buffers.dense, buffers.product, buffers.weight, buffers.offsets, buffers.sum, count);
    if constexpr (reverse) {
        const unsigned length = 2 * count - 1;
        AccumulatePackedSparseColumnsLanes<Output>(
            buffers.sum, buffers.spread, buffers.window, buffers.outIndex, count, length);
        const uint64_t dst = uint64_t(b) * t.stridey + uint64_t(t.n - col - count) * 2;
        DataCopyPad(
            yg[dst], buffers.window.template ReinterpretCast<Output>(),
            DataCopyExtParams{1, uint32_t(length * sizeof(Output)), 0, 0, 0});
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID2);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID2);
    } else {
        auto staged = buffers.spread.template ReinterpretCast<Output>();
        if constexpr (sizeof(Output) == 2) {
            auto rounded = buffers.window.template ReinterpretCast<Output>();
            Cast(rounded, buffers.sum, RoundMode::CAST_RINT, count);
            PipeBarrier<PIPE_V>();
            Brcb(
                staged.template ReinterpretCast<half>(), rounded.template ReinterpretCast<half>(), (count + 7) / 8,
                BrcbRepeatParams{1, 8});
        } else {
            Brcb(buffers.spread, buffers.sum, (count + 7) / 8, BrcbRepeatParams{1, 8});
        }
        SetFlag<HardEvent::V_MTE3>(EVENT_ID2);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID2);
        DataCopyPad(
            yg[uint64_t(b) * t.stridey + uint64_t(col) * t.incy], staged,
            DataCopyExtParams{uint16_t(count), sizeof(Output), 0, uint32_t((t.incy - 1) * sizeof(Output)), 0});
    }
    SetFlag<HardEvent::MTE3_V>(EVENT_ID2);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
    SetFlag<HardEvent::V_MTE2>(EVENT_ID2);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
}

template <bool reverse, typename Input, typename Output, unsigned k>
static __aicore__ inline void StorePackedSparseColumnsInputOutput(
    const GemvStridedBatchedTilingData& t, GlobalTensor<Input>& ag, GlobalTensor<Input>& xg, GlobalTensor<Output>& yg)
{
    constexpr unsigned width = k == 33 ? 144 : (reverse ? 64 : 192);
    PackedSparseColumnsBuffers<reverse, Input, k> buffers;
    const unsigned dx = t.incx < 0 ? -t.incx : t.incx;
    const unsigned b = k == 33 ? GetBlockIdx() % t.batchCount : GetBlockIdx() / (GetBlockNum() / t.batchCount);
    const unsigned bands = k == 33 ? (GetBlockNum() - 1 - b) / t.batchCount + 1 : GetBlockNum() / t.batchCount;
    const unsigned part = k == 33 ? GetBlockIdx() / t.batchCount : GetBlockIdx() % bands;
    if (b >= t.batchCount)
        return;
    const unsigned start = t.n * part / bands;
    const unsigned end = t.n * (part + 1) / bands;
    DataCopyPadExtParams<Input> pad{false, 0, 0, Input(0)};
    if constexpr (k == 33) {
        DataCopyPad(buffers.xraw, xg[uint64_t(b) * t.stridex], DataCopyExtParams{1, k * sizeof(Input), 0, 0, 0}, pad);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        if constexpr (sizeof(Input) == 4)
            DataCopy(buffers.weight, buffers.xraw.template ReinterpretCast<float>(), 40);
        else
            Cast(buffers.weight, buffers.xraw, RoundMode::CAST_NONE, k);
    } else {
        DataCopyPad(
            buffers.xraw, xg[uint64_t(b) * t.stridex],
            DataCopyExtParams{1, uint32_t((1 + (k - 1) * dx) * sizeof(Input)), 0, 0, 0}, pad);
        BuildPackedSparseColumnsOffsets<reverse, Input, k>(
            t, buffers.xraw, buffers.coeff, buffers.weight, buffers.offsets, buffers.rows, dx);
    }
    for (unsigned col = start; col < end; col += width) {
        const unsigned count = end - col < width ? end - col : width;
        if constexpr (k == 33) {
            auto address = ag[uint64_t(b) * t.strideA + uint64_t(col) * k];
            DataCopyExtParams columns{uint16_t(count), k * sizeof(Input), 0, 0, 0};
            if constexpr (sizeof(Input) == 4)
                DataCopyPad(buffers.product, address, columns, pad);
            else
                DataCopyPad(buffers.raw, address, columns, pad);
        } else {
            DataCopyPad(
                buffers.raw, ag[uint64_t(b) * t.strideA + uint64_t(col) * k],
                DataCopyExtParams{1, uint32_t(count * k * sizeof(Input)), 0, 0, 0}, pad);
        }
        StorePackedSparseColumnsOutput<reverse, Input, Output, k>(t, yg, buffers, b, col, count);
    }
}

template <bool reverse, typename Input = bfloat16_t, typename Output = float, unsigned k = 31>
__aicore__ inline void PackedSparseColumns(GM_ADDR a, GM_ADDR x, GM_ADDR y, const GemvStridedBatchedTilingData& t)
{
    TPipe pipe;
    GlobalTensor<Input> ag;
    GlobalTensor<Input> xg;
    GlobalTensor<Output> yg;
    ag.SetGlobalBuffer(reinterpret_cast<__gm__ Input*>(a));
    xg.SetGlobalBuffer(reinterpret_cast<__gm__ Input*>(x));
    yg.SetGlobalBuffer(reinterpret_cast<__gm__ Output*>(y));
    StorePackedSparseColumnsInputOutput<reverse, Input, Output, k>(t, ag, xg, yg);
}

// Compute 33 short dot products per batch and update only even output positions.
static __aicore__ inline void BuildBatchedReverseMap(
    LocalTensor<int32_t> offsets, LocalTensor<int32_t> columns, LocalTensor<int32_t> iy)
{
    constexpr unsigned n = 33;
    constexpr unsigned pitch = 16;
    ArithProgression(iy, 128, -2, 65);
    PipeBarrier<PIPE_V>();
    ShiftRight(columns, offsets, 4, n * pitch);
    PipeBarrier<PIPE_V>();
    Sub(offsets, offsets, columns, n * pitch);
    PipeBarrier<PIPE_V>();
    Muls(offsets, offsets, 2, n * pitch);
    PipeBarrier<PIPE_V>();
}

struct BatchedReverse15Buffers {
    static constexpr unsigned n = 33;
    static constexpr unsigned pitch = 16;
    static constexpr unsigned group = 8;
    static constexpr unsigned matrixStride = 496;
    static constexpr unsigned xStride = 48;
    static constexpr unsigned yStride = 72;
    static constexpr unsigned sumsStride = 40;
    LocalTensor<bfloat16_t> raw{TPosition::VECCALC, 0, group * matrixStride};
    LocalTensor<bfloat16_t> input{TPosition::VECCALC, 8192, group * xStride};
    LocalTensor<bfloat16_t> padded{TPosition::VECCALC, 9216, group * n * pitch};
    LocalTensor<bfloat16_t> selected{TPosition::VECCALC, 17920, group * pitch};
    LocalTensor<float> product{TPosition::VECCALC, 18432, group * n * pitch};
    LocalTensor<float> weights{TPosition::VECCALC, 35840, group * pitch};
    LocalTensor<float> sums{TPosition::VECCALC, 36352, group * sumsStride};
    LocalTensor<float> window{TPosition::VECCALC, 37888, group * yStride};
    LocalTensor<int32_t> offsets{TPosition::VECCALC, 40448, n * pitch};
    LocalTensor<int32_t> columns{TPosition::VECCALC, 42752, n * pitch};
    LocalTensor<int32_t> ix{TPosition::VECCALC, 45056, pitch};
    LocalTensor<int32_t> iy{TPosition::VECCALC, 45120, 72};
};

static __aicore__ inline void ReduceStoreBatchedReverse15OutputTile(
    BatchedReverse15Buffers& buffers, unsigned begin, unsigned first, unsigned count)
{
    constexpr unsigned k = 15;
    constexpr unsigned n = 33;
    constexpr unsigned pitch = 16;
    constexpr unsigned matrixStride = 496;
    constexpr unsigned xStride = 48;
    constexpr unsigned sumsStride = 40;
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    if (first == begin) {
        ArithProgression(buffers.offsets, 0, 1, n * pitch);
        ArithProgression(buffers.ix, 84, -6, k);
        BuildBatchedReverseMap(buffers.offsets, buffers.columns, buffers.iy);
    }
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    for (unsigned b = 0; b < count; ++b) {
        Gather(
            buffers.padded[b * n * pitch].ReinterpretCast<half>(),
            buffers.raw[b * matrixStride].ReinterpretCast<half>(), buffers.offsets.ReinterpretCast<uint32_t>(), 0,
            n * pitch);
        Gather(
            buffers.selected[b * pitch].ReinterpretCast<half>(), buffers.input[b * xStride].ReinterpretCast<half>(),
            buffers.ix.ReinterpretCast<uint32_t>(), 0, k);
    }
    PipeBarrier<PIPE_V>();
    Cast(buffers.product, buffers.padded, RoundMode::CAST_NONE, count * n * pitch);
    Cast(buffers.weights, buffers.selected, RoundMode::CAST_NONE, count * pitch);
    PipeBarrier<PIPE_V>();
    for (unsigned b = 0; b < count; ++b) {
        auto block = buffers.product[b * n * pitch];
        Mul(block, block, buffers.weights[b * pitch], k, n, BinaryRepeatParams{1, 1, 1, 2, 2, 0});
    }
    PipeBarrier<PIPE_V>();
    for (unsigned b = 0; b < count; ++b)
        WholeReduceSum(buffers.sums[b * sumsStride], buffers.product[b * n * pitch], k, n, 1, 1, 2);
    PipeBarrier<PIPE_V>();
}

static __aicore__ inline void StoreBatchedReverse15Output(
    const GemvStridedBatchedTilingData& t, GlobalTensor<float> output, BatchedReverse15Buffers& buffers, unsigned begin,
    uint64_t (&even)[2], uint64_t (&tail)[2], unsigned first, unsigned count)
{
    constexpr unsigned yStride = 72;
    constexpr unsigned sumsStride = 40;
    ReduceStoreBatchedReverse15OutputTile(buffers, begin, first, count);
    for (unsigned b = 0; b < count; ++b) {
        Gather(
            buffers.window[b * yStride], buffers.sums[b * sumsStride], buffers.iy.ReinterpretCast<uint32_t>(), 0, even,
            1, 8);
        Gather(
            buffers.window[b * yStride + 64], buffers.sums[b * sumsStride], buffers.iy[64].ReinterpretCast<uint32_t>(),
            0, tail, 1, 8);
    }
    SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
    DataCopyPad(
        output[uint64_t(first) * t.stridey], buffers.window,
        DataCopyExtParams{uint16_t(count), 260, 0, uint32_t((t.stridey - 65) * 4), 0});
    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID2);
    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID2);
    SetFlag<HardEvent::V_MTE2>(EVENT_ID2);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
}

__aicore__ inline void BatchedReverse15(GM_ADDR a, GM_ADDR x, GM_ADDR y, const GemvStridedBatchedTilingData& t)
{
    constexpr unsigned k = 15;
    constexpr unsigned n = 33;
    constexpr unsigned group = 8;
    TPipe pipe;
    GlobalTensor<bfloat16_t> matrix;
    GlobalTensor<bfloat16_t> vector;
    GlobalTensor<float> output;
    matrix.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(a));
    vector.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(x));
    output.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(y));
    BatchedReverse15Buffers buffers;
    const unsigned begin = uint64_t(t.batchCount) * GetBlockIdx() / GetBlockNum();
    const unsigned end = uint64_t(t.batchCount) * (GetBlockIdx() + 1) / GetBlockNum();
    DataCopyPadExtParams<bfloat16_t> ib{false, 0, 0, bfloat16_t(0)};
    DataCopyPadExtParams<float> fb{false, 0, 0, 0};
    uint64_t even[2] = {0x5555555555555555ULL, 0};
    uint64_t tail[2] = {1, 0};
    for (unsigned first = begin; first < end; first += group) {
        const unsigned count = end - first < group ? end - first : group;
        DataCopyPad(
            buffers.raw, matrix[uint64_t(first) * t.strideA],
            DataCopyExtParams{uint16_t(count), k * n * 2, uint32_t((t.strideA - k * n) * 2), 0, 0}, ib);
        DataCopyPad(
            buffers.input, vector[uint64_t(first) * t.stridex],
            DataCopyExtParams{uint16_t(count), 86, uint32_t((t.stridex - 43) * 2), 0, 0}, ib);
        DataCopyPad(
            buffers.window, output[uint64_t(first) * t.stridey],
            DataCopyExtParams{uint16_t(count), 260, uint32_t((t.stridey - 65) * 4), 0, 0}, fb);
        StoreBatchedReverse15Output(t, output, buffers, begin, even, tail, first, count);
    }
}

// One tile holds the five-term products for several batches. Each batch writes one scalar.
static __aicore__ inline void StoreReduceScalarBatchesOutput(
    GlobalTensor<bfloat16_t>& output, LocalTensor<bfloat16_t>& result, LocalTensor<float>& product,
    LocalTensor<float>& weight, LocalTensor<float>& sums, unsigned first, unsigned count)
{
    PipeBarrier<PIPE_V>();
    Mul(product, product, weight, 5, count, BinaryRepeatParams{1, 1, 1, 2, 2, 2});
    PipeBarrier<PIPE_V>();
    WholeReduceSum(sums, product, 5, count, 1, 1, 2);
    PipeBarrier<PIPE_V>();
    Cast(result, sums, RoundMode::CAST_RINT, count);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
    DataCopyPad(output[first], result, DataCopyExtParams{1, uint32_t(count * 2), 0, 0, 0});
    SetFlag<HardEvent::MTE3_V>(EVENT_ID2);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
    SetFlag<HardEvent::V_MTE2>(EVENT_ID2);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
}

static __aicore__ inline void ReduceScalarBatches(
    const GemvStridedBatchedTilingData& t, GlobalTensor<bfloat16_t>& matrix, GlobalTensor<bfloat16_t>& vector,
    GlobalTensor<bfloat16_t>& output, LocalTensor<bfloat16_t>& raw, LocalTensor<bfloat16_t>& wide)
{
    constexpr unsigned capacity = 16;
    constexpr unsigned pitch = 16;
    LocalTensor<bfloat16_t> selected(TPosition::VECCALC, 2048, capacity * pitch);
    LocalTensor<bfloat16_t> result(TPosition::VECCALC, 2560, capacity);
    LocalTensor<float> product(TPosition::VECCALC, 2592, capacity * pitch);
    LocalTensor<float> weight(TPosition::VECCALC, 3616, capacity * pitch);
    LocalTensor<float> sums(TPosition::VECCALC, 4640, capacity);
    LocalTensor<int32_t> ix(TPosition::VECCALC, 4704, 16);
    const unsigned begin = uint64_t(t.batchCount) * GetBlockIdx() / GetBlockNum();
    const unsigned end = uint64_t(t.batchCount) * (GetBlockIdx() + 1) / GetBlockNum();
    const DataCopyPadExtParams<bfloat16_t> pad{false, 0, 0, bfloat16_t(0)};
    for (unsigned first = begin; first < end; first += capacity) {
        const unsigned count = end - first < capacity ? end - first : capacity;
        DataCopyPad(
            raw, matrix[uint64_t(first) * t.strideA],
            DataCopyExtParams{uint16_t(count), 10, uint32_t((t.strideA - 5) * 2), 0, 0}, pad);
        DataCopyPad(
            wide, vector[uint64_t(first) * t.stridex],
            DataCopyExtParams{
                uint16_t(count), uint32_t((4 * t.incx + 1) * 2), uint32_t((t.stridex - 4 * t.incx - 1) * 2), 0, 0},
            pad);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        if (first == begin) {
            ArithProgression(ix, 0, int32_t(t.incx * 2), 5);
            PipeBarrier<PIPE_V>();
        }
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        for (unsigned b = 0; b < count; ++b)
            Gather(
                selected[b * pitch].ReinterpretCast<half>(),
                wide[b * ((4 * t.incx + 16) / 16 * 16)].ReinterpretCast<half>(), ix.ReinterpretCast<uint32_t>(), 0, 5);
        PipeBarrier<PIPE_V>();
        Cast(weight, selected, RoundMode::CAST_NONE, count * pitch);
        Cast(product, raw, RoundMode::CAST_NONE, count * pitch);
        StoreReduceScalarBatchesOutput(output, result, product, weight, sums, first, count);
    }
}

__aicore__ inline void BatchedScalar5(GM_ADDR a, GM_ADDR x, GM_ADDR y, const GemvStridedBatchedTilingData& t)
{
    constexpr unsigned capacity = 16;
    constexpr unsigned pitch = 16;
    constexpr unsigned xp = 48;
    TPipe pipe;
    GlobalTensor<bfloat16_t> matrix;
    GlobalTensor<bfloat16_t> vector;
    GlobalTensor<bfloat16_t> output;
    matrix.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(a));
    vector.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(x));
    output.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(y));
    LocalTensor<bfloat16_t> raw(TPosition::VECCALC, 0, capacity * pitch);
    LocalTensor<bfloat16_t> wide(TPosition::VECCALC, 512, capacity * xp);
    ReduceScalarBatches(t, matrix, vector, output, raw, wide);
}

// Read the seven columns and their strided vector in batches. Reduce each column independently.
static __aicore__ inline void ReduceSevenColumnBatches(
    LocalTensor<bfloat16_t>& raw, LocalTensor<float> product, LocalTensor<float> weight, LocalTensor<float> parts,
    LocalTensor<float> sums, unsigned count)
{
    constexpr unsigned k = 512;
    constexpr unsigned n = 7;
    for (unsigned b = 0; b < count; ++b) {
        Cast(product, raw[b * k * n], RoundMode::CAST_NONE, n * k);
        PipeBarrier<PIPE_V>();
        for (unsigned col = 0; col < n; ++col) {
            auto values = product[col * k];
            Mul(values, values, weight[b * k], k);
        }
        PipeBarrier<PIPE_V>();
        WholeReduceSum(parts, product, 64, n * 8, 1, 1, 8);
        PipeBarrier<PIPE_V>();
        WholeReduceSum(sums[b * 16], parts, 8, n, 1, 1, 1);
        PipeBarrier<PIPE_V>();
    }
}

struct BatchedSevenColumnsBuffers {
    static constexpr unsigned k = 512;
    static constexpr unsigned n = 7;
    static constexpr unsigned group = 4;
    static constexpr unsigned xPitch = 4096;
    static constexpr unsigned yPitch = 48;
    LocalTensor<bfloat16_t> raw{TPosition::VECCALC, 0, group * k * n};
    LocalTensor<bfloat16_t> wide{TPosition::VECCALC, 28672, group * xPitch};
    LocalTensor<bfloat16_t> selected{TPosition::VECCALC, 61440, group * k};
    LocalTensor<bfloat16_t> window{TPosition::VECCALC, 65536, group * yPitch};
    LocalTensor<float> product{TPosition::VECCALC, 66048, k * n};
    LocalTensor<float> weight{TPosition::VECCALC, 80384, group * k};
    LocalTensor<float> parts{TPosition::VECCALC, 88576, 64};
    LocalTensor<float> sums{TPosition::VECCALC, 88832, group * 16};
    LocalTensor<bfloat16_t> converted{TPosition::VECCALC, 89088, group * 16};
    LocalTensor<int32_t> ix{TPosition::VECCALC, 89216, k};
    LocalTensor<int32_t> iy{TPosition::VECCALC, 91264, 48};
};

static __aicore__ inline void StoreBatchedSevenColumnsOutput(
    const GemvStridedBatchedTilingData& t, GlobalTensor<bfloat16_t>& output, BatchedSevenColumnsBuffers& buffers,
    unsigned begin, const DataCopyPadExtParams<bfloat16_t>& pad, uint64_t (&mask)[2], unsigned first, unsigned count)
{
    constexpr unsigned k = 512;
    constexpr unsigned xPitch = 4096;
    constexpr unsigned yspan = 43;
    constexpr unsigned yPitch = 48;
    DataCopyPad(
        buffers.window, output[uint64_t(first) * t.stridey],
        DataCopyExtParams{uint16_t(count), yspan * 2, uint32_t((t.stridey - yspan) * 2), 0, 0}, pad);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    if (first == begin) {
        ArithProgression(buffers.ix, 0, 16, k);
        ArithProgression(buffers.iy, (12 << 16) + 32768, -18725, yspan);
        PipeBarrier<PIPE_V>();
        ShiftRight(buffers.iy, buffers.iy, 16, yspan);
        PipeBarrier<PIPE_V>();
    }
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    for (unsigned b = 0; b < count; ++b)
        Gather(
            buffers.selected[b * k].ReinterpretCast<half>(), buffers.wide[b * xPitch].ReinterpretCast<half>(),
            buffers.ix.ReinterpretCast<uint32_t>(), 0, k);
    PipeBarrier<PIPE_V>();
    Cast(buffers.weight, buffers.selected, RoundMode::CAST_NONE, count * k);
    PipeBarrier<PIPE_V>();
    ReduceSevenColumnBatches(buffers.raw, buffers.product, buffers.weight, buffers.parts, buffers.sums, count);
    Cast(buffers.converted, buffers.sums, RoundMode::CAST_RINT, count * 16);
    PipeBarrier<PIPE_V>();
    for (unsigned b = 0; b < count; ++b)
        Gather(
            buffers.window[b * yPitch].ReinterpretCast<half>(), buffers.converted[b * 16].ReinterpretCast<half>(),
            buffers.iy.ReinterpretCast<uint32_t>(), 0, mask, 1, 8);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
    DataCopyPad(
        output[uint64_t(first) * t.stridey], buffers.window,
        DataCopyExtParams{uint16_t(count), yspan * 2, 0, uint32_t((t.stridey - yspan) * 2), 0});
    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID2);
    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID2);
    SetFlag<HardEvent::V_MTE2>(EVENT_ID2);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
}

__aicore__ inline void BatchedSevenColumns(GM_ADDR a, GM_ADDR x, GM_ADDR y, const GemvStridedBatchedTilingData& t)
{
    constexpr unsigned k = 512;
    constexpr unsigned n = 7;
    constexpr unsigned group = 4;
    constexpr unsigned xspan = 4089;
    TPipe pipe;
    GlobalTensor<bfloat16_t> matrix;
    GlobalTensor<bfloat16_t> vector;
    GlobalTensor<bfloat16_t> output;
    matrix.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(a));
    vector.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(x));
    output.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(y));
    BatchedSevenColumnsBuffers buffers;
    const unsigned begin = uint64_t(t.batchCount) * GetBlockIdx() / GetBlockNum();
    const unsigned end = uint64_t(t.batchCount) * (GetBlockIdx() + 1) / GetBlockNum();
    const DataCopyPadExtParams<bfloat16_t> pad{false, 0, 0, bfloat16_t(0)};
    uint64_t mask[2] = {0x40810204081ULL, 0};
    for (unsigned first = begin; first < end; first += group) {
        const unsigned count = end - first < group ? end - first : group;
        DataCopyPad(
            buffers.raw, matrix[uint64_t(first) * t.strideA],
            DataCopyExtParams{uint16_t(count), k * n * 2, uint32_t((t.strideA - k * n) * 2), 0, 0}, pad);
        DataCopyPad(
            buffers.wide, vector[uint64_t(first) * t.stridex],
            DataCopyExtParams{uint16_t(count), xspan * 2, uint32_t((t.stridex - xspan) * 2), 0, 0}, pad);
        StoreBatchedSevenColumnsOutput(t, output, buffers, begin, pad, mask, first, count);
    }
}

// One vector block handles sixteen adjacent columns and loads the strided
// coefficient vector once. A 33-element column occupies 48 bfloat lanes in UB.
__aicore__ inline void BfloatContiguousDots33(
    GM_ADDR ma, GM_ADDR vec, GM_ADDR dst, const GemvStridedBatchedTilingData& t)
{
    constexpr unsigned k = 33;
    constexpr unsigned width = 16;
    constexpr unsigned pitch = 48;
    TPipe pipe;
    GlobalTensor<bfloat16_t> a;
    GlobalTensor<bfloat16_t> x;
    GlobalTensor<bfloat16_t> y;
    a.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(ma));
    x.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(vec));
    y.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(dst));
    LocalTensor<bfloat16_t> raw(TPosition::VECCALC, 0, width * pitch);
    LocalTensor<bfloat16_t> rx(TPosition::VECCALC, 1536, 240);
    LocalTensor<bfloat16_t> cx(TPosition::VECCALC, 2016, pitch);
    LocalTensor<bfloat16_t> out(TPosition::VECCALC, 2112, width);
    LocalTensor<float> mat(TPosition::VECCALC, 2144, width * pitch);
    LocalTensor<float> weight(TPosition::VECCALC, 5216, pitch);
    LocalTensor<float> dots(TPosition::VECCALC, 5408, width);
    LocalTensor<int32_t> index(TPosition::VECCALC, 5472, pitch);
    const unsigned ci = GetBlockIdx();
    const unsigned first = ci * width;
    if (first >= t.n)
        return;
    const unsigned count = t.n - first < width ? t.n - first : width;
    const DataCopyPadExtParams<bfloat16_t> pad{false, 0, 0, bfloat16_t(0)};
    DataCopyPad(rx, x[0], DataCopyExtParams{1, 450, 0, 0, 0}, pad);
    DataCopyPad(raw, a[uint64_t(first) * k], DataCopyExtParams{uint16_t(count), 66, 0, 0, 0}, pad);
    ArithProgression(index, 0, 14, k);
    PipeBarrier<PIPE_V>();
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    Gather(cx.ReinterpretCast<half>(), rx.ReinterpretCast<half>(), index.ReinterpretCast<uint32_t>(), 0, k);
    Cast(mat, raw, RoundMode::CAST_NONE, count * pitch);
    PipeBarrier<PIPE_V>();
    Cast(weight, cx, RoundMode::CAST_NONE, k);
    PipeBarrier<PIPE_V>();
    Mul(mat, mat, weight, k, uint8_t(count), BinaryRepeatParams{1, 1, 1, 6, 6, 0});
    PipeBarrier<PIPE_V>();
    WholeReduceSum(dots, mat, k, uint8_t(count), 1, 1, 6);
    PipeBarrier<PIPE_V>();
    Cast(out, dots, RoundMode::CAST_RINT, count);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    DataCopyPad(y[first], out, DataCopyExtParams{1, count * 2, 0, 0, 0});
}
template <class Input, class Output, unsigned pitch, unsigned columns, unsigned maxStep>
class GemvSbShortColumns {
public:
    __aicore__ inline GemvSbShortColumns(GM_ADDR ma, GM_ADDR vec, GM_ADDR dst, TPipe& pipe) : pipe_(pipe)
    {
        a.SetGlobalBuffer(reinterpret_cast<__gm__ Input*>(ma));
        x.SetGlobalBuffer(reinterpret_cast<__gm__ Input*>(vec));
        y.SetGlobalBuffer(reinterpret_cast<__gm__ Output*>(dst));
    }

    __aicore__ inline void Run(const GemvStridedBatchedTilingData& t)
    {
        const unsigned groups = (t.n + columns - 1) / columns;
        if (groups == 0) {
            return;
        }
        const uint64_t jobs = uint64_t(groups) * t.batchCount;
        for (uint64_t job = GetBlockIdx(); job < jobs; job += GetBlockNum()) {
            const uint64_t batch = job / groups;
            const unsigned first = (job % groups) * columns;
            const unsigned count = t.n - first < columns ? t.n - first : columns;
            Load(t, batch, first, count);
            Reduce(t.m, count);
            Store(batch * t.stridey + uint64_t(first) * t.incy, t.incy, count);
            if (job + GetBlockNum() < jobs) {
                gemv_sb::WaitPipe<HardEvent::MTE3_V>(pipe_);
                gemv_sb::WaitPipe<HardEvent::V_MTE2>(pipe_);
            }
        }
    }

private:
    __aicore__ inline void Load(const GemvStridedBatchedTilingData& t, uint64_t batch, unsigned first, unsigned count)
    {
        const DataCopyPadExtParams<Input> pad{false, 0, 0, Input(0)};
        const uint32_t inputBytes = ((t.m - 1) * t.incx + 1) * sizeof(Input);
        DataCopyPad(rx, x[batch * t.stridex], DataCopyExtParams{1, inputBytes, 0, 0, 0}, pad);
        DataCopyPad(
            raw, a[batch * t.strideA + uint64_t(first) * t.lda],
            DataCopyExtParams{uint16_t(count), uint32_t(t.m * sizeof(Input)), 0, 0, 0}, pad);
        ArithProgression(index, 0, int32_t(t.incx * sizeof(Input)), t.m);
        PipeBarrier<PIPE_V>();
        gemv_sb::WaitPipe<HardEvent::MTE2_V>(pipe_);
        Gather(
            gathered.template ReinterpretCast<half>(), rx.template ReinterpretCast<half>(),
            index.template ReinterpretCast<uint32_t>(), 0, t.m);
        Cast(matrix, raw, RoundMode::CAST_NONE, count * pitch);
        PipeBarrier<PIPE_V>();
        Cast(weight, gathered, RoundMode::CAST_NONE, t.m);
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void Reduce(unsigned rows, unsigned count)
    {
        Mul(matrix, matrix, weight, rows, uint8_t(count), BinaryRepeatParams{1, 1, 1, pitch / lanes, pitch / lanes, 0});
        PipeBarrier<PIPE_V>();
        WholeReduceSum(dots, matrix, rows, uint8_t(count), 1, 1, pitch / lanes);
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void Store(uint64_t outputStart, int32_t step, unsigned count)
    {
        if constexpr (sizeof(Output) == sizeof(half)) {
            auto narrow = spread.template ReinterpretCast<half>();
            Cast(narrow, dots, RoundMode::CAST_RINT, count);
            gemv_sb::WaitPipe<HardEvent::V_MTE3>(pipe_);
            DataCopyPad(y[outputStart], narrow, DataCopyExtParams{1, uint32_t(count * sizeof(Output)), 0, 0, 0});
        } else {
            Brcb(spread, dots, (count + lanes - 1) / lanes, BrcbRepeatParams{1, lanes});
            gemv_sb::WaitPipe<HardEvent::V_MTE3>(pipe_);
            DataCopyPad(
                y[outputStart], spread,
                DataCopyExtParams{uint16_t(count), sizeof(float), 0, uint32_t((step - 1) * sizeof(float)), 0});
        }
    }

    static constexpr unsigned lanes = 8;
    static constexpr unsigned window = pitch * maxStep;
    TPipe& pipe_;
    GlobalTensor<Input> a;
    GlobalTensor<Input> x;
    GlobalTensor<Output> y;
    static constexpr unsigned rawOffset = window * sizeof(Input);
    static constexpr unsigned inputOffset = rawOffset + columns * pitch * sizeof(Input);
    static constexpr unsigned matrixOffset = inputOffset + pitch * sizeof(Input);
    static constexpr unsigned weightOffset = matrixOffset + columns * pitch * sizeof(float);
    static constexpr unsigned dotOffset = weightOffset + pitch * sizeof(float);
    static constexpr unsigned spreadOffset = dotOffset + columns * sizeof(float);
    static constexpr unsigned indexOffset = spreadOffset + columns * lanes * sizeof(float);
    LocalTensor<Input> rx{TPosition::VECCALC, 0, window};
    LocalTensor<Input> raw{TPosition::VECCALC, rawOffset, columns* pitch};
    LocalTensor<Input> gathered{TPosition::VECCALC, inputOffset, pitch};
    LocalTensor<float> matrix{TPosition::VECCALC, matrixOffset, columns* pitch};
    LocalTensor<float> weight{TPosition::VECCALC, weightOffset, pitch};
    LocalTensor<float> dots{TPosition::VECCALC, dotOffset, columns};
    LocalTensor<float> spread{TPosition::VECCALC, spreadOffset, columns* lanes};
    LocalTensor<int32_t> index{TPosition::VECCALC, indexOffset, pitch};
};

namespace {
template <unsigned width>
__aicore__ inline void RunShortType(GM_ADDR a, GM_ADDR x, GM_ADDR y, const GemvStridedBatchedTilingData& t)
{
    switch (t.dtype) {
        case 0:
            ShortColumns<half, half, width>(a, x, y, t);
            break;
        case 1:
            ShortColumns<float, float, width>(a, x, y, t);
            break;
        case 2:
            ShortColumns<half, float, width>(a, x, y, t);
            break;
        case 3:
            ShortColumns<bfloat16_t, bfloat16_t, width>(a, x, y, t);
            break;
        case 4:
            ShortColumns<bfloat16_t, float, width>(a, x, y, t);
            break;
    }
}

__aicore__ inline void RunShortWidth(GM_ADDR a, GM_ADDR x, GM_ADDR y, const GemvStridedBatchedTilingData& t)
{
    switch (t.m) {
        case 2:
            if (t.dtype == 0) {
                ShortColumns<half, half, 2>(a, x, y, t);
            } else {
                ShortColumns<bfloat16_t, bfloat16_t, 2>(a, x, y, t);
            }
            break;
        case 3:
            if (t.dtype == 1) {
                ShortColumns<float, float, 3>(a, x, y, t);
            } else {
                ShortColumns<half, float, 3>(a, x, y, t);
            }
            break;
        case 7:
            RunShortType<7>(a, x, y, t);
            break;
        case 31:
            RunShortType<31>(a, x, y, t);
            break;
        case 33:
            RunShortType<33>(a, x, y, t);
            break;
    }
}
} // namespace

static __aicore__ inline void DispatchShortColumnsType(
    GM_ADDR a, GM_ADDR x, GM_ADDR y, GemvStridedBatchedTilingData& t)
{
    if (t.dtype == 0 && t.m == 31 && t.incx >= 32 && t.incy >= 32) {
        PackedSparseColumns<false, half, half>(a, x, y, t);
        return;
    }
    if (t.dtype == 4 && t.m == 31 && t.incx >= 32 && t.incy >= 32) {
        PackedSparseColumns<false>(a, x, y, t);
        return;
    }
    if (t.dtype == 1 && t.m == 31 && t.incx == -1 && t.incy == -1) {
        PackedReverse31(a, x, y, t);
        return;
    }
    if (t.beta == 1) {
        if (t.dtype == 0)
            DenseBatchAdd<half>(a, x, y, t);
        else
            DenseBatchAdd<bfloat16_t>(a, x, y, t);
        return;
    }
    RunShortWidth(a, x, y, t);
}

static __aicore__ inline void DispatchShortColumnsOutputType(
    GM_ADDR a, GM_ADDR x, GM_ADDR y, GemvStridedBatchedTilingData& t)
{
    if (t.m == 31 && t.incx == -3 && t.incy == -2 && t.batchCount <= 4) {
        if (t.dtype == 0)
            PackedSparseColumns<true, half, half>(a, x, y, t);
        else if (t.dtype == 1)
            PackedSparseColumns<true, float, float>(a, x, y, t);
        else if (t.dtype == 2)
            PackedSparseColumns<true, half, float>(a, x, y, t);
        else if (t.dtype == 3)
            PackedSparseColumns<true, bfloat16_t, bfloat16_t>(a, x, y, t);
        else
            PackedSparseColumns<true>(a, x, y, t);
        return;
    }
    DispatchShortColumnsType(a, x, y, t);
}

static __aicore__ inline void DispatchShortColumnsInputType(
    GM_ADDR a, GM_ADDR x, GM_ADDR y, GemvStridedBatchedTilingData& t)
{
    if (t.dtype == 4 && t.m == 15 && t.n == 33) {
        BatchedReverse15(a, x, y, t);
        return;
    }
    if ((t.dtype == 0 || t.dtype == 1 || t.dtype == 3) && t.m == 33 && t.incx == 1 && t.incy == -2 &&
        gemv_sb::Within(t.n, 192, 384) && gemv_sb::Within(t.batchCount, 8, 16)) {
        if (t.dtype == 0)
            PackedSparseColumns<true, half, half, 33>(a, x, y, t);
        else if (t.dtype == 1)
            PackedSparseColumns<true, float, float, 33>(a, x, y, t);
        else
            PackedSparseColumns<true, bfloat16_t, bfloat16_t, 33>(a, x, y, t);
        return;
    }
    DispatchShortColumnsOutputType(a, x, y, t);
}

extern "C" __global__ __aicore__ void gemv_sb_short_columns(
    GM_ADDR a, GM_ADDR x, GM_ADDR y, GemvStridedBatchedTilingData t)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if (t.panelMode == GemvPanelMode::GatheredShortColumns) {
        TPipe pipe;
        if (t.dtype == 0) {
            GemvSbShortColumns<half, half, GEMV_SB_HALF_ROWS, GEMV_SB_HALF_COLUMNS, 8> panel(a, x, y, pipe);
            panel.Run(t);
        } else {
            GemvSbShortColumns<bfloat16_t, float, GEMV_SB_BFLOAT_ROWS, GEMV_SB_BFLOAT_COLUMNS, 64> panel(a, x, y, pipe);
            panel.Run(t);
        }
        return;
    }
    if (t.dtype == 3 && t.m == 33 && t.n == 255 && t.incx == 7 && t.incy == 1 && t.batchCount == 1 &&
        GetBlockNum() >= 16) {
        BfloatContiguousDots33(a, x, y, t);
        return;
    }
    if (t.trans && t.dtype == 3 && t.m == 512 && t.n == 7) {
        BatchedSevenColumns(a, x, y, t);
        return;
    }
    if (!t.trans && t.dtype == 3 && t.m == 1) {
        BatchedScalar5(a, x, y, t);
        return;
    }
    DispatchShortColumnsInputType(a, x, y, t);
}
aclError LaunchShortColumns(
    unsigned cores, void* stream, uint8_t* a, uint8_t* x, uint8_t* y, const GemvStridedBatchedTilingData& t)
{
    (void)aclrtGetLastError(ACL_RT_THREAD_LEVEL);
    gemv_sb_short_columns<<<cores, nullptr, stream>>>(a, x, y, t);
    return aclrtGetLastError(ACL_RT_THREAD_LEVEL);
}

struct Fp32NarrowRowsBuffers {
    static constexpr unsigned rows = 32;
    static constexpr unsigned cols = 128;
    static constexpr unsigned tile = cols * rows;
    LocalTensor<float> ma{TPosition::VECCALC, 0, 2 * tile};
    LocalTensor<float> coeff{TPosition::VECCALC, 32768, 1024};
    LocalTensor<float> weights{TPosition::VECCALC, 36864, 8192};
    LocalTensor<float> acc{TPosition::VECCALC, 69632, tile};
    LocalTensor<float> staged{TPosition::VECCALC, 86016, 256};
};

static __aicore__ inline void StoreFp32NarrowRowsOutput(
    GemvStridedBatchedTilingData& t, GlobalTensor<float> ag, GlobalTensor<float> yg, Fp32NarrowRowsBuffers& buffers,
    DataCopyPadExtParams<float> pad, const BinaryRepeatParams& rep, unsigned groups, unsigned b)
{
    constexpr unsigned rows = 32;
    constexpr unsigned cols = 128;
    constexpr unsigned tile = cols * rows;
    SetFlag<HardEvent::MTE2_V>(EVENT_ID4);
    const uint64_t base = uint64_t(b) * t.strideA;
    for (unsigned i = 0; i <= groups; ++i) {
        if (i < groups) {
            const unsigned slot = i % 2;
            const unsigned count = t.n - i * cols < cols ? t.n - i * cols : cols;
            if (i >= 2)
                WaitFlag<HardEvent::V_MTE2>(event_t(slot));
            DataCopyPad(
                buffers.ma[slot * tile], ag[base + uint64_t(i) * tile], DataCopyExtParams{1, count * rows * 4, 0, 0, 0},
                pad);
            SetFlag<HardEvent::MTE2_V>(event_t(slot));
        }
        if (!i) {
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID4);
            Brcb(buffers.weights, buffers.coeff, (t.n + 7) / 8, BrcbRepeatParams{1, 8});
            PipeBarrier<PIPE_V>();
            continue;
        }
        const unsigned g = i - 1;
        const unsigned slot = g % 2;
        const unsigned count = t.n - g * cols < cols ? t.n - g * cols : cols;
        WaitFlag<HardEvent::MTE2_V>(event_t(slot));
        if (g == 0)
            Mul(buffers.acc, buffers.ma[slot * tile], buffers.weights[g * cols * 8], rows, count, rep);
        else
            MulAddDst(buffers.acc, buffers.ma[slot * tile], buffers.weights[g * cols * 8], rows, count, rep);
        PipeBarrier<PIPE_V>();
        if (g + 2 < groups)
            SetFlag<HardEvent::V_MTE2>(event_t(slot));
    }
    for (unsigned halfcols = cols / 2; halfcols; halfcols /= 2) {
        Add(buffers.acc, buffers.acc, buffers.acc[halfcols * rows], halfcols * rows);
        PipeBarrier<PIPE_V>();
    }
    Brcb(buffers.staged, buffers.acc, 4, BrcbRepeatParams{1, 8});
    SetFlag<HardEvent::V_MTE3>(EVENT_ID5);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID5);
    DataCopyPad(yg[uint64_t(b) * t.stridey], buffers.staged, DataCopyExtParams{rows, 4, 0, 24, 0});
    SetFlag<HardEvent::MTE3_V>(EVENT_ID5);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID5);
    SetFlag<HardEvent::V_MTE2>(EVENT_ID6);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID6);
}

extern "C" __global__ __aicore__ void gemv_sb_fp32_narrow_rows(
    GM_ADDR a, GM_ADDR x, GM_ADDR y, GemvStridedBatchedTilingData t)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    constexpr unsigned cols = 128;
    TPipe pipe;
    GlobalTensor<float> ag;
    GlobalTensor<float> xg;
    GlobalTensor<float> yg;
    ag.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(a));
    xg.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(x));
    yg.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(y));
    Fp32NarrowRowsBuffers buffers;
    DataCopyPadExtParams<float> pad{false, 0, 0, 0};
    const BinaryRepeatParams rep{1, 1, 0, 4, 4, 1};
    const unsigned groups = (t.n + cols - 1) / cols;
    for (unsigned b = GetBlockIdx(); b < t.batchCount; b += GetBlockNum()) {
        DataCopyPad(buffers.coeff, xg[uint64_t(b) * t.stridex], DataCopyExtParams{1, t.n * 4, 0, 0, 0}, pad);
        StoreFp32NarrowRowsOutput(t, ag, yg, buffers, pad, rep, groups, b);
    }
}
aclError LaunchNarrowF32(
    unsigned cores, void* stream, uint8_t* a, uint8_t* x, uint8_t* y, const GemvStridedBatchedTilingData& t)
{
    (void)aclrtGetLastError(ACL_RT_THREAD_LEVEL);
    gemv_sb_fp32_narrow_rows<<<cores, nullptr, stream>>>(a, x, y, t);
    return aclrtGetLastError(ACL_RT_THREAD_LEVEL);
}

template <class O>
static __aicore__ inline void WriteFullColumnBlock(
    GemvStridedBatchedTilingData& t, GlobalTensor<O>& yg, LocalTensor<float>& reversed, LocalTensor<float>& expanded,
    unsigned first, unsigned count)
{
    if constexpr (sizeof(O) == 2) {
        LocalTensor<O> packed(TPosition::VECCALC, 58016, 64);
        LocalTensor<O> window(TPosition::VECCALC, 58240, 256);
        LocalTensor<O> gathered(TPosition::VECCALC, 58752, 256);
        LocalTensor<int32_t> map(TPosition::VECCALC, 59264, 256);
        const unsigned span = 3 * (count - 1) + 1;
        const uint64_t dst = uint64_t(t.m - first - count) * 3;
        DataCopyExtParams copy{1, span * 2, 0, 0, 0};
        DataCopyPad(window, yg[dst], copy, DataCopyPadExtParams<O>{false, 0, 0, O(0)});
        SetFlag<HardEvent::MTE2_V>(EVENT_ID3);
        Cast(packed, reversed, RoundMode::CAST_RINT, count);
        ArithProgression(map, 0, 21846, span);
        PipeBarrier<PIPE_V>();
        ShiftRight(map, map, 16, span);
        PipeBarrier<PIPE_V>();
        Muls(map, map, 2, span);
        PipeBarrier<PIPE_V>();
        Gather(
            gathered.template ReinterpretCast<half>(), packed.template ReinterpretCast<half>(),
            map.template ReinterpretCast<uint32_t>(), 0, span);
        PipeBarrier<PIPE_V>();
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID3);
        constexpr uint64_t thirds[] = {0x9249249249249249ULL, 0x4924924924924924ULL, 0x2492492492492492ULL};
        for (unsigned ph = 0; ph * 128 < span; ++ph) {
            uint64_t mask[2] = {thirds[(ph * 2) % 3], thirds[(ph * 2 + 1) % 3]};
            auto src = gathered[ph * 128].template ReinterpretCast<uint16_t>();
            auto out = window[ph * 128].template ReinterpretCast<uint16_t>();
            Or(out, src, src, mask, 1, BinaryRepeatParams{1, 1, 1, 8, 8, 8});
        }
        SetFlag<HardEvent::V_MTE3>(EVENT_ID2);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID2);
        DataCopyPad(yg[dst], window, copy);
    } else {
        Brcb(expanded, reversed, (count + 7) / 8, BrcbRepeatParams{1, 8});
        SetFlag<HardEvent::V_MTE3>(EVENT_ID2);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID2);
        DataCopyPad(yg[uint64_t(t.m - first - count) * 3], expanded, DataCopyExtParams{uint16_t(count), 4, 0, 8, 0});
    }
}

template <class O>
static __aicore__ inline void StoreFullColumnTile(
    GemvStridedBatchedTilingData& t, GlobalTensor<O>& yg, LocalTensor<float> mat, LocalTensor<int32_t> index,
    LocalTensor<float> reversed, LocalTensor<float> expanded, unsigned first, unsigned count)
{
    PipeBarrier<PIPE_V>();
    for (unsigned half = 64; half; half /= 2) {
        Add(mat, mat, mat[half * 64], half * 64);
        PipeBarrier<PIPE_V>();
    }
    ArithProgression(index, int32_t((count - 1) * 4), -4, count);
    PipeBarrier<PIPE_V>();
    Gather(reversed, mat, index.ReinterpretCast<uint32_t>(), 0, count);
    PipeBarrier<PIPE_V>();
    WriteFullColumnBlock<O>(t, yg, reversed, expanded, first, count);
}

template <class I, class O>
__aicore__ inline void FullColumnTile(GM_ADDR a, GM_ADDR x, GM_ADDR y, GemvStridedBatchedTilingData t)
{
    TPipe pipe;
    GlobalTensor<I> ag;
    GlobalTensor<I> xg;
    GlobalTensor<O> yg;
    ag.SetGlobalBuffer(reinterpret_cast<__gm__ I*>(a));
    xg.SetGlobalBuffer(reinterpret_cast<__gm__ I*>(x));
    yg.SetGlobalBuffer(reinterpret_cast<__gm__ O*>(y));
    LocalTensor<I> matrix(TPosition::VECCALC, 0, 8192);
    LocalTensor<I> raw(TPosition::VECCALC, 16384, 256);
    LocalTensor<I> coeff(TPosition::VECCALC, 16896, 128);
    LocalTensor<float> mat(TPosition::VECCALC, 17152, 8192);
    LocalTensor<float> coef(TPosition::VECCALC, 49920, 128);
    LocalTensor<float> weights(TPosition::VECCALC, 50432, 1024);
    LocalTensor<int32_t> index(TPosition::VECCALC, 54528, 128);
    LocalTensor<float> reversed(TPosition::VECCALC, 55040, 64);
    LocalTensor<float> expanded(TPosition::VECCALC, 55296, 512);
    const unsigned first = GetBlockIdx() * 64;
    if (first >= t.m)
        return;
    const unsigned count = t.m - first < 64 ? t.m - first : 64;
    DataCopyPadExtParams<I> pad{false, 0, 0, I(0)};
    DataCopyPad(raw, xg, DataCopyExtParams{1, 510, 0, 0, 0}, pad);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    DataCopyPad(matrix, ag[first], DataCopyExtParams{128, count * 2, (t.lda - count) * 2, 0, 0}, pad);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
    ArithProgression(index, 508, -4, 128);
    PipeBarrier<PIPE_V>();
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    Gather(
        coeff.template ReinterpretCast<half>(), raw.template ReinterpretCast<half>(), index.ReinterpretCast<uint32_t>(),
        0, 128);
    PipeBarrier<PIPE_V>();
    Cast(coef, coeff, RoundMode::CAST_NONE, 128);
    PipeBarrier<PIPE_V>();
    Brcb(weights, coef, 16, BrcbRepeatParams{1, 8});
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
    Cast(mat, matrix, RoundMode::CAST_NONE, 8192);
    PipeBarrier<PIPE_V>();
    Mul(mat, mat, weights, 64, 128, BinaryRepeatParams{1, 1, 0, 8, 8, 1});
    StoreFullColumnTile<O>(t, yg, mat, index, reversed, expanded, first, count);
    PipeBarrier<PIPE_ALL>();
}
extern "C" __global__ __aicore__ void gemv_sb_bf_full_columns(
    GM_ADDR a, GM_ADDR x, GM_ADDR y, GemvStridedBatchedTilingData t)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if (t.dtype == 0)
        FullColumnTile<half, half>(a, x, y, t);
    else if (t.dtype == 2)
        FullColumnTile<half, float>(a, x, y, t);
    else
        FullColumnTile<bfloat16_t, float>(a, x, y, t);
}
aclError LaunchFullColumns(void* stream, uint8_t* a, uint8_t* x, uint8_t* y, const GemvStridedBatchedTilingData& t)
{
    (void)aclrtGetLastError(ACL_RT_THREAD_LEVEL);
    gemv_sb_bf_full_columns<<<(t.m + 63) / 64, nullptr, stream>>>(a, x, y, t);
    return aclrtGetLastError(ACL_RT_THREAD_LEVEL);
}

namespace {
template <class I, unsigned K>
static __aicore__ inline void ReduceInterleavedColumns(
    LocalTensor<I>& matrix, LocalTensor<I>& xwin, LocalTensor<I>& component, LocalTensor<float> weights,
    LocalTensor<float> mat, LocalTensor<float> total, LocalTensor<int32_t> ix, unsigned count)
{
    using IL = std::conditional_t<sizeof(I) == 2, half, float>;
    PipeBarrier<PIPE_V>();
    if constexpr (sizeof(I) == 4)
        Gather(weights, xwin.template ReinterpretCast<float>(), ix.ReinterpretCast<uint32_t>(), 0, K);
    else {
        Gather(
            component.template ReinterpretCast<IL>(), xwin.template ReinterpretCast<IL>(),
            ix.ReinterpretCast<uint32_t>(), 0, K);
        PipeBarrier<PIPE_V>();
        Cast(weights, component, RoundMode::CAST_NONE, K);
    }
    SetFlag<HardEvent::V_S>(EVENT_ID0);
    WaitFlag<HardEvent::V_S>(EVENT_ID0);
    ArithProgression(ix, 0, int(K * sizeof(I)), count);
    PipeBarrier<PIPE_V>();
    for (unsigned k = 0; k < K; ++k) {
        if constexpr (sizeof(I) == 4)
            Gather(
                mat, matrix.template ReinterpretCast<float>(), ix.ReinterpretCast<uint32_t>(), k * sizeof(I),
                count);
        else {
            Gather(
                component.template ReinterpretCast<IL>(), matrix.template ReinterpretCast<IL>(),
                ix.ReinterpretCast<uint32_t>(), k * sizeof(I), count);
            PipeBarrier<PIPE_V>();
            Cast(mat, component, RoundMode::CAST_NONE, count);
        }
        PipeBarrier<PIPE_V>();
        const float w = weights.GetValue(k);
        if (k == 0)
            Muls(total, mat, w, count);
        else
            Axpy(total, mat, w, count);
        PipeBarrier<PIPE_V>();
    }
}

template <class O>
static __aicore__ inline void StoreInterleavedColumnsOutput(
    GlobalTensor<O>& yg, LocalTensor<std::conditional_t<sizeof(O) == 2, half, float>>& old,
    LocalTensor<std::conditional_t<sizeof(O) == 2, half, float>>& newLanes, unsigned dy, uint64_t begin, unsigned span,
    DataCopyExtParams& copy)
{
    PipeBarrier<PIPE_V>();
    auto dest = newLanes;
    if (dy == 2) {
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
        uint64_t mask[2] = {0x5555555555555555ULL, sizeof(O) == 2 ? 0x5555555555555555ULL : 0};
        if constexpr (sizeof(O) == 2)
            Or(old.template ReinterpretCast<uint16_t>(), newLanes.template ReinterpretCast<uint16_t>(),
               newLanes.template ReinterpretCast<uint16_t>(), mask, (span + 127) / 128,
               BinaryRepeatParams{1, 1, 1, 8, 8, 8});
        else
            Adds(
                old.template ReinterpretCast<float>(), newLanes.template ReinterpretCast<float>(), 0.f, mask,
                (span + 63) / 64, UnaryRepeatParams{1, 1, 8, 8});
        dest = old;
    }
    SetFlag<HardEvent::V_MTE3>(EVENT_ID2);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID2);
    DataCopyPad(yg[begin], dest.template ReinterpretCast<O>(), copy);
    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID2);
    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID2);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID2);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
}

template <class I, class O, unsigned K>
struct InterleavedColumnsBuffers {
    using OL = std::conditional_t<sizeof(O) == 2, half, float>;
    static constexpr unsigned width = 128;
    LocalTensor<I> matrix{TPosition::VECCALC, 0, width * K};
    LocalTensor<I> xwin{TPosition::VECCALC, 4096, 512};
    LocalTensor<I> component{TPosition::VECCALC, 6144, width};
    LocalTensor<float> weights{TPosition::VECCALC, 6656, 16};
    LocalTensor<float> mat{TPosition::VECCALC, 6720, width};
    LocalTensor<float> total{TPosition::VECCALC, 7232, width};
    LocalTensor<int32_t> ix{TPosition::VECCALC, 7744, 256};
    LocalTensor<O> cast{TPosition::VECCALC, 8768, width};
    LocalTensor<OL> old{TPosition::VECCALC, 9280, 256};
    LocalTensor<OL> newLanes{TPosition::VECCALC, 10304, 256};
};

template <class I, class O, unsigned K>
static __aicore__ inline void BuildInterleavedColumnsOffsets(
    const GemvStridedBatchedTilingData& t, InterleavedColumnsBuffers<I, O, K>& buffers, unsigned dy, unsigned count,
    unsigned span)
{
    ArithProgression(buffers.ix, 0, 1, span);
    PipeBarrier<PIPE_V>();
    if (dy == 2) {
        ShiftRight(buffers.ix, buffers.ix, 1, span);
        PipeBarrier<PIPE_V>();
    }
    Muls(buffers.ix, buffers.ix, t.incy < 0 ? -int(sizeof(O)) : int(sizeof(O)), span);
    PipeBarrier<PIPE_V>();
    if (t.incy < 0) {
        Adds(buffers.ix, buffers.ix, int((count - 1) * sizeof(O)), span);
        PipeBarrier<PIPE_V>();
    }
}

template <class I, class O, unsigned K>
static __aicore__ inline void BuildInterleavedColumnsInputOffsets(
    const GemvStridedBatchedTilingData& t, GlobalTensor<I>& ag, GlobalTensor<I>& xg,
    InterleavedColumnsBuffers<I, O, K>& buffers, unsigned dx, unsigned b, unsigned col, unsigned count)
{
    DataCopyPadExtParams<I> pad{false, 0, 0, I(0)};
    DataCopyPad(
        buffers.xwin, xg[uint64_t(b) * t.stridex],
        DataCopyExtParams{1, uint32_t(((K - 1) * dx + 1) * sizeof(I)), 0, 0, 0}, pad);
    DataCopyPad(
        buffers.matrix, ag[uint64_t(b) * t.strideA + uint64_t(col) * K],
        DataCopyExtParams{1, uint32_t(count * K * sizeof(I)), 0, 0, 0}, pad);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    ArithProgression(buffers.ix, t.incx < 0 ? int((K - 1) * dx * sizeof(I)) : 0, t.incx * int(sizeof(I)), K);
    ReduceInterleavedColumns<I, K>(
        buffers.matrix, buffers.xwin, buffers.component, buffers.weights, buffers.mat, buffers.total, buffers.ix,
        count);
}

template <class I, class O, unsigned K>
static __aicore__ inline void StoreInterleavedColumnsInputOutput(
    const GemvStridedBatchedTilingData& t, GlobalTensor<I>& ag, GlobalTensor<I>& xg, GlobalTensor<O>& yg)
{
    using OL = std::conditional_t<sizeof(O) == 2, half, float>;
    constexpr unsigned width = 128;
    InterleavedColumnsBuffers<I, O, K> buffers;
    const unsigned dx = t.incx < 0 ? -t.incx : t.incx;
    const unsigned dy = t.incy < 0 ? -t.incy : t.incy;
    const unsigned groups = (t.n + width - 1) / width;
    for (unsigned j = GetBlockIdx(); j < t.batchCount * groups; j += GetBlockNum()) {
        const unsigned b = j / groups;
        const unsigned col = (j % groups) * width;
        const unsigned count = t.n - col < width ? t.n - col : width;
        BuildInterleavedColumnsInputOffsets<I, O, K>(t, ag, xg, buffers, dx, b, col, count);
        auto result = buffers.total.template ReinterpretCast<OL>();
        if constexpr (sizeof(O) == 2) {
            Cast(buffers.cast, buffers.total, RoundMode::CAST_RINT, count);
            PipeBarrier<PIPE_V>();
            result = buffers.cast.template ReinterpretCast<OL>();
        }
        const uint64_t begin = uint64_t(b) * t.stridey + uint64_t(t.incy < 0 ? t.n - col - count : col) * dy;
        if (dy > 2) {
            LocalTensor<OL> expanded(TPosition::VECCALC, 12288, width * (32 / sizeof(O)));
            ArithProgression(buffers.ix, int32_t((count - 1) * sizeof(O)), -int32_t(sizeof(O)), count);
            PipeBarrier<PIPE_V>();
            Gather(buffers.newLanes, result, buffers.ix.template ReinterpretCast<uint32_t>(), 0, count);
            PipeBarrier<PIPE_V>();
            Brcb(expanded, buffers.newLanes, (count + 7) / 8, BrcbRepeatParams{1, 8});
            SetFlag<HardEvent::V_MTE3>(EVENT_ID2);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID2);
            DataCopyPad(
                yg[begin], expanded.template ReinterpretCast<O>(),
                DataCopyExtParams{uint16_t(count), sizeof(O), 0, uint32_t((dy - 1) * sizeof(O)), 0});
            SetFlag<HardEvent::MTE3_V>(EVENT_ID2);
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
            SetFlag<HardEvent::V_MTE2>(EVENT_ID2);
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
            continue;
        }
        const unsigned span = (count - 1) * dy + 1;
        DataCopyExtParams copy{1, uint32_t(span * sizeof(O)), 0, 0, 0};
        if (dy == 2) {
            DataCopyPad(
                buffers.old.template ReinterpretCast<O>(), yg[begin], copy, DataCopyPadExtParams<O>{false, 0, 0, O(0)});
            SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
        }
        BuildInterleavedColumnsOffsets<I, O, K>(t, buffers, dy, count, span);
        Gather(buffers.newLanes, result, buffers.ix.template ReinterpretCast<uint32_t>(), 0, span);
        StoreInterleavedColumnsOutput<O>(yg, buffers.old, buffers.newLanes, dy, begin, span, copy);
    }
}

template <class I, class O, unsigned K>
__aicore__ inline void InterleavedColumns(GM_ADDR a, GM_ADDR x, GM_ADDR y, const GemvStridedBatchedTilingData& t)
{
    TPipe pipe;
    GlobalTensor<I> ag;
    GlobalTensor<I> xg;
    GlobalTensor<O> yg;
    ag.SetGlobalBuffer(reinterpret_cast<__gm__ I*>(a));
    xg.SetGlobalBuffer(reinterpret_cast<__gm__ I*>(x));
    yg.SetGlobalBuffer(reinterpret_cast<__gm__ O*>(y));
    StoreInterleavedColumnsInputOutput<I, O, K>(t, ag, xg, yg);
}
} // namespace
// Handle a complete interleaved three-row matrix per batch. Reverse lanes
// at gather time and update only the logical output elements in the stride window.
static __aicore__ inline void AccumulateFloatThreeReverseBatchLanes(
    LocalTensor<float> raw, LocalTensor<float> vx, LocalTensor<float>& lane0, LocalTensor<float> lane1,
    LocalTensor<float> lane2, LocalTensor<int32_t> idx)
{
    constexpr unsigned n = 1023;
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    Gather(lane0, raw, idx.ReinterpretCast<uint32_t>(), 0, n);
    Gather(lane1, raw, idx.ReinterpretCast<uint32_t>(), 4, n);
    Gather(lane2, raw, idx.ReinterpretCast<uint32_t>(), 8, n);
    SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
    const float x0 = vx.GetValue(6);
    const float x1 = vx.GetValue(3);
    const float x2 = vx.GetValue(0);
    PipeBarrier<PIPE_V>();
    Muls(lane0, lane0, x0, n);
    PipeBarrier<PIPE_V>();
    Axpy(lane0, lane1, x1, n);
    PipeBarrier<PIPE_V>();
    Axpy(lane0, lane2, x2, n);
    PipeBarrier<PIPE_V>();
}

struct FloatThreeReverseBatchBuffers {
    LocalTensor<float> raw{TPosition::VECCALC, 0, 3072};
    LocalTensor<float> vx{TPosition::VECCALC, 12288, 8};
    LocalTensor<float> original{TPosition::VECCALC, 12320, 2048};
    LocalTensor<float> lane0{TPosition::VECCALC, 20512, 1024};
    LocalTensor<float> lane1{TPosition::VECCALC, 24608, 1024};
    LocalTensor<float> lane2{TPosition::VECCALC, 28704, 1024};
    LocalTensor<int32_t> idx{TPosition::VECCALC, 32800, 1024};
    LocalTensor<int32_t> outIndex{TPosition::VECCALC, 36896, 2048};
};

static __aicore__ inline void CopyFloatThreeReverseBatchTile(
    const GemvStridedBatchedTilingData& t, FloatThreeReverseBatchBuffers& buffers, unsigned b,
    LocalTensor<bfloat16_t>& packed, LocalTensor<bfloat16_t>& coeff, GlobalTensor<bfloat16_t>& ab,
    GlobalTensor<bfloat16_t>& xb)
{
    constexpr unsigned n = 1023;
    DataCopyPad(
        coeff, xb[uint64_t(b) * t.stridex], DataCopyExtParams{1, 14, 0, 0, 0},
        DataCopyPadExtParams<bfloat16_t>{false, 0, 0, bfloat16_t(0)});
    DataCopyPad(
        packed, ab[uint64_t(b) * t.strideA], DataCopyExtParams{1, 3 * n * 2, 0, 0, 0},
        DataCopyPadExtParams<bfloat16_t>{false, 0, 0, bfloat16_t(0)});
    SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
    Cast(buffers.raw, packed, RoundMode::CAST_NONE, 3 * n);
    Cast(buffers.vx, coeff, RoundMode::CAST_NONE, 7);
    PipeBarrier<PIPE_V>();
    SetFlag<HardEvent::V_S>(EVENT_ID2);
    WaitFlag<HardEvent::V_S>(EVENT_ID2);
}

__aicore__ inline void FloatThreeReverseBatch(
    GM_ADDR ma, GM_ADDR vec, GM_ADDR dst, const GemvStridedBatchedTilingData& t)
{
    TPipe pipe;
    constexpr unsigned n = 1023;
    constexpr unsigned span = (n - 1) * 2 + 1;
    GlobalTensor<float> a;
    GlobalTensor<float> x;
    GlobalTensor<float> y;
    a.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(ma));
    x.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(vec));
    y.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(dst));
    FloatThreeReverseBatchBuffers buffers;
    ArithProgression(buffers.idx, int32_t(12 * (n - 1)), -12, n);
    ArithProgression(buffers.outIndex, 0, 1, 2048);
    PipeBarrier<PIPE_V>();
    ShiftRight(buffers.outIndex, buffers.outIndex, 1, 2048);
    PipeBarrier<PIPE_V>();
    Muls(buffers.outIndex, buffers.outIndex, 4, 2048);
    PipeBarrier<PIPE_V>();
    const DataCopyPadExtParams<float> pad{false, 0, 0, 0};
    for (unsigned b = GetBlockIdx(); b < t.batchCount; b += GetBlockNum()) {
        if (t.dtype == 4) {
            LocalTensor<bfloat16_t> packed(TPosition::VECCALC, 46400, 3072);
            LocalTensor<bfloat16_t> coeff(TPosition::VECCALC, 52544, 16);
            GlobalTensor<bfloat16_t> ab;
            GlobalTensor<bfloat16_t> xb;
            ab.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(ma));
            xb.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(vec));
            CopyFloatThreeReverseBatchTile(t, buffers, b, packed, coeff, ab, xb);
        } else {
            DataCopyPad(buffers.vx, x[uint64_t(b) * t.stridex], DataCopyExtParams{1, 28, 0, 0, 0}, pad);
            DataCopyPad(buffers.raw, a[uint64_t(b) * t.strideA], DataCopyExtParams{1, 3 * n * 4, 0, 0, 0}, pad);
        }
        DataCopyPad(buffers.original, y[uint64_t(b) * t.stridey], DataCopyExtParams{1, span * 4, 0, 0, 0}, pad);
        AccumulateFloatThreeReverseBatchLanes(
            buffers.raw, buffers.vx, buffers.lane0, buffers.lane1, buffers.lane2, buffers.idx);
        uint64_t even[2] = {0x5555555555555555ULL, 0};
        Gather(buffers.original, buffers.lane0, buffers.outIndex.ReinterpretCast<uint32_t>(), 0, even, 32, 8);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
        DataCopyPad(y[uint64_t(b) * t.stridey], buffers.original, DataCopyExtParams{1, span * 4, 0, 0, 0});
        if (b + GetBlockNum() < t.batchCount) {
            SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
            WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
        }
    }
}
static __aicore__ inline void StoreReverseBfloatColumnsOutput(
    const GemvStridedBatchedTilingData& t, uint32_t rows, uint32_t columns, uint32_t rowBytes,
    GlobalTensor<bfloat16_t>& a, GlobalTensor<bfloat16_t>& x, GlobalTensor<bfloat16_t>& y)
{
    constexpr uint32_t rowPitch = GEMV_SB_REVERSE_ROWS;
    LocalTensor<bfloat16_t> raw(TPosition::VECCALC, 0, 96);
    LocalTensor<bfloat16_t> vx(TPosition::VECCALC, 192, 32);
    LocalTensor<bfloat16_t> rev(TPosition::VECCALC, 256, 32);
    LocalTensor<bfloat16_t> cast(TPosition::VECCALC, 320, 16);
    LocalTensor<bfloat16_t> out(TPosition::VECCALC, 352, 16);
    LocalTensor<float> mat(TPosition::VECCALC, 384, 96);
    LocalTensor<float> weight(TPosition::VECCALC, 768, 32);
    LocalTensor<float> dots(TPosition::VECCALC, 896, 8);
    LocalTensor<int32_t> ix(TPosition::VECCALC, 928, 32);
    LocalTensor<int32_t> iy(TPosition::VECCALC, 1056, 8);
    ArithProgression(ix, int32_t(rowBytes - sizeof(bfloat16_t)), -2, rows);
    ArithProgression(iy, int32_t((columns - 1) * sizeof(bfloat16_t)), -2, columns);
    PipeBarrier<PIPE_V>();
    const DataCopyPadExtParams<bfloat16_t> pad{false, 0, 0, bfloat16_t(0)};
    for (unsigned b = GetBlockIdx(); b < t.batchCount; b += GetBlockNum()) {
        DataCopyPad(vx, x[uint64_t(b) * t.stridex], DataCopyExtParams{1, rowBytes, 0, 0, 0}, pad);
        DataCopyPad(raw, a[uint64_t(b) * t.strideA], DataCopyExtParams{uint16_t(columns), rowBytes, 0, 0, 0}, pad);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        Gather(rev.ReinterpretCast<half>(), vx.ReinterpretCast<half>(), ix.ReinterpretCast<uint32_t>(), 0, rows);
        Cast(mat, raw, RoundMode::CAST_NONE, columns * rowPitch);
        PipeBarrier<PIPE_V>();
        Cast(weight, rev, RoundMode::CAST_NONE, rows);
        PipeBarrier<PIPE_V>();
        Mul(mat, mat, weight, rows, uint8_t(columns), BinaryRepeatParams{1, 1, 1, 4, 4, 0});
        PipeBarrier<PIPE_V>();
        WholeReduceSum(dots, mat, rows, uint8_t(columns), 1, 1, 4);
        PipeBarrier<PIPE_V>();
        Cast(cast, dots, RoundMode::CAST_RINT, columns);
        PipeBarrier<PIPE_V>();
        Gather(out.ReinterpretCast<half>(), cast.ReinterpretCast<half>(), iy.ReinterpretCast<uint32_t>(), 0, columns);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
        DataCopyPad(
            y[uint64_t(b) * t.stridey], out, DataCopyExtParams{1, uint32_t(columns * sizeof(bfloat16_t)), 0, 0, 0});
        if (b + GetBlockNum() < t.batchCount) {
            SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
            WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
            SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
        }
    }
}

__aicore__ inline void ReverseBfloatColumns(GM_ADDR ma, GM_ADDR vec, GM_ADDR dst, const GemvStridedBatchedTilingData& t)
{
    const uint32_t rows = t.m;
    const uint32_t columns = t.n;
    const uint32_t rowBytes = rows * sizeof(bfloat16_t);
    TPipe pipe;
    GlobalTensor<bfloat16_t> a;
    GlobalTensor<bfloat16_t> x;
    GlobalTensor<bfloat16_t> y;
    a.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(ma));
    x.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(vec));
    y.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(dst));
    StoreReverseBfloatColumnsOutput(t, rows, columns, rowBytes, a, x, y);
}
extern "C" __global__ __aicore__ void gemv_sb_interleaved(
    GM_ADDR a, GM_ADDR x, GM_ADDR y, GemvStridedBatchedTilingData t)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if (t.panelMode == GemvPanelMode::ReverseBfloatColumns) {
        ReverseBfloatColumns(a, x, y, t);
        return;
    }
    if ((t.dtype == 1 || t.dtype == 4) && t.m == 3 && t.n == 1023 && t.incx == -3 && t.incy == -2) {
        FloatThreeReverseBatch(a, x, y, t);
        return;
    }
    if (t.m == 2) {
        if (t.dtype == 0)
            InterleavedColumns<half, half, 2>(a, x, y, t);
        else if (t.dtype == 1)
            InterleavedColumns<float, float, 2>(a, x, y, t);
        else if (t.dtype == 2)
            InterleavedColumns<half, float, 2>(a, x, y, t);
        else if (t.dtype == 3)
            InterleavedColumns<bfloat16_t, bfloat16_t, 2>(a, x, y, t);
        else
            InterleavedColumns<bfloat16_t, float, 2>(a, x, y, t);
    } else if (t.dtype == 1)
        InterleavedColumns<float, float, 3>(a, x, y, t);
    else if (t.dtype == 0)
        InterleavedColumns<half, half, 3>(a, x, y, t);
    else if (t.dtype == 2)
        InterleavedColumns<half, float, 3>(a, x, y, t);
    else if (t.dtype == 3)
        InterleavedColumns<bfloat16_t, bfloat16_t, 3>(a, x, y, t);
    else
        InterleavedColumns<bfloat16_t, float, 3>(a, x, y, t);
}
aclError LaunchInterleaved(
    unsigned cores, void* stream, uint8_t* a, uint8_t* x, uint8_t* y, const GemvStridedBatchedTilingData& t)
{
    (void)aclrtGetLastError(ACL_RT_THREAD_LEVEL);
    gemv_sb_interleaved<<<cores, nullptr, stream>>>(a, x, y, t);
    return aclrtGetLastError(ACL_RT_THREAD_LEVEL);
}
