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
#include "gemv_sb_sparse_panel.h"
#include "gemv_strided_batched_kernel.h"
using namespace AscendC;

template <unsigned K, bool fp32Output, bool unitStride>
static __aicore__ inline void AccumulateTailDot(
    LocalTensor<float> coeff, LocalTensor<float> mat, LocalTensor<float> part, LocalTensor<float> sums,
    LocalTensor<float> folded, unsigned count)
{
    PipeBarrier<PIPE_V>();
    if constexpr (fp32Output || unitStride) {
        Mul(mat, mat, coeff, 64, count, BinaryRepeatParams{1, 1, 1, 8, 8, 0});
    } else {
        for (unsigned col = 0; col < count; ++col)
            Mul(mat[col * K], mat[col * K], coeff, K);
    }
    PipeBarrier<PIPE_V>();
    if constexpr (K == 64) {
        WholeReduceSum(sums, mat, 64, count, 1, 1, 8);
    } else {
        for (unsigned col = 0; col < count; ++col)
            BlockReduceSum(part[col * K / 8], mat[col * K], K / 64, 64, 1, 1, 8);
        PipeBarrier<PIPE_V>();
        BlockReduceSum(folded, part, count * K / 512, 64, 1, 1, 8);
        PipeBarrier<PIPE_V>();
        WholeReduceSum(sums, folded, K / 64, count, 1, 1, K / 512);
    }
    PipeBarrier<PIPE_V>();
}

template <unsigned K>
struct HalfTailColumnsBuffers {
    static constexpr unsigned width = K == 64 ? 16 : 8;
    LocalTensor<half> packed{TPosition::VECCALC, 0, width * K};
    LocalTensor<half> rx{TPosition::VECCALC, 32768, 6152};
    LocalTensor<half> logical{TPosition::VECCALC, 45120, 2048};
    LocalTensor<half> edges{TPosition::VECCALC, 49216, 256};
    LocalTensor<float> coeff{TPosition::VECCALC, 49728, 2048};
    LocalTensor<float> mat{TPosition::VECCALC, 57920, width * K};
    LocalTensor<float> part{TPosition::VECCALC, 123456, 2048};
    LocalTensor<float> sums{TPosition::VECCALC, 131648, 64};
    LocalTensor<float> tail{TPosition::VECCALC, 131904, 64};
    LocalTensor<float> folded{TPosition::VECCALC, 132160, 256};
    LocalTensor<float> original{TPosition::VECCALC, 133184, 64};
    LocalTensor<int32_t> ix{TPosition::VECCALC, 133440, 2048};
    LocalTensor<int32_t> ie{TPosition::VECCALC, 141632, 64};
    LocalTensor<int32_t> iy{TPosition::VECCALC, 141888, 64};
    LocalTensor<half> old{TPosition::VECCALC, 142144, 64};
    LocalTensor<half> dense{TPosition::VECCALC, 142272, 64};
    LocalTensor<half> round{TPosition::VECCALC, 142400, 64};
    LocalTensor<half> expanded{TPosition::VECCALC, 142528, 1024};
};

template <unsigned K, class I>
static __aicore__ inline void BuildHalfTailColumnsOffsets(
    const GemvStridedBatchedTilingData& t, HalfTailColumnsBuffers<K>& buffers, unsigned dy, unsigned count)
{
    if (t.beta != 0) {
        ArithProgression(buffers.iy, t.incy < 0 ? int32_t((count - 1) * dy * 2) : 0, int32_t(t.incy * 2), count);
        PipeBarrier<PIPE_V>();
        Gather(buffers.dense, buffers.old, buffers.iy.template ReinterpretCast<uint32_t>(), 0, count);
        PipeBarrier<PIPE_V>();
        Cast(buffers.original, buffers.dense.template ReinterpretCast<I>(), RoundMode::CAST_NONE, count);
        PipeBarrier<PIPE_V>();
        if (t.beta != 1) {
            Muls(buffers.original, buffers.original, t.beta, count);
            PipeBarrier<PIPE_V>();
        }
        Axpy(buffers.original, buffers.sums, t.alpha, count);
        PipeBarrier<PIPE_V>();
        Cast(buffers.round.template ReinterpretCast<I>(), buffers.original, RoundMode::CAST_RINT, count);
    } else {
        if (t.alpha != 1) {
            Muls(buffers.sums, buffers.sums, t.alpha, count);
            PipeBarrier<PIPE_V>();
        }
        Cast(buffers.round.template ReinterpretCast<I>(), buffers.sums, RoundMode::CAST_RINT, count);
    }
    PipeBarrier<PIPE_V>();
    if (t.incy < 0) {
        ArithProgression(buffers.iy, int32_t((count - 1) * 2), -2, count);
        PipeBarrier<PIPE_V>();
        Gather(buffers.dense, buffers.round, buffers.iy.template ReinterpretCast<uint32_t>(), 0, count);
        PipeBarrier<PIPE_V>();
    }
    auto ordered = t.incy < 0 ? buffers.dense : buffers.round;
    Brcb(buffers.expanded, ordered, (count + 7) / 8, BrcbRepeatParams{1, 8});
    SetFlag<HardEvent::V_MTE3>(EVENT_ID2);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID2);
}

template <unsigned K, class I, bool unitStride>
static __aicore__ inline void AccumulateHalfTailColumnsLanes(HalfTailColumnsBuffers<K>& buffers)
{
    PipeBarrier<PIPE_V>();
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    if constexpr (unitStride) {
        Cast(buffers.coeff, buffers.rx.template ReinterpretCast<I>(), RoundMode::CAST_NONE, K);
    } else {
        Gather(buffers.logical, buffers.rx, buffers.ix.template ReinterpretCast<uint32_t>(), 0, K);
        PipeBarrier<PIPE_V>();
        Cast(buffers.coeff, buffers.logical.template ReinterpretCast<I>(), RoundMode::CAST_NONE, K);
    }
    WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
}

struct HalfTailColumnsLayout {
    unsigned b;
    unsigned begin;
    unsigned end;
};

static __aicore__ inline HalfTailColumnsLayout MakeHalfTailColumnsLayout(const GemvStridedBatchedTilingData & t)
{
    const unsigned b = GetBlockIdx() % t.batchCount;
    const unsigned worker = GetBlockIdx() / t.batchCount;
    const unsigned workers = (GetBlockNum() - 1 - b) / t.batchCount + 1;
    const unsigned begin = t.n * worker / workers;
    const unsigned end = t.n * (worker + 1) / workers;
    return {b, begin, end};
}

template <unsigned K, class I, bool fp32Output, bool unitStride>
static __aicore__ inline void AccumulateHalfTailColumnsEdgeLanes(
    HalfTailColumnsBuffers<K>& buffers, float last, unsigned count)
{
    SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
    Cast(buffers.mat, buffers.packed.template ReinterpretCast<I>(), RoundMode::CAST_NONE, K * count);
    Gather(buffers.logical, buffers.edges, buffers.ie.template ReinterpretCast<uint32_t>(), 0, count);
    PipeBarrier<PIPE_V>();
    Cast(buffers.tail, buffers.logical.template ReinterpretCast<I>(), RoundMode::CAST_NONE, count);
    AccumulateTailDot<K, fp32Output, unitStride>(
        buffers.coeff, buffers.mat, buffers.part, buffers.sums, buffers.folded, count);
    Axpy(buffers.sums, buffers.tail, last, count);
    PipeBarrier<PIPE_V>();
}

template <unsigned K, class I>
__aicore__ inline float GetHalfTailScalar(const GemvStridedBatchedTilingData& t, HalfTailColumnsBuffers<K>& buffers,
    unsigned dx)
{
    const unsigned lastIndex = t.incx < 0 ? 0 : K * dx;
    if constexpr (std::is_same<I, bfloat16_t>::value) {
        union {
            uint32_t bits;
            float value;
        } scalar;
        scalar.bits = uint32_t(buffers.rx.template ReinterpretCast<uint16_t>().GetValue(lastIndex)) << 16;
        return scalar.value;
    } else
        return float(buffers.rx.GetValue(lastIndex));
}

template <unsigned K, class I, bool fp32Output>
__aicore__ inline void WriteHalfTailTile(const GemvStridedBatchedTilingData& t, HalfTailColumnsBuffers<K>& buffers,
    GM_ADDR dest, unsigned batch, unsigned first, unsigned count, unsigned dy)
{
    if constexpr (fp32Output) {
        auto result = buffers.expanded.template ReinterpretCast<float>();
        Brcb(result, buffers.sums, (count + 7) / 8, BrcbRepeatParams{1, 8});
        SetFlag<HardEvent::V_MTE3>(EVENT_ID2);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID2);
        auto output = gemv_sb::BindGlobalTensor<float>(dest);
        DataCopyPad(
            output[uint64_t(batch) * t.stridey + first * dy], result,
            DataCopyExtParams{uint16_t(count), 4, 0, (dy - 1) * 4, 0});
    } else {
        auto y = gemv_sb::BindGlobalTensor<half>(dest);
        const unsigned phys = t.incy < 0 ? t.n - first - count : first;
        BuildHalfTailColumnsOffsets<K, I>(t, buffers, dy, count);
        DataCopyPad(
            y[uint64_t(batch) * t.stridey + phys * dy], buffers.expanded,
            DataCopyExtParams{uint16_t(count), 2, 0, (dy - 1) * 2, 0});
    }
}

template <unsigned K, class I = half, bool fp32Output = false, bool unitStride = false>
__aicore__ inline void HalfTailColumns(GM_ADDR ma, GM_ADDR ve, GM_ADDR dest, const GemvStridedBatchedTilingData& t)
{
    TPipe pipe;
    constexpr unsigned M = K + 1;
    constexpr unsigned width = K == 64 ? 16 : 8;
    auto a = gemv_sb::BindGlobalTensor<half>(ma);
    auto x = gemv_sb::BindGlobalTensor<half>(ve);
    auto y = gemv_sb::BindGlobalTensor<half>(dest);
    HalfTailColumnsBuffers<K> buffers;
    const auto layout = MakeHalfTailColumnsLayout(t);
    if (layout.begin >= layout.end)
        return;
    const unsigned dx = t.incx < 0 ? -t.incx : t.incx;
    const unsigned dy = t.incy < 0 ? -t.incy : t.incy;
    const unsigned xspan = K * dx + 1;
    DataCopyPadExtParams<half> hp{false, 0, 0, 0};
    DataCopyPad(buffers.rx, x[uint64_t(layout.b) * t.stridex], DataCopyExtParams{1, xspan * 2, 0, 0, 0}, hp);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
    if constexpr (!unitStride)
        ArithProgression(buffers.ix, t.incx < 0 ? int32_t(K * dx * 2) : 0, int32_t(t.incx * 2), K);
    ArithProgression(buffers.ie, 0, 32, width);
    AccumulateHalfTailColumnsLanes<K, I, unitStride>(buffers);
    const float last = GetHalfTailScalar<K, I>(t, buffers, dx);
    for (unsigned first = layout.begin; first < layout.end; first += width) {
        const unsigned count = layout.end - first < width ? layout.end - first : width;
        const uint64_t addr = uint64_t(layout.b) * t.strideA + uint64_t(first) * M;
        const unsigned phys = t.incy < 0 ? t.n - first - count : first;
        const unsigned span = (count - 1) * dy + 1;
        DataCopyPad(buffers.packed, a[addr], DataCopyExtParams{uint16_t(count), K * 2, 2, 0, 0}, hp);
        DataCopyPad(buffers.edges, a[addr + K], DataCopyExtParams{uint16_t(count), 2, K * 2, 0, 0}, hp);
        if (t.beta != 0)
            DataCopyPad(
                buffers.old, y[uint64_t(layout.b) * t.stridey + phys * dy], DataCopyExtParams{1, span * 2, 0, 0, 0},
                hp);
        AccumulateHalfTailColumnsEdgeLanes<K, I, fp32Output, unitStride>(buffers, last, count);
        WriteHalfTailTile<K, I, fp32Output>(t, buffers, dest, layout.b, first, count, dy);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID2);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
        SetFlag<HardEvent::V_MTE2>(EVENT_ID2);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
    }
}
// Pad all 65-term columns in one matrix DMA and update adjacent batches together.
template <class Input, class Output>
static __aicore__ inline void BuildTailDotMaps(LocalTensor<int32_t> map, LocalTensor<int32_t> xIndex)
{
    if constexpr (sizeof(Input) == 4)
        ArithProgression(xIndex, 0, 256, 65);
    ArithProgression(map, 0, 9363, 128);
    PipeBarrier<PIPE_V>();
    ShiftRight(map, map, 16, 128);
    PipeBarrier<PIPE_V>();
    Muls(map, map, int32_t(sizeof(Output)), 128);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
}

template <class Input, class Output>
struct BatchedDot65Buffers {
    static constexpr unsigned pitch = sizeof(Input) == 4 ? 72 : 80;
    static constexpr unsigned maxCols = 16;
    LocalTensor<Input> raw{TPosition::VECCALC, 0, 2 * maxCols * pitch};
    LocalTensor<Input> input{TPosition::VECCALC, 5120, 2 * pitch};
    LocalTensor<float> product{TPosition::VECCALC, 5632, 2 * maxCols * pitch};
    LocalTensor<float> weights{TPosition::VECCALC, 15872, 2 * pitch};
    LocalTensor<float> sums{TPosition::VECCALC, 16512, 32};
    LocalTensor<float> tails{TPosition::VECCALC, 16640, 32};
    LocalTensor<int32_t> tailIndex{TPosition::VECCALC, 16768, 32};
    LocalTensor<int32_t> map{TPosition::VECCALC, 16896, 128};
    LocalTensor<Output> rounded{TPosition::VECCALC, 17408, 32};
    LocalTensor<Output> window{TPosition::VECCALC, 17536, 256};
};

template <class Input, class Output>
static __aicore__ inline void ReduceBatchedDot65Tile(
    BatchedDot65Buffers<Input, Output>& buffers, unsigned count, unsigned n, LocalTensor<float> sparseX,
    LocalTensor<int32_t> xIndex)
{
    constexpr unsigned pitch = sizeof(Input) == 4 ? 72 : 80;
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    ArithProgression(buffers.tailIndex, 256, int32_t(pitch * 4), n * count);
    BuildTailDotMaps<Input, Output>(buffers.map, xIndex);
    if constexpr (sizeof(Input) == 4) {
        for (unsigned j = 0; j < count; ++j)
            Gather(buffers.weights[j * pitch], sparseX[j * 4104], xIndex.ReinterpretCast<uint32_t>(), 0, 65);
    } else {
        Cast(buffers.product, buffers.raw, RoundMode::CAST_NONE, count * n * pitch);
        Cast(buffers.weights, buffers.input, RoundMode::CAST_NONE, count * pitch);
    }
    PipeBarrier<PIPE_V>();
    for (unsigned j = 0; j < count; ++j) {
        const unsigned off = j * n * pitch;
        Mul(buffers.product[off], buffers.product[off], buffers.weights[j * pitch], 64, n,
            BinaryRepeatParams{1, 1, 1, pitch / 8, pitch / 8, 0});
        Mul(buffers.product[off + 64], buffers.product[off + 64], buffers.weights[j * pitch + 64], 1, n,
            BinaryRepeatParams{1, 1, 1, pitch / 8, pitch / 8, 0});
    }
    PipeBarrier<PIPE_V>();
    WholeReduceSum(buffers.sums, buffers.product, 64, count * n, 1, 1, pitch / 8);
    Gather(buffers.tails, buffers.product, buffers.tailIndex.template ReinterpretCast<uint32_t>(), 0, count * n);
    PipeBarrier<PIPE_V>();
    Add(buffers.sums, buffers.sums, buffers.tails, count * n);
    PipeBarrier<PIPE_V>();
}

template <class Input, class Output>
static __aicore__ inline void GatherBatchedDot65Lanes(
    BatchedDot65Buffers<Input, Output>& buffers, unsigned length,
    LocalTensor<std::conditional_t<sizeof(Output) == 2, half, float>>& values,
    LocalTensor<std::conditional_t<sizeof(Output) == 2, half, float>>& target)
{
    constexpr uint64_t low = 0x8102040810204081ULL;
    constexpr uint64_t high = 0x4081020408102040ULL;
    for (unsigned pos = 0; pos < length; pos += 64) {
        const unsigned rem = length - pos;
        uint64_t mask[2] = {pos ? high : low, 0};
        if (rem < 64)
            mask[0] &= (uint64_t(1) << rem) - 1;
        Gather(target[pos], values, buffers.map[pos].template ReinterpretCast<uint32_t>(), 0, mask, 1, 8);
    }
    PipeBarrier<PIPE_V>();
}

template <class Input, class Output>
__aicore__ inline void LoadDot65Batches(const GemvStridedBatchedTilingData& t, GlobalTensor<Input>& matrix,
    GlobalTensor<Input>& vector, GlobalTensor<Output>& dest, BatchedDot65Buffers<Input, Output>& buffers,
    LocalTensor<float>& sparseX, unsigned base, unsigned count)
{
    constexpr unsigned pitch = sizeof(Input) == 4 ? 72 : 80;
    const unsigned n = t.n;
    const unsigned length = (n - 1) * 7 + 1;
    const unsigned lanes = 32 / sizeof(Output);
    const unsigned windowPitch = (length + lanes - 1) / lanes * lanes;
    DataCopyPadExtParams<Input> bp{false, 0, 0, Input(0)};
    DataCopyPadExtParams<Output> op{false, 0, 0, Output(0)};
    for (unsigned j = 0; j < count; ++j) {
        if constexpr (sizeof(Input) == 4) {
            DataCopyPad(
                buffers.product[j * n * pitch], matrix[uint64_t(base + j) * t.strideA],
                DataCopyExtParams{uint16_t(n), 260, 0, 0, 0}, bp);
            DataCopyPad(
                sparseX[j * 4104], vector[uint64_t(base + j) * t.stridex], DataCopyExtParams{1, 4097 * 4, 0, 0, 0}, bp);
        } else {
            DataCopyPad(
                buffers.raw[j * n * pitch], matrix[uint64_t(base + j) * t.strideA],
                DataCopyExtParams{uint16_t(n), 130, 0, 0, 0}, bp);
            DataCopyPad(
                buffers.input[j * pitch], vector[uint64_t(base + j) * t.stridex], DataCopyExtParams{1, 130, 0, 0, 0},
                bp);
            DataCopyPad(
                buffers.window[j * windowPitch], dest[uint64_t(base + j) * t.stridey],
                DataCopyExtParams{1, uint32_t(length * sizeof(Output)), 0, 0, 0}, op);
        }
    }
}

template <class Input, class Output>
__aicore__ inline void GatherDot65Batch(BatchedDot65Buffers<Input, Output>& buffers, unsigned j, unsigned n)
{
    ArithProgression(buffers.tailIndex, int32_t(j * n * 4), 4, n);
    PipeBarrier<PIPE_V>();
    Gather(buffers.tails, buffers.sums, buffers.tailIndex.template ReinterpretCast<uint32_t>(), 0, n);
    PipeBarrier<PIPE_V>();
}

template <class Input, class Output>
__aicore__ inline void BatchedDot65(GM_ADDR a, GM_ADDR x, GM_ADDR y, const GemvStridedBatchedTilingData& t)
{
    using Bits = std::conditional_t<sizeof(Output) == 2, half, float>;
    TPipe pipe;
    auto matrix = gemv_sb::BindGlobalTensor<Input>(a);
    auto vector = gemv_sb::BindGlobalTensor<Input>(x);
    auto dest = gemv_sb::BindGlobalTensor<Output>(y);
    BatchedDot65Buffers<Input, Output> buffers;
    const unsigned base = 2 * GetBlockIdx();
    const unsigned count = (uint32_t(t.batchCount) - base < 2 ? 1U : 2U);
    const unsigned n = t.n;
    const unsigned length = (n - 1) * 7 + 1;
    const unsigned lanes = 32 / sizeof(Output);
    const unsigned windowPitch = (length + lanes - 1) / lanes * lanes;
    LocalTensor<float> sparseX(TPosition::VECCALC, 20000, 2 * 4104);
    LocalTensor<float> expanded(TPosition::VECCALC, 52992, 128);
    LocalTensor<int32_t> xIndex(TPosition::VECCALC, 53504, 72);
    LoadDot65Batches(t, matrix, vector, dest, buffers, sparseX, base, count);
    ReduceBatchedDot65Tile<Input, Output>(buffers, count, n, sparseX, xIndex);
    for (unsigned j = 0; j < count; ++j) {
        // Align every batch of reduced outputs before using vector gather.
        GatherDot65Batch(buffers, j, n);
        auto values = buffers.tails.template ReinterpretCast<Bits>();
        if constexpr (sizeof(Output) == 2) {
            Cast(buffers.rounded, buffers.tails, RoundMode::CAST_RINT, n);
            PipeBarrier<PIPE_V>();
            values = buffers.rounded.template ReinterpretCast<Bits>();
        }
        if constexpr (sizeof(Input) == 4) {
            Brcb(expanded, buffers.tails, (n + 7) / 8, BrcbRepeatParams{1, 8});
            SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
            DataCopyPad(
                dest[uint64_t(base + j) * t.stridey], expanded.template ReinterpretCast<Output>(),
                DataCopyExtParams{uint16_t(n), 4, 0, uint32_t((t.incy - 1) * 4), 0});
            SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
            continue;
        }
        auto target = buffers.window[j * windowPitch].template ReinterpretCast<Bits>();
        GatherBatchedDot65Lanes<Input, Output>(buffers, length, values, target);
    }
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    if constexpr (sizeof(Input) != 4)
        for (unsigned j = 0; j < count; ++j)
            DataCopyPad(
                dest[uint64_t(base + j) * t.stridey], buffers.window[j * windowPitch],
                DataCopyExtParams{1, uint32_t(length * sizeof(Output)), 0, 0, 0});
}

// Group columns with matched GM alignment. Accumulate independent column sums in UB.
// A complete 64-row FP16 panel fits in UB. Keep the dot products in FP32 and
// scatter only the 64 output elements, preserving every gap in the BLAS vector.
template <class Output>
static __aicore__ inline void GatherStridedRows(
    const GemvStridedBatchedTilingData& t, uint32_t batch, GlobalTensor<half>& mat, GlobalTensor<half>& vec,
    GlobalTensor<Output>& out)
{
    LocalTensor<half> raw(TPosition::VECCALC, 0, 2048);
    LocalTensor<half> strided(TPosition::VECCALC, 4096, 512);
    LocalTensor<half> packed(TPosition::VECCALC, 5120, 32);
    LocalTensor<float> rows(TPosition::VECCALC, 8192, 2048);
    LocalTensor<float> x32(TPosition::VECCALC, 16384, 32);
    LocalTensor<float> weights(TPosition::VECCALC, 16512, 256);
    LocalTensor<int32_t> index(TPosition::VECCALC, 17664, 32);
    LocalTensor<Output> converted(TPosition::VECCALC, 17920, 64);
    LocalTensor<Output> expanded(TPosition::VECCALC, 18176, 64 * 32 / sizeof(Output));
    DataCopyPad(
        raw, mat[uint64_t(batch) * t.strideA], DataCopyExtParams{1, 4096, 0, 0, 0},
        DataCopyPadExtParams<half>{false, 0, 0, half(0)});
    DataCopyPad(
        strided, vec[uint64_t(batch) * t.stridex], DataCopyExtParams{32, 2, uint32_t((-t.incx - 1) * 2), 0, 0},
        DataCopyPadExtParams<half>{false, 0, 0, half(0)});
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    ArithProgression(index, 31 * 32, -32, 32);
    PipeBarrier<PIPE_V>();
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    Gather(packed, strided, index.ReinterpretCast<uint32_t>(), 0, 32);
    Cast(rows, raw, RoundMode::CAST_NONE, 2048);
    PipeBarrier<PIPE_V>();
    Cast(x32, packed, RoundMode::CAST_NONE, 32);
    PipeBarrier<PIPE_V>();
    Brcb(weights, x32, 4, BrcbRepeatParams{1, 8});
    PipeBarrier<PIPE_V>();
    Mul(rows, rows, weights, 64, 32, BinaryRepeatParams{1, 1, 0, 8, 8, 1});
    PipeBarrier<PIPE_V>();
    for (unsigned size = 1024; size >= 64; size /= 2) {
        Add(rows, rows, rows[size], size);
        PipeBarrier<PIPE_V>();
    }
    if constexpr (sizeof(Output) == 2) {
        Cast(converted, rows, RoundMode::CAST_RINT, 64);
        PipeBarrier<PIPE_V>();
        Brcb(expanded, converted, 8, BrcbRepeatParams{1, 8});
    } else
        Brcb(expanded, rows, 8, BrcbRepeatParams{1, 8});
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    DataCopyPad(
        out[uint64_t(batch) * t.stridey], expanded,
        DataCopyExtParams{64, sizeof(Output), 0, uint32_t((t.incy - 1) * sizeof(Output)), 0});
}

template <class Output>
__aicore__ inline void StridedRows64(GM_ADDR a, GM_ADDR x, GM_ADDR y, const GemvStridedBatchedTilingData& t)
{
    TPipe pipe;
    const uint32_t batch = GetBlockIdx();
    GlobalTensor<half> mat;
    GlobalTensor<half> vec;
    GlobalTensor<Output> out;
    mat.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(a));
    vec.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(x));
    out.SetGlobalBuffer(reinterpret_cast<__gm__ Output*>(y));
    GatherStridedRows<Output>(t, batch, mat, vec, out);
}
// Load complete transposed columns. Pad only their final lane for a 1023-term dot.
static __aicore__ inline void ReduceBfloatColumnGroup(
    LocalTensor<bfloat16_t>& raw, LocalTensor<float> fp, LocalTensor<float> weights, LocalTensor<float> partial,
    unsigned count)
{
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    Cast(fp, raw, RoundMode::CAST_NONE, count * 1024);
    PipeBarrier<PIPE_V>();
    const unsigned aCount = count < 8 ? count : 8;
    Mul(fp, fp, weights, aCount * 1024);
    if (count > 8)
        Mul(fp[8192], fp[8192], weights, (count - 8) * 1024);
    PipeBarrier<PIPE_V>();
    WholeReduceSum(partial, fp, 64, aCount * 16, 1, 1, 8);
    if (count > 8)
        WholeReduceSum(partial[128], fp[8192], 64, (count - 8) * 16, 1, 1, 8);
    PipeBarrier<PIPE_V>();
}

struct BfloatLongDotBuffers {
    LocalTensor<bfloat16_t> rawTail{TPosition::VECCALC, 134400, 256};
    LocalTensor<bfloat16_t> tailX{TPosition::VECCALC, 134912, 16};
    LocalTensor<bfloat16_t> packedTail{TPosition::VECCALC, 134944, 16};
    LocalTensor<float> wt{TPosition::VECCALC, 135040, 8};
    LocalTensor<float> replicated{TPosition::VECCALC, 135104, 64};
    LocalTensor<float> tailProduct{TPosition::VECCALC, 135360, 16};
    LocalTensor<int32_t> tailOffsets{TPosition::VECCALC, 135424, 16};
};

static __aicore__ inline void AccumulateBfloatLongDotLanes(
    LocalTensor<float>& result, bool extra, BfloatLongDotBuffers& buffers, unsigned count)
{
    if (extra) {
        Gather(
            buffers.packedTail.ReinterpretCast<half>(), buffers.rawTail.ReinterpretCast<half>(),
            buffers.tailOffsets.ReinterpretCast<uint32_t>(), 0, count);
        PipeBarrier<PIPE_V>();
        Cast(buffers.tailProduct, buffers.packedTail, RoundMode::CAST_NONE, count);
        PipeBarrier<PIPE_V>();
        Mul(buffers.tailProduct, buffers.tailProduct, buffers.replicated, count, 1,
            BinaryRepeatParams{1, 1, 0, 8, 8, 0});
        PipeBarrier<PIPE_V>();
        Add(result, result, buffers.tailProduct, count);
        PipeBarrier<PIPE_V>();
    }
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
}

static __aicore__ inline void GatherBfloatLongDotLanes(
    LocalTensor<bfloat16_t>& xraw, LocalTensor<float>& weights, bool extra, BfloatLongDotBuffers& buffers)
{
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
    Cast(weights, xraw, RoundMode::CAST_NONE, 1024);
    PipeBarrier<PIPE_V>();
    if (extra) {
        Cast(buffers.wt, buffers.tailX, RoundMode::CAST_NONE, 1);
        PipeBarrier<PIPE_V>();
        Brcb(buffers.replicated, buffers.wt, 1, BrcbRepeatParams{1, 8});
        PipeBarrier<PIPE_V>();
    }
    for (unsigned m = 1024; m < 8192; m *= 2) {
        Muls(weights[m], weights, 1.0f, m);
        PipeBarrier<PIPE_V>();
    }
}

struct BfloatLongDotPartition {
    unsigned k;
    unsigned n;
    unsigned batches;
    unsigned groups;
};

static __aicore__ inline BfloatLongDotPartition MakeBfloatLongDotPartition(const GemvStridedBatchedTilingData & t)
{
    const unsigned k = t.m;
    const unsigned n = t.n;
    const unsigned batches = t.batchCount;
    const unsigned groups = (n + 7) / 8;
    return {k, n, batches, groups};
}

static __aicore__ inline void LoadBfloatColumnGroup(GlobalTensor<bfloat16_t>& mat, LocalTensor<bfloat16_t>& raw,
    BfloatLongDotBuffers& buffers, uint64_t base, unsigned k, unsigned count, unsigned prefix,
    const DataCopyPadExtParams<bfloat16_t>& pad)
{
    const bool extra = k == 1025;
    DataCopyPad(
        raw, mat[base],
        DataCopyExtParams{
            uint16_t(k == 1024 ? 1 : count),
            uint32_t((k == 1024 ? count : 1) * prefix * 2), uint32_t(extra ? 2 : 0), 0, 0},
        pad);
    if (extra)
        DataCopyPad(
            buffers.rawTail, mat[base + 1024],
            DataCopyExtParams{uint16_t(count), 2, 2048, 0, 0},
            DataCopyPadExtParams<bfloat16_t>{false, 0, 0, bfloat16_t(0)});
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
}

static __aicore__ inline void LoadBfloatBatchWeights(const GemvStridedBatchedTilingData& t,
    GlobalTensor<bfloat16_t>& vec, LocalTensor<bfloat16_t>& xraw, BfloatLongDotBuffers& buffers,
    unsigned batch, unsigned prefix, bool extra, const DataCopyPadExtParams<bfloat16_t>& pad)
{
    DataCopyPad(xraw, vec[uint64_t(batch) * t.stridex], DataCopyExtParams{1, prefix * 2, 0, 0, 0}, pad);
    if (extra)
        DataCopyPad(
            buffers.tailX, vec[uint64_t(batch) * t.stridex + 1024], DataCopyExtParams{1, 2, 0, 0, 0},
            DataCopyPadExtParams<bfloat16_t>{false, 0, 0, bfloat16_t(0)});
    SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
}

__aicore__ inline void BfloatLongDot(GM_ADDR a, GM_ADDR x, GM_ADDR y, const GemvStridedBatchedTilingData& t)
{
    TPipe pipe;
    const auto partitioning = MakeBfloatLongDotPartition(t);
    unsigned first = uint64_t(partitioning.groups) * partitioning.batches * GetBlockIdx() / GetBlockNum();
    unsigned end = uint64_t(partitioning.groups) * partitioning.batches * (GetBlockIdx() + 1) / GetBlockNum();
    auto mat = gemv_sb::BindGlobalTensor<bfloat16_t>(a);
    auto vec = gemv_sb::BindGlobalTensor<bfloat16_t>(x);
    auto out = gemv_sb::BindGlobalTensor<float>(y);
    LocalTensor<bfloat16_t> raw(TPosition::VECCALC, 0, 16 * 1024);
    LocalTensor<bfloat16_t> xraw(TPosition::VECCALC, 32768, 1024);
    LocalTensor<float> fp(TPosition::VECCALC, 34816, 16 * 1024);
    LocalTensor<float> weights(TPosition::VECCALC, 100352, 8192);
    LocalTensor<float> partial(TPosition::VECCALC, 133120, 256);
    LocalTensor<float> result(TPosition::VECCALC, 134144, 16);
    const bool extra = partitioning.k == 1025;
    const unsigned prefix = extra ? 1024 : partitioning.k;
    BfloatLongDotBuffers buffers;
    if (extra) {
        ArithProgression(buffers.tailOffsets, 0, 32, 16);
        PipeBarrier<PIPE_V>();
    }
    while (first < end) {
        const unsigned batch = first / partitioning.groups;
        const unsigned col = (first % partitioning.groups) * 8;
        const unsigned limit = (batch + 1) * partitioning.groups;
        const unsigned next = end < limit ? end : limit;
        const unsigned stop = (next - batch * partitioning.groups) * 8 < partitioning.n ?
                                  (next - batch * partitioning.groups) * 8 :
                                  partitioning.n;
        const DataCopyPadExtParams<bfloat16_t> pad{true, 0, uint8_t(1024 - prefix), bfloat16_t(0)};
        LoadBfloatBatchWeights(t, vec, xraw, buffers, batch, prefix, extra, pad);
        for (unsigned j = col; j < stop; j += 16) {
            const unsigned count = stop - j < 16 ? stop - j : 16;
            LoadBfloatColumnGroup(mat, raw, buffers, uint64_t(batch) * t.strideA + uint64_t(j) * partitioning.k,
                partitioning.k, count, prefix, pad);
            if (j == col) {
                GatherBfloatLongDotLanes(xraw, weights, extra, buffers);
            }
            ReduceBfloatColumnGroup(raw, fp, weights, partial, count);
            WholeReduceSum(result, partial, 16, count, 1, 1, 2);
            AccumulateBfloatLongDotLanes(result, extra, buffers, count);
            DataCopyPad(out[uint64_t(batch) * t.stridey + j], result, DataCopyExtParams{1, count * 4, 0, 0, 0});
            SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
            SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        }
        first = next;
    }
}
__aicore__ inline void SparseHalfDot63(GM_ADDR a, GM_ADDR x, GM_ADDR y, const GemvStridedBatchedTilingData& t)
{
    TPipe pipe;
    const unsigned parts = 5;
    const unsigned batch = GetBlockIdx() / parts;
    const unsigned part = GetBlockIdx() % parts;
    const unsigned first = part * 13;
    const unsigned count = 13;
    GlobalTensor<half> mat;
    GlobalTensor<half> vec;
    GlobalTensor<half> out;
    mat.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(a));
    vec.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(x));
    out.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(y));
    LocalTensor<half> raw(TPosition::VECCALC, 0, count * 64);
    LocalTensor<half> xr(TPosition::VECCALC, 2048, 63 * 16);
    LocalTensor<half> xc(TPosition::VECCALC, 4096, 64);
    LocalTensor<float> fp(TPosition::VECCALC, 4352, count * 64);
    LocalTensor<float> w(TPosition::VECCALC, 7936, 64);
    LocalTensor<float> dots(TPosition::VECCALC, 8192, 16);
    LocalTensor<int32_t> index(TPosition::VECCALC, 8448, 64);
    LocalTensor<half> rounded(TPosition::VECCALC, 8704, 16);
    LocalTensor<half> expanded(TPosition::VECCALC, 8960, 256);
    DataCopyPad(
        raw, mat[uint64_t(batch) * t.strideA + uint64_t(first) * 63], DataCopyExtParams{count, 126, 0, 0, 0},
        DataCopyPadExtParams<half>{true, 0, 1, half(0)});
    DataCopyPad(
        xr, vec[uint64_t(batch) * t.stridex], DataCopyExtParams{63, 2, 126, 0, 0},
        DataCopyPadExtParams<half>{false, 0, 0, half(0)});
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    ArithProgression(index, 0, 32, 63);
    Duplicate(xc, half(0), 64);
    PipeBarrier<PIPE_V>();
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    Gather(xc, xr, index.ReinterpretCast<uint32_t>(), 0, 63);
    Cast(fp, raw, RoundMode::CAST_NONE, count * 64);
    PipeBarrier<PIPE_V>();
    Cast(w, xc, RoundMode::CAST_NONE, 64);
    PipeBarrier<PIPE_V>();
    Mul(fp, fp, w, 64, count, BinaryRepeatParams{1, 1, 1, 8, 8, 0});
    PipeBarrier<PIPE_V>();
    WholeReduceSum(dots, fp, 64, count, 1, 1, 8);
    PipeBarrier<PIPE_V>();
    Cast(rounded, dots, RoundMode::CAST_RINT, count);
    PipeBarrier<PIPE_V>();
    Brcb(expanded, rounded, 2, BrcbRepeatParams{1, 8});
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    DataCopyPad(out[uint64_t(batch) * t.stridey + first * 127], expanded, DataCopyExtParams{count, 2, 0, 252, 0});
}
// Convert a contiguous 33-row panel once. Compute the first 32 terms together
// and add the final term before merging the results into the strided output.
template <class Output>
static __aicore__ inline void ScatterPositiveStrideResult(
    unsigned count, unsigned length, LocalTensor<float> products, LocalTensor<float> sums, LocalTensor<float> tails,
    LocalTensor<int32_t> map, LocalTensor<Output>& old, LocalTensor<Output>& rounded)
{
    PipeBarrier<PIPE_V>();
    WholeReduceSum(sums, products, 32, count, 1, 1, 4);
    PipeBarrier<PIPE_V>();
    Add(sums, sums, tails, count);
    PipeBarrier<PIPE_V>();
    using Bits = std::conditional_t<sizeof(Output) == 2, half, float>;
    auto values = sums.template ReinterpretCast<Bits>();
    if constexpr (sizeof(Output) == 2) {
        Cast(rounded, sums, RoundMode::CAST_RINT, count);
        PipeBarrier<PIPE_V>();
        values = rounded.template ReinterpretCast<Bits>();
    }
    for (unsigned offset = 0; offset < length; offset += 64) {
        const unsigned shift = (7 - (offset / 64) % 7) % 7;
        const unsigned remain = length - offset;
        uint64_t mask[2] = {0x8102040810204081ULL << shift, 0};
        if (remain < 64)
            mask[0] &= (uint64_t(1) << remain) - 1;
        Gather(
            old[offset].template ReinterpretCast<Bits>(), values, map[offset].template ReinterpretCast<uint32_t>(), 0,
            mask, 1, 8);
    }
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
}

template <class Input, class Output>
struct PositiveStrideDot33Buffers {
    LocalTensor<Input> raw{TPosition::VECCALC, 0, 128 * 33};
    LocalTensor<Input> xr{TPosition::VECCALC, 8448, 48};
    LocalTensor<float> dense{TPosition::VECCALC, 8704, 128 * 33};
    LocalTensor<float> products{TPosition::VECCALC, 25600, 128 * 32};
    LocalTensor<float> coeff{TPosition::VECCALC, 41984, 64};
    LocalTensor<float> scalar{TPosition::VECCALC, 42240, 64};
    LocalTensor<float> sums{TPosition::VECCALC, 42496, 128};
    LocalTensor<float> tails{TPosition::VECCALC, 43008, 128};
    LocalTensor<int32_t> index{TPosition::VECCALC, 43520, 128 * 32};
    LocalTensor<int32_t> rows{TPosition::VECCALC, 59904, 128 * 32};
    LocalTensor<int32_t> tailIndex{TPosition::VECCALC, 76288, 128};
    LocalTensor<int32_t> map{TPosition::VECCALC, 76800, 896};
    LocalTensor<Output> old{TPosition::VECCALC, 80384, 896};
    LocalTensor<Output> rounded{TPosition::VECCALC, 83968, 128};
};

template <class Input, class Output>
static __aicore__ inline void StorePositiveStrideDot33Output(
    const GemvStridedBatchedTilingData& t, unsigned batch, unsigned first, unsigned count, unsigned length,
    GlobalTensor<Input>& mat, GlobalTensor<Input>& vec, GlobalTensor<Output>& dst)
{
    PositiveStrideDot33Buffers<Input, Output> buffers;
    const uint64_t ybase = uint64_t(batch) * t.stridey + uint64_t(first) * 7;
    DataCopyPad(
        buffers.raw, mat[uint64_t(batch) * t.strideA + uint64_t(first) * 33],
        DataCopyExtParams{1, uint32_t(count * 33 * sizeof(Input)), 0, 0, 0},
        DataCopyPadExtParams<Input>{false, 0, 0, Input(0)});
    DataCopyPad(
        buffers.xr, vec[uint64_t(batch) * t.stridex], DataCopyExtParams{1, 33 * sizeof(Input), 0, 0, 0},
        DataCopyPadExtParams<Input>{false, 0, 0, Input(0)});
    DataCopyPad(
        buffers.old, dst[ybase], DataCopyExtParams{1, uint32_t(length * sizeof(Output)), 0, 0, 0},
        DataCopyPadExtParams<Output>{false, 0, 0, Output(0)});
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    ArithProgression(buffers.index, 0, 1, count * 32);
    ArithProgression(buffers.tailIndex, 128, 132, count);
    ArithProgression(buffers.map, 0, 9363, length);
    PipeBarrier<PIPE_V>();
    ShiftRight(buffers.rows, buffers.index, 5, count * 32);
    ShiftRight(buffers.map, buffers.map, 16, length);
    PipeBarrier<PIPE_V>();
    Add(buffers.index, buffers.index, buffers.rows, count * 32);
    Muls(buffers.map, buffers.map, int32_t(sizeof(Output)), length);
    PipeBarrier<PIPE_V>();
    Muls(buffers.index, buffers.index, 4, count * 32);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    Cast(buffers.dense, buffers.raw, RoundMode::CAST_NONE, count * 33);
    Cast(buffers.coeff, buffers.xr, RoundMode::CAST_NONE, 33);
    PipeBarrier<PIPE_V>();
    Brcb(buffers.scalar, buffers.coeff[32], 1, BrcbRepeatParams{1, 8});
    Muls(buffers.coeff[32], buffers.coeff, 1.0f, 32);
    Gather(buffers.products, buffers.dense, buffers.index.template ReinterpretCast<uint32_t>(), 0, count * 32);
    Gather(buffers.tails, buffers.dense, buffers.tailIndex.template ReinterpretCast<uint32_t>(), 0, count);
    PipeBarrier<PIPE_V>();
    Mul(buffers.products, buffers.products, buffers.coeff, 64, (count + 1) / 2, BinaryRepeatParams{1, 1, 1, 8, 8, 0});
    Mul(buffers.tails, buffers.tails, buffers.scalar, 64, (count + 63) / 64, BinaryRepeatParams{1, 1, 0, 8, 8, 0});
    ScatterPositiveStrideResult<Output>(
        count, length, buffers.products, buffers.sums, buffers.tails, buffers.map, buffers.old, buffers.rounded);
    DataCopyPad(dst[ybase], buffers.old, DataCopyExtParams{1, uint32_t(length * sizeof(Output)), 0, 0, 0});
}

template <class Input, class Output>
__aicore__ inline void PositiveStrideDot33(GM_ADDR a, GM_ADDR x, GM_ADDR y, const GemvStridedBatchedTilingData& t)
{
    TPipe pipe;
    const unsigned block = GetBlockIdx();
    const unsigned batch = block % t.batchCount;
    const unsigned part = block / t.batchCount;
    const unsigned parts = (GetBlockNum() - 1 - batch) / t.batchCount + 1;
    const unsigned first = t.n * part / parts;
    const unsigned stop = t.n * (part + 1) / parts;
    const unsigned count = stop - first;
    const unsigned length = 7 * (count - 1) + 1;
    GlobalTensor<Input> mat;
    GlobalTensor<Input> vec;
    GlobalTensor<Output> dst;
    mat.SetGlobalBuffer(reinterpret_cast<__gm__ Input*>(a));
    vec.SetGlobalBuffer(reinterpret_cast<__gm__ Input*>(x));
    dst.SetGlobalBuffer(reinterpret_cast<__gm__ Output*>(y));
    StorePositiveStrideDot33Output<Input, Output>(t, batch, first, count, length, mat, vec, dst);
}
// Scale four BF16 columns together and reverse their FP32 outputs into every third lane.
static __aicore__ inline void MakeReverseScaleMap(unsigned rows, unsigned span, LocalTensor<int32_t> index)
{
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    ArithProgression(index, 0, 21846, span);
    PipeBarrier<PIPE_V>();
    ShiftRight(index, index, 16, span);
    PipeBarrier<PIPE_V>();
    Muls(index, index, -4, span);
    PipeBarrier<PIPE_V>();
    Adds(index, index, int32_t((rows - 1) * 4), span);
    PipeBarrier<PIPE_V>();
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
}

static __aicore__ inline void AccumulateBfloatScaleReverse3Lanes(
    unsigned span, unsigned count, LocalTensor<float> fp, LocalTensor<float>& old, LocalTensor<float> expanded,
    LocalTensor<float> weights, LocalTensor<float> repeat, LocalTensor<int32_t> index)
{
    constexpr unsigned srcPitch = GEMV_SB_SCALE_ROWS;
    constexpr unsigned dstPitch = 3 * srcPitch;
    PipeBarrier<PIPE_V>();
    Brcb(repeat, weights, 1, BrcbRepeatParams{1, 8});
    PipeBarrier<PIPE_V>();
    const uint64_t thirds[3] = {0x9249249249249249ULL, 0x4924924924924924ULL, 0x2492492492492492ULL};
    for (unsigned j = 0; j < count; ++j) {
        auto values = fp[j * srcPitch];
        Mul(values, values, repeat[j * 8], 64, 16, BinaryRepeatParams{1, 1, 0, 8, 8, 0});
        PipeBarrier<PIPE_V>();
        Gather(expanded, values, index.ReinterpretCast<uint32_t>(), 0, span);
        PipeBarrier<PIPE_V>();
        for (unsigned ph = 0; ph < 3; ++ph) {
            uint64_t mask[2] = {thirds[ph], 0};
            const unsigned offset = ph * 64;
            Adds(
                old[j * dstPitch + offset], expanded[offset], 0.f, mask, (span - offset + 191) / 192,
                UnaryRepeatParams{1, 1, 24, 24});
        }
        PipeBarrier<PIPE_V>();
    }
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
}

__aicore__ inline void BfloatScaleReverse3(GM_ADDR a, GM_ADDR x, GM_ADDR y, const GemvStridedBatchedTilingData& t)
{
    TPipe pipe;
    const unsigned rows = t.m;
    const unsigned span = 3 * (rows - 1) + 1;
    constexpr unsigned group = GEMV_SB_SCALE_BATCH_TILE;
    constexpr unsigned srcPitch = GEMV_SB_SCALE_ROWS;
    constexpr unsigned dstPitch = 3 * srcPitch;
    const uint32_t inputGap = srcPitch / 16 - (rows + 15) / 16;
    const uint32_t outputGap = dstPitch / 8 - (span + 7) / 8;
    const unsigned batch = GetBlockIdx() * group;
    const unsigned count = uint32_t(t.batchCount) - batch < group ? uint32_t(t.batchCount) - batch : group;
    GlobalTensor<bfloat16_t> mat;
    GlobalTensor<bfloat16_t> vec;
    GlobalTensor<float> dst;
    mat.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(a));
    vec.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(x));
    dst.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(y));
    LocalTensor<bfloat16_t> raw(TPosition::VECCALC, 0, group * srcPitch);
    LocalTensor<bfloat16_t> vx(TPosition::VECCALC, 8192, 16);
    LocalTensor<float> fp(TPosition::VECCALC, 8448, group * srcPitch);
    LocalTensor<float> old(TPosition::VECCALC, 24832, group * dstPitch);
    LocalTensor<float> expanded(TPosition::VECCALC, 73984, dstPitch);
    LocalTensor<float> weights(TPosition::VECCALC, 86272, 8);
    LocalTensor<float> repeat(TPosition::VECCALC, 86304, 64);
    LocalTensor<int32_t> index(TPosition::VECCALC, 86560, dstPitch);
    DataCopyPad(
        vx, vec[batch], DataCopyExtParams{1, count * 2, 0, 0, 0},
        DataCopyPadExtParams<bfloat16_t>{false, 0, 0, bfloat16_t(0)});
    DataCopyPad(
        raw, mat[uint64_t(batch) * t.strideA],
        DataCopyExtParams{uint16_t(count), rows * 2, uint32_t((t.strideA - rows) * 2), inputGap, 0},
        DataCopyPadExtParams<bfloat16_t>{false, 0, 0, bfloat16_t(0)});
    DataCopyPad(
        old, dst[uint64_t(batch) * t.stridey],
        DataCopyExtParams{uint16_t(count), span * 4, uint32_t((t.stridey - span) * 4), outputGap, 0},
        DataCopyPadExtParams<float>{false, 0, 0, 0});
    MakeReverseScaleMap(rows, span, index);
    Cast(weights, vx, RoundMode::CAST_NONE, count);
    Cast(fp, raw, RoundMode::CAST_NONE, count * srcPitch);
    AccumulateBfloatScaleReverse3Lanes(span, count, fp, old, expanded, weights, repeat, index);
    DataCopyPad(
        dst[uint64_t(batch) * t.stridey], old,
        DataCopyExtParams{uint16_t(count), span * 4, outputGap, uint32_t((t.stridey - span) * 4), 0});
}
__aicore__ inline void BfloatUnitColumn(GM_ADDR a, GM_ADDR x, GM_ADDR y, const GemvStridedBatchedTilingData& t)
{
    TPipe pipe;
    const unsigned b = GetBlockIdx();
    GlobalTensor<bfloat16_t> mat;
    GlobalTensor<bfloat16_t> vec;
    GlobalTensor<bfloat16_t> out;
    mat.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(a));
    vec.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(x));
    out.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(y));
    LocalTensor<bfloat16_t> raw(TPosition::VECCALC, 0, 1024);
    LocalTensor<bfloat16_t> scalar(TPosition::VECCALC, 2048, 16);
    LocalTensor<float> fp(TPosition::VECCALC, 2080, 1024);
    LocalTensor<float> w(TPosition::VECCALC, 6176, 8);
    LocalTensor<float> block(TPosition::VECCALC, 6208, 64);
    const DataCopyPadExtParams<bfloat16_t> pad{false, 0, 0, bfloat16_t(0)};
    DataCopyPad(raw, mat[uint64_t(b) * t.strideA], DataCopyExtParams{1, uint32_t(t.m * 2), 0, 0, 0}, pad);
    DataCopyPad(scalar, vec[uint64_t(b) * t.stridex], DataCopyExtParams{1, 2, 0, 0, 0}, pad);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    Cast(fp, raw, RoundMode::CAST_NONE, t.m);
    Cast(w, scalar, RoundMode::CAST_NONE, 1);
    PipeBarrier<PIPE_V>();
    Brcb(block, w, 1, BrcbRepeatParams{1, 8});
    PipeBarrier<PIPE_V>();
    Mul(fp, fp, block, 64, 16, BinaryRepeatParams{1, 1, 0, 8, 8, 0});
    PipeBarrier<PIPE_V>();
    Cast(raw, fp, RoundMode::CAST_RINT, t.m);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    DataCopyPad(out[uint64_t(b) * t.stridey], raw, DataCopyExtParams{1, uint32_t(t.m * 2), 0, 0, 0});
}
namespace {
__aicore__ inline void PairedTailDot(GM_ADDR a, GM_ADDR x, GM_ADDR y, const GemvStridedBatchedTilingData& t)
{
    if (t.dtype == 0) {
        BatchedDot65<half, half>(a, x, y, t);
    } else if (t.dtype == 2) {
        BatchedDot65<half, float>(a, x, y, t);
    } else if (t.dtype == 3) {
        BatchedDot65<bfloat16_t, bfloat16_t>(a, x, y, t);
    } else {
        BatchedDot65<bfloat16_t, float>(a, x, y, t);
    }
}

__aicore__ inline void ShortTailDot(GM_ADDR a, GM_ADDR x, GM_ADDR y, const GemvStridedBatchedTilingData& t)
{
    if (t.dtype == 4) {
        HalfTailColumns<64, bfloat16_t, true, true>(a, x, y, t);
    } else if (t.dtype == 3 && t.panelMode == GemvPanelMode::ContiguousTailInput) {
        HalfTailColumns<64, bfloat16_t, false, true>(a, x, y, t);
    } else if (t.dtype == 3) {
        HalfTailColumns<64, bfloat16_t>(a, x, y, t);
    } else {
        HalfTailColumns<64>(a, x, y, t);
    }
}
} // namespace

extern "C" __global__ __aicore__ void gemv_sb_half_tail_columns(
    GM_ADDR a, GM_ADDR x, GM_ADDR y, GemvStridedBatchedTilingData t)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    switch (t.panelMode) {
        case GemvPanelMode::SingleBfloatColumn:
            if (t.dtype == 4) {
                BfloatScaleReverse3(a, x, y, t);
            } else {
                BfloatUnitColumn(a, x, y, t);
            }
            break;
        case GemvPanelMode::LongBfloatDot:
            BfloatLongDot(a, x, y, t);
            break;
        case GemvPanelMode::SparseHalfDot:
            SparseHalfDot63(a, x, y, t);
            break;
        case GemvPanelMode::StridedRowDot:
            if (t.dtype == 0) {
                StridedRows64<half>(a, x, y, t);
            } else {
                StridedRows64<float>(a, x, y, t);
            }
            break;
        case GemvPanelMode::PositiveStrideDot:
            if (t.dtype == 2) {
                PositiveStrideDot33<half, float>(a, x, y, t);
            } else {
                PositiveStrideDot33<bfloat16_t, bfloat16_t>(a, x, y, t);
            }
            break;
        case GemvPanelMode::GatheredFloatDot:
            gemv_sb::SparsePanel<float, float, true>(a, x, y, t);
            break;
        case GemvPanelMode::PairedTailDot:
            PairedTailDot(a, x, y, t);
            break;
        case GemvPanelMode::LongTail:
            HalfTailColumns<2048>(a, x, y, t);
            break;
        default:
            ShortTailDot(a, x, y, t);
            break;
    }
}
aclError LaunchHalfTailColumns(
    uint32_t blocks, void* stream, uint8_t* a, uint8_t* x, uint8_t* y, GemvStridedBatchedTilingData t)
{
    (void)aclrtGetLastError(ACL_RT_THREAD_LEVEL);
    gemv_sb_half_tail_columns<<<blocks, nullptr, stream>>>(a, x, y, t);
    return aclrtGetLastError(ACL_RT_THREAD_LEVEL);
}

struct HalfScaleSparseBuffers {
    LocalTensor<half> input{TPosition::VECCALC, 0, 1024};
    LocalTensor<half> coeff{TPosition::VECCALC, 2048, 16};
    LocalTensor<float> vals{TPosition::VECCALC, 2080, 1024};
    LocalTensor<float> window{TPosition::VECCALC, 6176, 8192};
    LocalTensor<float> values{TPosition::VECCALC, 38944, 8192};
    LocalTensor<int32_t> map{TPosition::VECCALC, 71712, 8192};
};

static __aicore__ inline void BuildHalfScaleSparseOffsets(
    GemvStridedBatchedTilingData& t, GlobalTensor<half>& matrix, GlobalTensor<half>& coefficient,
    GlobalTensor<float> out)
{
    const unsigned job = GetBlockIdx();
    const unsigned b = job / t.slices;
    const unsigned p = job % t.slices;
    const unsigned lo = t.m * p / t.slices;
    const unsigned hi = t.m * (p + 1) / t.slices;
    const unsigned rows = hi - lo;
    const unsigned span = 7 * (rows - 1) + 1;
    HalfScaleSparseBuffers buffers;
    constexpr uint64_t masks[] = {0x8102040810204081ULL, 0x4081020408102040ULL, 0x2040810204081020ULL,
                                  0x1020408102040810ULL, 0x810204081020408ULL,  0x408102040810204ULL,
                                  0x204081020408102ULL};
    const uint64_t dst = uint64_t(b) * t.stridey + (t.m - hi) * 7;
    DataCopyPadExtParams<half> hp{false, 0, 0, 0};
    DataCopyPadExtParams<float> fp{false, 0, 0, 0};
    DataCopyPad(buffers.coeff, coefficient[uint64_t(b) * t.stridex], DataCopyExtParams{1, 2, 0, 0, 0}, hp);
    SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
    DataCopyPad(buffers.input, matrix[uint64_t(b) * t.strideA + lo], DataCopyExtParams{1, rows * 2, 0, 0, 0}, hp);
    DataCopyPad(buffers.window, out[dst], DataCopyExtParams{1, span * 4, 0, 0, 0}, fp);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
    ArithProgression(buffers.map, 0, 9363, span);
    PipeBarrier<PIPE_V>();
    ShiftRight(buffers.map, buffers.map, 16, span);
    PipeBarrier<PIPE_V>();
    Muls(buffers.map, buffers.map, -4, span);
    PipeBarrier<PIPE_V>();
    Adds(buffers.map, buffers.map, int32_t((rows - 1) * 4), span);
    PipeBarrier<PIPE_V>();
    WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
    const float scale = float(buffers.coeff.GetValue(0));
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
    Cast(buffers.vals, buffers.input, RoundMode::CAST_NONE, rows);
    PipeBarrier<PIPE_V>();
    Muls(buffers.vals, buffers.vals, scale, rows);
    PipeBarrier<PIPE_V>();
    Gather(buffers.values, buffers.vals, buffers.map.ReinterpretCast<uint32_t>(), 0, span);
    PipeBarrier<PIPE_V>();
    for (unsigned ph = 0; ph < 7 && ph * 64 < span; ++ph) {
        uint64_t bits[2] = {masks[ph], 0};
        Adds(
            buffers.window[ph * 64], buffers.values[ph * 64], 0.f, bits, (span - ph * 64 + 447) / 448,
            UnaryRepeatParams{1, 1, 56, 56});
    }
    SetFlag<HardEvent::V_MTE3>(EVENT_ID2);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID2);
    DataCopyPad(out[dst], buffers.window, DataCopyExtParams{1, span * 4, 0, 0, 0});
    PipeBarrier<PIPE_ALL>();
}

extern "C" __global__ __aicore__ void gemv_sb_half_scale_sparse(
    GM_ADDR a, GM_ADDR x, GM_ADDR y, GemvStridedBatchedTilingData t)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    GlobalTensor<half> matrix;
    GlobalTensor<half> coefficient;
    GlobalTensor<float> out;
    matrix.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(a));
    coefficient.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(x));
    out.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(y));
    BuildHalfScaleSparseOffsets(t, matrix, coefficient, out);
}
aclError LaunchHalfScaleSparse(
    uint32_t blocks, void* stream, uint8_t* a, uint8_t* x, uint8_t* y, GemvStridedBatchedTilingData t)
{
    (void)aclrtGetLastError(ACL_RT_THREAD_LEVEL);
    gemv_sb_half_scale_sparse<<<blocks, nullptr, stream>>>(a, x, y, t);
    return aclrtGetLastError(ACL_RT_THREAD_LEVEL);
}
