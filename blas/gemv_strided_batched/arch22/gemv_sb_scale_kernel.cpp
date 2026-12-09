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

struct ScaleOneColumnBuffers {
    LocalTensor<float> vals{TPosition::VECCALC, 0, 1024};
    LocalTensor<float> expanded{TPosition::VECCALC, 4128, 8192};
    LocalTensor<float> scalar{TPosition::VECCALC, 36928, 8};
    LocalTensor<int32_t> offsets{TPosition::VECCALC, 36992, 1024};
    LocalTensor<float> reversed{TPosition::VECCALC, 41120, 1024};
};

static __aicore__ inline void StoreScaleOneColumnOutput(
    GemvStridedBatchedTilingData& t, GlobalTensor<float> ag, GlobalTensor<float> xg, GlobalTensor<float> yg,
    ScaleOneColumnBuffers& buffers)
{
    const unsigned groups = t.slices;
    const unsigned inc = t.incy < 0 ? -t.incy : t.incy;
    const DataCopyPadExtParams<float> pad{false, 0, 0, 0};
    for (unsigned job = GetBlockIdx(); job < t.batchCount * groups; job += GetBlockNum()) {
        const unsigned b = job / groups;
        const unsigned panel = job % groups;
        const unsigned lo = t.m * panel / groups;
        const unsigned hi = t.m * (panel + 1) / groups;
        const unsigned count = hi - lo;
        const unsigned physical = t.incy < 0 ? t.m - hi : lo;
        DataCopyPad(buffers.scalar, xg[uint64_t(b) * t.stridex], DataCopyExtParams{1, 4, 0, 0, 0}, pad);
        SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
        DataCopyPad(buffers.vals, ag[uint64_t(b) * t.strideA + lo], DataCopyExtParams{1, count * 4, 0, 0, 0}, pad);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
        if (t.incy < 0)
            ArithProgression(buffers.offsets, int32_t((count - 1) * 4), -4, count);
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
        const float scale = buffers.scalar.GetValue(0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
        Muls(buffers.vals, buffers.vals, scale, count);
        PipeBarrier<PIPE_V>();
        if (t.alpha != 1) {
            Muls(buffers.vals, buffers.vals, t.alpha, count);
            PipeBarrier<PIPE_V>();
        }
        auto ordered = buffers.vals;
        if (t.incy < 0) {
            Gather(buffers.reversed, buffers.vals, buffers.offsets.ReinterpretCast<uint32_t>(), 0, count);
            PipeBarrier<PIPE_V>();
            ordered = buffers.reversed;
        }
        Brcb(buffers.expanded, ordered, (count + 7) / 8, BrcbRepeatParams{1, 8});
        SetFlag<HardEvent::V_MTE3>(EVENT_ID2);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID2);
        DataCopyPad(
            yg[uint64_t(b) * t.stridey + physical * inc], buffers.expanded,
            DataCopyExtParams{uint16_t(count), 4, 0, uint32_t((inc - 1) * 4), 0});
        if (job + GetBlockNum() < t.batchCount * groups) {
            SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID3);
            WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID3);
        }
    }
    PipeBarrier<PIPE_ALL>();
}

static __aicore__ inline void BuildScaleOneColumnOffsets(
    GemvStridedBatchedTilingData& t, ScaleOneColumnBuffers& buffers, LocalTensor<float>& window,
    LocalTensor<float> values, LocalTensor<int32_t> map, uint32_t stride, uint32_t rows, uint32_t span)
{
    constexpr uint64_t masks[] = {0x8102040810204081ULL, 0x4081020408102040ULL, 0x2040810204081020ULL,
                                      0x1020408102040810ULL, 0x810204081020408ULL,  0x408102040810204ULL,
                                      0x204081020408102ULL};
    constexpr uint64_t thirds[] = {0x9249249249249249ULL, 0x4924924924924924ULL, 0x2492492492492492ULL};
    SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
    if (stride == 2) {
        ArithProgression(map, 0, 1, span);
        PipeBarrier<PIPE_V>();
        ShiftRight(map, map, 1, span);
        PipeBarrier<PIPE_V>();
        Muls(map, map, 4, span);
        PipeBarrier<PIPE_V>();
    } else {
        ArithProgression(map, 0, stride == 7 ? 9363 : 21846, span);
        PipeBarrier<PIPE_V>();
        ShiftRight(map, map, 16, span);
        PipeBarrier<PIPE_V>();
        Muls(map, map, int32_t(-4), span);
        PipeBarrier<PIPE_V>();
        Adds(map, map, int32_t((rows - 1) * 4), span);
        PipeBarrier<PIPE_V>();
    }
    WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
    const float coeff = buffers.scalar.GetValue(0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
    Muls(buffers.vals, buffers.vals, coeff, rows);
    PipeBarrier<PIPE_V>();
    if (t.alpha != 1) {
        Muls(buffers.vals, buffers.vals, t.alpha, rows);
        PipeBarrier<PIPE_V>();
    }
    Gather(values, buffers.vals, map.ReinterpretCast<uint32_t>(), 0, span);
    PipeBarrier<PIPE_V>();
    const unsigned period = stride == 2 ? 1 : stride;
    for (uint32_t ph = 0; ph < period && ph * 64 < span; ++ph) {
        uint64_t bits[2] = {stride == 7 ? masks[ph] : (stride == 3 ? thirds[ph] : 0x5555555555555555ULL), 0};
        const uint8_t repeats = (span - ph * 64 + period * 64 - 1) / (period * 64);
        Adds(
            window[ph * 64], values[ph * 64], 0.f, bits, repeats,
            UnaryRepeatParams{1, 1, uint8_t(period * 8), uint8_t(period * 8)});
    }
    SetFlag<HardEvent::V_MTE3>(EVENT_ID2);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID2);
}

extern "C" __global__ __aicore__ void gemv_sb_scale_one_column(
    GM_ADDR a, GM_ADDR x, GM_ADDR y, GemvStridedBatchedTilingData t)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    GlobalTensor<float> ag;
    GlobalTensor<float> xg;
    GlobalTensor<float> yg;
    ag.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(a));
    xg.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(x));
    yg.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(y));
    ScaleOneColumnBuffers buffers;
    if ((t.incy == -7 || t.incy == -3 || t.incy == 2) && t.m <= 1024) {
        LocalTensor<float> window(TPosition::VECCALC, 4128, 8192);
        LocalTensor<float> values(TPosition::VECCALC, 41216, 8192);
        LocalTensor<int32_t> map(TPosition::VECCALC, 74016, 8192);
        const DataCopyPadExtParams<float> clear{false, 0, 0, 0};
        const uint32_t stride = uint32_t(t.incy < 0 ? -t.incy : t.incy);
        const uint32_t segments = t.slices;
        const uint32_t total = t.batchCount * segments;
        for (uint32_t job = GetBlockIdx(); job < total; job += GetBlockNum()) {
            const uint32_t b = job / segments;
            const uint32_t p = job % segments;
            const uint32_t lo = t.m * p / segments;
            const uint32_t hi = t.m * (p + 1) / segments;
            const uint32_t rows = hi - lo;
            const uint32_t span = stride * (rows - 1) + 1;
            DataCopyPad(buffers.scalar, xg[uint64_t(b) * t.stridex], DataCopyExtParams{1, 4, 0, 0, 0}, clear);
            SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
            DataCopyPad(buffers.vals, ag[uint64_t(b) * t.strideA + lo], DataCopyExtParams{1, rows * 4, 0, 0, 0}, clear);
            DataCopyPad(
                window, yg[uint64_t(b) * t.stridey + (t.incy < 0 ? t.m - hi : lo) * stride],
                DataCopyExtParams{1, span * 4, 0, 0, 0}, clear);
            BuildScaleOneColumnOffsets(t, buffers, window, values, map, stride, rows, span);
            DataCopyPad(
                yg[uint64_t(b) * t.stridey + (t.incy < 0 ? t.m - hi : lo) * stride], window,
                DataCopyExtParams{1, span * 4, 0, 0, 0});
            if (job + GetBlockNum() < total) {
                SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID3);
                WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID3);
            }
        }
        PipeBarrier<PIPE_ALL>();
        return;
    }
    StoreScaleOneColumnOutput(t, ag, xg, yg, buffers);
}
aclError LaunchSingleColumn(
    uint32_t blocks, void* stream, uint8_t* a, uint8_t* x, uint8_t* y, GemvStridedBatchedTilingData t)
{
    (void)aclrtGetLastError(ACL_RT_THREAD_LEVEL);
    gemv_sb_scale_one_column<<<blocks, nullptr, stream>>>(a, x, y, t);
    return aclrtGetLastError(ACL_RT_THREAD_LEVEL);
}
namespace {
template <class O, unsigned stride>
static __aicore__ inline void AccumulateMaskedScaleLanes(
    LocalTensor<float> v, LocalTensor<float> w, LocalTensor<O>& rounded, LocalTensor<O>& old, LocalTensor<O>& flat,
    LocalTensor<int32_t> idx, unsigned count, unsigned span)
{
    SetFlag<HardEvent::V_S>(EVENT_ID0);
    WaitFlag<HardEvent::V_S>(EVENT_ID0);
    const float f = w.GetValue(0);
    PipeBarrier<PIPE_V>();
    Muls(v, v, f, count);
    PipeBarrier<PIPE_V>();
    using Bits = std::conditional_t<sizeof(O) == 2, half, float>;
    auto source = v.template ReinterpretCast<Bits>();
    if constexpr (sizeof(O) == 2) {
        Cast(rounded, v, RoundMode::CAST_RINT, count);
        PipeBarrier<PIPE_V>();
        source = rounded.template ReinterpretCast<Bits>();
    }
    Gather(flat.template ReinterpretCast<Bits>(), source, idx.template ReinterpretCast<uint32_t>(), 0, span);
    PipeBarrier<PIPE_V>();
    constexpr uint64_t bits[] = {0x8102040810204081ULL, 0x4081020408102040ULL, 0x2040810204081020ULL,
                                 0x1020408102040810ULL, 0x810204081020408ULL,  0x408102040810204ULL,
                                 0x204081020408102ULL};
    constexpr unsigned width = 256 / sizeof(O);
    for (unsigned h = 0; h < (stride == 2 ? 1 : 7) && h * width < span; ++h) {
        uint64_t mask[2] = {
            stride == 2 ? 0x5555555555555555ULL : bits[(h * (width / 64)) % 7],
            sizeof(O) == 2 ? (stride == 2 ? 0x5555555555555555ULL : bits[(h * 2 + 1) % 7]) : 0};
        constexpr unsigned period = stride == 2 ? 1 : 7;
        const uint8_t repeats = (span - h * width + period * width - 1) / (period * width);
        if constexpr (sizeof(O) == 2) {
            auto from = flat[h * width].template ReinterpretCast<uint16_t>();
            auto to = old[h * width].template ReinterpretCast<uint16_t>();
            Or(to, from, from, mask, repeats, BinaryRepeatParams{1, 1, 1, 8 * period, 8 * period, 8 * period});
        } else
            Adds(
                old[h * width].template ReinterpretCast<float>(), flat[h * width].template ReinterpretCast<float>(),
                0.f, mask, repeats, UnaryRepeatParams{1, 1, 8 * period, 8 * period});
    }
    SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
}

template <class I, class O, unsigned stride>
static __aicore__ inline void StoreMaskedScaleOutput(
    const GemvStridedBatchedTilingData& t, GlobalTensor<I>& m, GlobalTensor<I>& c, GlobalTensor<O>& dest)
{
    LocalTensor<I> raw(TPosition::VECCALC, 0, 1024);
    LocalTensor<I> scalar(TPosition::VECCALC, 2048, 16);
    LocalTensor<float> v(TPosition::VECCALC, 2080, 1024);
    LocalTensor<float> w(TPosition::VECCALC, 6176, 16);
    LocalTensor<O> rounded(TPosition::VECCALC, 6240, 1024);
    LocalTensor<O> old(TPosition::VECCALC, 10336, 8192);
    LocalTensor<O> flat(TPosition::VECCALC, 43104, 8192);
    LocalTensor<int32_t> idx(TPosition::VECCALC, 75872, 8192);
    const unsigned bands = GetBlockNum() / t.batchCount;
    const unsigned job = GetBlockIdx();
    const unsigned b = job / bands;
    const unsigned g = job % bands;
    const unsigned lo = t.m * g / bands;
    const unsigned hi = t.m * (g + 1) / bands;
    const unsigned count = hi - lo;
    const unsigned span = (count - 1) * stride + 1;
    const uint64_t dst = uint64_t(b) * t.stridey + uint64_t(stride == 2 ? lo : t.m - hi) * stride;
    DataCopyPadExtParams<I> pad{false, 0, 0, I(0)};
    DataCopyPadExtParams<O> op{false, 0, 0, O(0)};
    DataCopyPad(scalar, c[uint64_t(b) * t.stridex], DataCopyExtParams{1, 2, 0, 0, 0}, pad);
    DataCopyPad(raw, m[uint64_t(b) * t.strideA + lo], DataCopyExtParams{1, count * 2, 0, 0, 0}, pad);
    DataCopyPad(old, dest[dst], DataCopyExtParams{1, uint32_t(span * sizeof(O)), 0, 0, 0}, op);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    if constexpr (stride == 2) {
        ArithProgression(idx, 0, 1, span);
        PipeBarrier<PIPE_V>();
        ShiftRight(idx, idx, 1, span);
        PipeBarrier<PIPE_V>();
        Muls(idx, idx, int32_t(sizeof(O)), span);
        PipeBarrier<PIPE_V>();
    } else {
        ArithProgression(idx, 0, 9363, span);
        PipeBarrier<PIPE_V>();
        ShiftRight(idx, idx, 16, span);
        PipeBarrier<PIPE_V>();
        Muls(idx, idx, -int32_t(sizeof(O)), span);
        PipeBarrier<PIPE_V>();
        Adds(idx, idx, int32_t((count - 1) * sizeof(O)), span);
    }
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    Cast(w, scalar, RoundMode::CAST_NONE, 1);
    Cast(v, raw, RoundMode::CAST_NONE, count);
    AccumulateMaskedScaleLanes<O, stride>(v, w, rounded, old, flat, idx, count, span);
    DataCopyPad(dest[dst], old, DataCopyExtParams{1, uint32_t(span * sizeof(O)), 0, 0, 0});
    PipeBarrier<PIPE_ALL>();
}

template <class I, class O, unsigned stride = 7>
__aicore__ inline void MaskedScale(GM_ADDR a, GM_ADDR x, GM_ADDR y, const GemvStridedBatchedTilingData& t)
{
    TPipe pipe;
    GlobalTensor<I> m;
    GlobalTensor<I> c;
    GlobalTensor<O> dest;
    m.SetGlobalBuffer(reinterpret_cast<__gm__ I*>(a));
    c.SetGlobalBuffer(reinterpret_cast<__gm__ I*>(x));
    dest.SetGlobalBuffer(reinterpret_cast<__gm__ O*>(y));
    StoreMaskedScaleOutput<I, O, stride>(t, m, c, dest);
}
} // namespace
static __aicore__ inline void ScatterHalfScale(
    LocalTensor<int32_t> idx, LocalTensor<int32_t> updated, unsigned count, unsigned span)
{
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    ArithProgression(idx, 0, 2, span);
    ArithProgression(updated, 0, 9363, span);
    PipeBarrier<PIPE_V>();
    ShiftRight(updated, updated, 16, span);
    PipeBarrier<PIPE_V>();
    Muls(updated, updated, -2, span);
    PipeBarrier<PIPE_V>();
    Adds(updated, updated, int32_t((8192 + count - 1) * 2), span);
    PipeBarrier<PIPE_V>();
    constexpr uint64_t bits[] = {0x8102040810204081ULL, 0x4081020408102040ULL, 0x2040810204081020ULL,
                                 0x1020408102040810ULL, 0x810204081020408ULL,  0x408102040810204ULL,
                                 0x204081020408102ULL};
    for (unsigned h = 0; h < 7 && h * 64 < span; ++h) {
        uint64_t mask[2] = {bits[h], 0};
        Adds(idx[h * 64], updated[h * 64], 0, mask, (span - h * 64 + 447) / 448, UnaryRepeatParams{1, 1, 56, 56});
    }
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
}

template <class I>
__aicore__ inline void MapHalfScale(GM_ADDR a, GM_ADDR x, GM_ADDR y, const GemvStridedBatchedTilingData& t)
{
    TPipe pipe;
    GlobalTensor<I> m;
    GlobalTensor<I> c;
    GlobalTensor<I> dest;
    m.SetGlobalBuffer(reinterpret_cast<__gm__ I*>(a));
    c.SetGlobalBuffer(reinterpret_cast<__gm__ I*>(x));
    dest.SetGlobalBuffer(reinterpret_cast<__gm__ I*>(y));
    LocalTensor<half> region(TPosition::VECCALC, 0, 9216);
    LocalTensor<half> finished(TPosition::VECCALC, 18432, 8192);
    auto rounded = region[8192].template ReinterpretCast<I>();
    LocalTensor<I> raw(TPosition::VECCALC, 34816, 1024);
    LocalTensor<I> scalar(TPosition::VECCALC, 36864, 16);
    LocalTensor<float> v(TPosition::VECCALC, 36896, 1024);
    LocalTensor<float> w(TPosition::VECCALC, 40992, 16);
    LocalTensor<int32_t> idx(TPosition::VECCALC, 41056, 8192);
    LocalTensor<int32_t> updated(TPosition::VECCALC, 73824, 8192);
    const unsigned bands = GetBlockNum() / t.batchCount;
    const unsigned b = GetBlockIdx() / bands;
    const unsigned g = GetBlockIdx() % bands;
    const unsigned lo = t.m * g / bands;
    const unsigned hi = t.m * (g + 1) / bands;
    const unsigned count = hi - lo;
    const unsigned span = (count - 1) * 7 + 1;
    const uint64_t dst = uint64_t(b) * t.stridey + uint64_t(t.m - hi) * 7;
    DataCopyPadExtParams<I> pad{false, 0, 0, I(0)};
    DataCopyExtParams cp{1, span * 2, 0, 0, 0};
    DataCopyPad(scalar, c[uint64_t(b) * t.stridex], DataCopyExtParams{1, 2, 0, 0, 0}, pad);
    DataCopyPad(raw, m[uint64_t(b) * t.strideA + lo], DataCopyExtParams{1, count * 2, 0, 0, 0}, pad);
    DataCopyPad(region.template ReinterpretCast<I>(), dest[dst], cp, pad);
    ScatterHalfScale(idx, updated, count, span);
    Cast(w, scalar, RoundMode::CAST_NONE, 1);
    Cast(v, raw, RoundMode::CAST_NONE, count);
    SetFlag<HardEvent::V_S>(EVENT_ID0);
    WaitFlag<HardEvent::V_S>(EVENT_ID0);
    const float f = w.GetValue(0);
    PipeBarrier<PIPE_V>();
    Muls(v, v, f, count);
    PipeBarrier<PIPE_V>();
    Cast(rounded, v, RoundMode::CAST_RINT, count);
    PipeBarrier<PIPE_V>();
    Gather(finished, region, idx.template ReinterpretCast<uint32_t>(), 0, span);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
    DataCopyPad(dest[dst], finished.template ReinterpretCast<I>(), cp);
    PipeBarrier<PIPE_ALL>();
}
extern "C" __global__ __aicore__ void gemv_sb_scale_native(
    GM_ADDR a, GM_ADDR x, GM_ADDR y, GemvStridedBatchedTilingData t)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if (t.incy == 2) {
        if (t.dtype == 0)
            MaskedScale<half, half, 2>(a, x, y, t);
        else if (t.dtype == 3)
            MaskedScale<bfloat16_t, bfloat16_t, 2>(a, x, y, t);
        else
            MaskedScale<bfloat16_t, float, 2>(a, x, y, t);
    } else if (t.dtype == 0)
        MapHalfScale<half>(a, x, y, t);
    else if (t.dtype == 3)
        MapHalfScale<bfloat16_t>(a, x, y, t);
    else
        MaskedScale<bfloat16_t, float>(a, x, y, t);
}
aclError LaunchNativeScale(
    unsigned cores, void* stream, uint8_t* a, uint8_t* x, uint8_t* y, const GemvStridedBatchedTilingData& t)
{
    (void)aclrtGetLastError(ACL_RT_THREAD_LEVEL);
    gemv_sb_scale_native<<<cores, nullptr, stream>>>(a, x, y, t);
    return aclrtGetLastError(ACL_RT_THREAD_LEVEL);
}
