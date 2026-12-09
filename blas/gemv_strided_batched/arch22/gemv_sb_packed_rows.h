/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#pragma once

#include "gemv_transpose_reduction.h"

namespace gemv_sb::device {

template <typename I, typename O>
__aicore__ inline void GemvTransposeReduction::BuildPackedRowMap(uint32_t group, uint32_t step, uint32_t yp)
{
    const uint32_t m = tiling_.m;
    auto raw = bufAIn_.Get<I>();
    auto ymap = bufRedWork_.Get<int32_t>();
    auto accum = bufAcc_.Get<float>();
    auto pos = accum.template ReinterpretCast<int32_t>();
    auto qi = pos[yp];
    auto residual = pos[2 * yp];
    auto val = pos[3 * yp].template ReinterpretCast<float>();
    // The reduction workspace has at least four padded output windows.
    auto mask = raw.template ReinterpretCast<uint8_t>();
    ArithProgression(pos, 0, 1, yp);
    PipeBarrier<PIPE_V>();
    Cast(val, pos, RoundMode::CAST_NONE, yp);
    PipeBarrier<PIPE_V>();
    Adds(val, val, 0.125f, yp);
    PipeBarrier<PIPE_V>();
    Muls(val, val, 1.0f / step, yp);
    PipeBarrier<PIPE_V>();
    Cast(qi, val, RoundMode::CAST_FLOOR, yp);
    PipeBarrier<PIPE_V>();
    Muls(residual, qi, int32_t(step), yp);
    PipeBarrier<PIPE_V>();
    Sub(residual, pos, residual, yp);
    PipeBarrier<PIPE_V>();
    Cast(val, residual, RoundMode::CAST_NONE, yp);
    PipeBarrier<PIPE_V>();
    CompareScalar(mask, val, 0.0f, CMPMODE::EQ, yp);
    if (tiling_.incy < 0) {
        Muls(qi, qi, -1, yp);
        PipeBarrier<PIPE_V>();
        Adds(qi, qi, int32_t(m - 1), yp);
    }
    PipeBarrier<PIPE_V>();
    Adds(qi, qi, int32_t(group * yp), yp);
    Muls(pos, pos, int32_t(sizeof(O)), yp);
    PipeBarrier<PIPE_V>();
    Muls(qi, qi, int32_t(sizeof(O)), yp);
    PipeBarrier<PIPE_V>();
    auto yidx = ymap.template ReinterpretCast<float>();
    auto srcYes = qi.template ReinterpretCast<float>();
    auto srcNo = pos.template ReinterpretCast<float>();
    Select(yidx, mask, srcYes, srcNo, SELMODE::VSEL_TENSOR_TENSOR_MODE, yp);
    PipeBarrier<PIPE_V>();
    for (uint32_t j = 1; j < group; ++j)
        Adds(ymap[j * yp], ymap, int32_t(j * yp * sizeof(O)), yp);
}

template <typename O>
__aicore__ inline void GemvTransposeReduction::GatherPackedOutputValues(
    uint32_t group, uint32_t yspan, uint32_t yp, uint32_t cnt, DataCopyExtParams& yy)
{
    using OutLane = std::conditional_t<sizeof(O) == 2, half, float>;
    const uint32_t m = tiling_.m;
    auto state = bufWin_.Get<O>();
    auto dest = bufYIn_.Get<OutLane>();
    auto sums = bufRed_.Get<float>();
    auto accum = bufAcc_.Get<float>();
    auto logical = state[group * yp];
    for (uint32_t j = 0; j < cnt; ++j) {
        auto v = sums[j * m];
        auto o = logical[j * yp];
        if (tiling_.beta != 0) {
            auto yi = accum.template ReinterpretCast<int32_t>();
            ArithProgression(
                yi, tiling_.incy > 0 ? 0 : int32_t((yspan - 1) * sizeof(O)),
                int32_t(tiling_.incy * int32_t(sizeof(O))), m);
            PipeBarrier<PIPE_V>();
            auto read = dest.template ReinterpretCast<OutLane>();
            Gather(
                read, state[j * yp].template ReinterpretCast<OutLane>(),
                yi.template ReinterpretCast<uint32_t>(), 0, m);
            PipeBarrier<PIPE_V>();
            auto yy = read.template ReinterpretCast<O>();
            auto z = sums[group * m];
            CastToFloat(z, yy, m);
            if (tiling_.beta != 1) {
                Muls(z, z, tiling_.beta, m);
                PipeBarrier<PIPE_V>();
            }
            Axpy(z, v, tiling_.alpha, m);
            PipeBarrier<PIPE_V>();
            CastFromFloat(o, z, m);
        } else {
            if (tiling_.alpha != 1) {
                Muls(v, v, tiling_.alpha, m);
                PipeBarrier<PIPE_V>();
            }
            CastFromFloat(o, v, m);
        }
    }
}

template <typename O>
__aicore__ inline void GemvTransposeReduction::BuildPackedSmallOffsets(
    uint32_t group, uint32_t yspan, uint32_t yp, uint32_t cnt, DataCopyExtParams& yy, uint32_t halfWords)
{
    const uint32_t m = tiling_.m;
    const uint32_t k = tiling_.n;
    auto sums = bufRed_.Get<float>();
    auto accum = bufAcc_.Get<float>();
    PipeBarrier<PIPE_V>();
    for (uint32_t d = k / 4; d; d /= 2) {
        for (uint32_t j = 0; j < cnt; ++j) {
            auto dst = d == 1 ? sums[j * m] : accum[j * halfWords];
            Add(dst, accum[j * halfWords], accum[j * halfWords + d * m], d * m);
        }
        PipeBarrier<PIPE_V>();
    }
    GatherPackedOutputValues<O>(group, yspan, yp, cnt, yy);
}

template <typename I, typename O>
__aicore__ inline void GemvTransposeReduction::AccumulatePackedSmallLanes(
    uint32_t words, uint32_t group, uint32_t yspan, uint32_t yp, uint32_t cnt, DataCopyExtParams& yy)
{
    using InLane = std::conditional_t<sizeof(I) == 2, half, float>;
    using OutLane = std::conditional_t<sizeof(O) == 2, half, float>;
    const uint32_t m = tiling_.m;
    const uint32_t k = tiling_.n;
    auto raw = bufAIn_.Get<I>();
    auto xraw = bufXIn_.Get<I>();
    auto xv = bufX32_.Get<float>();
    auto xi = bufWork_.Get<InLane>();
    auto broadcast = bufScalar_.Get<float>();
    auto xmap = bufDot_.Get<int32_t>();
    auto ymap = bufRedWork_.Get<int32_t>();
    auto state = bufWin_.Get<O>();
    auto dest = bufYIn_.Get<OutLane>();
    auto accum = bufAcc_.Get<float>();
    gemv_sb::WaitPipe<HardEvent::MTE2_V>(*pipe_);
    Gather(xi, xraw.template ReinterpretCast<InLane>(), xmap.template ReinterpretCast<uint32_t>(), 0, cnt * k);
    PipeBarrier<PIPE_V>();
    auto xt = xi.template ReinterpretCast<I>();
    CastToFloat(xv, xt, cnt * k);
    BrcbRepeatParams brep{1, 8};
    Brcb(broadcast, xv, (cnt * k + 7) / 8, brep);
    PipeBarrier<PIPE_V>();
    auto mat = raw.template ReinterpretCast<float>();
    if constexpr (sizeof(I) == 2) {
        mat = bufA32_.Get<float>();
        CastToFloat(mat, raw, cnt * words);
    }
    BinaryRepeatParams mult{1, 1, 0, uint8_t(m / 8), uint8_t(m / 8), 1};
    for (uint32_t first = 0; first < cnt * k; first += 128) {
        const uint32_t reps = cnt * k - first < 128 ? cnt * k - first : 128;
        for (uint32_t row = 0; row < m; row += 64)
            Mul(mat[first * m + row], mat[first * m + row], broadcast[first * 8], m - row < 64 ? m - row : 64,
                reps, mult);
    }
    PipeBarrier<PIPE_V>();
    const uint32_t halfWords = words / 2;
    for (uint32_t j = 0; j < cnt; ++j)
        Add(accum[j * halfWords], mat[j * words], mat[j * words + halfWords], halfWords);
    BuildPackedSmallOffsets<O>(group, yspan, yp, cnt, yy, halfWords);
    Gather(
        dest, state.template ReinterpretCast<OutLane>(), ymap.template ReinterpretCast<uint32_t>(), 0,
        cnt * yp);
    gemv_sb::WaitPipe<HardEvent::V_MTE3>(*pipe_);
}

template <typename I, typename O>
__aicore__ inline void GemvTransposeReduction::ProcessPackedSmallGroups(
    GlobalTensor<I>& a, GlobalTensor<I>& x, GlobalTensor<O>& y, uint32_t words, uint32_t group, uint32_t step)
{
    using OutLane = std::conditional_t<sizeof(O) == 2, half, float>;
    constexpr uint32_t align = 32 / sizeof(I);
    constexpr uint32_t oa = 32 / sizeof(O);
    const uint32_t m = tiling_.m;
    const uint32_t k = tiling_.n;
    const uint32_t yspan = 1 + (m - 1) * step;
    const uint32_t yp = (yspan + 63) / 64 * 64;
    const uint32_t xs = 1 + (k - 1) * uint32_t(tiling_.incx > 0 ? tiling_.incx : -tiling_.incx);
    const uint32_t xp = (xs + align - 1) / align * align;
    const uint32_t yAlign = (yspan + oa - 1) / oa * oa;
    auto raw = bufAIn_.Get<I>();
    auto xraw = bufXIn_.Get<I>();
    auto xmap = bufDot_.Get<int32_t>();
    auto state = bufWin_.Get<O>();
    auto dest = bufYIn_.Get<OutLane>();
    BuildPackedRowMap<I, O>(group, step, yp);
    for (uint32_t j = 0; j < group; ++j)
        ArithProgression(
            xmap[j * k], int32_t((j * xp + (tiling_.incx < 0 ? xs - 1 : 0)) * sizeof(I)),
            int32_t(tiling_.incx * int32_t(sizeof(I))), k);
    PipeBarrier<PIPE_V>();
    const uint64_t countTiles = (tiling_.batchCount + group - 1) / group;
    DataCopyPadExtParams<I> pi{false, 0, 0, static_cast<I>(0)};
    DataCopyPadExtParams<O> po{false, 0, 0, static_cast<O>(0)};
    for (uint64_t tile = GetBlockIdx(); tile < countTiles; tile += GetBlockNum()) {
        const uint64_t b = tile * group;
        const uint32_t cnt = tiling_.batchCount - b < group ? tiling_.batchCount - b : group;
        DataCopyExtParams aa{
            uint16_t(cnt), uint32_t(words * sizeof(I)), uint32_t((tiling_.strideA - words) * sizeof(I)), 0, 0};
        DataCopyExtParams xx{
            uint16_t(cnt), uint32_t(xs * sizeof(I)), uint32_t((tiling_.stridex - xs) * sizeof(I)), 0, 0};
        DataCopyExtParams yy{
            uint16_t(cnt), uint32_t(yspan * sizeof(O)), uint32_t((tiling_.stridey - yspan) * sizeof(O)),
            uint32_t((yp - yAlign) / oa), 0};
        DataCopyPad(raw, a[b * tiling_.strideA], aa, pi);
        DataCopyPad(xraw, x[b * tiling_.stridex], xx, pi);
        DataCopyPad(state, y[b * tiling_.stridey], yy, po);
        AccumulatePackedSmallLanes<I, O>(words, group, yspan, yp, cnt, yy);
        DataCopyExtParams store{
            uint16_t(cnt), uint32_t(yspan * sizeof(O)), uint32_t((yp - yAlign) / oa),
            uint32_t((tiling_.stridey - yspan) * sizeof(O)), 0};
        DataCopyPad(y[b * tiling_.stridey], dest.template ReinterpretCast<O>(), store);
        gemv_sb::WaitPipe<HardEvent::MTE3_V>(*pipe_);
        gemv_sb::WaitPipe<HardEvent::MTE3_MTE2>(*pipe_);
    }
}

template <typename I, typename O>
__aicore__ inline void GemvTransposeReduction::StorePackedSmallOutput(
    GlobalTensor<I>& a, GlobalTensor<I>& x, GlobalTensor<O>& y)
{
    const uint32_t m = tiling_.m;
    const uint32_t k = tiling_.n;
    const uint32_t words = m * k;
    const uint32_t group = words <= 2048 ? 8 : 1;
    const uint32_t step = tiling_.incy > 0 ? tiling_.incy : -tiling_.incy;
    ProcessPackedSmallGroups<I, O>(a, x, y, words, group, step);
}

template <typename I, typename O>
__aicore__ inline void GemvTransposeReduction::PackedSmall(GlobalTensor<I>& a, GlobalTensor<I>& x, GlobalTensor<O>& y)
{
    StorePackedSmallOutput<I, O>(a, x, y);
}

template <typename I, typename O>
__aicore__ inline void GemvTransposeReduction::OneColumn(
    GlobalTensor<I>& a, GlobalTensor<I>& x, GlobalTensor<O>& y, int64_t base, int64_t sx, int64_t sy)
{
    auto vector = bufXIn_.Get<I>();
    LoadStridedVec(x, sx, 1, 0, 1, vector);
    auto fp = bufA32_.Get<float>();
    CastToFloat(fp, vector, 1);
    gemv_sb::WaitPipe<HardEvent::V_S>(*pipe_);
    const float scalar = tiling_.alpha * fp.GetValue(0);
    for (uint32_t row = firstOutput_; row < endOutput_; row += 1024) {
        const uint32_t count = endOutput_ - row < 1024 ? endOutput_ - row : 1024;
        auto raw = bufAIn_.Get<I>();
        auto vals = bufAcc_.Get<float>();
        auto out = bufYIn_.Get<O>();
        LoadStridedVec(a, base, 1, row, count, raw);
        if constexpr (std::is_same_v<I, float>) {
            fp = raw.template ReinterpretCast<float>();
        } else
            CastToFloat(fp, raw, count);
        if (tiling_.beta != 0) {
            InitYAcc<I, O>(y, sy, row, count, vals);
            Axpy(vals, fp, scalar, count);
        } else
            Muls(vals, fp, scalar, count);
        PipeBarrier<PIPE_V>();
        CastFromFloat(out, vals, count);
        StoreStridedVec(y, sy, tiling_.incy, row, count, out);
    }
}

template <typename I>
__aicore__ inline void GemvTransposeReduction::AccumulateReduceRowPairLanes(
    uint32_t cols, LocalTensor<std::conditional_t<sizeof(I) == 2, half, float>>& src)
{
    using L = std::conditional_t<sizeof(I) == 2, half, float>;
    constexpr uint32_t maxCols = 512;
    const uint32_t m = tiling_.m;
    auto pair = bufDot_.Get<I>();
    auto cast = bufA32_.Get<float>();
    auto index = bufScalar_.Get<int32_t>();
    auto vx = bufX32_.Get<float>();
    auto even = bufAcc_.Get<float>();
    auto odd = bufWork_.Get<float>();
    for (uint32_t k = 0; k < m; k += 2) {
        auto left = pair.template ReinterpretCast<L>();
        auto right = pair[maxCols].template ReinterpretCast<L>();
        Gather(left, src, index.template ReinterpretCast<uint32_t>(), k * sizeof(I), cols);
        if (k + 1 < m)
            Gather(right, src, index.template ReinterpretCast<uint32_t>(), (k + 1) * sizeof(I), cols);
        PipeBarrier<PIPE_V>();
        auto v0 = left.template ReinterpretCast<float>();
        auto v1 = right.template ReinterpretCast<float>();
        if constexpr (sizeof(I) == 2) {
            v0 = cast;
            v1 = cast[maxCols];
            auto l = left.template ReinterpretCast<I>();
            auto r = right.template ReinterpretCast<I>();
            Cast(v0, l, RoundMode::CAST_NONE, cols);
            if (k + 1 < m)
                Cast(v1, r, RoundMode::CAST_NONE, cols);
            PipeBarrier<PIPE_V>();
        }
        if (!k) {
            Muls(even, v0, vx.GetValue(0), cols);
            Muls(odd, v1, vx.GetValue(1), cols);
        } else {
            Axpy(even, v0, vx.GetValue(k), cols);
            if (k + 1 < m)
                Axpy(odd, v1, vx.GetValue(k + 1), cols);
        }
        PipeBarrier<PIPE_V>();
    }
}

template <typename I, typename O>
__aicore__ inline void GemvTransposeReduction::ReduceRowPair(
    GlobalTensor<O>& y, int64_t sy, uint32_t off, uint32_t cols,
    LocalTensor<std::conditional_t<sizeof(I) == 2, half, float>>& src)
{
    const uint32_t m = tiling_.m;
    auto even = bufAcc_.Get<float>();
    auto odd = bufWork_.Get<float>();
    auto out = bufYIn_.Get<O>();
    AccumulateReduceRowPairLanes<I>(cols, src);
    Add(even, even, odd, cols);
    PipeBarrier<PIPE_V>();
    if (tiling_.beta != 0) {
        InitYAcc<I, O>(y, sy, off, cols, odd);
        Add(even, even, odd, cols);
        PipeBarrier<PIPE_V>();
    }
    CastFromFloat(out, even, cols);
    StoreStridedVec(y, sy, tiling_.incy, off, cols, out);
    gemv_sb::WaitPipe<HardEvent::V_MTE2>(*pipe_);
}

template <typename I, typename O>
__aicore__ inline void GemvTransposeReduction::PairRows(
    GlobalTensor<I>& a, GlobalTensor<I>& x, GlobalTensor<O>& y, int64_t base, int64_t sx, int64_t sy)
{
    constexpr uint32_t bank = 12288;
    constexpr uint32_t maxCols = 512;
    const uint32_t m = tiling_.m;
    const uint32_t fit = bank / m < maxCols ? bank / m : maxCols;
    const uint32_t tile = fit / 16 * 16;
    auto raw = bufAIn_.Get<I>();
    auto index = bufScalar_.Get<int32_t>();
    auto vx = bufX32_.Get<float>();
    auto rx = bufXIn_.Get<I>();
    LoadStridedVec(x, sx, tiling_.incx, 0, m, rx);
    CastToFloat(vx, rx, m);
    if (tiling_.alpha != 1)
        Muls(vx, vx, tiling_.alpha, m);
    ArithProgression(index, 0, int32_t(m * sizeof(I)), tile);
    PipeBarrier<PIPE_V>();
    gemv_sb::WaitPipe<HardEvent::V_S>(*pipe_);
    DataCopyPadExtParams<I> pad{false, 0, 0, static_cast<I>(0)};
    const uint32_t total = endOutput_ - firstOutput_;
    DataCopyExtParams cp{1, uint32_t((total < tile ? total : tile) * m * sizeof(I)), 0, 0, 0};
    DataCopyPad(raw, a[base + int64_t(firstOutput_) * m], cp, pad);
    uint32_t slot = 0;
    using L = std::conditional_t<sizeof(I) == 2, half, float>;
    for (uint32_t off = firstOutput_; off < endOutput_; off += tile) {
        const uint32_t cols = endOutput_ - off < tile ? endOutput_ - off : tile;
        gemv_sb::WaitPipe<HardEvent::MTE2_V>(*pipe_);
        if (off + cols < endOutput_) {
            const uint32_t next = endOutput_ - off - cols < tile ? endOutput_ - off - cols : tile;
            cp.blockLen = next * m * sizeof(I);
            gemv_sb::WaitPipe<HardEvent::V_MTE2>(*pipe_);
            DataCopyPad(raw[(1 - slot) * bank], a[base + int64_t(off + cols) * m], cp, pad);
        }
        auto src = raw[slot * bank].template ReinterpretCast<L>();
        ReduceRowPair<I, O>(y, sy, off, cols, src);
        slot = 1 - slot;
    }
}

template <typename TIn, typename TOut>
__aicore__ inline void GemvTransposeReduction::ProcessAssignedSlice(
    GlobalTensor<TIn>& aGm, GlobalTensor<TIn>& xGm, GlobalTensor<TOut>& yGm,
    int64_t baseA, int64_t startOffX, int64_t startOffY)
{
    if (oneColumn_) {
        OneColumn(aGm, xGm, yGm, baseA, startOffX, startOffY);
        return;
    }
    if (sparseStream_) {
        SparsePanels(aGm, xGm, yGm, baseA, startOffX, startOffY);
        return;
    }
    if (stripBank_) {
        StripBank(aGm, xGm, yGm, baseA, startOffX, startOffY);
        return;
    }
    if (nativeColumns_) {
        NativeColumns(aGm, xGm, yGm, baseA, startOffX, startOffY);
        return;
    }
    if (phaseColumn_) {
        PhaseColumn(aGm, xGm, yGm, baseA, startOffX, startOffY);
        return;
    }
    if (longColumn_ && tiling_.batchCount <= 8) {
        LongSmall(aGm, xGm, yGm, baseA, startOffX, startOffY);
        return;
    }
    if (longColumn_) {
        LongColumn(aGm, xGm, yGm, baseA, startOffX, startOffY);
        return;
    }
    if (stripLong_) {
        StripLong<false>(aGm, xGm, yGm, baseA, startOffX, startOffY);
        return;
    }
    if (midTile_) {
        MidTile(aGm, xGm, yGm, baseA, startOffX, startOffY);
        return;
    }
    if (pairRows_) {
        PairRows(aGm, xGm, yGm, baseA, startOffX, startOffY);
        return;
    }
    ProcessDirectSlice(aGm, xGm, yGm, baseA, startOffX, startOffY);
}

} // namespace gemv_sb::device
