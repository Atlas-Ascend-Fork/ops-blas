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

#include "gemv_strided_batched_kernel_impl.h"

namespace gemv_sb::device {

__aicore__ inline void GemvStridedBatchedKernelImpl::InitBlockedInputBuffers(
    const GemvStridedBatchedTilingData& t, int64_t sy, uint64_t xs, uint64_t ys)
{
    const uint32_t ib = t.dtype == 1 ? 4 : 2;
    const uint32_t ob = t.dtype == 0 || t.dtype == 3 ? 2 : 4;
    const uint32_t ia = 32 / ib;
    uint32_t q = 8;
    while (q < t.m)
        q *= 2;
    batchK_ = q;
    batchN_ = (t.n + 15) / 16 * 16;
    batchXp_ = (xs + ia - 1) / ia * ia;
    batchYp_ = (ys + 127) / 128 * 128;
    const uint32_t mp = (t.m * t.n + ia - 1) / ia * ia;
    const uint32_t yCapacity = (t.dtype == 1 || (t.dtype == 0 && t.m == 7 && t.n == 127 && t.incy == -16)) &&
                                       q == 8 && t.n >= 96 && sy >= 8 ?
                                   16384 :
                                   4096;
    uint32_t g = 1;
    while (g < 8 && 2 * g * q * batchN_ <= 8192 && 2 * g * batchXp_ <= 4096 && 2 * g * batchYp_ <= yCapacity)
        g *= 2;

    batchG_ = g;
    pipe_->InitBuffer(bufAIn_, g * mp * ib);
    pipe_->InitBuffer(bufXIn_, g * batchXp_ * ib);
    pipe_->InitBuffer(bufA32_, (g * q * batchN_ + 64) * 4);
    pipe_->InitBuffer(bufX32_, g * 64 * 4);
    pipe_->InitBuffer(blockI_, (q * batchN_ + 64) * 4);
    pipe_->InitBuffer(blockXI_, (g * 64 + 64) * 4);
    pipe_->InitBuffer(blockYI_, (batchYp_ + 128) * 4);
    pipe_->InitBuffer(blockRawY_, g * batchYp_ * ob);
    pipe_->InitBuffer(blockCasted_, (q * batchN_ + 64) * ib);
    pipe_->InitBuffer(blockSum_, (g * q * batchN_ / 8 + 64) * 4);
    pipe_->InitBuffer(blockTmp_, (g * q * batchN_ / 16 + 64) * 4);
    pipe_->InitBuffer(bufDot_, (g * batchN_ + 64) * 4);
    pipe_->InitBuffer(bufYIn_, (g * batchN_ + 64) * ob);
}

__aicore__ inline bool GemvStridedBatchedKernelImpl::InitBlockShort(const GemvStridedBatchedTilingData& t)
{
    if (!t.trans || t.batchCount < 16 || !gemv_sb::Within(t.n, 2, 128) || !gemv_sb::Within(t.m, 2, 64) ||
        t.alpha == 0 || t.alpha >= 64 || t.alpha <= -64 || t.beta != 0 || t.lda != t.m)
        return false;
    const int64_t sx = gemv_sb::IncrementMagnitude(t.incx);
    const int64_t sy = gemv_sb::IncrementMagnitude(t.incy);
    const uint64_t xs = 1 + (t.m - 1) * sx;
    const uint64_t ys = 1 + (t.n - 1) * sy;
    if (sy > 16 || (sy & (sy - 1)) || xs > 4096 || ys > 4096 || t.stridex < int64_t(xs) ||
        t.stridey < int64_t(ys) || t.strideA < int64_t(t.m) * t.n || uint64_t(t.strideA) - t.m * t.n > 0x3fffffff ||
        uint64_t(t.stridex) - xs > 0x3fffffff || uint64_t(t.stridey) - ys > 0x3fffffff)
        return false;
    InitBlockedInputBuffers(t, sy, xs, ys);
    return true;
}

template <class I>
__aicore__ inline void GemvStridedBatchedKernelImpl::ReduceBlockedShortRows(
    uint32_t m, uint32_t n, uint32_t q, uint32_t np, uint32_t mp, uint64_t invalid, uint64_t (&clearMask)[2],
    uint32_t count)
{
    using Lane = std::conditional_t<sizeof(I) == 2, half, float>;
    auto ai = blockI_.Get<int32_t>();
    auto xi = blockXI_.Get<int32_t>();
    auto mat = bufA32_.Get<float>();
    auto vx = bufX32_.Get<float>();
    auto fromA = bufAIn_.Get<I>();
    auto fromX = bufXIn_.Get<I>();
    auto casted = blockCasted_.Get<Lane>();
    Duplicate(vx, 0.f, count * 64);
    PipeBarrier<PIPE_V>();
    gemv_sb::WaitPipe<HardEvent::MTE2_V>(*pipe_);
    for (uint32_t b = 0; b < count; ++b) {
        auto w = vx[b * 64];
        auto block = mat[b * q * np];
        if constexpr (sizeof(I) == 4) {
            Gather(
                w, fromX.template ReinterpretCast<float>(), xi[b * 64].template ReinterpretCast<uint32_t>(), 0,
                m);
            Gather(
                block, fromA[b * mp].template ReinterpretCast<float>(), ai.template ReinterpretCast<uint32_t>(),
                0, n * q);
        } else {
            Gather(
                casted, fromX.template ReinterpretCast<Lane>(), xi[b * 64].template ReinterpretCast<uint32_t>(),
                0, m);
            PipeBarrier<PIPE_V>();
            Cast(w, casted.template ReinterpretCast<I>(), RoundMode::CAST_NONE, m);
            PipeBarrier<PIPE_V>();
            Gather(
                casted, fromA[b * mp].template ReinterpretCast<Lane>(), ai.template ReinterpretCast<uint32_t>(),
                0, n * q);
            PipeBarrier<PIPE_V>();
            Cast(block, casted.template ReinterpretCast<I>(), RoundMode::CAST_NONE, n * q);
        }
        PipeBarrier<PIPE_V>();
        for (uint32_t k = q; k < 64; k *= 2) {
            Muls(w[k], w, 1.0f, k);
            PipeBarrier<PIPE_V>();
        }
        BinaryRepeatParams rep{1, 1, 1, 8, 8, 0};
        Mul(block, block, w, 64, np * q / 64, rep);
        PipeBarrier<PIPE_V>();
        if (invalid)
            Duplicate(block, 0.0f, clearMask, np * q / 64, 1, 8);
    }
    PipeBarrier<PIPE_V>();
}

template <class O>
__aicore__ inline void GemvStridedBatchedKernelImpl::ReduceBlockShortTile(uint32_t q, uint32_t np, uint32_t count)
{
    const auto& t = tiling_;
    auto mat = bufA32_.Get<float>();
    auto sums = bufDot_.Get<float>();
    auto sums8 = blockSum_.Get<float>();
    auto tmp = blockTmp_.Get<float>();
    auto out = bufYIn_.Get<O>();
    const uint32_t size = count * q * np;
    auto value = sums;
    BlockReduceSum(sums8, mat, size / 64, 64, 1, 1, 8);
    PipeBarrier<PIPE_V>();
    value = sums8;
    if (q == 16) {
        PairReduceSum(sums, sums8, (size / 8 + 63) / 64, 64, 1, 1, 8);
        value = sums;
    } else if (q == 32) {
        PairReduceSum(tmp, sums8, (size / 8 + 63) / 64, 64, 1, 1, 8);
        PipeBarrier<PIPE_V>();
        PairReduceSum(sums, tmp, (size / 16 + 63) / 64, 64, 1, 1, 8);
        value = sums;
    } else if (q == 64) {
        BlockReduceSum(sums, sums8, (size / 8 + 63) / 64, 64, 1, 1, 8);
        value = sums;
    }
    PipeBarrier<PIPE_V>();
    if (t.alpha != 1) {
        Muls(value, value, t.alpha, count * np);
        PipeBarrier<PIPE_V>();
    }
    CastFromFloat(out, value, count * np);
}

template <class O>
__aicore__ inline void GemvStridedBatchedKernelImpl::StoreBlockShortOutput(
    GlobalTensor<O>& y, uint32_t np, uint32_t ys, uint64_t (&allMask)[2], uint64_t (&tailMask)[2], uint64_t first,
    uint32_t count)
{
    using OL = std::conditional_t<sizeof(O) == 2, half, float>;
    const auto& t = tiling_;
    const uint32_t n = t.n;
    constexpr uint32_t oa = 32 / sizeof(O);
    constexpr uint32_t lanes = 256 / sizeof(O);
    auto yi = blockYI_.Get<int32_t>();
    auto out = bufYIn_.Get<O>();
    auto win = blockRawY_.Get<O>();
    if (t.incy == 1) {
        DataCopyExtParams cy{
            uint16_t(count), n * uint32_t(sizeof(O)), uint32_t((np - (n + oa - 1) / oa * oa) / oa),
            uint32_t((t.stridey - n) * sizeof(O)), 0};
        gemv_sb::WaitPipe<HardEvent::V_MTE3>(*pipe_);
        DataCopyPad(y[first * t.stridey], out, cy);
    } else {
        for (uint32_t b = 0; b < count; ++b) {
            auto dest = win[b * batchYp_].template ReinterpretCast<OL>();
            auto src = out[b * np].template ReinterpretCast<OL>();
            const uint32_t full = ys / lanes;
            const uint32_t tail = ys % lanes;
            if (full)
                Gather(dest, src, yi.template ReinterpretCast<uint32_t>(), 0, allMask, full, 8);
            if (tail)
                Gather(
                    dest[full * lanes], src, yi[full * lanes].template ReinterpretCast<uint32_t>(), 0, tailMask,
                    1, 8);
        }
        DataCopyExtParams cy{
            uint16_t(count), ys * uint32_t(sizeof(O)), uint32_t((batchYp_ - (ys + oa - 1) / oa * oa) / oa),
            uint32_t((t.stridey - ys) * sizeof(O)), 0};
        gemv_sb::WaitPipe<HardEvent::V_MTE3>(*pipe_);
        DataCopyPad(y[first * t.stridey], win, cy);
    }
    gemv_sb::WaitPipe<HardEvent::MTE3_MTE2>(*pipe_);
    gemv_sb::WaitPipe<HardEvent::MTE3_V>(*pipe_);
    gemv_sb::WaitPipe<HardEvent::V_MTE2>(*pipe_);
}

template <class I, class O>
__aicore__ inline void GemvStridedBatchedKernelImpl::BuildBlockShortOffsets(
    uint32_t g, uint32_t xs, LocalTensor<int32_t>& ix, int32_t syShift)
{
    const auto& t = tiling_;
    const uint32_t m = t.m;
    const uint32_t n = t.n;
    auto xi = blockXI_.Get<int32_t>();
    auto yi = blockYI_.Get<int32_t>();
    for (uint32_t b = 0; b < g; ++b) {
        const int32_t base = (b * batchXp_ + (t.incx < 0 ? xs - 1 : 0)) * sizeof(I);
        ArithProgression(xi[b * 64], base, int32_t(t.incx * int64_t(sizeof(I))), m);
    }
    if (t.incy == 1) {
        PipeBarrier<PIPE_V>();
        return;
    }
    CreateVecIndex(ix, 0, batchYp_);
    PipeBarrier<PIPE_V>();
    ShiftRight(yi, ix, syShift, batchYp_);
    PipeBarrier<PIPE_V>();
    Muls(yi, yi, t.incy < 0 ? -int32_t(sizeof(O)) : int32_t(sizeof(O)), batchYp_);
    PipeBarrier<PIPE_V>();
    if (t.incy < 0)
        Adds(yi, yi, int32_t((n - 1) * sizeof(O)), batchYp_);
    PipeBarrier<PIPE_V>();
}

__aicore__ inline GemvStridedBatchedKernelImpl::BlockShortLayout GemvStridedBatchedKernelImpl::MakeBlockShortLayout(
    const GemvStridedBatchedTilingData& t)
{
    const uint32_t m = t.m;
    const uint32_t n = t.n;
    const uint32_t q = batchK_;
    const uint32_t np = batchN_;
    const uint32_t g = batchG_;
    return {m, n, q, np, g};
}

// Each power-of-two row group has valid lanes [0, rows) followed by padding.
static __aicore__ inline uint64_t BlockPaddingMask(uint32_t rows, uint32_t group)
{
    if (rows >= group) {
        return 0;
    }
    uint64_t mask = (~uint64_t(0) << rows);
    if (group < 64) {
        mask &= (uint64_t(1) << group) - 1;
    }
    for (uint32_t width = group; width < 64; width *= 2) {
        mask |= mask << width;
    }
    return mask;
}

template <class I, class O>
__aicore__ inline void GemvStridedBatchedKernelImpl::InitBlockShortMaps(
    const BlockShortLayout& layout, BlockShortViews<I, O>& views, uint32_t sy, uint32_t xs, uint64_t (&clearMask)[2])
{
    auto ix = views.mat.template ReinterpretCast<int32_t>();
    int32_t qShift = 0;
    int32_t syShift = 0;
    while ((1U << qShift) < layout.q)
        ++qShift;
    while ((1U << syShift) < sy)
        ++syShift;
    CreateVecIndex(ix, 0, layout.n * layout.q);
    PipeBarrier<PIPE_V>();
    ShiftRight(views.ai, ix, qShift, layout.n * layout.q);
    PipeBarrier<PIPE_V>();
    Muls(views.ai, views.ai, int32_t(layout.m) - int32_t(layout.q), layout.n * layout.q);
    PipeBarrier<PIPE_V>();
    Add(views.ai, views.ai, ix, layout.n * layout.q);
    PipeBarrier<PIPE_V>();
    Muls(views.ai, views.ai, int32_t(sizeof(I)), layout.n * layout.q);
    PipeBarrier<PIPE_V>();
    const uint64_t invalid = BlockPaddingMask(layout.m, layout.q);
    clearMask[0] = invalid;
    if (invalid)
        Duplicate(views.ai, int32_t(0), clearMask, (layout.n * layout.q + 63) / 64, 1, 8);
    BuildBlockShortOffsets<I, O>(layout.g, xs, ix, syShift);
}

struct BlockStoreMasks {
    uint64_t full[2] = {};
    uint64_t tail[2] = {};
};

template <class O>
__aicore__ inline BlockStoreMasks MakeBlockStoreMasks(int32_t increment, uint32_t span)
{
    BlockStoreMasks masks;
    if (increment == 1 || increment == 0) {
        return masks;
    }
    const uint32_t step = gemv_sb::IncrementMagnitude(increment);
    constexpr uint32_t lanes = 256 / sizeof(O);
    for (uint32_t j = 0; j < 64; j += step) {
        masks.full[0] |= uint64_t(1) << j;
    }
    masks.full[1] = sizeof(O) == 2 ? masks.full[0] : 0;
    for (uint32_t j = 0; j < span % lanes; j += step) {
        masks.tail[j / 64] |= uint64_t(1) << (j % 64);
    }
    return masks;
}

template <class I, class O>
__aicore__ inline void GemvStridedBatchedKernelImpl::BlockShort(
    GlobalTensor<I>& a, GlobalTensor<I>& x, GlobalTensor<O>& y)
{
    const auto& t = tiling_;
    const auto layout = MakeBlockShortLayout(t);
    const uint64_t firstBatch = uint64_t(GetBlockIdx()) * layout.g;
    if (firstBatch >= t.batchCount) {
        return;
    }
    constexpr uint32_t ia = 32 / sizeof(I);
    constexpr uint32_t oa = 32 / sizeof(O);
    const uint32_t sx = gemv_sb::IncrementMagnitude(t.incx);
    const uint32_t sy = gemv_sb::IncrementMagnitude(t.incy);
    const uint32_t xs = 1 + (layout.m - 1) * sx;
    const uint32_t ys = 1 + (layout.n - 1) * sy;
    const uint32_t mp = (layout.m * layout.n + ia - 1) / ia * ia;
    BlockShortViews<I, O> views{
        blockI_.Get<int32_t>(),
        bufA32_.Get<float>(),
        bufAIn_.Get<I>(),
        bufXIn_.Get<I>(),
        blockRawY_.Get<O>()};
    uint64_t clearMask[2] = {};
    InitBlockShortMaps(layout, views, sy, xs, clearMask);
    auto masks = MakeBlockStoreMasks<O>(t.incy, ys);
    DataCopyPadExtParams<I> pi{false, 0, 0, static_cast<I>(0)};
    DataCopyPadExtParams<O> po{false, 0, 0, static_cast<O>(0)};
    for (uint64_t first = firstBatch; first < t.batchCount;
         first += uint64_t(GetBlockNum()) * layout.g) {
        const uint32_t count = t.batchCount - first < layout.g ? t.batchCount - first : layout.g;
        DataCopyExtParams ca{
            uint16_t(count), layout.m * layout.n * uint32_t(sizeof(I)),
            uint32_t((t.strideA - layout.m * layout.n) * sizeof(I)), 0, 0};
        DataCopyExtParams cx{
            uint16_t(count), xs * uint32_t(sizeof(I)), uint32_t((t.stridex - xs) * sizeof(I)), 0, 0};
        DataCopyPad(views.fromA, a[first * t.strideA], ca, pi);
        DataCopyPad(views.fromX, x[first * t.stridex], cx, pi);
        if (sy > 1) {
            DataCopyExtParams cy{
                uint16_t(count), ys * uint32_t(sizeof(O)), uint32_t((t.stridey - ys) * sizeof(O)),
                uint32_t((batchYp_ - (ys + oa - 1) / oa * oa) / oa), 0};
            DataCopyPad(views.win, y[first * t.stridey], cy, po);
        }
        ReduceBlockedShortRows<I>(layout.m, layout.n, layout.q, layout.np, mp, clearMask[0], clearMask, count);
        ReduceBlockShortTile<O>(layout.q, layout.np, count);
        StoreBlockShortOutput<O>(y, layout.np, ys, masks.full, masks.tail, first, count);
    }
}

__aicore__ inline bool GemvStridedBatchedKernelImpl::InitPhysicalDot(const GemvStridedBatchedTilingData& t)
{
    const int64_t sy = gemv_sb::IncrementMagnitude(t.incy);
    const int64_t sx = gemv_sb::IncrementMagnitude(t.incx);
    if (sy < 2 || sy > 32) {
        return false;
    }
    if (!t.trans || !gemv_sb::Within(t.m, 2, 7) || t.n < 64 || sx > 128 ||
        t.lda != t.m || t.alpha == 0 || t.alpha >= 64 || t.alpha <= -64 || t.batchCount == 0)
        return false;
    const uint32_t cores = GetBlockNum();
    uint32_t workers = cores / t.batchCount;
    if (!workers)
        workers = 1;
    const uint32_t desired = ((t.n + workers - 1) / workers + 15) / 16 * 16;
    const uint32_t fit = (8192 / sy) / 16 * 16;
    physicalCap_ = desired < fit ? desired : fit;
    if (physicalCap_ > 512)
        physicalCap_ = 512;
    physicalWidth_ = (physicalCap_ * sy + 127) / 128 * 128;
    const uint32_t ib = t.dtype == 1 ? 4 : 2;
    pipe_->InitBuffer(physicalRaw_, physicalWidth_ * 4);
    pipe_->InitBuffer(physicalExpanded_, physicalWidth_ * 4);
    pipe_->InitBuffer(physicalMap_, physicalWidth_ * 4);
    pipe_->InitBuffer(physicalMask_, physicalWidth_ / 8 + 32);
    pipe_->InitBuffer(bufAIn_, (physicalCap_ * t.m + 64) * ib);
    pipe_->InitBuffer(bufA32_, (physicalCap_ + 64) * 4);
    pipe_->InitBuffer(physicalIndices_, 3 * (physicalCap_ + 64) * 4);
    pipe_->InitBuffer(physicalX_, (t.m * sx + 64) * ib);
    pipe_->InitBuffer(physicalCoef_, 128 * 4);
    pipe_->InitBuffer(bufDot_, (physicalCap_ + 64) * 4);
    pipe_->InitBuffer(bufWork_, (physicalCap_ + 64) * 4);
    pipe_->InitBuffer(bufAcc_, (physicalCap_ + 64) * 4);
    pipe_->InitBuffer(bufYIn_, (physicalCap_ + 128) * 4);
    return true;
}

} // namespace gemv_sb::device
