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

__aicore__ inline void GemvStridedBatchedKernelImpl::InitFewOutputBuffers(
    const GemvStridedBatchedTilingData& t, uint32_t ib, uint32_t q, uint32_t g)
{
    fewGroup_ = g;
    fewK_ = q;
    pipe_->InitBuffer(fewA_, g * (t.m * t.n + 16) * ib);
    pipe_->InitBuffer(fewX_, g * ((t.m - 1) * t.incx + 32) * ib);
    pipe_->InitBuffer(fewV_, g * t.n * q * 4);
    pipe_->InitBuffer(fewW_, g * t.n * q * 4);
    pipe_->InitBuffer(fewIx_, g * t.n * q * 4);
    pipe_->InitBuffer(fewAx_, g * t.n * q * 4);
    pipe_->InitBuffer(fewRaw_, g * t.n * q * ib);
    pipe_->InitBuffer(fewMiddle_, (g * t.n * q / 8 + 128) * 4);
    pipe_->InitBuffer(fewR_, (g * t.n + 128) * 4);
    pipe_->InitBuffer(fewO_, (g * t.n + 128) * 4);
}

__aicore__ inline bool GemvStridedBatchedKernelImpl::InitFewOutputs(const GemvStridedBatchedTilingData& t)
{
    if (!t.trans || !gemv_sb::Within(t.n, 1, 4) || !gemv_sb::Within(t.m, 8, 32) || t.batchCount < 16 ||
        t.lda != t.m || t.incy != 1 || t.beta != 0 || t.alpha != 1 || !gemv_sb::Within(t.incx, 1, 16) ||
        t.strideA < int64_t(t.m) * t.n || t.stridex < int64_t(t.m - 1) * t.incx + 1 || t.stridey != t.n ||
        t.batchCount % 16)
        return false;
    const uint32_t ib = t.dtype == 1 ? 4 : 2;
    const uint32_t q = t.m > 16 ? 32 : 16;
    const uint32_t g = t.batchCount < GetBlockNum() * 8 ? 8 : 16;
    if (t.strideA > 0x3fffffff || t.stridex > 0x3fffffff || t.stridey > 0x3fffffff)
        return false;
    InitFewOutputBuffers(t, ib, q, g);
    return true;
}

template <class I>
__aicore__ inline void GemvStridedBatchedKernelImpl::AccumulateFewOutputsLanes(uint64_t (&bits)[2], uint32_t count)
{
    using L = std::conditional_t<sizeof(I) == 2, half, float>;
    auto ar = fewA_.Get<I>();
    auto xr = fewX_.Get<I>();
    auto av = fewV_.Get<float>();
    auto xv = fewW_.Get<float>();
    auto amap = fewAx_.Get<int32_t>();
    auto xmap = fewIx_.Get<int32_t>();
    auto gathered = fewRaw_.Get<L>();
    const uint32_t rep = (count + (256 / sizeof(I)) - 1) / (256 / sizeof(I));
    if constexpr (sizeof(I) == 4) {
        Gather(
            av, ar.template ReinterpretCast<float>(), amap.template ReinterpretCast<uint32_t>(), 0, bits, rep,
            8);
        Gather(
            xv, xr.template ReinterpretCast<float>(), xmap.template ReinterpretCast<uint32_t>(), 0, bits, rep,
            8);
    } else {
        Gather(
            gathered, ar.template ReinterpretCast<L>(), amap.template ReinterpretCast<uint32_t>(), 0, bits, rep,
            8);
        PipeBarrier<PIPE_V>();
        Cast(av, gathered.template ReinterpretCast<I>(), RoundMode::CAST_NONE, count);
        PipeBarrier<PIPE_V>();
        Gather(
            gathered, xr.template ReinterpretCast<L>(), xmap.template ReinterpretCast<uint32_t>(), 0, bits, rep,
            8);
        PipeBarrier<PIPE_V>();
        Cast(xv, gathered.template ReinterpretCast<I>(), RoundMode::CAST_NONE, count);
    }
    PipeBarrier<PIPE_V>();
    Mul(av, av, xv, count);
    PipeBarrier<PIPE_V>();
}

template <class I, class O>
__aicore__ inline void GemvStridedBatchedKernelImpl::StoreFewOutputsOutput(
    GlobalTensor<I>& a, GlobalTensor<I>& x, GlobalTensor<O>& y, uint32_t g, uint32_t q, uint32_t xs,
    uint64_t (&bits)[2])
{
    const auto& t = tiling_;
    const uint32_t m = t.m;
    const uint32_t n = t.n;
    auto ar = fewA_.Get<I>();
    auto xr = fewX_.Get<I>();
    auto av = fewV_.Get<float>();
    auto amap = fewAx_.Get<int32_t>();
    auto tmp = fewMiddle_.Get<float>();
    auto rr = fewR_.Get<float>();
    auto out = fewO_.Get<O>();
    for (uint64_t b = uint64_t(GetBlockIdx()) * g; b < t.batchCount; b += uint64_t(GetBlockNum()) * g) {
        const uint32_t bs = t.batchCount - b < g ? t.batchCount - b : g;
        DataCopyExtParams ca{
            uint16_t(bs), m * n * uint32_t(sizeof(I)), uint32_t((t.strideA - m * n) * sizeof(I)), 0, 0};
        DataCopyExtParams cx{uint16_t(bs), xs * uint32_t(sizeof(I)), uint32_t((t.stridex - xs) * sizeof(I)), 0, 0};
        DataCopyPadExtParams<I> pad{false, 0, 0, static_cast<I>(0)};
        DataCopyPad(ar, a[b * t.strideA], ca, pad);
        DataCopyPad(xr, x[b * t.stridex], cx, pad);
        gemv_sb::WaitPipe<HardEvent::MTE2_V>(*pipe_);
        const uint32_t count = bs * n * q;
        AccumulateFewOutputsLanes<I>(bits, count);
        WholeReduceSum(rr, av, m, bs * n, 1, 1, q / 8);
        PipeBarrier<PIPE_V>();
        CastFromFloat(out, rr, bs * n);
        if (t.stridey == n) {
            DataCopyExtParams wr{1, bs * n * uint32_t(sizeof(O)), 0, 0, 0};
            gemv_sb::WaitPipe<HardEvent::V_MTE3>(*pipe_);
            DataCopyPad(y[b * t.stridey], out, wr);
        } else {
            // Expand each logical batch into its own minimum DMA block, preserving physical gaps.
            for (uint32_t j = 0; j < bs; ++j) {
                auto idx = amap;
                ArithProgression(idx, int32_t(j * n * sizeof(O)), int32_t(sizeof(O)), n);
                PipeBarrier<PIPE_V>();
                using OL = std::conditional_t<sizeof(O) == 2, half, float>;
                auto data = tmp.template ReinterpretCast<OL>();
                Gather(data, out.template ReinterpretCast<OL>(), idx.template ReinterpretCast<uint32_t>(), 0, n);
                PipeBarrier<PIPE_V>();
                DataCopyExtParams wr{1, n * uint32_t(sizeof(O)), 0, 0, 0};
                gemv_sb::WaitPipe<HardEvent::V_MTE3>(*pipe_);
                DataCopyPad(y[(b + j) * t.stridey], data.template ReinterpretCast<O>(), wr);
                gemv_sb::WaitPipe<HardEvent::MTE3_V>(*pipe_);
            }
        }
        gemv_sb::WaitPipe<HardEvent::MTE3_V>(*pipe_);
        gemv_sb::WaitPipe<HardEvent::V_MTE2>(*pipe_);
    }
}

template <class I, class O>
__aicore__ inline void GemvStridedBatchedKernelImpl::FewOutputs(
    GlobalTensor<I>& a, GlobalTensor<I>& x, GlobalTensor<O>& y)
{
    const auto& t = tiling_;
    const uint32_t g = fewGroup_;
    const uint32_t q = fewK_;
    const uint32_t m = t.m;
    const uint32_t n = t.n;
    const uint32_t sz = g * n * q;
    constexpr uint32_t ai = 32 / sizeof(I);
    const uint32_t xs = (m - 1) * t.incx + 1;
    const uint32_t xp = (xs + ai - 1) / ai * ai;
    const uint32_t ap = (m * n + ai - 1) / ai * ai;
    using L = std::conditional_t<sizeof(I) == 2, half, float>;
    auto av = fewV_.Get<float>();
    auto xv = fewW_.Get<float>();
    auto amap = fewAx_.Get<int32_t>();
    auto xmap = fewIx_.Get<int32_t>();
    auto gathered = fewRaw_.Get<L>();
    for (uint32_t b = 0; b < g; ++b)
        for (uint32_t j = 0; j < n; ++j) {
            ArithProgression(amap[(b * n + j) * q], int32_t((b * ap + j * m) * sizeof(I)), int32_t(sizeof(I)), m);
            ArithProgression(xmap[(b * n + j) * q], int32_t(b * xp * sizeof(I)), int32_t(t.incx * sizeof(I)), m);
        }
    uint64_t used = 0;
    for (uint32_t j = 0; j < 64; ++j)
        if (j % q < m)
            used |= uint64_t(1) << j;
    uint64_t bits[2] = {used, sizeof(I) == 2 ? used : 0};
    Duplicate(gathered, static_cast<L>(0), sz);
    Duplicate(av, 0.f, sz);
    Duplicate(xv, 0.f, sz);
    PipeBarrier<PIPE_V>();
    StoreFewOutputsOutput<I, O>(a, x, y, g, q, xs, bits);
}

__aicore__ inline bool GemvStridedBatchedKernelImpl::InitDirectDot(const GemvStridedBatchedTilingData& t)
{
    const uint64_t step = gemv_sb::IncrementMagnitude(t.incy);
    const uint64_t xs = gemv_sb::IncrementMagnitude(t.incx);
    if (t.batchCount > 4 || t.n < 64)
        return false;
    if (!t.trans || !gemv_sb::Within(t.m, 2, 64) || t.n < 32 || t.lda != t.m || t.alpha == 0 || t.alpha <= -64 ||
        t.alpha >= 64 || xs > 0x3fffffff || step > 0x3fffffff || (t.batchCount > 8 && t.n > 512))
        return false;
    const uint32_t ib = t.dtype == 1 ? 4 : 2;
    const uint32_t ia = 32 / ib;
    directPitch_ = (t.m + ia - 1) / ia * ia;
    const uint32_t fit = 8192 / directPitch_;
    directCap_ = fit < 256 ? fit : 256;
    directCap_ = directCap_ / 16 * 16;
    const uint32_t cap = directCap_;
    pipe_->InitBuffer(bufAIn_, (directPitch_ * cap + 128) * ib);
    if (ib == 2)
        pipe_->InitBuffer(bufA32_, (directPitch_ * cap + 128) * 4);
    pipe_->InitBuffer(bufXIn_, (64 * ia + 64) * ib);
    pipe_->InitBuffer(bufX32_, 128 * 4);
    pipe_->InitBuffer(directXPicked_, 128 * ib);
    pipe_->InitBuffer(directYStage_, (cap + 64) * 32);
    pipe_->InitBuffer(directMaps_, (2 * (cap + 64) + 64) * 4);
    pipe_->InitBuffer(bufDot_, (cap + 64) * 4);
    pipe_->InitBuffer(bufAcc_, (cap + 64) * 4);
    pipe_->InitBuffer(bufYIn_, (cap + 64) * 4);
    pipe_->InitBuffer(bufWork_, (cap + 64) * 4);
    return true;
}

template <class O, class IyType, class RevType>
__aicore__ inline void GemvStridedBatchedKernelImpl::ReduceDirectTile(
    uint32_t q, IyType& iy, RevType& rev, uint32_t width, LocalTensor<float>& mat)
{
    using OL = std::conditional_t<sizeof(O) == 2, half, float>;
    const auto& t = tiling_;
    const uint32_t m = t.m;
    auto vx = bufX32_.Get<float>();
    auto stage = directYStage_.Get<OL>();
    auto out = bufYIn_.Get<O>();
    auto sums = bufDot_.Get<float>();
    auto acc = bufAcc_.Get<float>();
    BinaryRepeatParams mul{1, 1, 1, uint8_t(q / 8), uint8_t(q / 8), 0};
    for (uint32_t i = 0; i < width; i += 128) {
        const uint32_t rows = width - i < 128 ? width - i : 128;
        Mul(mat[i * q], mat[i * q], vx, m, rows, mul);
    }
    PipeBarrier<PIPE_V>();
    for (uint32_t i = 0; i < width; i += 128) {
        const uint32_t rows = width - i < 128 ? width - i : 128;
        WholeReduceSum(sums[i], mat[i * q], m, rows, 1, 1, q / 8);
    }
    PipeBarrier<PIPE_V>();
    auto val = sums;
    if (t.incy < 0) {
        auto r = bufWork_.Get<float>();
        Gather(r, sums, rev.template ReinterpretCast<uint32_t>(), 0, width);
        PipeBarrier<PIPE_V>();
        val = r;
    }
    if (t.beta != 0) {
        auto dst = out.template ReinterpretCast<OL>();
        Gather(dst, stage, iy.template ReinterpretCast<uint32_t>(), 0, width);
        PipeBarrier<PIPE_V>();
        CastToFloat(acc, out, width);
        if (t.beta != 1) {
            Muls(acc, acc, t.beta, width);
            PipeBarrier<PIPE_V>();
        }
        Axpy(acc, val, t.alpha, width);
        val = acc;
    } else if (t.alpha != 1)
        Muls(val, val, t.alpha, width);
    PipeBarrier<PIPE_V>();
    CastFromFloat(out, val, width);
}

template <class I, class O, class IyType, class RevType>
__aicore__ inline void GemvStridedBatchedKernelImpl::ReduceDirectColumns(
    uint32_t q, IyType& iy, RevType& rev, uint32_t width)
{
    const auto& t = tiling_;
    const uint32_t m = t.m;
    auto aRaw = bufAIn_.Get<I>();
    auto mat = aRaw.template ReinterpretCast<float>();
    if constexpr (sizeof(I) == 2) {
        mat = bufA32_.Get<float>();
        Cast(mat, aRaw, RoundMode::CAST_NONE, width * q);
        PipeBarrier<PIPE_V>();
    }
    ReduceDirectTile<O, IyType, RevType>(q, iy, rev, width, mat);
}

template <class O>
__aicore__ inline void GemvStridedBatchedKernelImpl::StoreDirectDotOutput(
    GlobalTensor<O>& y, uint32_t sy, uint32_t width, uint64_t yb)
{
    using OL = std::conditional_t<sizeof(O) == 2, half, float>;
    auto stage = directYStage_.Get<OL>();
    auto out = bufYIn_.Get<O>();
    DataCopyExtParams wr{
        uint16_t(sy == 1 ? 1 : width), uint32_t((sy == 1 ? width : 1) * sizeof(O)), 0,
        uint32_t((sy - 1) * sizeof(O)), 0};
    if (sy == 1) {
        gemv_sb::WaitPipe<HardEvent::V_MTE3>(*pipe_);
        DataCopyPad(y[yb], out, wr);
    } else {
        BrcbRepeatParams br{1, 8};
        Brcb(stage, out.template ReinterpretCast<OL>(), (width + 7) / 8, br);
        gemv_sb::WaitPipe<HardEvent::V_MTE3>(*pipe_);
        DataCopyPad(y[yb], stage.template ReinterpretCast<O>(), wr);
    }
    gemv_sb::WaitPipe<HardEvent::MTE3_MTE2>(*pipe_);
    gemv_sb::WaitPipe<HardEvent::MTE3_V>(*pipe_);
    gemv_sb::WaitPipe<HardEvent::V_MTE2>(*pipe_);
}

__aicore__ inline GemvStridedBatchedKernelImpl::DirectDotLayout GemvStridedBatchedKernelImpl::MakeDirectDotLayout(
    const GemvStridedBatchedTilingData& t)
{
    const uint32_t m = t.m;
    const uint32_t n = t.n;
    const uint32_t cap = directCap_;
    const uint32_t q = directPitch_;
    const uint32_t sx = gemv_sb::IncrementMagnitude(t.incx);
    const uint32_t sy = gemv_sb::IncrementMagnitude(t.incy);
    const uint64_t items = uint64_t(t.batchCount) * n;
    const uint64_t per = ((items + GetBlockNum() - 1) / GetBlockNum() + 7) / 8 * 8;
    const uint64_t begin = GetBlockIdx() * per;
    const uint64_t end = items < begin + per ? items : begin + per;
    return {m, n, cap, q, sx, sy, begin, end};
}

template <class I, class O>
__aicore__ inline void GemvStridedBatchedKernelImpl::GatherDirectDotWeights(
    DirectDotViews<I, O>& views, uint32_t length)
{
    using L = std::conditional_t<sizeof(I) == 2, half, float>;
    Gather(
        views.xr, views.rawX.template ReinterpretCast<L>(),
        views.ix.template ReinterpretCast<uint32_t>(), 0, length);
    PipeBarrier<PIPE_V>();
    auto xt = views.xr.template ReinterpretCast<I>();
    CastToFloat(views.vx, xt, length);
}

template <class I, class O, class LayoutType>
__aicore__ inline void GemvStridedBatchedKernelImpl::StoreDirectDotInputOutput(
    GlobalTensor<I>& a, GlobalTensor<I>& x, GlobalTensor<O>& y, LayoutType& layout, uint32_t xByte, uint32_t yByte,
    DirectDotViews<I, O>& views)
{
    const auto& t = tiling_;
    auto iy = views.ix[64];
    auto rev = iy[layout.cap + 64];
    ArithProgression(
        views.ix, t.incx < 0 ? int32_t((layout.m - 1) * xByte) : 0, t.incx < 0 ? -int32_t(xByte) : int32_t(xByte),
        layout.m);
    ArithProgression(iy, 0, int32_t(yByte), layout.cap);
    PipeBarrier<PIPE_V>();
    DataCopyPadExtParams<I> pi{false, 0, 0, static_cast<I>(0)};
    DataCopyPadExtParams<O> po{false, 0, 0, static_cast<O>(0)};
    for (uint64_t pos = layout.begin; pos < layout.end;) {
        const uint64_t b = pos / layout.n;
        uint32_t first = pos % layout.n;
        const uint64_t stop = (b + 1) * layout.n < layout.end ? (b + 1) * layout.n : layout.end;
        DataCopyExtParams cx{
            uint16_t(layout.sx == 1 ? 1 : layout.m), uint32_t((layout.sx == 1 ? layout.m : 1) * sizeof(I)),
            uint32_t((layout.sx - 1) * sizeof(I)), 0, 0};
        DataCopyPad(views.rawX, x[b * t.stridex], cx, pi);
        bool fresh = true;
        while (pos < stop) {
            const uint32_t width = stop - pos < layout.cap ? stop - pos : layout.cap;
            DataCopyExtParams ca{uint16_t(width), layout.m * uint32_t(sizeof(I)), 0, 0, 0};
            DataCopyPad(views.aRaw, a[b * t.strideA + uint64_t(first) * layout.m], ca, pi);
            const uint64_t yb = b * t.stridey + (t.incy > 0 ? first : layout.n - first - width) * layout.sy;
            DataCopyExtParams cy{
                uint16_t(layout.sy == 1 ? 1 : width), uint32_t((layout.sy == 1 ? width : 1) * sizeof(O)),
                uint32_t((layout.sy - 1) * sizeof(O)), 0, 0};
            if (t.beta != 0)
                DataCopyPad(views.stage.template ReinterpretCast<O>(), y[yb], cy, po);
            if (t.incy < 0)
                ArithProgression(rev, int32_t((width - 1) * sizeof(float)), -int32_t(sizeof(float)), width);
            PipeBarrier<PIPE_V>();
            gemv_sb::WaitPipe<HardEvent::MTE2_V>(*pipe_);
            if (fresh) {
                GatherDirectDotWeights(views, layout.m);
                fresh = false;
            }
            ReduceDirectColumns<I, O>(layout.q, iy, rev, width);
            StoreDirectDotOutput<O>(y, layout.sy, width, yb);
            pos += width;
            first += width;
        }
    }
}

template <class I, class O>
__aicore__ inline void GemvStridedBatchedKernelImpl::DirectDot(
    GlobalTensor<I>& a, GlobalTensor<I>& x, GlobalTensor<O>& y)
{
    const auto& t = tiling_;
    const auto layout = MakeDirectDotLayout(t);
    if (layout.begin >= layout.end)
        return;
    using L = std::conditional_t<sizeof(I) == 2, half, float>;
    using OL = std::conditional_t<sizeof(O) == 2, half, float>;
    const uint32_t xByte = layout.sx == 1 ? sizeof(I) : 32;
    const uint32_t yByte = layout.sy == 1 ? sizeof(O) : 32;
    DirectDotViews<I, O> views{
        bufAIn_.Get<I>(),
        bufXIn_.Get<I>(),
        bufX32_.Get<float>(),
        directXPicked_.Get<L>(),
        directYStage_.Get<OL>(),
        directMaps_.Get<int32_t>()};
    StoreDirectDotInputOutput<I, O>(a, x, y, layout, xByte, yByte, views);
}

} // namespace gemv_sb::device
