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

template <class I, class O>
__aicore__ inline void GemvStridedBatchedKernelImpl::ReducePipelinedColumns(
    uint32_t n, LocalTensor<std::conditional_t<sizeof(I) == 2, half, float>>& xvalues, LocalTensor<O>& out,
    LocalTensor<std::conditional_t<sizeof(I) == 2, half, float>>& aa)
{
    using L = std::conditional_t<sizeof(I) == 2, half, float>;
    constexpr uint32_t M = 63;
    constexpr uint32_t Q = 64;
    auto ai = dAi_.Get<int32_t>();
    auto mat = dMat_.Get<float>();
    auto w = dW_.Get<float>();
    auto dot = dSum_.Get<float>();
    auto temp = dHalf_.Get<L>();
    if constexpr (sizeof(I) == 4)
        Gather(mat, aa, ai.template ReinterpretCast<uint32_t>(), 0, n * Q);
    else
        Gather(temp, aa, ai.template ReinterpretCast<uint32_t>(), 0, n * Q);
    PipeBarrier<PIPE_V>();
    auto xx = xvalues.template ReinterpretCast<I>();
    CastToFloat(w, xx, M);
    if constexpr (sizeof(I) == 2) {
        auto q = temp.template ReinterpretCast<I>();
        Cast(mat, q, RoundMode::CAST_NONE, n * Q);
        PipeBarrier<PIPE_V>();
    }
    BinaryRepeatParams rep{1, 1, 1, 8, 8, 0};
    Mul(mat, mat, w, M, n, rep);
    PipeBarrier<PIPE_V>();
    WholeReduceSum(dot, mat, M, n, 1, 1, 8);
    PipeBarrier<PIPE_V>();
    if constexpr (sizeof(O) == 4)
        out = dot.template ReinterpretCast<O>();
    else
        CastFromFloat(out, dot, n);
}

template <class I, class O>
__aicore__ inline void GemvStridedBatchedKernelImpl::BuildPipe63Offsets(uint32_t xs, uint32_t yp)
{
    const auto& t = tiling_;
    constexpr uint32_t M = 63;
    constexpr uint32_t Q = 64;
    const uint32_t n = t.n;
    auto ai = dAi_.Get<int32_t>();
    auto xi = dXi_.Get<int32_t>();
    auto yi = dYi_.Get<int32_t>();
    auto mat = dMat_.Get<float>();
    auto it = mat.template ReinterpretCast<int32_t>();
    CreateVecIndex(it, 0, n * Q);
    PipeBarrier<PIPE_V>();
    ShiftRight(ai, it, 6, n * Q);
    PipeBarrier<PIPE_V>();
    Sub(ai, it, ai, n * Q);
    PipeBarrier<PIPE_V>();
    Muls(ai, ai, int32_t(sizeof(I)), n * Q);
    ArithProgression(xi, t.incx > 0 ? 0 : int32_t((xs - 1) * sizeof(I)), int32_t(t.incx * int64_t(sizeof(I))), M);
    CreateVecIndex(yi, 0, yp);
    PipeBarrier<PIPE_V>();
    ShiftRight(yi, yi, 4, yp);
    PipeBarrier<PIPE_V>();
    Muls(yi, yi, -int32_t(sizeof(O)), yp);
    PipeBarrier<PIPE_V>();
    Adds(yi, yi, int32_t((n - 1) * sizeof(O)), yp);
    PipeBarrier<PIPE_V>();
}

__aicore__ inline GemvStridedBatchedKernelImpl::Pipe63Layout GemvStridedBatchedKernelImpl::MakePipe63Layout(
    const GemvStridedBatchedTilingData& t, const uint32_t M)
{
    const uint32_t n = t.n;
    const uint32_t np = (n + 15) / 16 * 16;
    const uint32_t ap = (n * M + 31) / 32 * 32;
    const uint32_t sx = t.incx < 0 ? -t.incx : t.incx;
    const uint32_t xs = 1 + 62 * sx;
    const uint32_t xp = (xs + 31) / 32 * 32;
    const uint32_t ys = 1 + (n - 1) * 16;
    const uint32_t yp = (ys + 31) / 32 * 32;
    return {n, np, ap, xs, xp, ys, yp};
}

template <class I, class O, class LayoutType>
__aicore__ inline void GemvStridedBatchedKernelImpl::InitPipe63Buffers(LayoutType& layout)
{
    using L = std::conditional_t<sizeof(I) == 2, half, float>;
    constexpr uint32_t Q = 64;
    pipe_->InitBuffer(dA_, 2 * layout.ap * sizeof(I));
    pipe_->InitBuffer(dX_, 2 * layout.xp * sizeof(I));
    pipe_->InitBuffer(dY_, 2 * layout.yp * sizeof(O));
    pipe_->InitBuffer(dMat_, (layout.n * Q + 64) * 4);
    pipe_->InitBuffer(dHalf_, (layout.n * Q + 64) * sizeof(L));
    pipe_->InitBuffer(dAi_, (layout.n * Q + 64) * 4);
    pipe_->InitBuffer(dXi_, Q * 4);
    pipe_->InitBuffer(dYi_, (layout.yp + 128) * 4);
    pipe_->InitBuffer(dW_, 2 * Q * 4);
    pipe_->InitBuffer(dSum_, layout.np * 4);
    pipe_->InitBuffer(dOut_, layout.np * sizeof(O));
}

template <class I, class O>
__aicore__ inline void GemvStridedBatchedKernelImpl::GatherPipe63Lanes(
    const Pipe63Layout& layout, Pipe63Views<I, O>& views,
    LocalTensor<std::conditional_t<sizeof(I) == 2, half, float>>& xvalues, uint32_t whole, uint32_t left,
    uint64_t (&mask)[2], uint64_t (&tail)[2], uint32_t bank)
{
    using L = std::conditional_t<sizeof(I) == 2, half, float>;
    using OL = std::conditional_t<sizeof(O) == 2, half, float>;
    constexpr uint32_t M = 63;
    auto out = dOut_.Get<O>();
    constexpr uint32_t lanes = 256 / sizeof(O);
    Gather(
        xvalues, views.xin[bank * layout.xp].template ReinterpretCast<L>(),
        views.xi.template ReinterpretCast<uint32_t>(), 0, M);
    auto aa = views.raw[bank * layout.ap].template ReinterpretCast<L>();
    ReducePipelinedColumns<I, O>(layout.n, xvalues, out, aa);
    auto yw = views.ywin[bank * layout.yp].template ReinterpretCast<OL>();
    auto vals = out.template ReinterpretCast<OL>();
    if (whole)
        Gather(yw, vals, views.yi.template ReinterpretCast<uint32_t>(), 0, mask, whole, 8);
    if (left)
        Gather(
            yw[whole * lanes], vals, views.yi[whole * lanes].template ReinterpretCast<uint32_t>(), 0, tail, 1, 8);
}

template <class I, class O>
__aicore__ inline bool GemvStridedBatchedKernelImpl::TryStorePipe63Output(
    GlobalTensor<I>& a, GlobalTensor<I>& x, GlobalTensor<O>& y, const Pipe63Layout& layout,
    Pipe63Views<I, O>& views, LocalTensor<std::conditional_t<sizeof(I) == 2, half, float>>& xvalues)
{
    const auto& t = tiling_;
    constexpr uint32_t M = 63;
    BuildPipe63Offsets<I, O>(layout.xs, layout.yp);
    constexpr uint32_t lanes = 256 / sizeof(O);
    const uint32_t whole = layout.ys / lanes;
    const uint32_t left = layout.ys % lanes;
    uint64_t bits = 0x0001000100010001ULL;
    uint64_t mask[2] = {bits, sizeof(O) == 2 ? bits : 0};
    uint64_t tail[2] = {0, 0};
    for (uint32_t i = 0; i < left; i += 16)
        tail[i / 64] |= uint64_t(1) << (i % 64);
    const uint64_t begin = uint64_t(t.batchCount) * GetBlockIdx() / GetBlockNum();
    const uint64_t end = uint64_t(t.batchCount) * (GetBlockIdx() + 1) / GetBlockNum();
    if (begin >= end)
        return true;
    DataCopyExtParams ca{1, layout.n * M * uint32_t(sizeof(I)), 0, 0, 0};
    DataCopyExtParams cx{1, layout.xs * uint32_t(sizeof(I)), 0, 0, 0};
    DataCopyExtParams cy{1, layout.ys * uint32_t(sizeof(O)), 0, 0, 0};
    DataCopyPadExtParams<I> pi{false, 0, 0, static_cast<I>(0)};
    DataCopyPadExtParams<O> po{false, 0, 0, static_cast<O>(0)};
    DataCopyPad(views.raw, a[begin * t.strideA], ca, pi);
    DataCopyPad(views.xin, x[begin * t.stridex], cx, pi);
    DataCopyPad(views.ywin, y[begin * t.stridey], cy, po);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    uint32_t bank = 0;
    for (uint64_t b = begin; b < end; ++b) {
        const event_t ev = bank ? EVENT_ID1 : EVENT_ID0;
        const event_t other = bank ? EVENT_ID0 : EVENT_ID1;
        if (b + 1 < end) {
            if (b > begin)
                WaitFlag<HardEvent::MTE3_MTE2>(other);
            DataCopyPad(views.raw[(1 - bank) * layout.ap], a[(b + 1) * t.strideA], ca, pi);
            DataCopyPad(views.xin[(1 - bank) * layout.xp], x[(b + 1) * t.stridex], cx, pi);
            DataCopyPad(views.ywin[(1 - bank) * layout.yp], y[(b + 1) * t.stridey], cy, po);
            SetFlag<HardEvent::MTE2_V>(other);
        }
        WaitFlag<HardEvent::MTE2_V>(ev);
        GatherPipe63Lanes<I, O>(layout, views, xvalues, whole, left, mask, tail, bank);
        SetFlag<HardEvent::V_MTE3>(ev);
        WaitFlag<HardEvent::V_MTE3>(ev);
        DataCopyPad(y[b * t.stridey], views.ywin[bank * layout.yp], cy);
        if (b + 2 < end)
            SetFlag<HardEvent::MTE3_MTE2>(ev);
        bank = 1 - bank;
    }
    return false;
}

template <class I, class O>
__aicore__ inline void GemvStridedBatchedKernelImpl::Pipe63(GlobalTensor<I>& a, GlobalTensor<I>& x, GlobalTensor<O>& y)
{
    const auto& t = tiling_;
    constexpr uint32_t M = 63;
    constexpr uint32_t Q = 64;
    const auto layout = MakePipe63Layout(t, M);
    using L = std::conditional_t<sizeof(I) == 2, half, float>;
    InitPipe63Buffers<I, O>(layout);
    Pipe63Views<I, O> views{
        dA_.Get<I>(),
        dX_.Get<I>(),
        dY_.Get<O>(),
        dXi_.Get<int32_t>(),
        dYi_.Get<int32_t>(),
        dW_.Get<float>()};
    auto xvalues = views.w[Q].template ReinterpretCast<L>();
    if (TryStorePipe63Output<I, O>(a, x, y, layout, views, xvalues)) {
        return;
    }
    PipeBarrier<PIPE_ALL>();
}

__aicore__ inline bool GemvStridedBatchedKernelImpl::InitPiped31(const GemvStridedBatchedTilingData& t)
{
    if (!t.trans || t.m != 31 || t.n < 256 || t.batchCount < 8 || t.lda != 31 || t.alpha != 1 || t.beta != 0 ||
        (t.incy != 1 && t.incy != -16) || t.incx == 0 || t.incx > 64 || t.incx < -64)
        return false;
    const uint32_t ib = t.dtype == 1 ? 4 : 2;
    const uint32_t ob = t.dtype == 0 || t.dtype == 3 ? 2 : 4;
    piped31_ = true;
    pipe_->InitBuffer(pRaw_, 2 * 7936 * ib);
    if (ib == 2)
        pipe_->InitBuffer(pMatrix_, 7936 * 4);
    pipe_->InitBuffer(pWeight_, 7936 * 4);
    pipe_->InitBuffer(pIndex_, 256 * 4);
    pipe_->InitBuffer(pOut_, 2 * 256 * 4);
    pipe_->InitBuffer(pStore_, 2 * 256 * ob);
    pipe_->InitBuffer(pScratch_, 256 * 4);
    pipe_->InitBuffer(pVec_, 64 * 4);
    pipe_->InitBuffer(pSrc_, (31 * 64 + 64) * ib);
    pipe_->InitBuffer(pOrder_, (256 + 64) * 4);
    if (t.incy != 1) {
        pipe_->InitBuffer(pStrided_, 2 * 4096 * ob);
        pipe_->InitBuffer(pScatterMap_, 4096 * 4);
    }
    return true;
}

template <class O>
__aicore__ inline void GemvStridedBatchedKernelImpl::ReadYBank(
    GlobalTensor<O>& y, uint32_t bank, uint64_t b, uint32_t off, uint32_t cols)
{
    if (tiling_.incy != -16)
        return;
    auto win = pStrided_.Get<O>();
    DataCopyExtParams cp{1, (1 + 16 * (cols - 1)) * uint32_t(sizeof(O)), 0, 0, 0};
    DataCopyPadExtParams<O> pad{false, 0, 0, static_cast<O>(0)};
    DataCopyPad(win[bank * 4096], y[b * tiling_.stridey + uint64_t(tiling_.n - off - cols) * 16], cp, pad);
}

template <class O>
__aicore__ inline void GemvStridedBatchedKernelImpl::BuildPiped31Offsets()
{
    const auto& t = tiling_;
    if (t.incy == -16) {
        auto map = pScatterMap_.Get<int32_t>();
        CreateVecIndex(map, 0, 4096);
        PipeBarrier<PIPE_V>();
        ShiftRight(map, map, 4, 4096);
        PipeBarrier<PIPE_V>();
        Muls(map, map, int32_t(sizeof(O)), 4096);
        PipeBarrier<PIPE_V>();
    }
}

template <class I>
__aicore__ inline void GemvStridedBatchedKernelImpl::GatherPiped31Lanes(uint64_t& prev, uint64_t b)
{
    using L = std::conditional_t<sizeof(I) == 2, half, float>;
    constexpr uint32_t M = 31;
    constexpr uint32_t B = 7936;
    auto xin = pSrc_.Get<I>();
    auto xvec = pVec_.Get<float>();
    auto iid = pIndex_.Get<int32_t>();
    auto aux = pOrder_.Get<int32_t>();
    auto weight = pWeight_.Get<float>();
    if (b != prev) {
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
        auto lane = pScratch_.Get<L>();
        Gather(lane, xin.template ReinterpretCast<L>(), aux.template ReinterpretCast<uint32_t>(), 0, M);
        PipeBarrier<PIPE_V>();
        auto xt = lane.template ReinterpretCast<I>();
        CastToFloat(xvec, xt, M);
        Gather(weight, xvec, iid.template ReinterpretCast<uint32_t>(), 0, 8 * M);
        PipeBarrier<PIPE_V>();
        for (uint32_t have = 8 * M; have < B; have *= 2) {
            Muls(weight[have], weight, 1.f, have);
            PipeBarrier<PIPE_V>();
        }
        prev = b;
    }
}

template <class O, class DestType>
__aicore__ inline void GemvStridedBatchedKernelImpl::StorePiped31Output(
    GlobalTensor<O>& y, uint32_t bank, uint64_t b, uint32_t off, uint32_t cols, event_t ev, DestType& dest)
{
    const auto& t = tiling_;
    auto reverse = pScratch_.Get<float>();
    PipeBarrier<PIPE_V>();
    CastFromFloat(dest, reverse, cols);
    using OL = std::conditional_t<sizeof(O) == 2, half, float>;
    auto broad = pStrided_.Get<OL>()[bank * 4096];
    auto map = pScatterMap_.Get<uint32_t>();
    constexpr uint32_t lanes = 256 / sizeof(O);
    const uint32_t len = 1 + 16 * (cols - 1);
    const uint32_t full = len / lanes;
    const uint32_t tail = len % lanes;
    uint64_t bits = 0x0001000100010001ULL;
    uint64_t masked[2] = {bits, sizeof(O) == 2 ? bits : 0};
    if (full)
        Gather(broad, dest.template ReinterpretCast<OL>(), map, 0, masked, full, 8);
    if (tail) {
        uint64_t rem[2] = {0, 0};
        for (uint32_t i = 0; i < tail; i += 16)
            rem[i / 64] |= uint64_t(1) << (i % 64);
        Gather(broad[full * lanes], dest.template ReinterpretCast<OL>(), map[full * lanes], 0, rem, 1, 8);
    }
    DataCopyExtParams cp{1, len * uint32_t(sizeof(O)), 0, 0, 0};
    SetFlag<HardEvent::V_MTE3>(ev);
    WaitFlag<HardEvent::V_MTE3>(ev);
    DataCopyPad(y[b * t.stridey + uint64_t(t.n - off - cols) * 16], broad.template ReinterpretCast<O>(), cp);
}

__aicore__ inline GemvStridedBatchedKernelImpl::Piped31Layout GemvStridedBatchedKernelImpl::MakePiped31Layout(
    const GemvStridedBatchedTilingData& t)
{
    const uint32_t cores = GetBlockNum();
    if (cores == 0) {
        return {};
    }
    const uint32_t panels = (t.n + PIPED31_COLUMNS - 1) / PIPED31_COLUMNS;
    const uint32_t id = GetBlockIdx();
    const uint64_t jobs = uint64_t(t.batchCount) * panels;
    const uint64_t begin = jobs * id / cores;
    const uint64_t end = jobs * (id + 1) / cores;
    return {panels, begin, end};
}

template <class I, class O, class LayoutType>
__aicore__ inline void GemvStridedBatchedKernelImpl::CopyPiped31Tile(
    GlobalTensor<I>& a, GlobalTensor<O>& y, LayoutType& layout, DataCopyPadExtParams<I>& pi, uint32_t bank,
    DataCopyExtParams& ap, uint64_t job, event_t other)
{
    const auto& t = tiling_;
    constexpr uint32_t M = 31;
    constexpr uint32_t N = 256;
    constexpr uint32_t B = 7936;
    auto src = pRaw_.Get<I>();
    if (job + 1 < layout.end) {
        if (job > layout.begin) {
            WaitFlag<HardEvent::V_MTE2>(other);
            if (t.incy == -16)
                WaitFlag<HardEvent::MTE3_MTE2>(other);
        }
        const uint64_t bn = (job + 1) / layout.panels;
        const uint32_t first = (job + 1) % layout.panels * N;
        ap.blockLen = (t.n - first < N ? t.n - first : N) * M * sizeof(I);
        DataCopyPad(src[(1 - bank) * B], a[bn * t.strideA + uint64_t(first) * M], ap, pi);
        ReadYBank(y, 1 - bank, bn, first, t.n - first < N ? t.n - first : N);
        SetFlag<HardEvent::MTE2_V>(other);
    }
}

template <class I>
__aicore__ inline void GemvStridedBatchedKernelImpl::InitPiped31Input()
{
    const auto& t = tiling_;
    constexpr uint32_t M = 31;
    auto aux = pOrder_.Get<int32_t>();
    auto tmp = pScratch_.Get<int32_t>();
    auto weight = pWeight_.Get<float>();
    auto iid = pIndex_.Get<int32_t>();
    const int32_t sx = t.incx < 0 ? -t.incx : t.incx;
    ArithProgression(aux, t.incx < 0 ? int32_t((M - 1) * sx * sizeof(I)) : 0, int32_t(t.incx * int64_t(sizeof(I))), M);
    BuildRepeatedInputOffsets(tmp, weight, iid, iid, M, 8 * M);
    PipeBarrier<PIPE_V>();
    gemv_sb::WaitPipe<HardEvent::V_MTE2>(*pipe_);
}

__aicore__ inline void GemvStridedBatchedKernelImpl::ReducePiped31Lanes(
    LocalTensor<float> value, LocalTensor<float> mat, uint32_t cols)
{
    constexpr uint32_t rows = 31;
    constexpr uint64_t span = (uint64_t(1) << rows) - 1;
#pragma unroll
    for (uint32_t h = 0; h < 8; ++h) {
        if (h >= cols) {
            break;
        }
        const uint32_t lead = (h * rows) % 8;
        uint64_t mask[2] = {span << lead, 0};
        WholeReduceSum(value[h], mat[h * rows - lead], mask, (cols - h + 7) / 8, 8, 1, rows);
    }
}

template <class I>
__aicore__ inline void GemvStridedBatchedKernelImpl::ReducePiped31Bank(
    uint32_t bank, uint32_t cols, bool waitForOutput, event_t ev)
{
    constexpr uint32_t B = 7936;
    constexpr uint32_t N = PIPED31_COLUMNS;
    constexpr uint32_t M = 31;
    auto src = pRaw_.Get<I>();
    auto sums = pOut_.Get<float>();
    auto weight = pWeight_.Get<float>();
    auto curr = src[bank * B];
    auto mat = curr.template ReinterpretCast<float>();
    if constexpr (sizeof(I) == 2) {
        mat = pMatrix_.Get<float>();
        Cast(mat, curr, RoundMode::CAST_NONE, cols * M);
        PipeBarrier<PIPE_V>();
    }
    Mul(mat, mat, weight, cols * M);
    PipeBarrier<PIPE_V>();
    if (waitForOutput)
        WaitFlag<HardEvent::MTE3_V>(ev);
    ReducePiped31Lanes(sums[bank * N], mat, cols);
}

template <class O>
__aicore__ inline void GemvStridedBatchedKernelImpl::WritePiped31Bank(
    GlobalTensor<O>& y, uint32_t bank, uint64_t b, uint32_t off, uint32_t cols, event_t ev, bool reuse)
{
    const auto& t = tiling_;
    constexpr uint32_t N = PIPED31_COLUMNS;
    auto value = pOut_.Get<float>()[bank * N];
    auto out = pStore_.Get<O>();
    auto grid = pOrder_.Get<int32_t>()[64];
    auto dest = out[bank * N];
    if (t.incy == 1) {
        CastFromFloat(dest, value, cols);
        DataCopyExtParams cp{1, cols * uint32_t(sizeof(O)), 0, 0, 0};
        SetFlag<HardEvent::V_MTE3>(ev);
        WaitFlag<HardEvent::V_MTE3>(ev);
        DataCopyPad(y[b * t.stridey + off], dest, cp);
    } else {
        ArithProgression(grid, int32_t((cols - 1) * 4), -4, cols);
        PipeBarrier<PIPE_V>();
        auto reverse = pScratch_.Get<float>();
        Gather(reverse, value, grid.template ReinterpretCast<uint32_t>(), 0, cols);
        StorePiped31Output<O>(y, bank, b, off, cols, ev, dest);
        if (reuse)
            SetFlag<HardEvent::MTE3_MTE2>(ev);
    }
    if (reuse)
        SetFlag<HardEvent::MTE3_V>(ev);
}

template <class I, class O>
__aicore__ inline void GemvStridedBatchedKernelImpl::Piped31(GlobalTensor<I>& a, GlobalTensor<I>& x, GlobalTensor<O>& y)
{
    const auto& t = tiling_;
    constexpr uint32_t M = 31;
    constexpr uint32_t N = PIPED31_COLUMNS;
    const auto layout = MakePiped31Layout(t);
    if (layout.begin >= layout.end)
        return;
    auto src = pRaw_.Get<I>();
    auto xin = pSrc_.Get<I>();
    const int32_t sx = t.incx < 0 ? -t.incx : t.incx;
    InitPiped31Input<I>();
    DataCopyPadExtParams<I> pi{false, 0, 0, static_cast<I>(0)};
    BuildPiped31Offsets<O>();
    uint32_t bank = 0;
    uint64_t prev = ~uint64_t(0);
    const uint64_t b0 = layout.begin / layout.panels;
    const uint32_t f0 = layout.begin % layout.panels * N;
    DataCopyExtParams ap{1, (t.n - f0 < N ? t.n - f0 : N) * M * uint32_t(sizeof(I)), 0, 0, 0};
    DataCopyPad(src, a[b0 * t.strideA + uint64_t(f0) * M], ap, pi);
    ReadYBank(y, 0, b0, f0, t.n - f0 < N ? t.n - f0 : N);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    for (uint64_t job = layout.begin; job < layout.end; ++job) {
        const uint64_t b = job / layout.panels;
        const uint32_t off = job % layout.panels * N;
        const uint32_t cols = t.n - off < N ? t.n - off : N;
        const event_t ev = bank ? EVENT_ID1 : EVENT_ID0;
        const event_t other = bank ? EVENT_ID0 : EVENT_ID1;
        if (b != prev) {
            DataCopyExtParams cx{1, (1 + (M - 1) * sx) * uint32_t(sizeof(I)), 0, 0, 0};
            DataCopyPad(xin, x[b * t.stridex], cx, pi);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
        }
        CopyPiped31Tile<I, O>(a, y, layout, pi, bank, ap, job, other);
        GatherPiped31Lanes<I>(prev, b);
        WaitFlag<HardEvent::MTE2_V>(ev);
        ReducePiped31Bank<I>(bank, cols, job >= layout.begin + 2, ev);
        PipeBarrier<PIPE_V>();
        if (job + 2 < layout.end)
            SetFlag<HardEvent::V_MTE2>(ev);
        WritePiped31Bank(y, bank, b, off, cols, ev, job + 2 < layout.end);
        bank = 1 - bank;
    }
    PipeBarrier<PIPE_ALL>();
}

} // namespace gemv_sb::device
