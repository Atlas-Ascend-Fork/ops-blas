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

template <class JType, class FlagType>
__aicore__ inline void GemvStridedBatchedKernelImpl::BuildRaggedOffsets(
    uint32_t cap, bool extra, uint32_t q, uint32_t blocks, uint32_t len, LocalTensor<int32_t>& seq, JType& j,
    FlagType& flag)
{
    auto ed = ragEdge_.Get<int32_t>();
    PipeBarrier<PIPE_V>();
    Adds(flag, flag, int32_t(extra ? 9 : 7), len);
    Adds(ed, ed, int32_t(-8448), len);
    PipeBarrier<PIPE_V>();
    Maxs(flag, flag, int32_t(0), len);
    PipeBarrier<PIPE_V>();
    Mins(flag, flag, int32_t(1), len);
    PipeBarrier<PIPE_V>();
    Mul(ed, ed, flag, len);
    PipeBarrier<PIPE_V>();
    Adds(ed, ed, int32_t(8448), len);
    PipeBarrier<PIPE_V>();
    Muls(ed, ed, int32_t(4), len);
    PipeBarrier<PIPE_V>();
    // Pack each row's regular blocks after the large contiguous reduction.
    const uint32_t size = cap * blocks;
    CreateVecIndex(seq, 0, size);
    PipeBarrier<PIPE_V>();
    uint32_t power = 0;
    while ((1U << power) < q)
        ++power;
    ShiftRight(j, seq, int32_t(power), size);
    PipeBarrier<PIPE_V>();
    auto map = ragBody_.Get<int32_t>();
    if (extra)
        Add(map, seq, j, size);
    else
        Sub(map, seq, j, size);
    PipeBarrier<PIPE_V>();
    Muls(map, map, int32_t(4), size);
    PipeBarrier<PIPE_V>();
}

template <typename I, typename O>
__aicore__ inline void GemvStridedBatchedKernelImpl::StoreRaggedOutput(
    GlobalTensor<O>& y, int64_t sy, uint32_t first, uint32_t width)
{
    auto vals = bufRed_.Get<float>();
    auto temp = bufAcc_.Get<float>();
    auto out = bufYIn_.Get<O>();
    if (thickY_) {
        WindowStore(y, sy, first, width, vals);
    } else {
        auto result = vals;
        if (tiling_.beta != 0) {
            InitYAcc<I, O>(y, sy, first, width, temp);
            Axpy(temp, vals, tiling_.alpha, width);
            result = temp;
        } else
            Muls(vals, vals, tiling_.alpha, width);
        PipeBarrier<PIPE_V>();
        CastFromFloat(out, result, width);
        StoreStridedVec(y, sy, tiling_.incy, first, width, out);
    }
}

template <class DstType>
__aicore__ inline void GemvStridedBatchedKernelImpl::ReduceRaggedTile(
    uint32_t blocks, uint64_t (&mask)[2], LocalTensor<float>& flat, uint32_t cols, uint32_t len, DstType& dst,
    bool skew)
{
    auto ed = ragEdge_.Get<int32_t>();
    auto body = bufWork_.Get<float>();
    auto g = bufDot_.Get<float>();
    auto temp = bufAcc_.Get<float>();
    if (skew) {
        const uint32_t groups = cols / 8;
        for (uint32_t b = 0; b < groups; ++b)
            BlockReduceSum(body[b * 128], flat[b * 1032], 16, 64, 1, 1, 8);
        constexpr uint64_t firstBits = 0x80c0e0f0f8fcfeffULL;
        constexpr uint64_t lastBits = 0xff7f3f1f0f070301ULL;
        uint64_t leading[2] = {firstBits, 0};
        uint64_t trailing[2] = {lastBits, 0};
        BlockReduceSum(g, flat, groups, leading, 1, 16, 129);
        BlockReduceSum(g[64], flat[128], groups, trailing, 1, 16, 129);
        PipeBarrier<PIPE_V>();
        WholeReduceSum(dst, body, mask, cols, 1, 1, 2);
        Add(temp, g, g[64], cols);
    } else {
        BlockReduceSum(body, flat, (len + 63) / 64, 64, 1, 1, 8);
        PipeBarrier<PIPE_V>();
        Gather(g, body, ragBody_.Get<uint32_t>(), 0, cols * blocks);
        PipeBarrier<PIPE_V>();
        WholeReduceSum(dst, g, mask, cols, 1, 1, blocks / 8);
        PipeBarrier<PIPE_V>();
        Gather(g, flat, ed.template ReinterpretCast<uint32_t>(), 0, cols * 16);
    }
}

template <typename I, typename O, uint32_t M>
__aicore__ inline void GemvStridedBatchedKernelImpl::BuildRaggedInputOffsets(
    uint32_t m, uint32_t cap, bool fast, bool extra, uint32_t q, uint32_t blocks, RaggedViews<I, O>& views)
{
    PipeBarrier<PIPE_V>();
    Muls(views.ix, views.ix, int32_t(fast ? sizeof(I) * tiling_.incx : 4), 8 * m);
    PipeBarrier<PIPE_V>();
    if (M != 129 || (tiling_.n & 7)) {
        // Each eight-column group starts on a block boundary. At most nine
        // products sit on the two sides of the shared, regularly spaced body.
        const uint32_t len = cap * 16;
        auto seq = views.exp.template ReinterpretCast<int32_t>();
        auto lane = seq[2048];
        auto col = seq[4096];
        auto j = seq[6144];
        auto delta = views.raw.template ReinterpretCast<int32_t>();
        auto flag = delta[2048];
        CreateVecIndex(seq, 0, len);
        PipeBarrier<PIPE_V>();
        ShiftRight(col, seq, int32_t(4), len);
        PipeBarrier<PIPE_V>();
        Muls(lane, col, int32_t(16), len);
        ShiftRight(j, col, int32_t(3), len);
        PipeBarrier<PIPE_V>();
        Sub(lane, seq, lane, len);
        Muls(j, j, int32_t(8), len);
        PipeBarrier<PIPE_V>();
        Sub(j, col, j, len);
        Muls(col, col, int32_t(m), len);
        PipeBarrier<PIPE_V>();
        if (extra) {
            Muls(j, j, int32_t(-1), len);
            PipeBarrier<PIPE_V>();
            Adds(j, j, int32_t(8), len);
            PipeBarrier<PIPE_V>();
        }
        Sub(delta, lane, j, len);
        Add(views.ed, col, lane, len);
        PipeBarrier<PIPE_V>();
        Adds(delta, delta, int32_t(1), len);
        PipeBarrier<PIPE_V>();
        Maxs(delta, delta, int32_t(0), len);
        PipeBarrier<PIPE_V>();
        Mins(delta, delta, int32_t(1), len);
        PipeBarrier<PIPE_V>();
        Muls(delta, delta, int32_t(q - 8), len);
        PipeBarrier<PIPE_V>();
        Add(views.ed, views.ed, delta, len);
        Muls(flag, lane, int32_t(-1), len);
        BuildRaggedOffsets(cap, extra, q, blocks, len, seq, j, flag);
    }
    gemv_sb::WaitPipe<HardEvent::V_MTE2>(*pipe_);
}

template <typename I, typename O>
__aicore__ inline void GemvStridedBatchedKernelImpl::GatherRaggedLanes(uint32_t m, RaggedViews<I, O>& views)
{
    if constexpr (sizeof(I) == 2) {
        auto seed = bufDot_.Get<half>();
        Gather(
            seed, views.in.template ReinterpretCast<half>(), views.ix.template ReinterpretCast<uint32_t>(), 0,
            8 * m);
        PipeBarrier<PIPE_V>();
        auto original = seed.template ReinterpretCast<I>();
        CastToFloat(views.exp, original, 8 * m);
    } else
        Gather(
            views.exp, views.in.template ReinterpretCast<float>(), views.ix.template ReinterpretCast<uint32_t>(), 0,
            8 * m);
}

template <typename I, typename O, class DstType>
__aicore__ inline void GemvStridedBatchedKernelImpl::FinalizeRaggedSum(
    RaggedViews<I, O>& views, uint32_t cols, DstType& dst, bool skew)
{
    PipeBarrier<PIPE_V>();
    if (!skew) {
        WholeReduceSum(views.temp, views.g, 16, cols, 1, 1, 2);
        PipeBarrier<PIPE_V>();
    }
    Add(dst, dst, views.temp, cols);
    PipeBarrier<PIPE_V>();
}

template <typename I, typename O, uint32_t M>
__aicore__ inline GemvStridedBatchedKernelImpl::RaggedBatch<I, O> GemvStridedBatchedKernelImpl::MakeRaggedBatch()
{
    const uint32_t m = M ? M : tiling_.m;
    const uint32_t cap = (8448 / m) / 8 * 8;
    const bool fast = tiling_.beta != 0 && thickY_ && m == 129 && (tiling_.incx == 1 || tiling_.incx == 2) &&
                      endOutput_ - firstOutput_ <= 512;
    const bool extra = ((m - 1) & (m - 2)) == 0;
    const uint32_t q = extra ? m - 1 : m + 1;
    const uint32_t blocks = q / 8;
    RaggedViews<I, O> views{
        ragXMap_.Get<int32_t>(),
        ragExpanded_.Get<float>(),
        ragEdge_.Get<int32_t>(),
        bufAIn_.Get<I>(),
        bufX32_.Get<float>(),
        bufXIn_.Get<I>(),
        bufWork_.Get<float>(),
        bufDot_.Get<float>(),
        bufRed_.Get<float>(),
        bufAcc_.Get<float>(),
        bufYIn_.Get<O>()};
    RaggedBatch<I, O> batch{views, m, cap, fast, extra, q, blocks,
        {blocks == 64 ? ~uint64_t(0) : ((uint64_t(1) << blocks) - 1), 0}, {}, {}};
    batch.mask[0] &= ~(uint64_t(1) << (extra ? 0 : blocks - 1));
    return batch;
}

template <typename I, typename O, uint32_t M>
__aicore__ inline void GemvStridedBatchedKernelImpl::InitRaggedInputMap(RaggedBatch<I, O>& batch)
{
    if (!raggedMaps_) {
        auto scratch = batch.views.raw.template ReinterpretCast<int32_t>();
        CreateVecIndex(batch.views.ix, 0, 8 * batch.m);
        PipeBarrier<PIPE_V>();
        ArithProgression(scratch, 4096, (1 << 24) / int32_t(batch.m), 8 * batch.m);
        PipeBarrier<PIPE_V>();
        ShiftRight(scratch, scratch, 24, 8 * batch.m);
        PipeBarrier<PIPE_V>();
        Muls(scratch, scratch, int32_t(batch.m), 8 * batch.m);
        PipeBarrier<PIPE_V>();
        Sub(batch.views.ix, batch.views.ix, scratch, 8 * batch.m);
        BuildRaggedInputOffsets<I, O, M>(
            batch.m, batch.cap, batch.fast, batch.extra, batch.q, batch.blocks, batch.views);
        raggedMaps_ = true;
    }
}

template <typename I, typename O>
__aicore__ inline LocalTensor<float> GemvStridedBatchedKernelImpl::InitRaggedReduction(RaggedBatch<I, O>& batch)
{
    constexpr uint32_t bank = 8512;
    auto flat = batch.views.raw.template ReinterpretCast<float>();
    if constexpr (sizeof(I) == 2)
        flat = bufA32_.Get<float>();
    Duplicate(flat[8448], 0.0f, 8);
    if constexpr (sizeof(I) == 4)
        Duplicate(flat[bank + 8448], 0.0f, 8);
    Duplicate(batch.views.body[1056], 0.0f, 8);
    PipeBarrier<PIPE_V>();
    return flat;
}

template <typename I, typename O>
__aicore__ inline void GemvStridedBatchedKernelImpl::PrefetchRaggedOperands(
    RaggedBatch<I, O>& batch, GlobalTensor<I>& a, GlobalTensor<I>& x, GlobalTensor<O>& y, int64_t base, int64_t sx,
    int64_t sy)
{
    constexpr uint32_t bank = 8512;
    DataCopyPadExtParams<I> pad{false, 0, 0, static_cast<I>(0)};
    if (batch.fast) {
        gemv_sb::WaitPipe<HardEvent::V_MTE2>(*pipe_);
        const auto xr = static_cast<event_t>(pipe_->AllocEventID<HardEvent::MTE2_V>());
        DataCopyExtParams xc{1, uint32_t((1 + (batch.m - 1) * tiling_.incx) * sizeof(I)), 0, 0, 0};
        DataCopyPad(batch.views.in, x[sx], xc, pad);
        SetFlag<HardEvent::MTE2_V>(xr);
        const uint32_t width = endOutput_ - firstOutput_;
        const uint32_t span = 1 + (width - 1) * tiling_.incy;
        DataCopyExtParams yc{1, uint32_t(span * sizeof(O)), 0, 0, 0};
        DataCopyPadExtParams<O> yp{false, 0, 0, O(0)};
        DataCopyPad(bufWin_.Get<O>(), y[sy + int64_t(firstOutput_) * tiling_.incy], yc, yp);
        for (uint32_t sl = 0; sl < 2 && sl * batch.cap < width; ++sl) {
            const uint32_t count = width - sl * batch.cap < batch.cap ? width - sl * batch.cap : batch.cap;
            DataCopyExtParams ac{1, uint32_t(count * batch.m * sizeof(I)), 0, 0, 0};
            DataCopyPad(
                batch.views.raw[sl * bank], a[base + int64_t(firstOutput_ + sl * batch.cap) * batch.m], ac, pad);
            SetFlag<HardEvent::MTE2_V>(batch.ready[sl]);
        }
        WaitFlag<HardEvent::MTE2_V>(xr);
        GatherRaggedLanes<I, O>(batch.m, batch.views);
        PipeBarrier<PIPE_V>();
        pipe_->ReleaseEventID<HardEvent::MTE2_V>(xr);
    } else {
        LoadStridedVec(x, sx, tiling_.incx, 0, batch.m, batch.views.in);
        CastToFloat(batch.views.vx, batch.views.in, batch.m);
        Gather(
            batch.views.exp, batch.views.vx, batch.views.ix.template ReinterpretCast<uint32_t>(), 0, 8 * batch.m);
        PipeBarrier<PIPE_V>();
    }
    for (uint32_t c = 8; c < batch.cap; c *= 2) {
        const uint32_t adding = batch.cap - c < c ? batch.cap - c : c;
        Muls(batch.views.exp[c * batch.m], batch.views.exp, 1.0f, adding * batch.m);
        PipeBarrier<PIPE_V>();
    }
    if (!batch.fast)
        gemv_sb::WaitPipe<HardEvent::V_MTE2>(*pipe_);
}

template <typename I, typename O>
__aicore__ inline void GemvStridedBatchedKernelImpl::PrefetchRaggedWindow(
    RaggedBatch<I, O>& batch, GlobalTensor<I>& a, GlobalTensor<O>& y, int64_t base, int64_t sy, uint32_t first,
    uint32_t width)
{
    constexpr uint32_t bank = 8512;
    DataCopyPadExtParams<I> pad{false, 0, 0, static_cast<I>(0)};
    if (thickY_ && !batch.fast) {
        const uint32_t span = 1 + (width - 1) * tiling_.incy;
        DataCopyExtParams yc{1, uint32_t(span * sizeof(O)), 0, 0, 0};
        DataCopyPadExtParams<O> yp{false, 0, 0, O(0)};
        DataCopyPad(bufWin_.Get<O>(), y[sy + int64_t(first) * tiling_.incy], yc, yp);
    }
    DataCopyExtParams cp{1, 0, 0, 0, 0};
    for (uint32_t firstSlot = 0; !batch.fast && firstSlot < 2 && firstSlot * batch.cap < width; ++firstSlot) {
        const uint32_t count =
            width - firstSlot * batch.cap < batch.cap ? width - firstSlot * batch.cap : batch.cap;
        cp.blockLen = count * batch.m * sizeof(I);
        DataCopyPad(
            batch.views.raw[firstSlot * bank], a[base + int64_t(first + firstSlot * batch.cap) * batch.m], cp, pad);
        SetFlag<HardEvent::MTE2_V>(batch.ready[firstSlot]);
    }
}

template <typename I, typename O, uint32_t M>
__aicore__ inline void GemvStridedBatchedKernelImpl::ReduceRaggedWindow(
    RaggedBatch<I, O>& batch, GlobalTensor<I>& a, GlobalTensor<O>& y, int64_t base, int64_t sy, uint32_t first,
    uint32_t width, LocalTensor<float> flat)
{
    constexpr uint32_t bank = 8512;
    uint32_t slot = 0;
    DataCopyPadExtParams<I> pad{false, 0, 0, static_cast<I>(0)};
    DataCopyExtParams cp{1, 0, 0, 0, 0};
    for (uint32_t off = 0; off < width; off += batch.cap) {
        const uint32_t cols = width - off < batch.cap ? width - off : batch.cap;
        const uint32_t len = cols * batch.m;
        WaitFlag<HardEvent::MTE2_V>(batch.ready[slot]);
        auto curr = batch.views.raw[slot * bank];
        if constexpr (sizeof(I) == 2)
            CastToFloat(flat, curr, len);
        else
            flat = curr.template ReinterpretCast<float>();
        Mul(flat, flat, batch.views.exp, len);
        PipeBarrier<PIPE_V>();
        auto dst = batch.views.vals[off];
        const bool skew = M == 129 && !(tiling_.n & 7);
        ReduceRaggedTile(batch.blocks, batch.mask, flat, cols, len, dst, skew);
        if (off + 2 * batch.cap < width) {
            SetFlag<HardEvent::V_MTE2>(batch.freeSlot[slot]);
            WaitFlag<HardEvent::V_MTE2>(batch.freeSlot[slot]);
            const uint32_t next = width - off - 2 * batch.cap < batch.cap ? width - off - 2 * batch.cap : batch.cap;
            cp.blockLen = next * batch.m * sizeof(I);
            DataCopyPad(
                batch.views.raw[slot * bank], a[base + int64_t(first + off + 2 * batch.cap) * batch.m], cp, pad);
            SetFlag<HardEvent::MTE2_V>(batch.ready[slot]);
        }
        FinalizeRaggedSum<I, O>(batch.views, cols, dst, skew);
        slot = 1 - slot;
    }
}

template <typename I, typename O, uint32_t M>
__aicore__ inline void GemvStridedBatchedKernelImpl::Ragged(
    GlobalTensor<I>& a, GlobalTensor<I>& x, GlobalTensor<O>& y, int64_t base, int64_t sx, int64_t sy)
{
    auto batch = MakeRaggedBatch<I, O, M>();
    InitRaggedInputMap<I, O, M>(batch);
    auto flat = InitRaggedReduction(batch);
    for (uint32_t slot = 0; slot < 2; ++slot) {
        batch.ready[slot] = M ? batchReady_[slot] : static_cast<event_t>(pipe_->AllocEventID<HardEvent::MTE2_V>());
        batch.freeSlot[slot] =
            M ? batchFree_[slot] : static_cast<event_t>(pipe_->AllocEventID<HardEvent::V_MTE2>());
    }
    PrefetchRaggedOperands(batch, a, x, y, base, sx, sy);
    for (uint32_t first = firstOutput_; first < endOutput_; first += 512) {
        const uint32_t width = endOutput_ - first < 512 ? endOutput_ - first : 512;
        PrefetchRaggedWindow(batch, a, y, base, sy, first, width);
        ReduceRaggedWindow<I, O, M>(batch, a, y, base, sy, first, width, flat);
        StoreRaggedOutput<I, O>(y, sy, first, width);
    }
    gemv_sb::WaitPipe<HardEvent::V_MTE2>(*pipe_);
    for (uint32_t i = 0; i < 2; ++i) {
        if constexpr (M == 0) {
            pipe_->ReleaseEventID<HardEvent::MTE2_V>(batch.ready[i]);
            pipe_->ReleaseEventID<HardEvent::V_MTE2>(batch.freeSlot[i]);
        }
    }
}

} // namespace gemv_sb::device
