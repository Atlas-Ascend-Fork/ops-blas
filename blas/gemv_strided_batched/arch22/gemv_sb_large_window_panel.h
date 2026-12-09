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

__aicore__ inline void GemvTransposeReduction::InitShortReductionBuffers(const GemvStridedBatchedTilingData& t,
    uint32_t weights, uint32_t offsets)
{
    const uint32_t bytes = t.dtype == 1 ? 4 : 2;
    pipe_->InitBuffer(bufAIn_, 2 * (weights + 64) * bytes);
    if (bytes == 2)
        pipe_->InitBuffer(bufA32_, (weights + 64) * 4);
    pipe_->InitBuffer(panelWeights_, weights * 4);
    pipe_->InitBuffer(panelOffsets_, offsets * 4);
    pipe_->InitBuffer(bufX32_, 64 * 4);
    pipe_->InitBuffer(bufXIn_, 512 * 4);
    pipe_->InitBuffer(bufDot_, (512 + 64) * 4);
    pipe_->InitBuffer(panelTail_, (512 + 64) * 4);
    pipe_->InitBuffer(bufWork_, 512 * 4);
    pipe_->InitBuffer(bufAcc_, 512 * 4);
    pipe_->InitBuffer(bufYIn_, 512 * 4);
    pipe_->InitBuffer(bufScalar_, 512 * 4);
    pipe_->InitBuffer(bufRedWork_, 512 * 4);
    if (t.incx != 1 || t.incy != 1)
        pipe_->InitBuffer(bufWin_, GEMV_SB_ARCH22_WIN_MAX * 4);
}

__aicore__ inline bool GemvTransposeReduction::InitLargerShort(const GemvStridedBatchedTilingData& t)
{
    if (!gemv_sb::Within(t.m, 16, 48) ||
        !(t.n >= 1024 && gemv_sb::Within(t.batchCount, 8, 32) && t.incy == 1 ||
          gemv_sb::Within(t.n, 128, 512) && t.incy == -1 && t.batchCount >= 32 && t.dtype != 1))
        return false;
    if (!t.trans || !gemv_sb::Within(t.m, 2, 64) || t.n < (t.m <= 7 ? 32 : 128) || t.lda != t.m || t.alpha == 0 ||
        t.alpha < -64 || t.alpha > 64)
        return false;
    InitShortReductionBuffers(t, 12288, 512);
    return true;
}

__aicore__ inline bool GemvTransposeReduction::InitStreamShort(const GemvStridedBatchedTilingData& t)
{
    if (!t.trans || !gemv_sb::Within(t.m, 2, 64) || t.n < 64 || t.lda != t.m || t.alpha == 0 || t.alpha < -64 ||
        t.alpha > 64)
        return false;
    shortFlat_ = true;
    InitShortReductionBuffers(t, 8192, 8192);
    return true;
}

__aicore__ inline bool GemvTransposeReduction::InitPhase33(const GemvStridedBatchedTilingData& t)
{
    if (!t.trans || t.m != 33 || !gemv_sb::Within(t.n, 128, 512) || t.lda != 33 || t.batchCount < 8 ||
        t.alpha == 0 || t.alpha >= 64 || t.alpha <= -64)
        return false;
    InitShortReductionBuffers(t, 12288, 512);
    return true;
}

template <GemvTransposeReduction::ShortPanelLayout Layout>
__aicore__ inline uint32_t GemvTransposeReduction::ShortReductionCapacity(uint32_t m, uint32_t n)
{
    constexpr uint32_t weights = Layout == ShortPanelLayout::Flat ? 8192 : 12288;
    const uint32_t fit = weights / m < 512 ? weights / m : 512;
    const uint32_t limit = fit / 16 * 16;
    if constexpr (Layout == ShortPanelLayout::Flat) {
        return limit;
    }
    const uint32_t cores = GetBlockNum() / tiling_.batchCount;
    const uint32_t perBatch = cores > 0 ? cores : 1;
    const uint32_t balanced = ((n + perBatch - 1) / perBatch + 15) / 16 * 16;
    return balanced < limit ? balanced : limit;
}

template <GemvTransposeReduction::ShortPanelLayout Layout, class I>
__aicore__ inline void GemvTransposeReduction::BuildShortReductionMap(uint32_t m, uint32_t cap, uint32_t group)
{
    auto idx = bufAIn_.Get<I>().template ReinterpretCast<int32_t>();
    auto weight = panelWeights_.Get<float>();
    auto rows = weight.template ReinterpretCast<int32_t>();
    auto order = bufScalar_.Get<int32_t>();
    const uint32_t length = Layout == ShortPanelLayout::Flat ? cap * m : 8 * m;
    BuildRepeatedInputOffsets(idx, weight, panelOffsets_.Get<int32_t>(), rows, m, length);
    if constexpr (Layout == ShortPanelLayout::Interleaved33) {
        PipeBarrier<PIPE_V>();
    } else {
        CreateVecIndex(idx, 0, cap);
        PipeBarrier<PIPE_V>();
        ShiftRight(order, idx, int32_t(3), cap);
        PipeBarrier<PIPE_V>();
        Muls(rows, order, int32_t(8), cap);
        PipeBarrier<PIPE_V>();
        Sub(idx, idx, rows, cap);
        PipeBarrier<PIPE_V>();
        Muls(idx, idx, int32_t(group), cap);
        PipeBarrier<PIPE_V>();
        Add(order, order, idx, cap);
        PipeBarrier<PIPE_V>();
        Muls(order, order, int32_t(4), cap);
        PipeBarrier<PIPE_V>();
    }
    gemv_sb::WaitPipe<HardEvent::V_MTE2>(*pipe_);
}

template <GemvTransposeReduction::ShortPanelLayout Layout, class I>
__aicore__ inline void GemvTransposeReduction::LoadShortReductionWeights(
    GlobalTensor<I>& x, uint64_t batch, uint32_t m, uint32_t size)
{
    const auto& t = tiling_;
    const int64_t sx = batch * t.stridex + (t.incx < 0 ? (int64_t(1) - m) * t.incx : 0);
    auto input = bufXIn_.Get<I>();
    auto vx = bufX32_.Get<float>();
    auto weight = panelWeights_.Get<float>();
    LoadStridedVec(x, sx, t.incx, 0, m, input);
    CastToFloat(vx, input, m);
    const uint32_t length = Layout == ShortPanelLayout::Flat ? size : 8 * m;
    Gather(weight, vx, panelOffsets_.Get<uint32_t>(), 0, length);
    PipeBarrier<PIPE_V>();
    if constexpr (Layout != ShortPanelLayout::Flat) {
        for (uint32_t have = length; have < size;) {
            const uint32_t more = size - have < have ? size - have : have;
            Muls(weight[have], weight, 1.0f, more);
            PipeBarrier<PIPE_V>();
            have += more;
        }
    }
}

__aicore__ inline void GemvTransposeReduction::ReduceShortColumns(
    LocalTensor<float> buf, uint32_t m, uint32_t cols, uint32_t group)
{
    auto sums = bufDot_.Get<float>();
    auto edge = panelTail_.Get<float>();
    auto result = bufWork_.Get<float>();
    auto order = bufScalar_.Get<int32_t>();
    for (uint32_t h = 0; h < 8 && h < cols; ++h) {
        const uint32_t lead = h * m % 8;
        const uint32_t start = h * m - lead;
        const uint32_t end = lead + m;
        const uint32_t count = (cols - h + 7) / 8;
        const uint32_t hi = end < 64 ? end : 64;
        uint64_t mask[2] = {
            (hi == 64 ? ~uint64_t(0) : (uint64_t(1) << hi) - 1) & (~uint64_t(0) << lead), 0};
        WholeReduceSum(sums[h * group], buf[start], mask, count, 1, 1, m);
        if (end > 64) {
            WholeReduceSum(edge[h * group], buf[start + 64], end - 64, count, 1, 1, m);
        }
    }
    PipeBarrier<PIPE_V>();
    for (uint32_t h = 0; h < 8 && h < cols; ++h) {
        if (h * m % 8 + m > 64)
            Add(sums[h * group], sums[h * group], edge[h * group], (cols - h + 7) / 8);
    }
    PipeBarrier<PIPE_V>();
    Gather(result, sums, order.template ReinterpretCast<uint32_t>(), 0, cols);
    PipeBarrier<PIPE_V>();
}

    __aicore__ inline void GemvTransposeReduction::ReduceInterleaved33(LocalTensor<float> buf, uint32_t cols)
    {
        auto result = bufWork_.Get<float>();
#pragma unroll
        for (uint32_t h = 0; h < 8; ++h) {
            if (h >= cols)
                break;
            const uint32_t lead = h * 33 % 8;
            const uint32_t start = h * 33 - lead;
            const uint32_t end = lead + 33;
            const uint32_t count = (cols - h + 7) / 8;
            const uint32_t hi = end < 64 ? end : 64;
            uint64_t mask[2] = {
                (hi == 64 ? ~uint64_t(0) : (uint64_t(1) << hi) - 1) & (~uint64_t(0) << lead), 0};
            WholeReduceSum(result[h], buf[start], mask, count, 8, 1, 33);
        }
        PipeBarrier<PIPE_V>();
    }

    template <GemvTransposeReduction::ShortPanelLayout Layout, class I, class O>
    __aicore__ inline void GemvTransposeReduction::StoreShortReduction(
        GlobalTensor<O>& y, uint64_t batch, uint32_t first, uint32_t cols)
    {
        const auto& t = tiling_;
        const int64_t sy = batch * t.stridey + (t.incy < 0 ? (int64_t(1) - t.n) * t.incy : 0);
        auto result = bufWork_.Get<float>();
        auto selected = result;
        if (t.beta != 0) {
            auto acc = bufAcc_.Get<float>();
            InitYAcc<I, O>(y, sy, first, cols, acc);
            Axpy(acc, result, t.alpha, cols);
            selected = acc;
        } else if (t.alpha != 1) {
            Muls(result, result, t.alpha, cols);
        }
        PipeBarrier<PIPE_V>();
        auto out = bufYIn_.Get<O>();
        CastFromFloat(out, selected, cols);
        if constexpr (Layout == ShortPanelLayout::Flat) {
            StoreStridedVec(y, sy, t.incy, first, cols, out);
        } else {
            StoreShortPanel(y, sy, first, cols, out);
        }
        gemv_sb::WaitPipe<HardEvent::V_MTE2>(*pipe_);
    }

    template <GemvTransposeReduction::ShortPanelLayout Layout, class I>
    __aicore__ inline void GemvTransposeReduction::ComputeShortReduction(
        LocalTensor<I> curr, uint32_t m, uint32_t cols, uint32_t group)
    {
        const uint32_t len = cols * m;
        auto buf = curr.template ReinterpretCast<float>();
        if constexpr (sizeof(I) == 2) {
            buf = bufA32_.Get<float>();
            CastToFloat(buf, curr, len);
        }
        Mul(buf, buf, panelWeights_.Get<float>(), len);
        PipeBarrier<PIPE_V>();
        if constexpr (Layout == ShortPanelLayout::Interleaved33) {
            ReduceInterleaved33(buf, cols);
        } else {
            ReduceShortColumns(buf, m, cols, group);
        }
}

template <GemvTransposeReduction::ShortPanelLayout Layout, class I, class O>
__aicore__ inline void GemvTransposeReduction::RunShortReduction(
    GlobalTensor<I>& a, GlobalTensor<I>& x, GlobalTensor<O>& y)
{
    constexpr uint32_t bankSize = Layout == ShortPanelLayout::Flat ? 8256 : 12352;
    const uint32_t m = Layout == ShortPanelLayout::Interleaved33 ? 33 : tiling_.m;
    const uint32_t n = tiling_.n;
    const uint32_t cap = ShortReductionCapacity<Layout>(m, n);
    const uint32_t group = (cap / 8 + 7) / 8 * 8;
    const uint32_t segments = (n + cap - 1) / cap;
    BuildShortReductionMap<Layout, I>(m, cap, group);
    const uint32_t id = GetBlockIdx();
    const uint32_t cores = GetBlockNum();
    const uint32_t groups = tiling_.batchCount < cores ? tiling_.batchCount : cores;
    const uint32_t nWorker = (cores - id % groups + groups - 1) / groups;
    const uint32_t firstPanel = id / groups;
    if (firstPanel >= segments) {
        return;
    }
    auto raw = bufAIn_.Get<I>();
    for (uint64_t b = id % groups; b < tiling_.batchCount; b += groups) {
        uint32_t bank = 0;
        const uint32_t left = n - firstPanel * cap;
        PrefetchShortPanel<bankSize>(raw, a, 0, b, firstPanel * cap, left < cap ? left : cap);
        LoadShortReductionWeights<Layout>(x, b, m, cap * m);
        for (uint32_t segment = firstPanel; segment < segments; segment += nWorker) {
            const uint32_t first = segment * cap;
            const uint32_t cols = n - first < cap ? n - first : cap;
            gemv_sb::WaitPipe<HardEvent::MTE2_V>(*pipe_);
            if (segment + nWorker < segments) {
                const uint32_t nf = (segment + nWorker) * cap;
                PrefetchShortPanel<bankSize>(raw, a, 1 - bank, b, nf, n - nf < cap ? n - nf : cap);
            }
            ComputeShortReduction<Layout>(raw[bank * bankSize], m, cols, group);
            StoreShortReduction<Layout, I>(y, b, first, cols);
            bank = 1 - bank;
        }
    }
}

} // namespace gemv_sb::device
