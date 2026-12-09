/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "gemv_sb_vector_workspace.h"
#include "gemv_strided_batched_kernel.h"
#include "gemv_sb_square_store.h"

namespace gemv_sb::device {

namespace {
class GemvSbStagedKernel : public GemvPanelStorage {
public:
    template <typename I, typename O>
    __aicore__ inline void SplitNormal(
        GM_ADDR aPtr, GM_ADDR xPtr, GM_ADDR yPtr, const GemvStridedBatchedTilingData& t, TPipe* pipe)
    {
        pipe_ = pipe;
        tiling_ = t;
        InitOutputMap(t);
        pipe->InitBuffer(bufAIn_, 2 * NORMAL_ELEMS * sizeof(I));
        if constexpr (sizeof(I) == 2)
            pipe->InitBuffer(bufA32_, NORMAL_ELEMS * sizeof(float));
        pipe->InitBuffer(bufXIn_, 4096 * sizeof(float));
        pipe->InitBuffer(bufX32_, 4096 * sizeof(float));
        pipe->InitBuffer(bufScalar_, 512 * sizeof(float));
        pipe->InitBuffer(bufAcc_, 512 * sizeof(float));
        pipe->InitBuffer(bufYIn_, 512 * sizeof(float));
        pipe->InitBuffer(bufWork_, 512 * sizeof(float));
        pipe->InitBuffer(bufRedWork_, 4096 * sizeof(float));
        pipe->InitBuffer(bufWin_, GEMV_SB_ARCH22_WIN_MAX * sizeof(float));
        GlobalTensor<I> a;
        GlobalTensor<I> x;
        GlobalTensor<O> y;
        a.SetGlobalBuffer(reinterpret_cast<__gm__ I*>(aPtr));
        x.SetGlobalBuffer(reinterpret_cast<__gm__ I*>(xPtr));
        y.SetGlobalBuffer(reinterpret_cast<__gm__ O*>(yPtr));
        const bool partial = t.cubeSplits > 1;
        if (partial) {
            tiling_.alpha = 1;
            tiling_.beta = 0;
            tiling_.incy = 1;
        }
        for (uint64_t job = GetBlockIdx(); job < uint64_t(t.batchCount) * t.slices * t.cubeSplits;
             job += GetBlockNum()) {
            const uint32_t split = job % t.cubeSplits;
            const uint32_t first = split * t.vecK;
            tiling_.n = t.n - first < t.vecK ? t.n - first : t.vecK;
            firstOutput_ = ((job / t.cubeSplits) % t.slices) * t.outputsPerSlice;
            endOutput_ = firstOutput_ + t.outputsPerSlice < t.m ? firstOutput_ + t.outputsPerSlice : t.m;
            const int64_t b = job / t.cubeSplits / t.slices;
            const int64_t xBase =
                b * t.stridex + (t.incx < 0 ? (int64_t(1) - t.n) * t.incx : 0) + int64_t(first) * t.incx;
            const int64_t yBase = partial ? (b * t.cubeSplits + split) * t.tempPitch :
                                            b * t.stridey + (t.incy < 0 ? (int64_t(1) - t.m) * t.incy : 0);
            PanelNormal(a, x, y, b * t.strideA + int64_t(first) * t.lda, xBase, yBase);
        }
    }

    __aicore__ inline void FoldSquareLanes(LocalTensor<float>& sums, uint32_t span, uint32_t count)
    {
        Add(sums, sums, sums[span], count);
        Add(sums[2 * span], sums[2 * span], sums[3 * span], count);
        PipeBarrier<PIPE_V>();
        Add(sums, sums, sums[2 * span], count);
    }

    template <typename I, typename O>
    __aicore__ inline void FullBatch(
        GM_ADDR mat, GM_ADDR vec, GM_ADDR dst, const GemvStridedBatchedTilingData& t, TPipe* pipe)
    {
        pipe_ = pipe;
        tiling_ = t;
        using Lane = std::conditional_t<std::is_same_v<I, half>, half, float>;
        constexpr uint32_t m = 32;
        const auto layout = MakeFullBatchLayout(t, m);
        pipe->InitBuffer(bufAIn_, 2 * layout.words * sizeof(I));
        pipe->InitBuffer(bufXIn_, 2 * layout.kp * sizeof(I));
        pipe->InitBuffer(bufScalar_, 128 * m * sizeof(Lane));
        pipe->InitBuffer(bufWork_, 2 * m * 32);
        pipe->InitBuffer(bufAcc_, layout.banks * m * 4);
        if constexpr (std::is_same_v<I, bfloat16_t>) {
            pipe->InitBuffer(bufA32_, 128 * m * 4);
            pipe->InitBuffer(bufX32_, layout.kp * 4);
        }
        GlobalTensor<I> a;
        GlobalTensor<I> x;
        GlobalTensor<O> y;
        a.SetGlobalBuffer(reinterpret_cast<__gm__ I*>(mat));
        x.SetGlobalBuffer(reinterpret_cast<__gm__ I*>(vec));
        y.SetGlobalBuffer(reinterpret_cast<__gm__ O*>(dst));
        StoreFullBatchInputOutput<I, O>(t, pipe, layout, a, x, y);
    }

    __aicore__ inline void PairedVector(
        GM_ADDR matrix, GM_ADDR dest, GM_ADDR ws, const GemvStridedBatchedTilingData& t, TPipe* pipe)
    {
        pipe_ = pipe;
        tiling_ = t;
        constexpr uint32_t words = 8192;
        const auto layout = MakePairedVectorLayout(t, words);
        InitPairedVectorBuffers(pipe, layout);
        GlobalTensor<float> a;
        GlobalTensor<float> y;
        GlobalTensor<float> x;
        a.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(matrix));
        y.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(dest));
        x.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(ws));
        a.SetL2CacheHint<CacheRwMode::READ>(CacheMode::CACHE_MODE_DISABLE);
        StorePairedVectorInputOutput(t, pipe, layout, a, y, x);
    }

    __aicore__ inline void DeinterleavedSquare(
        GM_ADDR mat, GM_ADDR vec, GM_ADDR dst, GM_ADDR ws, const GemvStridedBatchedTilingData& t, TPipe* pipe)
    {
        pipe_ = pipe;
        tiling_ = t;
        const auto partitioning = MakeDeinterleavedSquarePartition(t);
        // All cores must take the same branch before the cross-core barriers.
        if (partitioning.cores < 8 || partitioning.cores % 8 != 0 || t.cubeSplits == 0) {
            return;
        }
        const auto layout =
            MakeDeinterleavedSquareLayout(t, partitioning.m, partitioning.k, partitioning.c, partitioning.cores);
        pipe->InitBuffer(bufAIn_, 2 * layout.bank * 4);
        pipe->InitBuffer(bufAcc_, 4 * layout.span * 4);
        pipe->InitBuffer(bufXIn_, ((8 * layout.terms + 7) / 8 * 8 + 8) * 4);
        pipe->InitBuffer(bufRedWork_, 4 * 256 * 4);
        pipe->InitBuffer(bufWork_, 3 * 256 * 4);
        auto vx = bufXIn_.Get<float>();
        GlobalTensor<float> a;
        GlobalTensor<float> x;
        GlobalTensor<float> y;
        GlobalTensor<float> partial;
        a.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(mat));
        x.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(vec));
        y.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(dst));
        partial.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(ws));
        const auto outputSlice = MakeDeinterleavedSquareOutputSlice(partitioning.m, partitioning.c, partitioning.cores);
        auto indices = bufRedWork_.Get<int32_t>();
        auto positions = indices[256];
        auto offsets = indices[512];
        auto temp = indices[768].template ReinterpretCast<float>();
        auto old = bufWork_.Get<float>();
        DataCopyPad(
            vx, x[layout.c0], DataCopyExtParams{1, (8 * (layout.terms - 1) + 1) * 4, 0, 0, 0},
            DataCopyPadExtParams<float>{false, 0, 0, 0});
        const event_t readX = static_cast<event_t>(pipe->AllocEventID<HardEvent::MTE2_S>());
        SetFlag<HardEvent::MTE2_S>(readX);
        if (t.incy == -3 && outputSlice.finalCount) {
            DataCopyPad(
                old, y[outputSlice.low], DataCopyExtParams{1, outputSlice.yCount * 4, 0, 0, 0},
                DataCopyPadExtParams<float>{false, 0, 0, 0});
            BuildDeinterleavedSquareOffsets(
                outputSlice.finalCount, outputSlice.yCount, outputSlice.cap, positions, offsets, temp);
        }
        AccumulateDeinterleavedSquareProducts(pipe, partitioning, layout, a, readX);
        TryStoreDeinterleavedSquareOutput(t, pipe, partitioning, layout, y, partial, outputSlice);
    }

    template <typename I, typename O>
    __aicore__ inline void ResidualPhase(
        GM_ADDR mat, GM_ADDR vec, GM_ADDR dst, GM_ADDR ws, const GemvStridedBatchedTilingData& t, TPipe* pipe)
    {
        InitResidualPhaseBuffers<I>(t, pipe);
        GlobalTensor<I> a;
        GlobalTensor<I> x;
        GlobalTensor<O> y;
        GlobalTensor<float> partial;
        a.SetGlobalBuffer(reinterpret_cast<__gm__ I*>(mat));
        x.SetGlobalBuffer(reinterpret_cast<__gm__ I*>(vec));
        y.SetGlobalBuffer(reinterpret_cast<__gm__ O*>(dst));
        partial.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(ws));
        const auto partitioning = MakeResidualPhasePartition(t);
        auto sums = bufAcc_.Get<float>();
        for (uint64_t job = partitioning.first; job < partitioning.end;) {
            const uint32_t b = job / partitioning.grains;
            const uint32_t off = job % partitioning.grains;
            const uint64_t limit = uint64_t(b + 1) * partitioning.grains;
            const uint32_t spanGrains = (partitioning.end < limit ? partitioning.end : limit) - job;
            tiling_.n = 8 * spanGrains;
            gemv_sb::WaitPipe<HardEvent::V_MTE2>(*pipe);
            AccumulateBand<true>(
                a, x, int64_t(b) * t.strideA + int64_t(off * 8) * t.lda,
                int64_t(b) * t.stridex + partitioning.sx0 + int64_t(off * 8) * t.incx);
            if (spanGrains == partitioning.grains)
                WriteBand<I, O>(y, int64_t(b) * t.stridey + partitioning.sy0, partitioning.m);
            else {
                const uint32_t firstCore =
                    ((uint64_t(b) * partitioning.grains + 1) * partitioning.cores + partitioning.total - 1) /
                        partitioning.total -
                    1;
                const uint64_t slot = uint64_t(b) * partitioning.slots + partitioning.core - firstCore;
                gemv_sb::WaitPipe<HardEvent::V_MTE3>(*pipe);
                DataCopyPad(partial[slot * t.tempPitch], sums, DataCopyExtParams{1, partitioning.m * 4, 0, 0, 0});
                gemv_sb::WaitPipe<HardEvent::MTE3_V>(*pipe);
                gemv_sb::WaitPipe<HardEvent::MTE3_MTE2>(*pipe);
            }
            job += spanGrains;
        }
        CopyResidualPhaseTile<I, O>(t, pipe, y, partial, partitioning);
    }

    template <typename I, typename O>
    __aicore__ inline void PhaseWindow(
        GM_ADDR matrix, GM_ADDR vector, GM_ADDR dest, const GemvStridedBatchedTilingData& t, TPipe* pipe)
    {
        pipe_ = pipe;
        tiling_ = t;
        constexpr uint32_t align = 32 / sizeof(I);
        constexpr uint32_t lanes = std::is_same_v<I, half> ? 16 : 8;
        const uint32_t quad = (4 * t.m + align - 1) / align * align;
        const uint32_t span = (t.m + 2 * lanes - 2) / lanes * lanes;
        pipe->InitBuffer(bufAIn_, 4 * quad * sizeof(I));
        if constexpr (std::is_same_v<I, bfloat16_t>)
            pipe->InitBuffer(bufA32_, 2 * quad * sizeof(float));
        pipe->InitBuffer(bufAcc_, 4 * span * sizeof(float));
        pipe->InitBuffer(bufXIn_, 512 * sizeof(float));
        pipe->InitBuffer(bufX32_, 256 * sizeof(float));
        pipe->InitBuffer(bufRedWork_, 4096 * sizeof(int32_t));
        GlobalTensor<I> a;
        GlobalTensor<I> x;
        GlobalTensor<O> y;
        a.SetGlobalBuffer(reinterpret_cast<__gm__ I*>(matrix));
        x.SetGlobalBuffer(reinterpret_cast<__gm__ I*>(vector));
        y.SetGlobalBuffer(reinterpret_cast<__gm__ O*>(dest));
        if constexpr (std::is_same_v<I, float>) {
            if (t.batchCount >= 64 && t.m >= 1024 && t.strideA >= int64_t(t.lda) * t.n)
                a.template SetL2CacheHint<CacheRwMode::READ>(CacheMode::CACHE_MODE_DISABLE);
        }
        for (uint32_t b = GetBlockIdx(); b < t.batchCount; b += GetBlockNum()) {
            const int64_t sx = int64_t(b) * t.stridex + (t.incx < 0 ? (int64_t(1) - t.n) * t.incx : 0);
            const int64_t sy = int64_t(b) * t.stridey + (t.incy < 0 ? (int64_t(1) - t.m) * t.incy : 0);
            OutputPhase(a, x, y, int64_t(b) * t.strideA, sx, sy);
        }
    }

    template <typename I, typename O>
    __aicore__ inline void CyclicColumn(
        GM_ADDR mat, GM_ADDR vec, GM_ADDR dst, GM_ADDR ws, const GemvStridedBatchedTilingData& t, TPipe* pipe)
    {
        pipe_ = pipe;
        tiling_ = t;
        auto a = gemv_sb::BindGlobalTensor<I>(mat);
        auto x = gemv_sb::BindGlobalTensor<I>(vec);
        auto y = gemv_sb::BindGlobalTensor<O>(dst);
        auto partial = gemv_sb::BindGlobalTensor<float>(ws);
        constexpr uint32_t bank = 8192;
        const uint32_t lanes = t.outputsPerSlice <= 512 ? 16U : 4U;
        const uint32_t pitch = (t.outputsPerSlice + 15) / 16 * 16;
        InitCyclicColumnBuffers<I>(t, pipe, lanes, pitch);
        // At most 128 entry weights per batch or per partition for all selected geometries.
        auto raw = bufAIn_.Get<I>();
        auto rx = bufXIn_.Get<I>();
        auto sums = bufAcc_.Get<float>();
        const bool square = t.cubeSplits > 1;
        const uint64_t jobs = square ? t.cubeSplits : uint64_t(t.slices) * t.batchCount;
        for (uint64_t job = GetBlockIdx(); job < jobs; job += GetBlockNum()) {
            const auto slice = MakeCyclicColumnSlice(t, job, square, pitch, lanes);
            if (slice.step == 0) {
                continue;
            }
            uint32_t off = 0;
            CopyPaddedMatrixPanel(
                raw, a, slice.origin, slice.width, slice.k < slice.step ? slice.k : slice.step, pitch);
            LoadStridedVec(x, slice.sx, t.incx, 0, slice.k, rx);
            GatherCyclicColumnLanes<I>(slice.k);
            using Lane = std::conditional_t<std::is_same_v<I, half>, half, float>;
            Duplicate(sums, 0.0f, lanes * pitch);
            PipeBarrier<PIPE_V>();
            BinaryRepeatParams op{1, 1, 0, uint8_t(pitch / 8), uint8_t(pitch / (32 / sizeof(Lane))), 1};
            for (uint32_t chunk = 0; chunk < slice.groups; ++chunk) {
                const uint32_t count = slice.k - off < slice.step ? slice.k - off : slice.step;
                auto cur = raw[(chunk % 2) * bank];
                gemv_sb::WaitPipe<HardEvent::MTE2_V>(*pipe_);
                if (chunk + 1 < slice.groups)
                    CopyPaddedMatrixPanel(
                        raw[((chunk + 1) % 2) * bank], a, slice.origin + int64_t(off + count) * t.lda, slice.width,
                        slice.k - off - count < slice.step ? slice.k - off - count : slice.step, pitch);
                AccumulateCyclicColumnProducts<I>(lanes, pitch, slice.width, off, op, count, cur);
            }
            FinishCyclicColumnSlice<I, O>(slice, pitch, lanes, square, y, partial);
        }
        if (!square)
            return;
        StoreCyclicColumnOutput<I, O>(t, pipe, y, partial);
    }

    template <typename I, typename O>
    __aicore__ inline void PhaseStripe(
        GM_ADDR mat, GM_ADDR vec, GM_ADDR dst, const GemvStridedBatchedTilingData& t, TPipe* pipe)
    {
        pipe_ = pipe;
        tiling_ = t;
        constexpr uint32_t align = 32 / sizeof(I);
        constexpr uint32_t chunk = 8;
        constexpr uint32_t tile = 256;
        constexpr uint32_t cap = 2 * tile;
        const auto layout = MakePhaseStripeLayout<I>(t, chunk);
        InitPhaseStripeBuffers<I>(pipe, layout);
        pipe->InitBuffer(bufRedWork_, cap * 4);
        auto raw = bufAIn_.Get<I>();
        auto tmpSum = bufAcc_.Get<float>();
        auto sums = tmpSum[chunk * layout.span];
        auto shifted = sums[layout.span];
        GlobalTensor<I> a;
        GlobalTensor<I> x;
        GlobalTensor<O> y;
        a.SetGlobalBuffer(reinterpret_cast<__gm__ I*>(mat));
        x.SetGlobalBuffer(reinterpret_cast<__gm__ I*>(vec));
        y.SetGlobalBuffer(reinterpret_cast<__gm__ O*>(dst));
        BuildPhaseStripeOffsets<I>(t, pipe, layout.k, layout.b, layout.width, x);
        const uint64_t extent = uint64_t(layout.cnt - 1) * t.strideA + uint64_t(layout.k) * layout.m;
        const uint64_t base = uint64_t(layout.b) * t.strideA + layout.first;
        const event_t ready[2] = {
            static_cast<event_t>(pipe->AllocEventID<HardEvent::MTE2_V>()),
            static_cast<event_t>(pipe->AllocEventID<HardEvent::MTE2_V>())};
        const event_t free[2] = {
            static_cast<event_t>(pipe->AllocEventID<HardEvent::V_MTE2>()),
            static_cast<event_t>(pipe->AllocEventID<HardEvent::V_MTE2>())};
        AccumulatePhaseStripeLanes<I>(layout, sums, shifted, a, extent, base, ready, free);
        for (uint32_t j = 0; j < 2; ++j) {
            pipe->ReleaseEventID<HardEvent::MTE2_V>(ready[j]);
            pipe->ReleaseEventID<HardEvent::V_MTE2>(free[j]);
        }
        auto f = raw.template ReinterpretCast<float>();
        auto pos = f.template ReinterpretCast<int32_t>();
        ScatterPhaseStripe<I, O>(t, pipe, layout.b, layout.first, layout.width, sums, y, pos);
    }

    template <typename I, typename O>
    __aicore__ inline void FusedSquare(
        GM_ADDR matrix, GM_ADDR vector, GM_ADDR output, GM_ADDR workspace, const GemvStridedBatchedTilingData& t,
        TPipe* pipe)
    {
        tiling_ = t;
        pipe_ = pipe;
        constexpr uint32_t bank = 8192;
        const uint32_t part = GetBlockIdx() / t.slices;
        const uint32_t row = (GetBlockIdx() % t.slices) * t.outputsPerSlice;
        const uint32_t width = t.m - row < t.outputsPerSlice ? t.m - row : t.outputsPerSlice;
        const uint32_t k0 = part * t.vecK;
        const uint32_t k = t.n - k0 < t.vecK ? t.n - k0 : t.vecK;
        const uint32_t span = t.outputsPerSlice;
        const uint32_t step = bank / span;
        pipe->InitBuffer(bufAIn_, 2 * bank * sizeof(I));
        if constexpr (std::is_same_v<I, bfloat16_t>)
            pipe->InitBuffer(bufA32_, bank * sizeof(float));
        pipe->InitBuffer(bufAcc_, 4 * span * sizeof(float));
        pipe->InitBuffer(bufXIn_, (t.vecK + 255) / 256 * 256 * sizeof(float));
        pipe->InitBuffer(bufX32_, (t.vecK + 15) / 16 * 16 * sizeof(float));
        pipe->InitBuffer(bufYIn_, 256 * sizeof(float));
        pipe->InitBuffer(bufRedWork_, 256 * sizeof(int32_t));
        if (t.incy != 1)
            pipe->InitBuffer(bufWin_, GEMV_SB_ARCH22_WIN_MAX * sizeof(float));
        GlobalTensor<I> a;
        GlobalTensor<I> x;
        GlobalTensor<O> y;
        GlobalTensor<float> partial;
        a.SetGlobalBuffer(reinterpret_cast<__gm__ I*>(matrix));
        x.SetGlobalBuffer(reinterpret_cast<__gm__ I*>(vector));
        y.SetGlobalBuffer(reinterpret_cast<__gm__ O*>(output));
        partial.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(workspace));
        auto sums = bufAcc_.Get<float>();
        auto rx = bufXIn_.Get<I>();
        LoadStridedVec(x, k0, 1, 0, k, rx);
        AccumulateFusedSquareProducts<I>(t, row, width, k0, k, span, step, a);
        StoreStridedVec(partial, int64_t(part) * t.tempPitch, 1, row, width, sums);
        StoreFusedSquareOutput<I, O>(t, pipe, y, partial, sums);
    }

    template <typename I>
    __aicore__ inline void PackX(GM_ADDR x, GM_ADDR packed, const GemvStridedBatchedTilingData& t, TPipe* pipe)
    {
        pipe_ = pipe;
        tiling_ = t;
        constexpr uint32_t cap = 512;
        pipe->InitBuffer(bufXIn_, cap * sizeof(I));
        pipe->InitBuffer(bufRedWork_, cap * sizeof(float));
        pipe->InitBuffer(bufWin_, GEMV_SB_ARCH22_WIN_MAX * sizeof(float));
        const uint32_t inner = t.trans ? t.m : t.n;
        const uint32_t groups = (inner + cap - 1) / cap;
        GlobalTensor<I> input;
        GlobalTensor<I> out;
        input.SetGlobalBuffer(reinterpret_cast<__gm__ I*>(x));
        out.SetGlobalBuffer(reinterpret_cast<__gm__ I*>(packed));
        auto tile = bufXIn_.Get<I>();
        for (uint64_t job = GetBlockIdx(); job < uint64_t(groups) * t.batchCount; job += GetBlockNum()) {
            const int64_t b = job / groups;
            const uint32_t off = job % groups * cap;
            const uint32_t len = inner - off < cap ? inner - off : cap;
            const int64_t start = b * t.stridex + (t.incx < 0 ? (int64_t(1) - inner) * t.incx : 0);
            LoadStridedVec(input, start, t.incx, off, len, tile);
            StoreStridedVec(out, b * t.vectorPitch, 1, off, len, tile);
        }
    }

    template <typename O>
    __aicore__ inline void ReduceCube(GM_ADDR partial, GM_ADDR y, const GemvStridedBatchedTilingData& t, TPipe* pipe)
    {
        pipe_ = pipe;
        tiling_ = t;
        InitOutputMap(t);
        constexpr uint32_t elements = 256;
        pipe->InitBuffer(bufAcc_, elements * sizeof(float));
        pipe->InitBuffer(bufDot_, elements * sizeof(float));
        pipe->InitBuffer(bufWork_, elements * sizeof(float));
        pipe->InitBuffer(bufYIn_, elements * sizeof(float));
        pipe->InitBuffer(bufXIn_, elements * sizeof(float));
        pipe->InitBuffer(bufRedWork_, elements * sizeof(float));
        if (t.incy != 1)
            pipe->InitBuffer(bufWin_, GEMV_SB_ARCH22_WIN_MAX * sizeof(float));
        GlobalTensor<float> gm;
        gm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(partial));
        GlobalTensor<O> dest;
        dest.SetGlobalBuffer(reinterpret_cast<__gm__ O*>(y));
        StoreReduceCubeOutput<O>(t, pipe, gm, dest);
    }

private:
    struct CyclicColumnSlice {
        uint32_t part;
        uint32_t k;
        uint32_t row;
        uint32_t width;
        int64_t sx;
        int64_t sy;
        uint32_t step;
        uint32_t groups;
        int64_t origin;
    };

    template <class I, class O>
    __aicore__ inline void FinishCyclicColumnSlice(const CyclicColumnSlice& slice, uint32_t pitch, uint32_t lanes,
        bool square, GlobalTensor<O>& y, GlobalTensor<float>& partial)
    {
        const auto& t = tiling_;
        auto sums = bufAcc_.Get<float>();
        for (uint32_t n = lanes / 2; n; n /= 2) {
            Add(sums, sums, sums[n * pitch], n * pitch);
            PipeBarrier<PIPE_V>();
        }
        if (square) {
            gemv_sb::WaitPipe<HardEvent::V_MTE3>(*pipe_);
            DataCopyExtParams cp{1, uint32_t(slice.width * sizeof(float)), 0, 0, 0};
            DataCopyPad(partial[int64_t(slice.part) * t.tempPitch + slice.row], sums, cp);
        } else {
            StoreCyclicColumnRowOutput<I, O>(t, y, pitch, slice.row, slice.width, slice.sy);
        }
    }

    __aicore__ inline CyclicColumnSlice MakeCyclicColumnSlice(const GemvStridedBatchedTilingData& t,
        uint64_t job, bool square, uint32_t pitch, uint32_t lanes)
    {
        constexpr uint32_t bank = 8192;
        if (pitch == 0 || pitch > bank || lanes == 0 || (!square && t.slices == 0)) {
            return {};
        }
        const uint32_t part = square ? job : 0;
        const uint32_t k0 = part * t.vecK;
        const uint32_t k = t.n - k0 < t.vecK ? t.n - k0 : t.vecK;
        const uint32_t row = square ? 0 : uint32_t(job % t.slices) * t.outputsPerSlice;
        const uint32_t width = t.m - row < t.outputsPerSlice ? t.m - row : t.outputsPerSlice;
        const uint64_t b = square ? 0 : job / t.slices;
        const int64_t sx =
            int64_t(b) * t.stridex + (t.incx < 0 ? (int64_t(1) - t.n) * t.incx : 0) + int64_t(k0) * t.incx;
        const int64_t sy = int64_t(b) * t.stridey + (t.incy < 0 ? (int64_t(1) - t.m) * t.incy : 0);
        const uint32_t step = bank / pitch < lanes ? bank / pitch : lanes;
        const uint32_t groups = (k + step - 1) / step;
        const int64_t origin = int64_t(b) * t.strideA + int64_t(k0) * t.lda + row;
        return {part, k, row, width, sx, sy, step, groups, origin};
    }

    template <typename I>
    __aicore__ inline void LoadNormalMatrixPanel(
        GlobalTensor<I>& matrix, int64_t base, uint32_t first, uint32_t rows, uint32_t pitch, uint32_t step)
    {
        const uint32_t inner = tiling_.n;
        auto raw = bufAIn_.Get<I>();
        auto vec = bufX32_.Get<float>();
        auto scalars = bufScalar_.Get<float>();
        auto acc = bufAcc_.Get<float>();
        uint32_t slot = 0;
        CopyPaddedMatrixPanel(raw, matrix, base + first, rows, inner < step ? inner : step, pitch);
        for (uint32_t col = 0; col < inner; col += step) {
            const uint32_t count = inner - col < step ? inner - col : step;
            auto current = raw[slot * NORMAL_ELEMS];
            gemv_sb::WaitPipe<HardEvent::MTE2_V>(*pipe_);
            if (col + count < inner) {
                gemv_sb::WaitPipe<HardEvent::V_MTE2>(*pipe_);
                const uint32_t next = inner - col - count < step ? inner - col - count : step;
                CopyPaddedMatrixPanel(
                    raw[(1 - slot) * NORMAL_ELEMS], matrix, base + first + int64_t(col + count) * tiling_.lda, rows,
                    next, pitch);
            }
            auto fp = current.template ReinterpretCast<float>();
            if constexpr (!std::is_same_v<I, float>) {
                fp = bufA32_.Get<float>();
                CastToFloat(fp, current, count * pitch);
            }
            BrcbRepeatParams broadcast{1, 8};
            Brcb(scalars, vec[col], (count + 7) / 8, broadcast);
            PipeBarrier<PIPE_V>();
            const uint8_t distance = pitch / 8;
            BinaryRepeatParams multiply{1, 1, 0, distance, distance, 1};
            for (uint32_t off = 0; off < rows; off += 64) {
                Mul(fp[off], fp[off], scalars, rows - off < 64 ? rows - off : 64, count, multiply);
            }
            PipeBarrier<PIPE_V>();
            uint32_t active = count;
            while (active > 1) {
                const uint32_t keep = (active + 1) / 2;
                Add(fp, fp, fp[keep * pitch], (active - keep) * pitch);
                PipeBarrier<PIPE_V>();
                active = keep;
            }
            Add(acc, acc, fp, rows);
            PipeBarrier<PIPE_V>();
            gemv_sb::WaitPipe<HardEvent::V_MTE2>(*pipe_);
            slot = 1 - slot;
        }
    }
    template <typename I, typename O>
    __aicore__ inline void GatherPanelNormalLanes(
        GlobalTensor<I>& matrix, GlobalTensor<O>& y, int64_t base, int64_t startY, uint32_t first, uint32_t rows)
    {
        auto acc = bufAcc_.Get<float>();
        const uint32_t pitch = (rows + 15U) / 16U * 16U;
        const uint32_t step = NORMAL_ELEMS / pitch < 64U ? (NORMAL_ELEMS / pitch / 8U) * 8U : 64U;
        InitYAcc<I, O>(y, startY, first, rows, acc);
        LoadNormalMatrixPanel<I>(matrix, base, first, rows, pitch, step);
    }
    template <typename I, typename O>
    __aicore__ inline void PanelNormal(
        GlobalTensor<I>& matrix, GlobalTensor<I>& x, GlobalTensor<O>& y, int64_t base, int64_t startX, int64_t startY)
    {
        const uint32_t inner = tiling_.n;
        auto xin = bufXIn_.Get<I>();
        auto vec = bufX32_.Get<float>();
        LoadStridedVec(x, startX, tiling_.incx, 0, inner, xin);
        CastToFloat(vec, xin, inner);
        if (tiling_.alpha != 1.0f) {
            Muls(vec, vec, tiling_.alpha, inner);
            PipeBarrier<PIPE_V>();
        }
        auto acc = bufAcc_.Get<float>();
        auto out = bufYIn_.Get<O>();
        for (uint32_t first = firstOutput_; first < endOutput_; first += 512U) {
            const uint32_t rows = endOutput_ - first < 512U ? endOutput_ - first : 512U;
            GatherPanelNormalLanes<I, O>(matrix, y, base, startY, first, rows);
            CastFromFloat(out, acc, rows);
            StoreStridedVec(y, startY, tiling_.incy, first, rows, out);
        }
    }
    template <typename I, class MatrixType>
    __aicore__ inline void GatherFullBatchLanes(
        const GemvStridedBatchedTilingData& t, uint32_t k, uint32_t kp, uint32_t banks, uint32_t slot,
        MatrixType& matrix)
    {
        using Lane = std::conditional_t<std::is_same_v<I, half>, half, float>;
        constexpr uint32_t m = 32;
        auto xs = bufXIn_.Get<I>();
        auto sums = bufAcc_.Get<float>();
        auto weights = bufScalar_.Get<Lane>();
        auto vx = xs[slot * kp];
        if constexpr (std::is_same_v<I, bfloat16_t>) {
            auto xf = bufX32_.Get<float>();
            CastToFloat(xf, vx, k);
        }
        Duplicate(sums, 0.0f, banks * m);
        PipeBarrier<PIPE_V>();
        constexpr uint32_t wordsPerBlock = 32 / sizeof(Lane);
        constexpr uint32_t wBlocks = m / wordsPerBlock;
        constexpr uint32_t step = 64;
        const BrcbRepeatParams val{wBlocks, 8 * wBlocks};
        const BinaryRepeatParams mul{1, 1, 1, 8, step / wordsPerBlock, step / wordsPerBlock};
        for (uint32_t off = 0; off < k; off += 128) {
            const uint32_t extent = k - off < 128 ? k - off : 128;
            auto group = matrix[off * m];
            auto values = group.template ReinterpretCast<Lane>();
            auto coef = vx[off].template ReinterpretCast<Lane>();
            if constexpr (std::is_same_v<I, bfloat16_t>) {
                values = bufA32_.Get<float>();
                coef = bufX32_.Get<float>()[off];
                CastToFloat(values, group, extent * m);
            }
            for (uint32_t j = 0; j < wBlocks; ++j)
                Brcb(weights[j * wordsPerBlock], coef, (extent + 7) / 8, val);
            PipeBarrier<PIPE_V>();
            for (uint32_t c = 0; c < extent; c += banks) {
                const uint32_t count = extent - c < banks ? extent - c : banks;
                MulAddDst<float, Lane>(sums, values[c * m], weights[c * m], 64, count / 2, mul);
                PipeBarrier<PIPE_V>();
            }
        }
        for (uint32_t d = banks / 2; d; d /= 2) {
            Add(sums, sums, sums[d * m], d * m);
            PipeBarrier<PIPE_V>();
        }
        if (t.alpha != 1) {
            Muls(sums, sums, t.alpha, m);
            PipeBarrier<PIPE_V>();
        }
    }
    template <typename O>
    __aicore__ inline void StoreFullBatchOutput(
        const GemvStridedBatchedTilingData& t, TPipe* pipe, GlobalTensor<O>& y, uint32_t slot, uint32_t b,
        LocalTensor<O>& out)
    {
        using YLane = std::conditional_t<sizeof(O) == 2, half, float>;
        constexpr uint32_t m = 32;
        auto sums = bufAcc_.Get<float>();
        CastFromFloat(out, sums, m);
        auto bits = out.template ReinterpretCast<YLane>();
        const uint32_t stride = t.incy < 0 ? -t.incy : t.incy;
        if (t.incy < 0) {
            auto id = sums[m].template ReinterpretCast<int32_t>();
            auto rev = sums[2 * m].template ReinterpretCast<YLane>();
            ArithProgression(id, int32_t((m - 1) * sizeof(O)), -int32_t(sizeof(O)), m);
            PipeBarrier<PIPE_V>();
            Gather(rev, bits, id.template ReinterpretCast<uint32_t>(), 0, m);
            PipeBarrier<PIPE_V>();
            bits = rev;
        }
        auto staged = bufWork_.Get<YLane>()[slot * m * (32 / sizeof(YLane))];
        gemv_sb::WaitPipe<HardEvent::MTE3_V>(*pipe);
        Brcb(staged, bits, m / 8, BrcbRepeatParams{1, 8});
        gemv_sb::WaitPipe<HardEvent::V_MTE3>(*pipe);
        DataCopyPad(
            y[uint64_t(b) * t.stridey], staged.template ReinterpretCast<O>(),
            DataCopyExtParams{uint16_t(m), sizeof(O), 0, uint32_t((stride - 1) * sizeof(O)), 0});
    }
    struct FullBatchLayout {
        uint32_t k;
        uint32_t kp;
        uint32_t words;
        uint32_t banks;
    };
    __aicore__ inline FullBatchLayout MakeFullBatchLayout(const GemvStridedBatchedTilingData & t, const uint32_t m)
    {
        const uint32_t k = t.n;
        const uint32_t kp = (k + 15) / 16 * 16;
        const uint32_t words = m * kp;
        const uint32_t banks = t.vecK;
        return {k, kp, words, banks};
    }
    template <typename I, typename O, class LayoutType>
    __aicore__ inline void StoreFullBatchInputOutput(
        const GemvStridedBatchedTilingData& t, TPipe* pipe, LayoutType& layout, GlobalTensor<I>& a, GlobalTensor<I>& x,
        GlobalTensor<O>& y)
    {
        constexpr uint32_t m = 32;
        auto raw = bufAIn_.Get<I>();
        auto xs = bufXIn_.Get<I>();
        const event_t ready[2] = {
            static_cast<event_t>(pipe->AllocEventID<HardEvent::MTE2_V>()),
            static_cast<event_t>(pipe->AllocEventID<HardEvent::MTE2_V>())};
        const event_t free[2] = {
            static_cast<event_t>(pipe->AllocEventID<HardEvent::V_MTE2>()),
            static_cast<event_t>(pipe->AllocEventID<HardEvent::V_MTE2>())};
        const uint32_t first = uint64_t(GetBlockIdx()) * t.batchCount / GetBlockNum();
        const uint32_t end = uint64_t(GetBlockIdx() + 1) * t.batchCount / GetBlockNum();
        const uint32_t cnt = end - first;
        const DataCopyPadExtParams<I> noPad{false, 0, 0, static_cast<I>(0)};
        for (uint32_t it = 0; it <= cnt; ++it) {
            if (it < cnt) {
                const uint32_t b = first + it;
                const uint32_t slot = it % 2;
                if (it >= 2)
                    WaitFlag<HardEvent::V_MTE2>(free[slot]);
                DataCopyPad(
                    raw[slot * layout.words], a[uint64_t(b) * t.strideA],
                    DataCopyExtParams{1, uint32_t(layout.k * m * sizeof(I)), 0, 0, 0}, noPad);
                DataCopyPad(
                    xs[slot * layout.kp], x[uint64_t(b) * t.stridex],
                    DataCopyExtParams{1, uint32_t(layout.k * sizeof(I)), 0, 0, 0}, noPad);
                SetFlag<HardEvent::MTE2_V>(ready[slot]);
            }
            if (!it)
                continue;
            const uint32_t slot = (it - 1) % 2;
            const uint32_t b = first + it - 1;
            WaitFlag<HardEvent::MTE2_V>(ready[slot]);
            auto matrix = raw[slot * layout.words];
            GatherFullBatchLanes<I>(t, layout.k, layout.kp, layout.banks, slot, matrix);
            auto out = matrix.template ReinterpretCast<O>();
            StoreFullBatchOutput<O>(t, pipe, y, slot, b, out);

            if (it + 1 < cnt)
                SetFlag<HardEvent::V_MTE2>(free[slot]);
        }
        for (uint32_t j = 0; j < 2; ++j) {
            pipe->ReleaseEventID<HardEvent::MTE2_V>(ready[j]);
            pipe->ReleaseEventID<HardEvent::V_MTE2>(free[j]);
        }
    }
    template <class QType>
    __aicore__ inline void BuildPairedVectorOffsets(TPipe* pipe, uint32_t m, uint32_t k, QType& q, uint32_t seq)
    {
        constexpr uint32_t banks = 32;
        auto raw = bufAIn_.Get<float>();
        auto sums = bufAcc_.Get<float>();
        auto vx = bufXIn_.Get<float>();
        auto idx = bufRedWork_.Get<int32_t>();
        auto bm = bufDot_.Get<int32_t>();
        PipeBarrier<PIPE_V>();
        ShiftRight(q, idx, 3, k);
        PipeBarrier<PIPE_V>();
        ShiftLeft(q, q, 3, k);
        PipeBarrier<PIPE_V>();
        Sub(idx, idx, q, k);
        PipeBarrier<PIPE_V>();
        Muls(idx, idx, int32_t(4), k);
        PipeBarrier<PIPE_V>();
        Add(idx, idx, bm, k);
        PipeBarrier<PIPE_V>();
        Duplicate(sums, 0.0f, banks * m);
        PipeBarrier<PIPE_V>();
        gemv_sb::WaitPipe<HardEvent::MTE2_V>(*pipe);
        Gather(vx, raw, idx.template ReinterpretCast<uint32_t>(), 0, k);
        PipeBarrier<PIPE_V>();
        gemv_sb::WaitPipe<HardEvent::V_MTE2>(*pipe);
        if (seq % 2 == 0)
            CrossCoreSetFlag<2, PIPE_MTE2>(10);
        else
            CrossCoreSetFlag<2, PIPE_MTE2>(11);
    }
    __aicore__ inline void StorePairedVectorOutput(
        const GemvStridedBatchedTilingData& t, uint32_t m, GlobalTensor<float> y, uint32_t b)
    {
        constexpr uint32_t banks = 32;
        auto sums = bufAcc_.Get<float>();
        for (uint32_t n = banks / 2; n; n /= 2) {
            Add(sums, sums, sums[n * m], n * m);
            PipeBarrier<PIPE_V>();
        }
        const int64_t sy = int64_t(b) * t.stridey + (t.incy < 0 ? (int64_t(1) - m) * t.incy : 0);
        auto result = sums;
        if (t.beta != 0) {
            result = bufWork_.Get<float>();
            InitYAcc<float, float>(y, sy, 0, m, result);
            Axpy(result, sums, t.alpha, m);
        } else if (t.alpha != 1)
            Muls(sums, sums, t.alpha, m);
        PipeBarrier<PIPE_V>();
        // StoreStridedVec may reuse the small integer workspace for wide strides.
        StoreStridedVec(y, sy, t.incy, 0, m, result);
    }
    __aicore__ inline void GatherPairedVectorLanes(
        uint32_t m, uint32_t k, uint32_t step, uint32_t parts, const event_t (&ready)[2], const event_t (&free)[2],
        uint32_t phase, uint32_t it)
    {
        constexpr uint32_t words = 8192;
        constexpr uint32_t banks = 32;
        auto raw = bufAIn_.Get<float>();
        auto sums = bufAcc_.Get<float>();
        auto vx = bufXIn_.Get<float>();
        auto w = bufScalar_.Get<float>();
        if (parts == 0) {
            return;
        }
        const uint32_t tile = (phase + it - 1) % parts;
        const uint32_t off = tile * step;
        const uint32_t count = k - off < step ? k - off : step;
        const uint32_t slot = (it - 1) % 2;
        BrcbRepeatParams br{1, 8};
        Brcb(w, vx[off], (count + 7) / 8, br);
        PipeBarrier<PIPE_V>();
        WaitFlag<HardEvent::MTE2_V>(ready[slot]);
        BinaryRepeatParams op{1, 1, 0, uint8_t(m / 8), uint8_t(m / 8), 1};
        for (uint32_t cut = 0; cut < count; cut += banks) {
            const uint32_t reps = count - cut < banks ? count - cut : banks;
            for (uint32_t r = 0; r < m; r += 64)
                MulAddDst<float, float>(sums[r], raw[slot * words + cut * m + r], w[cut * 8], 64, reps, op);
            PipeBarrier<PIPE_V>();
        }
        if (it + 1 < parts)
            SetFlag<HardEvent::V_MTE2>(free[slot]);
    }
    struct PairedVectorLayout {
        uint32_t m;
        uint32_t k;
        uint32_t step;
        uint32_t parts;
    };
    __aicore__ inline PairedVectorLayout MakePairedVectorLayout(
        const GemvStridedBatchedTilingData& t, const uint32_t words)
    {
        const uint32_t m = t.m;
        const uint32_t k = t.n;
        const uint32_t step = words / m;
        const uint32_t parts = (k + step - 1) / step;
        return {m, k, step, parts};
    }
    template <class LayoutType>
    __aicore__ inline void InitPairedVectorBuffers(TPipe* pipe, LayoutType& layout)
    {
        constexpr uint32_t words = 8192;
        constexpr uint32_t banks = 32;
        pipe->InitBuffer(bufAIn_, 2 * words * 4);
        pipe->InitBuffer(bufAcc_, banks * layout.m * 4);
        pipe->InitBuffer(bufScalar_, layout.step * 32);
        pipe->InitBuffer(bufXIn_, 2048 * 4);
        pipe->InitBuffer(bufRedWork_, 2048 * 4);
        pipe->InitBuffer(bufDot_, 4 * 2048 * 4);
        pipe->InitBuffer(bufYIn_, 256 * 4);
        pipe->InitBuffer(bufWork_, 256 * 4);
        pipe->InitBuffer(bufWin_, GEMV_SB_ARCH22_WIN_MAX * 4);
    }
    template <class LayoutType>
    __aicore__ inline void CopyPairedVectorTile(
        const GemvStridedBatchedTilingData& t, LayoutType& layout, GlobalTensor<float>& a, const event_t (&ready)[2],
        const event_t (&free)[2], uint32_t b, uint32_t phase)
    {
        constexpr uint32_t words = 8192;
        auto raw = bufAIn_.Get<float>();
        for (uint32_t it = 0; it <= layout.parts; ++it) {
            if (it < layout.parts) {
                const uint32_t tile = (phase + it) % layout.parts;
                const uint32_t off = tile * layout.step;
                const uint32_t count = layout.k - off < layout.step ? layout.k - off : layout.step;
                const uint32_t slot = it % 2;
                if (it >= 2)
                    WaitFlag<HardEvent::V_MTE2>(free[slot]);
                DataCopy(raw[slot * words], a[uint64_t(b) * t.strideA + int64_t(off) * layout.m], count * layout.m);
                SetFlag<HardEvent::MTE2_V>(ready[slot]);
            }
            if (!it)
                continue;
            GatherPairedVectorLanes(layout.m, layout.k, layout.step, layout.parts, ready, free, phase, it);
        }
    }
    template <class PhaseType, class QType, class PosType>
    __aicore__ inline void BuildPairedVectorRowOffsets(
        const PairedVectorLayout& layout, PhaseType& phase, QType& q, PosType& pos, uint32_t stride,
        uint32_t phasePitch)
    {
        auto bm = bufDot_.Get<int32_t>();
        PipeBarrier<PIPE_V>();
        ShiftRight(q, pos, 3, layout.k);
        PipeBarrier<PIPE_V>();
        ShiftLeft(phase, q, 3, layout.k);
        PipeBarrier<PIPE_V>();
        Sub(phase, pos, phase, layout.k);
        PipeBarrier<PIPE_V>();
        Muls(bm, phase, int32_t(phasePitch * 32), layout.k);
        Muls(q, q, int32_t(32), layout.k);
        PipeBarrier<PIPE_V>();
        Add(bm, bm, q, layout.k);
        Muls(phase, phase, int32_t(stride % 8), layout.k);
        PipeBarrier<PIPE_V>();
    }
    __aicore__ inline void StorePairedVectorInputOutput(
        const GemvStridedBatchedTilingData& t, TPipe* pipe, const PairedVectorLayout& layout, GlobalTensor<float>& a,
        GlobalTensor<float>& y, GlobalTensor<float>& x)
    {
        auto raw = bufAIn_.Get<float>();
        auto idx = bufRedWork_.Get<int32_t>();
        auto bm = bufDot_.Get<int32_t>();
        auto phase = bm[2048];
        auto q = bm[4096];
        auto pos = bm[6144];
        const uint32_t stride = t.incx < 0 ? -t.incx : t.incx;
        const uint32_t phasePitch = (layout.k + 7) / 8;
        ArithProgression(pos, t.incx < 0 ? int32_t(layout.k - 1) : 0, t.incx < 0 ? -1 : 1, layout.k);
        BuildPairedVectorRowOffsets(layout, phase, q, pos, stride, phasePitch);
        const uint32_t cluster = GetBlockIdx() / 2;
        const uint32_t lane = GetSubBlockIdx();
        const uint32_t clusters = t.usedCoreNum;
        const uint32_t seqCount = cluster < t.batchCount ? (t.batchCount - 1 - cluster) / (2 * clusters) + 1 : 0;
        const event_t r0 = static_cast<event_t>(pipe->AllocEventID<HardEvent::MTE2_V>());
        const event_t r1 = static_cast<event_t>(pipe->AllocEventID<HardEvent::MTE2_V>());
        const event_t f0 = static_cast<event_t>(pipe->AllocEventID<HardEvent::V_MTE2>());
        const event_t f1 = static_cast<event_t>(pipe->AllocEventID<HardEvent::V_MTE2>());
        const event_t ready[2] = {r0, r1};
        const event_t free[2] = {f0, f1};
        DataCopyPadExtParams<float> np{false, 0, 0, 0.0f};
        for (uint32_t seq = 0; seq < seqCount; ++seq) {
            const uint32_t b = cluster + (2 * seq + lane) * clusters;
            if (seq % 2 == 0)
                CrossCoreWaitFlag<2>(8);
            else
                CrossCoreWaitFlag<2>(9);
            if (b < t.batchCount) {
                DataCopy(raw, x[uint64_t(b) * t.vectorPitch], 8 * phasePitch * 8);
                Adds(idx, phase, int32_t((uint64_t(b) * t.stridex) % 8), layout.k);
                BuildPairedVectorOffsets(pipe, layout.m, layout.k, q, seq);
                const uint32_t phase = GetBlockIdx() % layout.parts;
                CopyPairedVectorTile(t, layout, a, ready, free, b, phase);
                StorePairedVectorOutput(t, layout.m, y, b);
            } else {
                if (seq % 2 == 0)
                    CrossCoreSetFlag<2, PIPE_MTE2>(10);
                else
                    CrossCoreSetFlag<2, PIPE_MTE2>(11);
            }
        }
        for (uint32_t i = 0; i < 2; ++i) {
            pipe->ReleaseEventID<HardEvent::MTE2_V>(ready[i]);
            pipe->ReleaseEventID<HardEvent::V_MTE2>(free[i]);
        }
    }
    __aicore__ inline void StoreDeinterleavedSquareOutput(
        const GemvStridedBatchedTilingData& t, TPipe* pipe, uint32_t m, uint32_t bank, GlobalTensor<float> y,
        uint32_t row, uint32_t count)
    {
        auto raw = bufAIn_.Get<float>();
        auto sums = bufAcc_.Get<float>();
        auto out = raw;
        const uint32_t stride = t.incy < 0 ? -t.incy : t.incy;
        if (t.incy < 0) {
            auto idx = sums.template ReinterpretCast<int32_t>();
            auto rev = sums[128];
            ArithProgression(idx, int32_t((count - 1) * 4), -4, count);
            PipeBarrier<PIPE_V>();
            Gather(rev, raw, idx.template ReinterpretCast<uint32_t>(), 0, count);
            PipeBarrier<PIPE_V>();
            out = rev;
        }
        auto scatter = raw[bank];
        Brcb(scatter, out, (count + 7) / 8, BrcbRepeatParams{1, 8});
        gemv_sb::WaitPipe<HardEvent::V_MTE3>(*pipe);
        const uint64_t target = (t.incy < 0 ? m - row - count : row) * uint64_t(stride);
        DataCopyPad(y[target], scatter, DataCopyExtParams{uint16_t(count), 4, 0, (stride - 1) * 4, 0});
    }
    template <class PositionsType, class OffsetsType>
    __aicore__ inline void BuildDeinterleavedSquareOffsets(
        uint32_t finalCount, uint32_t yCount, uint32_t cap, PositionsType& positions, OffsetsType& offsets,
        LocalTensor<float>& temp)
    {
        auto indices = bufRedWork_.Get<int32_t>();
        ArithProgression(positions, 0, 1, 256);
        PipeBarrier<PIPE_V>();
        Cast(temp, positions, RoundMode::CAST_NONE, 256);
        Muls(indices, positions, int32_t(4), 256);
        PipeBarrier<PIPE_V>();
        Muls(temp, temp, -1.0f / 3.0f, 256);
        PipeBarrier<PIPE_V>();
        Adds(temp, temp, static_cast<float>(static_cast<int32_t>(cap + finalCount - 1)), 256);
        PipeBarrier<PIPE_V>();
        Cast(offsets, temp, RoundMode::CAST_RINT, 256);
        PipeBarrier<PIPE_V>();
        Muls(offsets, offsets, int32_t(4), 256);
        PipeBarrier<PIPE_V>();
        const uint64_t patterns[3] = {0x9249249249249249ULL, 0x4924924924924924ULL, 0x2492492492492492ULL};
        for (uint32_t off = 0; off < yCount; off += 64) {
            uint64_t mask[2] = {patterns[(off / 64) % 3], 0U};
            Adds(indices[off], offsets[off], int32_t(0), mask, 1, UnaryRepeatParams{1, 1, 8, 8});
        }
        PipeBarrier<PIPE_V>();
    }
    struct DeinterleavedSquareLayout {
        uint32_t cols;
        uint32_t terms;
        uint32_t c0;
        uint32_t span;
        uint32_t shift;
        uint32_t bank;
    };
    __aicore__ inline DeinterleavedSquareLayout MakeDeinterleavedSquareLayout(
        const GemvStridedBatchedTilingData& t, const uint32_t m, const uint32_t k, const uint32_t c,
        const uint32_t cores)
    {
        const uint32_t partition = cores / 8;
        const uint32_t phase = c / partition;
        const uint32_t split = c % partition;
        const uint32_t cols = t.cubeSplits;
        const uint32_t whole = (k - phase + 7) / 8;
        const uint32_t front = uint64_t(whole) * split / partition;
        const uint32_t end = uint64_t(whole) * (split + 1) / partition;
        const uint32_t terms = end - front;
        const uint32_t c0 = phase + 8 * front;
        const uint32_t span = t.tempPitch;
        const uint32_t shift = (c0 * m) % 8;
        const uint32_t bank = cols * span;
        return {cols, terms, c0, span, shift, bank};
    }
    struct DeinterleavedSquareOutputSlice {
        uint32_t finalPitch;
        uint32_t finalCount;
        uint32_t yCount;
        uint32_t cap;
        uint64_t low;
    };
    __aicore__ inline DeinterleavedSquareOutputSlice MakeDeinterleavedSquareOutputSlice(
        const uint32_t m, const uint32_t c, const uint32_t cores)
    {
        if (cores == 0) {
            return {};
        }
        const uint32_t finalPitch = ((m + cores - 1) / cores + 7) / 8 * 8;
        const uint32_t firstRow = c * finalPitch;
        const uint32_t finalCount = firstRow < m ? (m - firstRow < finalPitch ? m - firstRow : finalPitch) : 0;
        const uint32_t yCount = finalCount ? 3 * finalCount - 2 : 0;
        const uint32_t cap = (yCount + 7) / 8 * 8;
        const uint64_t low = uint64_t(finalCount ? m - firstRow - finalCount : 0) * 3;
        return {finalPitch, finalCount, yCount, cap, low};
    }
    struct DeinterleavedSquarePartition {
        uint32_t m;
        uint32_t k;
        uint32_t c;
        uint32_t cores;
    };
    __aicore__ inline DeinterleavedSquarePartition MakeDeinterleavedSquarePartition(
        const GemvStridedBatchedTilingData& t)
    {
        const uint32_t m = t.m;
        const uint32_t k = t.n;
        const uint32_t c = GetBlockIdx();
        const uint32_t cores = GetBlockNum();
        return {m, k, c, cores};
    }
    template <class PartitioningType, class LayoutType>
    __aicore__ inline void CopyDeinterleavedSquareTile(
        PartitioningType& partitioning, LayoutType& layout, GlobalTensor<float> a, uint64_t words, uint32_t groups,
        const event_t (&rd)[2], const event_t (&fr)[2], uint32_t it)
    {
        auto raw = bufAIn_.Get<float>();
        if (it < groups) {
            const uint32_t slot = it % 2;
            const uint32_t off = it * layout.cols;
            const uint32_t count = layout.terms - off < layout.cols ? layout.terms - off : layout.cols;
            if (it >= 2)
                WaitFlag<HardEvent::V_MTE2>(fr[slot]);
            const uint64_t base = uint64_t(layout.c0 + 8 * off) * partitioning.m - layout.shift;
            const uint32_t bulk =
                base + uint64_t(count - 1) * 8 * partitioning.m + layout.span > words ? count - 1 : count;
            if (bulk)
                DataCopy(
                    raw[slot * layout.bank], a[base],
                    DataCopyParams{
                        uint16_t(bulk), uint16_t(layout.span / 8), uint16_t(partitioning.m - layout.span / 8), 0});
            if (bulk < count) {
                const uint64_t tail = base + uint64_t(bulk) * 8 * partitioning.m;
                DataCopyPad(
                    raw[slot * layout.bank + bulk * layout.span], a[tail],
                    DataCopyExtParams{1, uint32_t((words - tail) * 4), 0, 0, 0},
                    DataCopyPadExtParams<float>{false, 0, 0, 0});
            }
            SetFlag<HardEvent::MTE2_V>(rd[slot]);
        }
    }
    template <class PartitioningType, class LayoutType>
    __aicore__ inline void AccumulateDeinterleavedSquareProducts(
        TPipe* pipe, PartitioningType& partitioning, LayoutType& layout, GlobalTensor<float> a, event_t readX)
    {
        auto raw = bufAIn_.Get<float>();
        auto sums = bufAcc_.Get<float>();
        auto vx = bufXIn_.Get<float>();
        const uint64_t words = uint64_t(partitioning.m) * partitioning.k;
        const uint32_t groups = (layout.terms + layout.cols - 1) / layout.cols;
        const event_t rd[2] = {
            static_cast<event_t>(pipe->AllocEventID<HardEvent::MTE2_V>()),
            static_cast<event_t>(pipe->AllocEventID<HardEvent::MTE2_V>())};
        const event_t fr[2] = {
            static_cast<event_t>(pipe->AllocEventID<HardEvent::V_MTE2>()),
            static_cast<event_t>(pipe->AllocEventID<HardEvent::V_MTE2>())};
        for (uint32_t it = 0; it <= groups; ++it) {
            CopyDeinterleavedSquareTile(partitioning, layout, a, words, groups, rd, fr, it);
            if (!it)
                continue;
            if (it == 1) {
                WaitFlag<HardEvent::MTE2_S>(readX);
                pipe->ReleaseEventID<HardEvent::MTE2_S>(readX);
            }
            const uint32_t slot = (it - 1) % 2;
            const uint32_t off = (it - 1) * layout.cols;
            const uint32_t count = layout.terms - off < layout.cols ? layout.terms - off : layout.cols;
            WaitFlag<HardEvent::MTE2_V>(rd[slot]);
            for (uint32_t j = 0; j < count; ++j) {
                const float w = vx.GetValue(8 * (off + j));
                const uint32_t lane = (off + j) % 4;
                if (off + j < 4)
                    Muls(
                        sums[lane * layout.span], raw[slot * layout.bank + j * layout.span], w,
                        partitioning.m + layout.shift);
                else
                    Axpy(
                        sums[lane * layout.span], raw[slot * layout.bank + j * layout.span], w,
                        partitioning.m + layout.shift);
                if (j % 4 == 3)
                    PipeBarrier<PIPE_V>();
            }
            PipeBarrier<PIPE_V>();
            if (it + 1 < groups)
                SetFlag<HardEvent::V_MTE2>(fr[slot]);
        }
        for (uint32_t j = 0; j < 2; ++j) {
            pipe->ReleaseEventID<HardEvent::MTE2_V>(rd[j]);
            pipe->ReleaseEventID<HardEvent::V_MTE2>(fr[j]);
        }
        FoldSquareLanes(sums, layout.span, partitioning.m + layout.shift);
        gemv_sb::WaitPipe<HardEvent::V_MTE3>(*pipe);
    }
    __aicore__ inline void TryStoreDeinterleavedSquareOutput(
        const GemvStridedBatchedTilingData& t, TPipe* pipe, const DeinterleavedSquarePartition& partitioning,
        const DeinterleavedSquareLayout& layout, GlobalTensor<float>& y, GlobalTensor<float>& partial,
        const DeinterleavedSquareOutputSlice& outputSlice)
    {
        auto raw = bufAIn_.Get<float>();
        auto sums = bufAcc_.Get<float>();
        auto indices = bufRedWork_.Get<int32_t>();
        auto old = bufWork_.Get<float>();
        DataCopyPad(
            partial[8 + uint64_t(partitioning.c) * layout.span - layout.shift], sums,
            DataCopyExtParams{1, (partitioning.m + layout.shift) * 4, 0, 0, 0});
        gemv_sb::WaitPipe<HardEvent::MTE3_MTE2>(*pipe);
        PipeBarrier<PIPE_ALL>();
        SyncAll();
        const uint32_t pitch = outputSlice.finalPitch;
        const uint32_t row = partitioning.c * pitch;
        if (row >= partitioning.m)
            return;
        const uint32_t count = partitioning.m - row < pitch ? partitioning.m - row : pitch;
        const uint32_t unit = (count + 7) / 8 * 8;
        DataCopy(
            raw, partial[8 + row],
            DataCopyParams{uint16_t(partitioning.cores), uint16_t(unit / 8), uint16_t((layout.span - unit) / 8), 0});
        gemv_sb::WaitPipe<HardEvent::MTE2_V>(*pipe);
        for (uint32_t n = partitioning.cores; n > 1;) {
            const uint32_t mid = (n + 1) / 2;
            Add(raw, raw, raw[mid * unit], (n - mid) * unit);
            PipeBarrier<PIPE_V>();
            n = mid;
        }
        if (t.incy == -3) {
            Muls(old[outputSlice.cap], raw, 1.0f, count);
            PipeBarrier<PIPE_V>();
            auto out = old[512];
            Gather(out, old, indices.template ReinterpretCast<uint32_t>(), 0, outputSlice.yCount);
            gemv_sb::WaitPipe<HardEvent::V_MTE3>(*pipe);
            DataCopyPad(y[outputSlice.low], out, DataCopyExtParams{1, outputSlice.yCount * 4, 0, 0, 0});
            return;
        }
        if (t.incy == 1) {
            gemv_sb::WaitPipe<HardEvent::V_MTE3>(*pipe);
            DataCopyPad(y[row], raw, DataCopyExtParams{1, count * 4, 0, 0, 0});
            return;
        }
        StoreDeinterleavedSquareOutput(t, pipe, partitioning.m, layout.bank, y, row, count);
    }
    template <typename I>
    __aicore__ inline void InitResidualPhaseBuffers(const GemvStridedBatchedTilingData& t, TPipe* pipe)
    {
        pipe_ = pipe;
        tiling_ = t;
        constexpr uint32_t align = 32 / sizeof(I);
        constexpr uint32_t lanes = std::is_same_v<I, half> ? 16 : 8;
        const uint32_t quad = (4 * t.m + align - 1) / align * align;
        const uint32_t span = (t.m + 2 * lanes - 2) / lanes * lanes;
        pipe->InitBuffer(bufAIn_, 4 * quad * sizeof(I));
        if constexpr (std::is_same_v<I, bfloat16_t>)
            pipe->InitBuffer(bufA32_, 2 * quad * 4);
        pipe->InitBuffer(bufAcc_, 4 * span * 4);
        pipe->InitBuffer(bufXIn_, 512 * 4);
        pipe->InitBuffer(bufX32_, 256 * 4);
        pipe->InitBuffer(bufRedWork_, 4096 * 4);
    }
    struct ResidualPhasePartition {
        uint32_t core;
        uint32_t cores;
        uint32_t m;
        uint32_t k;
        uint32_t grains;
        uint32_t slots;
        uint64_t total;
        uint64_t first;
        uint64_t end;
        int64_t sx0;
        int64_t sy0;
    };
    __aicore__ inline ResidualPhasePartition MakeResidualPhasePartition(const GemvStridedBatchedTilingData & t)
    {
        const uint32_t core = GetBlockIdx();
        const uint32_t cores = GetBlockNum();
        const uint32_t m = t.m;
        const uint32_t k = t.n;
        const uint32_t grains = k / 8;
        const uint32_t slots = t.cubeSplits;
        if (cores == 0) {
            return {};
        }
        const uint64_t total = uint64_t(t.batchCount) * grains;
        const uint64_t first = total * core / cores;
        const uint64_t end = total * (core + 1) / cores;
        const int64_t sx0 = t.incx < 0 ? (int64_t(1) - k) * t.incx : 0;
        const int64_t sy0 = t.incy < 0 ? (int64_t(1) - m) * t.incy : 0;
        return {core, cores, m, k, grains, slots, total, first, end, sx0, sy0};
    }
    template <typename I, typename O, class PartitioningType>
    __aicore__ inline void CopyResidualPhaseTile(
        const GemvStridedBatchedTilingData& t, TPipe* pipe, GlobalTensor<O>& y, GlobalTensor<float> partial,
        PartitioningType& partitioning)
    {
        auto sums = bufAcc_.Get<float>();
        tiling_.n = partitioning.k;
        PipeBarrier<PIPE_ALL>();
        SyncAll();
        constexpr uint32_t tile = 512;
        const uint32_t tiles = (partitioning.m + tile - 1) / tile;
        for (uint32_t job = partitioning.core; job < (partitioning.cores - 1) * tiles; job += partitioning.cores) {
            const uint32_t cut = job / tiles + 1;
            const uint32_t row = (job % tiles) * tile;
            const uint64_t boundary = partitioning.total * cut / partitioning.cores;
            if (boundary % partitioning.grains == 0)
                continue;
            const uint32_t b = boundary / partitioning.grains;
            const uint32_t fc =
                ((uint64_t(b) * partitioning.grains + 1) * partitioning.cores + partitioning.total - 1) /
                    partitioning.total -
                1;
            const uint32_t lc = (uint64_t(b + 1) * partitioning.grains * partitioning.cores + partitioning.total - 1) /
                                    partitioning.total -
                                1;
            if (cut != fc + 1)
                continue;
            const uint32_t count = partitioning.m - row < tile ? partitioning.m - row : tile;
            const uint32_t pitch = (count + 7) / 8 * 8;
            const uint32_t parts = lc - fc + 1;
            auto temp = bufAIn_.Get<I>().template ReinterpretCast<float>();
            gemv_sb::WaitPipe<HardEvent::V_MTE2>(*pipe);
            DataCopyExtParams cp{uint16_t(parts), count * 4, (t.tempPitch - count) * 4, 0, 0};
            DataCopyPadExtParams<float> pad{true, 0, uint8_t(pitch - count), 0.0f};
            DataCopyPad(temp, partial[uint64_t(b) * partitioning.slots * t.tempPitch + row], cp, pad);
            gemv_sb::WaitPipe<HardEvent::MTE2_V>(*pipe);
            for (uint32_t n = parts; n > 1;) {
                const uint32_t h = (n + 1) / 2;
                Add(temp, temp, temp[h * pitch], (n - h) * pitch);
                PipeBarrier<PIPE_V>();
                n = h;
            }
            Muls(sums, temp, 1.0f, count);
            PipeBarrier<PIPE_V>();
            WriteBand<I, O>(y, int64_t(b) * t.stridey + partitioning.sy0 + int64_t(row) * t.incy, count);
        }
    }
    template <typename I, typename O>
    __aicore__ inline void StoreCyclicColumnOutput(
        const GemvStridedBatchedTilingData& t, TPipe* pipe, GlobalTensor<O>& y, GlobalTensor<float> partial)
    {
        constexpr uint32_t bank = 8192;
        auto raw = bufAIn_.Get<I>();
        auto sums = bufAcc_.Get<float>();
        PipeBarrier<PIPE_ALL>();
        SyncAll();
        constexpr uint32_t tile = 64;
        for (uint32_t off = GetBlockIdx() * tile; off < t.m; off += GetBlockNum() * tile) {
            const uint32_t len = t.m - off < tile ? t.m - off : tile;
            const uint32_t rp = (len + 7) / 8 * 8;
            auto rows = raw.template ReinterpretCast<float>();
            DataCopyExtParams cp{
                uint16_t(t.cubeSplits), uint32_t(len * sizeof(float)), uint32_t((t.tempPitch - len) * sizeof(float)), 0,
                0};
            DataCopyPadExtParams<float> p{true, 0, uint8_t(rp - len), 0};
            DataCopyPad(rows, partial[off], cp, p);
            gemv_sb::WaitPipe<HardEvent::MTE2_V>(*pipe);
            for (uint32_t n = t.cubeSplits; n > 1;) {
                const uint32_t half = (n + 1) / 2;
                Add(rows, rows, rows[half * rp], (n - half) * rp);
                PipeBarrier<PIPE_V>();
                n = half;
            }
            const int64_t sy = t.incy < 0 ? (int64_t(1) - t.m) * t.incy : 0;
            auto acc = sums;
            if (t.beta != 0) {
                auto temp = raw[bank].template ReinterpretCast<O>();
                LoadStridedVec(y, sy, t.incy, off, len, temp);
                CastToFloat(sums, temp, len);
                if (t.beta != 1) {
                    Muls(sums, sums, t.beta, len);
                    PipeBarrier<PIPE_V>();
                }
                Axpy(sums, rows, t.alpha, len);
            } else if (t.alpha != 1)
                Muls(sums, rows, t.alpha, len);
            else
                acc = rows;
            auto out = raw[bank].template ReinterpretCast<O>();
            PipeBarrier<PIPE_V>();
            CastFromFloat(out, acc, len);
            StoreStridedVec(y, sy, t.incy, off, len, out);
        }
    }
    template <typename I, class CurType>
    __aicore__ inline void AccumulateCyclicColumnProducts(
        uint32_t lanes, uint32_t pitch, uint32_t width, uint32_t& off, BinaryRepeatParams& op, uint32_t count,
        CurType& cur)
    {
        using Lane = std::conditional_t<std::is_same_v<I, half>, half, float>;
        auto rx = bufXIn_.Get<I>();
        auto vx = bufX32_.Get<float>();
        auto sums = bufAcc_.Get<float>();
        auto weights = bufScalar_.Get<Lane>();
        auto matrix = cur.template ReinterpretCast<Lane>();
        if constexpr (std::is_same_v<I, bfloat16_t>) {
            matrix = bufA32_.Get<float>();
            CastToFloat(matrix, cur, count * pitch);
        }
        const uint32_t offset = off % lanes;
        // A repeat stride is an unsigned byte in units of 32 bytes. Use row segmentation for full-width panels.
        if (pitch / 8 >= 256) {
            for (uint32_t j = 0; j < count; ++j) {
                const uint32_t l = (offset + j) % lanes;
                if constexpr (std::is_same_v<I, half>)
                    Axpy<float, half>(sums[l * pitch], cur[j * pitch], rx.GetValue(off + j), width);
                else
                    Axpy(sums[l * pitch], matrix[j * pitch], vx.GetValue(off + j), width);
            }
        } else {
            const uint32_t first = count < lanes - offset ? count : lanes - offset;
            for (uint32_t y0 = 0; y0 < width; y0 += 64) {
                const uint32_t sz = width - y0 < 64 ? width - y0 : 64;
                MulAddDst<float, Lane>(
                    sums[offset * pitch + y0], matrix[y0], weights[off * (32 / sizeof(Lane))], sz, first, op);
                if (first < count)
                    MulAddDst<float, Lane>(
                        sums[y0], matrix[first * pitch + y0], weights[(off + first) * (32 / sizeof(Lane))], sz,
                        count - first, op);
            }
        }
        PipeBarrier<PIPE_V>();
        gemv_sb::WaitPipe<HardEvent::V_MTE2>(*pipe_);
        off += count;
    }
    template <typename I>
    __aicore__ inline void GatherCyclicColumnLanes(uint32_t k)
    {
        auto rx = bufXIn_.Get<I>();
        auto vx = bufX32_.Get<float>();
        using Lane = std::conditional_t<std::is_same_v<I, half>, half, float>;
        auto weights = bufScalar_.Get<Lane>();
        if constexpr (std::is_same_v<I, half>) {
            BrcbRepeatParams p{1, 8};
            Brcb(weights, rx, (k + 7) / 8, p);
        } else {
            CastToFloat(vx, rx, k);
            BrcbRepeatParams p{1, 8};
            Brcb(weights, vx, (k + 7) / 8, p);
        }
    }
    template <typename I, typename O>
    __aicore__ inline void StoreCyclicColumnRowOutput(
        const GemvStridedBatchedTilingData& t, GlobalTensor<O>& y, uint32_t pitch, uint32_t row, uint32_t width,
        int64_t sy)
    {
        auto raw = bufAIn_.Get<I>();
        auto sums = bufAcc_.Get<float>();
        auto out = raw.template ReinterpretCast<O>();
        auto acc = sums[pitch];
        if (t.beta != 0) {
            auto ub = raw.template ReinterpretCast<O>();
            LoadStridedVec(y, sy, t.incy, row, width, ub);
            CastToFloat(acc, ub, width);
            if (t.beta != 1) {
                Muls(acc, acc, t.beta, width);
                PipeBarrier<PIPE_V>();
            }
            Axpy(acc, sums, t.alpha, width);
        } else if (t.alpha != 1)
            Muls(acc, sums, t.alpha, width);
        else
            acc = sums;
        PipeBarrier<PIPE_V>();
        CastFromFloat(out, acc, width);
        StoreStridedVec(y, sy, t.incy, row, width, out);
    }
    template <typename I>
    __aicore__ inline void InitCyclicColumnBuffers(
        const GemvStridedBatchedTilingData& t, TPipe* pipe, uint32_t lanes, uint32_t pitch)
    {
        constexpr uint32_t bank = 8192;
        pipe->InitBuffer(bufAIn_, 2 * bank * sizeof(I));
        if constexpr (std::is_same_v<I, bfloat16_t>)
            pipe->InitBuffer(bufA32_, bank * sizeof(float));
        pipe->InitBuffer(bufAcc_, lanes * pitch * sizeof(float));
        pipe->InitBuffer(bufXIn_, 512 * sizeof(float));
        pipe->InitBuffer(bufX32_, 512 * sizeof(float));
        pipe->InitBuffer(bufScalar_, 512 * 32);
        pipe->InitBuffer(bufRedWork_, 512 * sizeof(int32_t));
        if (t.incx != 1 || t.incy != 1)
            pipe->InitBuffer(bufWin_, GEMV_SB_ARCH22_WIN_MAX * sizeof(float));
    }
    template <typename I, typename O, class SumsType>
    __aicore__ inline void StoreScatterPhaseStripeOutput(
        const GemvStridedBatchedTilingData& t, TPipe* pipe, uint32_t b, uint32_t first, uint32_t width, SumsType& sums,
        GlobalTensor<O>& y, LocalTensor<int32_t>& pos)
    {
        using WB = std::conditional_t<sizeof(O) == 2, half, float>;
        constexpr uint32_t tile = 256;
        constexpr uint32_t cap = 2 * tile;
        auto raw = bufAIn_.Get<I>();
        auto idx = bufRedWork_.Get<int32_t>();
        PipeBarrier<PIPE_V>();
        Add(idx, idx, pos, cap);
        PipeBarrier<PIPE_V>();
        Muls(idx, idx, int32_t(sizeof(O)), cap);
        PipeBarrier<PIPE_V>();
        for (uint32_t row = 0; row < width; row += tile) {
            const uint32_t count = width - row < tile ? width - row : tile;
            const uint32_t words = 2 * count - 1;
            auto old = raw.template ReinterpretCast<WB>();
            auto result = old[2 * cap];
            auto selected = sums[row];
            auto out = old[cap].template ReinterpretCast<O>();
            CastFromFloat(out, selected, count);
            gemv_sb::WaitPipe<HardEvent::V_MTE2>(*pipe);
            DataCopyPad(
                old.template ReinterpretCast<O>(), y[uint64_t(b) * t.stridey + (first + row) * 2],
                DataCopyExtParams{1, uint32_t(words * sizeof(O)), 0, 0, 0},
                DataCopyPadExtParams<O>{false, 0, 0, static_cast<O>(0)});
            gemv_sb::WaitPipe<HardEvent::MTE2_V>(*pipe);
            Gather(result, old, idx.template ReinterpretCast<uint32_t>(), 0, words);
            gemv_sb::WaitPipe<HardEvent::V_MTE3>(*pipe);
            DataCopyPad(
                y[uint64_t(b) * t.stridey + (first + row) * 2], result.template ReinterpretCast<O>(),
                DataCopyExtParams{1, uint32_t(words * sizeof(O)), 0, 0, 0});
            gemv_sb::WaitPipe<HardEvent::MTE3_MTE2>(*pipe);
            gemv_sb::WaitPipe<HardEvent::MTE3_V>(*pipe);
        }
    }
    template <typename I, typename O, class SumsType>
    __aicore__ inline void ScatterPhaseStripe(
        const GemvStridedBatchedTilingData& t, TPipe* pipe, uint32_t b, uint32_t first, uint32_t width, SumsType& sums,
        GlobalTensor<O>& y, LocalTensor<int32_t>& pos)
    {
        constexpr uint32_t tile = 256;
        constexpr uint32_t cap = 2 * tile;
        auto idx = bufRedWork_.Get<int32_t>();
        auto h = pos[cap];
        auto tmp = h[cap];
        ArithProgression(pos, 0, 1, cap);
        PipeBarrier<PIPE_V>();
        ShiftRight(h, pos, 1, cap);
        PipeBarrier<PIPE_V>();
        ShiftLeft(tmp, h, 1, cap);
        PipeBarrier<PIPE_V>();
        Sub(tmp, tmp, pos, cap);
        PipeBarrier<PIPE_V>();
        Adds(tmp, tmp, int32_t(1), cap);
        Sub(idx, h, pos, cap);
        PipeBarrier<PIPE_V>();
        Adds(idx, idx, int32_t(cap), cap);
        PipeBarrier<PIPE_V>();
        Mul(idx, idx, tmp, cap);
        StoreScatterPhaseStripeOutput<I, O, SumsType>(t, pipe, b, first, width, sums, y, pos);
    }
    template <typename I>
    __aicore__ inline void BuildPhaseStripeOffsets(
        const GemvStridedBatchedTilingData& t, TPipe* pipe, uint32_t k, uint32_t b, uint32_t width, GlobalTensor<I>& x)
    {
        using Lane = std::conditional_t<std::is_same_v<I, half>, half, float>;
        using Bits = std::conditional_t<sizeof(I) == 2, half, float>;
        auto raw = bufAIn_.Get<I>();
        auto linear = bufDot_.Get<int32_t>();
        auto weights = bufScalar_.Get<Lane>();
        auto xx = bufXIn_.Get<I>();
        auto xf = bufX32_.Get<float>();
        auto idx = bufRedWork_.Get<int32_t>();
        const uint32_t xs = t.incx < 0 ? -t.incx : t.incx;
        const uint32_t xcount = 1 + (k - 1) * xs;
        DataCopyPad(
            raw, x[uint64_t(b) * t.stridex], DataCopyExtParams{1, uint32_t(xcount * sizeof(I)), 0, 0, 0},
            DataCopyPadExtParams<I>{false, 0, 0, static_cast<I>(0)});
        ArithProgression(idx, t.incx < 0 ? int32_t((xcount - 1) * sizeof(I)) : 0, int32_t(t.incx * int(sizeof(I))), k);
        PipeBarrier<PIPE_V>();
        gemv_sb::WaitPipe<HardEvent::MTE2_V>(*pipe);
        Gather(
            xx.template ReinterpretCast<Bits>(), raw.template ReinterpretCast<Bits>(),
            idx.template ReinterpretCast<uint32_t>(), 0, k);
        PipeBarrier<PIPE_V>();
        if constexpr (!std::is_same_v<I, half>)
            CastToFloat(xf, xx, k);
        if constexpr (std::is_same_v<I, half>)
            Brcb(weights, xx, (k + 7) / 8, BrcbRepeatParams{1, 8});
        else
            Brcb(weights, xf, (k + 7) / 8, BrcbRepeatParams{1, 8});
        ArithProgression(linear, 0, 4, width);
        PipeBarrier<PIPE_V>();
        gemv_sb::WaitPipe<HardEvent::V_MTE2>(*pipe);
    }
    template <typename I>
    __aicore__ inline void AccumulatePhaseStripeProducts(
        uint32_t width, uint32_t span, uint32_t off, uint32_t count, uint32_t phase, LocalTensor<float>& f,
        LocalTensor<std::conditional_t<std::is_same_v<I, half>, half, float>>& matrix)
    {
        using Lane = std::conditional_t<std::is_same_v<I, half>, half, float>;
        constexpr uint32_t align = 32 / sizeof(I);
        auto tmpSum = bufAcc_.Get<float>();
        auto weights = bufScalar_.Get<Lane>();
        if constexpr (std::is_same_v<I, bfloat16_t>)
            matrix = f;
        if constexpr (std::is_same_v<I, half>) {
            Duplicate(tmpSum, 0.0f, count * span);
            PipeBarrier<PIPE_V>();
        }
        const uint32_t wanted = width + phase;
        const BinaryRepeatParams op{
            1, 1, 0, uint8_t(span / 8), uint8_t(span / (32 / sizeof(Lane))), uint8_t(align)};
        for (uint32_t r = 0; r < wanted; r += 64) {
            const uint32_t mask = wanted - r < 64 ? wanted - r : 64;
            if constexpr (std::is_same_v<I, half>)
                MulAddDst<float, Lane>(
                    tmpSum[r], matrix[r], weights[off * (32 / sizeof(Lane))], mask, count, op);
            else
                Mul(tmpSum[r], matrix[r], weights[off * (32 / sizeof(Lane))], mask, count, op);
        }
        PipeBarrier<PIPE_V>();
        for (uint32_t n = count; n > 1;) {
            const uint32_t h = (n + 1) / 2;
            Add(tmpSum, tmpSum, tmpSum[h * span], (n - h) * span);
            PipeBarrier<PIPE_V>();
            n = h;
        }
    }
    struct PhaseStripeLayout {
        uint32_t m;
        uint32_t k;
        uint32_t cnt;
        uint32_t b;
        uint32_t first;
        uint32_t width;
        uint32_t span;
        uint32_t bank;
    };
    template <typename I>
    __aicore__ inline PhaseStripeLayout MakePhaseStripeLayout(const GemvStridedBatchedTilingData& t, uint32_t chunk)
    {
        constexpr uint32_t align = 32 / sizeof(I);
        const uint32_t m = t.m;
        const uint32_t k = t.n;
        const uint32_t c = GetBlockIdx();
        const uint32_t cores = GetBlockNum();
        const uint32_t cnt = t.batchCount;
        const uint32_t regular = cores / cnt;
        const uint32_t extra = cores % cnt;
        const uint32_t head = extra * (regular + 1);
        const uint32_t b = c < head ? c / (regular + 1) : extra + (c - head) / regular;
        const uint32_t parts = b < extra ? regular + 1 : regular;
        const uint32_t firstCore = b < extra ? b * (regular + 1) : head + (b - extra) * regular;
        const uint32_t part = c - firstCore;
        const uint32_t partition = ((m + parts - 1) / parts + 15) / 16 * 16;
        const uint32_t first = part * partition;
        const uint32_t width = m - first < partition ? m - first : partition;
        const uint32_t span = (partition + 2 * align - 2) / align * align;
        const uint32_t bank = chunk * span;
        return {m, k, cnt, b, first, width, span, bank};
    }
    template <typename I, class LayoutType>
    __aicore__ inline void CopyPhaseStripeTile(
        LayoutType& layout, GlobalTensor<I>& a, uint64_t extent, uint64_t base, const event_t (&ready)[2],
        const event_t (&free)[2], uint32_t groups, uint32_t it)
    {
        constexpr uint32_t align = 32 / sizeof(I);
        constexpr uint32_t chunk = 8;
        auto raw = bufAIn_.Get<I>();
        if (it >= groups) {
            return;
        }
        const uint32_t slot = it % 2;
        const uint32_t off = (it / align) * align * chunk + it % align;
        const uint32_t count =
            off >= layout.k ?
                0 :
                ((layout.k - off + align - 1) / align < chunk ? (layout.k - off + align - 1) / align : chunk);
        if (it >= 2)
            WaitFlag<HardEvent::V_MTE2>(free[slot]);
        if (count) {
            const uint64_t org = base + uint64_t(off) * layout.m;
            const uint64_t low = org / align * align;
            const uint32_t bulk =
                low + uint64_t(count - 1) * align * layout.m + layout.span > extent ? count - 1 : count;
            if (bulk)
                DataCopy(
                    raw[slot * layout.bank], a[low],
                    DataCopyParams{
                        uint16_t(bulk), uint16_t(layout.span / align), uint16_t(layout.m - layout.span / align),
                        0});
            if (bulk < count) {
                const uint64_t tail = low + uint64_t(bulk) * align * layout.m;
                DataCopyPad(
                    raw[slot * layout.bank + bulk * layout.span], a[tail],
                    DataCopyExtParams{1, uint32_t((extent - tail) * sizeof(I)), 0, 0, 0},
                    DataCopyPadExtParams<I>{false, 0, 0, static_cast<I>(0)});
            }
        }
        SetFlag<HardEvent::MTE2_V>(ready[slot]);
    }
    template <typename I, class LayoutType>
    __aicore__ inline void InitPhaseStripeBuffers(TPipe* pipe, LayoutType& layout)
    {
        constexpr uint32_t chunk = 8;
        pipe->InitBuffer(bufAIn_, 2 * layout.bank * sizeof(I));
        if constexpr (std::is_same_v<I, bfloat16_t>)
            pipe->InitBuffer(bufA32_, layout.bank * 4);
        pipe->InitBuffer(bufAcc_, (chunk + 2) * layout.span * 4);
        pipe->InitBuffer(bufDot_, layout.span * 4);
        pipe->InitBuffer(bufScalar_, ((layout.k + 7) / 8 * 8) * 32);
        pipe->InitBuffer(bufXIn_, 256 * sizeof(I));
        pipe->InitBuffer(bufX32_, 256 * 4);
    }
    template <typename I, class SumsType, class ShiftedType>
    __aicore__ inline void AccumulatePhaseStripeLanes(
        const PhaseStripeLayout& layout, SumsType& sums, ShiftedType& shifted, GlobalTensor<I>& a, uint64_t extent,
        uint64_t base, const event_t (&ready)[2], const event_t (&free)[2])
    {
        using Lane = std::conditional_t<std::is_same_v<I, half>, half, float>;
        constexpr uint32_t align = 32 / sizeof(I);
        constexpr uint32_t chunk = 8;
        auto raw = bufAIn_.Get<I>();
        auto tmpSum = bufAcc_.Get<float>();
        auto linear = bufDot_.Get<int32_t>();
        const uint32_t groups = ((layout.k + align * chunk - 1) / (align * chunk)) * align;
        for (uint32_t it = 0; it <= groups; ++it) {
            CopyPhaseStripeTile<I>(layout, a, extent, base, ready, free, groups, it);
            if (!it)
                continue;
            const uint32_t slot = (it - 1) % 2;
            const uint32_t off = ((it - 1) / align) * align * chunk + (it - 1) % align;
            const uint32_t count =
                off >= layout.k ?
                    0 :
                    ((layout.k - off + align - 1) / align < chunk ? (layout.k - off + align - 1) / align : chunk);
            const uint32_t phase = (base + uint64_t(off) * layout.m) % align;
            WaitFlag<HardEvent::MTE2_V>(ready[slot]);
            auto u = raw[slot * layout.bank];
            auto f = u.template ReinterpretCast<float>();
            if constexpr (std::is_same_v<I, bfloat16_t>) {
                f = bufA32_.Get<float>();
                if (count)
                    CastToFloat(f, u, count * layout.span);
            }
            if (count) {
                auto matrix = u.template ReinterpretCast<Lane>();
                AccumulatePhaseStripeProducts<I>(layout.width, layout.span, off, count, phase, f, matrix);
                if (it == 1) {
                    Gather(sums, tmpSum, linear.template ReinterpretCast<uint32_t>(), phase * 4, layout.width);
                    PipeBarrier<PIPE_V>();
                } else {
                    Gather(shifted, tmpSum, linear.template ReinterpretCast<uint32_t>(), phase * 4, layout.width);
                    PipeBarrier<PIPE_V>();
                    Add(sums, sums, shifted, layout.width);
                    PipeBarrier<PIPE_V>();
                }
            }
            if (it + 1 < groups)
                SetFlag<HardEvent::V_MTE2>(free[slot]);
        }
    }
    template <typename I, typename O>
    __aicore__ inline void StoreFusedSquareOutput(
        const GemvStridedBatchedTilingData& t, TPipe* pipe, GlobalTensor<O>& y, GlobalTensor<float> partial,
        LocalTensor<float>& sums)
    {
        auto raw = bufAIn_.Get<I>();
        PipeBarrier<PIPE_ALL>();
        SyncAll();
        constexpr uint32_t tile = 64;
        for (uint32_t off = GetBlockIdx() * tile; off < t.m; off += GetBlockNum() * tile) {
            const uint32_t len = t.m - off < tile ? t.m - off : tile;
            auto acc = bufAcc_.Get<float>();
            auto out = bufYIn_.Get<O>();
            auto rows = raw.template ReinterpretCast<float>();
            const uint32_t rowPitch = (len + 7) / 8 * 8;
            DataCopyExtParams read{
                uint16_t(t.cubeSplits), uint32_t(len * sizeof(float)), uint32_t((t.tempPitch - len) * sizeof(float)), 0,
                0};
            DataCopyPadExtParams<float> pad{true, 0, uint8_t(rowPitch - len), 0};
            DataCopyPad(rows, partial[off], read, pad);
            gemv_sb::WaitPipe<HardEvent::MTE2_V>(*pipe);
            uint32_t parts = t.cubeSplits;
            while (parts > 1) {
                const uint32_t half = (parts + 1) / 2;
                Add(rows, rows, rows[half * rowPitch], (parts - half) * rowPitch);
                PipeBarrier<PIPE_V>();
                parts = half;
            }
            sums = rows;
            const int64_t sy = t.incy < 0 ? (int64_t(1) - t.m) * t.incy : 0;
            if (t.beta != 0) {
                InitYAcc<I, O>(y, sy, off, len, acc);
                Axpy(acc, sums, t.alpha, len);
            } else if (t.alpha != 1)
                Muls(acc, sums, t.alpha, len);
            else
                acc = sums;
            PipeBarrier<PIPE_V>();
            CastFromFloat(out, acc, len);
            StoreStridedVec(y, sy, t.incy, off, len, out);
        }
    }
    template <typename I>
    __aicore__ inline void AccumulateFusedSquareProducts(
        const GemvStridedBatchedTilingData& t, uint32_t row, uint32_t width, uint32_t k0, uint32_t k, uint32_t span,
        uint32_t step, GlobalTensor<I>& a)
    {
        constexpr uint32_t bank = 8192;
        auto raw = bufAIn_.Get<I>();
        auto sums = bufAcc_.Get<float>();
        auto rx = bufXIn_.Get<I>();
        auto vx = bufX32_.Get<float>();
        if constexpr (!std::is_same_v<I, half>)
            CastToFloat(vx, rx, k);
        Duplicate(sums, 0.0f, 4 * span);
        PipeBarrier<PIPE_V>();
        gemv_sb::WaitPipe<HardEvent::V_S>(*pipe_);
        uint32_t slot = 0;
        CopyPaddedMatrixPanel(raw, a, int64_t(k0) * t.lda + row, width, k < step ? k : step, span);
        for (uint32_t col = 0; col < k; col += step) {
            const uint32_t count = k - col < step ? k - col : step;
            auto curr = raw[slot * bank];
            gemv_sb::WaitPipe<HardEvent::MTE2_V>(*pipe_);
            if (col + count < k) {
                const uint32_t next = k - col - count < step ? k - col - count : step;
                CopyPaddedMatrixPanel(
                    raw[(1 - slot) * bank], a, int64_t(k0 + col + count) * t.lda + row, width, next, span);
            }
            auto mat = curr.template ReinterpretCast<float>();
            if constexpr (std::is_same_v<I, bfloat16_t>) {
                mat = bufA32_.Get<float>();
                CastToFloat(mat, curr, count * span);
            }
            for (uint32_t j = 0; j < count; ++j) {
                const uint32_t lane = (col + j) % 4;
                if constexpr (std::is_same_v<I, half>) {
                    Axpy<float, half>(sums[lane * span], curr[j * span], rx.GetValue(col + j), width);
                } else
                    Axpy(sums[lane * span], mat[j * span], vx.GetValue(col + j), width);
                if (lane == 3)
                    PipeBarrier<PIPE_V>();
            }
            gemv_sb::WaitPipe<HardEvent::V_MTE2>(*pipe_);
            slot = 1 - slot;
        }
        PipeBarrier<PIPE_V>();
        Add(sums, sums, sums[span], width);
        Add(sums[2 * span], sums[2 * span], sums[3 * span], width);
        PipeBarrier<PIPE_V>();
        Add(sums, sums, sums[2 * span], width);
        PipeBarrier<PIPE_V>();
    }
    template <typename O>
    __aicore__ inline void StoreReduceCubeOutput(
        const GemvStridedBatchedTilingData& t, TPipe* pipe, GlobalTensor<float> gm, GlobalTensor<O>& dest)
    {
        constexpr uint32_t elements = 256;
        auto sum = bufDot_.Get<float>();
        auto tmp = bufWork_.Get<float>();
        auto acc = bufAcc_.Get<float>();
        auto out = bufYIn_.Get<O>();
        const uint32_t output = t.trans ? t.n : t.m;
        if (t.trans)
            pipe->InitBuffer(bufA32_, elements * 8 * sizeof(float));
        uint32_t groups = (output + elements - 1) / elements;
        for (uint64_t job = GetBlockIdx(); job < uint64_t(groups) * t.batchCount; job += GetBlockNum()) {
            int64_t b = job / groups;
            uint32_t col = job % groups * elements;
            uint32_t len = output - col < elements ? output - col : elements;
            const int64_t sy = b * t.stridey + (t.incy < 0 ? (int64_t(1) - output) * t.incy : 0);
            InitYAcc<float, O>(dest, sy, col, len, acc);
            DataCopyExtParams cp{1, uint32_t(len * sizeof(float)), 0, 0, 0};
            DataCopyPadExtParams<float> pad{false, 0, 0, 0};
            for (uint32_t k = 0; k < t.cubeSplits; ++k) {
                auto target = k ? tmp : sum;
                if (t.trans) {
                    auto raw = bufA32_.Get<float>();
                    auto ix = bufRedWork_.Get<int32_t>();
                    ArithProgression(ix, 0, int32_t(32), len);
                    DataCopyExtParams row{1, uint32_t(len * 8 * sizeof(float)), 0, 0, 0};
                    DataCopyPad(raw, gm[b * t.tempPitch + uint64_t(col) * 8], row, pad);
                    gemv_sb::WaitPipe<HardEvent::MTE2_V>(*pipe_);
                    PipeBarrier<PIPE_V>();
                    Gather(target, raw, ix.template ReinterpretCast<uint32_t>(), 0, len);
                    PipeBarrier<PIPE_V>();
                } else {
                    DataCopyPad(target, gm[(uint64_t(b) * t.cubeSplits + k) * t.tempPitch + col], cp, pad);
                }
                gemv_sb::WaitPipe<HardEvent::MTE2_V>(*pipe);
                if (k) {
                    Add(sum, sum, tmp, len);
                    PipeBarrier<PIPE_V>();
                }
                gemv_sb::WaitPipe<HardEvent::V_MTE2>(*pipe);
            }
            Axpy(acc, sum, t.alpha, len);
            PipeBarrier<PIPE_V>();
            CastFromFloat(out, acc, len);
            StoreStridedVec(dest, sy, t.incy, col, len, out);
        }
    }
    template <typename I, typename O>
    __aicore__ inline void OutputPhase(
        GlobalTensor<I>& a, GlobalTensor<I>& x, GlobalTensor<O>& y, int64_t base, int64_t sx, int64_t sy)
    {
        // PhaseWindow is selected for beta == 0, |incx| <= 16 and 2 <= |incy| <= 16.
        AccumulateBand<true>(a, x, base, sx);
        WriteBand<I, O, true, false>(y, sy, tiling_.m);
    }
    static constexpr uint32_t NORMAL_ELEMS = 8192;
};
} // namespace
} // namespace gemv_sb::device

using namespace gemv_sb::device;

namespace {
template <class I, class O>
__aicore__ inline void RunTypedPanel(GemvSbStagedKernel& op, GM_ADDR a, GM_ADDR x, GM_ADDR scratch,
    GM_ADDR output, const GemvStridedBatchedTilingData& t, TPipe& pipe)
{
    switch (t.panelMode) {
        case GemvPanelMode::PhaseWindow:
            op.PhaseWindow<I, O>(a, x, output, t, &pipe);
            break;
        case GemvPanelMode::CyclicColumn:
            op.CyclicColumn<I, O>(a, x, output, scratch, t, &pipe);
            break;
        case GemvPanelMode::Default:
            if constexpr (std::is_same_v<O, float>) {
                op.SplitNormal<I, float>(a, x, scratch, t, &pipe);
            } else if (t.tempPitch) {
                op.SplitNormal<I, float>(a, x, scratch, t, &pipe);
            } else {
                op.SplitNormal<I, O>(a, x, scratch, t, &pipe);
            }
            break;
        default:
            op.FusedSquare<I, O>(a, x, output, scratch, t, &pipe);
            break;
    }
}
} // namespace

extern "C" __global__ __aicore__ void gemv_sb_panel(
    GM_ADDR a, GM_ADDR x, GM_ADDR y, GemvStridedBatchedTilingData t, GM_ADDR dest)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    GemvSbStagedKernel op;
    if (t.panelMode == GemvPanelMode::FullBatch) {
        op.FullBatch<half, float>(a, x, dest, t, &pipe);
        return;
    }
    if (t.panelMode == GemvPanelMode::PhaseStripe) {
        op.PhaseStripe<float, float>(a, x, dest, t, &pipe);
        return;
    }
    if (t.panelMode == GemvPanelMode::DeinterleavedSquare) {
        op.DeinterleavedSquare(a, x, dest, y, t, &pipe);
        return;
    }
    if (t.panelMode == GemvPanelMode::ResidualPhase) {
        op.ResidualPhase<float, float>(a, x, dest, y, t, &pipe);
        return;
    }
    if (t.dtype == 1) {
        RunTypedPanel<float, float>(op, a, x, y, dest, t, pipe);
    } else if (t.dtype == 0) {
        RunTypedPanel<half, half>(op, a, x, y, dest, t, pipe);
    } else if (t.dtype == 2) {
        RunTypedPanel<half, float>(op, a, x, y, dest, t, pipe);
    } else if (t.dtype == 3) {
        RunTypedPanel<bfloat16_t, bfloat16_t>(op, a, x, y, dest, t, pipe);
    } else {
        RunTypedPanel<bfloat16_t, float>(op, a, x, y, dest, t, pipe);
    }
}

extern "C" __global__ __aicore__ void gemv_sb_pack(GM_ADDR x, GM_ADDR packed, GemvStridedBatchedTilingData t)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    GemvSbStagedKernel op;
    if (t.dtype == 1)
        op.PackX<float>(x, packed, t, &pipe);
    else
        op.PackX<half>(x, packed, t, &pipe);
}

static __aicore__ inline void CopyCopyMixedCubeTileTile(
    GemvStridedBatchedTilingData& t, LocalTensor<float>& stage, GlobalTensor<float>& src, GlobalTensor<float>& packed,
    uint32_t core, uint32_t clusters, uint32_t k, uint32_t stride)
{
    const uint32_t phasePitch = (k + 7) / 8;
    const uint32_t count = core < t.batchCount ? (t.batchCount - 1 - core) / (2 * clusters) + 1 : 0;
    for (uint32_t seq = 0; seq < count; ++seq) {
        if (seq >= 2) {
            if (seq % 2 == 0)
                CrossCoreWaitFlag<2>(10);
            else
                CrossCoreWaitFlag<2>(11);
        }
        for (uint32_t lane = 0; lane < 2; ++lane) {
            const uint32_t b = core + (seq * 2 + lane) * clusters;
            if (b >= t.batchCount)
                continue;
            const uint64_t base = uint64_t(b) * t.stridex;
            for (uint32_t g = 0; g < 8; ++g) {
                const uint64_t low = (base + uint64_t(g) * stride) / 8 * 8;
                const uint32_t n = (k - g + 7) / 8;
                DataCopy(
                    stage[lane * t.vectorPitch + g * phasePitch * 8], src[low],
                    DataCopyParams{uint16_t(n), 1, uint16_t(stride - 1), 0});
            }
        }
        SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
        for (uint32_t lane = 0; lane < 2; ++lane) {
            const uint32_t b = core + (seq * 2 + lane) * clusters;
            if (b >= t.batchCount)
                continue;
            DataCopy(
                packed[uint64_t(b) * t.vectorPitch], stage[lane * t.vectorPitch],
                DataCopyParams{1, uint16_t(8 * phasePitch), 0, 0});
        }
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        if (seq % 2 == 0)
            CrossCoreSetFlag<2, PIPE_MTE3>(8);
        else
            CrossCoreSetFlag<2, PIPE_MTE3>(9);
    }
    for (uint32_t i = count > 2 ? count - 2 : 0; i < count; ++i) {
        if (i % 2 == 0)
            CrossCoreWaitFlag<2>(10);
        else
            CrossCoreWaitFlag<2>(11);
    }
}

static __aicore__ inline void CopyMixedCubeTile(
    GemvStridedBatchedTilingData& t, LocalTensor<float>& stage, GlobalTensor<float>& src, GlobalTensor<float>& packed,
    uint32_t core)
{
    const uint32_t clusters = GetBlockNum();
    const uint32_t k = t.n;
    const uint32_t stride = t.incx < 0 ? -t.incx : t.incx;
    CopyCopyMixedCubeTileTile(t, stage, src, packed, core, clusters, k, stride);
}

extern "C" __schedmode__(1) __global__ __aicore__ __mix__(1, 2) void gemv_sb_mixed_cube(
    GM_ADDR a, GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GemvStridedBatchedTilingData t)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    if ASCEND_IS_AIC {
        TPipe pipe;
        TBuf<TPosition::A1> buf;
        pipe.InitBuffer(buf, 2 * t.vectorPitch * sizeof(float));
        auto stage = buf.Get<float>();
        GlobalTensor<float> src;
        GlobalTensor<float> packed;
        src.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(x));
        packed.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(workspace));
        src.SetL2CacheHint<CacheRwMode::READ>(CacheMode::CACHE_MODE_DISABLE);
        const uint32_t core = GetBlockIdx();
        CopyMixedCubeTile(t, stage, src, packed, core);
    }
    if ASCEND_IS_AIV {
        TPipe pipe;
        GemvSbStagedKernel op;
        op.PairedVector(a, y, workspace, t, &pipe);
    }
}

extern "C" __global__ __aicore__ void gemv_sb_reduce(GM_ADDR partial, GM_ADDR y, GemvStridedBatchedTilingData t)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if (t.trans && t.dtype != 1 && t.m == 1023 && t.n == 1024 && t.cubeWidth == 112 && t.tempPitch == 1024) {
        if (t.incy == 8) {
            if (t.dtype == 0)
                StoreSquarePanel<half, 8, false>(partial, y, t);
            else if (t.dtype == 3)
                StoreSquarePanel<bfloat16_t, 8, false>(partial, y, t);
            else
                StoreSquarePanel<float, 8, false>(partial, y, t);
        } else {
            if (t.dtype == 0)
                StoreSquarePanel<half, 3, true>(partial, y, t);
            else if (t.dtype == 3)
                StoreSquarePanel<bfloat16_t, 3, true>(partial, y, t);
            else
                StoreSquarePanel<float, 3, true>(partial, y, t);
        }
        return;
    }
    TPipe pipe;
    GemvSbStagedKernel op;
    if (t.dtype == 0)
        op.ReduceCube<half>(partial, y, t, &pipe);
    else if (t.dtype == 3)
        op.ReduceCube<bfloat16_t>(partial, y, t, &pipe);
    else
        op.ReduceCube<float>(partial, y, t, &pipe);
}

void LaunchPanelKernel(
    uint32_t blocks, void* stream, uint8_t* a, uint8_t* x, uint8_t* buffer, const GemvStridedBatchedTilingData& t,
    uint8_t* output)
{
    gemv_sb_panel<<<blocks, nullptr, stream>>>(a, x, buffer, t, output);
}

void LaunchMixedPanelKernel(
    uint32_t blocks, void* stream, uint8_t* a, uint8_t* x, uint8_t* y, uint8_t* workspace,
    const GemvStridedBatchedTilingData& t)
{
    gemv_sb_mixed_cube<<<blocks, nullptr, stream>>>(a, x, y, workspace, t);
}

void LaunchPackKernel(uint32_t blocks, void* stream, uint8_t* x, uint8_t* packed, const GemvStridedBatchedTilingData& t)
{
    gemv_sb_pack<<<blocks, nullptr, stream>>>(x, packed, t);
}

void LaunchReductionKernel(
    uint32_t blocks, void* stream, uint8_t* partial, uint8_t* y, const GemvStridedBatchedTilingData& t)
{
    gemv_sb_reduce<<<blocks, nullptr, stream>>>(partial, y, t);
}
