/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "gemv_sb_sparse_panel.h"
#include "gemv_sb_vector_workspace.h"
#include "gemv_strided_batched_kernel.h"
#include "gemv_strided_batched_kernel_impl.h"
#include "gemv_sb_ragged_panel.h"
#include "gemv_sb_pipelined_reduction.h"
#include "gemv_sb_short_reduction.h"
#include "gemv_sb_window_panels.h"

namespace gemv_sb::device {

template <class I, class O, uint32_t M>
__aicore__ inline void GemvStridedBatchedKernelImpl::RaggedEntry(
    GM_ADDR a, GM_ADDR x, GM_ADDR y, const GemvStridedBatchedTilingData& tiling, TPipe* pipe)
{
    tiling_ = tiling;
    pipe_ = pipe;
    blockIdx_ = GetBlockIdx();
    InitRaggedBuffers<I, M>(tiling);

    GlobalTensor<I> mat;
    GlobalTensor<I> vec;
    GlobalTensor<O> output;
    mat.SetGlobalBuffer(reinterpret_cast<__gm__ I*>(a));
    vec.SetGlobalBuffer(reinterpret_cast<__gm__ I*>(x));
    output.SetGlobalBuffer(reinterpret_cast<__gm__ O*>(y));
    const uint32_t grain = tiling.beta == 0 ? 8U : (8448 / M) / 8 * 8;
    const uint32_t n = tiling.n;
    const uint32_t bps = (n + grain - 1) / grain;
    for (uint32_t slot = 0; slot < 2; ++slot) {
        batchReady_[slot] = static_cast<event_t>(pipe_->AllocEventID<HardEvent::MTE2_V>());
        batchFree_[slot] = static_cast<event_t>(pipe_->AllocEventID<HardEvent::V_MTE2>());
    }
    const uint64_t total = uint64_t(bps) * tiling.batchCount;
    const uint32_t cores = GetBlockNum();
    const uint64_t stop = total * (blockIdx_ + 1) / cores;
    const int64_t xo = tiling.incx < 0 ? -(int64_t(M) - 1) * tiling.incx : 0;
    const int64_t yo = tiling.incy < 0 ? -(int64_t(n) - 1) * tiling.incy : 0;
    for (uint64_t begin = total * blockIdx_ / cores; begin < stop;) {
        const uint64_t b = begin / bps;
        const uint64_t next = (b + 1) * bps < stop ? (b + 1) * bps : stop;
        firstOutput_ = uint32_t(begin - b * bps) * grain;
        endOutput_ = uint32_t(next - b * bps) * grain;
        if (endOutput_ > n)
            endOutput_ = n;
        Ragged<I, O, M>(mat, vec, output, b * tiling.strideA, b * tiling.stridex + xo, b * tiling.stridey + yo);
        begin = next;
    }
    for (uint32_t slot = 0; slot < 2; ++slot) {
        pipe_->ReleaseEventID<HardEvent::MTE2_V>(batchReady_[slot]);
        pipe_->ReleaseEventID<HardEvent::V_MTE2>(batchFree_[slot]);
    }
}

template <typename I, typename O>
__aicore__ inline void GemvStridedBatchedKernelImpl::ProcessShortFamily(
    GM_ADDR a, GM_ADDR x, GM_ADDR y, const GemvStridedBatchedTilingData& t, TPipe* pipe)
{
    tiling_ = t;
    pipe_ = pipe;
    GlobalTensor<I> mat;
    GlobalTensor<I> in;
    GlobalTensor<O> out;
    mat.SetGlobalBuffer(reinterpret_cast<__gm__ I*>(a));
    in.SetGlobalBuffer(reinterpret_cast<__gm__ I*>(x));
    out.SetGlobalBuffer(reinterpret_cast<__gm__ O*>(y));
    if (SupportsShortPanel(t)) {
        if (t.incx == 1 || t.incx == -1) {
            RunShortPanel<true>(mat, in, out);
        } else {
            RunShortPanel<false>(mat, in, out);
        }
        return;
    }
    if (t.incy == -16 && InitPiped31(t)) {
        Piped31(mat, in, out);
        return;
    }
    if (InitFewOutputs(t)) {
        FewOutputs(mat, in, out);
        return;
    }
    if (t.batchCount <= 4 && InitDirectDot(t)) {
        DirectDot(mat, in, out);
        return;
    }
    if (t.n < 128 && InitBlockShort(t)) {
        BlockShort(mat, in, out);
        return;
    }
    if (t.m < 8 && InitPhysicalDot(t)) {
        PhysicalDot(mat, in, out);
        return;
    }
    DispatchShortReduction(mat, in, out);
}

template <class I, class O>
__aicore__ inline void GemvStridedBatchedKernelImpl::SingleKind(
    GM_ADDR a, GM_ADDR x, GM_ADDR y, const GemvStridedBatchedTilingData& t, TPipe* pipe)
{
    tiling_ = t;
    pipe_ = pipe;
    GlobalTensor<I> ma;
    GlobalTensor<I> xx;
    GlobalTensor<O> yy;
    ma.SetGlobalBuffer(reinterpret_cast<__gm__ I*>(a));
    xx.SetGlobalBuffer(reinterpret_cast<__gm__ I*>(x));
    yy.SetGlobalBuffer(reinterpret_cast<__gm__ O*>(y));
    if (t.m == 63 && gemv_sb::Within(t.n, 64, 96) && t.incy == -16 && t.alpha == 1 &&
        (t.incx < 0 ? -int64_t(t.incx) : int64_t(t.incx)) <= 32)
        Pipe63(ma, xx, yy);
    else if (InitBlockShort(t))
        BlockShort(ma, xx, yy);
}

template <typename I, typename O>
__aicore__ inline void GemvStridedBatchedKernelImpl::DedicatedStripe(
    GM_ADDR matrix, GM_ADDR vector, GM_ADDR output, const GemvStridedBatchedTilingData& t, TPipe* pipe)
{
    tiling_ = t;
    pipe_ = pipe;
    InitOutputMap(t);
    // Each tile owns disjoint y values, including all original intervening gap bytes.
    constexpr uint32_t bank = 8192;
    pipe->InitBuffer(bufAIn_, 2 * bank * sizeof(I));
    if constexpr (sizeof(I) == 2)
        pipe->InitBuffer(bufA32_, bank * sizeof(float));
    pipe->InitBuffer(bufAcc_, 4 * 2048 * sizeof(float));
    pipe->InitBuffer(bufWork_, 2048 * sizeof(float));
    pipe->InitBuffer(bufYIn_, 2048 * sizeof(float));
    pipe->InitBuffer(bufXIn_, 2048 * sizeof(float));
    pipe->InitBuffer(bufRedWork_, 2048 * sizeof(int32_t));
    pipe->InitBuffer(bufX32_, 256 * sizeof(float));
    if (t.incx != 1 || t.incy != 1)
        pipe->InitBuffer(bufWin_, GEMV_SB_ARCH22_WIN_MAX * sizeof(float));
    GlobalTensor<I> a;
    GlobalTensor<I> x;
    GlobalTensor<O> y;
    a.SetGlobalBuffer(reinterpret_cast<__gm__ I*>(matrix));
    x.SetGlobalBuffer(reinterpret_cast<__gm__ I*>(vector));
    y.SetGlobalBuffer(reinterpret_cast<__gm__ O*>(output));
    for (uint64_t task = GetBlockIdx(); task < uint64_t(t.batchCount) * t.slices; task += GetBlockNum()) {
        const int64_t b = task / t.slices;
        firstOutput_ = uint32_t(task % t.slices) * t.outputsPerSlice;
        endOutput_ = firstOutput_ + t.outputsPerSlice;
        if (endOutput_ > t.m)
            endOutput_ = t.m;
        const int64_t sx = b * t.stridex + (t.incx < 0 ? (int64_t(1) - t.n) * t.incx : 0);
        const int64_t sy = b * t.stridey + (t.incy < 0 ? (int64_t(1) - t.m) * t.incy : 0);
        LongSmall(a, x, y, b * t.strideA, sx, sy);
    }
}

template <typename I, typename O>
__aicore__ inline void GemvStridedBatchedKernelImpl::Window(
    GM_ADDR mat, GM_ADDR vec, GM_ADDR dst, const GemvStridedBatchedTilingData& tiling, TPipe* pipe)
{
    tiling_ = tiling;
    pipe_ = pipe;
    const int64_t xSpan = 1 + (int64_t(tiling.n) - 1) * (gemv_sb::IncrementMagnitude(tiling.incx));
    const int64_t ySpan = 1 + (int64_t(tiling.m) - 1) * (gemv_sb::IncrementMagnitude(tiling.incy));
    GlobalTensor<I> a;
    GlobalTensor<I> x;
    GlobalTensor<O> y;
    a.SetGlobalBuffer(reinterpret_cast<__gm__ I*>(mat));
    x.SetGlobalBuffer(reinterpret_cast<__gm__ I*>(vec));
    y.SetGlobalBuffer(reinterpret_cast<__gm__ O*>(dst));
    InitWindowBuffers<I, O>(tiling, xSpan, ySpan, a, x, y);
}

template <class I, class O>
__aicore__ inline void GemvStridedBatchedKernelImpl::DirectDotEntry(
    GM_ADDR a, GM_ADDR x, GM_ADDR y, const GemvStridedBatchedTilingData& tiling, TPipe* pipe)
{
    pipe_ = pipe;
    tiling_ = tiling;
    blockIdx_ = GetBlockIdx();
    InitOutputMap(tiling);
    constexpr uint32_t inputBytes = sizeof(I);
    InitMiddleTileBuffers(tiling, inputBytes);
    GlobalTensor<I> matrix;
    GlobalTensor<I> vector;
    GlobalTensor<O> dest;
    matrix.SetGlobalBuffer(reinterpret_cast<__gm__ I*>(a));
    vector.SetGlobalBuffer(reinterpret_cast<__gm__ I*>(x));
    dest.SetGlobalBuffer(reinterpret_cast<__gm__ O*>(y));
    const uint32_t n = tiling.n;
    const uint32_t k = tiling.m;
    const uint32_t blocks = (n + 7) / 8;
    const int64_t sx = tiling_.incx < 0 ? (1 - int64_t(k)) * tiling_.incx : 0;
    const int64_t sy = tiling_.incy < 0 ? (1 - int64_t(n)) * tiling_.incy : 0;
    const uint64_t work = uint64_t(blocks) * tiling.batchCount;
    const uint64_t end = work * (blockIdx_ + 1) / GetBlockNum();
    for (uint64_t begin = work * blockIdx_ / GetBlockNum(); begin < end;) {
        const uint64_t b = begin / blocks;
        const uint64_t next = (b + 1) * blocks < end ? (b + 1) * blocks : end;
        firstOutput_ = uint32_t(begin - b * blocks) * 8;
        endOutput_ = uint32_t(next - b * blocks) * 8;
        if (endOutput_ > n)
            endOutput_ = n;
        MidTile(matrix, vector, dest, b * tiling.strideA, b * tiling.stridex + sx, b * tiling.stridey + sy);
        begin = next;
    }
}

template <class I, class O>
__aicore__ inline void GemvStridedBatchedKernelImpl::BundleEntry(
    GM_ADDR a, GM_ADDR x, GM_ADDR y, const GemvStridedBatchedTilingData& tiling, TPipe* pipe)
{
    pipe_ = pipe;
    tiling_ = tiling;
    constexpr uint32_t inputBytes = sizeof(I);
    const int64_t sx = gemv_sb::IncrementMagnitude(tiling.incx);
    InitBundledColumnsBuffers(tiling, sx, inputBytes);
    GlobalTensor<I> matrix;
    GlobalTensor<I> vector;
    GlobalTensor<O> dest;
    matrix.SetGlobalBuffer(reinterpret_cast<__gm__ I*>(a));
    vector.SetGlobalBuffer(reinterpret_cast<__gm__ I*>(x));
    dest.SetGlobalBuffer(reinterpret_cast<__gm__ O*>(y));
    Bundle(matrix, vector, dest);
}

template <typename I, typename O>
__aicore__ inline void GemvStridedBatchedKernelImpl::DispatchShortReduction(
    GlobalTensor<I>& mat, GlobalTensor<I>& in, GlobalTensor<O>& out)
{
    const auto& t = tiling_;
    InitOutputMap(t);
    if (InitPhase33(t)) {
        RunShortReduction<ShortPanelLayout::Interleaved33>(mat, in, out);
        return;
    }
    if (InitLargerShort(t)) {
        RunShortReduction<ShortPanelLayout::Balanced>(mat, in, out);
        return;
    }
    if (InitStreamShort(t)) {
        RunShortReduction<ShortPanelLayout::Flat>(mat, in, out);
        return;
    }
}

template <typename I, typename O>
__aicore__ inline void GemvStridedBatchedKernelImpl::InitWindowBuffers(
    const GemvStridedBatchedTilingData& tiling, int64_t xSpan, int64_t ySpan, GlobalTensor<I>& a,
    GlobalTensor<I>& x, GlobalTensor<O>& y)
{
    constexpr uint32_t inputBytes = sizeof(I);
    constexpr uint32_t outputBytes = sizeof(O);
    constexpr uint32_t align = 32 / sizeof(I);
    if constexpr (std::is_same_v<I, bfloat16_t> && std::is_same_v<O, bfloat16_t>) {
        InitBfloatWindowBuffers(tiling, xSpan, ySpan);
        BFShort(a, x, y);
    } else {
        InitCompactRowsBuffers(tiling, inputBytes, xSpan, outputBytes, ySpan);
        PackedSmall(a, x, y);
    }
}

template <class I, uint32_t M>
__aicore__ inline void GemvStridedBatchedKernelImpl::InitRaggedBuffers(const GemvStridedBatchedTilingData& tiling)
{
    constexpr uint32_t inputBytes = sizeof(I);
    thickY_ = gemv_sb::Within(tiling.incy, 2, 8);
    if (thickY_)
        pipe_->InitBuffer(thickMap_, (4096 + 128) * sizeof(int32_t));
    else
        InitOutputMap(tiling);

    const uint32_t cap = (8448 / M) / 8 * 8;
    pipe_->InitBuffer(bufAIn_, 2 * 8512 * inputBytes);
    if (inputBytes == 2)
        pipe_->InitBuffer(bufA32_, 8512 * sizeof(float));
    pipe_->InitBuffer(ragXMap_, 8 * M * sizeof(int32_t));
    pipe_->InitBuffer(ragExpanded_, 8448 * sizeof(float));
    pipe_->InitBuffer(ragBody_, 1056 * sizeof(int32_t));
    pipe_->InitBuffer(ragEdge_, cap * 16 * sizeof(int32_t));
    pipe_->InitBuffer(bufDot_, (cap * 16 > 1056 ? cap * 16 : 1056) * sizeof(float));
    pipe_->InitBuffer(bufWork_, 1072 * sizeof(float));
    pipe_->InitBuffer(bufRed_, 512 * sizeof(float));
    const uint32_t ioWidth = 512;
    pipe_->InitBuffer(bufXIn_, ioWidth * sizeof(float));
    pipe_->InitBuffer(bufX32_, (M + 15) / 16 * 16 * sizeof(float));
    pipe_->InitBuffer(bufYIn_, 512 * sizeof(float));
    pipe_->InitBuffer(bufAcc_, 512 * sizeof(float));
    pipe_->InitBuffer(bufRedWork_, ioWidth * sizeof(int32_t));
    if (tiling.incx != 1 || tiling.incy != 1)
        pipe_->InitBuffer(bufWin_, (GEMV_SB_ARCH22_WIN_MAX + (thickY_ ? 512 : 0)) * sizeof(float));
}

template <class O>
__aicore__ inline void GemvStridedBatchedKernelImpl::MergeWindowOutput(
    uint32_t n, LocalTensor<float> sums, uint32_t span)
{
    using Lane = std::conditional_t<sizeof(O) == 2, half, float>;
    auto map = thickMap_.Get<int32_t>();
    constexpr uint32_t width = 256 / sizeof(O);
    auto old = bufWin_.Get<Lane>();
    auto yi = bufRedWork_.Get<int32_t>();
    ArithProgression(yi, 0, int32_t(3 * sizeof(O)), n);
    PipeBarrier<PIPE_V>();
    gemv_sb::WaitPipe<HardEvent::MTE2_V>(*pipe_);
    auto small = bufYIn_.Get<Lane>();
    Gather(small, old, yi.template ReinterpretCast<uint32_t>(), 0, n);
    PipeBarrier<PIPE_V>();
    auto original = small.template ReinterpretCast<float>();
    if constexpr (sizeof(O) == 2) {
        original = bufAcc_.Get<float>();
        Cast(original, small.template ReinterpretCast<O>(), RoundMode::CAST_NONE, n);
        PipeBarrier<PIPE_V>();
    }
    Add(sums, sums, original, n);
    PipeBarrier<PIPE_V>();
    auto updated = sums.template ReinterpretCast<Lane>();
    if constexpr (sizeof(O) == 2) {
        auto out = bufYIn_.Get<O>();
        CastFromFloat(out, sums, n);
        updated = out.template ReinterpretCast<Lane>();
    }
    constexpr uint64_t everyThird = 0x9249249249249249ULL;
    for (uint32_t pos = 0; pos < span; pos += width) {
        const uint32_t length = span - pos;
        uint64_t mask[2] = {everyThird << ((3 - pos % 3) % 3), 0};
        if (length < 64)
            mask[0] &= (uint64_t(1) << length) - 1;
        if constexpr (sizeof(O) == 2) {
            if (length > 64) {
                mask[1] = everyThird << ((3 - (pos + 64) % 3) % 3);
                if (length < 128)
                    mask[1] &= (uint64_t(1) << (length - 64)) - 1;
            }
        }
        Gather(
            old[pos], updated, map.template ReinterpretCast<uint32_t>(), ((pos + 2) / 3) * sizeof(O), mask, 1,
            8);
    }
    gemv_sb::WaitPipe<HardEvent::V_MTE3>(*pipe_);
}

template <class O>
__aicore__ inline void GemvStridedBatchedKernelImpl::BuildWindowStoreOffsets(uint32_t n, LocalTensor<float> sums)
{
    using Lane = std::conditional_t<sizeof(O) == 2, half, float>;
    const int32_t dy = tiling_.incy;
    auto old = bufWin_.Get<Lane>();
    if (tiling_.alpha != 1) {
        Muls(sums, sums, tiling_.alpha, n);
        PipeBarrier<PIPE_V>();
    }
    gemv_sb::WaitPipe<HardEvent::MTE2_V>(*pipe_);
    if (tiling_.beta != 0) {
        auto idx = bufRedWork_.Get<int32_t>();
        ArithProgression(idx, 0, int32_t(dy * sizeof(O)), n);
        PipeBarrier<PIPE_V>();
        auto input = bufYIn_.Get<Lane>();
        Gather(input, old, idx.template ReinterpretCast<uint32_t>(), 0, n);
        PipeBarrier<PIPE_V>();
        auto prev = bufAcc_.Get<float>();
        if constexpr (sizeof(O) == 2) {
            auto v = input.template ReinterpretCast<O>();
            CastToFloat(prev, v, n);
        } else
            prev = input.template ReinterpretCast<float>();
        Axpy(sums, prev, tiling_.beta, n);
        PipeBarrier<PIPE_V>();
    }
    auto compact = old[4096];
    if constexpr (sizeof(O) == 2) {
        auto output = compact.template ReinterpretCast<O>();
        CastFromFloat(output, sums, n);
    } else
        DataCopy(compact, sums.template ReinterpretCast<Lane>(), (n + 7) / 8 * 8);
    PipeBarrier<PIPE_V>();
}

template <class O, class SeqType>
__aicore__ inline void GemvStridedBatchedKernelImpl::PrepareWindowStoreValues(
    uint32_t padded, LocalTensor<uint8_t>& key, LocalTensor<float>& fp, SeqType& seq)
{
    const int32_t dy = tiling_.incy;
    auto map = thickMap_.Get<int32_t>();
    auto temp = bufAIn_.Get<int32_t>();
    PipeBarrier<PIPE_V>();
    Muls(temp, map, dy, padded);
    PipeBarrier<PIPE_V>();
    Sub(temp, seq, temp, padded);
    PipeBarrier<PIPE_V>();
    Cast(fp, temp, RoundMode::CAST_NONE, padded);
    PipeBarrier<PIPE_V>();
    CompareScalar(key, fp, 0.0f, CMPMODE::EQ, padded);
    Adds(map, map, int32_t(4096), padded);
    PipeBarrier<PIPE_V>();
    Select(
        map.template ReinterpretCast<float>(), key, map.template ReinterpretCast<float>(),
        seq.template ReinterpretCast<float>(), SELMODE::VSEL_TENSOR_TENSOR_MODE, padded);
    PipeBarrier<PIPE_V>();
    Muls(map, map, int32_t(sizeof(O)), padded);
    PipeBarrier<PIPE_V>();
    thickCached_ = padded;
}

template <class O>
__aicore__ inline void GemvStridedBatchedKernelImpl::WritePhysicalWindow(
    GlobalTensor<O>& y, int64_t sy, uint32_t first, uint32_t n, LocalTensor<float>& sums)
{
    using Lane = std::conditional_t<sizeof(O) == 2, half, float>;
    const int32_t dy = tiling_.incy;
    const uint32_t span = (n - 1) * dy + 1;
    const uint32_t padded = (span + 127) / 128 * 128;
    auto map = thickMap_.Get<int32_t>();
    auto key = map[4096].template ReinterpretCast<uint8_t>();
    auto temp = bufAIn_.Get<int32_t>();
    auto fp = temp.template ReinterpretCast<float>();
    auto seq = temp[4096];
    if (dy == 3 && tiling_.beta == 1 && tiling_.alpha == 1) {
        constexpr uint32_t width = 256 / sizeof(O);
        if (thickCached_ == 0) {
            ArithProgression(map, 4096, 65536 / 3, width);
            PipeBarrier<PIPE_V>();
            ShiftRight(map, map, 16, width);
            PipeBarrier<PIPE_V>();
            Muls(map, map, int32_t(sizeof(O)), width);
            PipeBarrier<PIPE_V>();
            thickCached_ = width;
        }
        auto old = bufWin_.Get<Lane>();
        MergeWindowOutput<O>(n, sums, span);
        DataCopyExtParams copy{1, uint32_t(span * sizeof(O)), 0, 0, 0};
        DataCopyPad(y[sy + int64_t(first) * 3], old.template ReinterpretCast<O>(), copy);
        gemv_sb::WaitPipe<HardEvent::MTE3_MTE2>(*pipe_);
        gemv_sb::WaitPipe<HardEvent::MTE3_V>(*pipe_);
        return;
    }
    if (thickCached_ < padded) {
        // The maximum position is 4095. The fixed-point bias covers truncation
        // of 65536 / dy, yet stays below the distance to the next quotient.
        ArithProgression(map, 4096, 65536 / dy, padded);
        CreateVecIndex(seq, 0, padded);
        PipeBarrier<PIPE_V>();
        ShiftRight(map, map, 16, padded);
        PrepareWindowStoreValues<O>(padded, key, fp, seq);
    }
    auto old = bufWin_.Get<Lane>();
    auto wide = seq.template ReinterpretCast<Lane>();
    DataCopyExtParams cp{1U, uint32_t(span * sizeof(O)), 0, 0, 0};
    DataCopyPadExtParams<O> pad{false, 0, 0, O(0)};
    const int64_t low = sy + int64_t(first) * dy;
    // The physical output was fetched before the first matrix panel.
    BuildWindowStoreOffsets<O>(n, sums);
    Gather(wide, old, map.template ReinterpretCast<uint32_t>(), 0, span);
    gemv_sb::WaitPipe<HardEvent::V_MTE3>(*pipe_);
    DataCopyPad(y[low], wide.template ReinterpretCast<O>(), cp);
    gemv_sb::WaitPipe<HardEvent::MTE3_MTE2>(*pipe_);
    gemv_sb::WaitPipe<HardEvent::MTE3_V>(*pipe_);
}

template <class O>
__aicore__ inline void GemvStridedBatchedKernelImpl::WindowStore(
    GlobalTensor<O>& y, int64_t sy, uint32_t first, uint32_t n, LocalTensor<float> sums)
{
    WritePhysicalWindow<O>(y, sy, first, n, sums);
}

__aicore__ inline bool GemvStridedBatchedKernelImpl::SupportsShortPanel(const GemvStridedBatchedTilingData& t)
{
    return t.trans && t.lda == SHORT_ROWS && t.m == SHORT_ROWS && t.dtype != 1 && t.alpha == 1 && t.beta == 0 &&
           t.incy == 1 && t.incx && t.incx >= -64 && t.incx <= 64 && t.n >= SHORT_COLS && t.n % SHORT_COLS == 0 &&
           t.batchCount >= 8;
}

template <bool UnitInput, class I, class O>
__aicore__ inline void GemvStridedBatchedKernelImpl::InitShortPanel()
{
    pipe_->InitBuffer(shortRaw_, 2 * SHORT_BANK * sizeof(I));
    pipe_->InitBuffer(shortMatrix_, (SHORT_BANK + (UnitInput ? SHORT_PREFIX : 0)) * sizeof(float));
    pipe_->InitBuffer(shortWeight_, 256 * sizeof(float));
    pipe_->InitBuffer(shortIndex_, 256 * sizeof(int32_t));
    pipe_->InitBuffer(shortOut_, 2 * SHORT_COLS * sizeof(float));
    pipe_->InitBuffer(shortStore_, 2 * SHORT_COLS * sizeof(O));
    pipe_->InitBuffer(shortScratch_, 256 * sizeof(float));
    pipe_->InitBuffer(shortVec_, 64 * sizeof(float));
    pipe_->InitBuffer(shortSrc_, (UnitInput ? 64 : SHORT_ROWS * 64 + 64) * sizeof(I));
    pipe_->InitBuffer(shortOrder_, (256 + 64) * sizeof(int32_t));
    if constexpr (UnitInput) {
        pipe_->InitBuffer(shortMain_, SHORT_COLS * 4 * sizeof(float));
        pipe_->InitBuffer(shortHalfSums_, SHORT_COLS * 2 * sizeof(float));
        pipe_->InitBuffer(shortGapSum_, SHORT_COLS * sizeof(float));
        pipe_->InitBuffer(shortEdges_, SHORT_COLS * sizeof(float));
    }
}

static __aicore__ constexpr uint64_t ShortReductionEdgeBits()
{
    uint64_t bits = 0;
    for (uint32_t h = 1; h < 8; ++h) {
        bits |= ((uint64_t(1) << h) - 1) << (h * 8 + 8 - h);
    }
    return bits;
}

__aicore__ inline void GemvStridedBatchedKernelImpl::ReduceShortUnit(LocalTensor<float> value, LocalTensor<float> mat)
{
    auto blocksum = shortMain_.Get<float>();
    auto pairs = shortHalfSums_.Get<float>();
    auto edges = shortEdges_.Get<float>();
    auto gap = shortGapSum_.Get<float>();
    uint64_t edgeMask[2] = {ShortReductionEdgeBits(), 0};
#pragma unroll
    for (uint32_t h = 0; h < 4; ++h) {
        const uint32_t first = 2 * h;
        uint64_t mask[2] = {((uint64_t(1) << (31 - first)) - 1) | (((uint64_t(1) << (30 - first)) - 1) << 32), 0};
        BlockReduceSum(blocksum[h * 8], mat[h * 64], SHORT_COLS / 8, mask, 4, 1, SHORT_ROWS);
    }
    // Before row h, its h leading residues occupy the end of every fourth data block.
    BlockReduceSum(gap, shortMatrix_.Get<float>(), SHORT_COLS / 8, edgeMask, 1, 4, SHORT_ROWS);
    PipeBarrier<PIPE_V>();
    PairReduceSum(pairs, blocksum, SHORT_COLS * 4 / 64, 64, 1, 1, 8);
    PipeBarrier<PIPE_V>();
    PairReduceSum(edges, pairs, SHORT_COLS * 2 / 64, 64, 1, 1, 8);
    PipeBarrier<PIPE_V>();
    Add(value, gap, edges, SHORT_COLS);
    PipeBarrier<PIPE_V>();
}

__aicore__ inline void GemvStridedBatchedKernelImpl::ReduceShortStrided(
    LocalTensor<float> value, LocalTensor<float> mat)
{
#pragma unroll
    for (uint32_t h = 0; h < 8; ++h) {
        constexpr uint64_t span = (uint64_t(1) << SHORT_ROWS) - 1;
        const uint32_t lead = (h * SHORT_ROWS) % 8;
        uint64_t mask[2] = {span << lead, 0};
        WholeReduceSum(value[h], mat[h * SHORT_ROWS - lead], mask, SHORT_COLS / 8, 8, 1, SHORT_ROWS);
    }
    PipeBarrier<PIPE_V>();
}

template <class I>
__aicore__ inline void GemvStridedBatchedKernelImpl::InitShortWeights()
{
    const auto inc = tiling_.incx;
    auto aux = shortOrder_.Get<int32_t>();
    auto iid = shortIndex_.Get<int32_t>();
    ArithProgression(aux, inc < 0 ? int32_t(-(int64_t(SHORT_ROWS) - 1) * inc * sizeof(I)) : 0,
        int32_t(inc * int64_t(sizeof(I))), SHORT_ROWS);
    BuildRepeatedInputOffsets(shortScratch_.Get<int32_t>(), shortWeight_.Get<float>(), iid, iid, SHORT_ROWS,
        8 * SHORT_ROWS);
    PipeBarrier<PIPE_V>();
    gemv_sb::WaitPipe<HardEvent::V_MTE2>(*pipe_);
}

template <class I>
__aicore__ inline void GemvStridedBatchedKernelImpl::RefreshShortWeights()
{
    using Lane = std::conditional_t<sizeof(I) == 2, half, float>;
    auto lane = shortScratch_.Get<Lane>();
    auto xin = shortSrc_.Get<I>();
    auto xvec = shortVec_.Get<float>();
    auto indices = shortIndex_.Get<uint32_t>();
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
    Gather(lane, xin.template ReinterpretCast<Lane>(), shortOrder_.Get<uint32_t>(), 0, SHORT_ROWS);
    PipeBarrier<PIPE_V>();
    auto typed = lane.template ReinterpretCast<I>();
    CastToFloat(xvec, typed, SHORT_ROWS);
    Gather(shortWeight_.Get<float>(), xvec, indices, 0, 8 * SHORT_ROWS);
    PipeBarrier<PIPE_V>();
}

template <class I>
__aicore__ inline void GemvStridedBatchedKernelImpl::FetchShortPanel(
    GlobalTensor<I>& a, uint64_t job, uint32_t panels, uint32_t bank)
{
    DataCopyExtParams cp{1, SHORT_BANK * sizeof(I), 0, 0, 0};
    DataCopyPadExtParams<I> pad{false, 0, 0, static_cast<I>(0)};
    DataCopyPad(shortRaw_.Get<I>()[bank * SHORT_BANK],
        a[(job / panels) * tiling_.strideA + (job % panels) * SHORT_BANK], cp, pad);
    SetFlag<HardEvent::MTE2_V>(bank ? EVENT_ID1 : EVENT_ID0);
}

    template <bool UnitInput, class I>
    __aicore__ inline LocalTensor<float> GemvStridedBatchedKernelImpl::WeightShortPanel(uint32_t bank)
    {
        auto curr = shortRaw_.Get<I>()[bank * SHORT_BANK];
        auto mat = curr.template ReinterpretCast<float>();
        if constexpr (sizeof(I) == 2) {
            mat = shortMatrix_.Get<float>()[UnitInput ? SHORT_PREFIX : 0];
            Cast(mat, curr, RoundMode::CAST_NONE, SHORT_BANK);
            PipeBarrier<PIPE_V>();
        }
        auto weight = shortWeight_.Get<float>();
        BinaryRepeatParams periodic{1, 1, 1, SHORT_ROWS, SHORT_ROWS, 0};
#pragma unroll
        for (uint32_t phase = 0; phase < 4; ++phase) {
            const uint32_t base = phase * 64;
            const uint32_t mask = 8 * SHORT_ROWS - base > 64 ? 64 : 8 * SHORT_ROWS - base;
            Mul(mat[base], mat[base], weight[base], mask, SHORT_COLS / 8, periodic);
        }
        PipeBarrier<PIPE_V>();
        return mat;
    }

template <bool UnitInput, class I, class O>
__aicore__ inline void GemvStridedBatchedKernelImpl::ProcessShortPanelJobs(
    GlobalTensor<I>& a, GlobalTensor<I>& x, GlobalTensor<O>& y, uint32_t panels, uint64_t begin, uint64_t end,
    uint64_t& prev, uint64_t job)
{
    const auto& t = tiling_;
    const uint32_t bank = (job - begin) & 1;
    const event_t ev = bank ? EVENT_ID1 : EVENT_ID0;
    const uint64_t batch = job / panels;
    if (batch != prev) {
        uint32_t stride = t.incx < 0 ? -t.incx : t.incx;
        DataCopyExtParams cp{1, (1 + (SHORT_ROWS - 1) * stride) * uint32_t(sizeof(I)), 0, 0, 0};
        DataCopyPadExtParams<I> pad{false, 0, 0, static_cast<I>(0)};
        DataCopyPad(shortSrc_.Get<I>(), x[batch * t.stridex], cp, pad);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
    }
    if (job + 1 < end) {
        if (job > begin) {
            WaitFlag<HardEvent::V_MTE2>(bank ? EVENT_ID0 : EVENT_ID1);
        }
        FetchShortPanel(a, job + 1, panels, 1 - bank);
    }
    if (batch != prev) {
        RefreshShortWeights<I>();
        prev = batch;
    }
    WaitFlag<HardEvent::MTE2_V>(ev);
    auto mat = WeightShortPanel<UnitInput, I>(bank);
    if (job >= begin + 2) {
        WaitFlag<HardEvent::MTE3_V>(ev);
    }
    auto value = shortOut_.Get<float>()[bank * SHORT_COLS];
    if constexpr (UnitInput) {
        ReduceShortUnit(value, mat);
    } else {
        ReduceShortStrided(value, mat);
    }
    if (job + 2 < end) {
        SetFlag<HardEvent::V_MTE2>(ev);
    }
    auto dest = shortStore_.Get<O>()[bank * SHORT_COLS];
    CastFromFloat(dest, value, SHORT_COLS);
    DataCopyExtParams cp{1, SHORT_COLS * sizeof(O), 0, 0, 0};
    SetFlag<HardEvent::V_MTE3>(ev);
    WaitFlag<HardEvent::V_MTE3>(ev);
    DataCopyPad(y[batch * t.stridey + (job % panels) * SHORT_COLS], dest, cp);
    if (job + 2 < end) {
        SetFlag<HardEvent::MTE3_V>(ev);
    }
}

template <bool UnitInput, class I, class O>
__aicore__ inline void GemvStridedBatchedKernelImpl::StoreRunShortPanelOutput(
    GlobalTensor<I>& a, GlobalTensor<I>& x, GlobalTensor<O>& y, uint32_t panels, uint64_t begin, uint64_t end)
{
    FetchShortPanel(a, begin, panels, 0);
    uint64_t prev = ~uint64_t(0);
    for (uint64_t job = begin; job < end; ++job) {
        ProcessShortPanelJobs<UnitInput, I, O>(a, x, y, panels, begin, end, prev, job);
    }
}

template <bool UnitInput, class I, class O>
__aicore__ inline void GemvStridedBatchedKernelImpl::RunShortPanel(
    GlobalTensor<I>& a, GlobalTensor<I>& x, GlobalTensor<O>& y)
{
    const auto& t = tiling_;
    const uint32_t panels = t.n / SHORT_COLS;
    const uint64_t jobs = uint64_t(t.batchCount) * panels;
    const uint64_t begin = jobs * GetBlockIdx() / GetBlockNum();
    const uint64_t end = jobs * (GetBlockIdx() + 1) / GetBlockNum();
    if (begin >= end) {
        return;
    }
    InitShortPanel<UnitInput, I, O>();
    InitShortWeights<I>();
    if constexpr (UnitInput) {
        Duplicate(shortMain_.Get<float>(), 0.f, SHORT_COLS * 4);
        Duplicate(shortGapSum_.Get<float>(), 0.f, SHORT_COLS);
        PipeBarrier<PIPE_V>();
    }
    StoreRunShortPanelOutput<UnitInput, I, O>(a, x, y, panels, begin, end);
    PipeBarrier<PIPE_ALL>();
}

template <class O, class IndyType, class ReverseType>
__aicore__ inline void GemvStridedBatchedKernelImpl::StorePhysicalDotResult(
    IndyType& indy, ReverseType& reverse, uint32_t cols, uint32_t extended)
{
    using OL = std::conditional_t<sizeof(O) == 2, half, float>;
    const auto& t = tiling_;
    auto expanded = physicalExpanded_.Get<float>();
    auto map = physicalMap_.Get<int32_t>();
    auto key = physicalMask_.Get<uint8_t>();
    auto yIn = physicalRaw_.Get<O>();
    auto yOut = bufYIn_.Get<O>();
    auto sums = bufDot_.Get<float>();
    auto temp = bufWork_.Get<float>();
    auto sOld = bufAcc_.Get<float>();
    auto val = sums;
    if (t.incy < 0) {
        Gather(temp, sums, reverse.template ReinterpretCast<uint32_t>(), 0, cols);
        PipeBarrier<PIPE_V>();
        val = temp;
    }
    if (t.beta != 0) {
        auto gathered = bufYIn_.Get<OL>();
        Gather(
            gathered, yIn.template ReinterpretCast<OL>(), indy.template ReinterpretCast<uint32_t>(), 0,
            cols);
        PipeBarrier<PIPE_V>();
        auto yt = gathered.template ReinterpretCast<O>();
        CastToFloat(sOld, yt, cols);
        if (t.beta != 1) {
            Muls(sOld, sOld, t.beta, cols);
            PipeBarrier<PIPE_V>();
        }
        Axpy(sOld, val, t.alpha, cols);
        PipeBarrier<PIPE_V>();
        val = sOld;
    } else if (t.alpha != 1) {
        Muls(val, val, t.alpha, cols);
        PipeBarrier<PIPE_V>();
    }
    CastFromFloat(yOut, val, cols);
    auto update = expanded.template ReinterpretCast<OL>();
    auto old = yIn.template ReinterpretCast<OL>();
    Gather(
        update, yOut.template ReinterpretCast<OL>(), map.template ReinterpretCast<uint32_t>(), 0, extended);
    PipeBarrier<PIPE_V>();
    Select(old, key, update, old, SELMODE::VSEL_TENSOR_TENSOR_MODE, extended);
    gemv_sb::WaitPipe<HardEvent::V_MTE3>(*pipe_);
}

template <class O>
__aicore__ inline void GemvStridedBatchedKernelImpl::BuildPhysicalDotOffsets(uint32_t win, uint32_t sy)
{
    auto grid = physicalRaw_.Get<int32_t>();
    auto expanded = physicalExpanded_.Get<float>();
    auto map = physicalMap_.Get<int32_t>();
    auto key = physicalMask_.Get<uint8_t>();
    CreateVecIndex(grid, 0, win);
    PipeBarrier<PIPE_V>();
    Cast(expanded, grid, RoundMode::CAST_NONE, win);
    PipeBarrier<PIPE_V>();
    Adds(expanded, expanded, 0.125f, win);
    PipeBarrier<PIPE_V>();
    Muls(expanded, expanded, 1.f / float(int32_t(sy)), win);
    PipeBarrier<PIPE_V>();
    Cast(map, expanded, RoundMode::CAST_FLOOR, win);
    PipeBarrier<PIPE_V>();
    Muls(expanded.template ReinterpretCast<int32_t>(), map, int32_t(sy), win);
    PipeBarrier<PIPE_V>();
    Sub(grid, grid, expanded.template ReinterpretCast<int32_t>(), win);
    PipeBarrier<PIPE_V>();
    Cast(expanded, grid, RoundMode::CAST_NONE, win);
    PipeBarrier<PIPE_V>();
    CompareScalar(key, expanded, 0.f, CMPMODE::EQ, win);
    Muls(map, map, int32_t(sizeof(O)), win);
    PipeBarrier<PIPE_V>();
}

template <class I>
__aicore__ inline void GemvStridedBatchedKernelImpl::AccumulatePhysicalDotLanes(
    uint32_t m, float (&c)[7], uint32_t cols)
{
    using L = std::conditional_t<sizeof(I) == 2, half, float>;
    auto aIn = bufAIn_.Get<I>();
    auto a32 = bufA32_.Get<float>();
    auto indx = physicalIndices_.Get<int32_t>();
    auto sums = bufDot_.Get<float>();
    auto temp = bufWork_.Get<float>();
    PipeBarrier<PIPE_V>();
    gemv_sb::WaitPipe<HardEvent::MTE2_V>(*pipe_);
    for (uint32_t k = 0; k < m; ++k) {
        auto data = temp.template ReinterpretCast<L>();
        Gather(
            data, aIn.template ReinterpretCast<L>(), indx.template ReinterpretCast<uint32_t>(),
            k * sizeof(I), cols);
        PipeBarrier<PIPE_V>();
        auto av = data.template ReinterpretCast<float>();
        if constexpr (sizeof(I) == 2) {
            av = a32;
            Cast(av, data.template ReinterpretCast<I>(), RoundMode::CAST_NONE, cols);
            PipeBarrier<PIPE_V>();
        }
        if (k == 0)
            Muls(sums, av, c[k], cols);
        else
            Axpy(sums, av, c[k], cols);
        PipeBarrier<PIPE_V>();
    }
}

__aicore__ inline GemvStridedBatchedKernelImpl::PhysicalDotOutputSlice
GemvStridedBatchedKernelImpl::MakePhysicalDotOutputSlice(const GemvStridedBatchedTilingData& t)
{
    const uint32_t m = t.m;
    const uint32_t n = t.n;
    const uint32_t cap = physicalCap_;
    const uint32_t win = physicalWidth_;
    const uint32_t pitch = cap + 64;
    const uint32_t sx = gemv_sb::IncrementMagnitude(t.incx);
    const uint32_t sy = gemv_sb::IncrementMagnitude(t.incy);
    return {m, n, cap, win, pitch, sx, sy};
}

template <class I, class OutputSliceType>
__aicore__ inline void GemvStridedBatchedKernelImpl::BuildPhysicalDotOutputOffsets(OutputSliceType& outputSlice)
{
    using L = std::conditional_t<sizeof(I) == 2, half, float>;
    const auto& t = tiling_;
    auto xIn = physicalX_.Get<I>();
    auto coef = physicalCoef_.Get<float>();
    auto temp = bufWork_.Get<float>();
    auto xo = coef[64].template ReinterpretCast<int32_t>();
    ArithProgression(
        xo, t.incx < 0 ? int32_t((outputSlice.m - 1) * outputSlice.sx * sizeof(I)) : 0,
        int32_t(t.incx * int64_t(sizeof(I))), outputSlice.m);
    PipeBarrier<PIPE_V>();
    gemv_sb::WaitPipe<HardEvent::MTE2_V>(*pipe_);
    auto xL = temp.template ReinterpretCast<L>();
    Gather(xL, xIn.template ReinterpretCast<L>(), xo.template ReinterpretCast<uint32_t>(), 0, outputSlice.m);
    PipeBarrier<PIPE_V>();
    auto xt = xL.template ReinterpretCast<I>();
    CastToFloat(coef, xt, outputSlice.m);
    gemv_sb::WaitPipe<HardEvent::V_S>(*pipe_);
}

template <class I, class O, class OutputSliceType, class IndyType, class ReverseType>
__aicore__ inline void GemvStridedBatchedKernelImpl::WriteStridedDot(
    GlobalTensor<I>& a, GlobalTensor<I>& x, GlobalTensor<O>& y, OutputSliceType& outputSlice, IndyType& indy,
    ReverseType& reverse)
{
    const auto& t = tiling_;
    auto aIn = bufAIn_.Get<I>();
    auto xIn = physicalX_.Get<I>();
    auto coef = physicalCoef_.Get<float>();
    auto yIn = physicalRaw_.Get<O>();
    ArithProgression(indy, 0, int32_t(outputSlice.sy * sizeof(O)), outputSlice.cap);
    // Reuse the same logical-to-physical mapping for each output window.
    BuildPhysicalDotOffsets<O>(outputSlice.win, outputSlice.sy);
    DataCopyPadExtParams<I> pi{false, 0, 0, static_cast<I>(0)};
    DataCopyPadExtParams<O> po{false, 0, 0, static_cast<O>(0)};
    const uint32_t id = GetBlockIdx();
    const uint32_t cores = GetBlockNum();
    const uint32_t groups = t.batchCount < cores ? t.batchCount : cores;
    const uint32_t workers = (cores - id % groups + groups - 1) / groups;
    const uint32_t firstPanel = id / groups;
    const uint32_t panels = (outputSlice.n + outputSlice.cap - 1) / outputSlice.cap;
    if (firstPanel >= panels)
        return;
    for (uint64_t b = id % groups; b < t.batchCount; b += groups) {
        DataCopyExtParams cx{1, ((outputSlice.m - 1) * outputSlice.sx + 1) * uint32_t(sizeof(I)), 0, 0, 0};
        DataCopyPad(xIn, x[b * t.stridex], cx, pi);
        BuildPhysicalDotOutputOffsets<I>(outputSlice);
        float c[7];
        for (uint32_t k = 0; k < outputSlice.m; ++k)
            c[k] = coef.GetValue(k);
        for (uint32_t panel = firstPanel; panel < panels; panel += workers) {
            const uint32_t off = panel * outputSlice.cap;
            const uint32_t cols = outputSlice.n - off < outputSlice.cap ? outputSlice.n - off : outputSlice.cap;
            const uint32_t span = 1 + (cols - 1) * outputSlice.sy;
            const uint32_t extended = (span + 127) / 128 * 128;
            const uint64_t yBase =
                b * t.stridey + (t.incy > 0 ? off : (outputSlice.n - off - cols)) * outputSlice.sy;
            DataCopyExtParams ca{1, cols * outputSlice.m * uint32_t(sizeof(I)), 0, 0, 0};
            DataCopyExtParams cy{1, span * uint32_t(sizeof(O)), 0, 0, 0};
            DataCopyPad(aIn, a[b * t.strideA + uint64_t(off) * outputSlice.m], ca, pi);
            DataCopyPad(yIn, y[yBase], cy, po);
            if (t.incy < 0)
                ArithProgression(reverse, int32_t((cols - 1) * sizeof(float)), -int32_t(sizeof(float)), cols);
            AccumulatePhysicalDotLanes<I>(outputSlice.m, c, cols);
            StorePhysicalDotResult<O>(indy, reverse, cols, extended);
            DataCopyPad(y[yBase], yIn, cy);
            gemv_sb::WaitPipe<HardEvent::MTE3_MTE2>(*pipe_);
            gemv_sb::WaitPipe<HardEvent::V_MTE2>(*pipe_);
            gemv_sb::WaitPipe<HardEvent::MTE3_V>(*pipe_);
        }
    }
}

template <class I, class O, class OutputSliceType, class IndyType>
__aicore__ inline void GemvStridedBatchedKernelImpl::StorePhysicalDotOutput(
    GlobalTensor<I>& a, GlobalTensor<I>& x, GlobalTensor<O>& y, OutputSliceType& outputSlice, IndyType& indy)
{
    auto indx = physicalIndices_.Get<int32_t>();
    auto reverse = indx[outputSlice.pitch * 2];
    ArithProgression(indx, 0, int32_t(outputSlice.m * sizeof(I)), outputSlice.cap);
    WriteStridedDot<I, O, OutputSliceType, IndyType>(a, x, y, outputSlice, indy, reverse);
}

template <class I, class O>
__aicore__ inline void GemvStridedBatchedKernelImpl::PhysicalDot(
    GlobalTensor<I>& a, GlobalTensor<I>& x, GlobalTensor<O>& y)
{
    const auto& t = tiling_;
    const auto outputSlice = MakePhysicalDotOutputSlice(t);
    auto indx = physicalIndices_.Get<int32_t>();
    auto indy = indx[outputSlice.pitch];
    StorePhysicalDotOutput<I, O>(a, x, y, outputSlice, indy);
}
template <class CiType, class GpType>
static __aicore__ inline void BuildNarrowGatherMap(uint32_t n, CiType& ci, GpType& gp)
{
    CreateVecIndex(ci, 0, n);
    PipeBarrier<PIPE_V>();
    auto tmp = gp.template ReinterpretCast<int32_t>();
    ShiftRight(tmp, ci, int32_t(2), n);
    PipeBarrier<PIPE_V>();
    Muls(tmp, tmp, int32_t(4), n);
    PipeBarrier<PIPE_V>();
    Add(ci, ci, tmp, n);
    PipeBarrier<PIPE_V>();
    Muls(ci, ci, int32_t(4), n);
    PipeBarrier<PIPE_V>();
}

struct LongNarrowWindowPartition {
    uint32_t n;
    uint32_t dx;
    uint32_t dy;
    uint32_t xspan;
    uint32_t yspan;
    uint64_t start;
    uint64_t end;
};

static __aicore__ inline LongNarrowWindowPartition MakeLongNarrowWindowPartition(
    const GemvStridedBatchedTilingData& t, const uint32_t bulk)
{
    const uint32_t n = t.n;
    const uint32_t dx = t.incx;
    const uint32_t dy = t.incy;
    const uint32_t xspan = 1 + bulk * dx;
    const uint32_t yspan = 1 + (n - 1) * dy;
    const uint64_t start = uint64_t(t.batchCount) * GetBlockIdx() / GetBlockNum();
    const uint64_t end = uint64_t(t.batchCount) * (GetBlockIdx() + 1) / GetBlockNum();
    return {n, dx, dy, xspan, yspan, start, end};
}

template <class O, class GpType>
static __aicore__ inline void GatherLongNarrowWindowLanes(
    const LongNarrowWindowPartition& partitioning, LocalTensor<float>& out, GpType& gp,
    LocalTensor<std::conditional_t<sizeof(O) == 2, half, float>>& packedOut)
{
    using YLane = std::conditional_t<sizeof(O) == 2, half, float>;
    PipeBarrier<PIPE_V>();
    auto native = out.template ReinterpretCast<YLane>();
    if constexpr (sizeof(O) == 2) {
        auto cast = gp.template ReinterpretCast<O>();
        Cast(cast, out, RoundMode::CAST_RINT, partitioning.n);
        PipeBarrier<PIPE_V>();
        native = cast.template ReinterpretCast<YLane>();
    }
    Brcb(packedOut, native, (partitioning.n + 7) / 8, BrcbRepeatParams{1, 8});
}

template <class I, class FoldedType, class PanelSumsType>
static __aicore__ inline void ReduceLongNarrowWindowTile(
    const LongNarrowWindowPartition& partitioning, LocalTensor<I>& matrix, LocalTensor<float>& exp,
    LocalTensor<float>& partial, FoldedType& folded, PanelSumsType& panelSums, LocalTensor<float>& cv)
{
    constexpr uint32_t bulk = 2048;
    constexpr uint32_t panel = 4;
    for (uint32_t row = 0; row < partitioning.n; row += panel) {
        const uint32_t l = partitioning.n - row < panel ? partitioning.n - row : panel;
        Cast(cv, matrix[row * bulk], RoundMode::CAST_NONE, l * bulk);
        PipeBarrier<PIPE_V>();
        Mul(cv, cv, exp, l * bulk);
        PipeBarrier<PIPE_V>();
        BlockReduceSum(partial, cv, l * 32, 64, 1, 1, 8);
        PipeBarrier<PIPE_V>();
        BlockReduceSum(folded, partial, l * 4, 64, 1, 1, 8);
        PipeBarrier<PIPE_V>();
        WholeReduceSum(panelSums[row * 2], folded, 32, l, 1, 1, 4);
        PipeBarrier<PIPE_V>();
    }
}

struct LongNarrowWindowWorkspace {
    TBuf<TPosition::VECCALC> ab;
    TBuf<TPosition::VECCALC> xb;
    TBuf<TPosition::VECCALC> eb;
    TBuf<TPosition::VECCALC> ib;
    TBuf<TPosition::VECCALC> pb;
    TBuf<TPosition::VECCALC> yb;
    TBuf<TPosition::VECCALC> tb;
    TBuf<TPosition::VECCALC> sb;
    TBuf<TPosition::VECCALC> ob;

    template <class O>
    __aicore__ inline void Init(const LongNarrowWindowPartition& partitioning, TPipe& pipe)
    {
        constexpr uint32_t bulk = 2048;
        constexpr uint32_t panel = 4;
        pipe.InitBuffer(ab, partitioning.n * bulk * 2);
        const uint32_t xbytes = (partitioning.xspan * 2 + 31) / 32 * 32;
        pipe.InitBuffer(xb, xbytes > panel * bulk * 4 ? xbytes : panel * bulk * 4);
        pipe.InitBuffer(eb, panel * bulk * 4);
        pipe.InitBuffer(ib, (bulk + 16 + 96) * 4);
        pipe.InitBuffer(pb, (bulk / 8 * panel + 32) * 4);
        pipe.InitBuffer(yb, (partitioning.yspan * sizeof(O) + 31) / 32 * 32);
        pipe.InitBuffer(tb, partitioning.n * 32);
        pipe.InitBuffer(sb, 12 * 32 * 4);
        pipe.InitBuffer(ob, 32 * 32);
    }
};

template <class I, class O>
struct LongNarrowWindowViews {
    using YLane = std::conditional_t<sizeof(O) == 2, half, float>;
    __aicore__ explicit LongNarrowWindowViews(LongNarrowWindowWorkspace& workspace)
        : matrix(workspace.ab.Get<I>()),
          physical(workspace.xb.Get<half>()),
          exp(workspace.eb.Get<float>()),
          idx(workspace.ib.Get<int32_t>()),
          yi(idx[2048 + 16]),
          ti(yi[32]),
          ci(ti[32]),
          partial(workspace.pb.Get<float>()),
          out(workspace.sb.Get<float>()),
          endvals(out[32]),
          yp(out[64]),
          gp(out[96]),
          folded(out[128]),
          panelSums(out[256]),
          prior(out[320].template ReinterpretCast<YLane>()),
          tail(workspace.tb.Get<half>()),
          rawY(workspace.yb.Get<YLane>()),
          packedOut(workspace.ob.Get<YLane>())
    {}
    LocalTensor<I> matrix;
    LocalTensor<half> physical;
    LocalTensor<float> exp;
    LocalTensor<int32_t> idx;
    LocalTensor<int32_t> yi;
    LocalTensor<int32_t> ti;
    LocalTensor<int32_t> ci;
    LocalTensor<float> partial;
    LocalTensor<float> out;
    LocalTensor<float> endvals;
    LocalTensor<float> yp;
    LocalTensor<float> gp;
    LocalTensor<float> folded;
    LocalTensor<float> panelSums;
    LocalTensor<YLane> prior;
    LocalTensor<half> tail;
    LocalTensor<YLane> rawY;
    LocalTensor<YLane> packedOut;
};

template <class I, class O>
static __aicore__ inline void ReduceLongWindowOutput(const GemvStridedBatchedTilingData& t,
    const LongNarrowWindowPartition& partitioning, LongNarrowWindowViews<I, O>& views, float last)
{
    auto rt = views.gp.template ReinterpretCast<half>();
    Gather(rt, views.tail, views.ti.template ReinterpretCast<uint32_t>(), 0, partitioning.n);
    Gather(views.prior, views.rawY, views.yi.template ReinterpretCast<uint32_t>(), 0, partitioning.n);
    PipeBarrier<PIPE_V>();
    Cast(views.endvals, rt.template ReinterpretCast<I>(), RoundMode::CAST_NONE, partitioning.n);
    if constexpr (sizeof(O) == 2)
        Cast(views.yp, views.prior.template ReinterpretCast<O>(), RoundMode::CAST_NONE, partitioning.n);
    else
        views.yp = views.prior.template ReinterpretCast<float>();
    auto cv = views.physical.template ReinterpretCast<float>();
    ReduceLongNarrowWindowTile<I>(
        partitioning, views.matrix, views.exp, views.partial, views.folded, views.panelSums, cv);
    Gather(views.out, views.panelSums, views.ci.template ReinterpretCast<uint32_t>(), 0, partitioning.n);
    PipeBarrier<PIPE_V>();
    Axpy(views.out, views.endvals, last, partitioning.n);
    PipeBarrier<PIPE_V>();
    Muls(views.out, views.out, t.alpha, partitioning.n);
    PipeBarrier<PIPE_V>();
    Axpy(views.out, views.yp, t.beta, partitioning.n);
    GatherLongNarrowWindowLanes<O>(partitioning, views.out, views.gp, views.packedOut);
}

template <class I, class O>
__aicore__ inline void LongNarrowWindow(GM_ADDR a, GM_ADDR x, GM_ADDR y, const GemvStridedBatchedTilingData& t)
{
    constexpr uint32_t bulk = 2048;
    const auto partitioning = MakeLongNarrowWindowPartition(t, bulk);
    if (partitioning.start == partitioning.end)
        return;
    auto ag = gemv_sb::BindGlobalTensor<I>(a);
    auto xg = gemv_sb::BindGlobalTensor<I>(x);
    auto yg = gemv_sb::BindGlobalTensor<O>(y);
    TPipe pipe;
    LongNarrowWindowWorkspace workspace;
    workspace.Init<O>(partitioning, pipe);
    LongNarrowWindowViews<I, O> views(workspace);
    ArithProgression(views.idx, 0, int32_t(2 * partitioning.dx), bulk + 1);
    ArithProgression(views.yi, 0, int32_t(partitioning.dy * sizeof(O)), partitioning.n);
    ArithProgression(views.ti, 0, 32, partitioning.n);
    BuildNarrowGatherMap(partitioning.n, views.ci, views.gp);
    DataCopyPadExtParams<I> ip{false, 0, 0, I(0)};
    DataCopyPadExtParams<O> op{false, 0, 0, O(0)};
    DataCopyExtParams ac{uint16_t(partitioning.n), bulk * 2, 2, 0, 0};
    DataCopyExtParams tc{uint16_t(partitioning.n), 2, bulk * 2, 0, 0};
    DataCopyExtParams xc{1, partitioning.xspan * 2, 0, 0, 0};
    DataCopyExtParams yc{1, uint32_t(partitioning.yspan * sizeof(O)), 0, 0, 0};
    DataCopyExtParams wc{uint16_t(partitioning.n), sizeof(O), 0, uint32_t((partitioning.dy - 1) * sizeof(O)), 0};
    for (uint64_t b = partitioning.start; b < partitioning.end; ++b) {
        DataCopyPad(views.physical.template ReinterpretCast<I>(), xg[b * t.stridex], xc, ip);
        const auto xr = static_cast<event_t>(pipe.AllocEventID<HardEvent::MTE2_V>());
        SetFlag<HardEvent::MTE2_V>(xr);
        DataCopyPad(views.matrix, ag[b * t.strideA], ac, ip);
        DataCopyPad(views.tail.template ReinterpretCast<I>(), ag[b * t.strideA + bulk], tc, ip);
        DataCopyPad(views.rawY.template ReinterpretCast<O>(), yg[b * t.stridey], yc, op);
        WaitFlag<HardEvent::MTE2_V>(xr);
        pipe.ReleaseEventID<HardEvent::MTE2_V>(xr);
        auto compact = views.partial.template ReinterpretCast<half>();
        Gather(compact, views.physical, views.idx.template ReinterpretCast<uint32_t>(), 0, bulk + 1);
        PipeBarrier<PIPE_V>();
        Cast(views.exp, compact.template ReinterpretCast<I>(), RoundMode::CAST_NONE, bulk + 1);
        gemv_sb::WaitPipe<HardEvent::V_S>(pipe);
        const float last = views.exp.GetValue(bulk);
        DataCopy(views.exp[bulk], views.exp, bulk);
        PipeBarrier<PIPE_V>();
        DataCopy(views.exp[2 * bulk], views.exp, 2 * bulk);
        PipeBarrier<PIPE_V>();
        gemv_sb::WaitPipe<HardEvent::MTE2_V>(pipe);
        ReduceLongWindowOutput(t, partitioning, views, last);
        gemv_sb::WaitPipe<HardEvent::V_MTE3>(pipe);
        DataCopyPad(yg[b * t.stridey], views.packedOut.template ReinterpretCast<O>(), wc);
        gemv_sb::WaitPipe<HardEvent::MTE3_V>(pipe);
        gemv_sb::WaitPipe<HardEvent::V_MTE2>(pipe);
    }
}
} // namespace gemv_sb::device

using namespace gemv_sb::device;

extern "C" __global__ __aicore__ void gemv_sb_longstripe(
    GM_ADDR a, GM_ADDR x, GM_ADDR y, GemvStridedBatchedTilingData t)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    GemvStridedBatchedKernelImpl op;
    if (t.dtype == 0)
        op.DedicatedStripe<half, half>(a, x, y, t, &pipe);
    else if (t.dtype == 1)
        op.DedicatedStripe<float, float>(a, x, y, t, &pipe);
    else if (t.dtype == 2)
        op.DedicatedStripe<half, float>(a, x, y, t, &pipe);
    else if (t.dtype == 3)
        op.DedicatedStripe<bfloat16_t, bfloat16_t>(a, x, y, t, &pipe);
    else
        op.DedicatedStripe<bfloat16_t, float>(a, x, y, t, &pipe);
}
extern "C" __global__ __aicore__ void gemv_sb_window(GM_ADDR a, GM_ADDR x, GM_ADDR y, GemvStridedBatchedTilingData t)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    GemvStridedBatchedKernelImpl op;
    if (t.dtype == 0)
        op.Window<half, half>(a, x, y, t, &pipe);
    else if (t.dtype == 1)
        op.Window<float, float>(a, x, y, t, &pipe);
    else if (t.dtype == 2)
        op.Window<half, float>(a, x, y, t, &pipe);
    else if (t.dtype == 3)
        op.Window<bfloat16_t, bfloat16_t>(a, x, y, t, &pipe);
    else
        op.Window<bfloat16_t, float>(a, x, y, t, &pipe);
}

extern "C" __global__ __aicore__ void gemv_sb_tail_hsh(GM_ADDR a, GM_ADDR x, GM_ADDR y, GemvStridedBatchedTilingData t)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    LongNarrowWindow<half, half>(a, x, y, t);
}
extern "C" __global__ __aicore__ void gemv_sb_tail_hss(GM_ADDR a, GM_ADDR x, GM_ADDR y, GemvStridedBatchedTilingData t)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    LongNarrowWindow<half, float>(a, x, y, t);
}
extern "C" __global__ __aicore__ void gemv_sb_tail_tst(GM_ADDR a, GM_ADDR x, GM_ADDR y, GemvStridedBatchedTilingData t)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    LongNarrowWindow<bfloat16_t, bfloat16_t>(a, x, y, t);
}
extern "C" __global__ __aicore__ void gemv_sb_rag_s(GM_ADDR a, GM_ADDR x, GM_ADDR y, GemvStridedBatchedTilingData t)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    GemvStridedBatchedKernelImpl op;
    if (t.m == 129)
        op.RaggedEntry<float, float, 129>(a, x, y, t, &pipe);
    else
        op.RaggedEntry<float, float, 257>(a, x, y, t, &pipe);
}
extern "C" __global__ __aicore__ void gemv_sb_sparse_s(GM_ADDR a, GM_ADDR x, GM_ADDR y, GemvStridedBatchedTilingData t)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    gemv_sb::SparsePanel<float, float>(a, x, y, t);
}
extern "C" __global__ __aicore__ void gemv_sb_rag_hsh(GM_ADDR a, GM_ADDR x, GM_ADDR y, GemvStridedBatchedTilingData t)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    GemvStridedBatchedKernelImpl op;
    if (t.m == 129)
        op.RaggedEntry<half, half, 129>(a, x, y, t, &pipe);
    else
        op.RaggedEntry<half, half, 257>(a, x, y, t, &pipe);
}
extern "C" __global__ __aicore__ void gemv_sb_sparse_hsh(
    GM_ADDR a, GM_ADDR x, GM_ADDR y, GemvStridedBatchedTilingData t)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    gemv_sb::SparsePanel<half, half>(a, x, y, t);
}
extern "C" __global__ __aicore__ void gemv_sb_rag_hss(GM_ADDR a, GM_ADDR x, GM_ADDR y, GemvStridedBatchedTilingData t)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    GemvStridedBatchedKernelImpl op;
    if (t.m == 129)
        op.RaggedEntry<half, float, 129>(a, x, y, t, &pipe);
    else
        op.RaggedEntry<half, float, 257>(a, x, y, t, &pipe);
}
extern "C" __global__ __aicore__ void gemv_sb_sparse_hss(
    GM_ADDR a, GM_ADDR x, GM_ADDR y, GemvStridedBatchedTilingData t)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    gemv_sb::SparsePanel<half, float>(a, x, y, t);
}
extern "C" __global__ __aicore__ void gemv_sb_rag_tst(GM_ADDR a, GM_ADDR x, GM_ADDR y, GemvStridedBatchedTilingData t)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    GemvStridedBatchedKernelImpl op;
    if (t.m == 129)
        op.RaggedEntry<bfloat16_t, bfloat16_t, 129>(a, x, y, t, &pipe);
    else
        op.RaggedEntry<bfloat16_t, bfloat16_t, 257>(a, x, y, t, &pipe);
}
extern "C" __global__ __aicore__ void gemv_sb_sparse_tst(
    GM_ADDR a, GM_ADDR x, GM_ADDR y, GemvStridedBatchedTilingData t)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    gemv_sb::SparsePanel<bfloat16_t, bfloat16_t>(a, x, y, t);
}
extern "C" __global__ __aicore__ void gemv_sb_rag_tss(GM_ADDR a, GM_ADDR x, GM_ADDR y, GemvStridedBatchedTilingData t)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    GemvStridedBatchedKernelImpl op;
    if (t.m == 129)
        op.RaggedEntry<bfloat16_t, float, 129>(a, x, y, t, &pipe);
    else
        op.RaggedEntry<bfloat16_t, float, 257>(a, x, y, t, &pipe);
}
extern "C" __global__ __aicore__ void gemv_sb_sparse_tss(
    GM_ADDR a, GM_ADDR x, GM_ADDR y, GemvStridedBatchedTilingData t)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    gemv_sb::SparsePanel<bfloat16_t, float>(a, x, y, t);
}
extern "C" __global__ __aicore__ void gemv_sb_mid_s(GM_ADDR a, GM_ADDR x, GM_ADDR y, GemvStridedBatchedTilingData t)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    GemvStridedBatchedKernelImpl op;
    op.DirectDotEntry<float, float>(a, x, y, t, &pipe);
}
extern "C" __global__ __aicore__ void gemv_sb_mid_hsh(GM_ADDR a, GM_ADDR x, GM_ADDR y, GemvStridedBatchedTilingData t)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    GemvStridedBatchedKernelImpl op;
    op.DirectDotEntry<half, half>(a, x, y, t, &pipe);
}
extern "C" __global__ __aicore__ void gemv_sb_mid_hss(GM_ADDR a, GM_ADDR x, GM_ADDR y, GemvStridedBatchedTilingData t)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    GemvStridedBatchedKernelImpl op;
    op.DirectDotEntry<half, float>(a, x, y, t, &pipe);
}
extern "C" __global__ __aicore__ void gemv_sb_mid_tst(GM_ADDR a, GM_ADDR x, GM_ADDR y, GemvStridedBatchedTilingData t)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    GemvStridedBatchedKernelImpl op;
    op.DirectDotEntry<bfloat16_t, bfloat16_t>(a, x, y, t, &pipe);
}
extern "C" __global__ __aicore__ void gemv_sb_mid_tss(GM_ADDR a, GM_ADDR x, GM_ADDR y, GemvStridedBatchedTilingData t)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    GemvStridedBatchedKernelImpl op;
    op.DirectDotEntry<bfloat16_t, float>(a, x, y, t, &pipe);
}
extern "C" __global__ __aicore__ void gemv_sb_bundle_s(GM_ADDR a, GM_ADDR x, GM_ADDR y, GemvStridedBatchedTilingData t)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    GemvStridedBatchedKernelImpl op;
    op.BundleEntry<float, float>(a, x, y, t, &pipe);
}
extern "C" __global__ __aicore__ void gemv_sb_bundle_hsh(
    GM_ADDR a, GM_ADDR x, GM_ADDR y, GemvStridedBatchedTilingData t)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    GemvStridedBatchedKernelImpl op;
    op.BundleEntry<half, half>(a, x, y, t, &pipe);
}
extern "C" __global__ __aicore__ void gemv_sb_bundle_hss(
    GM_ADDR a, GM_ADDR x, GM_ADDR y, GemvStridedBatchedTilingData t)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    GemvStridedBatchedKernelImpl op;
    op.BundleEntry<half, float>(a, x, y, t, &pipe);
}
extern "C" __global__ __aicore__ void gemv_sb_bundle_tst(
    GM_ADDR a, GM_ADDR x, GM_ADDR y, GemvStridedBatchedTilingData t)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    GemvStridedBatchedKernelImpl op;
    op.BundleEntry<bfloat16_t, bfloat16_t>(a, x, y, t, &pipe);
}
extern "C" __global__ __aicore__ void gemv_sb_bundle_tss(
    GM_ADDR a, GM_ADDR x, GM_ADDR y, GemvStridedBatchedTilingData t)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    GemvStridedBatchedKernelImpl op;
    op.BundleEntry<bfloat16_t, float>(a, x, y, t, &pipe);
}
extern "C" __global__ __aicore__ void gemv_sb_blocks(GM_ADDR a, GM_ADDR x, GM_ADDR y, GemvStridedBatchedTilingData t)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    GemvStridedBatchedKernelImpl op;
    if (t.dtype == 1)
        op.SingleKind<float, float>(a, x, y, t, &pipe);
    else if (t.dtype == 0)
        op.SingleKind<half, half>(a, x, y, t, &pipe);
    else if (t.dtype == 2)
        op.SingleKind<half, float>(a, x, y, t, &pipe);
    else if (t.dtype == 3)
        op.SingleKind<bfloat16_t, bfloat16_t>(a, x, y, t, &pipe);
    else
        op.SingleKind<bfloat16_t, float>(a, x, y, t, &pipe);
}
extern "C" __global__ __aicore__ void gemv_sb_narrow_s(GM_ADDR a, GM_ADDR x, GM_ADDR y, GemvStridedBatchedTilingData t)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    GemvStridedBatchedKernelImpl op;
    op.ProcessShortFamily<float, float>(a, x, y, t, &pipe);
}
extern "C" __global__ __aicore__ void gemv_sb_narrow_hsh(
    GM_ADDR a, GM_ADDR x, GM_ADDR y, GemvStridedBatchedTilingData t)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    GemvStridedBatchedKernelImpl op;
    op.ProcessShortFamily<half, half>(a, x, y, t, &pipe);
}
extern "C" __global__ __aicore__ void gemv_sb_narrow_hss(
    GM_ADDR a, GM_ADDR x, GM_ADDR y, GemvStridedBatchedTilingData t)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    GemvStridedBatchedKernelImpl op;
    op.ProcessShortFamily<half, float>(a, x, y, t, &pipe);
}
extern "C" __global__ __aicore__ void gemv_sb_narrow_tst(
    GM_ADDR a, GM_ADDR x, GM_ADDR y, GemvStridedBatchedTilingData t)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    GemvStridedBatchedKernelImpl op;
    op.ProcessShortFamily<bfloat16_t, bfloat16_t>(a, x, y, t, &pipe);
}
extern "C" __global__ __aicore__ void gemv_sb_narrow_tss(
    GM_ADDR a, GM_ADDR x, GM_ADDR y, GemvStridedBatchedTilingData t)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    GemvStridedBatchedKernelImpl op;
    op.ProcessShortFamily<bfloat16_t, float>(a, x, y, t, &pipe);
}
namespace {
bool IsTailPanel(const GemvStridedBatchedTilingData& t)
{
    return t.trans && t.m == 2049 && t.lda == t.m && t.n >= 8 && t.n <= 18 && t.incx >= 1 && t.incx <= 16 &&
           t.incy >= 1 && t.incy <= 32 && t.alpha != 0 && t.beta != 0 && (t.dtype == 0 || t.dtype == 2 || t.dtype == 3);
}

bool IsSparsePanel(const GemvStridedBatchedTilingData& t, int64_t sx)
{
    return t.trans && t.lda == t.m && t.batchCount >= 32 && t.alpha == 1 && (t.beta == 0 || t.beta == 1) && sx <= 128 &&
           t.incy > 0 &&
           ((t.m >= 449 && t.m <= 512 && t.n >= 8 && t.n <= 32 && t.incy <= 64) ||
            (t.m >= 65 && t.m <= 96 && t.n >= 8 && t.n <= 16 && sx >= 32 && t.incy >= 32 && t.incy <= 127 &&
             t.beta == 0));
}

bool IsRaggedPanel(const GemvStridedBatchedTilingData& t, int64_t sx)
{
    return t.trans && t.lda == t.m && t.alpha != 0 && t.alpha > -64 && t.alpha < 64 && t.n >= 64 && t.n <= 512 &&
           ((t.m == 129 && t.batchCount >= 64 && t.incy >= 2 && t.incy <= 8 && sx <= 16) ||
            (t.m == 257 && t.batchCount >= 32 && t.incx == 1 && t.incy == 1));
}

bool IsBundlePanel(const GemvStridedBatchedTilingData& t)
{
    return t.trans && t.m >= 65 && t.m <= 512 && t.n >= 1 && t.n <= 8 && t.lda == t.m && t.batchCount >= 32 &&
           t.beta == 0 && t.alpha != 0 && t.alpha > -64 && t.alpha < 64 && t.incx >= -127 && t.incx <= 127 &&
           t.incy >= -127 && t.incy <= 127;
}

bool IsMiddlePanel(const GemvStridedBatchedTilingData& t)
{
    return t.trans && t.m >= 65 && t.m <= 512 && t.n >= 32 && t.batchCount <= 64 && t.lda == t.m && t.alpha != 0 &&
           t.alpha > -64 && t.alpha < 64;
}

bool UseBlockedKernel(const GemvStridedBatchedTilingData& t, int64_t sx, int64_t sy)
{
    return (
        (t.m == 63 && t.n >= 64 && t.n <= 96 && t.incy == -16 && t.alpha == 1 && sx <= 32) ||
        (t.m <= 16 && t.n <= 48) || (t.dtype == 1 && t.m <= 8 && t.n >= 96 && sy >= 8));
}

// Blocked gathers use a power-of-two y stride and DMA gaps counted in bytes.
bool FitsBlockedPanel(const GemvStridedBatchedTilingData& t, int64_t sx, int64_t sy)
{
    const uint64_t xs = 1 + (t.m - 1) * sx;
    const uint64_t ys = 1 + (t.n - 1) * sy;
    const uint64_t matrixElements = uint64_t(t.m) * t.n;
    return t.n < 128 && t.batchCount >= 16 && t.beta == 0 && sy <= 16 && !(sy & (sy - 1)) && xs <= 4096 && ys <= 4096 &&
           t.stridex >= int64_t(xs) && t.stridey >= int64_t(ys) && t.strideA >= static_cast<int64_t>(matrixElements) &&
           uint64_t(t.strideA) - matrixElements <= 0x3fffffff && uint64_t(t.stridex) - xs <= 0x3fffffff &&
           uint64_t(t.stridey) - ys <= 0x3fffffff;
}

bool IsNarrowPanel(const GemvStridedBatchedTilingData& t, int64_t sx, int64_t sy, bool blocked)
{
    const bool direct = t.batchCount <= 4 && t.n >= 64 && sx <= 0x3fffffff && sy <= 0x3fffffff;
    const bool window = t.m <= 7 && t.n >= 64 && sy >= 2 && sy <= 32 && sx <= 128;
    return t.trans && t.m >= 2 && t.m <= 64 && t.n >= 2 && t.lda == t.m && t.alpha != 0 && t.alpha > -64 &&
           t.alpha < 64 && (direct || blocked || window || t.n >= 128);
}

struct GemvPanelLaunch {
    uint8_t* a;
    uint8_t* x;
    uint8_t* y;
    uint8_t* workspace;
    const GemvStridedBatchedTilingData& t;
    uint32_t numBlocks;
    void* stream;

    void LaunchTail() const
    {
        switch (t.dtype) {
            case 0:
                gemv_sb_tail_hsh<<<numBlocks, nullptr, stream>>>(a, x, y, t);
                break;
            case 2:
                gemv_sb_tail_hss<<<numBlocks, nullptr, stream>>>(a, x, y, t);
                break;
            case 3:
                gemv_sb_tail_tst<<<numBlocks, nullptr, stream>>>(a, x, y, t);
                break;
            default:
                break;
        }
    }

    // Each callable names a registered kernel at compile time. The type order
    // matches the five public GEMV interfaces encoded in the host tiling.
    template <class Hsh, class Single, class Hss, class Tst, class Tss>
    void LaunchTyped(Hsh hsh, Single single, Hss hss, Tst tst, Tss tss) const
    {
        switch (t.dtype) {
            case 0:
                hsh();
                break;
            case 1:
                single();
                break;
            case 2:
                hss();
                break;
            case 3:
                tst();
                break;
            case 4:
                tss();
                break;
            default:
                break;
        }
    }

    void LaunchNarrow() const
    {
        LaunchTyped(
            [this] { gemv_sb_narrow_hsh<<<numBlocks, nullptr, stream>>>(a, x, y, t); },
            [this] { gemv_sb_narrow_s<<<numBlocks, nullptr, stream>>>(a, x, y, t); },
            [this] { gemv_sb_narrow_hss<<<numBlocks, nullptr, stream>>>(a, x, y, t); },
            [this] { gemv_sb_narrow_tst<<<numBlocks, nullptr, stream>>>(a, x, y, t); },
            [this] { gemv_sb_narrow_tss<<<numBlocks, nullptr, stream>>>(a, x, y, t); });
    }

    void LaunchSparse() const
    {
        LaunchTyped(
            [this] { gemv_sb_sparse_hsh<<<numBlocks, nullptr, stream>>>(a, x, y, t); },
            [this] { gemv_sb_sparse_s<<<numBlocks, nullptr, stream>>>(a, x, y, t); },
            [this] { gemv_sb_sparse_hss<<<numBlocks, nullptr, stream>>>(a, x, y, t); },
            [this] { gemv_sb_sparse_tst<<<numBlocks, nullptr, stream>>>(a, x, y, t); },
            [this] { gemv_sb_sparse_tss<<<numBlocks, nullptr, stream>>>(a, x, y, t); });
    }

    void LaunchRagged() const
    {
        LaunchTyped(
            [this] { gemv_sb_rag_hsh<<<numBlocks, nullptr, stream>>>(a, x, y, t); },
            [this] { gemv_sb_rag_s<<<numBlocks, nullptr, stream>>>(a, x, y, t); },
            [this] { gemv_sb_rag_hss<<<numBlocks, nullptr, stream>>>(a, x, y, t); },
            [this] { gemv_sb_rag_tst<<<numBlocks, nullptr, stream>>>(a, x, y, t); },
            [this] { gemv_sb_rag_tss<<<numBlocks, nullptr, stream>>>(a, x, y, t); });
    }

    void LaunchBundle() const
    {
        LaunchTyped(
            [this] { gemv_sb_bundle_hsh<<<numBlocks, nullptr, stream>>>(a, x, y, t); },
            [this] { gemv_sb_bundle_s<<<numBlocks, nullptr, stream>>>(a, x, y, t); },
            [this] { gemv_sb_bundle_hss<<<numBlocks, nullptr, stream>>>(a, x, y, t); },
            [this] { gemv_sb_bundle_tst<<<numBlocks, nullptr, stream>>>(a, x, y, t); },
            [this] { gemv_sb_bundle_tss<<<numBlocks, nullptr, stream>>>(a, x, y, t); });
    }

    void LaunchMiddle() const
    {
        LaunchTyped(
            [this] { gemv_sb_mid_hsh<<<numBlocks, nullptr, stream>>>(a, x, y, t); },
            [this] { gemv_sb_mid_s<<<numBlocks, nullptr, stream>>>(a, x, y, t); },
            [this] { gemv_sb_mid_hss<<<numBlocks, nullptr, stream>>>(a, x, y, t); },
            [this] { gemv_sb_mid_tst<<<numBlocks, nullptr, stream>>>(a, x, y, t); },
            [this] { gemv_sb_mid_tss<<<numBlocks, nullptr, stream>>>(a, x, y, t); });
    }

    bool LaunchStaged() const
    {
        if (t.panelMode == GemvPanelMode::TallStaged || t.panelMode == GemvPanelMode::NarrowPacked) {
            LaunchPackedCubeStage(numBlocks, stream, a, x, y, workspace, t);
            return true;
        }
        if (t.panelMode == GemvPanelMode::MixedCube) {
            LaunchMixedPanelKernel(numBlocks, stream, a, x, y, workspace, t);
            return true;
        }
        return false;
    }

    bool LaunchTransposeFamily() const
    {
        if (t.vecK || t.cubeWidth || !t.trans) {
            return false;
        }
        const int64_t sx = t.incx < 0 ? -int64_t(t.incx) : t.incx;
        const int64_t sy = t.incy < 0 ? -int64_t(t.incy) : t.incy;
        const bool blocked = FitsBlockedPanel(t, sx, sy);
        if (IsNarrowPanel(t, sx, sy, blocked)) {
            if (blocked && UseBlockedKernel(t, sx, sy)) {
                gemv_sb_blocks<<<numBlocks, nullptr, stream>>>(a, x, y, t);
            } else {
                LaunchNarrow();
            }
        } else if (IsSparsePanel(t, sx)) {
            LaunchSparse();
        } else if (IsRaggedPanel(t, sx)) {
            LaunchRagged();
        } else {
            return false;
        }
        return true;
    }

    aclError LaunchVectorReduction() const
    {
        LaunchPanelKernel(numBlocks, stream, a, x, t.tempPitch ? workspace : y, t, y);
        if (t.panelMode != GemvPanelMode::Default)
            return aclrtGetLastError(ACL_RT_THREAD_LEVEL);
        if (t.tempPitch) {
            const auto err = aclrtGetLastError(ACL_RT_THREAD_LEVEL);
            if (err != ACL_SUCCESS)
                return err;
            const uint32_t blocks = uint64_t(t.slices) * t.batchCount < numBlocks ? t.slices * t.batchCount : numBlocks;
            LaunchReductionKernel(blocks, stream, workspace, y, t);
        }
        return aclrtGetLastError(ACL_RT_THREAD_LEVEL);
    }

    aclError LaunchCubeReduction() const
    {
        auto* input = x;
        if (t.vectorPitch) {
            auto* packed = workspace + t.packOffset;
            LaunchPackKernel(t.usedCoreNum, stream, input, packed, t);
            const auto err = aclrtGetLastError(ACL_RT_THREAD_LEVEL);
            if (err != ACL_SUCCESS)
                return err;
            input = packed;
        }
        if (t.trans && t.dtype != 1 && t.m == 1023 && t.n == 1024 && t.cubeWidth == 112) {
            const auto err =
                gemv_strided_batched_widesquare_do(a, input, t.tempPitch ? workspace : y, t, numBlocks, stream);
            if (err != ACL_SUCCESS)
                return err;
        } else {
            LaunchDenseCube(numBlocks, stream, a, input, t.tempPitch ? workspace : y, t);
        }
        if (t.tempPitch) {
            const auto err = aclrtGetLastError(ACL_RT_THREAD_LEVEL);
            if (err != ACL_SUCCESS)
                return err;
            const uint64_t jobs = uint64_t(((t.trans ? t.n : t.m) + 255U) / 256U) * t.batchCount;
            const uint32_t reducers = jobs < t.usedCoreNum ? static_cast<uint32_t>(jobs) : t.usedCoreNum;
            LaunchReductionKernel(reducers, stream, workspace, y, t);
        }
        return aclrtGetLastError(ACL_RT_THREAD_LEVEL);
    }

    aclError Run() const
    {
        (void)aclrtGetLastError(ACL_RT_THREAD_LEVEL);
        if (LaunchStaged()) {
            return aclrtGetLastError(ACL_RT_THREAD_LEVEL);
        }
        if (IsTailPanel(t)) {
            LaunchTail();
            return aclrtGetLastError(ACL_RT_THREAD_LEVEL);
        }
        if (LaunchTransposeFamily()) {
            return aclrtGetLastError(ACL_RT_THREAD_LEVEL);
        }
        if (t.panelMode == GemvPanelMode::LongStripe) {
            gemv_sb_longstripe<<<numBlocks, nullptr, stream>>>(a, x, y, t);
            return aclrtGetLastError(ACL_RT_THREAD_LEVEL);
        }
        if (t.panelMode == GemvPanelMode::Window) {
            gemv_sb_window<<<numBlocks, nullptr, stream>>>(a, x, y, t);
            return aclrtGetLastError(ACL_RT_THREAD_LEVEL);
        }
        if (t.vecK) {
            return LaunchVectorReduction();
        }
        if (t.cubeWidth) {
            return LaunchCubeReduction();
        }
        if (IsBundlePanel(t)) {
            LaunchBundle();
        } else if (IsMiddlePanel(t)) {
            LaunchMiddle();
        } else {
            LaunchVectorKernel(numBlocks, stream, a, x, y, t);
        }
        return aclrtGetLastError(ACL_RT_THREAD_LEVEL);
    }
};
} // namespace

aclError gemv_strided_batched_kernel_do(
    uint8_t* a, uint8_t* x, uint8_t* y, uint8_t* workspace, const GemvStridedBatchedTilingData& tiling,
    uint32_t numBlocks, void* stream)
{
    return GemvPanelLaunch{a, x, y, workspace, tiling, numBlocks, stream}.Run();
}
