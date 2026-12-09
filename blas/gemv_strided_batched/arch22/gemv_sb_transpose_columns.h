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

template <typename I>
__aicore__ inline void GemvTransposeReduction::GatherConsumeSparsePanelLanes(uint32_t cur, uint32_t count)
{
    using Lane = std::conditional_t<std::is_same_v<I, half>, half, float>;
    constexpr uint32_t bank = 8192;
    constexpr uint32_t banks = 32;
    const uint32_t m = tiling_.m;
    auto raw = bufAIn_.Get<I>();
    auto scalar = bufDot_.Get<I>();
    auto vx = bufX32_.Get<float>();
    auto sums = bufAcc_.Get<float>();
    auto weights = bufScalar_.Get<Lane>();
    PipeBarrier<PIPE_V>();
    auto xval = scalar.template ReinterpretCast<Lane>();
    if constexpr (!std::is_same_v<I, half>) {
        CastToFloat(vx, scalar, count);
        xval = vx;
    }
    BrcbRepeatParams br{1, 8};
    Brcb(weights, xval, (count + 7) / 8, br);
    auto src = raw[cur * bank];
    auto matrix = src.template ReinterpretCast<Lane>();
    if constexpr (std::is_same_v<I, bfloat16_t>) {
        matrix = bufA32_.Get<float>();
        CastToFloat(matrix, src, count * m);
    }
    PipeBarrier<PIPE_V>();
    constexpr uint32_t block = 32 / sizeof(Lane);
    BinaryRepeatParams op{1, 1, 0, uint8_t(m / 8), uint8_t(m / block), 1};
    for (uint32_t col = 0; col < count; col += banks) {
        const uint32_t reps = count - col < banks ? count - col : banks;
        for (uint32_t row = 0; row < m; row += 64)
            MulAddDst<float, Lane>(
                sums[row], matrix[col * m + row], weights[col * block], m - row < 64 ? m - row : 64, reps, op);
        PipeBarrier<PIPE_V>();
    }
}

template <typename I>
__aicore__ inline void GemvTransposeReduction::ConsumeSparsePanel(
    uint32_t step, uint32_t tiles, uint32_t first, LocalTensor<uint32_t>& idx, const event_t (&ready)[2],
    const event_t (&free)[2], uint32_t it)
{
    using GatherLane = std::conditional_t<sizeof(I) == 2, half, float>;
    const uint32_t m = tiling_.m;
    const uint32_t k = tiling_.n;
    auto staged = bufXIn_.Get<I>();
    auto scalar = bufDot_.Get<I>();
    const uint32_t cur = (it - 1) % 2;
    const uint32_t tile = (first + it - 1) % tiles;
    const uint32_t off = tile * step;
    const uint32_t count = k - off < step ? k - off : step;
    WaitFlag<HardEvent::MTE2_V>(ready[cur]);
    Gather(
        scalar.template ReinterpretCast<GatherLane>(),
        staged[cur * step * (32 / sizeof(I))].template ReinterpretCast<GatherLane>(),
        idx[count == step ? 0 : step], 0, count);
    GatherConsumeSparsePanelLanes<I>(cur, count);
    if (it + 1 < tiles)
        SetFlag<HardEvent::V_MTE2>(free[cur]);
}

template <typename I>
__aicore__ inline void GemvTransposeReduction::BuildSparsePanelsOffsets(
    GlobalTensor<I>& a, GlobalTensor<I>& x, int64_t base, int64_t sx, uint32_t step, uint32_t tiles,
    uint32_t stride, uint32_t first)
{
    constexpr uint32_t bank = 8192;
    constexpr uint32_t banks = 32;
    const uint32_t m = tiling_.m;
    const uint32_t k = tiling_.n;
    auto raw = bufAIn_.Get<I>();
    auto staged = bufXIn_.Get<I>();
    auto sums = bufAcc_.Get<float>();
    auto index = bufRedWork_.Get<int32_t>();
    auto idx = index.template ReinterpretCast<uint32_t>();
    const bool reverse = tiling_.incx < 0;
    const uint32_t tail = k - (tiles - 1) * step;
    ArithProgression(index, reverse ? int32_t((step - 1) * 32) : 0, reverse ? -32 : 32, step);
    ArithProgression(index[step], reverse ? int32_t((tail - 1) * 32) : 0, reverse ? -32 : 32, tail);
    Duplicate(sums, 0.0f, banks * m);
    PipeBarrier<PIPE_V>();
    const event_t ready[2] = {
        static_cast<event_t>(pipe_->AllocEventID<HardEvent::MTE2_V>()),
        static_cast<event_t>(pipe_->AllocEventID<HardEvent::MTE2_V>())};
    const event_t free[2] = {
        static_cast<event_t>(pipe_->AllocEventID<HardEvent::V_MTE2>()),
        static_cast<event_t>(pipe_->AllocEventID<HardEvent::V_MTE2>())};
    DataCopyPadExtParams<I> pad{false, 0, 0, static_cast<I>(0)};
    for (uint32_t it = 0; it <= tiles; ++it) {
        if (it < tiles) {
            const uint32_t tile = (first + it) % tiles;
            const uint32_t off = tile * step;
            const uint32_t count = k - off < step ? k - off : step;
            const uint32_t slot = it % 2;
            if (it >= 2)
                WaitFlag<HardEvent::V_MTE2>(free[slot]);
            DataCopyExtParams ca{1, uint32_t(count * m * sizeof(I)), 0, 0, 0};
            DataCopyExtParams cx{uint16_t(count), sizeof(I), uint32_t((stride - 1) * sizeof(I)), 0, 0};
            const int64_t low = sx + int64_t(off + (reverse ? count - 1 : 0)) * tiling_.incx;
            DataCopyPad(raw[slot * bank], a[base + int64_t(off) * m], ca, pad);
            DataCopyPad(staged[slot * step * (32 / sizeof(I))], x[low], cx, pad);
            SetFlag<HardEvent::MTE2_V>(ready[slot]);
        }
        if (it == 0)
            continue;
        ConsumeSparsePanel<I>(step, tiles, first, idx, ready, free, it);
    }
    for (uint32_t lane = 0; lane < 2; ++lane) {
        pipe_->ReleaseEventID<HardEvent::MTE2_V>(ready[lane]);
        pipe_->ReleaseEventID<HardEvent::V_MTE2>(free[lane]);
    }
}

template <typename I, typename O>
__aicore__ inline void GemvTransposeReduction::SparsePanels(
    GlobalTensor<I>& a, GlobalTensor<I>& x, GlobalTensor<O>& y, int64_t base, int64_t sx, int64_t sy)
{
    constexpr uint32_t bank = 8192;
    constexpr uint32_t banks = 32;
    const uint32_t m = tiling_.m;
    const uint32_t k = tiling_.n;
    const uint32_t step = bank / m / banks * banks;
    const uint32_t tiles = (k + step - 1) / step;
    const uint32_t stride = tiling_.incx < 0 ? -tiling_.incx : tiling_.incx;
    const uint32_t first = GetBlockIdx() % tiles;
    auto sums = bufAcc_.Get<float>();
    BuildSparsePanelsOffsets<I>(a, x, base, sx, step, tiles, stride, first);
    for (uint32_t r = banks / 2; r; r /= 2) {
        Add(sums, sums, sums[r * m], r * m);
        PipeBarrier<PIPE_V>();
    }
    auto result = sums;
    auto out = bufYIn_.Get<O>();
    if (tiling_.beta != 0) {
        result = bufWork_.Get<float>();
        InitYAcc<I, O>(y, sy, 0, m, result);
        Axpy(result, sums, tiling_.alpha, m);
    } else if (tiling_.alpha != 1)
        Muls(sums, sums, tiling_.alpha, m);
    PipeBarrier<PIPE_V>();
    CastFromFloat(out, result, m);
    StoreStridedVec(y, sy, tiling_.incy, 0, m, out);
}

template <typename I>
__aicore__ inline void GemvTransposeReduction::GatherAccumulateStripBanksLanes(
    GlobalTensor<I>& a, int64_t base, uint32_t step, DataCopyPadExtParams<I>& pad, DataCopyExtParams& cp)
{
    constexpr uint32_t banks = 16;
    constexpr uint32_t words = 8192;
    const uint32_t m = tiling_.m;
    const uint32_t k = tiling_.n;
    auto raw = bufAIn_.Get<I>();
    auto xin = bufXIn_.Get<I>();
    auto xv = bufX32_.Get<float>();
    auto sums = bufAcc_.Get<float>();
    uint32_t slot = 0;
    for (uint32_t off = 0; off < k; off += step) {
        const uint32_t count = k - off < step ? k - off : step;
        using Lane = std::conditional_t<std::is_same_v<I, half>, half, float>;
        auto weights = bufScalar_.Get<Lane>();
        BrcbRepeatParams broadcast{1, 8};
        if constexpr (std::is_same_v<I, half>) {
            Brcb(weights, xin[off], (count + 7) / 8, broadcast);
        } else {
            Brcb(weights, xv[off], (count + 7) / 8, broadcast);
        }
        PipeBarrier<PIPE_V>();
        gemv_sb::WaitPipe<HardEvent::MTE2_V>(*pipe_);
        if (off + count < k) {
            const uint32_t next = k - off - count < step ? k - off - count : step;
            cp.blockLen = next * m * sizeof(I);
            DataCopyPad(raw[(1 - slot) * words], a[base + int64_t(off + count) * m], cp, pad);
        }
        auto cur = raw[slot * words];
        auto matrix = cur.template ReinterpretCast<Lane>();
        if constexpr (std::is_same_v<I, bfloat16_t>) {
            matrix = bufA32_.Get<float>();
            CastToFloat(matrix, cur, m * count);
        }
        const uint8_t lanes = 32 / sizeof(Lane);
        BinaryRepeatParams rep{1, 1, 0, uint8_t(m / 8), uint8_t(m / lanes), 1};
        for (uint32_t col = 0; col < count; col += banks) {
            const uint8_t reps = count - col < banks ? count - col : banks;
            for (uint32_t row = 0; row < m; row += 64) {
                MulAddDst<float, Lane>(
                    sums[row], matrix[col * m + row], weights[col * lanes], m - row < 64 ? m - row : 64, reps, rep);
            }
            PipeBarrier<PIPE_V>();
        }
        gemv_sb::WaitPipe<HardEvent::V_MTE2>(*pipe_);
        slot = 1 - slot;
    }
}

template <typename I>
__aicore__ inline void GemvTransposeReduction::AccumulateStripBanks(GlobalTensor<I>& a, int64_t base, uint32_t step)
{
    constexpr uint32_t banks = 16;
    const uint32_t m = tiling_.m;
    const uint32_t k = tiling_.n;
    auto raw = bufAIn_.Get<I>();
    auto xin = bufXIn_.Get<I>();
    auto xv = bufX32_.Get<float>();
    auto sums = bufAcc_.Get<float>();
    if constexpr (!std::is_same_v<I, half>) {
        CastToFloat(xv, xin, k);
    }
    Duplicate(sums, 0.0f, banks * m);
    PipeBarrier<PIPE_V>();
    DataCopyPadExtParams<I> pad{false, 0, 0, static_cast<I>(0)};
    DataCopyExtParams cp{1, uint32_t((k < step ? k : step) * m * sizeof(I)), 0, 0, 0};
    DataCopyPad(raw, a[base], cp, pad);
    GatherAccumulateStripBanksLanes<I>(a, base, step, pad, cp);
}

template <typename I, typename O>
__aicore__ inline void GemvTransposeReduction::StripBank(
    GlobalTensor<I>& a, GlobalTensor<I>& x, GlobalTensor<O>& y, int64_t base, int64_t sx, int64_t sy)
{
    constexpr uint32_t banks = 16;
    constexpr uint32_t words = 8192;
    const uint32_t m = tiling_.m;
    const uint32_t k = tiling_.n;
    const uint32_t step = (words / m < 128 ? words / m : 128) / banks * banks;
    auto xin = bufXIn_.Get<I>();
    auto sums = bufAcc_.Get<float>();
    auto accum = bufWork_.Get<float>();
    auto output = bufYIn_.Get<O>();
    LoadStridedVec(x, sx, tiling_.incx, 0, k, xin);
    AccumulateStripBanks<I>(a, base, step);
    for (uint32_t stride = banks / 2; stride; stride /= 2) {
        Add(sums, sums, sums[stride * m], stride * m);
        PipeBarrier<PIPE_V>();
    }
    if (tiling_.beta != 0) {
        InitYAcc<I, O>(y, sy, 0, m, accum);
        Axpy(accum, sums, tiling_.alpha, m);
    } else if (tiling_.alpha != 1)
        Muls(accum, sums, tiling_.alpha, m);
    else
        accum = sums;
    PipeBarrier<PIPE_V>();
    CastFromFloat(output, accum, m);
    StoreStridedVec(y, sy, tiling_.incy, 0, m, output);
}

template <typename I, typename O>
__aicore__ inline void GemvTransposeReduction::NativeColumns(
    GlobalTensor<I>& a, GlobalTensor<I>& x, GlobalTensor<O>& y, int64_t base, int64_t sx, int64_t sy)
{
    AccumulateBand<false>(a, x, base, sx);
    WriteBand<I, O, false, false>(y, sy, tiling_.m);
}

template <typename I>
__aicore__ inline void GemvTransposeReduction::BuildPhaseColumnOffsets(
    GlobalTensor<I>& a, int64_t base, uint32_t bank, uint32_t span)
{
    const uint32_t m = tiling_.m;
    const uint32_t k = tiling_.n;
    auto raw = bufAIn_.Get<I>();
    auto rx = bufXIn_.Get<I>();
    auto vx = bufX32_.Get<float>();
    auto sums = bufAcc_.Get<float>();
    auto temp = bufWork_.Get<float>();
    auto idx = bufRedWork_.Get<int32_t>();
    CastToFloat(vx, rx, k);
    Duplicate(sums, 0.0f, 4 * span);
    PipeBarrier<PIPE_V>();
    gemv_sb::WaitPipe<HardEvent::V_S>(*pipe_);
    uint32_t slot = 0;
    DataCopyPadExtParams<I> pad{false, 0, 0, static_cast<I>(0)};
    DataCopyExtParams cp{1, uint32_t(4 * m * sizeof(I)), 0, 0, 0};
    DataCopyPad(raw, a[base], cp, pad);
    for (uint32_t col = 0; col < k; col += 4) {
        const uint32_t cols = k - col < 4 ? k - col : 4;
        auto current = raw[slot * bank];
        gemv_sb::WaitPipe<HardEvent::MTE2_V>(*pipe_);
        if (col + cols < k) {
            const uint32_t next = k - col - cols < 4 ? k - col - cols : 4;
            cp.blockLen = next * m * sizeof(I);
            DataCopyPad(raw[(1 - slot) * bank], a[base + int64_t(col + cols) * m], cp, pad);
        }
        auto matrix = current.template ReinterpretCast<float>();
        if constexpr (sizeof(I) == 2) {
            matrix = bufA32_.Get<float>();
            CastToFloat(matrix, current, m * cols);
        }
        for (uint32_t c = 0; c < cols; ++c) {
            const uint32_t offset = c * m;
            const uint32_t shift = offset % 8;
            Axpy(sums[c * span], matrix[offset - shift], vx.GetValue(col + c), m + shift);
        }
        PipeBarrier<PIPE_V>();
        gemv_sb::WaitPipe<HardEvent::V_MTE2>(*pipe_);
        slot = 1 - slot;
    }
    ArithProgression(idx, 0, 4, m);
    PipeBarrier<PIPE_V>();
    for (uint32_t c = 1; c < 4; ++c) {
        Gather(temp, sums[c * span], idx.template ReinterpretCast<uint32_t>(), (c * m % 8) * 4, m);
        PipeBarrier<PIPE_V>();
        Add(sums, sums, temp, m);
        PipeBarrier<PIPE_V>();
    }
}

template <typename I, typename O>
__aicore__ inline void GemvTransposeReduction::PhaseColumn(
    GlobalTensor<I>& a, GlobalTensor<I>& x, GlobalTensor<O>& y, int64_t base, int64_t sx, int64_t sy)
{
    const uint32_t m = tiling_.m;
    const uint32_t k = tiling_.n;
    const uint32_t bank = (4 * m + 31) / 32 * 32;
    const uint32_t span = (m + 14) / 8 * 8;
    auto rx = bufXIn_.Get<I>();
    auto sums = bufAcc_.Get<float>();
    auto temp = bufWork_.Get<float>();
    auto out = bufYIn_.Get<O>();
    LoadStridedVec(x, sx, tiling_.incx, 0, k, rx);
    BuildPhaseColumnOffsets<I>(a, base, bank, span);
    auto result = sums;
    if (tiling_.beta != 0) {
        InitYAcc<I, O>(y, sy, 0, m, temp);
        Axpy(temp, sums, tiling_.alpha, m);
        result = temp;
    } else if (tiling_.alpha != 1)
        Muls(sums, sums, tiling_.alpha, m);
    PipeBarrier<PIPE_V>();
    CastFromFloat(out, result, m);
    StoreStridedVec(y, sy, tiling_.incy, 0, m, out);
}

template <typename I>
__aicore__ inline void GemvTransposeReduction::AccumulateAccumulateLongSmallProductsProducts(
    GlobalTensor<I>& a, int64_t base, uint32_t width, uint32_t pitch, uint32_t step)
{
    const uint32_t k = tiling_.n;
    auto raw = bufAIn_.Get<I>();
    auto sums = bufAcc_.Get<float>();
    auto weights = bufX32_.Get<float>();
    Duplicate(sums, 0.0f, 4 * 2048);
    PipeBarrier<PIPE_V>();
    gemv_sb::WaitPipe<HardEvent::V_S>(*pipe_);
    uint32_t slot = 0;
    CopyPaddedMatrixPanel(raw, a, base + firstOutput_, width, k < step ? k : step, pitch);
    for (uint32_t off = 0; off < k; off += step) {
        const uint32_t cols = k - off < step ? k - off : step;
        auto current = raw[slot * 8192];
        gemv_sb::WaitPipe<HardEvent::MTE2_V>(*pipe_);
        if (off + cols < k) {
            const uint32_t next = k - off - cols < step ? k - off - cols : step;
            gemv_sb::WaitPipe<HardEvent::V_MTE2>(*pipe_);
            CopyPaddedMatrixPanel(
                raw[(1 - slot) * 8192], a, base + firstOutput_ + int64_t(off + cols) * tiling_.lda, width, next,
                pitch);
        }
        auto matrix = current.template ReinterpretCast<float>();
        if constexpr (sizeof(I) == 2) {
            matrix = bufA32_.Get<float>();
            CastToFloat(matrix, current, cols * pitch);
        }
        for (uint32_t c = 0; c < cols; ++c) {
            const uint32_t lane = (off + c) % 4;
            Axpy(sums[lane * 2048], matrix[c * pitch], weights.GetValue(off + c), width);
            if (lane == 3)
                PipeBarrier<PIPE_V>();
        }
        PipeBarrier<PIPE_V>();
        gemv_sb::WaitPipe<HardEvent::V_MTE2>(*pipe_);
        slot = 1 - slot;
    }
    Add(sums, sums, sums[2048], width);
    Add(sums[4096], sums[4096], sums[6144], width);
    PipeBarrier<PIPE_V>();
    Add(sums, sums, sums[4096], width);
    PipeBarrier<PIPE_V>();
}

template <typename I, typename O>
__aicore__ inline void GemvTransposeReduction::AccumulateLongSmallProducts(
    GlobalTensor<I>& a, GlobalTensor<O>& y, int64_t base, int64_t sy, uint32_t width, uint32_t pitch, uint32_t step,
    LocalTensor<float>& result)
{
    auto sums = bufAcc_.Get<float>();
    AccumulateAccumulateLongSmallProductsProducts<I>(a, base, width, pitch, step);
    if (tiling_.beta != 0) {
        InitYAcc<I, O>(y, sy, firstOutput_, width, result);
        Axpy(result, sums, tiling_.alpha, width);
    } else if (tiling_.alpha != 1) {
        Muls(result, sums, tiling_.alpha, width);
    } else
        result = sums;
    PipeBarrier<PIPE_V>();
}

template <typename I, typename O>
__aicore__ inline void GemvTransposeReduction::LongSmall(
    GlobalTensor<I>& a, GlobalTensor<I>& x, GlobalTensor<O>& y, int64_t base, int64_t sx, int64_t sy)
{
    const uint32_t width = endOutput_ - firstOutput_;
    const uint32_t k = tiling_.n;
    constexpr uint32_t align = 32 / sizeof(I);
    const uint32_t pitch = (width + align - 1) / align * align;
    const uint32_t step = 8192 / pitch < 32 ? 8192 / pitch : 32;
    auto weights = bufX32_.Get<float>();
    auto input = bufXIn_.Get<I>();
    auto result = bufWork_.Get<float>();
    auto out = bufYIn_.Get<O>();
    LoadStridedVec(x, sx, tiling_.incx, 0, k, input);
    CastToFloat(weights, input, k);
    AccumulateLongSmallProducts<I, O>(a, y, base, sy, width, pitch, step, result);
    CastFromFloat(out, result, width);
    StoreStridedVec(y, sy, tiling_.incy, firstOutput_, width, out);
}

template <typename I>
__aicore__ inline void GemvTransposeReduction::ReduceLongColumns(
    GlobalTensor<I>& a, int64_t base, uint32_t width, uint32_t pitch, uint32_t bank, uint32_t span, uint32_t step)
{
    const uint32_t k = tiling_.n;
    auto raw = bufAIn_.Get<I>();
    auto sums = bufAcc_.Get<float>();
    auto weights = bufX32_.Get<float>();
    auto input = bufXIn_.Get<I>();
    if constexpr (!std::is_same_v<I, half>)
        CastToFloat(weights, input, k);
    Duplicate(sums, 0.0f, 4 * span);
    PipeBarrier<PIPE_V>();
    gemv_sb::WaitPipe<HardEvent::V_S>(*pipe_);
    uint32_t slot = 0;
    CopyPaddedMatrixPanel(raw, a, base + firstOutput_, width, k < step ? k : step, pitch);
    for (uint32_t off = 0; off < k; off += step) {
        const uint32_t cols = k - off < step ? k - off : step;
        auto current = raw[slot * bank];
        gemv_sb::WaitPipe<HardEvent::MTE2_V>(*pipe_);
        if (off + cols < k) {
            const uint32_t next = k - off - cols < step ? k - off - cols : step;
            gemv_sb::WaitPipe<HardEvent::V_MTE2>(*pipe_);
            CopyPaddedMatrixPanel(
                raw[(1 - slot) * bank], a, base + firstOutput_ + int64_t(off + cols) * tiling_.lda, width, next,
                pitch);
        }
        auto matrix = current.template ReinterpretCast<float>();
        if constexpr (std::is_same_v<I, bfloat16_t>) {
            matrix = bufA32_.Get<float>();
            CastToFloat(matrix, current, cols * pitch);
        }
        for (uint32_t c = 0; c < cols; ++c) {
            const uint32_t lane = (off + c) % 4;
            if constexpr (std::is_same_v<I, half>) {
                Axpy<float, half>(sums[lane * span], current[c * pitch], input.GetValue(off + c), width);
            } else
                Axpy(sums[lane * span], matrix[c * pitch], weights.GetValue(off + c), width);
            if (lane == 3)
                PipeBarrier<PIPE_V>();
        }
        PipeBarrier<PIPE_V>();
        gemv_sb::WaitPipe<HardEvent::V_MTE2>(*pipe_);
        slot = 1 - slot;
    }
    Add(sums, sums, sums[span], width);
    Add(sums[2 * span], sums[2 * span], sums[3 * span], width);
    PipeBarrier<PIPE_V>();
    Add(sums, sums, sums[2 * span], width);
    PipeBarrier<PIPE_V>();
}

template <typename I, typename O>
__aicore__ inline void GemvTransposeReduction::LongColumn(
    GlobalTensor<I>& a, GlobalTensor<I>& x, GlobalTensor<O>& y, int64_t base, int64_t sx, int64_t sy)
{
    const uint32_t width = endOutput_ - firstOutput_;
    const uint32_t k = tiling_.n;
    constexpr uint32_t align = 32 / sizeof(I);
    const uint32_t pitch = (width + align - 1) / align * align;
    const uint32_t bank = (tiling_.vectorPitch & 8U) ? 12288 : 8192;
    const uint32_t span = (tiling_.outputsPerSlice + 15) / 16 * 16;
    const uint32_t step = bank / pitch < 64 ? bank / pitch : 64;
    if (tiling_.vectorPitch & 16U)
        a.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    auto sums = bufAcc_.Get<float>();
    auto input = bufXIn_.Get<I>();
    auto result = sums[span];
    auto out = bufYIn_.Get<O>();
    LoadStridedVec(x, sx, tiling_.incx, 0, k, input);
    ReduceLongColumns<I>(a, base, width, pitch, bank, span, step);
    if (tiling_.beta != 0) {
        InitYAcc<I, O>(y, sy, firstOutput_, width, result);
        Axpy(result, sums, tiling_.alpha, width);
    } else if (tiling_.alpha != 1) {
        Muls(result, sums, tiling_.alpha, width);
    } else
        result = sums;
    PipeBarrier<PIPE_V>();
    CastFromFloat(out, result, width);
    StoreStridedVec(y, sy, tiling_.incy, firstOutput_, width, out);
}

} // namespace gemv_sb::device
