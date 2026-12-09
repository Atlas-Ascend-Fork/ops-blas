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

__aicore__ inline void GemvTransposeReduction::InitCompactBatchBuffers(
    const GemvStridedBatchedTilingData& t, uint32_t k, uint32_t n, int64_t sx, int64_t xs)
{
    const uint32_t elem = t.dtype == 1 ? 4 : 2;
    const uint32_t lanes = 32 / elem;
    compactGroup_ = 2;
    while (compactGroup_ < 8 && compactGroup_ * 2 * k * n <= 4096)
        compactGroup_ *= 2;
    const uint32_t mp = (t.m * t.n + lanes - 1) / lanes * lanes;
    compactXp_ = sx <= 4 ? (uint32_t(xs) + lanes - 1) / lanes * lanes : t.m * lanes;
    compactK_ = k;
    compactN_ = n;
    compactBatch_ = true;
    const uint32_t len = compactGroup_ * k * n;
    pipe_->InitBuffer(bufAIn_, compactGroup_ * mp * elem);
    pipe_->InitBuffer(bufXIn_, compactGroup_ * compactXp_ * elem);
    pipe_->InitBuffer(bufA32_, len * 4);
    pipe_->InitBuffer(bufX32_, len * 4);
    pipe_->InitBuffer(bufScalar_, len * 4);
    pipe_->InitBuffer(compactXIndex_, len * 4);
    pipe_->InitBuffer(compactInputLane_, len * elem);
    pipe_->InitBuffer(bufWork_, len * 4);
    pipe_->InitBuffer(bufDot_, compactGroup_ * n * 4);
    pipe_->InitBuffer(bufAcc_, compactGroup_ * n * 4);
    pipe_->InitBuffer(bufYIn_, compactGroup_ * n * 4);
    pipe_->InitBuffer(bufRedWork_, 256 * sizeof(int32_t));
    if (t.incy != 1)
        pipe_->InitBuffer(bufWin_, GEMV_SB_ARCH22_WIN_MAX * sizeof(float));
}

__aicore__ inline bool GemvTransposeReduction::InitCompactBatch(const GemvStridedBatchedTilingData& t)
{
    if (!t.trans || t.batchCount < 16 || !gemv_sb::Within(t.m, 2, 64) || !gemv_sb::Within(t.n, 2, 128) ||
        t.lda != t.m || int64_t(t.strideA) < int64_t(t.m) * t.n || t.alpha == 0 || t.alpha < -64 || t.alpha > 64)
        return false;
    uint32_t k = 8;
    while (k < t.m)
        k *= 2;
    const uint32_t n = (t.n + 15) / 16 * 16;
    if (k * n > 4096)
        return false;
    const int64_t sx = gemv_sb::IncrementMagnitude(t.incx);
    const int64_t sy = gemv_sb::IncrementMagnitude(t.incy);
    const int64_t xs = 1 + int64_t(t.m - 1) * sx;
    const int64_t ys = 1 + int64_t(t.n - 1) * sy;
    if (t.stridex < xs || t.stridey < ys || (t.strideA - uint64_t(t.m) * t.n) > 0x3fffffff ||
        (uint64_t(t.stridex) - xs) > 0x3fffffff || (uint64_t(t.stridey) - ys) > 0x3fffffff || sx > 0x3fffffff)
        return false;
    InitCompactBatchBuffers(t, k, n, sx, xs);
    return true;
}

template <class I, class O>
__aicore__ inline void GemvTransposeReduction::AccumulateStoreCompactBatchOutputProducts(
    GlobalTensor<O>& y, uint64_t first, uint32_t num, int64_t yn)
{
    const auto& t = tiling_;
    const uint32_t n = t.n;
    auto sums = bufDot_.Get<float>();
    auto out = bufYIn_.Get<O>();
    auto acc = bufAcc_.Get<float>();
    if (t.beta != 0) {
        if (t.incy == 1) {
            constexpr uint32_t oa = 32 / sizeof(O);
            DataCopyExtParams cy{
                uint16_t(num), uint32_t(n * sizeof(O)), uint32_t((t.stridey - n) * sizeof(O)),
                uint32_t((compactN_ - (n + oa - 1) / oa * oa) / oa), 0};
            DataCopyPadExtParams<O> po{false, 0, 0, static_cast<O>(0)};
            DataCopyPad(out, y[first * t.stridey], cy, po);
            gemv_sb::WaitPipe<HardEvent::MTE2_V>(*pipe_);
            CastToFloat(acc, out, num * compactN_);
            if (t.beta != 1) {
                Muls(acc, acc, t.beta, num * compactN_);
                PipeBarrier<PIPE_V>();
            }
        } else
            for (uint32_t b = 0; b < num; ++b) {
                auto target = acc[b * compactN_];
                InitYAcc<I, O>(y, (first + b) * t.stridey + yn, 0, n, target);
                gemv_sb::WaitPipe<HardEvent::V_MTE2>(*pipe_);
            }
        Axpy(acc, sums, t.alpha, num * compactN_);
        PipeBarrier<PIPE_V>();
        CastFromFloat(out, acc, num * compactN_);
    } else {
        if (t.alpha != 1) {
            Muls(sums, sums, t.alpha, num * compactN_);
            PipeBarrier<PIPE_V>();
        }
        CastFromFloat(out, sums, num * compactN_);
    }
}

template <class I, class O>
__aicore__ inline void GemvTransposeReduction::StoreCompactBatchOutput(
    GlobalTensor<O>& y, uint64_t first, uint32_t num, int64_t yn)
{
    const auto& t = tiling_;
    const uint32_t n = t.n;
    auto out = bufYIn_.Get<O>();
    AccumulateStoreCompactBatchOutputProducts<I, O>(y, first, num, yn);
    if (t.incy == 1) {
        const uint32_t oa = 32 / sizeof(O);
        DataCopyExtParams cp{
            uint16_t(num), uint32_t(n * sizeof(O)), uint32_t((compactN_ - (n + oa - 1) / oa * oa) / oa),
            uint32_t((t.stridey - n) * sizeof(O)), 0};
        gemv_sb::WaitPipe<HardEvent::V_MTE3>(*pipe_);
        DataCopyPad(y[first * t.stridey], out, cp);
        gemv_sb::WaitPipe<HardEvent::MTE3_V>(*pipe_);
    } else
        for (uint32_t b = 0; b < num; ++b) {
            auto value = out[b * compactN_];
            StoreStridedVec(y, (first + b) * t.stridey + yn, t.incy, 0, n, value);
        }
}

template <class I>
__aicore__ inline void GemvTransposeReduction::BuildCompactBatchOffsets(
    uint32_t q, uint32_t batchPitch, uint32_t group, uint32_t mp, uint32_t step)
{
    const auto& t = tiling_;
    const uint32_t m = t.m;
    const uint32_t n = t.n;
    auto ai = bufScalar_.Get<int32_t>();
    auto xi = compactXIndex_.Get<int32_t>();
    auto ix = bufWork_.Get<int32_t>();
    auto cols = bufA32_.Get<int32_t>();
    auto floats = bufX32_.Get<float>();
    int32_t shift = 0;
    while ((1U << shift) < q)
        ++shift;
    Duplicate(ai, int32_t(0), batchPitch);
    Duplicate(xi, int32_t(0), batchPitch);
    CreateVecIndex(ix, 0, n * q);
    PipeBarrier<PIPE_V>();
    ShiftRight(cols, ix, shift, n * q);
    PipeBarrier<PIPE_V>();
    Muls(ai, cols, int32_t(m), n * q);
    Muls(xi, cols, int32_t(q), n * q);
    PipeBarrier<PIPE_V>();
    Sub(xi, ix, xi, n * q);
    PipeBarrier<PIPE_V>();
    Cast(floats, xi, RoundMode::CAST_NONE, n * q);
    PipeBarrier<PIPE_V>();
    Mins(floats, floats, float(int32_t(m) - 1), n * q);
    PipeBarrier<PIPE_V>();
    Cast(xi, floats, RoundMode::CAST_RINT, n * q);
    PipeBarrier<PIPE_V>();
    Add(ai, ai, xi, n * q);
    PipeBarrier<PIPE_V>();
    Muls(ai, ai, int32_t(sizeof(I)), n * q);
    const int32_t byteStep = step <= 4 ? step * sizeof(I) : 32;
    Muls(xi, xi, t.incx > 0 ? byteStep : -byteStep, n * q);
    PipeBarrier<PIPE_V>();
    if (t.incx < 0)
        Adds(xi, xi, int32_t((m - 1) * byteStep), n * q);
    PipeBarrier<PIPE_V>();
    for (uint32_t b = 1; b < group; b *= 2) {
        Adds(ai[b * batchPitch], ai, int32_t(b * mp * sizeof(I)), b * batchPitch);
        Adds(xi[b * batchPitch], xi, int32_t(b * compactXp_ * sizeof(I)), b * batchPitch);
        PipeBarrier<PIPE_V>();
    }
}

template <class I>
__aicore__ inline void GemvTransposeReduction::ReduceCompactBatchTile(
    uint32_t m, uint32_t q, uint32_t batchPitch, LocalTensor<int32_t>& cols, LocalTensor<I>& typed, uint32_t num)
{
    using Lane = std::conditional_t<sizeof(I) == 2, half, float>;
    auto ai = bufScalar_.Get<int32_t>();
    auto xi = compactXIndex_.Get<int32_t>();
    auto floats = bufX32_.Get<float>();
    auto km = bufA32_.Get<float>();
    auto raw = bufAIn_.Get<I>();
    auto xin = bufXIn_.Get<I>();
    auto gathered = compactInputLane_.Get<Lane>();
    auto sums = bufDot_.Get<float>();
    gemv_sb::WaitPipe<HardEvent::MTE2_V>(*pipe_);
    const uint32_t size = num * batchPitch;
    if constexpr (sizeof(I) == 4) {
        Gather(km, raw.template ReinterpretCast<float>(), ai.template ReinterpretCast<uint32_t>(), 0, size);
        Gather(floats, xin.template ReinterpretCast<float>(), xi.template ReinterpretCast<uint32_t>(), 0, size);
    } else {
        Gather(
            gathered, raw.template ReinterpretCast<Lane>(), ai.template ReinterpretCast<uint32_t>(), 0, size);
        PipeBarrier<PIPE_V>();
        CastToFloat(km, typed, size);
        Gather(
            gathered, xin.template ReinterpretCast<Lane>(), xi.template ReinterpretCast<uint32_t>(), 0, size);
        PipeBarrier<PIPE_V>();
        CastToFloat(floats, typed, size);
    }
    PipeBarrier<PIPE_V>();
    Mul(km, km, floats, size);
    PipeBarrier<PIPE_V>();
    for (uint32_t pos = 0; pos < num * compactN_; pos += 128) {
        const uint32_t cols = num * compactN_ - pos < 128 ? num * compactN_ - pos : 128;
        auto val = km[pos * q];
        if (m > 64) {
            BinaryRepeatParams repeat{1, 1, 1, uint8_t(q / 8), uint8_t(q / 8), uint8_t(q / 8)};
            Add(val, val, val[64], m - 64, cols, repeat);
            PipeBarrier<PIPE_V>();
        }
        WholeReduceSum(sums[pos], val, m < 64 ? m : 64, cols, 1, 1, q / 8);
    }
    PipeBarrier<PIPE_V>();
}

template <class I, class O>
__aicore__ inline void GemvTransposeReduction::CompactBatch(GlobalTensor<I>& a, GlobalTensor<I>& x, GlobalTensor<O>& y)
{
    const auto& t = tiling_;
    const uint32_t m = t.m;
    const uint32_t n = t.n;
    const uint32_t q = compactK_;
    const uint32_t batchPitch = compactN_ * q;
    const uint32_t group = compactGroup_;
    constexpr uint32_t align = 32 / sizeof(I);
    const uint32_t mp = (m * n + align - 1) / align * align;
    const uint32_t step = uint32_t(t.incx > 0 ? t.incx : -int64_t(t.incx));
    const uint32_t xSpan = 1 + (m - 1) * step;
    auto cols = bufA32_.Get<int32_t>();
    auto raw = bufAIn_.Get<I>();
    auto xin = bufXIn_.Get<I>();
    using Lane = std::conditional_t<sizeof(I) == 2, half, float>;
    auto gathered = compactInputLane_.Get<Lane>();
    auto typed = gathered.template ReinterpretCast<I>();
    BuildCompactBatchOffsets<I>(q, batchPitch, group, mp, step);
    for (uint64_t first = uint64_t(GetBlockIdx()) * group; first < t.batchCount;
         first += uint64_t(GetBlockNum()) * group) {
        const uint32_t num = t.batchCount - first < group ? t.batchCount - first : group;
        DataCopyPadExtParams<I> pad{false, 0, 0, static_cast<I>(0)};
        DataCopyExtParams ca{
            uint16_t(num), uint32_t(m * n * sizeof(I)), uint32_t((t.strideA - m * n) * sizeof(I)), 0, 0};
        DataCopyPad(raw, a[first * t.strideA], ca, pad);
        if (step <= 4) {
            DataCopyExtParams cx{
                uint16_t(num), uint32_t(xSpan * sizeof(I)), uint32_t((t.stridex - xSpan) * sizeof(I)), 0, 0};
            DataCopyPad(xin, x[first * t.stridex], cx, pad);
        } else {
            DataCopyExtParams cx{uint16_t(m), sizeof(I), uint32_t((step - 1) * sizeof(I)), 0, 0};
            for (uint32_t b = 0; b < num; ++b)
                DataCopyPad(xin[b * compactXp_], x[(first + b) * t.stridex], cx, pad);
        }
        ReduceCompactBatchTile<I>(m, q, batchPitch, cols, typed, num);
        const int64_t yn = t.incy < 0 ? (int64_t(1) - n) * t.incy : 0;
        StoreCompactBatchOutput<I, O>(y, first, num, yn);
        gemv_sb::WaitPipe<HardEvent::V_MTE2>(*pipe_);
    }
}

template <uint32_t bankElements, class I>
__aicore__ inline void GemvTransposeReduction::PrefetchShortPanel(
    LocalTensor<I> raw, GlobalTensor<I> a, uint32_t bank, uint64_t b, uint32_t first, uint32_t cols)
{
    const uint32_t m = tiling_.m;
    DataCopyExtParams cp{1, cols * m * uint32_t(sizeof(I)), 0, 0, 0};
    DataCopyPadExtParams<I> pad{false, 0, 0, static_cast<I>(0)};
    DataCopyPad(raw[bank * bankElements], a[b * tiling_.strideA + uint64_t(first) * m], cp, pad);
}

template <class O>
__aicore__ inline void GemvTransposeReduction::StoreShortPanel(
    GlobalTensor<O>& y, int64_t sy, uint32_t off, uint32_t cols, LocalTensor<O> values)
{
    const int64_t iy = tiling_.incy;
    if (iy == 1) {
        StoreStridedVec(y, sy, iy, off, cols, values);
        return;
    }
    const uint32_t step = iy < 0 ? -iy : iy;
    if ((uint64_t(step) - 1) * sizeof(O) > 0xffffffffULL) {
        StoreStridedVec(y, sy, iy, off, cols, values);
        return;
    }
    using Lane = std::conditional_t<sizeof(O) == 2, half, float>;
    auto result = values.template ReinterpretCast<Lane>();
    if (iy < 0) {
        auto ind = bufRedWork_.Get<int32_t>();
        // Loading strided x or beta*y reuses this index buffer between stores.
        ArithProgression(ind, int32_t((cols - 1) * sizeof(O)), -int32_t(sizeof(O)), cols);
        PipeBarrier<PIPE_V>();
        auto rev = bufXIn_.Get<Lane>();
        Gather(rev, result, ind.template ReinterpretCast<uint32_t>(), 0, cols);
        PipeBarrier<PIPE_V>();
        result = rev;
    }
    const int64_t first = sy + (int64_t(off) + (iy < 0 ? cols - 1 : 0)) * iy;
    if (step == 1) {
        DataCopyExtParams cp{1, cols * uint32_t(sizeof(O)), 0, 0, 0};
        gemv_sb::WaitPipe<HardEvent::V_MTE3>(*pipe_);
        DataCopyPad(y[first], result.template ReinterpretCast<O>(), cp);
    } else {
        auto expanded = bufWin_.Get<Lane>();
        BrcbRepeatParams br{1, 8};
        Brcb(expanded, result, (cols + 7) / 8, br);
        gemv_sb::WaitPipe<HardEvent::V_MTE3>(*pipe_);
        DataCopyExtParams cp{uint16_t(cols), sizeof(O), 0, uint32_t((step - 1) * sizeof(O)), 0};
        DataCopyPad(y[first], expanded.template ReinterpretCast<O>(), cp);
    }
    gemv_sb::WaitPipe<HardEvent::MTE3_V>(*pipe_);
    gemv_sb::WaitPipe<HardEvent::MTE3_MTE2>(*pipe_);
}

__aicore__ inline void GemvTransposeReduction::BuildRepeatedInputOffsets(
    LocalTensor<int32_t> sequence, LocalTensor<float> work, LocalTensor<int32_t> offsets,
    LocalTensor<int32_t> products, int32_t rows, uint32_t count)
{
    CreateVecIndex(sequence, 0, count);
    PipeBarrier<PIPE_V>();
    Cast(work, sequence, RoundMode::CAST_NONE, count);
    PipeBarrier<PIPE_V>();
    Adds(work, work, 0.125F, count);
    PipeBarrier<PIPE_V>();
    Muls(work, work, 1.0F / static_cast<float>(rows), count);
    PipeBarrier<PIPE_V>();
    Cast(offsets, work, RoundMode::CAST_FLOOR, count);
    PipeBarrier<PIPE_V>();
    Muls(products, offsets, rows, count);
    PipeBarrier<PIPE_V>();
    Sub(offsets, sequence, products, count);
    PipeBarrier<PIPE_V>();
    Muls(offsets, offsets, static_cast<int32_t>(sizeof(float)), count);
}

__aicore__ inline void GemvTransposeReduction::InitCompactRowsBuffers(
    const GemvStridedBatchedTilingData& tiling, uint32_t inputBytes, int64_t xSpan, uint32_t outputBytes,
    int64_t ySpan)
{
    const uint32_t align = inputBytes == sizeof(float) ? 8U : 16U;
    const uint32_t words = tiling.m * tiling.n;
    const uint32_t group = words <= 2048 ? 8U : 1U;
    const uint32_t yPitch = (uint32_t(ySpan) + 63) / 64 * 64;
    pipe_->InitBuffer(bufAIn_, words * group * inputBytes);
    if (inputBytes == 2)
        pipe_->InitBuffer(bufA32_, words * group * sizeof(float));
    pipe_->InitBuffer(bufAcc_, words * group / 2 * sizeof(float));
    pipe_->InitBuffer(bufScalar_, group * tiling.n * 32);
    pipe_->InitBuffer(bufXIn_, group * ((xSpan + align - 1) / align * align) * inputBytes);
    pipe_->InitBuffer(bufX32_, group * tiling.n * sizeof(float));
    pipe_->InitBuffer(bufWork_, group * tiling.n * sizeof(float));
    pipe_->InitBuffer(bufDot_, group * tiling.n * sizeof(int32_t));
    pipe_->InitBuffer(bufWin_, 2 * group * yPitch * outputBytes);
    pipe_->InitBuffer(bufYIn_, group * yPitch * outputBytes);
    pipe_->InitBuffer(bufRedWork_, group * yPitch * sizeof(int32_t));
    pipe_->InitBuffer(bufRed_, (group * tiling.m + tiling.m) * sizeof(float));
}

__aicore__ inline void GemvTransposeReduction::InitBundledColumnsBuffers(
    const GemvStridedBatchedTilingData& tiling, int64_t sx, uint32_t inputBytes)
{
    const uint32_t align = inputBytes == sizeof(float) ? 8U : 16U;
    const uint32_t pitch = (tiling.m + align - 1) / align * align;
    const uint32_t ap = pitch * tiling.n;
    const uint32_t xp = sx <= 16 ? ((1 + (tiling.m - 1) * sx + align - 1) / align * align) : tiling.m * align;
    uint32_t group = 4;
    while (group > 1 && (group * ap * inputBytes > 65536 || group * xp * inputBytes > 32768))
        group /= 2;
    bundleGroup_ = group;
    pipe_->InitBuffer(bufAIn_, group * ap * inputBytes);
    pipe_->InitBuffer(bufXIn_, group * xp * inputBytes);
    if (inputBytes == 2)
        pipe_->InitBuffer(bufA32_, ap * sizeof(float));
    pipe_->InitBuffer(bufX32_, (pitch + 16) * sizeof(float));
    pipe_->InitBuffer(bufRedWork_, pitch * sizeof(int32_t));
    pipe_->InitBuffer(
        bufDot_, ((tiling.n + 1) * 64 > tiling.m ? (tiling.n + 1) * 64 : tiling.m) * sizeof(float));
    pipe_->InitBuffer(bufWork_, 2 * 32 * sizeof(float));
    pipe_->InitBuffer(bufYIn_, 32 * sizeof(float));
    pipe_->InitBuffer(bufWin_, 32 * 32);
    pipe_->InitBuffer(bufScalar_, 32 * sizeof(int32_t));
}

__aicore__ inline void GemvTransposeReduction::InitBfloatWindowBuffers(
    const GemvStridedBatchedTilingData& tiling, int64_t xSpan, int64_t ySpan)
{
    const uint32_t words = tiling.m * tiling.n;
    const uint32_t group = words <= 2048 ? 4 : 1;
    const uint32_t yPitch = (uint32_t(ySpan) + 63) / 64 * 64;
    const uint32_t xPitch = (uint32_t(xSpan) + 15) / 16 * 16;
    pipe_->InitBuffer(bufAIn_, group * words * 2);
    pipe_->InitBuffer(bufA32_, group * words * 4);
    pipe_->InitBuffer(bufXIn_, group * xPitch * 2);
    pipe_->InitBuffer(bufX32_, group * tiling.n * 4);
    pipe_->InitBuffer(bufScalar_, group * tiling.n * 32);
    pipe_->InitBuffer(bufWin_, 2 * group * yPitch * 2);
    pipe_->InitBuffer(bufYIn_, group * yPitch * 2);
    pipe_->InitBuffer(bufRedWork_, group * yPitch * 4);
    pipe_->InitBuffer(bufWork_, group * tiling.n * 4);
    pipe_->InitBuffer(bufRed_, group * tiling.m * 4);
    pipe_->InitBuffer(bufAcc_, 4096 * 4);
}

__aicore__ inline void GemvTransposeReduction::InitMiddleTileBuffers(
    const GemvStridedBatchedTilingData& tiling, uint32_t inputBytes)
{
    constexpr uint32_t bank = 8192;
    pipe_->InitBuffer(bufAIn_, 2 * bank * inputBytes);
    if (inputBytes == 2)
        pipe_->InitBuffer(bufA32_, bank * sizeof(float));
    pipe_->InitBuffer(bufX32_, 544 * sizeof(float));
    pipe_->InitBuffer(bufXIn_, 544 * sizeof(float));
    pipe_->InitBuffer(bufDot_, 4096 * sizeof(float));
    pipe_->InitBuffer(bufRedWork_, 544 * sizeof(int32_t));
    pipe_->InitBuffer(bufAcc_, 256 * sizeof(float));
    pipe_->InitBuffer(bufYIn_, 256 * sizeof(float));
    pipe_->InitBuffer(bufWork_, 256 * sizeof(float));
    if (tiling.incx != 1 || tiling.incy != 1)
        pipe_->InitBuffer(bufWin_, GEMV_SB_ARCH22_WIN_MAX * sizeof(float));
}

} // namespace gemv_sb::device
