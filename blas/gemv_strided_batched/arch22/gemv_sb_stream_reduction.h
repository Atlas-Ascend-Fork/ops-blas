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
__aicore__ inline void GemvTransposeReduction::AccumulateBundledColumns(
    uint32_t ap, uint32_t xp, const BinaryRepeatParams& rep, uint32_t b)
{
    using XLane = std::conditional_t<sizeof(I) == 2, half, float>;
    const uint32_t k = tiling_.m;
    const uint32_t n = tiling_.n;
    auto matrices = bufAIn_.Get<I>();
    auto vectors = bufXIn_.Get<I>();
    auto index = bufRedWork_.Get<int32_t>();
    auto packed = bufX32_.Get<float>();
    auto partial = bufDot_.Get<float>();
    auto sums = bufWork_.Get<float>();
    auto src = vectors[b * xp].template ReinterpretCast<XLane>();
    auto xfp = packed;
    if constexpr (sizeof(I) == 2) {
        auto gathered = bufDot_.Get<XLane>();
        Gather(gathered, src, index.template ReinterpretCast<uint32_t>(), 0, k);
        PipeBarrier<PIPE_V>();
        auto xi = gathered.template ReinterpretCast<I>();
        CastToFloat(xfp, xi, k);
    } else {
        Gather(
            xfp, src.template ReinterpretCast<float>(), index.template ReinterpretCast<uint32_t>(), 0, k);
        PipeBarrier<PIPE_V>();
    }
    auto mat = matrices[b * ap];
    auto mf = mat.template ReinterpretCast<float>();
    if constexpr (sizeof(I) == 2) {
        mf = bufA32_.Get<float>();
        CastToFloat(mf, mat, ap);
    }
    Mul(partial, mf, xfp, 64, n, rep);
    for (uint32_t t = 64; t < k; t += 64) {
        PipeBarrier<PIPE_V>();
        MulAddDst(partial, mf[t], xfp[t], k - t < 64 ? k - t : 64, n, rep);
    }
    PipeBarrier<PIPE_V>();
    WholeReduceSum(sums, partial, 64, n, 1, 1, 8);
    PipeBarrier<PIPE_V>();
    if (tiling_.alpha != 1) {
        Muls(sums, sums, tiling_.alpha, n);
        PipeBarrier<PIPE_V>();
    }
}

template <typename O>
__aicore__ inline void GemvTransposeReduction::StoreBundleOutput(
    GlobalTensor<O>& y, uint32_t dy, DataCopyExtParams& ycp, uint64_t first, uint32_t b)
{
    using YLane = std::conditional_t<sizeof(O) == 2, half, float>;
    const uint32_t n = tiling_.n;
    auto sums = bufWork_.Get<float>();
    auto reverse = bufWork_.Get<float>()[32];
    auto out = bufYIn_.Get<O>();
    auto yIndex = bufScalar_.Get<int32_t>();
    auto wide = bufWin_.Get<YLane>();
    auto val = sums;
    if (tiling_.incy < 0) {
        Gather(reverse, sums, yIndex.template ReinterpretCast<uint32_t>(), 0, n);
        PipeBarrier<PIPE_V>();
        val = reverse;
    }
    auto output = val.template ReinterpretCast<O>();
    if constexpr (sizeof(O) == 2) {
        CastFromFloat(out, val, n);
        output = out;
    }
    if (dy != 1) {
        Brcb(wide, output.template ReinterpretCast<YLane>(), (n + 7) / 8, BrcbRepeatParams{1, 8});
        output = wide.template ReinterpretCast<O>();
    }
    gemv_sb::WaitPipe<HardEvent::V_MTE3>(*pipe_);
    DataCopyPad(y[(first + b) * tiling_.stridey], output, ycp);
    gemv_sb::WaitPipe<HardEvent::MTE3_V>(*pipe_);
}

template <typename I, typename O>
__aicore__ inline void GemvTransposeReduction::Bundle(GlobalTensor<I>& a, GlobalTensor<I>& x, GlobalTensor<O>& y)
{
    const uint32_t k = tiling_.m;
    const uint32_t n = tiling_.n;
    constexpr uint32_t align = 32 / sizeof(I);
    const uint32_t pitch = (k + align - 1) / align * align;
    const uint32_t ap = n * pitch;
    const uint32_t dx = tiling_.incx < 0 ? -tiling_.incx : tiling_.incx;
    const uint32_t dy = tiling_.incy < 0 ? -tiling_.incy : tiling_.incy;
    const bool sparse = dx > 16;
    const uint32_t span = 1 + (k - 1) * dx;
    const uint32_t xp = sparse ? k * align : (span + align - 1) / align * align;
    auto matrices = bufAIn_.Get<I>();
    auto vectors = bufXIn_.Get<I>();
    auto index = bufRedWork_.Get<int32_t>();
    auto yIndex = bufScalar_.Get<int32_t>();
    const int32_t step = (sparse ? 32 : dx * sizeof(I)) * (tiling_.incx < 0 ? -1 : 1);
    ArithProgression(index, step < 0 ? -int32_t(k - 1) * step : 0, step, k);
    if (tiling_.incy < 0)
        ArithProgression(yIndex, int32_t((n - 1) * 4), int32_t(-4), n);
    PipeBarrier<PIPE_V>();
    DataCopyPadExtParams<I> nopad{false, 0, 0, static_cast<I>(0)};
    DataCopyExtParams acp{uint16_t(k == pitch ? 1 : n), uint32_t((k == pitch ? n : 1) * k * sizeof(I)), 0, 0, 0};
    DataCopyExtParams xcp{
        uint16_t(sparse ? k : 1), uint32_t((sparse ? 1 : span) * sizeof(I)),
        uint32_t(sparse ? (dx - 1) * sizeof(I) : 0), 0, 0};
    DataCopyExtParams ycp{
        uint16_t(dy == 1 ? 1 : n), uint32_t((dy == 1 ? n : 1) * sizeof(O)), 0, uint32_t((dy - 1) * sizeof(O)), 0};
    const BinaryRepeatParams rep{1, 1, 1, 8, uint8_t(pitch / 8), 0};
    const uint64_t jobs = tiling_.batchCount;
    const uint32_t cores = GetBlockNum();
    const uint32_t core = GetBlockIdx();
    const uint64_t start = jobs * core / cores;
    const uint64_t end = jobs * (core + 1) / cores;
    for (uint64_t first = start; first < end; first += bundleGroup_) {
        const uint32_t bs = end - first < bundleGroup_ ? end - first : bundleGroup_;
        for (uint32_t b = 0; b < bs; ++b) {
            DataCopyPad(matrices[b * ap], a[(first + b) * tiling_.strideA], acp, nopad);
            DataCopyPad(vectors[b * xp], x[(first + b) * tiling_.stridex], xcp, nopad);
        }
        gemv_sb::WaitPipe<HardEvent::MTE2_V>(*pipe_);
        for (uint32_t b = 0; b < bs; ++b) {
            AccumulateBundledColumns<I>(ap, xp, rep, b);
            StoreBundleOutput<O>(y, dy, ycp, first, b);
        }
        gemv_sb::WaitPipe<HardEvent::V_MTE2>(*pipe_);
    }
}

template <typename I>
__aicore__ inline void GemvTransposeReduction::ReduceMiddleTile(
    GlobalTensor<I>& a, int64_t base, uint32_t pitch, uint32_t tile, const BinaryRepeatParams& repeat,
    DataCopyPadExtParams<I>& pad, uint32_t first, uint32_t width)
{
    constexpr uint32_t bank = 8192;
    const uint32_t m = tiling_.m;
    auto raw = bufAIn_.Get<I>();
    auto weights = bufX32_.Get<float>();
    auto partial = bufDot_.Get<float>();
    auto sums = bufWork_.Get<float>();
    uint32_t slot = 0;
    uint32_t nc = width < tile ? width : tile;
    DataCopyExtParams cp{
        uint16_t(pitch == m ? 1 : nc), uint32_t((pitch == m ? nc : 1) * m * sizeof(I)), 0, 0, 0};
    DataCopyPad(raw, a[base + int64_t(first) * m], cp, pad);
    for (uint32_t pos = 0; pos < width; pos += tile) {
        nc = width - pos < tile ? width - pos : tile;
        gemv_sb::WaitPipe<HardEvent::MTE2_V>(*pipe_);
        if (pos + nc < width) {
            const uint32_t next = width - pos - nc < tile ? width - pos - nc : tile;
            cp.blockCount = pitch == m ? 1 : next;
            cp.blockLen = (pitch == m ? next : 1) * m * sizeof(I);
            gemv_sb::WaitPipe<HardEvent::V_MTE2>(*pipe_);
            DataCopyPad(raw[(1 - slot) * bank], a[base + int64_t(first + pos + nc) * m], cp, pad);
        }
        auto cur = raw[slot * bank];
        auto fp = cur.template ReinterpretCast<float>();
        if constexpr (sizeof(I) == 2) {
            fp = bufA32_.Get<float>();
            CastToFloat(fp, cur, nc * pitch);
        }
        Mul(partial, fp, weights, 64, nc, repeat);
        for (uint32_t k = 64; k < m; k += 64) {
            const uint32_t lanes = m - k < 64 ? m - k : 64;
            PipeBarrier<PIPE_V>();
            MulAddDst(partial, fp[k], weights[k], lanes, nc, repeat);
        }
        PipeBarrier<PIPE_V>();
        WholeReduceSum(sums[pos], partial, 64, nc, 1, 1, 8);
        PipeBarrier<PIPE_V>();
        gemv_sb::WaitPipe<HardEvent::V_MTE2>(*pipe_);
        slot = 1 - slot;
    }
}

template <typename I, typename O>
__aicore__ inline void GemvTransposeReduction::MidTile(
    GlobalTensor<I>& a, GlobalTensor<I>& x, GlobalTensor<O>& y, int64_t base, int64_t sx, int64_t sy)
{
    constexpr uint32_t bank = 8192;
    constexpr uint32_t align = 32 / sizeof(I);
    const uint32_t m = tiling_.m;
    const uint32_t pitch = (m + align - 1) / align * align;
    const uint32_t fit = bank / pitch < 64 ? bank / pitch : 64;
    const uint32_t tile = fit / 8 * 8;
    auto input = bufXIn_.Get<I>();
    auto weights = bufX32_.Get<float>();
    auto sums = bufWork_.Get<float>();
    auto res = bufAcc_.Get<float>();
    auto out = bufYIn_.Get<O>();
    LoadStridedVec(x, sx, tiling_.incx, 0, m, input);
    CastToFloat(weights, input, m);
    const BinaryRepeatParams repeat{1, 1, 1, 8, uint8_t(pitch / 8), 0};
    DataCopyPadExtParams<I> pad{true, 0, uint8_t(pitch - m), static_cast<I>(0)};
    for (uint32_t first = firstOutput_; first < endOutput_; first += 256) {
        const uint32_t width = endOutput_ - first < 256 ? endOutput_ - first : 256;
        ReduceMiddleTile<I>(a, base, pitch, tile, repeat, pad, first, width);
        auto result = sums;
        if (tiling_.beta != 0) {
            InitYAcc<I, O>(y, sy, first, width, res);
            Axpy(res, sums, tiling_.alpha, width);
            result = res;
        } else if (tiling_.alpha != 1)
            Muls(sums, sums, tiling_.alpha, width);
        PipeBarrier<PIPE_V>();
        CastFromFloat(out, result, width);
        StoreStridedVec(y, sy, tiling_.incy, first, width, out);
    }
}

template <typename O>
__aicore__ inline void GemvTransposeReduction::AccumulateWideTransProducts(uint32_t width, bool direct)
{
    auto panelSums = bufWork_.Get<float>();
    auto acc = bufAcc_.Get<float>();
    auto out = bufYIn_.Get<O>();
    if (tiling_.alpha != 0) {
        if (direct) {
            if (tiling_.alpha != 1)
                Muls(panelSums, panelSums, tiling_.alpha, width);
        } else
            Axpy(acc, panelSums, tiling_.alpha, width);
        PipeBarrier<PIPE_V>();
    }
    auto result = direct ? panelSums : acc;
    CastFromFloat(out, result, width);
}

template <typename I, class SumsType, class CurrentType>
__aicore__ inline void GemvTransposeReduction::PrepareWideTransValues(
    uint32_t pitch, LocalTensor<float>& mat, uint32_t cols, SumsType& sums, CurrentType& current)
{
    const uint32_t rows = tiling_.m;
    auto vx = bufX32_.Get<float>();
    if constexpr (!std::is_same_v<I, float>)
        CastToFloat(mat, current, cols * pitch);
    else
        mat = current.template ReinterpretCast<float>();
    if (rows <= 512) {
        ReduceShortColumns(mat, vx, sums, rows, pitch, cols);
    } else {
        ReduceLongColumns(mat, vx, sums, pitch, cols);
    }
    PipeBarrier<PIPE_V>();
    gemv_sb::WaitPipe<HardEvent::V_MTE2>(*pipe_);
}

template <class I>
__aicore__ inline bool GemvTransposeReduction::PrepareWideInput(
    GlobalTensor<I>& x, int64_t startX, uint32_t rows, uint32_t pitch, LocalTensor<I>& raw)
{
    auto vx = bufX32_.Get<float>();
    if (tiling_.alpha != 0) {
        LoadWideWeights(x, startX, pitch, vx);
    }
    constexpr uint32_t align = 32 / sizeof(I);
    const uint32_t rounded = (rows + align - 1) / align * align;
    if (rows > 512 && rounded != pitch) {
        Duplicate(raw.template ReinterpretCast<uint16_t>(), uint16_t(0), WIDE_ELEMS * sizeof(I) / sizeof(uint16_t));
        gemv_sb::WaitPipe<HardEvent::V_MTE2>(*pipe_);
    }
    const bool overlap = rows > 512 && tiling_.alpha != 0.0f;
    if (overlap) {
        if (rounded != pitch) {
            Duplicate(
                raw[WIDE_ELEMS].template ReinterpretCast<uint16_t>(), uint16_t(0), WIDE_ELEMS * sizeof(I) / 2);
            gemv_sb::WaitPipe<HardEvent::V_MTE2>(*pipe_);
        }
    }
    return overlap;
}

template <typename I, typename O>
__aicore__ inline void GemvTransposeReduction::WideTrans(
    GlobalTensor<I>& a, GlobalTensor<I>& x, GlobalTensor<O>& y, int64_t base, int64_t startX, int64_t startY)
{
    // Keep the complete x on chip and stream panels of adjacent matrix columns.
    const uint32_t rows = tiling_.m;
    const uint32_t gran = rows <= 64 ? 32U / sizeof(I) : (rows <= 512 ? 64U : 512U);
    const uint32_t pitch = (rows + gran - 1) / gran * gran;
    const uint32_t fit = WIDE_ELEMS / pitch < 512U ? WIDE_ELEMS / pitch : 512U;
    const uint32_t colsPerTile = fit >= 8 ? fit / 8 * 8 : fit;
    const uint32_t outputTile = fit >= 8 ? 512U : colsPerTile;
    auto raw = bufAIn_.Get<I>();
    auto mat = raw.template ReinterpretCast<float>();
    if constexpr (!std::is_same_v<I, float>)
        mat = bufA32_.Get<float>();
    auto panelSums = bufWork_.Get<float>();
    auto acc = bufAcc_.Get<float>();
    auto out = bufYIn_.Get<O>();
    const bool overlap = PrepareWideInput(x, startX, rows, pitch, raw);
    for (uint32_t first = firstOutput_; first < endOutput_; first += outputTile) {
        const uint32_t width = endOutput_ - first < outputTile ? endOutput_ - first : outputTile;
        const uint32_t end = first + width;
        const bool direct = tiling_.beta == 0 && tiling_.alpha != 0;
        if (!direct)
            InitYAcc<I, O>(y, startY, first, width, acc);
        uint32_t slot = 0;
        if (overlap)
            CopyPanel(raw, a, base, first, width < colsPerTile ? width : colsPerTile, pitch);
        for (uint32_t col = first; col < end; col += colsPerTile) {
            const uint32_t cols = end - col < colsPerTile ? end - col : colsPerTile;
            auto sums = panelSums[col - first];
            if (tiling_.alpha != 0) {
                auto current = raw[slot * WIDE_ELEMS];
                if (!overlap)
                    CopyPanel(current, a, base, col, cols, pitch);
                gemv_sb::WaitPipe<HardEvent::MTE2_V>(*pipe_);
                if (overlap && col + cols < end) {
                    const uint32_t next = end - col - cols < colsPerTile ? end - col - cols : colsPerTile;
                    gemv_sb::WaitPipe<HardEvent::V_MTE2>(*pipe_);
                    CopyPanel(raw[(1U - slot) * WIDE_ELEMS], a, base, col + cols, next, pitch);
                }
                PrepareWideTransValues<I>(pitch, mat, cols, sums, current);
            }
            if (overlap)
                slot = 1U - slot;
        }
        AccumulateWideTransProducts<O>(width, direct);
        StoreStridedVec(y, startY, tiling_.incy, first, width, out);
    }
}

__aicore__ inline void GemvTransposeReduction::ReduceBfloatPanel(uint32_t words, uint32_t group, uint32_t count)
{
    const uint32_t m = tiling_.m;
    const uint32_t k = tiling_.n;
    auto raw = bufAIn_.Get<bfloat16_t>();
    auto mat = bufA32_.Get<float>();
    auto xr = bufXIn_.Get<bfloat16_t>();
    auto vx = bufX32_.Get<float>();
    auto weights = bufScalar_.Get<float>();
    auto old = bufWin_.Get<bfloat16_t>();
    auto ones = bufWork_.Get<bfloat16_t>();
    auto maps = bufAcc_.Get<int32_t>();
    auto accum = bufRed_.Get<float>();
    gemv_sb::WaitPipe<HardEvent::MTE2_V>(*pipe_);
    Gather(
        ones.template ReinterpretCast<half>(), xr.template ReinterpretCast<half>(),
        maps.template ReinterpretCast<uint32_t>(), 0, count * k);
    PipeBarrier<PIPE_V>();
    Cast(vx, ones, RoundMode::CAST_NONE, count * k);
    Cast(mat, raw, RoundMode::CAST_NONE, count * words);
    PipeBarrier<PIPE_V>();
    BrcbRepeatParams br{1, 8};
    Brcb(weights, vx, (count * k + 7) / 8, br);
    PipeBarrier<PIPE_V>();
    BinaryRepeatParams op{1, 1, 0, uint8_t(m / 8), uint8_t(m / 8), 1};
    for (uint32_t y0 = 0; y0 < m; y0 += 64)
        Mul(mat[y0], mat[y0], weights, m - y0 < 64 ? m - y0 : 64, count * k, op);
    PipeBarrier<PIPE_V>();
    for (uint32_t j = 0; j < count; ++j) {
        auto v = mat[j * words];
        for (uint32_t off = k / 2; off; off /= 2) {
            Add(v, v, v[off * m], off * m);
            PipeBarrier<PIPE_V>();
        }
        Muls(accum[j * m], v, tiling_.alpha, m);
    }
    PipeBarrier<PIPE_V>();
    if (tiling_.beta != 0) {
        auto og = raw.template ReinterpretCast<half>();
        Gather(
            og, old.template ReinterpretCast<half>(), maps[group * k].template ReinterpretCast<uint32_t>(), 0,
            count * m);
        PipeBarrier<PIPE_V>();
        Cast(mat, raw, RoundMode::CAST_NONE, count * m);
        PipeBarrier<PIPE_V>();
        Axpy(accum, mat, tiling_.beta, count * m);
        PipeBarrier<PIPE_V>();
    }
}

__aicore__ inline void GemvTransposeReduction::StoreBFShortOutput(
    GlobalTensor<bfloat16_t>& a, GlobalTensor<bfloat16_t>& x, GlobalTensor<bfloat16_t>& y, uint32_t words,
    uint32_t group, uint32_t extent, uint32_t yp, uint32_t xs)
{
    const uint32_t m = tiling_.m;
    auto raw = bufAIn_.Get<bfloat16_t>();
    auto xr = bufXIn_.Get<bfloat16_t>();
    auto old = bufWin_.Get<bfloat16_t>();
    auto out = bufYIn_.Get<half>();
    auto index = bufRedWork_.Get<int32_t>();
    auto accum = bufRed_.Get<float>();
    PipeBarrier<PIPE_V>();
    DataCopyPadExtParams<bfloat16_t> pad{false, 0, 0, static_cast<bfloat16_t>(0)};
    for (uint32_t b = GetBlockIdx() * group; b < tiling_.batchCount; b += GetBlockNum() * group) {
        const uint32_t count = tiling_.batchCount - b < group ? tiling_.batchCount - b : group;
        DataCopyExtParams ca{uint16_t(count), words * 2, uint32_t((tiling_.strideA - words) * 2), 0, 0};
        DataCopyExtParams cx{uint16_t(count), xs * 2, uint32_t((tiling_.stridex - xs) * 2), 0, 0};
        DataCopyExtParams cy{
            uint16_t(count), extent * 2, uint32_t((tiling_.stridey - extent) * 2),
            (yp - (extent + 15) / 16 * 16) / 16, 0};
        DataCopyPad(raw, a[b * tiling_.strideA], ca, pad);
        DataCopyPad(xr, x[b * tiling_.stridex], cx, pad);
        DataCopyPad(old, y[b * tiling_.stridey], cy, pad);
        ReduceBfloatPanel(words, group, count);
        Cast(old[group * yp], accum, RoundMode::CAST_RINT, count * m);
        PipeBarrier<PIPE_V>();
        Gather(
            out, old.template ReinterpretCast<half>(), index.template ReinterpretCast<uint32_t>(), 0, count * yp);
        gemv_sb::WaitPipe<HardEvent::V_MTE3>(*pipe_);
        DataCopyExtParams wr{
            uint16_t(count), extent * 2, (yp - (extent + 15) / 16 * 16) / 16,
            uint32_t((tiling_.stridey - extent) * 2), 0};
        DataCopyPad(y[b * tiling_.stridey], out.template ReinterpretCast<bfloat16_t>(), wr);
        gemv_sb::WaitPipe<HardEvent::MTE3_MTE2>(*pipe_);
        gemv_sb::WaitPipe<HardEvent::MTE3_V>(*pipe_);
    }
}

template <class QType, class TempType>
__aicore__ inline void GemvTransposeReduction::BuildBFShortOffsets(
    uint32_t ys, uint32_t yp, LocalTensor<int32_t>& pos, QType& q, TempType& temp, LocalTensor<float>& f,
    LocalTensor<uint8_t>& mask)
{
    const uint32_t m = tiling_.m;
    ArithProgression(pos, 0, 1, yp);
    PipeBarrier<PIPE_V>();
    Cast(f, pos, RoundMode::CAST_NONE, yp);
    PipeBarrier<PIPE_V>();
    Adds(f, f, 0.125f, yp);
    PipeBarrier<PIPE_V>();
    Muls(f, f, 1.0f / ys, yp);
    PipeBarrier<PIPE_V>();
    Cast(q, f, RoundMode::CAST_FLOOR, yp);
    PipeBarrier<PIPE_V>();
    Muls(temp, q, int32_t(ys), yp);
    PipeBarrier<PIPE_V>();
    Sub(temp, pos, temp, yp);
    PipeBarrier<PIPE_V>();
    Cast(f, temp, RoundMode::CAST_NONE, yp);
    PipeBarrier<PIPE_V>();
    CompareScalar(mask, f, 0.0f, CMPMODE::EQ, yp);
    PipeBarrier<PIPE_V>();
    if (tiling_.incy < 0) {
        Muls(q, q, -1, yp);
        PipeBarrier<PIPE_V>();
        Adds(q, q, int32_t(m - 1), yp);
        PipeBarrier<PIPE_V>();
    }
}

__aicore__ inline void GemvTransposeReduction::BFShort(
    GlobalTensor<bfloat16_t>& a, GlobalTensor<bfloat16_t>& x, GlobalTensor<bfloat16_t>& y)
{
    const uint32_t m = tiling_.m;
    const uint32_t k = tiling_.n;
    const uint32_t words = m * k;
    const uint32_t group = words <= 2048 ? 4 : 1;
    const uint32_t ys = tiling_.incy < 0 ? -tiling_.incy : tiling_.incy;
    const uint32_t extent = 1 + (m - 1) * ys;
    const uint32_t yp = (extent + 63) / 64 * 64;
    const uint32_t xs = 1 + (k - 1) * uint32_t(tiling_.incx < 0 ? -tiling_.incx : tiling_.incx);
    const uint32_t xp = (xs + 15) / 16 * 16;
    auto raw = bufAIn_.Get<bfloat16_t>();
    auto mat = bufA32_.Get<float>();
    auto index = bufRedWork_.Get<int32_t>();
    auto maps = bufAcc_.Get<int32_t>();
    auto pos = mat.template ReinterpretCast<int32_t>();
    auto q = pos[yp];
    auto temp = q[yp];
    auto f = temp[yp].template ReinterpretCast<float>();
    auto mask = raw.template ReinterpretCast<uint8_t>();
    BuildBFShortOffsets(ys, yp, pos, q, temp, f, mask);
    for (uint32_t j = 0; j < group; ++j) {
        auto ym = index[j * yp];
        auto yes = mat[4 * yp].template ReinterpretCast<int32_t>();
        auto no = yes[yp];
        Adds(yes, q, int32_t(group * yp + j * m), yp);
        Adds(no, pos, int32_t(j * yp), yp);
        PipeBarrier<PIPE_V>();
        Select(
            temp.template ReinterpretCast<float>(), mask, yes.template ReinterpretCast<float>(),
            no.template ReinterpretCast<float>(), SELMODE::VSEL_TENSOR_TENSOR_MODE, yp);
        PipeBarrier<PIPE_V>();
        Muls(ym, temp, 2, yp);
        PipeBarrier<PIPE_V>();
        ArithProgression(
            maps[j * k], int32_t((j * xp + (tiling_.incx < 0 ? xs - 1 : 0)) * 2), int32_t(tiling_.incx * 2), k);
        ArithProgression(
            maps[group * k + j * m], int32_t((j * yp + (tiling_.incy < 0 ? extent - 1 : 0)) * 2),
            int32_t(tiling_.incy * 2), m);
    }
    StoreBFShortOutput(a, x, y, words, group, extent, yp, xs);
}

} // namespace gemv_sb::device
