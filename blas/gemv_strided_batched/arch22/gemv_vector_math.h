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

#include "../../trsv/arch22/ctrsv_kernel_utils.h"
#include "gemv_sb_device.h"
#include "gemv_strided_batched_tiling_data.h"
#include <type_traits>

namespace gemv_sb::device {

template <class Kernel>
class GemvVectorMath {
protected:
// Shared private vector operations. Each kernel supplies its own tiling,
// strided transfers and initialized UB buffers. These routines preserve
// the reduction order and event pairs of both direct and fallback paths.
    template <typename TIn>
    __aicore__ inline void AccumulateNormalCols(
        GlobalTensor<TIn>& aGm, GlobalTensor<TIn>& xGm, int64_t baseA, int64_t startOffX, uint32_t mOff, uint32_t mCnt,
        LocalTensor<float>& acc)
    {
        auto& kernel = static_cast<Kernel&>(*this);
        DataCopyPadExtParams<TIn> noPadA{false, 0U, 0U, static_cast<TIn>(0.0F)};
        LocalTensor<TIn> aIn = kernel.bufAIn_.template Get<TIn>();
        LocalTensor<float> a32 = kernel.bufA32_.template Get<float>();
        LocalTensor<TIn> xIn = kernel.bufXIn_.template Get<TIn>();
        LocalTensor<float> x32 = kernel.bufX32_.template Get<float>();
        constexpr uint32_t align = 32 / sizeof(TIn);
        const uint32_t pitch = (mCnt + align - 1) / align * align;
        uint32_t colsPerTile = 1;
        while (colsPerTile * 2U <= GEMV_SB_ARCH22_TILE / pitch && colsPerTile < 512U)
            colsPerTile *= 2U;
        for (uint32_t xOff = 0; xOff < kernel.tiling_.n; xOff += colsPerTile) {
            const uint32_t count = kernel.tiling_.n - xOff < colsPerTile ? kernel.tiling_.n - xOff : colsPerTile;
            kernel.template LoadStridedVec<TIn>(xGm, startOffX, kernel.tiling_.incx, xOff, count, xIn);
            kernel.template CastToFloat<TIn>(x32, xIn, count);
            kernel.CopyMatrixColumns(aIn, aGm, baseA + static_cast<int64_t>(xOff) * kernel.tiling_.lda + mOff,
                count, mCnt, pitch, noPadA);
            gemv_sb::WaitPipe<HardEvent::MTE2_V>(*kernel.pipe_);
            kernel.template CastToFloat<TIn>(a32, aIn, pitch * count);
            gemv_sb::WaitPipe<HardEvent::V_S>(*kernel.pipe_);
            const bool tree =
                count >= 8U && (count & (count - 1U)) == 0 && kernel.tiling_.alpha < 64 && kernel.tiling_.alpha > -64;
            if (tree) {
                auto weights = kernel.bufDot_.template Get<float>();
                const uint16_t blocks = pitch / 8;
                BrcbRepeatParams repeat(blocks, static_cast<uint16_t>(8 * blocks));
                for (uint32_t b = 0; b < blocks; ++b)
                    Brcb(weights[b * 8], x32, count / 8, repeat);
                PipeBarrier<PIPE_V>();
                Mul(a32, a32, weights, pitch * count);
                PipeBarrier<PIPE_V>();
                for (uint32_t h = count / 2; h > 0; h /= 2) {
                    Add(a32, a32, a32[h * pitch], h * pitch);
                    PipeBarrier<PIPE_V>();
                }
                Axpy(acc, a32, kernel.tiling_.alpha, mCnt);
                PipeBarrier<PIPE_V>();
            } else {
                for (uint32_t col = 0; col < count; ++col) {
                    Axpy(acc, a32[col * pitch], kernel.tiling_.alpha * x32.GetValue(col), mCnt);
                    PipeBarrier<PIPE_V>();
                }
            }
            gemv_sb::WaitPipe<HardEvent::V_MTE2>(*kernel.pipe_);
        }
    }

    template <typename TIn, typename TOut>
    __aicore__ inline void ProcessNormalBatch(
        GlobalTensor<TIn>& aGm, GlobalTensor<TIn>& xGm, GlobalTensor<TOut>& yGm, int64_t baseA, int64_t startOffX,
        int64_t startOffY)
    {
        auto& kernel = static_cast<Kernel&>(*this);
        LocalTensor<TOut> yIn = kernel.bufYIn_.template Get<TOut>();
        LocalTensor<float> acc = kernel.bufAcc_.template Get<float>();
        for (uint32_t mOff = kernel.firstOutput_; mOff < kernel.endOutput_; mOff += GEMV_SB_ARCH22_TILE) {
            const uint32_t remM = kernel.endOutput_ - mOff;
            const uint32_t mCnt = (remM < GEMV_SB_ARCH22_TILE) ? remM : GEMV_SB_ARCH22_TILE;
            kernel.template InitYAcc<TIn, TOut>(yGm, startOffY, mOff, mCnt, acc);
            if (kernel.tiling_.alpha != 0.0F) {
                if (kernel.tiling_.m == 1 && kernel.tiling_.lda == 1 && kernel.tiling_.n >= 64 &&
                    kernel.tiling_.alpha < 64 && kernel.tiling_.alpha > -64) {
                    const float dot = ComputeColumnDot(aGm, xGm, baseA, startOffX, 0, kernel.tiling_.n);
                    gemv_sb::WaitPipe<HardEvent::V_S>(*kernel.pipe_);
                    acc.SetValue(0, acc.GetValue(0) + kernel.tiling_.alpha * dot);
                    gemv_sb::WaitPipe<HardEvent::S_V>(*kernel.pipe_);
                } else {
                    AccumulateNormalCols<TIn>(aGm, xGm, baseA, startOffX, mOff, mCnt, acc);
                }
            }
            kernel.template CastFromFloat<TOut>(yIn, acc, mCnt);
            kernel.template StoreStridedVec<TOut>(yGm, startOffY, kernel.tiling_.incy, mOff, mCnt, yIn);
        }
    }

    template <typename TIn>
    __aicore__ inline float ComputeColumnDot(
        GlobalTensor<TIn>& aGm, GlobalTensor<TIn>& xGm, int64_t baseA, int64_t startOffX, uint32_t col, uint32_t length)
    {
        auto& kernel = static_cast<Kernel&>(*this);
        const uint64_t colBase = static_cast<uint64_t>(baseA) + static_cast<uint64_t>(col) * kernel.tiling_.lda;
        DataCopyPadExtParams<TIn> noPadA{false, 0U, 0U, static_cast<TIn>(0.0F)};
        LocalTensor<TIn> aIn = kernel.bufAIn_.template Get<TIn>();
        LocalTensor<float> a32 = kernel.bufA32_.template Get<float>();
        LocalTensor<TIn> xIn = kernel.bufXIn_.template Get<TIn>();
        LocalTensor<float> x32 = kernel.bufX32_.template Get<float>();
        LocalTensor<float> work = kernel.bufWork_.template Get<float>();
        LocalTensor<float> red = kernel.bufRed_.template Get<float>();
        float dot = 0.0F;
        for (uint32_t rOff = 0U; rOff < length; rOff += GEMV_SB_ARCH22_TILE) {
            const uint32_t remR = length - rOff;
            const uint32_t rCnt = (remR < GEMV_SB_ARCH22_TILE) ? remR : GEMV_SB_ARCH22_TILE;
            DataCopyExtParams cpA{1U, static_cast<uint32_t>(rCnt * sizeof(TIn)), 0U, 0U, 0U};
            DataCopyPad(aIn, aGm[colBase + rOff], cpA, noPadA);
            gemv_sb::WaitPipe<HardEvent::MTE2_V>(*kernel.pipe_);
            kernel.template LoadStridedVec<TIn>(xGm, startOffX, kernel.tiling_.incx, rOff, rCnt, xIn);
            kernel.template CastToFloat<TIn>(a32, aIn, rCnt);
            kernel.template CastToFloat<TIn>(x32, xIn, rCnt);
            Mul(a32, a32, x32, static_cast<int32_t>(rCnt));
            PipeBarrier<PIPE_V>();
            ReduceSum<float>(red, a32, work, static_cast<int32_t>(rCnt));
            gemv_sb::WaitPipe<HardEvent::V_S>(*kernel.pipe_);
            dot += red.GetValue(0);
        }
        return dot;
    }

    template <class I>
    __aicore__ inline void PrepareShortTransposeInput(
        GlobalTensor<I>& x, int64_t startX, uint32_t cap, LocalTensor<I> xIn, LocalTensor<float> vx,
        LocalTensor<int32_t> index)
    {
        auto& kernel = static_cast<Kernel&>(*this);
        kernel.LoadStridedVec(x, startX, kernel.tiling_.incx, 0, kernel.tiling_.m, xIn);
        kernel.CastToFloat(vx, xIn, kernel.tiling_.m);
        Muls(vx, vx, kernel.tiling_.alpha, kernel.tiling_.m);
        PipeBarrier<PIPE_V>();
        const uint32_t maxCount =
            kernel.endOutput_ - kernel.firstOutput_ < cap ? kernel.endOutput_ - kernel.firstOutput_ : cap;
        ArithProgression(index, 0, static_cast<int32_t>(kernel.tiling_.lda * sizeof(I)), maxCount);
        PipeBarrier<PIPE_V>();
    }

    template <typename I, typename O>
    __aicore__ inline void ShortTrans(
        GlobalTensor<I>& a, GlobalTensor<I>& x, GlobalTensor<O>& y, int64_t base, int64_t startX, int64_t startY)
    {
        auto& kernel = static_cast<Kernel&>(*this);
        const uint32_t cap =
            Kernel::WIDE_ELEMS / kernel.tiling_.lda < 2048U ? Kernel::WIDE_ELEMS / kernel.tiling_.lda : 2048U;
        auto mat = kernel.bufAIn_.template Get<I>();
        auto row = kernel.bufDot_.template Get<I>();
        auto fp = kernel.bufA32_.template Get<float>();
        auto xIn = kernel.bufXIn_.template Get<I>();
        auto vx = kernel.bufX32_.template Get<float>();
        auto acc = kernel.bufAcc_.template Get<float>();
        auto out = kernel.bufYIn_.template Get<O>();
        auto index = kernel.bufScalar_.template Get<int32_t>();
        using Lane = std::conditional_t<sizeof(I) == 2, half, float>;
        auto matBits = mat.template ReinterpretCast<Lane>();
        auto rowBits = row.template ReinterpretCast<Lane>();
        if (kernel.tiling_.alpha != 0) {
            PrepareShortTransposeInput(x, startX, cap, xIn, vx, index);
        }
        DataCopyPadExtParams<I> noPad{false, 0, 0, static_cast<I>(0)};
        for (uint32_t first = kernel.firstOutput_; first < kernel.endOutput_; first += cap) {
            const uint32_t cols = kernel.endOutput_ - first < cap ? kernel.endOutput_ - first : cap;
            kernel.template InitYAcc<I, O>(y, startY, first, cols, acc);
            if (kernel.tiling_.alpha != 0) {
                DataCopyExtParams cp{1, uint32_t(cols * kernel.tiling_.lda * sizeof(I)), 0, 0, 0};
                DataCopyPad(mat, a[base + int64_t(first) * kernel.tiling_.lda], cp, noPad);
                gemv_sb::WaitPipe<HardEvent::MTE2_V>(*kernel.pipe_);
                gemv_sb::WaitPipe<HardEvent::V_S>(*kernel.pipe_);
                for (uint32_t k = 0; k < kernel.tiling_.m; ++k) {
                    Gather(rowBits, matBits, index.template ReinterpretCast<uint32_t>(), k * sizeof(I), cols);
                    PipeBarrier<PIPE_V>();
                    if constexpr (std::is_same_v<I, float>)
                        Axpy(acc, row.template ReinterpretCast<float>(), vx.GetValue(k), cols);
                    else {
                        kernel.CastToFloat(fp, row, cols);
                        Axpy(acc, fp, vx.GetValue(k), cols);
                    }
                    PipeBarrier<PIPE_V>();
                }
                gemv_sb::WaitPipe<HardEvent::V_MTE2>(*kernel.pipe_);
            }
            kernel.CastFromFloat(out, acc, cols);
            kernel.StoreStridedVec(y, startY, kernel.tiling_.incy, first, cols, out);
        }
    }

    template <typename I, typename O>
    __aicore__ inline void NarrowNormal(
        GlobalTensor<I>& a, GlobalTensor<I>& x, GlobalTensor<O>& y, int64_t base, int64_t startX, int64_t startY)
    {
        auto& kernel = static_cast<Kernel&>(*this);
        const uint32_t rows = kernel.endOutput_ - kernel.firstOutput_;
        const uint32_t fit = Kernel::WIDE_ELEMS / kernel.tiling_.lda;
        const uint32_t cap = fit < Kernel::maxNarrowChunk ? fit : Kernel::maxNarrowChunk;
        auto matrix = kernel.bufAIn_.template Get<I>();
        auto row = kernel.bufDot_.template Get<I>();
        auto fpRow = kernel.bufA32_.template Get<float>();
        auto rx = kernel.bufXIn_.template Get<I>();
        auto vx = kernel.bufX32_.template Get<float>();
        auto index = kernel.bufScalar_.template Get<int32_t>();
        auto acc = kernel.bufAcc_.template Get<float>();
        auto out = kernel.bufYIn_.template Get<O>();
        auto dot = kernel.bufRed_.template Get<float>();
        kernel.template InitYAcc<I, O>(y, startY, kernel.firstOutput_, rows, acc);
        const uint32_t len = kernel.tiling_.n < cap ? kernel.tiling_.n : cap;
        ArithProgression(index, 0, static_cast<int32_t>(kernel.tiling_.lda * sizeof(I)), static_cast<int32_t>(len));
        PipeBarrier<PIPE_V>();
        DataCopyPadExtParams<I> noPad{false, 0, 0, static_cast<I>(0)};
        for (uint32_t off = 0; kernel.tiling_.alpha != 0 && off < kernel.tiling_.n; off += cap) {
            const uint32_t cols = kernel.tiling_.n - off < cap ? kernel.tiling_.n - off : cap;
            DataCopyExtParams cp{1, uint32_t(cols * kernel.tiling_.lda * sizeof(I)), 0, 0, 0};
            DataCopyPad(matrix, a[base + int64_t(off) * kernel.tiling_.lda], cp, noPad);
            kernel.LoadStridedVec(x, startX, kernel.tiling_.incx, off, cols, rx);
            kernel.CastToFloat(vx, rx, cols);
            gemv_sb::WaitPipe<HardEvent::MTE2_V>(*kernel.pipe_);
            for (uint32_t j = 0; j < rows; ++j) {
                using Lane = std::conditional_t<sizeof(I) == 2, half, float>;
                Gather(
                    row.template ReinterpretCast<Lane>(), matrix.template ReinterpretCast<Lane>(),
                    index.template ReinterpretCast<uint32_t>(), (kernel.firstOutput_ + j) * sizeof(I), cols);
                PipeBarrier<PIPE_V>();
                if constexpr (std::is_same_v<I, float>)
                    Mul(fpRow, row.template ReinterpretCast<float>(), vx, cols);
                else {
                    kernel.CastToFloat(fpRow, row, cols);
                    Mul(fpRow, fpRow, vx, cols);
                }
                PipeBarrier<PIPE_V>();
                ReduceSum<float>(dot, fpRow, kernel.bufWork_.template Get<float>(), cols);
                gemv_sb::WaitPipe<HardEvent::V_S>(*kernel.pipe_);
                acc.SetValue(j, acc.GetValue(j) + kernel.tiling_.alpha * dot.GetValue(0));
                gemv_sb::WaitPipe<HardEvent::S_V>(*kernel.pipe_);
            }
            gemv_sb::WaitPipe<HardEvent::V_MTE2>(*kernel.pipe_);
        }
        kernel.CastFromFloat(out, acc, rows);
        kernel.StoreStridedVec(y, startY, kernel.tiling_.incy, kernel.firstOutput_, rows, out);
    }

    template <typename TIn>
    struct AccumulateTransposeRowsViews {
        LocalTensor<TIn> raw;
        LocalTensor<float> matrix;
        LocalTensor<TIn> rawX;
        LocalTensor<float> vec;
        LocalTensor<float> sums;
        LocalTensor<float> scratch;
    };

    template <typename TIn>
    __aicore__ inline void ReduceAccumulateTransposeRowsTile(
        uint32_t cols, AccumulateTransposeRowsViews<TIn>& views, uint32_t rows, uint32_t step)
    {
        auto& kernel = static_cast<Kernel&>(*this);
        for (uint32_t c = 0; c < cols; c += 128) {
            const uint32_t repeat = cols - c < 128 ? cols - c : 128;
            const auto rep = static_cast<uint8_t>(step / 8);
            BinaryRepeatParams mult{1, 1, 1, rep, rep, 0};
            BinaryRepeatParams fold{1, 1, 1, rep, rep, rep};
            auto tile = views.matrix[c * step];
            for (uint32_t off = 0; off < rows; off += 64) {
                const uint32_t mask = rows - off < 64 ? rows - off : 64;
                Mul(tile[off], tile[off], views.vec[off], mask, repeat, mult);
            }
            PipeBarrier<PIPE_V>();
            for (uint32_t off = 64; off < rows; off += 64) {
                const uint32_t mask = rows - off < 64 ? rows - off : 64;
                Add(tile, tile, tile[off], mask, repeat, fold);
                PipeBarrier<PIPE_V>();
            }
            WholeReduceSum(views.scratch[c], tile, rows < 64 ? rows : 64, repeat, 1, 1, rep);
        }
        PipeBarrier<PIPE_V>();
        Add(views.sums, views.sums, views.scratch, cols);
        PipeBarrier<PIPE_V>();
        gemv_sb::WaitPipe<HardEvent::V_MTE2>(*kernel.pipe_);
    }

    template <typename TIn>
    __aicore__ inline void AccumulateTransposeRows(
        GlobalTensor<TIn>& a, GlobalTensor<TIn>& x, int64_t baseA, int64_t startX, uint32_t rowsPerTile, uint32_t col,
        uint32_t cols)
    {
        auto& kernel = static_cast<Kernel&>(*this);
        constexpr uint32_t align = 32 / sizeof(TIn);
        AccumulateTransposeRowsViews<TIn> views{
            kernel.bufAIn_.template Get<TIn>(),
            kernel.bufA32_.template Get<float>(),
            kernel.bufXIn_.template Get<TIn>(),
            kernel.bufX32_.template Get<float>(),
            kernel.bufWork_.template Get<float>(),
            kernel.bufDot_.template Get<float>()};
        for (uint32_t row = 0; kernel.tiling_.alpha != 0.0f && row < kernel.tiling_.m; row += rowsPerTile) {
            const uint32_t rows = kernel.tiling_.m - row < rowsPerTile ? kernel.tiling_.m - row : rowsPerTile;
            const uint32_t step = (rows + align - 1) / align * align;
            DataCopyPadExtParams<TIn> noPad{false, 0, 0, static_cast<TIn>(0)};
            kernel.CopyMatrixColumns(views.raw, a, baseA + static_cast<int64_t>(col) * kernel.tiling_.lda + row,
                cols, rows, step, noPad);
            gemv_sb::WaitPipe<HardEvent::MTE2_V>(*kernel.pipe_);
            kernel.template CastToFloat<TIn>(views.matrix, views.raw, cols * step);
            kernel.template LoadStridedVec<TIn>(x, startX, kernel.tiling_.incx, row, rows, views.rawX);
            kernel.template CastToFloat<TIn>(views.vec, views.rawX, rows);
            if (kernel.tiling_.alpha >= 64.0f || kernel.tiling_.alpha <= -64.0f) {
                // Large output scaling amplifies rounding around cancellation.
                // Accumulate each dot in the same row order as Netlib SGEMV.
                gemv_sb::WaitPipe<HardEvent::V_S>(*kernel.pipe_);
                for (uint32_t j = 0; j < cols; ++j) {
                    float sum = views.sums.GetValue(j);
                    for (uint32_t i = 0; i < rows; ++i)
                        sum = ctrsv_netlib::Fma(views.matrix.GetValue(j * step + i), views.vec.GetValue(i), sum);
                    views.sums.SetValue(j, sum);
                }
                gemv_sb::WaitPipe<HardEvent::S_V>(*kernel.pipe_);
                gemv_sb::WaitPipe<HardEvent::S_MTE2>(*kernel.pipe_);
                continue;
            }
            ReduceAccumulateTransposeRowsTile<TIn>(cols, views, rows, step);
        }
    }

    template <typename TIn, typename TOut>
    __aicore__ inline void ProcessTransBatch(
        GlobalTensor<TIn>& a, GlobalTensor<TIn>& x, GlobalTensor<TOut>& y, int64_t baseA, int64_t startX,
        int64_t startY)
    {
        auto& kernel = static_cast<Kernel&>(*this);
        constexpr uint32_t align = 32 / sizeof(TIn);
        auto sums = kernel.bufWork_.template Get<float>();
        auto acc = kernel.bufAcc_.template Get<float>();
        auto out = kernel.bufYIn_.template Get<TOut>();
        const uint32_t rowsPerTile = kernel.tiling_.m < 256U ? kernel.tiling_.m : 256U;
        const uint32_t pitch = (rowsPerTile + align - 1) / align * align;
        const uint32_t colsPerTile = GEMV_SB_ARCH22_TILE / pitch;
        for (uint32_t col = kernel.firstOutput_; col < kernel.endOutput_; col += colsPerTile) {
            const uint32_t cols = kernel.endOutput_ - col < colsPerTile ? kernel.endOutput_ - col : colsPerTile;
            kernel.template InitYAcc<TIn, TOut>(y, startY, col, cols, acc);
            Duplicate(sums, 0.0f, cols);
            PipeBarrier<PIPE_V>();
            AccumulateTransposeRows<TIn>(a, x, baseA, startX, rowsPerTile, col, cols);
            if (kernel.tiling_.alpha != 0.0f) {
                if (kernel.tiling_.alpha >= 64.0f || kernel.tiling_.alpha <= -64.0f) {
                    gemv_sb::WaitPipe<HardEvent::V_S>(*kernel.pipe_);
                    for (uint32_t j = 0; j < cols; ++j)
                        acc.SetValue(j, ctrsv_netlib::Fma(kernel.tiling_.alpha, sums.GetValue(j), acc.GetValue(j)));
                    gemv_sb::WaitPipe<HardEvent::S_V>(*kernel.pipe_);
                } else {
                    Axpy(acc, sums, kernel.tiling_.alpha, cols);
                    PipeBarrier<PIPE_V>();
                }
            }
            kernel.template CastFromFloat<TOut>(out, acc, cols);
            kernel.template StoreStridedVec<TOut>(y, startY, kernel.tiling_.incy, col, cols, out);
        }
    }

    template <typename I>
    __aicore__ inline void LoadWideWeights(
        GlobalTensor<I>& x, int64_t startX, uint32_t pitch, LocalTensor<float> vx)
    {
        auto& kernel = static_cast<Kernel&>(*this);
        const uint32_t rows = kernel.tiling_.m;
        auto rx = kernel.bufXIn_.template Get<I>();
        Duplicate(vx, 0.0f, pitch);
        PipeBarrier<PIPE_V>();
        if constexpr (std::is_same_v<I, float>) {
            gemv_sb::WaitPipe<HardEvent::V_MTE2>(*kernel.pipe_);
            kernel.LoadStridedVec(x, startX, kernel.tiling_.incx, 0, rows, vx);
        } else {
            kernel.LoadStridedVec(x, startX, kernel.tiling_.incx, 0, rows, rx);
            kernel.CastToFloat(vx, rx, rows);
        }
    }

    __aicore__ inline void ReduceShortColumns(
        LocalTensor<float> mat, LocalTensor<float> vx, LocalTensor<float> sums,
        uint32_t rows, uint32_t pitch, uint32_t cols)
    {
        const uint8_t distance = pitch / 8;
        BinaryRepeatParams mulRep{1, 1, 1, distance, distance, 0};
        BinaryRepeatParams addRep{1, 1, 1, distance, distance, distance};
        for (uint32_t c = 0; c < cols; c += 128) {
            const uint32_t batch = cols - c < 128 ? cols - c : 128;
            auto data = mat[c * pitch];
            for (uint32_t seg = 0; seg < rows; seg += 64) {
                const uint32_t mask = rows - seg < 64 ? rows - seg : 64;
                Mul(data[seg], data[seg], vx[seg], mask, batch, mulRep);
            }
            PipeBarrier<PIPE_V>();
            for (uint32_t seg = 64; seg < rows; seg += 64) {
                const uint32_t mask = rows - seg < 64 ? rows - seg : 64;
                Add(data, data, data[seg], mask, batch, addRep);
                PipeBarrier<PIPE_V>();
            }
            WholeReduceSum(sums[c], data, rows < 64 ? rows : 64, batch, 1, 1, distance);
        }
    }

    __aicore__ inline void ReduceLongColumns(
        LocalTensor<float> mat, LocalTensor<float> vx, LocalTensor<float> sums, uint32_t pitch, uint32_t cols)
    {
        auto& kernel = static_cast<Kernel&>(*this);
        const auto segments = pitch / 64;
        auto partial = kernel.bufDot_.template Get<float>();
        for (uint32_t j = 0; j < cols; ++j)
            Mul(mat[j * pitch], mat[j * pitch], vx, pitch);
        PipeBarrier<PIPE_V>();
        for (uint32_t i = 0; i < cols * segments; i += 128) {
            const uint32_t n = cols * segments - i < 128 ? cols * segments - i : 128;
            WholeReduceSum(partial[i], mat[i * 64], 64, n, 1, 1, 8);
        }
        PipeBarrier<PIPE_V>();
        WholeReduceSum(sums, partial, segments, cols, 1, 1, segments / 8);
    }

    __aicore__ inline void InitVectorBuffers()
    {
        auto& kernel = static_cast<Kernel&>(*this);
        kernel.pipe_->InitBuffer(kernel.bufAIn_, GEMV_SB_ARCH22_TILE * sizeof(float));
        kernel.pipe_->InitBuffer(kernel.bufA32_, GEMV_SB_ARCH22_TILE * sizeof(float));
        kernel.pipe_->InitBuffer(kernel.bufXIn_, GEMV_SB_ARCH22_TILE * sizeof(float));
        kernel.pipe_->InitBuffer(kernel.bufX32_, GEMV_SB_ARCH22_TILE * sizeof(float));
        kernel.pipe_->InitBuffer(kernel.bufYIn_, GEMV_SB_ARCH22_TILE * sizeof(float));
        kernel.pipe_->InitBuffer(kernel.bufAcc_, GEMV_SB_ARCH22_TILE * sizeof(float));
        kernel.pipe_->InitBuffer(kernel.bufWork_, GEMV_SB_ARCH22_TILE * sizeof(float));
        kernel.pipe_->InitBuffer(kernel.bufRed_, 64U * sizeof(float));
        kernel.pipe_->InitBuffer(kernel.bufDot_, GEMV_SB_ARCH22_TILE * sizeof(float));
        kernel.pipe_->InitBuffer(kernel.bufRedWork_, GEMV_SB_ARCH22_TILE * sizeof(float));
        kernel.pipe_->InitBuffer(kernel.bufScalar_, 64U * sizeof(float));
    }

    template <typename TIn, typename TOut>
    __aicore__ inline void BindVectorInputs(GlobalTensor<TIn>& aGm, GlobalTensor<TIn>& xGm, GlobalTensor<TOut>& yGm)
    {
        auto& kernel = static_cast<Kernel&>(*this);
        aGm.SetGlobalBuffer(reinterpret_cast<__gm__ TIn*>(kernel.aAddr_));
        xGm.SetGlobalBuffer(reinterpret_cast<__gm__ TIn*>(kernel.xAddr_));
        yGm.SetGlobalBuffer(reinterpret_cast<__gm__ TOut*>(kernel.yAddr_));
    }

    template <typename TIn, typename TOut>
    __aicore__ inline void ProcessDirectSlice(
        GlobalTensor<TIn>& aGm, GlobalTensor<TIn>& xGm, GlobalTensor<TOut>& yGm,
        int64_t baseA, int64_t startOffX, int64_t startOffY)
    {
        auto& kernel = static_cast<Kernel&>(*this);
        if (kernel.shortTrans_) {
            ShortTrans(aGm, xGm, yGm, baseA, startOffX, startOffY);
        } else if (kernel.narrowNormal_) {
            NarrowNormal(aGm, xGm, yGm, baseA, startOffX, startOffY);
        } else if (kernel.tiling_.trans == 0U) {
            ProcessNormalBatch<TIn, TOut>(aGm, xGm, yGm, baseA, startOffX, startOffY);
        } else if (kernel.wideTrans_) {
            kernel.WideTrans(aGm, xGm, yGm, baseA, startOffX, startOffY);
        } else {
            ProcessTransBatch<TIn, TOut>(aGm, xGm, yGm, baseA, startOffX, startOffY);
        }
    }

    __aicore__ inline int64_t VectorOrigin(uint32_t length, int32_t increment)
    {
        return increment < 0 ? (int64_t(1) - length) * increment : 0;
    }

    template <typename TIn, typename TOut>
    __aicore__ inline void RunVectorSlices(GlobalTensor<TIn>& aGm, GlobalTensor<TIn>& xGm, GlobalTensor<TOut>& yGm)
    {
        auto& kernel = static_cast<Kernel&>(*this);
        const uint32_t yCount = kernel.tiling_.trans ? kernel.tiling_.n : kernel.tiling_.m;
        const int64_t negOffX =
            VectorOrigin(kernel.tiling_.trans ? kernel.tiling_.m : kernel.tiling_.n, kernel.tiling_.incx);
        const int64_t negOffY = VectorOrigin(yCount, kernel.tiling_.incy);
        const uint64_t tasks = static_cast<uint64_t>(kernel.tiling_.batchCount) * kernel.tiling_.slices;
        for (uint64_t task = kernel.blockIdx_; task < tasks; task += kernel.tiling_.usedCoreNum) {
            const int64_t idx = task / kernel.tiling_.slices;
            kernel.firstOutput_ = (task % kernel.tiling_.slices) * kernel.tiling_.outputsPerSlice;
            kernel.endOutput_ = kernel.firstOutput_ + kernel.tiling_.outputsPerSlice;
            if (kernel.endOutput_ > yCount)
                kernel.endOutput_ = yCount;
            const int64_t baseA = idx * kernel.tiling_.strideA;
            const int64_t startOffX = idx * kernel.tiling_.stridex + negOffX;
            const int64_t startOffY = idx * kernel.tiling_.stridey + negOffY;
            kernel.ProcessAssignedSlice(aGm, xGm, yGm, baseA, startOffX, startOffY);
        }
    }
};

} // namespace gemv_sb::device
