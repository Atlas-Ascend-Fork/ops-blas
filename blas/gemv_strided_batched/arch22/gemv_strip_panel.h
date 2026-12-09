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

#include "gemv_sb_device.h"
#include "gemv_strided_batched_tiling_data.h"
#include <type_traits>

namespace gemv_sb::device {

template <class Kernel>
class GemvStripPanel {
protected:
// Long transpose panels share the same reduction tree and event sequence in both launch paths.
    struct StripGeometry {
        uint32_t rows;
        uint32_t pitch;
        uint32_t bank;
        uint32_t columns;
    };

    template <bool prefetch, typename I>
    __aicore__ inline void PrepareStripWeights(GlobalTensor<I>& x, int64_t sx, StripGeometry layout)
    {
        auto& kernel = static_cast<Kernel&>(*this);
        const uint32_t k = layout.rows;
        const uint32_t pitch = layout.pitch;
        auto weights = kernel.bufX32_.template Get<float>();
        auto xi = kernel.bufXIn_.template Get<I>();
        Duplicate(weights, 0.0f, pitch);
        PipeBarrier<PIPE_V>();
        kernel.LoadStridedVec(x, sx, kernel.tiling_.incx, 0, k, xi);
        kernel.CastToFloat(weights, xi, k);
        for (uint32_t filled = 1; filled < layout.columns; filled *= 2) {
            const uint32_t count = layout.columns - filled < filled ? layout.columns - filled : filled;
            Muls(weights[filled * pitch], weights, 1.0f, count * pitch);
            PipeBarrier<PIPE_V>();
        }
        constexpr uint32_t dmaAlign = 32 / sizeof(I);
        if (k != pitch && (!Kernel::fixedStripBank || prefetch || (k + dmaAlign - 1) / dmaAlign * dmaAlign != pitch)) {
            auto raw = kernel.bufAIn_.template Get<I>();
            Duplicate(raw.template ReinterpretCast<uint16_t>(), uint16_t(0), 2 * layout.bank * sizeof(I) / 2);
            gemv_sb::WaitPipe<HardEvent::V_MTE2>(*kernel.pipe_);
        }
    }

    template <typename I>
    __aicore__ inline void ReduceStripTile(LocalTensor<I> current, uint32_t col, uint32_t cols, uint32_t pitch)
    {
        auto& kernel = static_cast<Kernel&>(*this);
        auto weights = kernel.bufX32_.template Get<float>();
        auto partial = kernel.bufDot_.template Get<float>();
        auto sums = kernel.bufWork_.template Get<float>();
        const uint32_t segments = pitch / 64;
        auto mat = current.template ReinterpretCast<float>();
        if constexpr (sizeof(I) == 2) {
            mat = kernel.bufA32_.template Get<float>();
            kernel.CastToFloat(mat, current, cols * pitch);
        }
        Mul(mat, mat, weights, cols * pitch);
        PipeBarrier<PIPE_V>();
        const uint32_t stride = (segments + 7) / 8 * 8;
        if (stride == segments) {
            for (uint32_t j = 0; j < cols * segments; j += 128) {
                const uint32_t remain = cols * segments - j;
                WholeReduceSum(partial[j], mat[j * 64], 64, remain < 128 ? remain : 128, 1, 1, 8);
            }
        } else {
            for (uint32_t j = 0; j < cols; ++j)
                WholeReduceSum(partial[j * stride], mat[j * pitch], 64, segments, 1, 1, 8);
        }
        PipeBarrier<PIPE_V>();
        WholeReduceSum(sums[col], partial, segments, cols, 1, 1, stride / 8);
        PipeBarrier<PIPE_V>();
    }

    template <bool prefetch, typename I>
    __aicore__ inline void ProcessStripWindow(
        GlobalTensor<I>& a, int64_t base, uint32_t first, uint32_t width, StripGeometry layout)
    {
        auto& kernel = static_cast<Kernel&>(*this);
        auto raw = kernel.bufAIn_.template Get<I>();
        const uint32_t bank = layout.bank;
        const uint32_t colTile = layout.columns;
        const uint32_t pitch = layout.pitch;
        kernel.CopyPanel(raw, a, base, first, width < colTile ? width : colTile, pitch);
        if constexpr (prefetch) {
            SetFlag<HardEvent::MTE2_V>(EVENT_ID4);
            if (width > colTile) {
                kernel.CopyPanel(
                    raw[bank], a, base, first + colTile, width - colTile < colTile ? width - colTile : colTile,
                    pitch);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID5);
            }
        }
        uint32_t slot = 0;
        for (uint32_t col = 0; col < width; col += colTile) {
            const uint32_t cols = width - col < colTile ? width - col : colTile;
            const event_t event = slot ? EVENT_ID5 : EVENT_ID4;
            if constexpr (prefetch) {
                WaitFlag<HardEvent::MTE2_V>(event);
            } else {
                gemv_sb::WaitPipe<HardEvent::MTE2_V>(*kernel.pipe_);
                if (col + cols < width) {
                    const uint32_t left = width - col - cols;
                    kernel.CopyPanel(
                        raw[(1 - slot) * bank], a, base, first + col + cols, left < colTile ? left : colTile,
                        pitch);
                }
            }
            ReduceStripTile(raw[slot * bank], col, cols, pitch);
            if constexpr (prefetch) {
                if (col + colTile * 2 < width) {
                    SetFlag<HardEvent::V_MTE2>(event);
                    WaitFlag<HardEvent::V_MTE2>(event);
                    const uint32_t left = width - col - colTile * 2;
                    kernel.CopyPanel(
                        raw[slot * bank], a, base, first + col + colTile * 2, left < colTile ? left : colTile,
                        pitch);
                    SetFlag<HardEvent::MTE2_V>(event);
                }
            } else
                gemv_sb::WaitPipe<HardEvent::V_MTE2>(*kernel.pipe_);
            slot = 1 - slot;
        }
    }

    template <bool prefetch, typename I, typename O>
    __aicore__ inline void WriteStripOutput(GlobalTensor<O>& y, int64_t sy, uint32_t first, uint32_t width)
    {
        auto& kernel = static_cast<Kernel&>(*this);
        auto sums = kernel.bufWork_.template Get<float>();
        auto acc = kernel.bufAcc_.template Get<float>();
        auto out = kernel.bufYIn_.template Get<O>();
        auto result = sums;
        if (kernel.tiling_.beta != 0) {
            kernel.template InitYAcc<I, O>(y, sy, first, width, acc);
            Axpy(acc, sums, kernel.tiling_.alpha, width);
            result = acc;
        } else if (kernel.tiling_.alpha != 1)
            Muls(sums, sums, kernel.tiling_.alpha, width);
        PipeBarrier<PIPE_V>();
        if constexpr (Kernel::fixedStripBank && !prefetch && std::is_same_v<O, float>) {
            kernel.StoreStridedVec(y, sy, kernel.tiling_.incy, first, width, result);
            return;
        }
        kernel.CastFromFloat(out, result, width);
        kernel.StoreStridedVec(y, sy, kernel.tiling_.incy, first, width, out);
    }

    template <bool prefetch, typename I, typename O>
    __aicore__ inline void StripLong(
        GlobalTensor<I>& a, GlobalTensor<I>& x, GlobalTensor<O>& y, int64_t base, int64_t sx, int64_t sy)
    {
        auto& kernel = static_cast<Kernel&>(*this);
        const uint32_t rows = kernel.tiling_.m;
        const uint32_t pitch = (rows + 63) / 64 * 64;
        const uint32_t bank = Kernel::fixedStripBank || prefetch || rows > 1100 ? 8192 : 12288;
        const StripGeometry layout{rows, pitch, bank, bank / pitch};
        PrepareStripWeights<prefetch>(x, sx, layout);
        if constexpr (!Kernel::fixedStripBank && !prefetch) {
            if (uint64_t(kernel.tiling_.batchCount) * rows * kernel.tiling_.n * sizeof(I) >= 64ULL * 1024 * 1024)
                a.template SetL2CacheHint<AscendC::CacheRwMode::READ>(AscendC::CacheMode::CACHE_MODE_DISABLE);
        }
        for (uint32_t first = kernel.firstOutput_; first < kernel.endOutput_; first += 256) {
            const uint32_t width = kernel.endOutput_ - first < 256 ? kernel.endOutput_ - first : 256;
            ProcessStripWindow<prefetch>(a, base, first, width, layout);
            WriteStripOutput<prefetch, I>(y, sy, first, width);
        }
    }
};

} // namespace gemv_sb::device
