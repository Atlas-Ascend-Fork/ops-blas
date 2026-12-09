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
#include "gemv_vector_dispatch.h"

namespace gemv_sb::device {

namespace {
class GemvSbVectorKernel : public GemvTransposeReduction,
    protected GemvVectorDispatch<GemvSbVectorKernel> {
    friend class GemvVectorDispatch<GemvSbVectorKernel>;

public:
    __aicore__ inline void Init(
        GM_ADDR a, GM_ADDR x, GM_ADDR y, const GemvStridedBatchedTilingData& tiling, TPipe* pipe)
    {
        if (!BindActiveBlock(a, x, y, tiling, pipe)) {
            return;
        }

        InitOutputMap(tiling);
        if (InitScalarBatch(tiling) || InitShortBatch(tiling) || InitGroupedRows(tiling)) {
            return;
        }
        if (InitCompactRows(tiling) || InitStridedPanels(tiling) || InitLongColumns(tiling)) {
            return;
        }
        if (InitLongReduction(tiling) || InitBundledColumns(tiling) || InitMiddleTiles(tiling) ||
            InitPairedRows(tiling)) {
            return;
        }
        if (InitPhasePanel(tiling) || InitTinyGroup(tiling) || InitShortTranspose(tiling) || InitNarrowRows(tiling) ||
            InitWideTranspose(tiling)) {
            return;
        }
        InitDefaultBuffers(tiling);
    }
    __aicore__ inline void Process()
    {
        DispatchVectorType();
    }
private:
    __aicore__ inline void InitScalarBatchBuffers(uint32_t inputBytes)
    {
        pipe_->InitBuffer(bufAIn_, 16 * 16 * inputBytes);
        pipe_->InitBuffer(bufXIn_, 16 * 512 * inputBytes);
        pipe_->InitBuffer(bufX32_, 256 * sizeof(float));
        pipe_->InitBuffer(bufA32_, 256 * sizeof(float));
        pipe_->InitBuffer(bufScalar_, 256 * sizeof(int32_t));
        pipe_->InitBuffer(bufDot_, 256 * sizeof(float));
        pipe_->InitBuffer(bufAcc_, 256 * sizeof(float));
        pipe_->InitBuffer(bufRed_, 64 * sizeof(float));
        pipe_->InitBuffer(bufYIn_, 256 * sizeof(float));
        pipe_->InitBuffer(bufWork_, 256 * sizeof(float));
        pipe_->InitBuffer(bufRedWork_, 256 * sizeof(int32_t));
    }

    __aicore__ inline bool InitScalarBatch(const GemvStridedBatchedTilingData& tiling)
    {
        const int64_t sx = gemv_sb::IncrementMagnitude(tiling.incx);
        const uint32_t inputBytes = tiling.dtype == 1 ? 4U : 2U;
        const uint32_t scalarK = tiling.trans ? tiling.m : tiling.n;
        const uint32_t scalarN = tiling.trans ? tiling.n : tiling.m;
        const int64_t scalarSpan = 1 + (int64_t(scalarK) - 1) * sx;
        scalarBatch_ = scalarN == 1 && scalarK > 0 && scalarK <= 16 && (tiling.trans || tiling.lda == 1) &&
                       tiling.batchCount >= 16 && scalarSpan <= 512 && tiling.stridex >= scalarSpan &&
                       tiling.strideA >= scalarK && tiling.stridey >= 1 &&
                       uint64_t(tiling.strideA - scalarK) * inputBytes <= 0xffffffffULL &&
                       uint64_t(tiling.stridex - scalarSpan) * inputBytes <= 0xffffffffULL &&
                       uint64_t(tiling.stridey - 1) * 4 <= 0xffffffffULL && gemv_sb::SupportsScaledVector(tiling.alpha);
        if (scalarBatch_) {
            InitScalarBatchBuffers(inputBytes);
            return true;
        }
        return false;
    }
    __aicore__ inline bool InitShortBatch(const GemvStridedBatchedTilingData& tiling)
    {
        if (InitStreamShort(tiling))
            return true;
        if (InitCompactBatch(tiling))
            return true;
        return false;
    }
    __aicore__ inline bool InitGroupedRows(const GemvStridedBatchedTilingData& tiling)
    {
        const int64_t sx = gemv_sb::IncrementMagnitude(tiling.incx);
        const uint32_t inputBytes = tiling.dtype == 1 ? 4U : 2U;
        const uint32_t align = 32 / inputBytes;
        const int64_t xSpan = 1 + (int64_t(tiling.n) - 1) * sx;
        groupedRows_ = tiling.groupedBatchWidth != 0;
        if (groupedRows_) {
            const uint32_t group = tiling.groupedBatchWidth;
            const uint32_t elements = group * tiling.n;
            pipe_->InitBuffer(bufAIn_, elements * tiling.m * inputBytes);
            pipe_->InitBuffer(bufXIn_, group * ((xSpan + align - 1) / align * align) * inputBytes);
            pipe_->InitBuffer(bufScalar_, elements * sizeof(int32_t));
            pipe_->InitBuffer(bufRedWork_, elements * sizeof(int32_t));
            pipe_->InitBuffer(bufDot_, elements * sizeof(float));
            pipe_->InitBuffer(bufAcc_, elements * sizeof(float));
            pipe_->InitBuffer(bufX32_, elements * sizeof(float));
            pipe_->InitBuffer(bufRed_, 32 * sizeof(float));
            pipe_->InitBuffer(bufYIn_, 32 * sizeof(float));
            // Brcb writes eight 32-byte blocks even for a partial group.
            pipe_->InitBuffer(bufWork_, 8U * 32U);
            return true;
        }
        if (!tiling.trans && tiling.n == 1 && tiling.m >= 64 && gemv_sb::SupportsScaledVector(tiling.alpha)) {
            oneColumn_ = true;
            pipe_->InitBuffer(bufAIn_, 1024 * inputBytes);
            pipe_->InitBuffer(bufA32_, 1024 * sizeof(float));
            pipe_->InitBuffer(bufAcc_, 1024 * sizeof(float));
            pipe_->InitBuffer(bufXIn_, 1024 * sizeof(float));
            pipe_->InitBuffer(bufYIn_, 1024 * sizeof(float));
            pipe_->InitBuffer(bufRedWork_, 1024 * sizeof(int32_t));
            if (tiling.incy != 1)
                pipe_->InitBuffer(bufWin_, GEMV_SB_ARCH22_WIN_MAX * sizeof(float));
            return true;
        }
        return false;
    }
    __aicore__ inline void InitCompactOutputBuffers(const GemvStridedBatchedTilingData& tiling, uint32_t inputBytes)
    {
        const uint32_t group = tiling.m * tiling.n <= 2048 && tiling.n <= 32 ? 4 : 1;
        const uint32_t words = tiling.m * tiling.n * group;
        pipe_->InitBuffer(bufAIn_, words * inputBytes);
        if (inputBytes == 2)
            pipe_->InitBuffer(bufA32_, words * sizeof(float));
        pipe_->InitBuffer(bufScalar_, group * tiling.n * 32);
        pipe_->InitBuffer(bufX32_, group * tiling.n * sizeof(float));
        pipe_->InitBuffer(bufXIn_, 4096 * sizeof(float));
        pipe_->InitBuffer(bufRedWork_, 512 * sizeof(int32_t));
        pipe_->InitBuffer(bufWork_, group * tiling.n * sizeof(float));
        pipe_->InitBuffer(bufDot_, group * tiling.n * sizeof(int32_t));
        pipe_->InitBuffer(bufAcc_, 256 * sizeof(float));
        pipe_->InitBuffer(bufYIn_, 256 * sizeof(float));
        pipe_->InitBuffer(bufWin_, GEMV_SB_ARCH22_WIN_MAX * sizeof(float));
    }
    __aicore__ inline bool InitCompactRows(const GemvStridedBatchedTilingData& tiling)
    {
        const int64_t sx = gemv_sb::IncrementMagnitude(tiling.incx);
        const uint32_t inputBytes = tiling.dtype == 1 ? 4U : 2U;
        const uint32_t align = 32 / inputBytes;
        const int64_t xSpan = 1 + (int64_t(tiling.n) - 1) * sx;
        const int64_t sy = gemv_sb::IncrementMagnitude(tiling.incy);
        const uint32_t outputBytes = tiling.dtype == 0 || tiling.dtype == 3 ? 2U : 4U;
        const int64_t ySpan = 1 + int64_t(tiling.m - 1) * sy;
        compactNormal_ = tiling.strideA >= int64_t(tiling.m) * tiling.n &&
                         uint64_t(tiling.strideA - int64_t(tiling.m) * tiling.n) * inputBytes <= 0xffffffffULL &&
                         tiling.n <= 64 && gemv_sb::Within(tiling.m, 32, 256) && tiling.m % 32 == 0 && tiling.n >= 16 &&
                         (tiling.n & (tiling.n - 1)) == 0 && tiling.batchCount >= 32 && !tiling.trans &&
                         tiling.lda == tiling.m && gemv_sb::SupportsScaledVector(tiling.alpha);
        packedIO_ =
            compactNormal_ && sx <= 16 && gemv_sb::Within(sy, 2, 16) && xSpan <= 1024 && ySpan <= 2048 &&
            4 * ((ySpan + 63) / 64 * 64) <= int64_t(tiling.m) * tiling.n * (tiling.m * tiling.n <= 2048 ? 8 : 1) / 2 &&
            tiling.stridey >= ySpan && tiling.stridex >= xSpan &&
            uint64_t(tiling.stridex - xSpan) * inputBytes <= 0xffffffffULL &&
            uint64_t(tiling.stridey - ySpan) * outputBytes <= 0xffffffffULL;
        nativeBfWindow_ =
            packedIO_ && tiling.dtype == 3 && tiling.m * tiling.n <= 16384 && tiling.m % 32 == 0 && tiling.n <= 64;
        if (nativeBfWindow_) {
            InitBfloatWindowBuffers(tiling, xSpan, ySpan);
            return true;
        }
        if (packedIO_) {
            InitCompactRowsBuffers(tiling, inputBytes, xSpan, outputBytes, ySpan);
            return true;
        }
        if (compactNormal_) {
            InitCompactOutputBuffers(tiling, inputBytes);
            return true;
        }
        return false;
    }
    __aicore__ inline void InitStridedPanelsBuffers(const GemvStridedBatchedTilingData& tiling, uint32_t inputBytes)
    {
        constexpr uint32_t bank = 8192;
        constexpr uint32_t banks = 32;
        const uint32_t step = bank / tiling.m / banks * banks;
        pipe_->InitBuffer(bufAIn_, 2 * bank * inputBytes);
        if (tiling.dtype >= 3)
            pipe_->InitBuffer(bufA32_, bank * sizeof(float));
        pipe_->InitBuffer(bufAcc_, banks * tiling.m * sizeof(float));
        pipe_->InitBuffer(bufXIn_, 2 * step * 32);
        pipe_->InitBuffer(bufX32_, step * sizeof(float));
        pipe_->InitBuffer(bufDot_, step * sizeof(float));
        pipe_->InitBuffer(bufScalar_, step * 32);
        pipe_->InitBuffer(bufRedWork_, 2048 * sizeof(int32_t));
        pipe_->InitBuffer(bufYIn_, 256 * sizeof(float));
        pipe_->InitBuffer(bufWork_, 256 * sizeof(float));
        pipe_->InitBuffer(bufWin_, GEMV_SB_ARCH22_WIN_MAX * sizeof(float));
    }

    __aicore__ inline void InitStridedPanelsInputBuffers(
        const GemvStridedBatchedTilingData& tiling, uint32_t inputBytes)
    {
        pipe_->InitBuffer(bufAIn_, 2 * 8192 * inputBytes);
        if (tiling.dtype == 3 || tiling.dtype == 4)
            pipe_->InitBuffer(bufA32_, 8192 * sizeof(float));
        pipe_->InitBuffer(bufAcc_, 16 * 256 * sizeof(float));
        pipe_->InitBuffer(bufX32_, 2048 * sizeof(float));
        pipe_->InitBuffer(bufScalar_, 128 * 32);
        pipe_->InitBuffer(bufXIn_, 2048 * sizeof(float));
        pipe_->InitBuffer(bufRedWork_, 2048 * sizeof(int32_t));
        pipe_->InitBuffer(bufYIn_, 256 * sizeof(float));
        pipe_->InitBuffer(bufWork_, 256 * sizeof(float));
        pipe_->InitBuffer(bufWin_, GEMV_SB_ARCH22_WIN_MAX * sizeof(float));
    }

    __aicore__ inline bool InitStridedPanels(const GemvStridedBatchedTilingData& tiling)
    {
        const int64_t sx = gemv_sb::IncrementMagnitude(tiling.incx);
        const uint32_t inputBytes = tiling.dtype == 1 ? 4U : 2U;
        stripBank_ = !tiling.trans && tiling.lda == tiling.m && gemv_sb::Within(tiling.m, 32, 256) &&
                     tiling.m % 32 == 0 && gemv_sb::Within(tiling.n, 32, 2048) && tiling.batchCount >= 32 &&
                     (tiling.incx != 1 || tiling.incy != 1) && gemv_sb::SupportsScaledVector(tiling.alpha);
        sparseStream_ = stripBank_ && inputBytes == 2 && sx >= 32 && uint64_t(sx - 1) * inputBytes <= 0xffffffffULL &&
                        gemv_sb::Within(tiling.m, 64, 128) && gemv_sb::Within(tiling.n, 512, 2048);
        if (sparseStream_) {
            InitStridedPanelsBuffers(tiling, inputBytes);
            return true;
        }
        if (stripBank_) {
            InitStridedPanelsInputBuffers(tiling, inputBytes);
            return true;
        }
        return false;
    }
    __aicore__ inline void InitLongPanelBuffers(const GemvStridedBatchedTilingData& tiling, uint32_t inputBytes)
    {
        const uint32_t bank = (tiling.vectorPitch & 8U) ? 12288 : 8192;
        const uint32_t span = tiling.outputsPerSlice > 2048 ? 2048 : tiling.outputsPerSlice;
        const uint32_t pitch = (span + 15) / 16 * 16;
        pipe_->InitBuffer(bufAIn_, 2 * bank * inputBytes);
        if (tiling.dtype == 3 || tiling.dtype == 4)
            pipe_->InitBuffer(bufA32_, bank * sizeof(float));
        pipe_->InitBuffer(bufAcc_, 4 * pitch * sizeof(float));
        pipe_->InitBuffer(bufYIn_, pitch * sizeof(float));
        pipe_->InitBuffer(bufXIn_, 2048 * sizeof(float));
        pipe_->InitBuffer(bufRedWork_, 2048 * sizeof(int32_t));
        pipe_->InitBuffer(bufX32_, 256 * sizeof(float));
        if (tiling.incx != 1 || tiling.incy != 1)
            pipe_->InitBuffer(bufWin_, GEMV_SB_ARCH22_WIN_MAX * sizeof(float));
    }
    __aicore__ inline void InitLongColumnsBuffers(const GemvStridedBatchedTilingData& tiling, uint32_t inputBytes)
    {
        const uint32_t bank = (4 * tiling.m + 31) / 32 * 32;
        const uint32_t span = (tiling.m + 14) / 8 * 8;
        pipe_->InitBuffer(bufAIn_, 2 * bank * inputBytes);
        if (inputBytes == 2)
            pipe_->InitBuffer(bufA32_, bank * sizeof(float));
        pipe_->InitBuffer(bufAcc_, 4 * span * sizeof(float));
        pipe_->InitBuffer(bufWork_, span * sizeof(float));
        pipe_->InitBuffer(bufXIn_, span * sizeof(float));
        pipe_->InitBuffer(bufX32_, 256 * sizeof(float));
        pipe_->InitBuffer(bufYIn_, span * sizeof(float));
        pipe_->InitBuffer(bufRedWork_, span * sizeof(int32_t));
        if (tiling.incx != 1 || tiling.incy != 1)
            pipe_->InitBuffer(bufWin_, GEMV_SB_ARCH22_WIN_MAX * sizeof(float));
    }
    __aicore__ inline void InitLongColumnsOutputBuffers(
        const GemvStridedBatchedTilingData& tiling, uint32_t inputBytes)
    {
        const uint32_t align = inputBytes == sizeof(float) ? 8U : 16U;
        nativeColumns_ = true;
        const uint32_t lanes = tiling.dtype == 0 || tiling.dtype == 2 ? 16 : 8;
        const uint32_t span = (tiling.m + 2 * lanes - 2) / lanes * lanes;
        const uint32_t quad = (4 * tiling.m + align - 1) / align * align;
        pipe_->InitBuffer(bufAIn_, 4 * quad * inputBytes);
        if (tiling.dtype == 3 || tiling.dtype == 4)
            pipe_->InitBuffer(bufA32_, 2 * quad * sizeof(float));
        pipe_->InitBuffer(bufAcc_, 4 * span * sizeof(float));
        pipe_->InitBuffer(bufXIn_, 512 * sizeof(float));
        pipe_->InitBuffer(bufX32_, 256 * sizeof(float));
        pipe_->InitBuffer(bufRedWork_, 1024 * sizeof(int32_t));
        if (tiling.incx != 1 || tiling.incy != 1)
            pipe_->InitBuffer(bufWin_, GEMV_SB_ARCH22_WIN_MAX * sizeof(float));
    }
    __aicore__ inline void InitLongColumnsInputBuffers(
        const GemvStridedBatchedTilingData& tiling, uint32_t inputBytes)
    {
        pipe_->InitBuffer(bufAIn_, 2 * 8192 * inputBytes);
        if (inputBytes == 2)
            pipe_->InitBuffer(bufA32_, 8192 * sizeof(float));
        pipe_->InitBuffer(bufAcc_, 4 * 2048 * sizeof(float));
        pipe_->InitBuffer(bufWork_, 2048 * sizeof(float));
        pipe_->InitBuffer(bufYIn_, 2048 * sizeof(float));
        pipe_->InitBuffer(bufXIn_, 2048 * sizeof(float));
        pipe_->InitBuffer(bufRedWork_, 2048 * sizeof(int32_t));
        pipe_->InitBuffer(bufX32_, 256 * sizeof(float));
        if (tiling.incx != 1 || tiling.incy != 1)
            pipe_->InitBuffer(bufWin_, GEMV_SB_ARCH22_WIN_MAX * sizeof(float));
    }
    __aicore__ inline bool InitLongColumns(const GemvStridedBatchedTilingData& tiling)
    {
        const uint32_t inputBytes = tiling.dtype == 1 ? 4U : 2U;
        const uint32_t align = 32 / inputBytes;
        longColumn_ = !tiling.trans && gemv_sb::Within(tiling.m, 512, 4096) && gemv_sb::Within(tiling.n, 32, 256) &&
                      tiling.lda == tiling.m && tiling.batchCount >= 4 && gemv_sb::SupportsScaledVector(tiling.alpha);
        phaseColumn_ =
            longColumn_ && tiling.m > 512 && tiling.m <= 2048 && tiling.m % 8 != 0 && tiling.batchCount >= 64;
        if (phaseColumn_ && (tiling.dtype == 0 || tiling.dtype == 2) && tiling.incy == 1 && tiling.n % 8 == 0 &&
            tiling.beta == 0) {
            InitLongColumnsOutputBuffers(tiling, inputBytes);
            return true;
        }
        if (phaseColumn_) {
            InitLongColumnsBuffers(tiling, inputBytes);
            return true;
        }
        if (longColumn_ && tiling.batchCount <= 8) {
            InitLongColumnsInputBuffers(tiling, inputBytes);
            return true;
        }
        if (longColumn_) {
            InitLongPanelBuffers(tiling, inputBytes);
            return true;
        }
        return false;
    }
    __aicore__ inline bool InitLongReduction(const GemvStridedBatchedTilingData& tiling)
    {
        const uint32_t inputBytes = tiling.dtype == 1 ? 4U : 2U;
        stripLong_ = tiling.trans && gemv_sb::Within(tiling.m, 1000, 4096) && tiling.n >= 8 && tiling.lda == tiling.m &&
                     gemv_sb::SupportsScaledVector(tiling.alpha);
        if (stripLong_) {
            const uint32_t perPanel = tiling.m <= 1100 ? 12288 : 8192;
            const uint32_t bank = tiling.prefetchLongPanels ? 8192 : perPanel;
            const uint32_t pitch = (tiling.m + 63) / 64 * 64;
            pipe_->InitBuffer(bufAIn_, 2U * bank * inputBytes);
            if (inputBytes == 2)
                pipe_->InitBuffer(bufA32_, bank * sizeof(float));
            pipe_->InitBuffer(bufDot_, 512 * sizeof(float));
            pipe_->InitBuffer(bufX32_, bank * sizeof(float));
            pipe_->InitBuffer(bufXIn_, pitch * sizeof(float));
            pipe_->InitBuffer(bufRedWork_, pitch * sizeof(int32_t));
            pipe_->InitBuffer(bufWork_, 256 * sizeof(float));
            pipe_->InitBuffer(bufYIn_, 256 * sizeof(float));
            pipe_->InitBuffer(bufAcc_, 256 * sizeof(float));
            if (tiling.incx != 1 || tiling.incy != 1)
                pipe_->InitBuffer(bufWin_, GEMV_SB_ARCH22_WIN_MAX * sizeof(float));
            return true;
        }
        return false;
    }

    __aicore__ inline bool InitBundledColumns(const GemvStridedBatchedTilingData& tiling)
    {
        const int64_t sx = gemv_sb::IncrementMagnitude(tiling.incx);
        const uint32_t inputBytes = tiling.dtype == 1 ? 4U : 2U;
        bundle_ = tiling.trans && gemv_sb::Within(tiling.m, 65, 512) && tiling.n > 0 && tiling.n <= 8 &&
                  tiling.lda == tiling.m && tiling.batchCount >= 32 && tiling.beta == 0 &&
                  gemv_sb::SupportsScaledVector(tiling.alpha) && sx <= 127 && tiling.incy >= -127 && tiling.incy <= 127;
        if (bundle_) {
            InitBundledColumnsBuffers(tiling, sx, inputBytes);
            return true;
        }
        return false;
    }
    __aicore__ inline bool InitMiddleTiles(const GemvStridedBatchedTilingData& tiling)
    {
        const uint32_t inputBytes = tiling.dtype == 1 ? 4U : 2U;
        midTile_ = tiling.trans && gemv_sb::Within(tiling.m, 65, 512) && tiling.lda == tiling.m && tiling.n >= 64 &&
                   tiling.batchCount <= 16 && gemv_sb::SupportsScaledVector(tiling.alpha);
        if (midTile_) {
            InitMiddleTileBuffers(tiling, inputBytes);
            return true;
        }
        return false;
    }
    __aicore__ inline bool InitPairedRows(const GemvStridedBatchedTilingData& tiling)
    {
        const uint32_t inputBytes = tiling.dtype == 1 ? 4U : 2U;
        pairRows_ = tiling.trans && gemv_sb::Within(tiling.m, 8, 32) && tiling.n >= 512 && tiling.lda == tiling.m &&
                    gemv_sb::SupportsScaledVector(tiling.alpha);
        if (pairRows_) {
            pipe_->InitBuffer(bufAIn_, 2 * 12288 * inputBytes);
            pipe_->InitBuffer(bufDot_, 2 * 512 * inputBytes);
            pipe_->InitBuffer(bufA32_, 2 * 512 * sizeof(float));
            pipe_->InitBuffer(bufAcc_, 512 * sizeof(float));
            pipe_->InitBuffer(bufWork_, 512 * sizeof(float));
            pipe_->InitBuffer(bufX32_, 64 * sizeof(float));
            pipe_->InitBuffer(bufXIn_, 512 * sizeof(float));
            pipe_->InitBuffer(bufYIn_, 512 * sizeof(float));
            pipe_->InitBuffer(bufScalar_, 512 * sizeof(int32_t));
            pipe_->InitBuffer(bufRedWork_, 512 * sizeof(int32_t));
            if (tiling.incx != 1 || tiling.incy != 1)
                pipe_->InitBuffer(bufWin_, GEMV_SB_ARCH22_WIN_MAX * sizeof(float));
            return true;
        }
        return false;
    }
    __aicore__ inline bool InitPhasePanel(const GemvStridedBatchedTilingData& tiling)
    {
        const uint32_t inputBytes = tiling.dtype == 1 ? 4U : 2U;
        phasePanel_ = tiling.trans && tiling.m >= 15 && tiling.m < 96 && tiling.m % 8 != 0 && tiling.n >= 64 &&
                      tiling.lda == tiling.m && gemv_sb::SupportsScaledVector(tiling.alpha);
        if (phasePanel_) {
            pipe_->InitBuffer(bufAIn_, (8192 + 64) * inputBytes);
            if (inputBytes == 2)
                pipe_->InitBuffer(bufA32_, (8192 + 64) * sizeof(float));
            pipe_->InitBuffer(bufXIn_, 512 * sizeof(float));
            pipe_->InitBuffer(bufX32_, 256 * sizeof(float));
            pipe_->InitBuffer(bufDot_, 8 * 256 * sizeof(float));
            pipe_->InitBuffer(bufWork_, 4096 * sizeof(float));
            pipe_->InitBuffer(bufScalar_, 512 * sizeof(int32_t));
            pipe_->InitBuffer(bufRed_, 512 * sizeof(float));
            pipe_->InitBuffer(tinyMapA_, 512 * sizeof(float));
            pipe_->InitBuffer(tinyMapX_, 512 * sizeof(int32_t));
            pipe_->InitBuffer(bufAcc_, 512 * sizeof(float));
            pipe_->InitBuffer(bufYIn_, 512 * sizeof(float));
            pipe_->InitBuffer(bufRedWork_, 512 * sizeof(int32_t));
            if (tiling.incx != 1 || tiling.incy != 1)
                pipe_->InitBuffer(bufWin_, GEMV_SB_ARCH22_WIN_MAX * sizeof(float));
            return true;
        }
        return false;
    }
    __aicore__ inline bool InitTinyGroup(const GemvStridedBatchedTilingData& tiling)
    {
        const int64_t sx = gemv_sb::IncrementMagnitude(tiling.incx);
        const uint32_t inputBytes = tiling.dtype == 1 ? 4U : 2U;
        const int64_t span = 1 + (int64_t(tiling.m) - 1) * sx;
        tinyGroup_ = tiling.trans && tiling.batchCount >= 32 && gemv_sb::Within(tiling.m, 1, 64) && tiling.n <= 8192 &&
                     tiling.lda == tiling.m && span <= 4096 && tiling.stridex >= span &&
                     uint64_t(tiling.strideA - uint64_t(tiling.m) * tiling.n) * inputBytes <= 0xffffffffULL &&
                     uint64_t(tiling.stridex - span) * inputBytes <= 0xffffffffULL &&
                     gemv_sb::SupportsScaledVector(tiling.alpha);
        if (tinyGroup_) {
            pipe_->InitBuffer(bufAIn_, (4096 + 64) * inputBytes);
            pipe_->InitBuffer(bufX32_, 8192 * inputBytes);

            pipe_->InitBuffer(tinyMapX_, 64 * sizeof(int32_t));
            pipe_->InitBuffer(bufA32_, 4096 * sizeof(float));
            pipe_->InitBuffer(bufDot_, 4096 * sizeof(float));
            if (inputBytes == 2)
                pipe_->InitBuffer(tinyHalf_, 4096 * 2);
            pipe_->InitBuffer(bufRed_, 512 * sizeof(float));
            pipe_->InitBuffer(bufScalar_, 512 * sizeof(int32_t));
            pipe_->InitBuffer(bufAcc_, 512 * sizeof(float));
            pipe_->InitBuffer(bufYIn_, 512 * sizeof(float));
            pipe_->InitBuffer(bufWork_, 512 * sizeof(float));
            pipe_->InitBuffer(bufXIn_, 512 * sizeof(float));
            pipe_->InitBuffer(bufRedWork_, 512 * sizeof(int32_t));
            if (tiling.incy != 1)
                pipe_->InitBuffer(bufWin_, GEMV_SB_ARCH22_WIN_MAX * sizeof(float));
            return true;
        }
        return false;
    }
    __aicore__ inline bool InitShortTranspose(const GemvStridedBatchedTilingData& tiling)
    {
        shortTrans_ = tiling.trans && tiling.m < 8 && tiling.lda <= 64 && tiling.alpha > -64 && tiling.alpha < 64;
        if (shortTrans_) {
            const uint32_t width = tiling.dtype == 1 ? 4 : 2;
            pipe_->InitBuffer(bufAIn_, WIDE_ELEMS * width);
            pipe_->InitBuffer(bufA32_, 2048 * sizeof(float));
            pipe_->InitBuffer(bufDot_, 2048 * width);
            pipe_->InitBuffer(bufX32_, 64 * sizeof(float));
            pipe_->InitBuffer(bufXIn_, 2048 * sizeof(float));
            pipe_->InitBuffer(bufYIn_, 2048 * sizeof(float));
            pipe_->InitBuffer(bufAcc_, 2048 * sizeof(float));
            pipe_->InitBuffer(bufScalar_, 2048 * sizeof(float));
            pipe_->InitBuffer(bufRedWork_, 2048 * sizeof(float));
            if (tiling.incx != 1 || tiling.incy != 1)
                pipe_->InitBuffer(bufWin_, GEMV_SB_ARCH22_WIN_MAX * sizeof(float));
            return true;
        }
        return false;
    }
    __aicore__ inline bool InitNarrowRows(const GemvStridedBatchedTilingData& tiling)
    {
        narrowNormal_ = !tiling.trans && tiling.m <= 32 && tiling.lda <= 64 && tiling.n >= 64 &&
                        tiling.alpha > -64.0f && tiling.alpha < 64.0f;
        if (narrowNormal_) {
            const uint32_t width = tiling.dtype == 1 ? 4 : 2;
            pipe_->InitBuffer(bufAIn_, WIDE_ELEMS * width);
            pipe_->InitBuffer(bufDot_, 2112U * width);
            pipe_->InitBuffer(bufA32_, 2112U * sizeof(float));
            pipe_->InitBuffer(bufXIn_, 2112U * width);
            pipe_->InitBuffer(bufX32_, 2112U * sizeof(float));
            pipe_->InitBuffer(bufRedWork_, 2112U * sizeof(float));
            pipe_->InitBuffer(bufWork_, 2112U * sizeof(float));
            pipe_->InitBuffer(bufRed_, 64U * sizeof(float));
            pipe_->InitBuffer(bufAcc_, 32U * sizeof(float));
            pipe_->InitBuffer(bufYIn_, 32U * sizeof(float));
            pipe_->InitBuffer(bufScalar_, 2112U * sizeof(float));
            if (tiling.incx != 1 || tiling.incy != 1)
                pipe_->InitBuffer(bufWin_, GEMV_SB_ARCH22_WIN_MAX * sizeof(float));
            return true;
        }
        return false;
    }
    __aicore__ inline bool InitWideTranspose(const GemvStridedBatchedTilingData& tiling)
    {
        wideTrans_ =
            tiling.trans && gemv_sb::Within(tiling.m, 8U, 4096U) && tiling.alpha > -64.0f && tiling.alpha < 64.0f;
        if (wideTrans_) {
            const bool single = tiling.dtype == 1;
            pipe_->InitBuffer(bufAIn_, (tiling_.m > 512U ? 2U : 1U) * WIDE_ELEMS * (single ? 4 : 2));
            if (!single)
                pipe_->InitBuffer(bufA32_, WIDE_ELEMS * sizeof(float));
            pipe_->InitBuffer(bufXIn_, single ? 2048U : 8192U);
            pipe_->InitBuffer(bufX32_, 4096U * sizeof(float));
            pipe_->InitBuffer(bufAcc_, 512U * sizeof(float));
            pipe_->InitBuffer(bufYIn_, 512U * sizeof(float));
            pipe_->InitBuffer(bufDot_, 1024U * sizeof(float));
            pipe_->InitBuffer(bufWork_, 1024U * sizeof(float));
            pipe_->InitBuffer(bufRedWork_, 2048U * sizeof(float));
            if (tiling.incx != 1 || tiling.incy != 1)
                pipe_->InitBuffer(bufWin_, GEMV_SB_ARCH22_WIN_MAX * sizeof(float));
            return true;
        }
        return false;
    }
    __aicore__ inline void InitDefaultBuffers(const GemvStridedBatchedTilingData& tiling)
    {
        InitVectorBuffers();
        if (tiling_.incx != 1 || tiling_.incy != 1) {
            pipe_->InitBuffer(bufWin_, GEMV_SB_ARCH22_WIN_MAX * sizeof(float));
        }
    }
    template <typename I, typename O>
    __aicore__ inline void ScatterCompactResult(
        GlobalTensor<O>& y, uint32_t words, int64_t yoff, uint64_t b, uint32_t count)
    {
        const uint32_t m = tiling_.m;
        const uint32_t k = tiling_.n;
        auto raw = bufAIn_.Get<I>();
        auto weights = bufX32_.Get<float>();
        auto bcast = bufScalar_.Get<float>();
        auto out = bufYIn_.Get<O>();
        auto acc = bufAcc_.Get<float>();
        BrcbRepeatParams rep{1, 8};
        Brcb(bcast, weights, count * k / 8, rep);
        PipeBarrier<PIPE_V>();
        gemv_sb::WaitPipe<HardEvent::MTE2_V>(*pipe_);
        auto mat = raw.template ReinterpretCast<float>();
        if constexpr (sizeof(I) == 2) {
            mat = bufA32_.Get<float>();
            CastToFloat(mat, raw, count * words);
        }
        BinaryRepeatParams op{1, 1, 0, uint8_t(m / 8), uint8_t(m / 8), 1};
        for (uint32_t row = 0; row < m; row += 64)
            Mul(mat[row], mat[row], bcast, m - row < 64 ? m - row : 64, count * k, op);
        PipeBarrier<PIPE_V>();
        for (uint32_t c = 0; c < count; ++c) {
            auto val = mat[c * words];
            for (uint32_t dist = k / 2; dist; dist /= 2) {
                Add(val, val, val[dist * m], dist * m);
                PipeBarrier<PIPE_V>();
            }
            auto result = val;
            const int64_t sy = (b + c) * tiling_.stridey + yoff;
            if (tiling_.beta != 0) {
                InitYAcc<I, O>(y, sy, 0, m, acc);
                Axpy(acc, val, tiling_.alpha, m);
                result = acc;
            } else if (tiling_.alpha != 1) {
                Muls(acc, val, tiling_.alpha, m);
                result = acc;
            }
            PipeBarrier<PIPE_V>();
            CastFromFloat(out, result, m);
            StoreStridedVec(y, sy, tiling_.incy, 0, m, out);
        }
        gemv_sb::WaitPipe<HardEvent::V_MTE2>(*pipe_);
    }
    template <typename I, typename O>
    __aicore__ inline void GatherCompactNormalBatch(
        GlobalTensor<I>& a, GlobalTensor<I>& x, GlobalTensor<O>& y, uint32_t words, uint32_t group,
        DataCopyPadExtParams<I>& pad, int64_t xoff, int64_t yoff)
    {
        const uint32_t k = tiling_.n;
        auto raw = bufAIn_.Get<I>();
        auto input = bufXIn_.Get<I>();
        auto weights = bufX32_.Get<float>();
        const uint64_t span = 1 + uint64_t(k - 1) * uint64_t(gemv_sb::IncrementMagnitude(tiling_.incx));
        constexpr uint32_t align = 32 / sizeof(I);
        const uint32_t pitch = (span + align - 1) / align * align;
        const bool packed = span <= 1024 && tiling_.stridex >= int64_t(span) &&
                            uint64_t(tiling_.stridex - span) * sizeof(I) <= 0xffffffffULL;
        auto index = bufDot_.Get<int32_t>();
        auto gathered = bufWork_.Get<I>();
        if (packed) {
            for (uint32_t j = 0; j < group; ++j)
                ArithProgression(
                    index[j * k], int32_t((j * pitch + xoff) * sizeof(I)), int32_t(tiling_.incx * int32_t(sizeof(I))),
                    k);
            PipeBarrier<PIPE_V>();
        }
        for (uint64_t b = GetBlockIdx() * group; b < tiling_.batchCount; b += GetBlockNum() * group) {
            const uint32_t count = tiling_.batchCount - b < group ? tiling_.batchCount - b : group;
            DataCopyExtParams cp{
                uint16_t(count), uint32_t(words * sizeof(I)), uint32_t((tiling_.strideA - words) * sizeof(I)), 0, 0};
            DataCopyPad(raw, a[b * tiling_.strideA], cp, pad);
            if (packed) {
                DataCopyExtParams cx{
                    uint16_t(count), uint32_t(span * sizeof(I)), uint32_t((tiling_.stridex - span) * sizeof(I)), 0, 0};
                DataCopyPad(input, x[b * tiling_.stridex], cx, pad);
                gemv_sb::WaitPipe<HardEvent::MTE2_V>(*pipe_);
                using Lane = std::conditional_t<sizeof(I) == 2, half, float>;
                Gather(
                    gathered.template ReinterpretCast<Lane>(), input.template ReinterpretCast<Lane>(),
                    index.template ReinterpretCast<uint32_t>(), 0, count * k);
                PipeBarrier<PIPE_V>();
                CastToFloat(weights, gathered, count * k);
            } else {
                for (uint32_t j = 0; j < count; ++j) {
                    LoadStridedVec(x, (b + j) * tiling_.stridex + xoff, tiling_.incx, 0, k, input);
                    auto dst = weights[j * k];
                    CastToFloat(dst, input, k);
                    gemv_sb::WaitPipe<HardEvent::V_MTE2>(*pipe_);
                }
            }
            ScatterCompactResult<I, O>(y, words, yoff, b, count);
        }
    }

    template <typename I, typename O>
    __aicore__ inline void BuildCompactNormalOffsets(
        GlobalTensor<I>& a, GlobalTensor<I>& x, GlobalTensor<O>& y, uint32_t words, uint32_t group)
    {
        const uint32_t m = tiling_.m;
        const uint32_t k = tiling_.n;
        DataCopyPadExtParams<I> pad{false, 0, 0, static_cast<I>(0)};
        const int64_t xoff = tiling_.incx < 0 ? (int64_t(1) - k) * tiling_.incx : 0;
        const int64_t yoff = tiling_.incy < 0 ? (int64_t(1) - m) * tiling_.incy : 0;
        GatherCompactNormalBatch<I, O>(a, x, y, words, group, pad, xoff, yoff);
    }
    template <typename I, typename O>
    __aicore__ inline void CompactNormal(GlobalTensor<I>& a, GlobalTensor<I>& x, GlobalTensor<O>& y)
    {
        const uint32_t m = tiling_.m;
        const uint32_t k = tiling_.n;
        const uint32_t words = m * k;
        const uint32_t group = words <= 2048 && k <= 32 ? 4 : 1;
        BuildCompactNormalOffsets<I, O>(a, x, y, words, group);
    }
    template <typename I, typename O>
    __aicore__ inline void WriteGroupedRowSlice(
        GlobalTensor<O>& y, LocalTensor<float>& values, uint64_t b, uint32_t count, LocalTensor<I>& typed)
    {
        using InputLane = std::conditional_t<sizeof(I) == 2, half, float>;
        using OutputLane = std::conditional_t<sizeof(O) == 2, half, float>;
        const uint32_t m = tiling_.m;
        const uint32_t k = tiling_.n;
        auto ia = bufAIn_.Get<I>();
        auto rowIndex = bufScalar_.Get<int32_t>();
        auto gathered = bufDot_.Get<InputLane>();
        auto weights = bufX32_.Get<float>();
        auto sums = bufRed_.Get<float>();
        auto out = bufYIn_.Get<O>();
        auto staged = bufWork_.Get<OutputLane>();
        CastToFloat(weights, typed, count * k);
        const uint8_t dist = k / 8;
        BinaryRepeatParams rep{1, 1, 1, dist, dist, dist};
        for (uint32_t row = 0; row < m; ++row) {
            Gather(
                gathered, ia.template ReinterpretCast<InputLane>(), rowIndex.template ReinterpretCast<uint32_t>(),
                0, count * k);
            PipeBarrier<PIPE_V>();
            if constexpr (sizeof(I) == 4)
                values = gathered.template ReinterpretCast<float>();
            else
                CastToFloat(values, typed, count * k);
            Mul(values, values, weights, count * k);
            PipeBarrier<PIPE_V>();
            for (uint32_t off = 64; off < k; off += 64) {
                Add(values, values, values[off], 64, count, rep);
                PipeBarrier<PIPE_V>();
            }
            WholeReduceSum(sums, values, 64, count, 1, 1, dist);
            PipeBarrier<PIPE_V>();
            if (tiling_.alpha != 1) {
                Muls(sums, sums, tiling_.alpha, count);
                PipeBarrier<PIPE_V>();
            }
            CastFromFloat(out, sums, count);
            BrcbRepeatParams broadcast{1, 8};
            Brcb(staged, out.template ReinterpretCast<OutputLane>(), 1, broadcast);
            const int64_t dest =
                b * tiling_.stridey + int64_t(tiling_.incy < 0 ? int64_t(row) - m + 1 : row) * tiling_.incy;
            DataCopyExtParams cy{uint16_t(count), sizeof(O), 0, uint32_t((tiling_.stridey - 1) * sizeof(O)), 0};
            gemv_sb::WaitPipe<HardEvent::V_MTE3>(*pipe_);
            DataCopyPad(y[dest], staged.template ReinterpretCast<O>(), cy);
            gemv_sb::WaitPipe<HardEvent::MTE3_V>(*pipe_);
            Adds(rowIndex, rowIndex, int32_t(sizeof(I)), count * k);
            PipeBarrier<PIPE_V>();
        }
    }

    template <typename I, typename O>
    __aicore__ inline void StoreGroupedRows(
        GlobalTensor<O>& y, LocalTensor<float>& values, uint64_t b, uint32_t count)
    {
        using InputLane = std::conditional_t<sizeof(I) == 2, half, float>;
        const uint32_t m = tiling_.m;
        auto gathered = bufDot_.Get<InputLane>();
        PipeBarrier<PIPE_V>();
        auto typed = gathered.template ReinterpretCast<I>();
        WriteGroupedRowSlice<I, O>(y, values, b, count, typed);
        gemv_sb::WaitPipe<HardEvent::V_MTE2>(*pipe_);
    }
    template <typename I, typename O>
    __aicore__ inline void GroupedRows(GlobalTensor<I>& a, GlobalTensor<I>& x, GlobalTensor<O>& y)
    {
        const uint32_t group = tiling_.groupedBatchWidth;
        constexpr uint32_t align = 32 / sizeof(I);
        using InputLane = std::conditional_t<sizeof(I) == 2, half, float>;
        const uint32_t m = tiling_.m;
        const uint32_t k = tiling_.n;
        const uint32_t span = 1 + (k - 1) * uint32_t(tiling_.incx > 0 ? tiling_.incx : -tiling_.incx);
        const uint32_t xPitch = (span + align - 1) / align * align;
        auto ia = bufAIn_.Get<I>();
        auto ix = bufXIn_.Get<I>();
        auto rowIndex = bufScalar_.Get<int32_t>();
        auto xIndex = bufRedWork_.Get<int32_t>();
        auto gathered = bufDot_.Get<InputLane>();
        auto values = bufAcc_.Get<float>();
        for (uint32_t lane = 0; lane < group; ++lane) {
            int32_t first = int32_t(lane * xPitch + (tiling_.incx < 0 ? span - 1 : 0));
            ArithProgression(xIndex[lane * k], first * int32_t(sizeof(I)), tiling_.incx * int32_t(sizeof(I)), k);
        }
        PipeBarrier<PIPE_V>();
        for (uint64_t b = uint64_t(GetBlockIdx()) * group; b < tiling_.batchCount;
             b += uint64_t(GetBlockNum()) * group) {
            const uint32_t count = tiling_.batchCount - b < group ? tiling_.batchCount - b : group;
            DataCopyExtParams ca{
                uint16_t(count), uint32_t(m * k * sizeof(I)), uint32_t((tiling_.strideA - m * k) * sizeof(I)), 0, 0};
            DataCopyExtParams cx{
                uint16_t(count), uint32_t(span * sizeof(I)), uint32_t((tiling_.stridex - span) * sizeof(I)), 0, 0};
            DataCopyPadExtParams<I> pad{false, 0, 0, static_cast<I>(0)};
            DataCopyPad(ia, a[b * tiling_.strideA], ca, pad);
            DataCopyPad(ix, x[b * tiling_.stridex], cx, pad);
            ArithProgression(rowIndex, 0, int32_t(m * sizeof(I)), count * k);
            gemv_sb::WaitPipe<HardEvent::MTE2_V>(*pipe_);
            PipeBarrier<PIPE_V>();
            Gather(
                gathered, ix.template ReinterpretCast<InputLane>(), xIndex.template ReinterpretCast<uint32_t>(), 0,
                count * k);
            StoreGroupedRows<I, O>(y, values, b, count);
        }
    }
    template <typename O>
    __aicore__ inline void StoreScalarBatch(GlobalTensor<O>& y, uint64_t b, uint32_t count)
    {
        auto sums = bufRed_.Get<float>();
        auto out = bufYIn_.Get<O>();
        auto staging = bufWork_.Get<O>();
        auto gy = bufAcc_.Get<float>();
        auto yi = bufRedWork_.Get<int32_t>();
        PipeBarrier<PIPE_V>();
        if (tiling_.alpha != 1)
            Muls(sums, sums, tiling_.alpha, count);
        if (tiling_.beta != 0) {
            using Lane = std::conditional_t<sizeof(O) == 2, half, float>;
            Gather(
                out.template ReinterpretCast<Lane>(), staging.template ReinterpretCast<Lane>(),
                yi.template ReinterpretCast<uint32_t>(), 0, count);
            PipeBarrier<PIPE_V>();
            CastToFloat(gy, out, count);
            Axpy(sums, gy, tiling_.beta, count);
        }
        PipeBarrier<PIPE_V>();
        CastFromFloat(out, sums, count);
        if (tiling_.stridey == 1) {
            DataCopyExtParams cp{1, uint32_t(count * sizeof(O)), 0, 0, 0};
            gemv_sb::WaitPipe<HardEvent::V_MTE3>(*pipe_);
            DataCopyPad(y[b], out, cp);
        } else {
            using Lane = std::conditional_t<sizeof(O) == 2, half, float>;
            BrcbRepeatParams rep{1, 8};
            Brcb(
                staging.template ReinterpretCast<Lane>(), out.template ReinterpretCast<Lane>(), (count + 7) / 8,
                rep);
            gemv_sb::WaitPipe<HardEvent::V_MTE3>(*pipe_);
            DataCopyExtParams cp{
                static_cast<uint16_t>(count), sizeof(O), 0, uint32_t((tiling_.stridey - 1) * sizeof(O)), 0};
            DataCopyPad(y[b * tiling_.stridey], staging, cp);
        }
        gemv_sb::WaitPipe<HardEvent::MTE3_V>(*pipe_);
        gemv_sb::WaitPipe<HardEvent::MTE3_MTE2>(*pipe_);
        gemv_sb::WaitPipe<HardEvent::V_MTE2>(*pipe_);
    }
    template <typename I, typename O>
    __aicore__ inline void StoreScalarBatchOutput(
        GlobalTensor<I>& a, GlobalTensor<I>& x, GlobalTensor<O>& y, uint32_t k, uint32_t pitch, uint32_t span,
        uint32_t group, LocalTensor<float>& mat)
    {
        auto ia = bufAIn_.Get<I>();
        auto ix = bufXIn_.Get<I>();
        auto index = bufScalar_.Get<int32_t>();
        auto vx = bufX32_.Get<float>();
        auto terms = bufDot_.Get<float>();
        auto sums = bufRed_.Get<float>();
        auto staging = bufWork_.Get<O>();
        for (uint64_t b = uint64_t(GetBlockIdx()) * group; b < tiling_.batchCount;
             b += uint64_t(GetBlockNum()) * group) {
            const uint32_t count = tiling_.batchCount - b < group ? tiling_.batchCount - b : group;
            DataCopyExtParams ca{
                static_cast<uint16_t>(count), uint32_t(k * sizeof(I)), uint32_t((tiling_.strideA - k) * sizeof(I)), 0,
                0};
            DataCopyExtParams cx{
                static_cast<uint16_t>(count), uint32_t(span * sizeof(I)),
                uint32_t((tiling_.stridex - span) * sizeof(I)), 0, 0};
            DataCopyPadExtParams<I> pi{false, 0, 0, static_cast<I>(0)};
            DataCopyPad(ia, a[b * tiling_.strideA], ca, pi);
            DataCopyPad(ix, x[b * tiling_.stridex], cx, pi);
            DataCopyExtParams cy{
                static_cast<uint16_t>(count), sizeof(O), uint32_t((tiling_.stridey - 1) * sizeof(O)), 0, 0};
            DataCopyPadExtParams<O> po{false, 0, 0, static_cast<O>(0)};
            if (tiling_.beta != 0)
                DataCopyPad(staging, y[b * tiling_.stridey], cy, po);
            gemv_sb::WaitPipe<HardEvent::MTE2_V>(*pipe_);
            if constexpr (sizeof(I) == 4) {
                mat = ia.template ReinterpretCast<float>();
                Gather(
                    vx, ix.template ReinterpretCast<float>(), index.template ReinterpretCast<uint32_t>(), 0,
                    count * pitch);
            } else {
                auto h = terms.template ReinterpretCast<half>();
                auto t = h.template ReinterpretCast<I>();
                Gather(
                    h, ix.template ReinterpretCast<half>(), index.template ReinterpretCast<uint32_t>(), 0,
                    count * pitch);
                CastToFloat(mat, ia, count * pitch);
                CastToFloat(vx, t, count * pitch);
            }
            PipeBarrier<PIPE_V>();
            Mul(terms, mat, vx, count * pitch);
            PipeBarrier<PIPE_V>();
            WholeReduceSum(sums, terms, k, count, 1, 1, pitch / 8);
            StoreScalarBatch<O>(y, b, count);
        }
    }
    template <typename I, typename O>
    __aicore__ inline void ScalarBatch(GlobalTensor<I>& a, GlobalTensor<I>& x, GlobalTensor<O>& y)
    {
        const uint32_t k = tiling_.trans ? tiling_.m : tiling_.n;
        constexpr uint32_t align = 32 / sizeof(I);
        const uint32_t pitch = (k + align - 1) / align * align;
        const uint32_t span = 1 + (k - 1) * uint32_t(tiling_.incx > 0 ? tiling_.incx : -tiling_.incx);
        const uint32_t xPitch = (span + align - 1) / align * align;
        const uint32_t group = tiling_.batchCount <= GetBlockNum() * 8 ? 8 : 16;
        auto index = bufScalar_.Get<int32_t>();
        auto mat = bufA32_.Get<float>();
        auto yi = bufRedWork_.Get<int32_t>();
        Duplicate(index, int32_t(0), group * pitch);
        PipeBarrier<PIPE_V>();
        for (uint32_t i = 0; i < group; ++i) {
            const int32_t first = int32_t(i * xPitch + (tiling_.incx < 0 ? span - 1 : 0));
            ArithProgression(
                index[i * pitch], first * int32_t(sizeof(I)), int32_t(tiling_.incx) * int32_t(sizeof(I)), k);
        }
        ArithProgression(yi, 0, 32, group);
        PipeBarrier<PIPE_V>();
        StoreScalarBatchOutput<I, O>(a, x, y, k, pitch, span, group, mat);
    }
    template <typename I, typename O>
    __aicore__ inline void ReducePhasePanel(
        GlobalTensor<O>& y, uint32_t pitch, uint32_t group, LocalTensor<float>& mat, uint32_t batch, uint32_t first,
        uint32_t cols)
    {
        const uint32_t m = tiling_.m;
        const uint32_t n = tiling_.n;
        auto shifted = bufDot_.Get<float>();
        auto prod = bufWork_.Get<float>();
        auto order = bufScalar_.Get<int32_t>();
        auto sums = bufRed_.Get<float>();
        auto partial = tinyMapA_.Get<float>();
        auto flat = tinyMapA_.Get<float>();
        auto res = bufAcc_.Get<float>();
        auto out = bufYIn_.Get<O>();
        for (uint32_t h = 0; h < 8 && h < cols; ++h) {
            const uint32_t repeats = (cols - h + 7) / 8;
            const uint32_t start = (h * m) / 8 * 8;
            const uint32_t lead = h * m % 8;
            const uint32_t end = lead + m;
            BinaryRepeatParams rep{1, 1, 1, static_cast<uint8_t>(pitch / 8), static_cast<uint8_t>(m), 0};
            for (uint32_t off = 0; off < end; off += 64) {
                const uint32_t hi = end - off < 64 ? end - off : 64;
                const uint32_t lo = off == 0 ? lead : 0;
                uint64_t mask[2] = {(hi == 64 ? ~uint64_t(0) : (uint64_t(1) << hi) - 1) & (~uint64_t(0) << lo), 0};
                Mul(prod[off], mat[start + off], shifted[h * pitch + off], mask, repeats, rep);
                PipeBarrier<PIPE_V>();
                auto dst = off ? partial : sums[h * group];
                WholeReduceSum(dst, prod[off], mask, repeats, 1, 1, pitch / 8);
                PipeBarrier<PIPE_V>();
                if (off) {
                    Add(sums[h * group], sums[h * group], partial, repeats);
                    PipeBarrier<PIPE_V>();
                }
            }
        }
        Gather(flat, sums, order.template ReinterpretCast<uint32_t>(), 0, cols);
        PipeBarrier<PIPE_V>();
        const int64_t sy =
            int64_t(batch) * tiling_.stridey + (tiling_.incy < 0 ? (int64_t(1) - n) * tiling_.incy : 0);
        auto value = flat;
        if (tiling_.beta != 0) {
            InitYAcc<I, O>(y, sy, first, cols, res);
            Axpy(res, flat, tiling_.alpha, cols);
            value = res;
        } else if (tiling_.alpha != 1)
            Muls(flat, flat, tiling_.alpha, cols);
        PipeBarrier<PIPE_V>();
        CastFromFloat(out, value, cols);
        StoreStridedVec(y, sy, tiling_.incy, first, cols, out);
        gemv_sb::WaitPipe<HardEvent::V_MTE2>(*pipe_);
    }
    template <typename I>
    __aicore__ inline void LoadPhaseInputVector(
        GlobalTensor<I>& x, uint32_t pitch, int64_t& lastBatch, uint32_t batch)
    {
        const uint32_t m = tiling_.m;
        auto lane = bufX32_.Get<float>();
        auto sxIn = bufXIn_.Get<I>();
        auto shifted = bufDot_.Get<float>();
        auto prod = bufWork_.Get<float>();
        auto map = tinyMapX_.Get<int32_t>();
        if (lastBatch != batch) {
            const int64_t base =
                int64_t(batch) * tiling_.stridex + (tiling_.incx < 0 ? (int64_t(1) - m) * tiling_.incx : 0);
            LoadStridedVec(x, base, tiling_.incx, 0, m, sxIn);
            CastToFloat(lane, sxIn, m);
            for (uint32_t h = 0; h < 8; ++h) {
                const uint32_t lead = (h * m) % 8;
                ArithProgression(map, -int32_t(lead), int32_t(1), pitch);
                PipeBarrier<PIPE_V>();
                auto mf = prod;
                Cast(mf, map, RoundMode::CAST_NONE, pitch);
                PipeBarrier<PIPE_V>();
                Maxs(mf, mf, 0.0f, pitch);
                PipeBarrier<PIPE_V>();
                Mins(mf, mf, float(int32_t(m) - 1), pitch);
                PipeBarrier<PIPE_V>();
                Cast(map, mf, RoundMode::CAST_RINT, pitch);
                PipeBarrier<PIPE_V>();
                Muls(map, map, int32_t(4), pitch);
                PipeBarrier<PIPE_V>();
                Gather(shifted[h * pitch], lane, map.template ReinterpretCast<uint32_t>(), 0, pitch);
                PipeBarrier<PIPE_V>();
            }
            lastBatch = batch;
        }
    }

    template <typename I, typename O>
    __aicore__ inline void BuildPhasePanelOffsets(
        GlobalTensor<I>& a, GlobalTensor<I>& x, GlobalTensor<O>& y, uint32_t pitch, uint32_t colsCap, uint32_t group,
        uint32_t panels, LocalTensor<float>& mat)
    {
        const uint32_t m = tiling_.m;
        const uint32_t n = tiling_.n;
        auto raw = bufAIn_.Get<I>();
        PipeBarrier<PIPE_V>();
        int64_t lastBatch = -1;
        DataCopyPadExtParams<I> pad{false, 0, 0, static_cast<I>(0)};
        for (uint64_t job = GetBlockIdx(); job < uint64_t(tiling_.batchCount) * panels; job += GetBlockNum()) {
            const uint32_t batch = job / panels;
            const uint32_t first = (job % panels) * colsCap;
            const uint32_t cols = n - first < colsCap ? n - first : colsCap;
            LoadPhaseInputVector<I>(x, pitch, lastBatch, batch);
            const uint32_t length = cols * m;
            DataCopyExtParams cp{1, length * uint32_t(sizeof(I)), 0, 0, 0};
            DataCopyPad(raw, a[uint64_t(batch) * tiling_.strideA + uint64_t(first) * m], cp, pad);
            gemv_sb::WaitPipe<HardEvent::MTE2_V>(*pipe_);
            if constexpr (sizeof(I) == 2)
                CastToFloat(mat, raw, length);
            ReducePhasePanel<I, O>(y, pitch, group, mat, batch, first, cols);
        }
    }
    template <typename I, typename O>
    __aicore__ inline void PhasePanel(GlobalTensor<I>& a, GlobalTensor<I>& x, GlobalTensor<O>& y)
    {
        const uint32_t m = tiling_.m;
        const uint32_t n = tiling_.n;
        const uint32_t pitch = ((m + 7 + 7) / 8) * 8;
        const uint32_t fit = (8192 / m) / 8 * 8;
        const uint32_t colsCap = fit < 256 ? fit : 256;
        const uint32_t group = (colsCap / 8 + 7) / 8 * 8;
        const uint32_t panels = (n + colsCap - 1) / colsCap;
        auto raw = bufAIn_.Get<I>();
        auto mat = raw.template ReinterpretCast<float>();
        if constexpr (sizeof(I) == 2)
            mat = bufA32_.Get<float>();
        auto prod = bufWork_.Get<float>();
        auto map = tinyMapX_.Get<int32_t>();
        auto order = bufScalar_.Get<int32_t>();
        // Undo the phase-major order after reducing each group of columns.
        CreateVecIndex(map, 0, colsCap);
        PipeBarrier<PIPE_V>();
        ShiftRight(order, map, int32_t(3), colsCap);
        PipeBarrier<PIPE_V>();
        Muls(prod.template ReinterpretCast<int32_t>(), order, int32_t(8), colsCap);
        PipeBarrier<PIPE_V>();
        Sub(map, map, prod.template ReinterpretCast<int32_t>(), colsCap);
        PipeBarrier<PIPE_V>();
        Muls(map, map, int32_t(group), colsCap);
        PipeBarrier<PIPE_V>();
        Add(order, order, map, colsCap);
        PipeBarrier<PIPE_V>();
        Muls(order, order, int32_t(4), colsCap);
        BuildPhasePanelOffsets<I, O>(a, x, y, pitch, colsCap, group, panels, mat);
    }
    template <typename I, typename O>
    __aicore__ inline void ComputeTinyPanel(
        GlobalTensor<O>& y, uint32_t pitch, uint32_t batch, uint32_t first, uint32_t cols, uint32_t len,
        LocalTensor<float>& mat)
    {
        const uint32_t m = tiling_.m;
        const uint32_t n = tiling_.n;
        auto raw = bufAIn_.Get<I>();
        auto xIn = bufX32_.Get<I>();
        auto xFloat = bufDot_.Get<float>();
        auto index = tinyMapX_.Get<int32_t>();
        auto sums = bufRed_.Get<float>();
        auto acc = bufAcc_.Get<float>();
        auto out = bufYIn_.Get<O>();
        if constexpr (std::is_same_v<I, float>) {
            mat = raw.template ReinterpretCast<float>();
            Gather(xFloat, xIn.template ReinterpretCast<float>(), index.template ReinterpretCast<uint32_t>(), 0, m);
        } else {
            auto gathered = tinyHalf_.Get<half>();
            Gather(
                gathered, xIn.template ReinterpretCast<half>(), index.template ReinterpretCast<uint32_t>(), 0, m);
            CastToFloat(mat, raw, len);
            PipeBarrier<PIPE_V>();
            auto typed = gathered.template ReinterpretCast<I>();
            CastToFloat(xFloat, typed, m);
        }
        PipeBarrier<PIPE_V>();
        const uint8_t dist = pitch / 8;
        BinaryRepeatParams rep{1, 1, 1, dist, dist, 0};
        for (uint32_t col = 0; col < cols; col += 128) {
            const uint32_t count = cols - col < 128 ? cols - col : 128;
            auto v = mat[col * pitch];
            Mul(v, v, xFloat, m, count, rep);
            PipeBarrier<PIPE_V>();
            WholeReduceSum(sums[col], v, m, count, 1, 1, dist);
        }
        PipeBarrier<PIPE_V>();
        auto value = sums;
        const int64_t sy =
            int64_t(batch) * tiling_.stridey + (tiling_.incy < 0 ? (int64_t(1) - n) * tiling_.incy : 0);
        if (tiling_.beta != 0) {
            InitYAcc<I, O>(y, sy, first, cols, acc);
            Axpy(acc, sums, tiling_.alpha, cols);
            value = acc;
        } else if (tiling_.alpha != 1) {
            Muls(sums, sums, tiling_.alpha, cols);
        }
        PipeBarrier<PIPE_V>();
        CastFromFloat(out, value, cols);
        StoreStridedVec(y, sy, tiling_.incy, first, cols, out);
    }

    template <typename I, typename O>
    __aicore__ inline void StoreTinyGroup(
        GlobalTensor<O>& y, uint32_t pitch, uint32_t batch, uint32_t first, uint32_t cols, uint32_t len)
    {
        const uint32_t m = tiling_.m;
        const uint32_t n = tiling_.n;
        gemv_sb::WaitPipe<HardEvent::MTE2_V>(*pipe_);
        auto mat = bufA32_.Get<float>();
        ComputeTinyPanel<I, O>(y, pitch, batch, first, cols, len, mat);
        gemv_sb::WaitPipe<HardEvent::V_MTE2>(*pipe_);
    }
    template <typename I, typename O>
    __aicore__ inline void TinyGroup(GlobalTensor<I>& a, GlobalTensor<I>& x, GlobalTensor<O>& y)
    {
        constexpr uint32_t align = 32 / sizeof(I);
        const uint32_t m = tiling_.m;
        const uint32_t n = tiling_.n;
        const uint32_t pitch = (m + align - 1) / align * align;
        const uint32_t colsCap = 4096 / pitch < 256 ? 4096 / pitch : 256;
        const uint32_t panels = (n + colsCap - 1) / colsCap;
        auto raw = bufAIn_.Get<I>();
        auto xIn = bufX32_.Get<I>();
        auto index = tinyMapX_.Get<int32_t>();
        const uint32_t sx = tiling_.incx > 0 ? tiling_.incx : -tiling_.incx;
        const uint32_t span = (m - 1) * sx + 1;
        ArithProgression(
            index, tiling_.incx > 0 ? 0 : int32_t(span - 1) * int32_t(sizeof(I)),
            int32_t(tiling_.incx) * int32_t(sizeof(I)), m);
        PipeBarrier<PIPE_V>();
        DataCopyPadExtParams<I> pad{false, 0, 0, static_cast<I>(0)};
        for (uint64_t job = GetBlockIdx(); job < uint64_t(tiling_.batchCount) * panels; job += GetBlockNum()) {
            const uint32_t batch = job / panels;
            const uint32_t first = (job % panels) * colsCap;
            const uint32_t cols = (n - first < colsCap ? n - first : colsCap);
            const uint32_t len = cols * pitch;
            DataCopyExtParams ca{static_cast<uint16_t>(cols), m * uint32_t(sizeof(I)), 0, 0, 0};
            DataCopyExtParams cx{1, span * uint32_t(sizeof(I)), 0, 0, 0};
            DataCopyPad(raw, a[uint64_t(batch) * tiling_.strideA + uint64_t(first) * m], ca, pad);
            DataCopyPad(xIn, x[uint64_t(batch) * tiling_.stridex], cx, pad);
            StoreTinyGroup<I, O>(y, pitch, batch, first, cols, len);
        }
    }
    template <typename TIn, typename TOut>
    __aicore__ inline void PrefetchStripGroups(
        GlobalTensor<TIn>& aGm, GlobalTensor<TIn>& xGm, GlobalTensor<TOut>& yGm)
    {
        const uint32_t yCount = tiling_.trans ? tiling_.n : tiling_.m;
        const int64_t negOffX = VectorOrigin(tiling_.trans ? tiling_.m : tiling_.n, tiling_.incx);
        const int64_t negOffY = VectorOrigin(yCount, tiling_.incy);
        const uint32_t groups = (yCount + 7U) / 8U;
        const uint64_t total = uint64_t(groups) * tiling_.batchCount;
        uint64_t pos = total * blockIdx_ / tiling_.usedCoreNum;
        const uint64_t end = total * (blockIdx_ + 1) / tiling_.usedCoreNum;
        while (pos < end) {
            const uint64_t batch = pos / groups;
            const uint32_t group = pos % groups;
            const uint32_t count = (end - pos < groups - group) ? uint32_t(end - pos) : groups - group;
            firstOutput_ = group * 8U;
            endOutput_ = (group + count) * 8U < yCount ? (group + count) * 8U : yCount;
            StripLong<true>(
                aGm, xGm, yGm, batch * tiling_.strideA, batch * tiling_.stridex + negOffX,
                batch * tiling_.stridey + negOffY);
            pos += count;
        }
    }
    template <typename TIn, typename TOut>
    __aicore__ inline bool ProcessWholeBatch(
        GlobalTensor<TIn>& aGm, GlobalTensor<TIn>& xGm, GlobalTensor<TOut>& yGm)
    {
        if (bundle_) {
            Bundle(aGm, xGm, yGm);
            return true;
        }
        if constexpr (std::is_same_v<TIn, bfloat16_t> && std::is_same_v<TOut, bfloat16_t>) {
            if (nativeBfWindow_) {
                BFShort(aGm, xGm, yGm);
                return true;
            }
        }
        if (packedIO_) {
            PackedSmall(aGm, xGm, yGm);
            return true;
        }
        if (compactNormal_) {
            CompactNormal(aGm, xGm, yGm);
            return true;
        }
        if (groupedRows_) {
            GroupedRows(aGm, xGm, yGm);
            return true;
        }
        if (shortFlat_) {
            RunShortReduction<ShortPanelLayout::Flat>(aGm, xGm, yGm);
            return true;
        }
        if (compactBatch_) {
            CompactBatch(aGm, xGm, yGm);
            return true;
        }
        if (stripLong_ && tiling_.prefetchLongPanels) {
            PrefetchStripGroups(aGm, xGm, yGm);
            return true;
        }
        if (scalarBatch_) {
            ScalarBatch(aGm, xGm, yGm);
            return true;
        }
        if (phasePanel_) {
            PhasePanel(aGm, xGm, yGm);
            return true;
        }
        if (tinyGroup_) {
            TinyGroup(aGm, xGm, yGm);
            return true;
        }
        return false;
    }
    template <typename TIn, typename TOut>
    __aicore__ inline void ProcessTyped()
    {
        GlobalTensor<TIn> aGm;
        GlobalTensor<TIn> xGm;
        GlobalTensor<TOut> yGm;
        BindVectorInputs(aGm, xGm, yGm);
        if (!tiling_.trans && tiling_.n >= 1024 && tiling_.m <= 256 && tiling_.incx <= -64 &&
            tiling_.batchCount >= 64 && tiling_.strideA >= int64_t(tiling_.lda) * tiling_.n) {
            xGm.template SetL2CacheHint<CacheRwMode::READ>(CacheMode::CACHE_MODE_DISABLE);
            aGm.template SetL2CacheHint<CacheRwMode::READ>(CacheMode::CACHE_MODE_DISABLE);
        }
        if (!ProcessWholeBatch(aGm, xGm, yGm)) {
            RunVectorSlices(aGm, xGm, yGm);
        }
    }
    bool active_ = false;
    TBuf<TPosition::VECCALC> tinyMapA_;
    TBuf<TPosition::VECCALC> tinyMapX_;
    TBuf<TPosition::VECCALC> tinyHalf_;
    bool nativeBfWindow_ = false;
    bool packedIO_ = false;
    bool groupedRows_ = false;
    bool bundle_ = false;
    bool scalarBatch_ = false;
    bool phasePanel_ = false;
    bool tinyGroup_ = false;
};
} // namespace
} // namespace gemv_sb::device

using namespace gemv_sb::device;

extern "C" __global__ __aicore__ void gemv_strided_batched_kernel_impl(
    GM_ADDR a, GM_ADDR x, GM_ADDR y, GemvStridedBatchedTilingData tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    GemvSbVectorKernel op;
    op.Init(a, x, y, tiling, &pipe);
    op.Process();
}

void LaunchVectorKernel(
    uint32_t blocks, void* stream, uint8_t* a, uint8_t* x, uint8_t* y, const GemvStridedBatchedTilingData& t)
{
    gemv_strided_batched_kernel_impl<<<blocks, nullptr, stream>>>(a, x, y, t);
}
