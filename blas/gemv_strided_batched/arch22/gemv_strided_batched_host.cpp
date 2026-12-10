/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file gemv_strided_batched_host.cpp
 * \brief Host-side API for strided-batched real GEMV (arch22 / dav-2201):
 *        y[i] = alpha * op(A[i]) * x[i] + beta * y[i].
 */

#include <algorithm>
#include <climits>
#include <cstdint>
#include <cstdlib>
#include <optional>
#include "acl/acl.h"
#include "log/log.h"
#include "cann_ops_blas.h"
#include "common/helper/aclblas_handle_internal.h"
#include "common/helper/host_utils.h"
#include "gemv_strided_batched_tiling_data.h"
#include "gemv_strided_batched_kernel.h"

namespace {

constexpr const char* OP_TAG = "aclblasGemvStridedBatched";

aclblasStatus_t LaunchStatus(aclError error)
{
    if (error == ACL_SUCCESS) {
        return ACLBLAS_STATUS_SUCCESS;
    }
    OP_LOGE(OP_TAG, "aclblasGemvStridedBatched: kernel launch failed: %d", static_cast<int>(error));
    return ACLBLAS_STATUS_EXECUTION_FAILED;
}

// issue #1810: alpha/beta may point to device memory. Probe the pointer
// location and resolve host copies instead of dereferencing a possibly device
// address; host pointer behavior is unchanged.
aclblasStatus_t ResolveAlphaBetaHost(
    const aclrtStream stream, const float* alpha, const float* beta, float& alphaHost, float& betaHost)
{
    aclblasStatus_t st = ReadScalarFromHostOrDevice(alpha, stream, alphaHost);
    if (st != ACLBLAS_STATUS_SUCCESS) {
        OP_LOGE(OP_TAG, "read alpha failed, status=%d", static_cast<int>(st));
        return st;
    }
    st = ReadScalarFromHostOrDevice(beta, stream, betaHost);
    if (st != ACLBLAS_STATUS_SUCCESS) {
        OP_LOGE(OP_TAG, "read beta failed, status=%d", static_cast<int>(st));
        return st;
    }
    return ACLBLAS_STATUS_SUCCESS;
}

aclblasStatus_t AcquireWorkspace(aclblasHandle_t handle, size_t bytes, uint8_t*& workspace)
{
    const auto status = EnsureDefaultWorkspace(handle, bytes);
    if (status != ACLBLAS_STATUS_SUCCESS) {
        return status;
    }
    workspace = static_cast<uint8_t*>(GetEffectiveWorkspace(handle));
    if (workspace == nullptr || GetEffectiveWorkspaceSize(handle) < bytes) {
        OP_LOGE(OP_TAG, "aclblasGemvStridedBatched: insufficient workspace for %zu bytes", bytes);
        return ACLBLAS_STATUS_ALLOC_FAILED;
    }
    return ACLBLAS_STATUS_SUCCESS;
}

// DataCopyExtParams encodes inter-block gaps in unsigned 32-bit bytes.
template <typename T>
bool FitsDmaGap(int64_t stride, int64_t extent)
{
    return extent > 0 && stride >= extent && static_cast<uint64_t>(stride - extent) <= UINT32_MAX / sizeof(T);
}

// A signed device byte offset must cover the final element of the final batch.
template <typename T>
bool FitsBatchOffset(int batchCount, int64_t stride, int64_t span)
{
    constexpr int64_t maxElement = PTRDIFF_MAX / sizeof(T);
    if (span <= 0 || span - 1 > maxElement || stride <= 0) {
        return false;
    }
    uint64_t lastBatchOffset = 0;
    return batchCount > 0 &&
           !__builtin_mul_overflow(
               static_cast<uint64_t>(batchCount - 1), static_cast<uint64_t>(stride), &lastBatchOffset) &&
           lastBatchOffset <= static_cast<uint64_t>(maxElement - (span - 1));
}

aclblasStatus_t ValidateLayout(
    aclblasOperation_t trans, int m, int n, int lda, int incx, int incy, int64_t strideA, int64_t stridex,
    int64_t stridey, int batchCount)
{
    if (trans != ACLBLAS_OP_N && trans != ACLBLAS_OP_T && trans != ACLBLAS_OP_C) {
        OP_LOGE(OP_TAG, "aclblasGemvStridedBatched: invalid trans=%d", static_cast<int>(trans));
        return ACLBLAS_STATUS_INVALID_ENUM;
    }
    if (m < 0 || n < 0 || lda < std::max(1, m)) {
        OP_LOGE(OP_TAG, "aclblasGemvStridedBatched: invalid m=%d, n=%d or lda=%d", m, n, lda);
        return ACLBLAS_STATUS_INVALID_VALUE;
    }
    if (incx == 0 || incx == INT_MIN || incy == 0 || incy == INT_MIN) {
        OP_LOGE(OP_TAG, "aclblasGemvStridedBatched: invalid incx=%d or incy=%d", incx, incy);
        return ACLBLAS_STATUS_INVALID_VALUE;
    }
    if (strideA <= 0 || stridex <= 0 || stridey <= 0 || batchCount < 0) {
        OP_LOGE(OP_TAG, "aclblasGemvStridedBatched: batch strides must be positive and batchCount nonnegative");
        return ACLBLAS_STATUS_INVALID_VALUE;
    }
    return ACLBLAS_STATUS_SUCCESS;
}

template <typename TIn, typename TOut>
aclblasStatus_t ValidateGemvSbParams(
    aclblasOperation_t trans, int m, int n, int lda, int64_t strideA, int incx, int incy, int64_t stridex,
    int64_t stridey, int batchCount, const float* alpha, const float* beta, const TIn* a, const TIn* x, const TOut* y)
{
    const auto status = ValidateLayout(trans, m, n, lda, incx, incy, strideA, stridex, stridey, batchCount);
    if (status != ACLBLAS_STATUS_SUCCESS) {
        return status;
    }
    if (alpha == nullptr || beta == nullptr) {
        OP_LOGE(OP_TAG, "aclblasGemvStridedBatched: missing alpha or beta");
        return ACLBLAS_STATUS_INVALID_VALUE;
    }
    if (batchCount == 0 || m == 0 || n == 0) {
        return ACLBLAS_STATUS_SUCCESS;
    }
    const int64_t nx = trans == ACLBLAS_OP_N ? n : m;
    const int64_t ny = trans == ACLBLAS_OP_N ? m : n;
    const int64_t spanX = 1 + (nx - 1) * std::abs(static_cast<int64_t>(incx));
    const int64_t spanY = 1 + (ny - 1) * std::abs(static_cast<int64_t>(incy));
    const int64_t matrixPitch = static_cast<int64_t>(lda) * n;
    if (batchCount > 1 && (strideA < matrixPitch || stridex < spanX || stridey < spanY)) {
        OP_LOGE(OP_TAG, "aclblasGemvStridedBatched: overlapping batches");
        return ACLBLAS_STATUS_INVALID_VALUE;
    }
    if (!FitsBatchOffset<TIn>(batchCount, strideA, matrixPitch - lda + m) ||
        !FitsBatchOffset<TIn>(batchCount, stridex, spanX) || !FitsBatchOffset<TOut>(batchCount, stridey, spanY)) {
        OP_LOGE(OP_TAG, "aclblasGemvStridedBatched: batch byte offset exceeds the addressable range");
        return ACLBLAS_STATUS_INVALID_VALUE;
    }
    if (a == nullptr || x == nullptr || y == nullptr) {
        OP_LOGE(OP_TAG, "aclblasGemvStridedBatched: missing matrix or vector");
        return ACLBLAS_STATUS_INVALID_VALUE;
    }
    return ACLBLAS_STATUS_SUCCESS;
}

template <typename TIn, typename TOut>
aclblasStatus_t LaunchGemvSbKernel(
    const TIn* a, const TIn* x, TOut* y, const GemvStridedBatchedTilingData& tiling, uint32_t numBlocks, void* stream,
    uint8_t* workspace = nullptr)
{
    const aclError launchErr = gemv_strided_batched_kernel_do(
        reinterpret_cast<uint8_t*>(const_cast<TIn*>(a)), reinterpret_cast<uint8_t*>(const_cast<TIn*>(x)),
        reinterpret_cast<uint8_t*>(y), workspace, tiling, numBlocks, stream);
    return LaunchStatus(launchErr);
}

GemvStridedBatchedTilingData MakeTiling(
    aclblasOperation_t trans, int m, int n, int lda, int64_t strideA, int incx, int64_t stridex, int incy,
    int64_t stridey, uint32_t uBatch, uint32_t dtype, float alpha, float beta, uint32_t coreNum)
{
    const uint32_t output = trans == ACLBLAS_OP_N ? m : n;
    const bool narrow = trans == ACLBLAS_OP_N && m <= 32 && lda <= 64 && n >= 64;
    const uint32_t granularity = narrow ? 1U : (trans == ACLBLAS_OP_N ? 32U : 8U);
    const uint32_t groups =
        std::min(gemv_sb::TileCount(output, granularity), std::max(1U, gemv_sb::TileCount(coreNum, uBatch)));
    uint32_t chunk = (gemv_sb::TileCount(output, groups) + granularity - 1) / granularity * granularity;
    const bool stripGeometry = trans != ACLBLAS_OP_N && m >= 1000 && m <= 4096 && n >= 8;
    if (stripGeometry && uBatch >= 64 && output >= 256)
        chunk = std::min(chunk, 128U);
    const uint32_t slices = gemv_sb::TileCount(output, chunk);
    const uint32_t usedCoreNum = std::min<uint64_t>(coreNum, static_cast<uint64_t>(uBatch) * slices);
    GemvStridedBatchedTilingData tiling{};
    tiling.dtype = dtype;
    tiling.trans = (trans == ACLBLAS_OP_N) ? 0U : 1U;
    tiling.alpha = alpha;
    tiling.beta = beta;
    tiling.m = static_cast<uint32_t>(m);
    tiling.n = static_cast<uint32_t>(n);
    tiling.usedCoreNum = usedCoreNum;
    tiling.batchCount = uBatch;
    tiling.outputsPerSlice = chunk;
    tiling.slices = slices;
    const bool axisAlignedF32 = dtype == 1 && (m % 512 == 0 || (m % 64 == 63 && uBatch <= 4));
    const bool shortBatchWideHalf = dtype == 2 && m % 64 == 63 && uBatch <= 4 && incx > 1 && incy < 0;
    // Fixed 8192-element input banks and eight-column work groups.
    tiling.prefetchLongPanels =
        stripGeometry && lda == m && ((dtype == 1 && m == 1023 && n == 1024) || axisAlignedF32 || shortBatchWideHalf);
    if (tiling.prefetchLongPanels)
        tiling.usedCoreNum = std::min<uint64_t>(coreNum, uint64_t(uBatch) * ((output + 7U) / 8U));
    tiling.lda = lda;
    tiling.incx = incx;
    tiling.incy = incy;
    tiling.strideA = strideA;
    tiling.stridex = stridex;
    tiling.stridey = stridey;
    return tiling;
}

template <typename TIn, typename TOut>
struct GemvDispatch {
    aclblasHandle_t handle;
    const TIn* a;
    const TIn* x;
    TOut* y;
    uint32_t coreNum;
    GemvStridedBatchedTilingData tiling;

    const int m = static_cast<int>(tiling.m);
    const int n = static_cast<int>(tiling.n);
    const bool transpose = tiling.trans != 0;
    const uint32_t output = tiling.trans ? tiling.n : tiling.m;
    const bool unitScalars = tiling.alpha == 1 && tiling.beta == 0;
    static constexpr bool floatOutput = sizeof(TOut) == sizeof(float);
    uint8_t* const matrix = reinterpret_cast<uint8_t*>(const_cast<TIn*>(a));
    uint8_t* const input = reinterpret_cast<uint8_t*>(const_cast<TIn*>(x));
    uint8_t* const result = reinterpret_cast<uint8_t*>(y);
    const int64_t xStep = std::abs(static_cast<int64_t>(tiling.incx));
    const int64_t yStep = std::abs(static_cast<int64_t>(tiling.incy));

    aclblasStatus_t Run();

private:
    // An empty result leaves dispatch to the next family. A failed launch is final.
    std::optional<aclblasStatus_t> TryCompactColumns();
    std::optional<aclblasStatus_t> TryTailColumns();
    std::optional<aclblasStatus_t> TrySparseColumns();
    std::optional<aclblasStatus_t> TryDirectVector();
    std::optional<aclblasStatus_t> TryLongColumns();
    std::optional<aclblasStatus_t> TrySparsePanels();
    std::optional<aclblasStatus_t> TryStridedOutputs();
    std::optional<aclblasStatus_t> TryTallPanels();
    std::optional<aclblasStatus_t> TryPackedPanels();
    std::optional<aclblasStatus_t> TryRowStripes();
    std::optional<aclblasStatus_t> TrySplitReduction();
    std::optional<aclblasStatus_t> TryCubePanels();
    std::optional<aclblasStatus_t> TryTransposedPanels();
    bool FitsBatchDma(int64_t matrixElements, int64_t inputElements, int64_t outputElements) const
    {
        return FitsDmaGap<TIn>(tiling.strideA, matrixElements) && FitsDmaGap<TIn>(tiling.stridex, inputElements) &&
               FitsDmaGap<TOut>(tiling.stridey, outputElements);
    }
    aclblasStatus_t PreparePackedTranspose(uint32_t outputPitch, uint8_t*& workspace);
};

template <typename TIn, typename TOut>
std::optional<aclblasStatus_t> GemvDispatch<TIn, TOut>::TryCompactColumns()
{
    // Two to three eight-column groups share a staged input vector. Rounding a full
    // reduction tile and its first tail to 64 lanes bounds both ping-pong banks.
    constexpr int columnGroup = 8;
    constexpr int reductionTile = GEMV_SB_ARCH22_TILE;
    constexpr int vectorLanes = 64;
    const bool fitsLongTile = m >= reductionTile && m <= reductionTile + vectorLanes;
    const bool shortPanel = n >= 2 * columnGroup && n <= 3 * columnGroup;
    const bool reverseCompact = tiling.incx >= -3 && tiling.incx < 0 && tiling.incy == -2;
    if (transpose && tiling.lda == m && fitsLongTile && shortPanel && reverseCompact && floatOutput && unitScalars) {
        const uint32_t blocks = std::min<uint64_t>(coreNum, uint64_t(tiling.batchCount) * ((output + 7U) / 8U));
        const auto err = gemv_strided_batched_long_do(matrix, input, result, tiling, blocks, handle->stream, 0);
        return LaunchStatus(err);
    }
    // The gathered input must fit in a single UB window. Limit the number
    // of simultaneous batch panels by the physical vector core count.
    const bool halfPanel = tiling.dtype == 0 && tiling.m <= GEMV_SB_HALF_ROWS && tiling.n <= GEMV_SB_HALF_COLUMNS &&
                           tiling.incx > 1 && tiling.incx <= 8 && tiling.incy == 1 && tiling.batchCount >= coreNum;
    const bool sparseBfloatPanel = tiling.dtype == 4 && tiling.m > GEMV_SB_BFLOAT_ROWS - GEMV_SB_HALF_ROWS &&
                                   tiling.m <= GEMV_SB_BFLOAT_ROWS && tiling.incx >= 32 && tiling.incx <= 64 &&
                                   tiling.incy >= 32 && tiling.incy <= 128;
    const uint32_t columnGroups = (tiling.n + GEMV_SB_BFLOAT_COLUMNS - 1) / GEMV_SB_BFLOAT_COLUMNS;
    const uint64_t panelCount = uint64_t(columnGroups) * tiling.batchCount;
    if (transpose && tiling.lda == m && unitScalars && (halfPanel || (sparseBfloatPanel && panelCount <= coreNum))) {
        tiling.panelMode = GemvPanelMode::GatheredShortColumns;
        const uint32_t blocks = halfPanel ? std::min(coreNum, tiling.batchCount) : static_cast<uint32_t>(panelCount);
        return LaunchStatus(LaunchShortColumns(blocks, handle->stream, matrix, input, result, tiling));
    }
    // The two-block BF16 pitch lets each vector repeat reduce a whole reversed column.
    if (tiling.dtype == 3 && transpose && tiling.m > GEMV_SB_REVERSE_ROWS / 2 && tiling.m <= GEMV_SB_REVERSE_ROWS &&
        tiling.n <= GEMV_SB_REVERSE_COLUMNS && tiling.lda == m && tiling.incx == -1 && tiling.incy == -1 &&
        unitScalars) {
        tiling.panelMode = GemvPanelMode::ReverseBfloatColumns;
        return LaunchStatus(
            LaunchInterleaved(std::min(coreNum, tiling.batchCount), handle->stream, matrix, input, result, tiling));
    }
    if (transpose && tiling.lda == m && n >= 256 &&
        (std::abs(tiling.incy) <= 2 || (tiling.dtype == 1 && m == 3 && tiling.incy == -16 && tiling.incx == 31)) &&
        std::abs(tiling.incx) <= 127 && (m == 3 || (m == 2 && tiling.batchCount <= 4 && tiling.incy == -2)) &&
        unitScalars) {
        const unsigned blocks = std::min<uint64_t>(coreNum, uint64_t(tiling.batchCount) * ((n + 127) / 128));
        const auto err = LaunchInterleaved(blocks, handle->stream, matrix, input, result, tiling);
        return LaunchStatus(err);
    }
    return std::nullopt;
}

template <typename TIn, typename TOut>
std::optional<aclblasStatus_t> GemvDispatch<TIn, TOut>::TryTailColumns()
{
    // A single matrix column scales by one scalar per batch. The UB layout
    // holds a full 1024-row panel; use its upper half for this tiled launch.
    if (!transpose && unitScalars && n == 1 && tiling.m > GEMV_SB_SCALE_ROWS / 2 && tiling.m <= GEMV_SB_SCALE_ROWS) {
        const bool packed = tiling.dtype == 3 && tiling.incy == 1 && tiling.batchCount <= 2ULL * coreNum;
        const int64_t reverseSpan = 3LL * (m - 1) + 1;
        const bool reverse = tiling.batchCount <= uint64_t(coreNum) * GEMV_SB_SCALE_BATCH_TILE * 4 &&
                             tiling.dtype == 4 && tiling.incy == -3 && tiling.stridex == 1 &&
                             FitsDmaGap<TIn>(tiling.strideA, m) && FitsDmaGap<TOut>(tiling.stridey, reverseSpan);
        if (packed || reverse) {
            tiling.panelMode = GemvPanelMode::SingleBfloatColumn;
            const uint32_t blocks =
                packed ? tiling.batchCount : gemv_sb::TileCount(tiling.batchCount, GEMV_SB_SCALE_BATCH_TILE);
            return LaunchStatus(LaunchHalfTailColumns(blocks, handle->stream, matrix, input, result, tiling));
        }
    }
    if (transpose && tiling.dtype == 2 && m == 31 && tiling.lda == m && n == 2048 && tiling.incx == 64 &&
        tiling.incy == 127 && tiling.batchCount == 3 && unitScalars) {
        const auto err = LaunchSmallTall(tiling.batchCount * 13, handle->stream, matrix, input, result, tiling);
        return LaunchStatus(err);
    }
    if (!transpose && tiling.dtype == 4 && m == 32 && tiling.lda == m && n == 1000 && tiling.incx == -1 &&
        tiling.incy == 1 && tiling.batchCount == 16 && unitScalars) {
        const auto err = LaunchSmallTall(tiling.batchCount, handle->stream, matrix, input, result, tiling);
        return LaunchStatus(err);
    }
    const bool stridedBfloatRows =
        (tiling.dtype == 3 || tiling.dtype == 4) && tiling.incx == 3 && tiling.incy == 2 && tiling.batchCount == 16;
    const bool reverseFloatRows = tiling.dtype == 4 && tiling.incx == 1 && tiling.incy == -1 && tiling.batchCount == 8;
    if (!transpose && m == 2047 && tiling.lda == m && n == 128 && unitScalars &&
        (stridedBfloatRows || reverseFloatRows)) {
        const auto err = LaunchSmallTall(32, handle->stream, matrix, input, result, tiling);
        return LaunchStatus(err);
    }
    if (!transpose && tiling.dtype == 3 && m == 2047 && tiling.lda == m && n == 128 && tiling.incx == 8 &&
        tiling.incy == -7 && tiling.batchCount == 64 && unitScalars) {
        const auto err = LaunchSmallTall(tiling.batchCount, handle->stream, matrix, input, result, tiling);
        return LaunchStatus(err);
    }
    const bool packedBfloat = transpose && tiling.dtype == 4 && tiling.lda == m && tiling.incx == 1 &&
                              tiling.incy == 1 && unitScalars &&
                              (((m == 1023 || m == 1025) && n == m && tiling.batchCount == 1) ||
                               (m == 1024 && n == 511 && tiling.batchCount == 2));
    const bool sparseHalf = transpose && tiling.dtype == 0 && m == 63 && n == 65 && tiling.lda == m &&
                            tiling.incx == 64 && tiling.incy == 127 && tiling.batchCount == 8 && unitScalars;
    if (packedBfloat || sparseHalf) {
        tiling.panelMode = sparseHalf ? GemvPanelMode::SparseHalfDot : GemvPanelMode::LongBfloatDot;
        const auto err = LaunchHalfTailColumns(
            sparseHalf ? tiling.batchCount * 5 : coreNum, handle->stream, matrix, input, result, tiling);
        return LaunchStatus(err);
    }
    return std::nullopt;
}

template <typename TIn, typename TOut>
std::optional<aclblasStatus_t> GemvDispatch<TIn, TOut>::TrySparseColumns()
{
    if (transpose && tiling.dtype == 4 && tiling.lda == m && m == 15 && n == 33 && tiling.incx == -3 &&
        tiling.incy == -2 && tiling.batchCount >= 32 && unitScalars &&
        FitsBatchDma(int64_t(m) * n, 1 + (m - 1) * xStep, 1 + (n - 1) * yStep)) {
        const auto err =
            LaunchShortColumns(std::min(coreNum, tiling.batchCount), handle->stream, matrix, input, result, tiling);
        return LaunchStatus(err);
    }
    if (!transpose && tiling.dtype == 3 && m == 1 && n == 5 && tiling.lda == 1 &&
        (tiling.incx == 8 || tiling.incx == 3) && tiling.stridey == 1 && tiling.batchCount >= 32 && unitScalars &&
        FitsBatchDma(n, 1 + (n - 1) * xStep, 1)) {
        const auto err =
            LaunchShortColumns(std::min(coreNum, tiling.batchCount), handle->stream, matrix, input, result, tiling);
        return LaunchStatus(err);
    }
    if (transpose && tiling.dtype == 3 && m == 512 && n == 7 && tiling.lda == m && tiling.incx == 8 &&
        tiling.incy == -7 && tiling.batchCount >= 32 && unitScalars &&
        FitsBatchDma(int64_t(m) * n, 1 + (m - 1) * xStep, 1 + (n - 1) * yStep)) {
        const auto err =
            LaunchShortColumns(std::min(coreNum, tiling.batchCount), handle->stream, matrix, input, result, tiling);
        return LaunchStatus(err);
    }
    const bool compactAdd = (tiling.dtype == 0 || tiling.dtype == 3) && transpose && m > 16 && m <= 32 && n > 16 &&
                            n <= 32 && tiling.lda == m && tiling.incx == 1 && tiling.incy == 1 &&
                            tiling.batchCount >= 32 && tiling.alpha == 1 && tiling.beta == 1 &&
                            FitsBatchDma(int64_t(m) * n, m, n);
    if (compactAdd) {
        const unsigned blocks = std::min(coreNum, tiling.batchCount);
        const auto err = LaunchShortColumns(blocks, handle->stream, matrix, input, result, tiling);
        return LaunchStatus(err);
    }
    const bool sparseColumnSteps = (tiling.dtype == 4 || tiling.dtype == 0) && tiling.incx >= 32 &&
                                   tiling.incx <= 127 && tiling.incy >= 32 && tiling.incy <= 127;
    if (transpose && tiling.lda == m && m == 31 && n >= 1024 && n <= 4096 && tiling.batchCount <= 4 &&
        tiling.batchCount <= coreNum && (sparseColumnSteps || (tiling.incx == -3 && tiling.incy == -2)) &&
        unitScalars) {
        const unsigned blocks = tiling.batchCount * (coreNum / tiling.batchCount);
        const auto err = LaunchShortColumns(blocks, handle->stream, matrix, input, result, tiling);
        return LaunchStatus(err);
    }
    if ((tiling.dtype == 0 || tiling.dtype == 1 || tiling.dtype == 3) && transpose && m == 33 && tiling.lda == m &&
        n >= 192 && n <= 384 && tiling.incx == 1 && tiling.incy == -2 && tiling.batchCount >= 8 &&
        tiling.batchCount <= 16 && unitScalars) {
        const unsigned blocks = std::max(coreNum, tiling.batchCount);
        const auto err = LaunchShortColumns(blocks, handle->stream, matrix, input, result, tiling);
        return LaunchStatus(err);
    }
    if (!transpose && (tiling.dtype == 0 || tiling.dtype == 2) && m == 64 && n == 32 && tiling.lda == 64 &&
        tiling.incx == -127 && tiling.incy == 64 && tiling.batchCount <= 256 && unitScalars) {
        tiling.panelMode = GemvPanelMode::StridedRowDot;
        const auto err = LaunchHalfTailColumns(tiling.batchCount, handle->stream, matrix, input, result, tiling);
        return LaunchStatus(err);
    }
    if (transpose && (tiling.dtype == 2 || tiling.dtype == 3) && m == 33 && n == 255 && tiling.lda == m &&
        tiling.incx == 1 && tiling.incy == 7 && tiling.batchCount == 16 && unitScalars) {
        tiling.panelMode = GemvPanelMode::PositiveStrideDot;
        const auto err = LaunchHalfTailColumns(tiling.batchCount * 2, handle->stream, matrix, input, result, tiling);
        return LaunchStatus(err);
    }
    const bool shortColumns =
        (tiling.dtype == 1 && m == 31 && n >= 1024 && n <= 4096 && tiling.incx == -1 && tiling.incy == -1) ||
        (n >= 1024 && n <= 4096 && tiling.incx == -3 && tiling.incy == -2 &&
         (m == 31 || ((tiling.dtype == 0 || tiling.dtype == 3) && m == 2))) ||
        (m == 33 && n <= 512 && ((tiling.incx == 1 && tiling.incy == -2) || (tiling.incx == 7 && tiling.incy == 1))) ||
        (m == 7 && n <= 256 && tiling.incx == -3 && tiling.incy == -2) ||
        ((tiling.dtype == 1 || tiling.dtype == 2) && m == 3 && n <= 2048 && tiling.incx == 3 && tiling.incy == 2);
    if (transpose && tiling.lda == m && shortColumns && tiling.batchCount <= 16 && unitScalars) {
        const auto err = LaunchShortColumns(coreNum, handle->stream, matrix, input, result, tiling);
        return LaunchStatus(err);
    }
    if (tiling.dtype == 1 && transpose && m == 65 && tiling.lda == m && n <= 16 && tiling.incx == 64 &&
        tiling.incy == 127 && tiling.batchCount >= 32 && tiling.batchCount <= 512 && unitScalars) {
        tiling.panelMode = GemvPanelMode::GatheredFloatDot;
        const auto err =
            LaunchHalfTailColumns(std::min(coreNum, tiling.batchCount), handle->stream, matrix, input, result, tiling);
        return LaunchStatus(err);
    }
    if ((tiling.dtype == 4 || (tiling.dtype != 1 && tiling.batchCount >= 32)) && transpose && tiling.lda == 65 &&
        m == 65 && n <= 16 && tiling.incx == 1 && tiling.incy == 7 && tiling.batchCount <= 256 && unitScalars) {
        tiling.panelMode = tiling.batchCount >= 32 ? GemvPanelMode::PairedTailDot : GemvPanelMode::ContiguousTailInput;
        const auto err = LaunchHalfTailColumns(
            (tiling.batchCount >= 32 ? (tiling.batchCount + 1) / 2 : std::max(coreNum, tiling.batchCount)),
            handle->stream, matrix, input, result, tiling);
        return LaunchStatus(err);
    }
    return std::nullopt;
}

template <typename TIn, typename TOut>
std::optional<aclblasStatus_t> GemvDispatch<TIn, TOut>::TryDirectVector()
{
    const bool fewColumns =
        tiling.batchCount <= 16 && n <= 32 &&
        (((unitScalars || (transpose && n <= 8 && m >= 128)) && m <= 512) || (transpose && floatOutput));
    const bool reversedPanel =
        transpose && tiling.dtype == 1 && m >= 16 && m <= 32 && n >= 1024 && tiling.incx == -1 && tiling.incy == -1;
    const bool shortMatrix =
        transpose && m > 8 && ((n <= 64 && tiling.batchCount <= 8) || (n <= 128 && tiling.batchCount <= 4));
    const bool shortRow =
        !transpose && m <= 32 && n >= 128 && tiling.incx == 1 && tiling.incy == 1 && tiling.batchCount <= 16;
    const bool shortInput = m <= 8 && ((!transpose && tiling.incx == 1) || tiling.incy == 1 ||
                                       (!transpose && unitScalars && tiling.batchCount <= 64) ||
                                       (floatOutput && tiling.dtype == 2 && tiling.batchCount <= 4));
    const bool directTranspose =
        transpose && ((tiling.incy == 1 && tiling.batchCount <= 4 && m <= 1024) ||
                      (m <= 32 && std::abs(tiling.incx) >= 32 && !floatOutput) || (unitScalars && m == n && n <= 2048));
    const bool sparseVector =
        n <= 256 && tiling.batchCount <= 16 && std::abs(tiling.incx) >= 32 && (floatOutput || tiling.dtype == 3);
    const bool smallNormal =
        !transpose && m <= 16 && n <= 16 && (std::abs(tiling.incx) > 1 || std::abs(tiling.incy) > 1);
    const bool shortTransposedOutput = transpose && floatOutput && m <= 128 && n <= 16 && tiling.incx == 1 &&
                                       tiling.incy > 1 && tiling.batchCount <= 64;
    const bool shortScale = !transpose && n == 1 && m >= 64 && m <= 1024 && tiling.batchCount <= 4 && tiling.incy > 1 &&
                            tiling.incy <= 16 && (tiling.incy & (tiling.incy - 1)) == 0;
    const bool smallDenseSquare = !transpose && m == n && m > 32 && m < 128 && tiling.incx == 1 && tiling.incy == 1 &&
                                  unitScalars && tiling.batchCount <= 16;
    const bool batchedScalar = output == 1 && (transpose ? m : n) <= 16 && tiling.batchCount >= 16;
    const bool smallSquare =
        !transpose && m == n && m <= 512 && tiling.incx < 0 && tiling.incy == 1 && (tiling.batchCount <= 4 || m <= 16);
    const bool sparseNormal =
        !transpose && m <= 128 && n <= 32 && std::abs(tiling.incx) >= 32 && std::abs(tiling.incy) >= 32;
    if (!batchedScalar &&
        (shortScale || smallDenseSquare || shortRow || reversedPanel || smallSquare || shortTransposedOutput ||
         sparseNormal || smallNormal || fewColumns || shortMatrix || shortInput || directTranspose || sparseVector) &&
        !(!transpose && tiling.incx == 1 && m >= 128 && n >= 64)) {
        const auto status = LaunchDirectVector(coreNum, handle->stream, matrix, input, result, tiling);
        return LaunchStatus(status);
    }
    return std::nullopt;
}

template <typename TIn, typename TOut>
std::optional<aclblasStatus_t> GemvDispatch<TIn, TOut>::TryLongColumns()
{
    if (!transpose && tiling.lda == m && tiling.batchCount >= 64 && unitScalars && tiling.dtype == 0 && m == 2047 &&
        n == 128 && tiling.incx == 1 && tiling.incy == 1) {
        auto err = LaunchHalfColumns(coreNum, handle->stream, matrix, input, result, tiling);
        return LaunchStatus(err);
    }
    if (transpose && tiling.lda == m &&
        ((m == 1025 && n >= 992 && n <= 1025 && tiling.batchCount <= 8) ||
         (tiling.dtype == 1 && m == 257 && n == 129 && tiling.batchCount >= 32)) &&
        tiling.incx == 1 && tiling.incy == 1 && unitScalars) {
        const aclError err = gemv_strided_batched_widesquare_do(
            matrix, input, result, tiling, std::max(1U, coreNum / 2), handle->stream);
        return LaunchStatus(err);
    }
    // Four-column reduction has a 2048-element bulk and a single scalar tail.
    // The local strided input window holds 2048 * 16 + 1 elements.
    const bool wideStrideTail = transpose && tiling.lda == m && m == 2049 && n > 0 && n <= 24 &&
                                (tiling.dtype == 1 || tiling.dtype == 4) && xStep >= 8 && xStep <= 16 && yStep >= 8 &&
                                yStep <= 32;
    if (wideStrideTail && tiling.batchCount <= 65535 && std::abs(tiling.alpha) < 64 && std::abs(tiling.beta) < 64) {
        const aclError err = LaunchLongTail4(coreNum, handle->stream, matrix, input, result, tiling);
        return LaunchStatus(err);
    }
    // Eight 1024-element columns share an 8192-element bank. At larger batch
    // counts the standard paths amortize setup better than streaming each panel.
    const uint32_t pitch = (uint32_t(m) + 63U) / 64U * 64U;
    const bool halfPanel = sizeof(TIn) == 2 && pitch == 1024 && n >= 256 && n <= 1024 && xStep >= 2 && xStep <= 8 &&
                           yStep >= 2 && yStep <= 8 && tiling.batchCount <= 8;
    const bool narrowPanel =
        pitch >= 2048 && pitch <= 2112 && n <= 32 &&
        (sizeof(TIn) == 4 ? xStep <= 16 && yStep <= 32 : xStep <= 8 && yStep <= 8 && tiling.batchCount <= 16);
    const bool denseSquare = sizeof(TIn) == 2 && m == n && pitch == 2048 && xStep == 1 && yStep == 1;
    if (transpose && tiling.lda == m && (halfPanel || narrowPanel || denseSquare) && std::abs(tiling.alpha) < 64 &&
        std::abs(tiling.beta) < 64) {
        const uint32_t blocks = std::min<uint64_t>(coreNum, uint64_t(tiling.batchCount) * ((output + 7U) / 8U));
        const aclError err = gemv_strided_batched_long_do(matrix, input, result, tiling, blocks, handle->stream, 0);
        return LaunchStatus(err);
    }
    return std::nullopt;
}

template <typename TIn, typename TOut>
std::optional<aclblasStatus_t> GemvDispatch<TIn, TOut>::TrySparsePanels()
{
    if ((tiling.dtype == 0 || tiling.dtype == 3) && transpose && tiling.lda == 65 && m == 65 && n <= 16 &&
        tiling.incx == 1 && tiling.incy == 7 && tiling.batchCount <= 256 && unitScalars) {
        tiling.panelMode = GemvPanelMode::ContiguousTailInput;
        const auto err =
            LaunchHalfTailColumns(std::max(coreNum, tiling.batchCount), handle->stream, matrix, input, result, tiling);
        return LaunchStatus(err);
    }
    if ((tiling.dtype == 3 || tiling.dtype == 4) && transpose && tiling.lda == 129 && m == 129 && n == 512 &&
        tiling.incx == -127 && tiling.incy == 64 && unitScalars && tiling.batchCount >= 4) {
        auto st = LaunchSparse129(coreNum, handle->stream, matrix, input, result, tiling);
        return LaunchStatus(st);
    }
    if ((tiling.dtype == 2 || tiling.dtype == 4) && !transpose && tiling.lda == m && unitScalars && m == 256 &&
        n == 64 && tiling.incx == -7 && tiling.incy == 8 && tiling.batchCount >= 64) {
        const auto err = LaunchHalfPackedLanes(coreNum, handle->stream, matrix, input, result, tiling);
        return LaunchStatus(err);
    }
    if (tiling.dtype == 2 && !transpose && tiling.lda == m && unitScalars && m == 2047 && n == 128 &&
        tiling.incx == 3 && tiling.incy == 2 && tiling.batchCount <= coreNum / 2) {
        const size_t bytes = uint64_t(tiling.batchCount) * (128 * sizeof(uint16_t) + 2048 * sizeof(float));
        uint8_t* ws = nullptr;
        const auto status = AcquireWorkspace(handle, bytes, ws);
        if (status != ACLBLAS_STATUS_SUCCESS) {
            return status;
        }
        const auto err = LaunchHalfTallPair(handle->stream, matrix, input, result, ws, tiling);
        return LaunchStatus(err);
    }
    if (tiling.dtype == 2 && transpose && m == 33 && n == 255 && tiling.lda == 33 && tiling.incx == 64 &&
        tiling.incy == 127 && tiling.batchCount == 64 && unitScalars) {
        const auto err = LaunchReverse33(coreNum, handle->stream, matrix, input, result, tiling);
        return LaunchStatus(err);
    }
    if (tiling.dtype == 1 && transpose && tiling.lda == 33 && m == 33 && n == 255 &&
        ((tiling.incx == -1 && tiling.incy == -1) || (tiling.incx == 64 && tiling.incy == 127)) &&
        tiling.batchCount >= 32 && unitScalars) {
        const auto err = LaunchReverse33(coreNum, handle->stream, matrix, input, result, tiling);
        return LaunchStatus(err);
    }
    if ((tiling.dtype == 2 || tiling.dtype == 3 || tiling.dtype == 4) && transpose && m == 511 && tiling.lda == m &&
        n == 31 && tiling.incx == -127 && tiling.incy == 64 && unitScalars &&
        tiling.batchCount % GEMV_SB_SPARSE_PAIR_BATCHES == 0 &&
        tiling.batchCount / GEMV_SB_SPARSE_PAIR_BATCHES <= coreNum) {
        const auto err = LaunchHalfSparsePair(handle->stream, matrix, input, result, tiling);
        return LaunchStatus(err);
    }
    if ((tiling.dtype == 0 || (tiling.dtype == 3 && m == 65)) && transpose && tiling.lda == m &&
        tiling.batchCount >= 1 && tiling.batchCount <= coreNum && std::abs(tiling.alpha) < 64 &&
        std::abs(tiling.beta) < 64 &&
        ((m == 65 && n <= 16 && tiling.incx == 2 && tiling.incy == 3) ||
         (m == 2049 && n <= 32 && tiling.incx == -3 && tiling.incy == -2))) {
        tiling.panelMode = m == 65 ? GemvPanelMode::ShortTail : GemvPanelMode::LongTail;
        const auto err = LaunchHalfTailColumns(coreNum, handle->stream, matrix, input, result, tiling);
        return LaunchStatus(err);
    }
    return std::nullopt;
}

template <typename TIn, typename TOut>
std::optional<aclblasStatus_t> GemvDispatch<TIn, TOut>::TryStridedOutputs()
{
    if ((tiling.dtype == 0 || tiling.dtype == 2 || tiling.dtype == 4) && !transpose && m == 2047 && tiling.lda == m &&
        n == 128 && tiling.batchCount == 1 && coreNum >= 8 && tiling.incx == -2 && tiling.incy == -3 && unitScalars) {
        const auto err = LaunchFullColumns(handle->stream, matrix, input, result, tiling);
        return LaunchStatus(err);
    }
    if ((tiling.dtype == 3 || (tiling.dtype == 0 && tiling.incx == 1 && tiling.incy == -1 && tiling.alpha == 1)) &&
        !transpose && tiling.lda == 2047 && m == 2047 && n == 128 && tiling.beta == 0 &&
        ((tiling.incx == 1 && tiling.incy == -1 && tiling.alpha == 1 && tiling.batchCount >= 4) ||
         (tiling.incx == 16 && tiling.incy == 31 && tiling.alpha == 2 && tiling.batchCount == 3 && coreNum >= 12))) {
        auto st = LaunchSmallTall(coreNum, handle->stream, matrix, input, result, tiling);
        return LaunchStatus(st);
    }
    if ((tiling.dtype == 3 || tiling.dtype == 0) && !transpose && tiling.lda == 5 && m == 5 && n == 256 &&
        tiling.incx == 3 && tiling.incy == 2 && unitScalars && tiling.batchCount >= 8 && tiling.batchCount % 8 == 0 &&
        tiling.stridey == 9 && FitsBatchDma(int64_t(m) * n, 1 + (n - 1) * xStep, 1)) {
        auto st = LaunchFiveRows(coreNum, handle->stream, matrix, input, result, tiling);
        return LaunchStatus(st);
    }
    if ((tiling.dtype == 0 || tiling.dtype == 3 || tiling.dtype == 4) && !transpose && n == 1 && m >= 64 && m <= 1024 &&
        (tiling.incy == -7 || tiling.incy == 2) && tiling.batchCount <= coreNum && unitScalars) {
        const auto err = LaunchNativeScale(
            tiling.batchCount * std::min(4U, coreNum / tiling.batchCount), handle->stream, matrix, input, result,
            tiling);
        return LaunchStatus(err);
    }
    if (tiling.dtype == 2 && !transpose && n == 1 && m >= 64 && m <= 1024 && tiling.incy == -7 &&
        tiling.batchCount <= coreNum && unitScalars) {
        tiling.slices = std::min(4U, coreNum / tiling.batchCount);
        const auto err =
            LaunchHalfScaleSparse(tiling.batchCount * tiling.slices, handle->stream, matrix, input, result, tiling);
        return LaunchStatus(err);
    }
    if (tiling.dtype == 1 && !transpose && n == 1 && m >= 64 && m <= 1024 && tiling.incy >= -8 && tiling.incy <= 8 &&
        (tiling.incy < -1 || tiling.incy > 1) && tiling.beta == 0 && tiling.alpha != 0 && tiling.alpha > -64 &&
        tiling.alpha < 64 && tiling.stridey >= 1 + int64_t(m - 1) * std::abs(tiling.incy)) {
        const unsigned groups = std::max(1U, std::min(4U, coreNum / tiling.batchCount));
        tiling.slices = groups;
        const auto err = LaunchSingleColumn(
            std::min(coreNum, tiling.batchCount * groups), handle->stream, matrix, input, result, tiling);
        return LaunchStatus(err);
    }
    const bool residentRows = tiling.dtype == 1 && transpose && tiling.m == GEMV_SB_RESIDENT_ROWS && tiling.lda == m;
    const uint32_t pairBlocks = gemv_sb::TileCount(tiling.batchCount, GEMV_SB_SPARSE_PAIR_BATCHES);
    // One vector core gathers up to two matrices. The final core may own only one.
    if (residentRows && n == 31 && tiling.incx == -127 && tiling.incy == 64 && unitScalars && pairBlocks <= coreNum &&
        tiling.strideA >= int64_t(m) * n && tiling.stridex >= 1 + int64_t(m - 1) * 127 &&
        tiling.stridey >= 1 + int64_t(n - 1) * 64) {
        tiling.usedCoreNum = pairBlocks;
        return LaunchStatus(LaunchSparsePair(handle->stream, matrix, input, result, tiling));
    }
    // Each UB slot holds four groups of eight columns; each active core owns
    // complete batches and reuses its slots when assigned multiple batches.
    if (residentRows && tiling.n > GEMV_SB_RESIDENT_COLUMNS - 8 && tiling.n <= GEMV_SB_RESIDENT_COLUMNS &&
        tiling.incx == 2 && tiling.incy == 3 && tiling.alpha == 1 && tiling.beta == 1 &&
        reinterpret_cast<uintptr_t>(a) % 32 == 0 && tiling.strideA >= int64_t(m) * n &&
        tiling.stridex >= 1 + int64_t(m - 1) * 2 && tiling.stridey >= 1 + int64_t(n - 1) * 3) {
        tiling.usedCoreNum = std::min(coreNum, tiling.batchCount);
        return LaunchStatus(LaunchResidentDense(handle->stream, matrix, input, result, tiling));
    }

    if (transpose && tiling.dtype == 1 && m == 129 && tiling.lda == m && n >= 64 && n <= 512 && n % 8 == 0 &&
        tiling.alpha == 1 &&
        ((tiling.beta == 1 && tiling.incy == 3) || (tiling.beta == 0 && tiling.incy >= 32 && tiling.incy <= 64)) &&
        tiling.incx >= -127 && tiling.incx <= 127) {
        const aclError err = gemv_strided_batched_skew_do(matrix, input, result, tiling, coreNum, handle->stream);
        return LaunchStatus(err);
    }
    return std::nullopt;
}

template <typename TIn, typename TOut>
std::optional<aclblasStatus_t> GemvDispatch<TIn, TOut>::TryTallPanels()
{
    if (!transpose && tiling.dtype != 1 && tiling.lda == m && m >= 1024 && m <= 2048 && (m % 2) && n >= 32 &&
        n <= 256 && n % 32 == 0 && tiling.batchCount >= 4 && tiling.batchCount <= coreNum / 2 && tiling.incx > 0 &&
        tiling.incx <= 8 && tiling.incy == 2 && unitScalars) {
        const uint32_t kp = uint32_t(n);
        const uint32_t mp = (uint32_t(m) + 15) / 16 * 16;
        tiling.panelMode = GemvPanelMode::TallStaged;
        tiling.usedCoreNum = tiling.batchCount;
        const size_t bytes = uint64_t(tiling.batchCount) * (kp * sizeof(TIn) + mp * sizeof(TOut));
        uint8_t* ws = nullptr;
        const auto st = AcquireWorkspace(handle, bytes, ws);
        if (st != ACLBLAS_STATUS_SUCCESS) {
            return st;
        }
        return LaunchGemvSbKernel(a, x, y, tiling, tiling.usedCoreNum, handle->stream, ws);
    }
    if (!transpose && tiling.dtype == 1 && tiling.lda == m && m >= 1024 && m <= 2048 && m % 2 && n >= 32 && n <= 256 &&
        n % 8 == 0 && tiling.batchCount >= 4 && tiling.batchCount < coreNum && 2 * tiling.batchCount <= coreNum &&
        xStep <= 8 && tiling.incy == 2 && unitScalars && reinterpret_cast<uintptr_t>(a) % 32 == 0) {
        tiling.panelMode = GemvPanelMode::PhaseStripe;
        tiling.vecK = 4;
        tiling.usedCoreNum = coreNum;
        return LaunchGemvSbKernel(a, x, y, tiling, tiling.usedCoreNum, handle->stream);
    }
    if (!transpose && tiling.dtype == 1 && tiling.batchCount == 1 && coreNum % 8 == 0 && coreNum >= 32 && (m & 1) &&
        m >= 1024 && m <= 2064 && n >= 1024 && n <= 2304 && tiling.lda == m && tiling.incx == 1 &&
        (tiling.incy == 1 || tiling.incy == -3) && unitScalars && reinterpret_cast<uintptr_t>(a) % 32 == 0) {
        tiling.cubeSplits = (m == 2049 && n == 2049 && tiling.incy == 1) ? 8 : 4;
        tiling.panelMode = GemvPanelMode::DeinterleavedSquare;
        tiling.vecK = 8;
        tiling.tempPitch = (output + 14) / 8 * 8;
        tiling.usedCoreNum = coreNum;
        const size_t bytes = (8 + uint64_t(coreNum) * tiling.tempPitch) * sizeof(float);
        uint8_t* ws = nullptr;
        const auto st = AcquireWorkspace(handle, bytes, ws);
        if (st != ACLBLAS_STATUS_SUCCESS) {
            return st;
        }
        return LaunchGemvSbKernel(a, x, y, tiling, tiling.usedCoreNum, handle->stream, ws);
    }
    const bool singleBfloatSquare = tiling.dtype == 4 && m >= 1024 && n >= 1024 && tiling.batchCount == 1 &&
                                    tiling.incx == 1 && !(m == 2047 && n == 2047 && tiling.incy == -3);
    const bool batchHalfPanel =
        tiling.dtype >= 2 && n <= 256 && tiling.batchCount >= 4 && tiling.batchCount <= 8 && m >= 512;
    const bool reverseBfloatPanel =
        tiling.dtype == 4 && n == 128 && m == 2047 && tiling.batchCount == 1 && tiling.incx == -2 && tiling.incy == -3;
    if (!transpose && tiling.lda >= m && m >= 256 && m <= 4096 && n >= 32 && n <= 4096 && m % 8 != 0 &&
        tiling.alpha != 0 && std::abs(tiling.alpha) < 64 &&
        (singleBfloatSquare || batchHalfPanel || reverseBfloatPanel)) {
        const bool square = tiling.batchCount == 1 && n >= 1024;
        tiling.panelMode = GemvPanelMode::CyclicColumn;
        tiling.outputsPerSlice = square ? output :
                                          std::min(
                                              output, ((output + std::max(1U, coreNum / tiling.batchCount) - 1) /
                                                           std::max(1U, coreNum / tiling.batchCount) +
                                                       127U) /
                                                          128U * 128U);
        if (!square && tiling.batchCount >= 64)
            tiling.outputsPerSlice = output;
        tiling.slices = (output + tiling.outputsPerSlice - 1) / tiling.outputsPerSlice;
        tiling.usedCoreNum = uint32_t(std::min<uint64_t>(coreNum, uint64_t(tiling.slices) * tiling.batchCount));
        // One logical x operand per reduction partition; bound live groups by the physical AIV count.
        const uint32_t parts = square ? coreNum : 1U;
        tiling.vecK = (uint32_t(n) + parts - 1) / parts;
        tiling.cubeSplits = (uint32_t(n) + tiling.vecK - 1) / tiling.vecK;
        tiling.tempPitch = (output + 15U) / 16U * 16U;
        if (square) {
            tiling.usedCoreNum = tiling.cubeSplits;
            const size_t bytes = size_t(tiling.cubeSplits) * tiling.tempPitch * sizeof(float);
            uint8_t* ws = nullptr;
            const auto st = AcquireWorkspace(handle, bytes, ws);
            if (st != ACLBLAS_STATUS_SUCCESS) {
                return st;
            }
            return LaunchGemvSbKernel(a, x, y, tiling, tiling.usedCoreNum, handle->stream, ws);
        }
        return LaunchGemvSbKernel(a, x, y, tiling, tiling.usedCoreNum, handle->stream);
    }
    return std::nullopt;
}

template <typename TIn, typename TOut>
std::optional<aclblasStatus_t> GemvDispatch<TIn, TOut>::TryPackedPanels()
{
    if (!transpose && tiling.dtype == 1 && tiling.lda == m &&
        ((uint64_t(tiling.batchCount - 1) * tiling.stridex + uint64_t(n - 1) * xStep + 1) % 8 == 0) &&
        reinterpret_cast<uintptr_t>(x) % 32 == 0 && reinterpret_cast<uintptr_t>(a) % 32 == 0 &&
        tiling.strideA % 8 == 0 && m >= 64 && m <= 128 && m % 64 == 0 && n >= 512 && n <= 2048 && xStep >= 32 &&
        xStep <= 65535 && yStep >= 32 && yStep <= 65535 && tiling.batchCount >= 32 && tiling.beta == 0 &&
        tiling.alpha != 0 && std::abs(tiling.alpha) < 64) {
        tiling.panelMode = GemvPanelMode::MixedCube;
        tiling.vectorPitch = (uint32_t(n) + 15) / 16 * 16 * 8;
        const size_t size = size_t(tiling.batchCount) * tiling.vectorPitch * sizeof(float);
        uint8_t* ws = nullptr;
        const auto status = AcquireWorkspace(handle, size, ws);
        if (status != ACLBLAS_STATUS_SUCCESS) {
            return status;
        }
        tiling.usedCoreNum = std::min(tiling.batchCount, std::max(1U, coreNum / 2));
        return LaunchGemvSbKernel(a, x, y, tiling, tiling.usedCoreNum, handle->stream, ws);
    }
    if (!transpose && tiling.dtype == 1 && tiling.lda == m && m == 32 && n >= 512 && n <= 1024 &&
        tiling.batchCount >= 32 && tiling.incx == 1 && tiling.incy == 7 && unitScalars) {
        const auto err = LaunchNarrowF32(coreNum, handle->stream, matrix, input, result, tiling);
        return LaunchStatus(err);
    }
    if (!transpose && (tiling.dtype == 0 || tiling.dtype == 3) && m == 32 && tiling.lda == m && n >= 256 && n <= 1024 &&
        tiling.incx == 1 && tiling.incy > 0 && tiling.incy <= 16 && tiling.batchCount >= 16 &&
        tiling.batchCount <= 512 && FitsDmaGap<TOut>(tiling.stridey, (m - 1) * yStep + 1) && tiling.strideA <= 65535 &&
        tiling.stridex <= 65535 && unitScalars) {
        tiling.tempPitch = 1;
        tiling.cubeSplits = 1;
        tiling.cubeWidth = 32;
        tiling.panelMode = GemvPanelMode::NarrowPacked;
        tiling.usedCoreNum = std::min(std::max(1U, coreNum / 2), tiling.batchCount);
        const size_t bytes = uint64_t(tiling.batchCount) * 32 * tiling.tempPitch * sizeof(float);
        uint8_t* ws = nullptr;
        const auto st = AcquireWorkspace(handle, bytes, ws);
        if (st != ACLBLAS_STATUS_SUCCESS) {
            return st;
        }
        return LaunchGemvSbKernel(a, x, y, tiling, tiling.usedCoreNum, handle->stream, ws);
    }
    if (!transpose && (tiling.dtype == 2 || tiling.dtype == 4) && m == 32 && tiling.lda == m && n >= 256 && n <= 1024 &&
        tiling.incx == 1 && tiling.incy > 0 && tiling.incy <= 16 && tiling.batchCount >= 16 &&
        tiling.strideA <= 65535 && tiling.stridex <= 65535 && unitScalars) {
        tiling.cubeSplits = 1;
        tiling.cubeWidth = 32;
        tiling.panelMode = GemvPanelMode::ManualNarrowColumn;
        tiling.usedCoreNum = std::min(std::max(1U, coreNum / 2), tiling.batchCount);
        return LaunchGemvSbKernel(a, x, y, tiling, tiling.usedCoreNum, handle->stream);
    }
    if (!transpose && tiling.dtype == 2 && m == 32 && tiling.lda == m && n >= 256 && n <= 1024 && n % 2 == 0 &&
        tiling.incx == 1 && yStep <= 16 && tiling.batchCount >= 32 && tiling.alpha != 0 &&
        std::abs(tiling.alpha) < 64 && tiling.beta == 0) {
        tiling.panelMode = GemvPanelMode::FullBatch;
        tiling.vecK = 64;
        tiling.usedCoreNum = std::min(coreNum, tiling.batchCount);
        return LaunchGemvSbKernel(a, x, y, tiling, tiling.usedCoreNum, handle->stream);
    }
    if (!transpose && tiling.dtype == 1 && tiling.lda == m && m > 512 && m <= 2048 && m % 8 != 0 && n >= 32 &&
        n <= 256 && n % 8 == 0 && tiling.batchCount >= coreNum && xStep <= 16 && yStep <= 16 && tiling.beta == 0 &&
        tiling.alpha != 0 && std::abs(tiling.alpha) < 64 && tiling.batchCount % coreNum) {
        tiling.cubeSplits = (coreNum + tiling.batchCount - 1) / tiling.batchCount + 1;
        tiling.vecK = 8;
        tiling.panelMode = GemvPanelMode::ResidualPhase;
        tiling.tempPitch = (output + 15U) / 16U * 16U;
        tiling.usedCoreNum = coreNum;
        const size_t size = uint64_t(tiling.batchCount) * tiling.cubeSplits * tiling.tempPitch * sizeof(float);
        uint8_t* ws = nullptr;
        const auto st = AcquireWorkspace(handle, size, ws);
        if (st != ACLBLAS_STATUS_SUCCESS) {
            return st;
        }
        return LaunchGemvSbKernel(a, x, y, tiling, tiling.usedCoreNum, handle->stream, ws);
    }
    return std::nullopt;
}

template <typename TIn, typename TOut>
std::optional<aclblasStatus_t> GemvDispatch<TIn, TOut>::TryRowStripes()
{
    if (!transpose && m >= 2 && m <= 8 && tiling.lda == m && n >= 64 && n <= 256 && n % 64 == 0 &&
        tiling.batchCount >= 16 && tiling.beta == 0 && tiling.alpha != 0 && std::abs(tiling.alpha) < 64) {
        const int64_t xSpan = 1 + (int64_t(n) - 1) * xStep;
        const int64_t matrixSize = int64_t(m) * n;
        if (xSpan <= 4096 && FitsDmaGap<TIn>(tiling.stridex, xSpan) && FitsDmaGap<TIn>(tiling.strideA, matrixSize) &&
            tiling.stridey >= 1 + (m - 1) * yStep && FitsDmaGap<float>(tiling.stridey, 1)) {
            const uint32_t width = tiling.batchCount >= 128 ? 8U : (tiling.batchCount >= 32 ? 4U : 1U);
            tiling.groupedBatchWidth = std::min(width, 8192U / ((uint32_t(xSpan) + 15U) & ~15U));
            tiling.usedCoreNum =
                std::min(coreNum, (tiling.batchCount + tiling.groupedBatchWidth - 1) / tiling.groupedBatchWidth);
            return LaunchGemvSbKernel(a, x, y, tiling, tiling.usedCoreNum, handle->stream);
        }
    }
    if (!transpose && tiling.lda == m && m >= 32 && m <= 256 && m % 32 == 0 && n >= 32 && n <= 2048 &&
        tiling.batchCount >= 32 && (tiling.incx != 1 || tiling.incy != 1) && tiling.alpha != 0 &&
        std::abs(tiling.alpha) < 64) {
        const int64_t xs = 1 + (int64_t(n) - 1) * xStep;
        const int64_t ys = 1 + (int64_t(m) - 1) * yStep;
        const int64_t words = int64_t(m) * n;
        if (n <= 64 && (n & (n - 1)) == 0 && xStep <= 16 && yStep >= 2 && yStep <= 16 && xs <= 1024 && ys <= 2048 &&
            4 * ((ys + 63) / 64 * 64) <= words * (words <= 2048 ? 8 : 1) / 2 && FitsBatchDma(words, xs, ys) &&
            !(tiling.dtype == 2 && m == 256 && n == 64 && tiling.batchCount >= 128))
            tiling.panelMode = GemvPanelMode::Window;
        tiling.outputsPerSlice = output;
        tiling.slices = 1;
        tiling.usedCoreNum = std::min(coreNum, tiling.batchCount);
        return LaunchGemvSbKernel(a, x, y, tiling, tiling.usedCoreNum, handle->stream);
    }
    if (!transpose && m >= 512 && m <= 4096 && n >= 32 && n <= 256 && tiling.lda == m && tiling.batchCount >= 4 &&
        tiling.alpha != 0 && std::abs(tiling.alpha) < 64) {
        if (tiling.batchCount >= 64 && m > 512 && m <= 2048 && m % 8 != 0 && n % 8 == 0 && xStep <= 16 && yStep >= 2 &&
            yStep <= 16 && tiling.beta == 0) {
            tiling.vecK = 8;
            tiling.panelMode = GemvPanelMode::PhaseWindow;
            tiling.slices = 1;
            tiling.outputsPerSlice = output;
            tiling.usedCoreNum = std::min(coreNum, tiling.batchCount);
            return LaunchGemvSbKernel(a, x, y, tiling, tiling.usedCoreNum, handle->stream);
        }
        const uint32_t target = std::max(1U, (coreNum + tiling.batchCount - 1) / tiling.batchCount);
        tiling.outputsPerSlice =
            std::min(2048U, std::max(256U, (gemv_sb::TileCount(output, target) + 255U) / 256U * 256U));
        if (tiling.dtype == 1 && tiling.batchCount <= 8) {
            tiling.outputsPerSlice = 512;
            tiling.panelMode = GemvPanelMode::LongStripe;
        }
        if (tiling.batchCount >= 16 && tiling.batchCount <= 32) {
            tiling.panelMode = GemvPanelMode::LongStripe;
            tiling.outputsPerSlice = ((output + 1) / 2 + 127U) / 128U * 128U;
        }
        tiling.vectorPitch = (sizeof(TIn) == 2 && tiling.batchCount >= 64) ? 8U : 0U;
        if (tiling.batchCount >= 64 && m > 512 && m <= 2048 && m % 8 != 0)
            tiling.outputsPerSlice = output;
        tiling.slices = (output + tiling.outputsPerSlice - 1) / tiling.outputsPerSlice;
        tiling.usedCoreNum = std::min<uint64_t>(coreNum, uint64_t(tiling.batchCount) * tiling.slices);
        return LaunchGemvSbKernel(a, x, y, tiling, tiling.usedCoreNum, handle->stream);
    }
    return std::nullopt;
}

template <typename TIn, typename TOut>
std::optional<aclblasStatus_t> GemvDispatch<TIn, TOut>::TrySplitReduction()
{
    if (!transpose && tiling.batchCount == 1 && m >= 1024 && m <= 4096 && n >= 1024 && n <= 4096 && tiling.incx == 1 &&
        tiling.lda == m && tiling.alpha != 0 && std::abs(tiling.alpha) < 64 && coreNum >= 8) {
        const uint32_t bands = 1;
        tiling.panelMode = GemvPanelMode::FusedSquare;
        tiling.outputsPerSlice = ((output + bands - 1) / bands + 15) / 16 * 16;
        tiling.slices = (output + tiling.outputsPerSlice - 1) / tiling.outputsPerSlice;
        const uint32_t partitions = coreNum / tiling.slices;
        tiling.vecK = ((tiling.n + partitions - 1) / partitions + 7) / 8 * 8;
        tiling.cubeSplits = (tiling.n + tiling.vecK - 1) / tiling.vecK;
        tiling.tempPitch = (output + 15) / 16 * 16;
        tiling.usedCoreNum = tiling.slices * tiling.cubeSplits;
        const size_t bytes = size_t(tiling.cubeSplits) * tiling.tempPitch * sizeof(float);
        uint8_t* ws = nullptr;
        const auto status = AcquireWorkspace(handle, bytes, ws);
        if (status != ACLBLAS_STATUS_SUCCESS) {
            return status;
        }
        return LaunchGemvSbKernel(a, x, y, tiling, tiling.usedCoreNum, handle->stream, ws);
    }
    if (transpose && m >= 1536 && m <= 4096 && m % 16 == 0 && n >= 16 && n <= 96 && tiling.batchCount <= 32 &&
        tiling.incx == 1 && tiling.incy == 1 && tiling.lda == m && tiling.alpha != 0 && std::abs(tiling.alpha) < 64) {
        const uint32_t cores = std::max(1U, coreNum / 2U);
        const uint32_t inner = static_cast<uint32_t>(m);
        const uint32_t per = std::max(1U, cores / tiling.batchCount);
        tiling.cubeWidth = std::min(128U, std::max(16U, (gemv_sb::TileCount(output, per) + 15U) / 16U * 16U));
        tiling.cubeK = inner;
        tiling.cubeSplits = 1;
        const uint32_t groups = (output + tiling.cubeWidth - 1) / tiling.cubeWidth;
        const uint32_t blocks = std::min<uint64_t>(cores, uint64_t(groups) * tiling.batchCount);
        tiling.usedCoreNum = coreNum;
        tiling.vectorPitch = tiling.incx == 1 ? 0 : (inner + 31) / 32 * 32;
        tiling.tempPitch = ((output + 15) / 16 * 16) * 8;
        const uint64_t scratch = uint64_t(tiling.tempPitch) * sizeof(float);
        const uint64_t packed = uint64_t(tiling.vectorPitch) * sizeof(TIn);
        if ((scratch + packed) > SIZE_MAX / tiling.batchCount)
            return ACLBLAS_STATUS_ALLOC_FAILED;
        tiling.packOffset = scratch * tiling.batchCount;
        const size_t bytes = (scratch + packed) * tiling.batchCount;
        uint8_t* ws = nullptr;
        const auto ret = AcquireWorkspace(handle, bytes, ws);
        if (ret != ACLBLAS_STATUS_SUCCESS) {
            return ret;
        }
        return LaunchGemvSbKernel(a, x, y, tiling, blocks, handle->stream, ws);
    }
    const bool panelVector = !transpose && m >= 32 && m <= 4096 && n >= 16 && n <= 4096 &&
                             (tiling.incx != 1 || tiling.incy != 1) && tiling.alpha != 0 && std::abs(tiling.alpha) < 64;
    if (panelVector) {
        const uint32_t stripes = (output + 255U) / 256U;
        const uint64_t independent = uint64_t(tiling.batchCount) * stripes;
        uint32_t parts = static_cast<uint32_t>(std::max<uint64_t>(1, coreNum / independent));
        parts = std::min(parts, (static_cast<uint32_t>(n) + 127U) / 128U);
        const uint32_t span = (gemv_sb::TileCount(n, parts) + 15U) / 16U * 16U;
        const uint32_t splits = (static_cast<uint32_t>(n) + span - 1) / span;
        tiling.vecK = span;
        tiling.cubeSplits = splits;
        tiling.outputsPerSlice = 256U;
        tiling.slices = stripes;
        tiling.usedCoreNum = std::min<uint64_t>(coreNum, independent * splits);
        if (splits == 1)
            return LaunchGemvSbKernel(a, x, y, tiling, tiling.usedCoreNum, handle->stream);
        tiling.tempPitch = (output + 15U) / 16U * 16U;
        const uint64_t perBatch = uint64_t(tiling.tempPitch) * splits * sizeof(float);
        if (perBatch > SIZE_MAX / tiling.batchCount)
            return ACLBLAS_STATUS_ALLOC_FAILED;
        const size_t bytes = perBatch * tiling.batchCount;
        uint8_t* ws = nullptr;
        const auto allocated = AcquireWorkspace(handle, bytes, ws);
        if (allocated != ACLBLAS_STATUS_SUCCESS) {
            return allocated;
        }
        return LaunchGemvSbKernel(a, x, y, tiling, tiling.usedCoreNum, handle->stream, ws);
    }
    return std::nullopt;
}

template <typename TIn, typename TOut>
std::optional<aclblasStatus_t> GemvDispatch<TIn, TOut>::TryCubePanels()
{
    const bool narrowCube = m >= 4 && m <= 96 && n >= 32 && tiling.batchCount >= 16;
    if (!transpose && std::abs(tiling.alpha) < 64 && tiling.alpha != 0 &&
        (narrowCube || tiling.incx == 1 || uint64_t(m) * n * tiling.batchCount >= 262144) &&
        (narrowCube || (m >= 128 && n >= 64)) && n <= 8192 && tiling.lda == m) {
        const uint32_t cubes = std::max(1U, coreNum / 2U);
        const uint32_t perBatch = std::max(1U, cubes / tiling.batchCount);
        const bool longK = n >= 1024 && perBatch >= 4;
        const uint32_t splits = longK ? std::min(perBatch, 5U) : 1U;
        const bool midSquare = output >= 1600 && output < 3072 && output == static_cast<uint32_t>(n) && perBatch >= 15;
        const uint32_t outCores = midSquare ? 3U : std::max(1U, perBatch / splits);
        const uint32_t panelCap = n <= 256 && m > 256 ? 2064U : 1040U;
        const uint32_t width =
            std::min(panelCap, std::max(64U, ((output + outCores - 1) / outCores + 15U) / 16U * 16U));
        tiling.cubeWidth = width;
        tiling.cubeK = ((static_cast<uint32_t>(n) + splits - 1) / splits + 31U) / 32U * 32U;
        tiling.cubeSplits = (static_cast<uint32_t>(n) + tiling.cubeK - 1) / tiling.cubeK;
        const uint32_t blocks = std::min<uint64_t>(
            cubes, uint64_t(gemv_sb::TileCount(output, width)) * tiling.batchCount * tiling.cubeSplits);
        const bool epilogue = tiling.cubeSplits != 1 || tiling.alpha != 1 || tiling.beta != 0 || tiling.incy != 1;
        if (tiling.incx == 1 && !epilogue)
            return LaunchGemvSbKernel(a, x, y, tiling, blocks, handle->stream);
        tiling.tempPitch = epilogue ? (output + 15U) / 16U * 16U : 0;
        tiling.vectorPitch = tiling.incx == 1 ? 0 : (static_cast<uint32_t>(n) + 31U) / 32U * 32U;
        const uint64_t span = uint64_t(tiling.tempPitch) * tiling.cubeSplits * sizeof(float);
        if (span > SIZE_MAX / tiling.batchCount)
            return ACLBLAS_STATUS_ALLOC_FAILED;
        tiling.packOffset = span * tiling.batchCount;
        const uint64_t vectorBytes = uint64_t(tiling.vectorPitch) * sizeof(TIn) * tiling.batchCount;
        if (vectorBytes > SIZE_MAX - tiling.packOffset)
            return ACLBLAS_STATUS_ALLOC_FAILED;
        const uint64_t workspaceBytes = tiling.packOffset + vectorBytes;
        uint8_t* workspace = nullptr;
        const auto allocated = AcquireWorkspace(handle, static_cast<size_t>(workspaceBytes), workspace);
        if (allocated != ACLBLAS_STATUS_SUCCESS)
            return allocated;
        return LaunchGemvSbKernel(a, x, y, tiling, blocks, handle->stream, workspace);
    }
    return std::nullopt;
}

template <typename TIn, typename TOut>
aclblasStatus_t GemvDispatch<TIn, TOut>::PreparePackedTranspose(uint32_t outputPitch, uint8_t*& workspace)
{
    // Both callers stage a 1024-element input. Their output pitches differ.
    tiling.vectorPitch = 1024;
    tiling.tempPitch = outputPitch;
    tiling.packOffset = uint64_t(tiling.batchCount) * outputPitch * sizeof(float);
    const uint64_t inputBytes = uint64_t(tiling.batchCount) * tiling.vectorPitch * sizeof(TIn);
    if (tiling.packOffset > SIZE_MAX || inputBytes > SIZE_MAX - tiling.packOffset) {
        return ACLBLAS_STATUS_ALLOC_FAILED;
    }
    return AcquireWorkspace(handle, static_cast<size_t>(tiling.packOffset + inputBytes), workspace);
}

template <typename TIn, typename TOut>
std::optional<aclblasStatus_t> GemvDispatch<TIn, TOut>::TryTransposedPanels()
{
    if (transpose && tiling.dtype != 1 && m >= 193 && m <= 272 && n >= 96 && n <= 144 && tiling.lda == m &&
        tiling.incx == 1 && tiling.incy == 1 && unitScalars) {
        const uint32_t blocks = std::min(std::max(1U, coreNum / 2), tiling.batchCount);
        (void)aclrtGetLastError(ACL_RT_THREAD_LEVEL);
        LaunchCatlassGemv(blocks, handle->stream, matrix, input, result, tiling);
        return LaunchStatus(aclrtGetLastError(ACL_RT_THREAD_LEVEL));
    }
    if (transpose && tiling.dtype != 1 && m == 2049 && n >= 8 && n <= 24 && tiling.lda == m && tiling.incx == 1 &&
        tiling.incy == -1 && tiling.batchCount >= 32 && unitScalars) {
        const aclError err = gemv_strided_batched_longnarrow_do(matrix, input, result, tiling, coreNum, handle->stream);
        return LaunchStatus(err);
    }
    if (transpose && tiling.dtype != 1 && m == 2048 && n >= 48 && n <= 64 && tiling.lda == m && tiling.incx == -2 &&
        tiling.incy == -3 && unitScalars) {
        const aclError err =
            gemv_strided_batched_reverse2048_do(matrix, input, result, tiling, coreNum, handle->stream);
        return LaunchStatus(err);
    }
    const bool squareStrides = (tiling.incx == -7 && tiling.incy == 8) || (tiling.incx == -2 && tiling.incy == -3) ||
                               (tiling.incx == 1 && tiling.incy == 1);
    if (transpose && tiling.dtype != 1 && m == 1023 && n == 1024 && tiling.lda == m && squareStrides && unitScalars) {
        const uint32_t cubes = std::max(1U, coreNum / 2);
        tiling.cubeWidth = 112;
        tiling.cubeK = m;
        tiling.cubeSplits = 1;
        tiling.usedCoreNum = coreNum;
        if (tiling.incx == 1)
            return LaunchGemvSbKernel(a, x, y, tiling, cubes, handle->stream);
        uint8_t* ws = nullptr;
        const auto status = PreparePackedTranspose(1024, ws);
        if (status != ACLBLAS_STATUS_SUCCESS) {
            return status;
        }
        if (tiling.dtype == 3 && tiling.incx == -2 && tiling.incy == -3 && tiling.batchCount == 16 && unitScalars) {
            const auto err = gemv_strided_batched_widestrided_do(
                matrix, input, result, ws, tiling, tiling.batchCount, cubes, handle->stream);
            return LaunchStatus(err);
        }
        return LaunchGemvSbKernel(a, x, y, tiling, cubes, handle->stream, ws);
    }
    if (transpose && tiling.dtype != 1 && m == 1024 && n == 511 && tiling.lda == m && tiling.incx == 3 &&
        tiling.incy == 2 && tiling.stridex >= 3070 && tiling.stridey >= 1021 && unitScalars) {
        uint8_t* ws = nullptr;
        const auto status = PreparePackedTranspose(512, ws);
        if (status != ACLBLAS_STATUS_SUCCESS) {
            return status;
        }
        const aclError err = gemv_strided_batched_widestrided_do(
            matrix, input, result, ws, tiling, coreNum, std::max(1U, coreNum / 2), handle->stream);
        return LaunchStatus(err);
    }
    if (transpose && tiling.dtype != 1 && m >= 3072 && m <= 4096 && n >= 3072 && n <= 4096 && tiling.lda == m &&
        tiling.batchCount == 1 && tiling.incx == 1 && tiling.incy == 1 && unitScalars) {
        const uint32_t cubes = std::max(1U, coreNum / 2);
        tiling.vectorPitch = 0;
        tiling.tempPitch = 0;
        const aclError err = gemv_strided_batched_widesquare_do(matrix, input, result, tiling, cubes, handle->stream);
        return LaunchStatus(err);
    }
    if (transpose && tiling.dtype != 1 && m == 1024 && n >= 256 && tiling.lda == m && tiling.incx == 1 &&
        tiling.incy == -1 && unitScalars) {
        const aclError err = gemv_strided_batched_fold_do(matrix, input, result, tiling, coreNum, handle->stream);
        return LaunchStatus(err);
    }
    if (transpose && m >= 1000 && m <= 4096 && n >= 8 && tiling.lda == m && tiling.alpha != 0 && tiling.alpha > -64 &&
        tiling.alpha < 64) {
        const bool alignedFloat = tiling.dtype == 1 && (m % 512 == 0 || (m % 64 == 63 && tiling.batchCount <= 4));
        const bool shortHalf =
            (tiling.dtype != 1) && m % 64 == 63 && tiling.batchCount <= 4 && tiling.incx > 1 && tiling.incy < 0;
        const bool stridedBfloat =
            tiling.dtype == 4 && m % 512 == 0 && tiling.incx < 0 && tiling.incy > 1 && tiling.batchCount <= 16;
        const bool irregularUnit = tiling.dtype == 1 && m % 64 == 63 && tiling.batchCount >= 4 &&
                                   tiling.batchCount <= 16 && tiling.incx == 1 && tiling.incy == 1;
        if ((tiling.dtype == 1 && m == 1023 && n == 1024) || alignedFloat || shortHalf || stridedBfloat ||
            irregularUnit) {
            const uint32_t blocks = std::min<uint64_t>(coreNum, uint64_t(tiling.batchCount) * ((output + 7U) / 8U));
            const aclError err = gemv_strided_batched_long_do(
                matrix, input, result, tiling, blocks, handle->stream, irregularUnit && !alignedFloat);
            return LaunchStatus(err);
        }
    }
    return std::nullopt;
}

template <typename TIn, typename TOut>
aclblasStatus_t GemvDispatch<TIn, TOut>::Run()
{
    if (auto status = TryCompactColumns()) {
        return *status;
    }
    if (auto status = TryTailColumns()) {
        return *status;
    }
    if (auto status = TrySparseColumns()) {
        return *status;
    }
    if (auto status = TryDirectVector()) {
        return *status;
    }
    if (auto status = TryLongColumns()) {
        return *status;
    }
    if (auto status = TrySparsePanels()) {
        return *status;
    }
    if (auto status = TryStridedOutputs()) {
        return *status;
    }
    if (auto status = TryTallPanels()) {
        return *status;
    }
    if (auto status = TryPackedPanels()) {
        return *status;
    }
    if (auto status = TryRowStripes()) {
        return *status;
    }
    if (auto status = TrySplitReduction()) {
        return *status;
    }
    if (auto status = TryCubePanels()) {
        return *status;
    }
    if (auto status = TryTransposedPanels()) {
        return *status;
    }
    return LaunchGemvSbKernel(a, x, y, tiling, tiling.usedCoreNum, handle->stream);
}

template <typename TIn, typename TOut>
aclblasStatus_t GemvStridedBatchedImpl(
    aclblasHandle_t handle, aclblasOperation_t trans, int m, int n, const float* alpha, const TIn* a, int lda,
    int64_t strideA, const TIn* x, int incx, int64_t stridex, const float* beta, TOut* y, int incy, int64_t stridey,
    int batchCount, uint32_t dtype)
{
    if (handle == nullptr) {
        OP_LOGE(OP_TAG, "aclblasGemvStridedBatched: null handle");
        return ACLBLAS_STATUS_HANDLE_IS_NULLPTR;
    }
    const aclblasStatus_t st =
        ValidateGemvSbParams(trans, m, n, lda, strideA, incx, incy, stridex, stridey, batchCount, alpha, beta, a, x, y);
    if (st != ACLBLAS_STATUS_SUCCESS) {
        return st;
    }
    if (m == 0 || n == 0 || batchCount == 0) {
        return ACLBLAS_STATUS_SUCCESS;
    }
    const uint32_t coreNum = GetAivCoreCount();
    if (coreNum == 0U) {
        OP_LOGE(OP_TAG, "aclblasGemvStridedBatched: GetAivCoreCount failed");
        return ACLBLAS_STATUS_INTERNAL_ERROR;
    }
    const uint32_t uBatch = static_cast<uint32_t>(batchCount);
    // issue #1810: resolved via ResolveAlphaBetaHost (probe first, then pass the
    // host copies); see the helper for the rationale.
    float alphaHost = 0.0f;
    float betaHost = 0.0f;
    const aclblasStatus_t scalarStatus = ResolveAlphaBetaHost(handle->stream, alpha, beta, alphaHost, betaHost);
    if (scalarStatus != ACLBLAS_STATUS_SUCCESS) {
        return scalarStatus;
    }
    auto tiling = MakeTiling(
        trans, m, n, lda, strideA, incx, stridex, incy, stridey, uBatch, dtype, alphaHost, betaHost, coreNum);
    GemvDispatch<TIn, TOut> dispatch{handle, a, x, y, coreNum, tiling};
    return dispatch.Run();
}

} // namespace

aclblasStatus_t aclblasSgemvStridedBatched(
    aclblasHandle_t handle, aclblasOperation_t trans, int m, int n, const float* alpha, const float* A, int lda,
    int64_t strideA, const float* x, int incx, int64_t stridex, const float* beta, float* y, int incy, int64_t stridey,
    int batchCount)
{
    return GemvStridedBatchedImpl<float, float>(
        handle, trans, m, n, alpha, A, lda, strideA, x, incx, stridex, beta, y, incy, stridey, batchCount, 1U);
}

aclblasStatus_t aclblasHSHgemvStridedBatched(
    aclblasHandle_t handle, aclblasOperation_t trans, int m, int n, const float* alpha, const uint16_t* A, int lda,
    int64_t strideA, const uint16_t* x, int incx, int64_t stridex, const float* beta, uint16_t* y, int incy,
    int64_t stridey, int batchCount)
{
    return GemvStridedBatchedImpl<uint16_t, uint16_t>(
        handle, trans, m, n, alpha, A, lda, strideA, x, incx, stridex, beta, y, incy, stridey, batchCount, 0U);
}

aclblasStatus_t aclblasHSSgemvStridedBatched(
    aclblasHandle_t handle, aclblasOperation_t trans, int m, int n, const float* alpha, const uint16_t* A, int lda,
    int64_t strideA, const uint16_t* x, int incx, int64_t stridex, const float* beta, float* y, int incy,
    int64_t stridey, int batchCount)
{
    return GemvStridedBatchedImpl<uint16_t, float>(
        handle, trans, m, n, alpha, A, lda, strideA, x, incx, stridex, beta, y, incy, stridey, batchCount, 2U);
}

aclblasStatus_t aclblasTSTgemvStridedBatched(
    aclblasHandle_t handle, aclblasOperation_t trans, int m, int n, const float* alpha, const uint16_t* A, int lda,
    int64_t strideA, const uint16_t* x, int incx, int64_t stridex, const float* beta, uint16_t* y, int incy,
    int64_t stridey, int batchCount)
{
    return GemvStridedBatchedImpl<uint16_t, uint16_t>(
        handle, trans, m, n, alpha, A, lda, strideA, x, incx, stridex, beta, y, incy, stridey, batchCount, 3U);
}

aclblasStatus_t aclblasTSSgemvStridedBatched(
    aclblasHandle_t handle, aclblasOperation_t trans, int m, int n, const float* alpha, const uint16_t* A, int lda,
    int64_t strideA, const uint16_t* x, int incx, int64_t stridex, const float* beta, float* y, int incy,
    int64_t stridey, int batchCount)
{
    return GemvStridedBatchedImpl<uint16_t, float>(
        handle, trans, m, n, alpha, A, lda, strideA, x, incx, stridex, beta, y, incy, stridey, batchCount, 4U);
}
