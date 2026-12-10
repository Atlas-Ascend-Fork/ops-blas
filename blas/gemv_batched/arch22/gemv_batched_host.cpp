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
 * \file gemv_batched_host.cpp
 * \brief Host-side API for batched real GEMV (arch22 / dav-2201):
 *        y[i] = alpha * op(A[i]) * x[i] + beta * y[i].
 */

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <numeric>

#include "acl/acl.h"
#include "cann_ops_blas.h"
#include "common/helper/aclblas_handle_internal.h"
#include "common/helper/gemv_batched_span_check.h"
#include "common/helper/host_utils.h"
#include "gemv_batched_kernel.h"
#include "gemv_batched_tiling_data.h"
#include "log/log.h"

namespace {

constexpr const char* OP_TAG = "aclblasGemvBatched";

// Common alignment and element-size constants (32-byte UB/GM block granularity).
constexpr uint32_t FP32_ALIGN_ELEMS = 8U;
constexpr uint32_t FP16_ALIGN_ELEMS = 16U;
constexpr uint64_t FP32_ELEM_BYTES = sizeof(float);
constexpr uint64_t FP16_ELEM_BYTES = sizeof(uint16_t);
constexpr uint64_t BYTES_PER_MIB = 1024ULL * 1024ULL;
constexpr uint64_t UINT32_MAX_U64 = 0xFFFFFFFFULL;

// Scalar dispatch thresholds.
constexpr float SCALAR_ZERO = 0.0F;
constexpr float SCALAR_ONE = 1.0F;
constexpr float HP_ALPHA_THRESHOLD = 64.0F;

// General tiling and wave-balancing thresholds.
constexpr uint32_t SINGLE_TILE = 1U;
constexpr uint32_t DOUBLE_TILE = 2U;
constexpr uint32_t SMALL_BATCH_TWO_WAVES = 2U;
constexpr uint32_t SMALL_BATCH_FOUR = 4U;
constexpr uint32_t SMALL_BATCH_EIGHT = 8U;
constexpr uint32_t SMALL_BATCH_SIXTEEN = 16U;
constexpr uint32_t SMALL_M_MAX = 16U;
constexpr uint32_t SMALL_M_MIN_N = 64U;
constexpr uint32_t PRESET_OPN_LARGE_M_MIN = 128U;
constexpr uint32_t FULL_TILE_MAX_M = 4096U;
constexpr uint32_t N_ROW_TILE_MAX = 256U;
constexpr uint32_t PRESET_OPN_M512 = 512U;
constexpr uint32_t PRESET_OPN_N1024 = 1024U;
constexpr uint32_t FLAT_N_MIN_M = 17U;
constexpr uint32_t FLAT_N_MAX_M = 184U;
constexpr uint32_t FLAT_N_MIN_N = 16U;
constexpr uint64_t FLAT_N_MIN_ELEMS = 131072ULL;
constexpr uint32_t HUGE_OPN_MIN_M = 2048U;
constexpr uint32_t HUGE_OPN_MAX_N = 128U;
constexpr uint32_t HUGE_OPN_TILES = 5U;

constexpr uint64_t TINY_TOTAL_ELEMS = 4096ULL;
constexpr uint64_t SMALL_STRIDE_MAX = 16ULL;
constexpr uint32_t STRIDE_GATHER_MIN_IN_DIM = 64U;
constexpr uint32_t STRIDE_GATHER_OUT_IN_RATIO = 4U;

constexpr uint64_t LOW_BATCH_MAX_ELEMS = 1048576ULL;
constexpr uint32_t LOW_BATCH_WAVE_SLACK = 2U;
constexpr uint32_t LOW_BATCH_MIN_COLS_PER_WAVE = 32U;
constexpr uint32_t LOW_BATCH_FLAT_MIN_N = 64U;
constexpr uint32_t LOW_BATCH_FLAT_MAX_N = 512U;
constexpr uint64_t LOW_BATCH_FLAT_MAX_ELEMS = 262144ULL;

constexpr uint32_t KEEP_SINGLE_T_FP32_MAX_M = 256U;
constexpr uint32_t KEEP_SINGLE_T_16B_MAX_M = 513U;
constexpr uint32_t KEEP_SINGLE_T_SPLIT_N = 2048U;

constexpr uint32_t MIN_CHUNK_OPN_TINY = 32U;
constexpr uint32_t MIN_CHUNK_OPN_FP32 = 64U;
constexpr uint32_t MIN_CHUNK_OPN_16B = 128U;
constexpr uint32_t MIN_CHUNK_OPT_LARGE_M = 8U;
constexpr uint32_t MIN_CHUNK_OPT_DEFAULT = 32U;
constexpr uint32_t MIN_CHUNK_OPT_LARGE_M_THRESHOLD = 512U;

constexpr uint64_t WAVE_SKEW_LOW_BATCH_ELEMS = 1048576ULL;
constexpr uint32_t WAVE_SKEW_HUGE_OUT_DIM = 2048U;
constexpr uint32_t WAVE_SKEW_TINY_IN_DIM = 64U;
constexpr uint64_t WAVE_SKEW_HUGE_ELEMS = 16777216ULL;
constexpr uint32_t WAVE_SKEW_HUGE_OUT_MIN = 512U;
constexpr uint64_t WAVE_SKEW_UNIT_Y_ELEMS = 2097152ULL;

// Split-K OP_N thresholds.
constexpr uint32_t SPLITK_MAX_BATCH = 8U;
constexpr uint32_t SPLITK_MIN_N = 256U;
constexpr uint32_t SPLITK_SMALL_M_MIN = 32U;
constexpr uint32_t SPLITK_SMALL_M_MAX = 256U;
constexpr uint64_t SPLITK_SMALL_MIN_ELEMS = 16384ULL;
constexpr uint32_t SPLITK_LARGE_MAX_BATCH = 4U;
constexpr uint64_t SPLITK_LARGE_MIN_ELEMS = 250000ULL;
constexpr uint32_t SPLITK_WS_M_ALIGN = 16U;

// Scale-only kernel tiling constant.
constexpr uint32_t SCALE_TILE_ELEMS = 256U;

// OP_T/C specialized kernel routing thresholds.
constexpr uint32_t T1_TINY_MAX_N = 16U;
constexpr uint32_t T1_TINY_UNIT_Y_BATCH_PER_CORE = 32U;
constexpr uint32_t T1_TINY_STRIDED_BATCH_PER_CORE = 16U;
constexpr uint32_t T1_TINY_STRIDED_MIN_BATCH = 64U;

constexpr uint64_t SMALLN_MAX_STRIDE = 0x10000000ULL;
constexpr uint32_t SMALLN_MAX_M = 512U;
constexpr uint32_t SMALLN_MAX_N = 15U;
constexpr uint32_t SMALLN_STRIDED_MAX_M = 64U;
constexpr uint32_t SMALLN_STRIDED_FP32_MAX_N = 64U;
constexpr uint32_t SMALLN_STRIDED_16B_MAX_N = 17U;

constexpr uint32_t FLAT_T_MIN_M = 9U;
constexpr uint32_t FLAT_T_MAX_M = 129U;
constexpr uint32_t FLAT_T_MIN_N = 16U;
constexpr uint64_t FLAT_T_MIN_ELEMS = 4096ULL;

constexpr uint32_t SINGLE_FLAT_MIN_M = 17U;
constexpr uint64_t SINGLE_FLAT_INCY = 2ULL;
constexpr uint32_t SINGLE_FLAT_MAX_COLS = 112U;

constexpr uint32_t FLAT_MID_MIN_M = 130U;
constexpr uint32_t FLAT_MID_MAX_M = 520U;
constexpr uint32_t FLAT_MID_FP32_MIN_N = 32U;
constexpr uint32_t FLAT_MID_16B_LARGE_N = 1024U;
constexpr uint32_t FLAT_MID_16B_MED_N = 512U;
constexpr uint32_t FLAT_MID_16B_MAX_BATCH = 32U;

constexpr uint32_t BIGM_PIN_MIN_M = 512U;
constexpr uint32_t BIGM_PIN_M_ALIGN = 512U;
constexpr uint32_t BIGM_PIN_MAX_N = 64U;
constexpr uint64_t BIGM_PIN_MAX_X_STRIDE_BYTES = 256ULL;
constexpr uint64_t BIGM_PIN_MIN_TOTAL_BYTES = 180ULL * BYTES_PER_MIB;
constexpr uint64_t BIGM_PIN_MAX_A_BYTES = 120ULL * BYTES_PER_MIB;

constexpr uint32_t BIGM_MIN_M = 1984U;
constexpr uint32_t BIGM_FLAT_F32_MAX_M = 2048U;
constexpr uint32_t BIGM_FLAT_F32_MIN_N = 256U;
constexpr uint64_t BIGM_FLAT_F32_MIN_ELEMS = 40000000ULL;
constexpr uint32_t BIGM_STRIDED_MIN_M = 1000U;

uint64_t AbsStrideU64(int32_t inc)
{
    const int64_t v = static_cast<int64_t>(inc);
    return static_cast<uint64_t>(v > 0 ? v : -v);
}

uint32_t SafeDivU32Host(uint32_t num, uint32_t den) { return (den > 0U) ? (num / den) : num; }

uint32_t GetCachedAivCoreCount()
{
    static uint32_t cachedCores = 0U;
    if (cachedCores == 0U) {
        cachedCores = GetAivCoreCount();
    }
    return cachedCores;
}

uint32_t ResolveActiveCoreNum(const GemvBatchedTilingPolicy& policy)
{
    const uint32_t availCores = GetCachedAivCoreCount();
    if (availCores == 0U) {
        OP_LOGE(OP_TAG, "GetAivCoreCount failed");
        return 0U;
    }
    return (policy.maxAivCores > 0U) ? std::min(availCores, policy.maxAivCores) : availCores;
}

aclblasStatus_t ResolveGemvBatchedScalarLocations(
    aclblasHandle_t handle, const float* alpha, const float* beta, bool& alphaDevice, bool& betaDevice)
{
    if (handle->cher2k_scalar_location_valid && handle->cher2k_scalar_alpha_ptr == alpha &&
        handle->cher2k_scalar_beta_ptr == beta) {
        alphaDevice = handle->cher2k_scalar_alpha_device;
        betaDevice = handle->cher2k_scalar_beta_device;
        return ACLBLAS_STATUS_SUCCESS;
    }
    aclblasStatus_t st = CheckPtrLocation(alpha, &alphaDevice);
    if (st != ACLBLAS_STATUS_SUCCESS) {
        OP_LOGE(OP_TAG, "read alpha location failed, ret=%d", static_cast<int>(st));
        return st;
    }
    st = CheckPtrLocation(beta, &betaDevice);
    if (st != ACLBLAS_STATUS_SUCCESS) {
        OP_LOGE(OP_TAG, "read beta location failed, ret=%d", static_cast<int>(st));
        return st;
    }
    handle->cher2k_scalar_location_valid = true;
    handle->cher2k_scalar_alpha_ptr = alpha;
    handle->cher2k_scalar_beta_ptr = beta;
    handle->cher2k_scalar_alpha_device = alphaDevice;
    handle->cher2k_scalar_beta_device = betaDevice;
    return ACLBLAS_STATUS_SUCCESS;
}

aclblasStatus_t ReadGemvBatchedScalars(
    aclblasHandle_t handle, const float* alpha, const float* beta, float& alphaVal, float& betaVal)
{
    bool alphaDevice = false;
    bool betaDevice = false;
    const aclblasStatus_t locRet = ResolveGemvBatchedScalarLocations(handle, alpha, beta, alphaDevice, betaDevice);
    if (locRet != ACLBLAS_STATUS_SUCCESS) {
        return locRet;
    }
    if (!alphaDevice) {
        alphaVal = *alpha;
    } else if (
        aclrtMemcpyAsync(
            &alphaVal, sizeof(alphaVal), alpha, sizeof(alphaVal), ACL_MEMCPY_DEVICE_TO_HOST, handle->stream) !=
        ACL_SUCCESS) {
        OP_LOGE(OP_TAG, "read device alpha failed");
        return ACLBLAS_STATUS_INTERNAL_ERROR;
    }
    if (!betaDevice) {
        betaVal = *beta;
    } else if (
        aclrtMemcpyAsync(&betaVal, sizeof(betaVal), beta, sizeof(betaVal), ACL_MEMCPY_DEVICE_TO_HOST, handle->stream) !=
        ACL_SUCCESS) {
        OP_LOGE(OP_TAG, "read device beta failed");
        return ACLBLAS_STATUS_INTERNAL_ERROR;
    }
    if ((alphaDevice || betaDevice) && aclrtSynchronizeStream(handle->stream) != ACL_SUCCESS) {
        OP_LOGE(OP_TAG, "sync device scalars failed");
        return ACLBLAS_STATUS_INTERNAL_ERROR;
    }
    return ACLBLAS_STATUS_SUCCESS;
}

uint32_t ChoosePresetOpNTiles(uint32_t m, uint32_t n, uint32_t batchCount, uint32_t coreNum)
{
    if (m <= SMALL_M_MAX && n >= SMALL_M_MIN_N) {
        return SINGLE_TILE;
    }
    // Preserve contiguous full-column bursts when batchCount saturates cores.
    if (m > PRESET_OPN_LARGE_M_MIN && m <= FULL_TILE_MAX_M && batchCount >= coreNum) {
        return SINGLE_TILE;
    }
    // For OP_N m==512, bc==16, n>=1024: 2 tiles/batch yields 32 cores x 256-row exact tiles.
    if (m == PRESET_OPN_M512 && batchCount == SMALL_BATCH_SIXTEEN && n >= PRESET_OPN_N1024) {
        return DOUBLE_TILE;
    }
    if (m >= FLAT_N_MIN_M && m <= FLAT_N_MAX_M && batchCount >= coreNum) {
        return SINGLE_TILE;
    }
    return 0U;
}

uint32_t ChooseLowBatchOpTTiles(uint32_t m, uint32_t n, uint32_t batchCount, uint32_t coreNum, uint64_t totalElems)
{
    if (batchCount <= SINGLE_TILE || batchCount >= coreNum || totalElems > LOW_BATCH_MAX_ELEMS) {
        return 0U;
    }
    const uint32_t singleWave = SafeDivU32Host(coreNum, batchCount);
    if (singleWave >= DOUBLE_TILE && singleWave * batchCount >= coreNum - LOW_BATCH_WAVE_SLACK &&
        n >= singleWave * LOW_BATCH_MIN_COLS_PER_WAVE) {
        return singleWave;
    }
    if (batchCount == SMALL_BATCH_SIXTEEN && m >= FLAT_T_MIN_M && m <= FLAT_T_MAX_M && n >= LOW_BATCH_FLAT_MIN_N &&
        n <= LOW_BATCH_FLAT_MAX_N && totalElems <= LOW_BATCH_FLAT_MAX_ELEMS) {
        return DOUBLE_TILE;
    }
    return 0U;
}

uint32_t ChoosePresetOpTTiles(
    uint32_t dtype, uint32_t m, uint32_t n, uint64_t absIncy, uint32_t batchCount, uint32_t coreNum)
{
    // Keep a one-row short transpose on one core per batch so its output is written together.
    if (m == SINGLE_TILE && n <= T1_TINY_MAX_N) {
        return SINGLE_TILE;
    }
    // Keep tiny batched shapes single-tile per batch so they stay on the fused SmallN fast path.
    if (m <= SMALL_M_MAX && n <= SMALLN_MAX_N && batchCount >= SMALL_BATCH_SIXTEEN) {
        return SINGLE_TILE;
    }
    const uint64_t totalElems = static_cast<uint64_t>(batchCount) * static_cast<uint64_t>(m) * static_cast<uint64_t>(n);
    // Avoid multi-wave cross-batch xShift rebuilds on small-volume low-batch shapes.
    const uint32_t lowBatchTiles = ChooseLowBatchOpTTiles(m, n, batchCount, coreNum, totalElems);
    if (lowBatchTiles > 0U) {
        return lowBatchTiles;
    }
    const uint32_t keepSingleTMaxM =
        (dtype == GEMV_BATCHED_DTYPE_S) ? KEEP_SINGLE_T_FP32_MAX_M : KEEP_SINGLE_T_16B_MAX_M;
    if (m >= FLAT_N_MIN_M && m <= keepSingleTMaxM && batchCount >= SMALL_BATCH_TWO_WAVES * coreNum &&
        absIncy > SINGLE_TILE) {
        return (n >= KEEP_SINGLE_T_SPLIT_N) ? DOUBLE_TILE : SINGLE_TILE;
    }
    return 0U;
}

uint32_t ChoosePresetTilesPerBatch(
    bool isOpN, uint32_t dtype, uint32_t m, uint32_t n, uint64_t absIncx, uint64_t absIncy, uint32_t batchCount,
    uint32_t coreNum)
{
    const uint64_t totalElems = static_cast<uint64_t>(batchCount) * static_cast<uint64_t>(m) * static_cast<uint64_t>(n);
    if (totalElems <= TINY_TOTAL_ELEMS && batchCount <= SMALL_BATCH_FOUR) {
        return SINGLE_TILE;
    }
    const uint32_t inDim = isOpN ? n : m;
    const uint32_t outDim = isOpN ? m : n;
    // Balance 16-batch large-m OP_N with small n and small-stride x across 40 AIV cores.
    if (isOpN && m >= HUGE_OPN_MIN_M && n <= HUGE_OPN_MAX_N && batchCount == SMALL_BATCH_SIXTEEN &&
        absIncx <= SMALL_STRIDE_MAX) {
        return HUGE_OPN_TILES;
    }
    // Avoid redundant large-stride x gathers when batches already saturate cores,
    // except when low-batch imbalance is high and outDim >= 4 * inDim.
    if (absIncx > SMALL_STRIDE_MAX && batchCount >= coreNum && inDim >= STRIDE_GATHER_MIN_IN_DIM &&
        !(batchCount < SMALL_BATCH_TWO_WAVES * coreNum && outDim >= STRIDE_GATHER_OUT_IN_RATIO * inDim)) {
        return SINGLE_TILE;
    }
    if (isOpN) {
        return ChoosePresetOpNTiles(m, n, batchCount, coreNum);
    }
    return ChoosePresetOpTTiles(dtype, m, n, absIncy, batchCount, coreNum);
}

uint32_t ChooseMinTileChunk(
    bool isOpN, uint32_t dtype, uint32_t m, uint32_t outDim, uint32_t batchCount, uint32_t coreNum)
{
    if (isOpN) {
        if (batchCount < SMALL_BATCH_FOUR) {
            return MIN_CHUNK_OPN_TINY;
        }
        if (batchCount < SMALL_BATCH_EIGHT) {
            return (dtype == GEMV_BATCHED_DTYPE_S) ? MIN_CHUNK_OPN_TINY : MIN_CHUNK_OPN_FP32;
        }
        return (dtype == GEMV_BATCHED_DTYPE_S) ? MIN_CHUNK_OPN_FP32 : MIN_CHUNK_OPN_16B;
    }
    uint32_t minChunk = (m >= MIN_CHUNK_OPT_LARGE_M_THRESHOLD) ? MIN_CHUNK_OPT_LARGE_M : MIN_CHUNK_OPT_DEFAULT;
    if (batchCount > 0U && batchCount < coreNum && outDim < minChunk * ((coreNum + batchCount - 1U) / batchCount)) {
        minChunk = SINGLE_TILE;
    }
    return minChunk;
}

bool ShouldBalanceWaveSkew(
    uint32_t batchCount, uint32_t coreNum, uint64_t totalElems, uint32_t outDim, uint32_t inDim, uint64_t absIncy)
{
    const bool lowBatchImbalance =
        (batchCount < SMALL_BATCH_TWO_WAVES * coreNum && totalElems >= WAVE_SKEW_LOW_BATCH_ELEMS);
    const bool hugeOutTinyIn =
        (outDim >= WAVE_SKEW_HUGE_OUT_DIM && inDim < WAVE_SKEW_TINY_IN_DIM && absIncy <= SMALL_STRIDE_MAX);
    const bool hugeVolume =
        (totalElems >= WAVE_SKEW_HUGE_ELEMS && (absIncy == SINGLE_TILE || outDim >= WAVE_SKEW_HUGE_OUT_MIN));
    const bool unitYMedium = (absIncy == SINGLE_TILE && totalElems >= WAVE_SKEW_UNIT_Y_ELEMS);
    return lowBatchImbalance || hugeOutTinyIn || hugeVolume || unitYMedium;
}

uint32_t ChooseTilesPerBatch(
    bool isOpN, uint32_t dtype, uint32_t m, uint32_t n, int32_t incx, int32_t incy, uint32_t batchCount,
    uint32_t coreNum)
{
    if (batchCount == 0U || coreNum == 0U) {
        return SINGLE_TILE;
    }
    const uint64_t absIncx = AbsStrideU64(incx);
    const uint64_t absIncy = AbsStrideU64(incy);
    const uint32_t preset = ChoosePresetTilesPerBatch(isOpN, dtype, m, n, absIncx, absIncy, batchCount, coreNum);
    if (preset > 0U) {
        return preset;
    }
    const uint64_t totalElems = static_cast<uint64_t>(batchCount) * static_cast<uint64_t>(m) * static_cast<uint64_t>(n);
    const uint32_t inDim = isOpN ? n : m;
    const uint32_t outDim = isOpN ? m : n;
    const uint32_t minChunk = ChooseMinTileChunk(isOpN, dtype, m, outDim, batchCount, coreNum);
    const uint32_t maxTiles = std::max(SINGLE_TILE, SafeDivU32Host(outDim, minChunk));
    const uint32_t balanceFactor = SafeDivU32Host(coreNum, std::gcd(batchCount, coreNum));

    uint32_t tilesPerBatch = SINGLE_TILE;
    if (batchCount < coreNum) {
        const uint32_t ceilTiles = SafeDivU32Host(coreNum + batchCount - 1U, batchCount);
        tilesPerBatch = (balanceFactor <= maxTiles) ? balanceFactor : std::min(maxTiles, ceilTiles);
    } else if (
        balanceFactor > SINGLE_TILE && balanceFactor <= maxTiles &&
        ShouldBalanceWaveSkew(batchCount, coreNum, totalElems, outDim, inDim, absIncy)) {
        tilesPerBatch = balanceFactor;
    }
    return std::max(SINGLE_TILE, std::min(tilesPerBatch, outDim));
}

bool ShouldUseSplitKN(uint32_t m, uint32_t n, uint32_t lda, uint32_t batchCount, uint32_t coreNum)
{
    if (batchCount == 0U || batchCount > SPLITK_MAX_BATCH || m > FULL_TILE_MAX_M || n < SPLITK_MIN_N || lda != m) {
        return false;
    }
    const uint32_t kSplits = coreNum / batchCount;
    if (kSplits < DOUBLE_TILE) {
        return false;
    }
    if (m <= SPLITK_SMALL_M_MAX && static_cast<uint64_t>(m) * n >= SPLITK_SMALL_MIN_ELEMS) {
        return true;
    }
    return batchCount <= SPLITK_LARGE_MAX_BATCH && static_cast<uint64_t>(m) * n >= SPLITK_LARGE_MIN_ELEMS;
}

aclblasStatus_t ValidateGemvScalarsAndDims(
    aclblasHandle_t handle, aclblasOperation_t trans, int m, int n, int lda, int incx, int incy, int batchCount,
    const float* alpha, const float* beta)
{
    if (handle == nullptr) {
        return ACLBLAS_STATUS_HANDLE_IS_NULLPTR;
    }
    if (trans != ACLBLAS_OP_N && trans != ACLBLAS_OP_T && trans != ACLBLAS_OP_C) {
        return ACLBLAS_STATUS_INVALID_ENUM;
    }
    if (m < 0 || n < 0 || lda < std::max(1, m) || batchCount < 0) {
        return ACLBLAS_STATUS_INVALID_VALUE;
    }
    if (incx == 0 || incy == 0 || incx == INT32_MIN || incy == INT32_MIN) {
        return ACLBLAS_STATUS_INVALID_VALUE;
    }
    if (alpha == nullptr || beta == nullptr) {
        return ACLBLAS_STATUS_INVALID_VALUE;
    }
    return ACLBLAS_STATUS_SUCCESS;
}

template <typename TIn, typename TOut>
aclblasStatus_t ValidateGemvBatchedArgs(
    aclblasHandle_t handle, aclblasOperation_t trans, int m, int n, const float* alpha, const TIn* const Aarray[],
    int lda, const TIn* const xarray[], int incx, const float* beta, TOut* const yarray[], int incy, int batchCount,
    bool& quickReturn)
{
    quickReturn = false;
    // Validation order: handle -> trans -> m/n -> lda -> incx/incy -> batchCount -> alpha/beta -> quick return ->
    // arrays -> span.
    const aclblasStatus_t baseRet =
        ValidateGemvScalarsAndDims(handle, trans, m, n, lda, incx, incy, batchCount, alpha, beta);
    if (baseRet != ACLBLAS_STATUS_SUCCESS) {
        return baseRet;
    }
    if (batchCount == 0 || m == 0 || n == 0) {
        quickReturn = true;
        return ACLBLAS_STATUS_SUCCESS;
    }
    if (Aarray == nullptr || xarray == nullptr || yarray == nullptr) {
        return ACLBLAS_STATUS_INVALID_VALUE;
    }
    const bool isOpN = (trans == ACLBLAS_OP_N);
    if (GemvBatchedSpanExceedsInt32(isOpN, 1, m, n, lda, incx, incy, batchCount)) {
        OP_LOGE(OP_TAG, "shape span exceeds kernel 32-bit index domain");
        return ACLBLAS_STATUS_INVALID_VALUE;
    }
    return ACLBLAS_STATUS_SUCCESS;
}

GemvBatchedTilingData BuildGemvTiling(
    bool isOpN, uint32_t dtype, int m, int n, int lda, int incx, int incy, int batchCount, float alphaVal,
    float betaVal)
{
    GemvBatchedTilingData tiling{};
    tiling.dtype = dtype;
    tiling.trans = isOpN ? GEMV_BATCHED_TRANS_N : GEMV_BATCHED_TRANS_T;
    tiling.alpha = alphaVal;
    tiling.beta = betaVal;
    tiling.m = static_cast<uint32_t>(m);
    tiling.n = static_cast<uint32_t>(n);
    tiling.batchCount = static_cast<uint32_t>(batchCount);
    tiling.lda = lda;
    tiling.incx = incx;
    tiling.incy = incy;
    tiling.flags = 0U;
    if (betaVal == SCALAR_ZERO) {
        tiling.flags |= GEMV_BATCHED_FLAG_BETA_ZERO;
    }
    if (incx == 1) {
        tiling.flags |= GEMV_BATCHED_FLAG_UNIT_X;
    }
    if (incy == 1) {
        tiling.flags |= GEMV_BATCHED_FLAG_UNIT_Y;
    }
    return tiling;
}

aclblasStatus_t CheckLaunchResult(aclError launchRet, const char* tag)
{
    if (launchRet != ACL_SUCCESS) {
        OP_LOGE(OP_TAG, "%s failed, ACL error %d.", tag, static_cast<int>(launchRet));
        return ACLBLAS_STATUS_EXECUTION_FAILED;
    }
    return ACLBLAS_STATUS_SUCCESS;
}

aclblasStatus_t DispatchAlphaZeroOrHp(
    aclblasHandle_t handle, uint8_t* aPtr, uint8_t* xPtr, uint8_t* yPtr, GemvBatchedTilingData& tiling, bool isOpN,
    uint32_t coreNum, bool& handled)
{
    handled = false;
    const uint32_t outDim = isOpN ? tiling.m : tiling.n;
    if (tiling.alpha == SCALAR_ZERO) {
        handled = true;
        const uint32_t maxYTiles = std::max(SINGLE_TILE, outDim / SCALE_TILE_ELEMS);
        const uint32_t tilesPerBatch = std::min(maxYTiles, (coreNum + tiling.batchCount - 1U) / tiling.batchCount);
        const uint64_t totalTiles = static_cast<uint64_t>(tiling.batchCount) * tilesPerBatch;
        const uint32_t usedCoreNum = static_cast<uint32_t>(std::min<uint64_t>(coreNum, totalTiles));
        tiling.tilesPerBatch = tilesPerBatch;
        tiling.usedCoreNum = usedCoreNum;
        return CheckLaunchResult(
            gemv_batched_scale_kernel_do(yPtr, tiling, usedCoreNum, handle->stream), "scale kernel launch");
    }
    // Use high-precision double-float kernel when |alpha| reaches HP_ALPHA_THRESHOLD.
    if (std::isfinite(tiling.alpha) && std::fabs(tiling.alpha) >= HP_ALPHA_THRESHOLD) {
        handled = true;
        const uint32_t tilesPerBatch =
            std::max(SINGLE_TILE, std::min(outDim, (coreNum + tiling.batchCount - 1U) / tiling.batchCount));
        const uint64_t totalTiles = static_cast<uint64_t>(tiling.batchCount) * tilesPerBatch;
        const uint32_t usedCoreNum = static_cast<uint32_t>(std::min<uint64_t>(coreNum, totalTiles));
        tiling.tilesPerBatch = tilesPerBatch;
        tiling.usedCoreNum = usedCoreNum;
        return CheckLaunchResult(
            gemv_batched_hp_kernel_do(aPtr, xPtr, yPtr, tiling, usedCoreNum, handle->stream), "hp kernel launch");
    }
    return ACLBLAS_STATUS_SUCCESS;
}

aclblasStatus_t TryDispatchSplitKN(
    aclblasHandle_t handle, uint8_t* aPtr, uint8_t* xPtr, uint8_t* yPtr, GemvBatchedTilingData& tiling,
    uint32_t coreNum, bool& handled)
{
    handled = false;
    if (!ShouldUseSplitKN(tiling.m, tiling.n, static_cast<uint32_t>(tiling.lda), tiling.batchCount, coreNum)) {
        return ACLBLAS_STATUS_SUCCESS;
    }
    const uint32_t kSplits = std::min(coreNum / tiling.batchCount, tiling.n);
    const uint32_t mAligned = ((tiling.m + SPLITK_WS_M_ALIGN - 1U) / SPLITK_WS_M_ALIGN) * SPLITK_WS_M_ALIGN;
    const size_t wsNeeded = static_cast<size_t>(tiling.batchCount) * kSplits * mAligned * sizeof(float);
    void* wsPtr = GetEffectiveWorkspace(handle);
    if (kSplits < DOUBLE_TILE || wsPtr == nullptr || GetEffectiveWorkspaceSize(handle) < wsNeeded) {
        return ACLBLAS_STATUS_SUCCESS;
    }
    handled = true;
    const uint32_t usedCoreNum = tiling.batchCount * kSplits;
    tiling.tilesPerBatch = kSplits;
    tiling.usedCoreNum = usedCoreNum;
    const aclError launchRet =
        (tiling.m > SPLITK_SMALL_M_MIN && tiling.m <= SPLITK_SMALL_M_MAX) ?
            gemv_batched_n_splitk_small_kernel_do(
                aPtr, xPtr, yPtr, reinterpret_cast<uint8_t*>(wsPtr), tiling, usedCoreNum, handle->stream) :
            gemv_batched_n_splitk_kernel_do(
                aPtr, xPtr, yPtr, reinterpret_cast<uint8_t*>(wsPtr), tiling, usedCoreNum, handle->stream);
    return CheckLaunchResult(launchRet, "split-k kernel launch");
}

bool ShouldUseOpNDotSmallN(const GemvBatchedTilingData& tiling)
{
    const uint64_t absIncx = AbsStrideU64(tiling.incx);
    const uint64_t absIncy = AbsStrideU64(tiling.incy);
    return tiling.m == SINGLE_TILE && static_cast<uint32_t>(tiling.lda) == SINGLE_TILE &&
           (tiling.n > SINGLE_TILE || tiling.batchCount == SINGLE_TILE) && tiling.n <= SMALLN_STRIDED_MAX_M &&
           tiling.tilesPerBatch == SINGLE_TILE && absIncx <= SMALLN_MAX_STRIDE && absIncy <= SMALLN_MAX_STRIDE;
}

aclError LaunchOpNKernel(
    uint8_t* aPtr, uint8_t* xPtr, uint8_t* yPtr, const GemvBatchedTilingData& tiling, bool oddTightA,
    uint64_t totalElems, aclrtStream stream)
{
    const uint32_t aElems = (tiling.dtype == GEMV_BATCHED_DTYPE_S) ? FP32_ALIGN_ELEMS : FP16_ALIGN_ELEMS;
    const uint32_t mGroups = (tiling.m + aElems - 1U) / aElems;
    const uint32_t maxGroups = (mGroups + tiling.tilesPerBatch - 1U) / tiling.tilesPerBatch;
    const uint32_t maxTileRows = std::min(tiling.m, maxGroups * aElems);
    if (tiling.m <= SMALL_M_MAX && tiling.n >= SMALL_M_MIN_N && static_cast<uint32_t>(tiling.lda) == tiling.m &&
        tiling.tilesPerBatch == SINGLE_TILE) {
        return gemv_batched_n_smallm_kernel_do(aPtr, xPtr, yPtr, tiling, tiling.usedCoreNum, stream);
    }
    if (ShouldUseOpNDotSmallN(tiling)) {
        GemvBatchedTilingData dotTiling = tiling;
        dotTiling.trans = GEMV_BATCHED_TRANS_T;
        dotTiling.m = tiling.n;
        dotTiling.n = SINGLE_TILE;
        dotTiling.lda = static_cast<int32_t>(tiling.n);
        if (dotTiling.batchCount == SINGLE_TILE && AbsStrideU64(dotTiling.incx) <= SMALL_STRIDE_MAX) {
            return gemv_batched_single_dot_kernel_do(aPtr, xPtr, yPtr, dotTiling, SINGLE_TILE, stream);
        }
        return gemv_batched_t_smalln_kernel_do(aPtr, xPtr, yPtr, dotTiling, dotTiling.usedCoreNum, stream);
    }
    if (tiling.n == SINGLE_TILE && maxTileRows <= FULL_TILE_MAX_M) {
        return gemv_batched_n1_kernel_do(aPtr, xPtr, yPtr, tiling, tiling.usedCoreNum, stream);
    }
    if (tiling.tilesPerBatch == SINGLE_TILE && oddTightA && tiling.beta == SCALAR_ZERO && tiling.m >= FLAT_N_MIN_M &&
        tiling.m <= FLAT_N_MAX_M && tiling.n >= FLAT_N_MIN_N && totalElems >= FLAT_N_MIN_ELEMS) {
        return gemv_batched_n_flat_kernel_do(aPtr, xPtr, yPtr, tiling, tiling.usedCoreNum, stream);
    }
    if (maxTileRows <= FULL_TILE_MAX_M && maxTileRows > N_ROW_TILE_MAX) {
        return gemv_batched_n_full_kernel_do(aPtr, xPtr, yPtr, tiling, tiling.usedCoreNum, stream);
    }
    return gemv_batched_n_kernel_do(aPtr, xPtr, yPtr, tiling, tiling.usedCoreNum, stream);
}

bool ShouldUseBigMPinT(const GemvBatchedTilingData& tiling, uint64_t totalElems, uint64_t absIncx, uint64_t absIncy)
{
    const uint64_t elemBytes = (tiling.dtype == GEMV_BATCHED_DTYPE_S) ? FP32_ELEM_BYTES : FP16_ELEM_BYTES;
    const uint64_t totalABytesT = totalElems * elemBytes;
    const uint64_t totalXBytesT =
        static_cast<uint64_t>(tiling.batchCount) * (1ULL + static_cast<uint64_t>(tiling.m - 1U) * absIncx) * elemBytes;
    return tiling.dtype != GEMV_BATCHED_DTYPE_S && tiling.tilesPerBatch == SINGLE_TILE && tiling.beta == SCALAR_ZERO &&
           static_cast<uint32_t>(tiling.lda) == tiling.m && tiling.m >= BIGM_PIN_MIN_M && tiling.m <= FULL_TILE_MAX_M &&
           (tiling.m % BIGM_PIN_M_ALIGN) == 0U && tiling.n <= BIGM_PIN_MAX_N &&
           tiling.incx > static_cast<int32_t>(SMALL_STRIDE_MAX) &&
           absIncx * FP16_ELEM_BYTES <= BIGM_PIN_MAX_X_STRIDE_BYTES &&
           tiling.incy > static_cast<int32_t>(SMALL_STRIDE_MAX) &&
           (absIncy - 1ULL) * FP32_ELEM_BYTES <= UINT32_MAX_U64 &&
           totalABytesT + totalXBytesT > BIGM_PIN_MIN_TOTAL_BYTES && totalABytesT < BIGM_PIN_MAX_A_BYTES;
}

bool ShouldUseSmallNStridedT(const GemvBatchedTilingData& tiling, uint64_t absIncx, uint64_t absIncy)
{
    const bool tinyBatchedCase = tiling.m <= SMALL_M_MAX && tiling.n <= SMALLN_MAX_N &&
                                 tiling.batchCount >= SMALL_BATCH_SIXTEEN &&
                                 (tiling.m > SINGLE_TILE || tiling.dtype == GEMV_BATCHED_DTYPE_S);
    const bool stridedSmallCase = tiling.m <= SMALLN_STRIDED_MAX_M &&
                                  ((tiling.dtype == GEMV_BATCHED_DTYPE_S && tiling.n <= SMALLN_STRIDED_FP32_MAX_N) ||
                                   tiling.n <= SMALLN_STRIDED_16B_MAX_N) &&
                                  absIncx > SMALL_STRIDE_MAX && absIncy > SMALL_STRIDE_MAX &&
                                  tiling.beta == SCALAR_ZERO;
    return tinyBatchedCase || stridedSmallCase;
}

bool ShouldUseSmallNT(const GemvBatchedTilingData& tiling, uint64_t absIncx, uint64_t absIncy)
{
    if (tiling.tilesPerBatch != SINGLE_TILE || absIncx > SMALLN_MAX_STRIDE || absIncy > SMALLN_MAX_STRIDE) {
        return false;
    }
    const bool smallNCase = tiling.m > SMALL_M_MAX && tiling.m <= SMALLN_MAX_M && tiling.n <= SMALLN_MAX_N &&
                            (tiling.incx == 1 || absIncx > SMALL_STRIDE_MAX);
    const bool tinyN1Case = tiling.m > SMALL_M_MAX && tiling.m <= SMALLN_STRIDED_MAX_M && tiling.n == SINGLE_TILE;
    return smallNCase || tinyN1Case || ShouldUseSmallNStridedT(tiling, absIncx, absIncy);
}

bool ShouldUseSingleDotT(const GemvBatchedTilingData& tiling, uint64_t absIncx)
{
    return tiling.batchCount == SINGLE_TILE && tiling.n == SINGLE_TILE && tiling.m <= SMALLN_STRIDED_MAX_M &&
           tiling.tilesPerBatch == SINGLE_TILE && absIncx <= SMALL_STRIDE_MAX;
}

bool ShouldUseT1Tiny(const GemvBatchedTilingData& tiling, uint64_t absIncy)
{
    return tiling.m == SINGLE_TILE && static_cast<uint32_t>(tiling.lda) == SINGLE_TILE && absIncy <= SMALL_STRIDE_MAX &&
           tiling.beta == SCALAR_ZERO && tiling.tilesPerBatch == SINGLE_TILE && tiling.n <= T1_TINY_MAX_N;
}

bool ShouldUseFlatMidT(const GemvBatchedTilingData& tiling, bool oddTightA)
{
    if (!oddTightA || tiling.m < FLAT_MID_MIN_M || tiling.m > FLAT_MID_MAX_M) {
        return false;
    }
    if (tiling.dtype == GEMV_BATCHED_DTYPE_S) {
        return tiling.n >= FLAT_MID_FP32_MIN_N && (tiling.n / tiling.tilesPerBatch) >= FLAT_MID_FP32_MIN_N;
    }
    return tiling.n >= FLAT_MID_16B_LARGE_N ||
           (tiling.n >= FLAT_MID_16B_MED_N && tiling.batchCount <= FLAT_MID_16B_MAX_BATCH);
}

bool ShouldUseSingleTileFlatT(const GemvBatchedTilingData& tiling, uint64_t absIncy)
{
    if (tiling.m < SINGLE_FLAT_MIN_M || absIncy != SINGLE_FLAT_INCY || tiling.beta != SCALAR_ZERO ||
        static_cast<uint64_t>(tiling.batchCount) * tiling.tilesPerBatch > tiling.usedCoreNum) {
        return false;
    }
    const uint32_t align = (tiling.dtype == GEMV_BATCHED_DTYPE_HSH || tiling.dtype == GEMV_BATCHED_DTYPE_TST) ?
                               FP16_ALIGN_ELEMS :
                               FP32_ALIGN_ELEMS;
    const uint32_t groups = (tiling.n + align - 1U) / align;
    const uint32_t maxGroups = (groups + tiling.tilesPerBatch - 1U) / tiling.tilesPerBatch;
    return maxGroups * align <= SINGLE_FLAT_MAX_COLS;
}

uint32_t ComputeT1TinyCoreNum(const GemvBatchedTilingData& tiling)
{
    if (tiling.incy == 1) {
        const uint32_t coresNeeded =
            (tiling.batchCount + T1_TINY_UNIT_Y_BATCH_PER_CORE - 1U) / T1_TINY_UNIT_Y_BATCH_PER_CORE;
        return std::max(SINGLE_TILE, std::min(tiling.usedCoreNum, coresNeeded));
    }
    if (tiling.batchCount >= T1_TINY_STRIDED_MIN_BATCH) {
        const uint32_t coresNeeded =
            (tiling.batchCount + T1_TINY_STRIDED_BATCH_PER_CORE - 1U) / T1_TINY_STRIDED_BATCH_PER_CORE;
        return std::max(SINGLE_TILE, std::min(tiling.usedCoreNum, coresNeeded));
    }
    return tiling.usedCoreNum;
}

bool ShouldUseFlatT(const GemvBatchedTilingData& tiling, bool oddTightA, uint64_t totalElems)
{
    return oddTightA && (tiling.dtype == GEMV_BATCHED_DTYPE_S || tiling.beta == SCALAR_ZERO) &&
           tiling.m >= FLAT_T_MIN_M && tiling.m <= FLAT_T_MAX_M && tiling.n >= FLAT_T_MIN_N &&
           totalElems >= FLAT_T_MIN_ELEMS;
}

bool ShouldUseBigMFlatF32T(const GemvBatchedTilingData& tiling, bool oddTightA, uint64_t totalElems)
{
    return tiling.dtype == GEMV_BATCHED_DTYPE_S && oddTightA && tiling.m > BIGM_MIN_M &&
           tiling.m <= BIGM_FLAT_F32_MAX_M && tiling.n >= BIGM_FLAT_F32_MIN_N && totalElems >= BIGM_FLAT_F32_MIN_ELEMS;
}

aclError LaunchOpTKernel(
    uint8_t* aPtr, uint8_t* xPtr, uint8_t* yPtr, GemvBatchedTilingData& tiling, bool oddTightA, uint64_t totalElems,
    aclrtStream stream)
{
    const uint64_t absIncx = AbsStrideU64(tiling.incx);
    const uint64_t absIncy = AbsStrideU64(tiling.incy);
    if (ShouldUseT1Tiny(tiling, absIncy)) {
        tiling.usedCoreNum = ComputeT1TinyCoreNum(tiling);
        return gemv_batched_t1_tiny_kernel_do(aPtr, xPtr, yPtr, tiling, tiling.usedCoreNum, stream);
    }
    if (ShouldUseSingleDotT(tiling, absIncx)) {
        return gemv_batched_single_dot_kernel_do(aPtr, xPtr, yPtr, tiling, SINGLE_TILE, stream);
    }
    if (ShouldUseSmallNT(tiling, absIncx, absIncy)) {
        return gemv_batched_t_smalln_kernel_do(aPtr, xPtr, yPtr, tiling, tiling.usedCoreNum, stream);
    }
    const bool useFlatT = ShouldUseFlatT(tiling, oddTightA, totalElems);
    if (tiling.m <= SMALL_M_MAX && static_cast<uint32_t>(tiling.lda) == tiling.m && !useFlatT) {
        return gemv_batched_t_smallm_kernel_do(aPtr, xPtr, yPtr, tiling, tiling.usedCoreNum, stream);
    }
    if (useFlatT) {
        if (ShouldUseSingleTileFlatT(tiling, absIncy)) {
            return gemv_batched_t_flat_single_kernel_do(aPtr, xPtr, yPtr, tiling, tiling.usedCoreNum, stream);
        }
        return gemv_batched_t_flat_kernel_do(aPtr, xPtr, yPtr, tiling, tiling.usedCoreNum, stream);
    }
    if (ShouldUseFlatMidT(tiling, oddTightA)) {
        return gemv_batched_t_flat_mid_kernel_do(aPtr, xPtr, yPtr, tiling, tiling.usedCoreNum, stream);
    }
    if (tiling.m > FULL_TILE_MAX_M) {
        return gemv_batched_t_largem_kernel_do(aPtr, xPtr, yPtr, tiling, tiling.usedCoreNum, stream);
    }
    if (ShouldUseBigMPinT(tiling, totalElems, absIncx, absIncy)) {
        return gemv_batched_t_bigm_pin_kernel_do(aPtr, xPtr, yPtr, tiling, tiling.usedCoreNum, stream);
    }
    if (ShouldUseBigMFlatF32T(tiling, oddTightA, totalElems)) {
        return gemv_batched_t_bigm_flat_s_kernel_do(aPtr, xPtr, yPtr, tiling, tiling.usedCoreNum, stream);
    }
    if (tiling.m > BIGM_MIN_M || (tiling.m >= BIGM_STRIDED_MIN_M && absIncx > SMALL_STRIDE_MAX)) {
        return gemv_batched_t_bigm_kernel_do(aPtr, xPtr, yPtr, tiling, tiling.usedCoreNum, stream);
    }
    return gemv_batched_t_kernel_do(aPtr, xPtr, yPtr, tiling, tiling.usedCoreNum, stream);
}

template <typename TIn, typename TOut>
aclblasStatus_t GemvBatchedImpl(
    aclblasHandle_t handle, aclblasOperation_t trans, int m, int n, const float* alpha, const TIn* const Aarray[],
    int lda, const TIn* const xarray[], int incx, const float* beta, TOut* const yarray[], int incy, int batchCount,
    uint32_t dtype)
{
    bool quickReturn = false;
    const aclblasStatus_t valRet = ValidateGemvBatchedArgs(
        handle, trans, m, n, alpha, Aarray, lda, xarray, incx, beta, yarray, incy, batchCount, quickReturn);
    if (valRet != ACLBLAS_STATUS_SUCCESS || quickReturn) {
        return valRet;
    }
    float alphaVal = SCALAR_ZERO;
    float betaVal = SCALAR_ZERO;
    const aclblasStatus_t scalarRet = ReadGemvBatchedScalars(handle, alpha, beta, alphaVal, betaVal);
    if (scalarRet != ACLBLAS_STATUS_SUCCESS) {
        return scalarRet;
    }
    if (alphaVal == SCALAR_ZERO && betaVal == SCALAR_ONE) {
        return ACLBLAS_STATUS_SUCCESS;
    }
    const uint32_t coreNum = ResolveActiveCoreNum(GemvBatchedTilingPolicy{});
    if (coreNum == 0U) {
        return ACLBLAS_STATUS_INTERNAL_ERROR;
    }
    const bool isOpN = (trans == ACLBLAS_OP_N);
    auto* aPtr = reinterpret_cast<uint8_t*>(const_cast<TIn**>(Aarray));
    auto* xPtr = reinterpret_cast<uint8_t*>(const_cast<TIn**>(xarray));
    auto* yPtr = reinterpret_cast<uint8_t*>(const_cast<TOut**>(yarray));
    GemvBatchedTilingData tiling = BuildGemvTiling(isOpN, dtype, m, n, lda, incx, incy, batchCount, alphaVal, betaVal);

    bool handled = false;
    aclblasStatus_t ret = DispatchAlphaZeroOrHp(handle, aPtr, xPtr, yPtr, tiling, isOpN, coreNum, handled);
    if (handled) {
        return ret;
    }
    if (isOpN) {
        ret = TryDispatchSplitKN(handle, aPtr, xPtr, yPtr, tiling, coreNum, handled);
        if (handled) {
            return ret;
        }
    }
    tiling.tilesPerBatch =
        ChooseTilesPerBatch(isOpN, dtype, tiling.m, tiling.n, incx, incy, tiling.batchCount, coreNum);
    const uint64_t totalTiles = static_cast<uint64_t>(tiling.batchCount) * tiling.tilesPerBatch;
    tiling.usedCoreNum = static_cast<uint32_t>(std::min<uint64_t>(coreNum, totalTiles));
    const uint32_t aElems = (dtype == GEMV_BATCHED_DTYPE_S) ? FP32_ALIGN_ELEMS : FP16_ALIGN_ELEMS;
    const uint64_t totalElems =
        static_cast<uint64_t>(tiling.batchCount) * static_cast<uint64_t>(tiling.m) * static_cast<uint64_t>(tiling.n);
    const bool oddTightA = (static_cast<uint32_t>(lda) == tiling.m) && ((tiling.m % aElems) != 0U);
    const aclError launchRet = isOpN ?
                                   LaunchOpNKernel(aPtr, xPtr, yPtr, tiling, oddTightA, totalElems, handle->stream) :
                                   LaunchOpTKernel(aPtr, xPtr, yPtr, tiling, oddTightA, totalElems, handle->stream);
    return CheckLaunchResult(launchRet, "kernel launch");
}

} // namespace

aclblasStatus_t aclblasSgemvBatched(
    aclblasHandle_t handle, aclblasOperation_t trans, int m, int n, const float* alpha, const float* const Aarray[],
    int lda, const float* const xarray[], int incx, const float* beta, float* const yarray[], int incy, int batchCount)
{
    return GemvBatchedImpl<float, float>(
        handle, trans, m, n, alpha, Aarray, lda, xarray, incx, beta, yarray, incy, batchCount, GEMV_BATCHED_DTYPE_S);
}

aclblasStatus_t aclblasHSHgemvBatched(
    aclblasHandle_t handle, aclblasOperation_t trans, int m, int n, const float* alpha, const uint16_t* const Aarray[],
    int lda, const uint16_t* const xarray[], int incx, const float* beta, uint16_t* const yarray[], int incy,
    int batchCount)
{
    return GemvBatchedImpl<uint16_t, uint16_t>(
        handle, trans, m, n, alpha, Aarray, lda, xarray, incx, beta, yarray, incy, batchCount, GEMV_BATCHED_DTYPE_HSH);
}

aclblasStatus_t aclblasHSSgemvBatched(
    aclblasHandle_t handle, aclblasOperation_t trans, int m, int n, const float* alpha, const uint16_t* const Aarray[],
    int lda, const uint16_t* const xarray[], int incx, const float* beta, float* const yarray[], int incy,
    int batchCount)
{
    return GemvBatchedImpl<uint16_t, float>(
        handle, trans, m, n, alpha, Aarray, lda, xarray, incx, beta, yarray, incy, batchCount, GEMV_BATCHED_DTYPE_HSS);
}

aclblasStatus_t aclblasTSTgemvBatched(
    aclblasHandle_t handle, aclblasOperation_t trans, int m, int n, const float* alpha, const uint16_t* const Aarray[],
    int lda, const uint16_t* const xarray[], int incx, const float* beta, uint16_t* const yarray[], int incy,
    int batchCount)
{
    return GemvBatchedImpl<uint16_t, uint16_t>(
        handle, trans, m, n, alpha, Aarray, lda, xarray, incx, beta, yarray, incy, batchCount, GEMV_BATCHED_DTYPE_TST);
}

aclblasStatus_t aclblasTSSgemvBatched(
    aclblasHandle_t handle, aclblasOperation_t trans, int m, int n, const float* alpha, const uint16_t* const Aarray[],
    int lda, const uint16_t* const xarray[], int incx, const float* beta, float* const yarray[], int incy,
    int batchCount)
{
    return GemvBatchedImpl<uint16_t, float>(
        handle, trans, m, n, alpha, Aarray, lda, xarray, incx, beta, yarray, incy, batchCount, GEMV_BATCHED_DTYPE_TSS);
}
