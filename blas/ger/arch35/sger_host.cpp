/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <algorithm>
#include <climits>
#include <cstdint>
#include "acl/acl.h"
#include "log/log.h"
#include "cann_ops_blas.h"
#include "cann_ops_blas_common.h"
#include "sger_tiling_data.h"
#include "common/helper/aclblas_handle_internal.h"
#include "common/helper/kernel_constant.h"
#include "common/helper/host_utils.h"

aclError sger_arch35_kernel_do(
    uint8_t* x, uint8_t* y, uint8_t* A, const SgerTilingData& tiling, uint32_t numBlocks, void* stream);

static aclblasStatus_t ValidateSgerParams(
    int m, int n, int lda, int incx, int incy, const float* alpha, const float* x, const float* y, const float* A)
{
    CHECK_RET(alpha != nullptr, OP_LOGE("aclblasSger", "alpha must not be nullptr");
              return ACLBLAS_STATUS_INVALID_VALUE);
    if (m > 0 && n > 0) {
        CHECK_RET(x != nullptr, OP_LOGE("aclblasSger", "x must not be nullptr"); return ACLBLAS_STATUS_INVALID_VALUE);
        CHECK_RET(y != nullptr, OP_LOGE("aclblasSger", "y must not be nullptr"); return ACLBLAS_STATUS_INVALID_VALUE);
        CHECK_RET(A != nullptr, OP_LOGE("aclblasSger", "A must not be nullptr"); return ACLBLAS_STATUS_INVALID_VALUE);
    }
    CHECK_RET(lda >= std::max(1, m), OP_LOGE("aclblasSger", "lda must be >= max(1,m), got lda=%d, m=%d", lda, m);
              return ACLBLAS_STATUS_INVALID_VALUE);
    CHECK_RET(incx != 0, OP_LOGE("aclblasSger", "incx must not be zero"); return ACLBLAS_STATUS_INVALID_VALUE);
    CHECK_RET(incy != 0, OP_LOGE("aclblasSger", "incy must not be zero"); return ACLBLAS_STATUS_INVALID_VALUE);
    CHECK_RET(incx != INT_MIN, OP_LOGE("aclblasSger", "incx must not be INT_MIN"); return ACLBLAS_STATUS_INVALID_VALUE);
    CHECK_RET(incy != INT_MIN, OP_LOGE("aclblasSger", "incy must not be INT_MIN"); return ACLBLAS_STATUS_INVALID_VALUE);
    return ACLBLAS_STATUS_SUCCESS;
}

static SgerTilingData CalSgerTilingData(uint32_t aivCoreNum, int m, int n, int lda, float alpha, int incx, int incy)
{
    SgerTilingData tiling{};
    tiling.m = static_cast<uint32_t>(m);
    tiling.n = static_cast<uint32_t>(n);
    tiling.lda = static_cast<uint32_t>(lda);
    tiling.tileM = SGER_ARCH35_TILE_M;
    tiling.alpha = alpha;
    tiling.incx = incx;
    tiling.incy = incy;

    uint32_t colBlocks = (tiling.n < aivCoreNum) ? tiling.n : aivCoreNum;
    if (colBlocks == 0U) {
        colBlocks = 1U;
    }
    tiling.colBlocks = colBlocks;
    tiling.perCoreN = tiling.n / colBlocks;
    tiling.colRemainder = tiling.n % colBlocks;

    const uint32_t mTiles = std::max(1U, CeilDiv<uint32_t>(tiling.m, tiling.tileM));
    uint32_t mBlocks = 1U;
    if (colBlocks < aivCoreNum && mTiles > 1U) {
        mBlocks = std::min(aivCoreNum / colBlocks, mTiles);
    }
    if (mBlocks == 0U) {
        mBlocks = 1U;
    }
    tiling.mBlocks = mBlocks;
    tiling.perCoreMTile = mTiles / mBlocks;
    tiling.mTileRemainder = mTiles % mBlocks;
    return tiling;
}

static aclblasStatus_t LaunchSgerKernel(
    _aclblas_handle* h, int m, int n, int lda, float alphaVal, int incx, int incy, const float* x, const float* y,
    float* A)
{
    uint32_t aivCoreNum = GetAivCoreCount();
    if (aivCoreNum == 0) {
        OP_LOGE("aclblasSger", "GetAivCoreCount failed");
        return ACLBLAS_STATUS_EXECUTION_FAILED;
    }
    SgerTilingData tiling = CalSgerTilingData(aivCoreNum, m, n, lda, alphaVal, incx, incy);
    uint32_t numBlocks = tiling.colBlocks * tiling.mBlocks;
    OP_LOGD(
        "aclblasSger", "tiling: m=%u n=%u lda=%u incx=%d incy=%d colBlocks=%u mBlocks=%u tileM=%u numBlocks=%u",
        tiling.m, tiling.n, tiling.lda, tiling.incx, tiling.incy, tiling.colBlocks, tiling.mBlocks, tiling.tileM,
        numBlocks);
    OP_LOGI("aclblasSger", "launching kernel: blocks=%u, cores=%u", numBlocks, aivCoreNum);
    const aclError launchErr = sger_arch35_kernel_do(
        reinterpret_cast<uint8_t*>(const_cast<float*>(x)), reinterpret_cast<uint8_t*>(const_cast<float*>(y)),
        reinterpret_cast<uint8_t*>(A), tiling, numBlocks, h->stream);
    if (launchErr != ACL_SUCCESS) {
        OP_LOGE("aclblasSger", "sger_arch35_kernel_do launch failed: %d", static_cast<int>(launchErr));
        return ACLBLAS_STATUS_EXECUTION_FAILED;
    }
    return ACLBLAS_STATUS_SUCCESS;
}

aclblasStatus_t aclblasSger(
    aclblasHandle_t handle, int m, int n, const float* alpha, const float* x, int incx, const float* y, int incy,
    float* A, int lda)
{
    CHECK_RET(handle != nullptr, OP_LOGE("aclblasSger", "handle is nullptr"); return ACLBLAS_STATUS_HANDLE_IS_NULLPTR);
    CHECK_RET(m >= 0, OP_LOGE("aclblasSger", "m must be >= 0, got %d", m); return ACLBLAS_STATUS_INVALID_VALUE);
    CHECK_RET(n >= 0, OP_LOGE("aclblasSger", "n must be >= 0, got %d", n); return ACLBLAS_STATUS_INVALID_VALUE);
    if (m == 0 || n == 0) {
        return ACLBLAS_STATUS_SUCCESS;
    }
    aclblasStatus_t st = ValidateSgerParams(m, n, lda, incx, incy, alpha, x, y, A);
    if (st != ACLBLAS_STATUS_SUCCESS) {
        return st;
    }
    auto* h = handle;
    float alphaVal = 0.0f;
    const aclblasStatus_t readSt = ReadScalarFromHostOrDevice(alpha, h->stream, alphaVal);
    if (readSt != ACLBLAS_STATUS_SUCCESS) {
        return readSt;
    }
    if (alphaVal == 0.0f) {
        return ACLBLAS_STATUS_SUCCESS;
    }
    return LaunchSgerKernel(h, m, n, lda, alphaVal, incx, incy, x, y, A);
}
