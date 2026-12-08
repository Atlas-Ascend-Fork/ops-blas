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
#include "stbsv_tiling_data.h"
#include "common/helper/aclblas_handle_internal.h"
#include "common/helper/kernel_constant.h"
#include "common/helper/host_utils.h"

aclError stbsv_kernel_do(const StbsvTilingData& tiling, void* stream);

// Profiling 实测 crossover 在 n=128 附近（k>=16 时 SIMT 快 54%~79%，k=8 时标量略优）。
static constexpr uint32_t SIMT_THRESHOLD = SIMT_MIN_THREAD_NUM;

static aclblasStatus_t ValidateTbsvParams(
    aclblasFillMode_t uplo, aclblasOperation_t trans, aclblasDiagType_t diag, int n, int k, int lda, int incx,
    const float* A, const float* x)
{
    CHECK_RET(uplo == ACLBLAS_UPPER || uplo == ACLBLAS_LOWER,
              OP_LOGE("aclblasStbsv", "invalid uplo=%d", static_cast<int>(uplo));
              return ACLBLAS_STATUS_INVALID_VALUE);
    CHECK_RET(trans == ACLBLAS_OP_N || trans == ACLBLAS_OP_T || trans == ACLBLAS_OP_C,
              OP_LOGE("aclblasStbsv", "invalid trans=%d", static_cast<int>(trans));
              return ACLBLAS_STATUS_INVALID_VALUE);
    CHECK_RET(diag == ACLBLAS_NON_UNIT || diag == ACLBLAS_UNIT,
              OP_LOGE("aclblasStbsv", "invalid diag=%d", static_cast<int>(diag));
              return ACLBLAS_STATUS_INVALID_VALUE);
    CHECK_RET(lda > k, OP_LOGE("aclblasStbsv", "invalid lda=%d, k=%d", lda, k); return ACLBLAS_STATUS_INVALID_VALUE);
    CHECK_RET(incx != 0, OP_LOGE("aclblasStbsv", "incx must not be zero"); return ACLBLAS_STATUS_INVALID_VALUE);
    CHECK_RET(incx != INT_MIN, OP_LOGE("aclblasStbsv", "incx must not be INT_MIN");
              return ACLBLAS_STATUS_INVALID_VALUE);
    if (n > 0) {
        CHECK_RET(A != nullptr, OP_LOGE("aclblasStbsv", "A must not be nullptr"); return ACLBLAS_STATUS_INVALID_VALUE);
        CHECK_RET(x != nullptr, OP_LOGE("aclblasStbsv", "x must not be nullptr"); return ACLBLAS_STATUS_INVALID_VALUE);
    }
    return ACLBLAS_STATUS_SUCCESS;
}

aclblasStatus_t aclblasStbsv(
    aclblasHandle_t handle, aclblasFillMode_t uplo, aclblasOperation_t trans, aclblasDiagType_t diag, int n, int k,
    const float* A, int lda, float* x, int incx)
{
    auto* h = handle;
    CHECK_RET(h != nullptr, OP_LOGE("aclblasStbsv", "handle is nullptr"); return ACLBLAS_STATUS_HANDLE_IS_NULLPTR);

    CHECK_RET(n >= 0, OP_LOGE("aclblasStbsv", "invalid n=%d", n); return ACLBLAS_STATUS_INVALID_VALUE);
    CHECK_RET(k >= 0, OP_LOGE("aclblasStbsv", "invalid k=%d", k); return ACLBLAS_STATUS_INVALID_VALUE);

    aclblasStatus_t st = ValidateTbsvParams(uplo, trans, diag, n, k, lda, incx, A, x);
    if (st != ACLBLAS_STATUS_SUCCESS) {
        return st;
    }

    if (n == 0) {
        return ACLBLAS_STATUS_SUCCESS;
    }

    if (k == 0 && diag == ACLBLAS_UNIT) {
        return ACLBLAS_STATUS_SUCCESS;
    }

    uint32_t numThreads = 0;
    if (static_cast<uint32_t>(n) >= SIMT_THRESHOLD) {
        numThreads = std::min(static_cast<uint32_t>(n), SIMT_MAX_THREAD_NUM);
    }

    StbsvTilingData tiling{};
    tiling.a = reinterpret_cast<uint64_t>(A);
    tiling.x = reinterpret_cast<uint64_t>(x);
    tiling.n = static_cast<uint32_t>(n);
    tiling.k = static_cast<uint32_t>(k);
    tiling.uplo = static_cast<uint32_t>(uplo);
    tiling.trans = static_cast<uint32_t>(trans);
    tiling.diag = static_cast<uint32_t>(diag);
    tiling.incx = incx;
    tiling.lda = static_cast<uint32_t>(lda);
    tiling.numThreads = numThreads;

    OP_LOGD(
        "aclblasStbsv", "tiling: n=%u k=%u uplo=%u trans=%u diag=%u incx=%d lda=%u numThreads=%u", tiling.n, tiling.k,
        tiling.uplo, tiling.trans, tiling.diag, tiling.incx, tiling.lda, tiling.numThreads);
    OP_LOGI("aclblasStbsv", "launching kernel");

    // issue #1802: 改判 kernel_do 返回的本次发射状态，不再用 PeekAtLastError
    // （不消费、会读到历史残留导致误报/漏报；对齐 sgeam_host.cpp 口径）
    const aclError launchErr = stbsv_kernel_do(tiling, h->stream);
    if (launchErr != ACL_SUCCESS) {
        OP_LOGE("aclblasStbsv", "kernel launch failed");
        return ACLBLAS_STATUS_EXECUTION_FAILED;
    }

    return ACLBLAS_STATUS_SUCCESS;
}
