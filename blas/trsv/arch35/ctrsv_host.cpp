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
#include <cstdint>
#include <limits>
#include "cann_ops_blas.h"
#include "common/helper/aclblas_handle_internal.h"
#include "common/helper/host_utils.h"
#include "ctrsv_kernel.h"
#include "log/log.h"

// issue #1406: INT32_MIN is an illegal stride (negation is signed-overflow UB, and the
// int64 stride arithmetic lets small-n spans slip through the extent check below).
// Validation is split out of aclblasCtrsv to keep both functions within the
// cyclomatic complexity budget; the per-condition CHECK_RET layout mirrors
// ValidateTrsvParams in strsv_host.cpp (same interface family).
static aclblasStatus_t ValidateCtrsvParams(
    aclblasFillMode_t uplo, aclblasOperation_t trans, aclblasDiagType_t diag, int n, int lda, int incx,
    const aclblasComplex* a, const aclblasComplex* x)
{
    CHECK_RET(uplo == ACLBLAS_UPPER || uplo == ACLBLAS_LOWER,
              OP_LOGE("aclblasCtrsv", "invalid uplo=%d", static_cast<int>(uplo));
              return ACLBLAS_STATUS_INVALID_VALUE);
    CHECK_RET(trans == ACLBLAS_OP_N || trans == ACLBLAS_OP_T || trans == ACLBLAS_OP_C,
              OP_LOGE("aclblasCtrsv", "invalid trans=%d", static_cast<int>(trans));
              return ACLBLAS_STATUS_INVALID_VALUE);
    CHECK_RET(diag == ACLBLAS_NON_UNIT || diag == ACLBLAS_UNIT,
              OP_LOGE("aclblasCtrsv", "invalid diag=%d", static_cast<int>(diag));
              return ACLBLAS_STATUS_INVALID_VALUE);
    CHECK_RET(lda >= std::max(1, n), OP_LOGE("aclblasCtrsv", "invalid lda=%d, n=%d", lda, n);
              return ACLBLAS_STATUS_INVALID_VALUE);
    CHECK_RET(incx != 0 && incx != INT32_MIN, OP_LOGE("aclblasCtrsv", "incx must not be zero or INT32_MIN");
              return ACLBLAS_STATUS_INVALID_VALUE);
    if (n == 0) {
        return ACLBLAS_STATUS_SUCCESS;
    }
    CHECK_RET(a != nullptr, OP_LOGE("aclblasCtrsv", "A must not be nullptr"); return ACLBLAS_STATUS_INVALID_VALUE);
    CHECK_RET(x != nullptr, OP_LOGE("aclblasCtrsv", "x must not be nullptr"); return ACLBLAS_STATUS_INVALID_VALUE);
    const int64_t step = incx;
    const uint64_t stride = step < 0 ? -step : step;
    const uint64_t extent = uint64_t(n - 1) * stride + 1;
    const uint64_t limit = std::numeric_limits<int64_t>::max() / sizeof(aclblasComplex);
    CHECK_RET(uint64_t(n) * lda <= limit && extent <= limit,
              OP_LOGE("aclblasCtrsv", "matrix or vector byte extent exceeds int64 range");
              return ACLBLAS_STATUS_INVALID_VALUE);
    return ACLBLAS_STATUS_SUCCESS;
}

aclblasStatus_t aclblasCtrsv(
    aclblasHandle_t handle, aclblasFillMode_t uplo, aclblasOperation_t trans, aclblasDiagType_t diag, int n,
    const aclblasComplex* a, int lda, aclblasComplex* x, int incx)
{
    CHECK_RET(handle != nullptr, OP_LOGE("aclblasCtrsv", "handle is nullptr"); return ACLBLAS_STATUS_HANDLE_IS_NULLPTR);
    CHECK_RET(n >= 0, OP_LOGE("aclblasCtrsv", "invalid n=%d", n); return ACLBLAS_STATUS_INVALID_VALUE);
    aclblasStatus_t st = ValidateCtrsvParams(uplo, trans, diag, n, lda, incx, a, x);
    CHECK_RET(st == ACLBLAS_STATUS_SUCCESS, return st);
    if (n == 0) {
        return ACLBLAS_STATUS_SUCCESS;
    }
    const int64_t step = incx;
    const uint64_t stride = step < 0 ? -step : step;
    const uint64_t extent = uint64_t(n - 1) * stride + 1;
    CtrsvTilingData tiling{uint32_t(n),    uint32_t(lda),   step,          step < 0 ? extent - 1 : 0,
                           uint32_t(uplo), uint32_t(trans), uint32_t(diag)};
    // issue #2030: 发射失败不再静默返回 SUCCESS（对齐同目录 strsv_kernel_do 既有 aclError 形态）。
    const aclError launchErr = ctrsv_kernel_do(
        reinterpret_cast<uint8_t*>(const_cast<aclblasComplex*>(a)), reinterpret_cast<uint8_t*>(x), tiling,
        handle->stream,
        GetEffectiveWorkspaceSize(handle) >= CTRSV_WORKSPACE_BYTES ? GetEffectiveWorkspace(handle) : nullptr);
    if (launchErr != ACL_SUCCESS) {
        OP_LOGE("aclblasCtrsv", "ctrsv_kernel_do launch failed: %d", static_cast<int>(launchErr));
        return ACLBLAS_STATUS_EXECUTION_FAILED;
    }
    return ACLBLAS_STATUS_SUCCESS;
}
