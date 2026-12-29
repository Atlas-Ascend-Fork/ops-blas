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
 * \file ctrttp_host.cpp
 * \brief Host-side implementation for aclblasCtrttp (arch22 / dav-2201).
 */

#include <algorithm>
#include <cstdint>
#include "cann_ops_blas.h"
#include "common/helper/aclblas_handle_internal.h"
#include "common/helper/host_utils.h"
#include "ctrttp_tiling_data.h"
#include "ctrttp_kernel.h"
#include "log/log.h"

namespace {

constexpr const char* OP_TAG = "aclblasCtrttp";

static_assert(sizeof(aclblasComplex) == 8U, "aclblasComplex must be a pair of float32");

// Parameter contract shared with arch35 (documented in include/cann_ops_blas.h and
// blas/trttp/README.md): handle -> n < 0 -> uplo -> lda >= max(1, n) -> n == 0
// quick return -> A -> AP. Illegal uplo is INVALID_VALUE on every architecture
// (same as cuBLAS), and n == 0 with lda == 0 is invalid, not a no-op.
aclblasStatus_t ValidateCtrttpParams(
    aclblasFillMode_t uplo, int n, const aclblasComplex* A, int lda, const aclblasComplex* AP)
{
    if (n < 0) {
        OP_LOGE(OP_TAG, "n=%d, expected >= 0", n);
        return ACLBLAS_STATUS_INVALID_VALUE;
    }
    if (uplo != ACLBLAS_UPPER && uplo != ACLBLAS_LOWER) {
        OP_LOGE(OP_TAG, "uplo=%d, expected 121(UPPER) or 122(LOWER)", static_cast<int>(uplo));
        return ACLBLAS_STATUS_INVALID_VALUE;
    }
    const int minLda = std::max(1, n);
    if (lda < minLda) {
        OP_LOGE(OP_TAG, "lda=%d, expected >= max(1, n)=%d", lda, minLda);
        return ACLBLAS_STATUS_INVALID_VALUE;
    }
    if (n == 0) {
        return ACLBLAS_STATUS_SUCCESS;
    }
    if (A == nullptr) {
        OP_LOGE(OP_TAG, "A must not be nullptr");
        return ACLBLAS_STATUS_INVALID_VALUE;
    }
    if (AP == nullptr) {
        OP_LOGE(OP_TAG, "AP must not be nullptr");
        return ACLBLAS_STATUS_INVALID_VALUE;
    }
    return ACLBLAS_STATUS_SUCCESS;
}

} // namespace

aclblasStatus_t aclblasCtrttp(
    aclblasHandle_t handle, aclblasFillMode_t uplo, int n, const aclblasComplex* A, int lda, aclblasComplex* AP)
{
    if (handle == nullptr) {
        OP_LOGE(OP_TAG, "handle is nullptr");
        return ACLBLAS_STATUS_HANDLE_IS_NULLPTR;
    }

    const aclblasStatus_t status = ValidateCtrttpParams(uplo, n, A, lda, AP);
    if (status != ACLBLAS_STATUS_SUCCESS || n == 0) {
        return status;
    }

    const uint32_t cores = GetAivCoreCount();
    if (cores == 0U) {
        OP_LOGE(OP_TAG, "vector core count is 0");
        return ACLBLAS_STATUS_EXECUTION_FAILED;
    }
    const uint32_t useCoreNum = std::min<uint32_t>(cores, static_cast<uint32_t>(n));

    CtrttpTilingData tiling{};
    tiling.n = static_cast<uint32_t>(n);
    tiling.lda = static_cast<uint32_t>(lda);
    tiling.uplo = (uplo == ACLBLAS_LOWER) ? CTRTTP_UPLO_LOWER : CTRTTP_UPLO_UPPER;
    tiling.useCoreNum = useCoreNum;

    OP_LOGD(OP_TAG, "tiling: n=%u lda=%u uplo=%u blocks=%u", tiling.n, tiling.lda, tiling.uplo, tiling.useCoreNum);

    const aclError launch = ctrttp_kernel_do(
        reinterpret_cast<uint8_t*>(const_cast<aclblasComplex*>(A)), reinterpret_cast<uint8_t*>(AP), tiling,
        tiling.useCoreNum, handle->stream);
    if (launch != ACL_SUCCESS) {
        OP_LOGE(OP_TAG, "ctrttp_kernel_do launch failed: %d", static_cast<int>(launch));
        return ACLBLAS_STATUS_EXECUTION_FAILED;
    }
    return ACLBLAS_STATUS_SUCCESS;
}
