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
 * \file nrm2_host.cpp
 * \brief Host-side dispatch for arch35 aclblasSnrm2.
 *        Reuses the scaled sum-of-squares implementation in aclblasSnrm2Ex.
 */

#include "acl/acl.h"
#include "log/log.h"
#include "cann_ops_blas.h"

static aclblasStatus_t ValidateSnrm2Params(aclblasHandle_t handle, int n, int incx, const float* x, float* result)
{
    if (handle == nullptr) {
        OP_LOGE("aclblasSnrm2", "handle is nullptr");
        return ACLBLAS_STATUS_HANDLE_IS_NULLPTR;
    }
    if (result == nullptr) {
        OP_LOGE("aclblasSnrm2", "result must not be nullptr");
        return ACLBLAS_STATUS_INVALID_VALUE;
    }
    if ((n > 0 && incx > 0) && x == nullptr) {
        OP_LOGE("aclblasSnrm2", "x must not be nullptr when n > 0 and incx > 0");
        return ACLBLAS_STATUS_INVALID_VALUE;
    }
    return ACLBLAS_STATUS_SUCCESS;
}

aclblasStatus_t aclblasSnrm2(aclblasHandle_t handle, int n, const float* x, int incx, float* result)
{
    OP_LOGD("aclblasSnrm2", "entry: n=%d, incx=%d", n, incx);

    aclblasStatus_t status = ValidateSnrm2Params(handle, n, incx, x, result);
    if (status != ACLBLAS_STATUS_SUCCESS) {
        return status;
    }

    // Preserve the existing quick-return semantics for non-positive sizes/strides.
    if (n <= 0 || incx <= 0) {
        float zero = 0.0f;
        aclError memRet = aclrtMemcpy(result, sizeof(float), &zero, sizeof(float), ACL_MEMCPY_HOST_TO_DEVICE);
        if (memRet != ACL_SUCCESS) {
            OP_LOGE("aclblasSnrm2", "aclrtMemcpy for early-return zero failed: %d", memRet);
            return ACLBLAS_STATUS_EXECUTION_FAILED;
        }
        return ACLBLAS_STATUS_SUCCESS;
    }

    // Reuse the arch35 scaled sum-of-squares path to avoid intermediate FP32 overflow/underflow.
    status = aclblasSnrm2Ex(handle, ACL_FLOAT, x, n, incx, result);
    if (status == ACLBLAS_STATUS_ALLOC_FAILED) {
        return ACLBLAS_STATUS_EXECUTION_FAILED;
    }
    return status;
}
