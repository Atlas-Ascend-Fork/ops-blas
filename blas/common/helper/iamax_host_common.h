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

#include "cann_ops_blas.h"
#include "cann_ops_blas_common.h"
#include "log/log.h"

// Host-side entry sequence shared by the arch22 and arch35 aclblasIcamax implementations
// (codecheck: the arch host files duplicated the parameter validation preamble and the
// validate/quick-return entry sequence verbatim). The per-arch strided-span guards
// intentionally differ between the AIV and SIMT kernels, so each arch file keeps its own
// ValidateIcamaxParams wrapper on top of the shared checks below.

// Parameter validator contract: runs the shared checks plus the arch-specific strided-span
// guard, sets quickReturn for the no-launch path, and returns the validation status.
typedef aclblasStatus_t (*IcamaxParamsValidator)(
    aclblasHandle_t handle, int n, const aclblasComplex* x, int incx, const int* result, bool& quickReturn);

// Quick-return writer contract: writes the zero result through the bound stream.
typedef aclblasStatus_t (*IcamaxQuickReturnWriter)(aclblasHandle_t handle, int* result);

// Shared validation checks: handle -> n < 0 -> result nullptr -> (n == 0 || incx < 1) quick
// return -> x nullptr. Validation order is part of the contract: `result` is rejected before
// the quick return so a null output is reported for every n, and the quick return precedes
// the `x` check.
static inline aclblasStatus_t IcamaxValidateCommon(
    aclblasHandle_t handle, int n, const aclblasComplex* x, int incx, const int* result, bool& quickReturn)
{
    quickReturn = false;
    if (handle == nullptr) {
        OP_LOGE("aclblasIcamax", "handle is nullptr");
        return ACLBLAS_STATUS_HANDLE_IS_NULLPTR;
    }
    if (n < 0) {
        OP_LOGE("aclblasIcamax", "n must be non-negative, got %d", n);
        return ACLBLAS_STATUS_INVALID_VALUE;
    }
    if (result == nullptr) {
        OP_LOGE("aclblasIcamax", "result must not be nullptr");
        return ACLBLAS_STATUS_INVALID_VALUE;
    }
    if (n == 0 || incx < 1) {
        quickReturn = true;
        return ACLBLAS_STATUS_SUCCESS;
    }
    if (x == nullptr) {
        OP_LOGE("aclblasIcamax", "x must not be nullptr when n > 0");
        return ACLBLAS_STATUS_INVALID_VALUE;
    }
    return ACLBLAS_STATUS_SUCCESS;
}

// Runs the shared entry sequence: per-arch validation first, then the n == 0 / incx < 1
// quick return written through the bound stream. Returns false when the caller must return
// *stOut immediately (validation error, or the quick return already completed); true when
// the caller should continue with the arch launch path.
static inline bool IcamaxEntryProceed(
    aclblasHandle_t handle, int n, const aclblasComplex* x, int incx, int* result, IcamaxParamsValidator validateParams,
    IcamaxQuickReturnWriter writeQuickReturn, aclblasStatus_t* stOut)
{
    bool quickReturn = false;
    *stOut = validateParams(handle, n, x, incx, result, quickReturn);
    if (*stOut != ACLBLAS_STATUS_SUCCESS) {
        return false;
    }
    if (quickReturn) {
        *stOut = writeQuickReturn(handle, result);
        return false;
    }
    return true;
}
