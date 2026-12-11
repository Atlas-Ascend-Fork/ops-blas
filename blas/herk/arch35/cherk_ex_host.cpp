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
#include "cherk_ex_dispatch.h"
#include "common/helper/aclblas_handle_internal.h"
#include "common/helper/host_utils.h"
#include "log/log.h"

namespace {
bool UseDirectGram(const Cherk3mShape& shape, const void* a)
{
    return !shape.conjugate && !shape.int8 && shape.n >= 96 && shape.n <= 192 && shape.n % 32 == 0 &&
           shape.lda == shape.n && shape.k >= 16 && shape.k <= 128 && shape.alpha == 1 && shape.beta == 0 &&
           (reinterpret_cast<uintptr_t>(a) & 31) == 0;
}

bool UseOrderedPath(const Cherk3mShape& shape)
{
    // The reference adds beta*C before each rank-one update in OP_N.
    // Fractional old C can affect every rounding step with integer inputs.
    return !shape.k || shape.alpha == 0 || (shape.n <= 64 && shape.k <= 128) ||
           (shape.int8 && !shape.conjugate && shape.beta != 0) || (shape.alpha != 1 && !shape.int8);
}

bool UseSmallUnit(const Cherk3mShape& shape)
{
    return !shape.int8 && shape.n <= 64 && shape.k >= 2 && shape.k <= 128 && shape.alpha == 1 && shape.beta == 0;
}

aclblasStatus_t Compute(
    const char* opName, aclblasHandle_t handle, const void* a, aclblasComplex* c, Cherk3mShape shape)
{
    shape.netlibOrder = true;
    if (UseDirectGram(shape, a)) {
        const uint32_t cores = GetAicCoreCount();
        if (!cores) {
            OP_LOGE(opName, "GetAicCoreCount returned zero");
            return ACLBLAS_STATUS_INTERNAL_ERROR;
        }
        const uint32_t side = shape.n / 32;
        CherkExDirectGram(a, c, shape, std::min(cores, side * (side + 1) / 2), handle->stream);
        return ACLBLAS_STATUS_SUCCESS;
    }
    if (!UseOrderedPath(shape)) {
        return RunCherkProduct(opName, handle, a, c, shape);
    }
    const auto cores = GetAivCoreCount();
    if (!cores) {
        OP_LOGE(opName, "GetAivCoreCount returned zero");
        return ACLBLAS_STATUS_INTERNAL_ERROR;
    }
    if (UseSmallUnit(shape)) {
        CherkExSmallUnit(a, c, shape, cores, handle->stream);
        return ACLBLAS_STATUS_SUCCESS;
    }
    const uint64_t cells = uint64_t(shape.n) * shape.n;
    const uint32_t blocks = std::min<uint64_t>(cores, (cells + 63) / 64);
    CherkExOrdered(a, c, shape, blocks, handle->stream);
    return ACLBLAS_STATUS_SUCCESS;
}
} // namespace

extern "C" aclblasStatus_t aclblasCherkEx(
    aclblasHandle_t handle, aclblasFillMode_t uplo, aclblasOperation_t trans, int n, int k, const float* alpha,
    const void* A, aclDataType Atype, int lda, const float* beta, aclblasComplex* C, aclDataType Ctype, int ldc)
{
    if (!handle) {
        OP_LOGE("aclblasCherkEx", "handle is null");
        return ACLBLAS_STATUS_HANDLE_IS_NULLPTR;
    }
    if (n < 0 || k < 0) {
        OP_LOGE("aclblasCherkEx", "invalid dimensions: n=%d, k=%d", n, k);
        return ACLBLAS_STATUS_INVALID_VALUE;
    }
    return DispatchCherk(
        Compute, "aclblasCherkEx", handle, uplo, trans, n, k, alpha, A, Atype, lda, beta, C, Ctype, ldc);
}
