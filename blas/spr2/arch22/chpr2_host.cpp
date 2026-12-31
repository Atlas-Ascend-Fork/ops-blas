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
#include <cstddef>
#include <limits>
#include "acl/acl.h"
#include "log/log.h"
#include "cann_ops_blas.h"
#include "chpr2_kernel.h"
#include "common/helper/aclblas_handle_internal.h"
#include "common/helper/host_utils.h"

namespace {
aclblasStatus_t ValidateChpr2(
    aclblasHandle_t handle, aclblasFillMode_t uplo, int n, const aclblasComplex* alpha, const aclblasComplex* x,
    int incx, const aclblasComplex* y, int incy, const aclblasComplex* ap, Chpr2TilingData& tiling)
{
    CHECK_RET(handle != nullptr, OP_LOGE("aclblasChpr2", "handle is nullptr"); return ACLBLAS_STATUS_HANDLE_IS_NULLPTR);
    CHECK_RET(n >= 0, OP_LOGE("aclblasChpr2", "n must be nonnegative"); return ACLBLAS_STATUS_INVALID_VALUE);
    CHECK_RET(alpha != nullptr, OP_LOGE("aclblasChpr2", "alpha is nullptr"); return ACLBLAS_STATUS_INVALID_VALUE);
    CHECK_RET(uplo == ACLBLAS_UPPER || uplo == ACLBLAS_LOWER, OP_LOGE("aclblasChpr2", "uplo must be UPPER or LOWER");
              return ACLBLAS_STATUS_INVALID_ENUM);
    CHECK_RET(incx != 0 && incx != INT_MIN, OP_LOGE("aclblasChpr2", "incx must be nonzero and not INT_MIN");
              return ACLBLAS_STATUS_INVALID_VALUE);
    CHECK_RET(incy != 0 && incy != INT_MIN, OP_LOGE("aclblasChpr2", "incy must be nonzero and not INT_MIN");
              return ACLBLAS_STATUS_INVALID_VALUE);
    if (n == 0) {
        return ACLBLAS_STATUS_SUCCESS;
    }
    CHECK_RET(x != nullptr && y != nullptr && ap != nullptr, OP_LOGE("aclblasChpr2", "x, y and ap must not be nullptr");
              return ACLBLAS_STATUS_INVALID_VALUE);

    // Element offsets fit in int64_t for int inputs, but their byte spans may
    // not fit size_t. Reject an impossible allocation before a GM address wraps.
    const uint64_t maxElements = std::numeric_limits<size_t>::max() / sizeof(aclblasComplex);
    const uint64_t absIncx = incx < 0 ? -static_cast<int64_t>(incx) : incx;
    const uint64_t absIncy = incy < 0 ? -static_cast<int64_t>(incy) : incy;
    const uint64_t vectorXLength = static_cast<uint64_t>(n - 1) * absIncx + 1;
    const uint64_t vectorYLength = static_cast<uint64_t>(n - 1) * absIncy + 1;
    const uint64_t packedLength = static_cast<uint64_t>(n) * (static_cast<uint64_t>(n) + 1) / 2;
    CHECK_RET(vectorXLength <= maxElements && vectorYLength <= maxElements && packedLength <= maxElements,
              OP_LOGE("aclblasChpr2", "buffer byte length overflows size_t");
              return ACLBLAS_STATUS_INVALID_VALUE);
    tiling.packedLength = packedLength;
    return ACLBLAS_STATUS_SUCCESS;
}

uint32_t BatchColumns(aclblasFillMode_t uplo, int n, uint32_t cachePhases, uint64_t ubBytes)
{
    const uint32_t roundedN = (static_cast<uint32_t>(n) + 31) & ~31U;
    const uint32_t phases = uplo == ACLBLAS_UPPER ? 1 : (n <= 256 ? 1 : (n < 512 ? 4 : cachePhases));
    uint32_t batchWidth = n <= 256 ? 8 : (n < 512 || uplo == ACLBLAS_UPPER ? 16 : 4);
    if (uplo == ACLBLAS_LOWER && n >= 512 && phases == 4 &&
        (32ULL * phases + 8ULL * (8 + 2)) * roundedN + 4ULL * CHPR2_TILE * sizeof(float) <= ubBytes) {
        batchWidth = 8;
    }
    const uint32_t outputColumns = uplo == ACLBLAS_LOWER && n <= 256 ? batchWidth : 0;
    const uint64_t batchBytes =
        (32ULL * phases + 8ULL * (batchWidth + outputColumns + 2)) * roundedN + 4ULL * CHPR2_TILE * sizeof(float);
    if (batchBytes <= ubBytes && (uplo == ACLBLAS_UPPER ? n <= 1024 : (n <= 256 || phases >= 2))) {
        return batchWidth;
    }
    return 0;
}

aclblasStatus_t ConfigureTiling(aclblasFillMode_t uplo, int n, int incx, int incy, Chpr2TilingData& tiling)
{
    uint64_t ubBytes = 0;
    auto* platform = platform_ascendc::PlatformAscendCManager::GetInstance();
    CHECK_RET(platform != nullptr, return ACLBLAS_STATUS_EXECUTION_FAILED);
    platform->GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubBytes);
    // Four complex cache arrays, two AP slots, seven work tiles and two index tables.
    constexpr uint64_t scratchBytes = CHPR2_TILE * 2ULL * sizeof(float) * 11;
    CHECK_RET(ubBytes >= scratchBytes + 32 * 32, return ACLBLAS_STATUS_EXECUTION_FAILED);
    tiling.cacheElements = static_cast<uint32_t>(std::min<uint64_t>(4096, (ubBytes - scratchBytes) / 32)) & ~31U;
    tiling.cachePhases = 1;
    tiling.batchColumns = 0;
    if (uplo == ACLBLAS_LOWER && n >= 512 && n <= 2048) {
        const uint32_t roundedN = (static_cast<uint32_t>(n) + 31) & ~31U;
        tiling.cachePhases =
            static_cast<uint32_t>(std::min<uint64_t>(4, (ubBytes - scratchBytes) / (32ULL * roundedN)));
    }
    if (n >= 1 && n <= 2048 && incx == 1 && incy == 1) {
        tiling.batchColumns = BatchColumns(uplo, n, tiling.cachePhases, ubBytes);
    }
    if ((n > 1024 || (uplo == ACLBLAS_LOWER && n >= 897)) && incx == 1 && incy == 1 && ubBytes >= CHPR2_ROW_UB_BYTES) {
        tiling.batchColumns = CHPR2_ROW_MODE;
    }
    tiling.n = static_cast<uint32_t>(n);
    tiling.uplo = static_cast<uint32_t>(uplo);
    tiling.incx = static_cast<int64_t>(incx);
    tiling.incy = static_cast<int64_t>(incy);
    tiling.xStart = incx < 0 ? (1 - static_cast<int64_t>(n)) * tiling.incx : 0;
    tiling.yStart = incy < 0 ? (1 - static_cast<int64_t>(n)) * tiling.incy : 0;
    return ACLBLAS_STATUS_SUCCESS;
}
} // namespace

aclblasStatus_t aclblasChpr2(
    aclblasHandle_t handle, aclblasFillMode_t uplo, const int n, const aclblasComplex* alpha, const aclblasComplex* x,
    const int incx, const aclblasComplex* y, const int incy, aclblasComplex* ap)
{
    Chpr2TilingData tiling{};
    const auto validation = ValidateChpr2(handle, uplo, n, alpha, x, incx, y, incy, ap, tiling);
    if (validation != ACLBLAS_STATUS_SUCCESS || n == 0) {
        return validation;
    }
    bool alphaDevice = false;
    const aclblasStatus_t locationStatus = CheckPtrLocation(alpha, &alphaDevice);
    CHECK_RET(locationStatus == ACLBLAS_STATUS_SUCCESS, return locationStatus);
    if (alphaDevice) {
        tiling.alphaAddress = reinterpret_cast<uintptr_t>(alpha);
    } else {
        tiling.alphaReal = alpha->real;
        tiling.alphaImag = alpha->imag;
        if (tiling.alphaReal == 0.0f && tiling.alphaImag == 0.0f) {
            return ACLBLAS_STATUS_SUCCESS;
        }
    }

    const uint32_t coreCount = GetAivCoreCount();
    CHECK_RET(coreCount != 0, OP_LOGE("aclblasChpr2", "GetAivCoreCount failed");
              return ACLBLAS_STATUS_EXECUTION_FAILED);

    const auto config = ConfigureTiling(uplo, n, incx, incy, tiling);
    CHECK_RET(config == ACLBLAS_STATUS_SUCCESS, return config);
    const uint32_t numBlocks = std::min<uint32_t>(tiling.n, coreCount);
    tiling.shortColumns = tiling.n / numBlocks;
    tiling.shortRemainder = tiling.n % numBlocks;
    const aclError launchStatus = chpr2_kernel_do(
        reinterpret_cast<const uint8_t*>(x), reinterpret_cast<const uint8_t*>(y), reinterpret_cast<uint8_t*>(ap),
        tiling, numBlocks, handle->stream);
    CHECK_RET(launchStatus == ACL_SUCCESS, OP_LOGE("aclblasChpr2", "kernel launch failed: %d", launchStatus);
              return ACLBLAS_STATUS_EXECUTION_FAILED);
    return ACLBLAS_STATUS_SUCCESS;
}
