/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <limits>
#include "cann_ops_blas.h"
#include "chpmv_kernel.h"
#include "common/helper/aclblas_handle_internal.h"
#include "common/helper/host_utils.h"
#include "log/log.h"

namespace {
aclblasStatus_t Validate(
    aclblasHandle_t handle, aclblasFillMode_t uplo, int n, const aclblasComplex* alpha, const aclblasComplex* ap,
    const aclblasComplex* x, int incx, const aclblasComplex* beta, aclblasComplex* y, int incy)
{
    CHECK_RET(handle != nullptr, OP_LOGE("aclblasChpmv", "handle is nullptr"); return ACLBLAS_STATUS_HANDLE_IS_NULLPTR);
    CHECK_RET(n >= 0, OP_LOGE("aclblasChpmv", "n must be nonnegative"); return ACLBLAS_STATUS_INVALID_VALUE);
    CHECK_RET(uplo == ACLBLAS_UPPER || uplo == ACLBLAS_LOWER, OP_LOGE("aclblasChpmv", "invalid uplo");
              return ACLBLAS_STATUS_INVALID_ENUM);
    CHECK_RET(incx != 0 && incy != 0 && alpha && beta, OP_LOGE("aclblasChpmv", "null scalar or zero stride");
              return ACLBLAS_STATUS_INVALID_VALUE);
    if (n == 0)
        return ACLBLAS_STATUS_SUCCESS;
    CHECK_RET(ap && x && y, OP_LOGE("aclblasChpmv", "null tensor operand"); return ACLBLAS_STATUS_INVALID_VALUE);
    const uint64_t limit = std::numeric_limits<int64_t>::max() / sizeof(aclblasComplex);
    const uint64_t sx = incx < 0 ? -int64_t(incx) : incx;
    const uint64_t sy = incy < 0 ? -int64_t(incy) : incy;
    CHECK_RET(
        uint64_t(n) * (uint64_t(n) + 1) / 2 <= limit && uint64_t(n - 1) * sx < limit && uint64_t(n - 1) * sy < limit,
        OP_LOGE("aclblasChpmv", "operand byte span exceeds address range");
        return ACLBLAS_STATUS_INVALID_VALUE);
    return ACLBLAS_STATUS_SUCCESS;
}

aclblasStatus_t ReadScalar(const aclblasComplex* ptr, aclblasComplex& value, uint64_t& deviceAddress)
{
    bool device = false;
    const auto status = CheckPtrLocation(ptr, &device);
    CHECK_RET(status == ACLBLAS_STATUS_SUCCESS, OP_LOGE("aclblasChpmv", "scalar location query failed"); return status);
    if (device)
        deviceAddress = reinterpret_cast<uintptr_t>(ptr);
    else
        value = *ptr;
    return ACLBLAS_STATUS_SUCCESS;
}

aclblasStatus_t GetCapabilities(bool needUb, uint32_t& cores, uint64_t& ub)
{
    auto* platform = platform_ascendc::PlatformAscendCManager::GetInstance();
    CHECK_RET(platform != nullptr, OP_LOGE("aclblasChpmv", "platform capabilities unavailable");
              return ACLBLAS_STATUS_EXECUTION_FAILED);
    cores = platform->GetCoreNumAiv();
    if (needUb)
        platform->GetCoreMemSize(platform_ascendc::CoreMemType::UB, ub);
    CHECK_RET(cores > 0 && (!needUb || ub > 0), OP_LOGE("aclblasChpmv", "invalid platform capabilities");
              return ACLBLAS_STATUS_EXECUTION_FAILED);
    return ACLBLAS_STATUS_SUCCESS;
}

void SetOutputBias(ChpmvTilingData& t, const aclblasComplex* y)
{
    constexpr uint32_t group = CHPMV_ALIGNMENT / sizeof(aclblasComplex);
    const uint32_t bytes = reinterpret_cast<uintptr_t>(y) % CHPMV_ALIGNMENT;
    if ((t.incy == 1 || t.incy == -1) && bytes % sizeof(aclblasComplex) == 0) {
        const uint32_t elements = bytes / sizeof(aclblasComplex);
        t.rowBias = t.incy == 1 ? elements : (group - (elements + t.n % group) % group) % group;
    }
}

void SetVectorRows(ChpmvTilingData& t, uint32_t cores, uint32_t rowLimit, uint32_t alignment)
{
    if (alignment == 0)
        alignment = 1;
    const uint32_t count = t.n + t.rowBias;
    const uint32_t chunks = (count + cores * rowLimit - 1) / (cores * rowLimit);
    t.vectorRows = ((count + cores * chunks - 1) / (cores * chunks) + alignment - 1) / alignment * alignment;
    t.blockRows = chunks * t.vectorRows;
    t.numBlocks = (t.n + t.rowBias + t.blockRows - 1) / t.blockRows;
}

void SetSmallRows(ChpmvTilingData& t, const aclblasComplex* y, uint32_t cores)
{
    if (cores == 0)
        cores = 1;
    t.small = CHPMV_SCALAR_CACHE;
    const uint32_t groups = (t.n + t.rowBias + 3) / 4;
    t.blockRows = ((groups + cores - 1) / cores) * 4;
    t.numBlocks = (t.n + t.rowBias + t.blockRows - 1) / t.blockRows;
    if (reinterpret_cast<uintptr_t>(y) % sizeof(aclblasComplex) != 0) {
        t.numBlocks = 1;
        t.blockRows = t.n;
    }
}

bool OutputBlocksAreDisjoint(const ChpmvTilingData& t, const aclblasComplex* y)
{
    const uint64_t stride = t.incy < 0 ? uint64_t(-t.incy) : uint64_t(t.incy);
    uint64_t boundary = reinterpret_cast<uintptr_t>(y) % CHPMV_ALIGNMENT;
    if (t.incy < 0)
        boundary = (boundary + ((t.n + t.rowBias) % 4) * (stride % 4) * sizeof(aclblasComplex)) % CHPMV_ALIGNMENT;
    else
        boundary =
            (boundary + CHPMV_ALIGNMENT - (t.rowBias * (stride % 4) % 4) * sizeof(aclblasComplex)) % CHPMV_ALIGNMENT;
    // Logical boundaries are block * blockRows - rowBias. A nonzero bias
    // is also allowed for the independent scale kernel. Physical spans must
    // still occupy disjoint 32-byte write sectors.
    return stride * sizeof(aclblasComplex) >= boundary + sizeof(aclblasComplex);
}

bool UsesTinyScalarCache(const ChpmvTilingData& t)
{
    return t.n > 4 && t.n <= CHPMV_TINY_SCALAR_N && t.incx == 1 && t.incy == 1;
}

bool UsesPackedCache(const ChpmvTilingData& t)
{
    return t.incx == 1 && t.incy == 1 &&
           ((t.n > CHPMV_TINY_SCALAR_N && t.n <= CHPMV_PACKED_SINGLE_N) ||
            (t.n >= (t.upper ? CHPMV_SCALAR_UPPER_N + 1 : CHPMV_PACKED_MULTI_MIN_N) && t.n <= CHPMV_PACKED_SMALL_N));
}

aclblasStatus_t ConfigurePackedCache(ChpmvTilingData& t, const aclblasComplex* y)
{
    uint64_t ub = 0;
    t.blockRows = t.n;
    t.numBlocks = 1;
    if (t.n > CHPMV_PACKED_SINGLE_N) {
        uint32_t cores = 0;
        const auto status = GetCapabilities(true, cores, ub);
        if (status != ACLBLAS_STATUS_SUCCESS)
            return status;
        const uint32_t alignment = t.n <= CHPMV_PACKED_FOUR_ROWS_N ? 4 : 8;
        const uint32_t groups = (t.n + t.rowBias + alignment - 1) / alignment;
        t.blockRows = ((groups + cores - 1) / cores) * alignment;
        t.numBlocks = (t.n + t.rowBias + t.blockRows - 1) / t.blockRows;
        if (reinterpret_cast<uintptr_t>(y) % sizeof(aclblasComplex) != 0) {
            t.numBlocks = 1;
            t.blockRows = t.n;
        }
    }
    // The base packed cache uses at most 125696 bytes. Optional prepared x
    // adds its fixed storage only when the actual UB budget permits it.
    t.small = CHPMV_VECTOR_CACHE;
    t.vectorRows = t.blockRows;
    t.xBytes = (t.n * 8 + CHPMV_ALIGNMENT - 1) / CHPMV_ALIGNMENT * CHPMV_ALIGNMENT + CHPMV_X_PADDING_BYTES;
    constexpr uint64_t fixedBytes = CHPMV_MATRIX_BYTES + CHPMV_SCRATCH_BYTES + CHPMV_BROADCAST_BYTES +
                                    CHPMV_PAIR_PRODUCT_BYTES + CHPMV_PACKED_SMALL_BYTES +
                                    2 * CHPMV_ROWS * sizeof(uint32_t) + CHPMV_PREPARED_X_BYTES;
    if (t.n > CHPMV_PACKED_SINGLE_N && fixedBytes + t.xBytes <= ub)
        t.small = CHPMV_PREPARED_CACHE;
    return ACLBLAS_STATUS_SUCCESS;
}

void ConfigureFullX(ChpmvTilingData& t, uint32_t cores, uint64_t ub, uint64_t cacheBytes)
{
    t.xBytes = static_cast<uint32_t>(cacheBytes);
    const uint64_t stride = t.incx < 0 ? -t.incx : t.incx;
    constexpr uint32_t shortStrideRows = 16;
    const uint32_t fullRows = stride > 1 && stride <= CHPMV_SHORT_X_MAX_STRIDE ? shortStrideRows : 8;
    const uint32_t rowAlignment = t.n <= CHPMV_ROWS ? 4 : fullRows;
    SetVectorRows(t, cores, CHPMV_ROWS, rowAlignment);
    constexpr uint64_t pairedBytes =
        CHPMV_MATRIX_BYTES + CHPMV_SCRATCH_BYTES + CHPMV_BROADCAST_BYTES + CHPMV_PAIR_PRODUCT_BYTES;
    if (t.incx == 1 && cacheBytes + pairedBytes <= ub)
        t.small = CHPMV_PAIR_CACHE;
    if (stride > CHPMV_SHORT_X_MAX_STRIDE && stride <= CHPMV_MAX_DMA_X_STRIDE)
        t.small = CHPMV_WIDE_X_CACHE;
    if (stride >= CHPMV_PAIRED_X_MIN_STRIDE && stride <= CHPMV_MAX_DMA_X_STRIDE && cacheBytes + pairedBytes <= ub)
        t.small = CHPMV_PAIRED_STRIDED_X_CACHE;
}

aclblasStatus_t ConfigureWindowX(ChpmvTilingData& t, uint32_t cores, uint64_t ub)
{
    const uint32_t xBytes = t.incx == 1 ? CHPMV_WINDOW_X_BYTES : CHPMV_WINDOW_STRIDED_X_BYTES;
    const uint64_t required = CHPMV_WINDOW_UB_BYTES - CHPMV_WINDOW_X_BYTES + xBytes;
    CHECK_RET(ub >= required, OP_LOGE("aclblasChpmv", "insufficient UB for window kernel");
              return ACLBLAS_STATUS_EXECUTION_FAILED);
    t.windowX = 1;
    t.xBytes = xBytes;
    SetVectorRows(t, cores, CHPMV_WINDOW_ROWS, 8);
    return ACLBLAS_STATUS_SUCCESS;
}

aclblasStatus_t ConfigureGeneralMatrix(ChpmvTilingData& t, uint32_t cores, uint64_t ub)
{
    if (cores == 0) {
        OP_LOGE("aclblasChpmv", "invalid core count");
        return ACLBLAS_STATUS_EXECUTION_FAILED;
    }
    if (t.n <= CHPMV_SCALAR_MAX_N) {
        CHECK_RET(ub >= CHPMV_ALIGNMENT, OP_LOGE("aclblasChpmv", "insufficient UB");
                  return ACLBLAS_STATUS_EXECUTION_FAILED);
        const uint32_t groups = (t.n + t.rowBias + 3) / 4;
        t.blockRows = ((groups + cores - 1) / cores) * 4;
        return ACLBLAS_STATUS_SUCCESS;
    }
    const uint64_t cacheBytes =
        (uint64_t(t.n) * 8 + CHPMV_ALIGNMENT - 1) / CHPMV_ALIGNMENT * CHPMV_ALIGNMENT + CHPMV_X_PADDING_BYTES;
    if (cacheBytes + CHPMV_MATRIX_BYTES + CHPMV_SCRATCH_BYTES + CHPMV_BROADCAST_BYTES > ub)
        return ConfigureWindowX(t, cores, ub);
    ConfigureFullX(t, cores, ub, cacheBytes);
    return ACLBLAS_STATUS_SUCCESS;
}

aclblasStatus_t ConfigureMatrix(ChpmvTilingData& t, const aclblasComplex* y)
{
    if (UsesPackedCache(t))
        return ConfigurePackedCache(t, y);
    // Tiny scalar kernels need no shape-dependent platform query.
    // Positive unit strides also cache AP/x for the selected small sizes.
    if (t.n <= 2 * CHPMV_ALIGNMENT / sizeof(aclblasComplex) || UsesTinyScalarCache(t)) {
        if (UsesTinyScalarCache(t))
            t.small = CHPMV_SCALAR_CACHE;
        t.blockRows = t.n;
        t.numBlocks = 1;
        return ACLBLAS_STATUS_SUCCESS;
    }
    uint32_t cores = 0;
    uint64_t ub = 0;
    const bool small = t.n >= CHPMV_SMALL_MIN_N && t.n <= CHPMV_SMALL_N && t.incx == 1 && t.incy == 1;
    const auto status = GetCapabilities(!small, cores, ub);
    if (status != ACLBLAS_STATUS_SUCCESS)
        return status;
    if (small) {
        SetSmallRows(t, y, cores);
        return ACLBLAS_STATUS_SUCCESS;
    }
    if (t.n > cores * CHPMV_ROWS && t.incx == 1 && t.incy == 1 &&
        reinterpret_cast<uintptr_t>(y) % sizeof(aclblasComplex) == 0 && ub >= CHPMV_WINDOW_UB_BYTES) {
        t.windowX = 1;
        t.xBytes = CHPMV_WINDOW_X_BYTES;
        SetVectorRows(t, cores, CHPMV_WINDOW_ROWS, 8);
        return ACLBLAS_STATUS_SUCCESS;
    }
    const auto generalStatus = ConfigureGeneralMatrix(t, cores, ub);
    if (generalStatus != ACLBLAS_STATUS_SUCCESS)
        return generalStatus;
    t.numBlocks = (t.n + t.rowBias + t.blockRows - 1) / t.blockRows;
    // Partial DMA writes must not share a 32-byte GM transaction between cores.
    if ((t.incy != 1 || reinterpret_cast<uintptr_t>(y) % CHPMV_ALIGNMENT != 0) && !OutputBlocksAreDisjoint(t, y)) {
        t.numBlocks = 1;
        t.blockRows = t.n;
    }
    return ACLBLAS_STATUS_SUCCESS;
}
void SetSafeOutputBias(ChpmvTilingData& t, const aclblasComplex* y)
{
    constexpr uint32_t group = CHPMV_ALIGNMENT / sizeof(aclblasComplex);
    for (t.rowBias = 0; t.rowBias < group; ++t.rowBias)
        if (OutputBlocksAreDisjoint(t, y))
            return;
    t.rowBias = 0;
}

aclblasStatus_t ConfigureScale(ChpmvTilingData& t, const aclblasComplex* y)
{
    SetSafeOutputBias(t, y);
    const uint64_t stride = t.incy < 0 ? -t.incy : t.incy;
    uint32_t grain = stride == 1 ? CHPMV_SCALE_GRAIN : CHPMV_SCALE_STRIDED_GRAIN;
    const bool nonzeroBeta = t.betaReal != 0 || t.betaImag != 0;
    constexpr uint32_t tinyFourRowsLimit = 96;
    const uint32_t tinyRows = t.n <= tinyFourRowsLimit ? CHPMV_SCALE_TINY_ROWS : CHPMV_SCALE_TINY_MAX_ROWS;
    const bool tryTiny = stride > 1 && stride <= 3 && nonzeroBeta && t.n > 8;
    uint32_t cores = 1;
    uint64_t ub = 0;
    if (t.n > grain || tryTiny) {
        const auto status = GetCapabilities(false, cores, ub);
        if (status != ACLBLAS_STATUS_SUCCESS)
            return status;
    }
    const bool tiny = tryTiny && t.n + t.rowBias <= tinyRows * cores;
    if (tiny)
        grain = tinyRows;
    const uint32_t wanted = tiny ? (t.n + t.rowBias + grain - 1) / grain : std::max(uint32_t(1), t.n / grain);
    const uint32_t blocks = std::min(cores, wanted);
    if (blocks == 0) {
        OP_LOGE("aclblasChpmv", "invalid scale block count");
        return ACLBLAS_STATUS_EXECUTION_FAILED;
    }
    t.blockRows = ((t.n + t.rowBias + blocks - 1) / blocks + 3) / 4 * 4;
    t.numBlocks = (t.n + t.rowBias + t.blockRows - 1) / t.blockRows;
    if (!OutputBlocksAreDisjoint(t, y)) {
        t.numBlocks = 1;
        t.blockRows = t.n;
    }
    t.small = tiny && t.blockRows <= CHPMV_SCALE_TINY_MAX_ROWS ? CHPMV_SCALE_TINY : CHPMV_SCALE_ONLY;
    return ACLBLAS_STATUS_SUCCESS;
}

aclblasStatus_t Configure(ChpmvTilingData& t, const aclblasComplex* y)
{
    SetOutputBias(t, y);
    const uint64_t stride = t.incy < 0 ? -t.incy : t.incy;
    if (t.alphaAddress == 0 && t.betaAddress == 0 && t.alphaReal == 0 && t.alphaImag == 0 &&
        stride - 1 <= CHPMV_SCALE_MAX_DMA_GAP)
        return ConfigureScale(t, y);
    if (stride > 1 && t.n > 2 * CHPMV_ALIGNMENT / sizeof(aclblasComplex))
        SetSafeOutputBias(t, y);
    return ConfigureMatrix(t, y);
}
} // namespace

aclblasStatus_t aclblasChpmv(
    aclblasHandle_t handle, aclblasFillMode_t uplo, int n, const aclblasComplex* alpha, const aclblasComplex* ap,
    const aclblasComplex* x, int incx, const aclblasComplex* beta, aclblasComplex* y, int incy)
{
    const auto valid = Validate(handle, uplo, n, alpha, ap, x, incx, beta, y, incy);
    if (valid != ACLBLAS_STATUS_SUCCESS || n == 0)
        return valid;
    ChpmvTilingData t{};
    aclblasComplex a{};
    aclblasComplex b{};
    auto status = ReadScalar(alpha, a, t.alphaAddress);
    if (status != ACLBLAS_STATUS_SUCCESS)
        return status;
    status = ReadScalar(beta, b, t.betaAddress);
    if (status != ACLBLAS_STATUS_SUCCESS)
        return status;
    if (t.alphaAddress == 0 && t.betaAddress == 0 && a.real == 0 && a.imag == 0 && b.real == 1 && b.imag == 0)
        return ACLBLAS_STATUS_SUCCESS;
    t.n = n;
    t.upper = uplo == ACLBLAS_UPPER;
    t.incx = incx;
    t.incy = incy;
    t.xStart = incx < 0 ? -int64_t(n - 1) * incx : 0;
    t.yStart = incy < 0 ? -int64_t(n - 1) * incy : 0;
    t.alphaReal = a.real;
    t.alphaImag = a.imag;
    t.betaReal = b.real;
    t.betaImag = b.imag;
    status = Configure(t, y);
    if (status != ACLBLAS_STATUS_SUCCESS)
        return status;
    if (t.numBlocks == 1)
        t.rowBias = 0;
    const auto launch = chpmv_kernel_do(
        reinterpret_cast<uint8_t*>(const_cast<aclblasComplex*>(ap)),
        reinterpret_cast<uint8_t*>(const_cast<aclblasComplex*>(x)), reinterpret_cast<uint8_t*>(y), t, handle->stream);
    CHECK_RET(launch == ACL_SUCCESS, OP_LOGE("aclblasChpmv", "kernel launch failed: %d", launch);
              return ACLBLAS_STATUS_EXECUTION_FAILED);
    return ACLBLAS_STATUS_SUCCESS;
}
