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
#include <cstdint>
#include <limits>

#include "acl/acl.h"
#include "cann_ops_blas.h"
#include "common/helper/aclblas_handle_internal.h"
#include "common/helper/host_utils.h"
#include "common/helper/kernel_constant.h"
#include "log/log.h"
#include "csbmv_kernel.h"

static_assert(sizeof(aclblasComplex) == 2U * sizeof(float), "CSBMV requires interleaved complex64");
static_assert(offsetof(aclblasComplex, real) == 0U, "unexpected aclblasComplex real offset");
static_assert(offsetof(aclblasComplex, imag) == sizeof(float), "unexpected aclblasComplex imag offset");

static aclblasStatus_t ValidateCsbmvParams(
    aclblasFillMode_t uplo, int k, int lda, int incx, int incy, const aclblasComplex* alpha, const aclblasComplex* beta,
    const aclblasComplex* a, const aclblasComplex* x, const aclblasComplex* y)
{
    if (uplo != ACLBLAS_UPPER && uplo != ACLBLAS_LOWER) {
        OP_LOGE("aclblasCsbmv", "invalid uplo=%d", static_cast<int>(uplo));
        return ACLBLAS_STATUS_INVALID_VALUE;
    }
    // k == INT_MAX cannot have a representable lda >= k + 1.
    if (k < 0 || k == INT_MAX || lda < k + 1) {
        OP_LOGE("aclblasCsbmv", "invalid k=%d lda=%d", k, lda);
        return ACLBLAS_STATUS_INVALID_VALUE;
    }
    if (incx == 0 || incx == INT_MIN || incy == 0 || incy == INT_MIN) {
        OP_LOGE("aclblasCsbmv", "invalid incx=%d incy=%d", incx, incy);
        return ACLBLAS_STATUS_INVALID_VALUE;
    }
    if (alpha == nullptr || beta == nullptr || a == nullptr || x == nullptr || y == nullptr) {
        OP_LOGE("aclblasCsbmv", "null data pointer");
        return ACLBLAS_STATUS_INVALID_VALUE;
    }
    return ACLBLAS_STATUS_SUCCESS;
}

struct CsbmvByteSpan {
    std::uintptr_t begin;
    std::uintptr_t end;
};

static bool MakeCsbmvByteSpan(const void* ptr, uint64_t bytes, CsbmvByteSpan& span)
{
    const std::uintptr_t begin = reinterpret_cast<std::uintptr_t>(ptr);
    if (bytes > static_cast<uint64_t>(std::numeric_limits<std::uintptr_t>::max() - begin)) {
        return false;
    }
    span = {begin, begin + static_cast<std::uintptr_t>(bytes)};
    return true;
}

static bool CsbmvSpansOverlap(const CsbmvByteSpan& lhs, const CsbmvByteSpan& rhs)
{
    return lhs.begin < rhs.end && rhs.begin < lhs.end;
}

static bool HasSafeCsbmvSpans(
    int n, int lda, int incx, int incy, const aclblasComplex* a, const aclblasComplex* x, const aclblasComplex* y)
{
    if (n == 0) {
        return true;
    }
    const uint64_t maxBytes = std::numeric_limits<uint64_t>::max();
    const uint64_t elementBytes = sizeof(aclblasComplex);
    const uint64_t rows = static_cast<uint64_t>(n);
    if (rows > maxBytes / static_cast<uint64_t>(lda)) {
        return false;
    }
    const uint64_t matrixElements = rows * static_cast<uint64_t>(lda);
    const uint64_t absIncx = static_cast<uint64_t>(incx < 0 ? -static_cast<int64_t>(incx) : incx);
    const uint64_t absIncy = static_cast<uint64_t>(incy < 0 ? -static_cast<int64_t>(incy) : incy);
    const uint64_t logicalCount = rows - 1U;
    if (logicalCount > maxBytes / absIncx || logicalCount > maxBytes / absIncy) {
        return false;
    }
    const uint64_t xElements = 1U + logicalCount * absIncx;
    const uint64_t yElements = 1U + logicalCount * absIncy;
    if (matrixElements > maxBytes / elementBytes || xElements > maxBytes / elementBytes ||
        yElements > maxBytes / elementBytes) {
        return false;
    }

    CsbmvByteSpan aSpan{};
    CsbmvByteSpan xSpan{};
    CsbmvByteSpan ySpan{};
    const uint64_t aBytes = matrixElements * elementBytes;
    const uint64_t xBytes = xElements * elementBytes;
    const uint64_t yBytes = yElements * elementBytes;
    if (!MakeCsbmvByteSpan(a, aBytes, aSpan) || !MakeCsbmvByteSpan(x, xBytes, xSpan) ||
        !MakeCsbmvByteSpan(y, yBytes, ySpan)) {
        return false;
    }
    // A and x are read-only inputs, so their alias is deterministic.  The
    // kernel writes y while reading A/x, therefore aliases involving y are
    // rejected to avoid row-scheduling-dependent results.
    return !CsbmvSpansOverlap(aSpan, ySpan) && !CsbmvSpansOverlap(xSpan, ySpan);
}

static aclblasStatus_t PrepareCsbmvTiling(
    int n, int k, int lda, int incx, int incy, const aclblasComplex& alpha, const aclblasComplex& beta,
    aclblasFillMode_t uplo, CsbmvTilingData& tiling, uint32_t& useBlocks)
{
    const uint32_t aivCoreNum = GetAivCoreCount();
    if (aivCoreNum == 0U) {
        OP_LOGE("aclblasCsbmv", "AIV core count is zero");
        return ACLBLAS_STATUS_EXECUTION_FAILED;
    }
    useBlocks = std::min<uint32_t>(static_cast<uint32_t>(n), aivCoreNum);
    if (useBlocks == 0U) {
        OP_LOGE("aclblasCsbmv", "computed block count is zero");
        return ACLBLAS_STATUS_EXECUTION_FAILED;
    }
    const uint32_t kEff = std::min<uint32_t>(static_cast<uint32_t>(k), static_cast<uint32_t>(n - 1));
    const uint32_t rowsPerBlock = static_cast<uint32_t>((static_cast<uint64_t>(n) + useBlocks - 1U) / useBlocks);
    tiling.numBlocks = useBlocks;
    tiling.cyclicRows = (kEff > rowsPerBlock) ? 1U : 0U;
    tiling.n = static_cast<uint32_t>(n);
    tiling.k = static_cast<uint32_t>(k);
    tiling.lda = static_cast<uint32_t>(lda);
    tiling.uplo = static_cast<uint32_t>(uplo);
    tiling.alphaReal = alpha.real;
    tiling.alphaImag = alpha.imag;
    tiling.betaReal = beta.real;
    tiling.betaImag = beta.imag;
    tiling.incx = static_cast<int64_t>(incx);
    tiling.incy = static_cast<int64_t>(incy);
    return ACLBLAS_STATUS_SUCCESS;
}

static aclblasStatus_t LaunchCsbmv(
    aclblasFillMode_t uplo, int n, int k, int lda, int incx, int incy, const aclblasComplex* a, const aclblasComplex* x,
    aclblasComplex* y, const CsbmvTilingData& tiling, uint32_t useBlocks, void* stream)
{
    OP_LOGI(
        "aclblasCsbmv", "launching: uplo=%d n=%d k=%d lda=%d incx=%d incy=%d blocks=%u", static_cast<int>(uplo), n, k,
        lda, incx, incy, useBlocks);
    // issue #1802: 改判 kernel_do 返回的本次发射状态，不再用 PeekAtLastError
    // （不消费、会读到历史残留导致误报/漏报；对齐同族 ssbmv/chbmv 口径）
    const aclError launchErr = csbmv_kernel_do(
        reinterpret_cast<uint8_t*>(const_cast<aclblasComplex*>(a)),
        reinterpret_cast<uint8_t*>(const_cast<aclblasComplex*>(x)), reinterpret_cast<uint8_t*>(y), tiling, useBlocks,
        stream);
    if (launchErr != ACL_SUCCESS) {
        OP_LOGE("aclblasCsbmv", "kernel launch failed: aclError=%d", static_cast<int>(launchErr));
        return ACLBLAS_STATUS_EXECUTION_FAILED;
    }
    return ACLBLAS_STATUS_SUCCESS;
}

aclblasStatus_t aclblasCsbmv(
    aclblasHandle_t handle, aclblasFillMode_t uplo, int n, int k, const aclblasComplex* alpha, const aclblasComplex* A,
    int lda, const aclblasComplex* x, int incx, const aclblasComplex* beta, aclblasComplex* y, int incy)
{
    if (handle == nullptr) {
        OP_LOGE("aclblasCsbmv", "handle is nullptr");
        return ACLBLAS_STATUS_HANDLE_IS_NULLPTR;
    }
    if (n < 0) {
        OP_LOGE("aclblasCsbmv", "invalid n=%d", n);
        return ACLBLAS_STATUS_INVALID_VALUE;
    }
    const aclblasStatus_t status = ValidateCsbmvParams(uplo, k, lda, incx, incy, alpha, beta, A, x, y);
    if (status != ACLBLAS_STATUS_SUCCESS) {
        return status;
    }
    if (!HasSafeCsbmvSpans(n, lda, incx, incy, A, x, y)) {
        OP_LOGE("aclblasCsbmv", "matrix/vector span overflow or unsupported A/x/y overlap");
        return ACLBLAS_STATUS_INVALID_VALUE;
    }
    if (n == 0) {
        return ACLBLAS_STATUS_SUCCESS;
    }

    auto* h = handle;
    if (h->stream == nullptr) {
        OP_LOGE("aclblasCsbmv", "handle stream is nullptr");
        return ACLBLAS_STATUS_NOT_INITIALIZED;
    }

    // issue #1810: probe alpha/beta via the shared helper in host_utils.h.
    aclblasComplex alphaHost{};
    aclblasComplex betaHost{};
    const aclblasStatus_t scalarStatus =
        ResolveAlphaBetaHost(h->stream, "aclblasCsbmv", alpha, beta, alphaHost, betaHost);
    if (scalarStatus != ACLBLAS_STATUS_SUCCESS) {
        return scalarStatus;
    }

    // With alpha=0 and beta=1 the BLAS result is exactly the input y. After
    // validation this is a semantic no-op, so avoid an unnecessary launch and
    // avoid touching A, x, or y.
    if (alpha->real == 0.0f && alpha->imag == 0.0f && beta->real == 1.0f && beta->imag == 0.0f) {
        return ACLBLAS_STATUS_SUCCESS;
    }

    CsbmvTilingData tiling{};
    uint32_t useBlocks = 0U;
    const aclblasStatus_t tilingStatus =
        PrepareCsbmvTiling(n, k, lda, incx, incy, *alpha, *beta, uplo, tiling, useBlocks);
    if (tilingStatus != ACLBLAS_STATUS_SUCCESS) {
        return tilingStatus;
    }
    return LaunchCsbmv(uplo, n, k, lda, incx, incy, A, x, y, tiling, useBlocks, h->stream);
}
