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
#include "cann_ops_blas.h"
#include "common/helper/aclblas_handle_internal.h"
#include "common/helper/host_utils.h"
#include "log/log.h"
#include "gemm/arch35/cgemm_kernel.h"
#include "gemm/arch35/gemm_host_common.h"
#include "cherk_ex_dispatch.h"

namespace {
uint32_t Blocks(uint64_t count, uint32_t cores) { return std::min<uint64_t>((count + 255) / 256, cores); }

bool UseOnchip(const Cherk3mShape& t)
{
    return !t.int8 && t.n >= 128 && t.n <= 1536 && t.lda == t.rows && t.k <= 96 && t.alpha == 1 && t.beta == 0 &&
           t.ldc <= 16384;
}
aclblasStatus_t RunOnchip(
    const char* opName, aclblasHandle_t h, const void* a, aclblasComplex* c, Cherk3mShape t, uint32_t vectors,
    uint32_t cubes)
{
    const uint32_t side = CeilDiv<uint32_t>(t.n, CGEMM_FUSED_TILE);
    CgemmOnchipTilingData data{
        t.n,
        t.n,
        t.k,
        t.lda,
        t.lda,
        t.ldc,
        uint8_t(t.conjugate),
        uint8_t(!t.conjugate),
        uint8_t(t.conjugate),
        uint8_t(!t.conjugate)};
    t.inputPlane = (size_t(t.n) * t.k + 127) / 128 * 128;
    auto status = EnsureDefaultWorkspace(h, 4 * t.inputPlane * sizeof(float) + 511);
    if (status != ACLBLAS_STATUS_SUCCESS) {
        OP_LOGE(opName, "workspace allocation failed, status=%d", status);
        return status;
    }
    const uintptr_t address = reinterpret_cast<uintptr_t>(GetEffectiveWorkspace(h));
    auto* packed = reinterpret_cast<uint8_t*>((address + 511) & ~uintptr_t(511));
    if (t.k > 16) {
        Cherk3mPackContiguous(a, packed, t, Blocks(size_t(t.n) * t.k, vectors), h->stream);
    }
    Cherk3mOnchip(
        std::min(cubes, side * (side + 1) / 2), h->stream, (uint8_t*)a, (uint8_t*)c, packed, data, t.upper,
        t.netlibOrder);
    return ACLBLAS_STATUS_SUCCESS;
}
GemmTilingData ProductTiling(const Cherk3mShape& t, uint32_t span, uint32_t cubes)
{
    auto product = BuildGemmTilingData(
        t.n, t.n, t.k, t.rows, t.rows, t.productLd, t.conjugate ? ACLBLAS_OP_T : ACLBLAS_OP_N,
        t.conjugate ? ACLBLAS_OP_N : ACLBLAS_OP_T, 1, 0, 0, 0);
    ApplyGemmColMajorSwap(product);
    product.baseM = product.baseN = t.n <= 64 ? 16 : t.n < 512 ? 32 : 128;
    product.cgemmThreeProducts = 1;
    product.cgemmKPartitions = t.parts;
    product.cgemmKSpan = span;
    const uint64_t tiles = CeilDiv<uint64_t>(t.n, product.baseM);
    product.usedCoreNum = std::min<uint64_t>(cubes, 3 * t.parts * tiles * (tiles + 1) / 2);
    return product;
}
bool UseContiguousStore(const Cherk3mShape& t)
{
    return !t.netlibOrder && !t.int8 && t.lda == t.rows && t.ldc <= 16384 && t.n <= 8192 && t.n >= 256 && t.k <= 512 &&
           t.k * 4 <= t.n && t.alpha == 1 && t.beta == 0;
}
aclblasStatus_t PreparePartitionWorkspace(
    const char* opName, aclblasHandle_t h, Cherk3mShape& t, uint32_t& span, uint8_t*& workspace)
{
    const uint64_t inputs = uint64_t(t.n) * t.k;
    t.inputPlane = (inputs + 127) / 128 * 128;
    t.productLd = (t.n + 15) / 16 * 16;
    t.productPlane = uint64_t(t.productLd) * t.productLd;
    // Bound the FP32 dot length before combining the three products. Each
    // partition occupies a padded triangular output plane in the shared Cube kernel.
    const bool smallOrder = t.n <= 32;
    span = smallOrder ? 64 : 512;
    t.parts = smallOrder ? (t.k + 63) / 64 : (t.k + 511) / 512;
    constexpr uint64_t limit = ACLBLAS_MAX_WORKSPACE_SIZE / sizeof(float);
    if (t.inputPlane > limit / 4 || t.productPlane > limit / 3 ||
        t.parts > (limit - 4 * t.inputPlane) / (3 * t.productPlane) ||
        4 * t.inputPlane + 3 * t.productPlane * t.parts > limit - 128) {
        OP_LOGE(opName, "workspace exceeds the limit for n=%u, k=%u", t.n, t.k);
        return ACLBLAS_STATUS_ALLOC_FAILED;
    }
    const size_t bytes = sizeof(float) * (4 * t.inputPlane + 3 * t.productPlane * t.parts);
    const auto status = EnsureDefaultWorkspace(h, bytes + 511);
    if (status != ACLBLAS_STATUS_SUCCESS) {
        OP_LOGE(opName, "workspace allocation failed, status=%d", status);
        return status;
    }
    const uintptr_t addr = reinterpret_cast<uintptr_t>(GetEffectiveWorkspace(h));
    workspace = reinterpret_cast<uint8_t*>((addr + 511) & ~uintptr_t(511));
    return ACLBLAS_STATUS_SUCCESS;
}

aclblasStatus_t RunPartitioned(
    const char* opName, aclblasHandle_t h, const void* a, aclblasComplex* c, Cherk3mShape t, uint32_t vectors,
    uint32_t cubes, uint32_t outBlocks)
{
    uint32_t span = 0;
    uint8_t* real = nullptr;
    const auto status = PreparePartitionWorkspace(opName, h, t, span, real);
    if (status != ACLBLAS_STATUS_SUCCESS) {
        return status;
    }
    const uint64_t inputs = uint64_t(t.n) * t.k;
    const size_t stride = t.inputPlane * sizeof(float);
    auto* imag = real + stride;
    auto* plus = imag + stride;
    auto* minus = plus + stride;
    auto* p0 = minus + stride;
    auto* p1 = p0 + t.parts * t.productPlane * sizeof(float);
    auto* p2 = p1 + t.parts * t.productPlane * sizeof(float);
    const auto product = ProductTiling(t, span, cubes);
    const bool shortDepth = UseContiguousStore(t);
    const bool unitStore = t.netlibOrder && t.alpha == 1 && t.beta == 0;
    const bool compactFloat =
        !t.int8 && t.lda == t.rows && !(reinterpret_cast<uintptr_t>(a) % 8) && t.inputPlane <= UINT32_MAX / 4;
    if (shortDepth || (unitStore && compactFloat)) {
        Cherk3mPackContiguous(a, real, t, Blocks(inputs, vectors), h->stream);
    } else {
        Cherk3mPack(a, real, t, Blocks(inputs, vectors), h->stream);
    }
    gemm_cgemm_triangular_products_do(
        product.usedCoreNum, h->stream, real, imag, real, imag, plus, minus, p0, p1, p2, p2, product, !t.upper);
    if (unitStore) {
        CherkExUnitStore(a, c, p0, t, std::min(t.n, vectors), h->stream);
    } else if (shortDepth) {
        Cherk3mStoreSingle(a, c, p0, t, outBlocks, h->stream);
    } else {
        Cherk3mUpdate(a, c, p0, t, outBlocks, h->stream);
    }
    return ACLBLAS_STATUS_SUCCESS;
}

bool UseDirectSmall(const Cherk3mShape& t, bool unitProduct)
{
    return !t.k || t.alpha == 0 || (t.n <= 64 && t.k <= 128 && !(unitProduct && t.n > 32 && t.k >= 32));
}

bool UseOnchipPath(const Cherk3mShape& t)
{
    return UseOnchip(t) && (!t.netlibOrder || (t.conjugate && t.k == 8 && t.n >= 256));
}
} // namespace

aclblasStatus_t RunCherkProduct(
    const char* opName, aclblasHandle_t h, const void* a, aclblasComplex* c, Cherk3mShape t)
{
    const uint32_t vectors = GetAivCoreCount();
    if (!vectors) {
        OP_LOGE(opName, "GetAivCoreCount returned zero");
        return ACLBLAS_STATUS_INTERNAL_ERROR;
    }
    const uint64_t output = uint64_t(t.n) * t.n;
    const uint32_t outBlocks = Blocks(output, vectors);
    const bool unitProduct = !t.int8 && !t.conjugate && t.alpha == 1 && t.beta == 0;
    if (unitProduct && t.n <= 32 && t.k >= 8 && t.k <= 128) {
        Cherk3mSmallUnit(a, c, t, Blocks(output * 32, vectors), h->stream);
        return ACLBLAS_STATUS_SUCCESS;
    }
    if (UseDirectSmall(t, unitProduct)) {
        Cherk3mUpdate(a, c, nullptr, t, outBlocks, h->stream);
        return ACLBLAS_STATUS_SUCCESS;
    }
    const uint32_t cubes = GetAicCoreCount();
    if (!cubes) {
        OP_LOGE(opName, "GetAicCoreCount returned zero");
        return ACLBLAS_STATUS_INTERNAL_ERROR;
    }
    // For shallow reductions the three output planes would cost more bandwidth than
    // the input. The mixed Cube/Vector kernel combines each tile in UB before store.
    if (UseOnchipPath(t)) {
        return RunOnchip(opName, h, a, c, t, vectors, cubes);
    }
    return RunPartitioned(opName, h, a, c, t, vectors, cubes, outBlocks);
}
namespace {
// The destination is an ordinary host float. Synchronize the producing stream
// before a synchronous D2H copy so no asynchronous DMA targets stack memory.
aclblasStatus_t ReadScalar(const float* ptr, aclrtStream stream, float& value)
{
    bool device = false;
    const auto status = CheckPtrLocation(ptr, &device);
    if (status != ACLBLAS_STATUS_SUCCESS) {
        return status;
    }
    if (!device) {
        value = *ptr;
        return ACLBLAS_STATUS_SUCCESS;
    }
    if (aclrtSynchronizeStream(stream) != ACL_SUCCESS ||
        aclrtMemcpy(&value, sizeof(value), ptr, sizeof(value), ACL_MEMCPY_DEVICE_TO_HOST) != ACL_SUCCESS) {
        return ACLBLAS_STATUS_INTERNAL_ERROR;
    }
    return ACLBLAS_STATUS_SUCCESS;
}

aclblasStatus_t ValidateShape(
    const char* opName, aclblasFillMode_t uplo, aclblasOperation_t trans, int n, int k, int rows, int lda, int ldc,
    aclDataType Atype, aclDataType Ctype, const float* alpha, const float* beta)
{
    if ((uplo != ACLBLAS_UPPER && uplo != ACLBLAS_LOWER) || (trans != ACLBLAS_OP_N && trans != ACLBLAS_OP_C)) {
        OP_LOGE(opName, "invalid uplo=%d or trans=%d", uplo, trans);
        return ACLBLAS_STATUS_INVALID_ENUM;
    }
    if (n < 0 || k < 0 || lda < std::max(1, rows) || ldc < std::max(1, n)) {
        OP_LOGE(opName, "invalid dimensions: n=%d, k=%d, lda=%d, ldc=%d", n, k, lda, ldc);
        return ACLBLAS_STATUS_INVALID_VALUE;
    }
    if (!alpha || !beta) {
        OP_LOGE(opName, "alpha or beta is null");
        return ACLBLAS_STATUS_INVALID_VALUE;
    }
    if ((Atype != ACL_COMPLEX64 && Atype != ACL_INT8) || Ctype != ACL_COMPLEX64) {
        OP_LOGE(opName, "unsupported Atype=%d or Ctype=%d", Atype, Ctype);
        return ACLBLAS_STATUS_NOT_SUPPORTED;
    }
    return ACLBLAS_STATUS_SUCCESS;
}
} // namespace

aclblasStatus_t DispatchCherk(
    CherkProduct product, const char* opName, aclblasHandle_t handle, aclblasFillMode_t uplo, aclblasOperation_t trans,
    int n, int k, const float* alpha, const void* A, aclDataType Atype, int lda, const float* beta, aclblasComplex* C,
    aclDataType Ctype, int ldc)
{
    if (!handle) {
        OP_LOGE(opName, "handle is null");
        return ACLBLAS_STATUS_HANDLE_IS_NULLPTR;
    }
    const int rows = trans == ACLBLAS_OP_N ? n : k;
    auto status = ValidateShape(opName, uplo, trans, n, k, rows, lda, ldc, Atype, Ctype, alpha, beta);
    if (status != ACLBLAS_STATUS_SUCCESS) {
        return status;
    }
    if (n == 0) {
        return ACLBLAS_STATUS_SUCCESS;
    }
    if (!C) {
        OP_LOGE(opName, "C is null for nonempty output");
        return ACLBLAS_STATUS_INVALID_VALUE;
    }
    Cherk3mShape t{uint32_t(n), uint32_t(k), uint32_t(lda),         uint32_t(ldc),         uint32_t(rows),
                   0,           1,           trans == ACLBLAS_OP_C, uplo == ACLBLAS_UPPER, Atype == ACL_INT8};
    status = ReadScalar(alpha, handle->stream, t.alpha);
    if (status != ACLBLAS_STATUS_SUCCESS) {
        OP_LOGE(opName, "failed to read alpha, status=%d", status);
        return status;
    }
    status = ReadScalar(beta, handle->stream, t.beta);
    if (status != ACLBLAS_STATUS_SUCCESS) {
        OP_LOGE(opName, "failed to read beta, status=%d", status);
        return status;
    }
    if (t.k && t.alpha != 0 && !A) {
        OP_LOGE(opName, "A is null for a nonzero product");
        return ACLBLAS_STATUS_INVALID_VALUE;
    }
    if ((!k || t.alpha == 0) && t.beta == 1) {
        return ACLBLAS_STATUS_SUCCESS;
    }
    return product(opName, handle, A, C, t);
}

extern "C" aclblasStatus_t aclblasCherk3mEx(
    aclblasHandle_t handle, aclblasFillMode_t uplo, aclblasOperation_t trans, int n, int k, const float* alpha,
    const void* A, aclDataType Atype, int lda, const float* beta, aclblasComplex* C, aclDataType Ctype, int ldc)
{
    return DispatchCherk(
        RunCherkProduct, "aclblasCherk3mEx", handle, uplo, trans, n, k, alpha, A, Atype, lda, beta, C, Ctype, ldc);
}
