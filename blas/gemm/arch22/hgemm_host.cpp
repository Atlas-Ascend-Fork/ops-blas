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
#include "log/log.h"
#include "cann_ops_blas.h"
#include "common/helper/aclblas_handle_internal.h"
#include "common/helper/dtype_cast.h"
#include "common/helper/host_utils.h"
#include "hgemm_kernel.h"

namespace {
constexpr const char* OP_TAG = "aclblasHgemm";

aclblasStatus_t LaunchStatus(const char* stage)
{
    const aclError error = aclrtGetLastError(ACL_RT_THREAD_LEVEL);
    if (error != ACL_SUCCESS) {
        OP_LOGE(OP_TAG, "%s launch failed, aclrtGetLastError=%d", stage, static_cast<int>(error));
        return ACLBLAS_STATUS_EXECUTION_FAILED;
    }
    return ACLBLAS_STATUS_SUCCESS;
}

aclblasStatus_t GetHgemmWorkspace(aclblasHandle_t h, size_t bytes, uint8_t*& workspace, bool forPadding)
{
    auto status = EnsureDefaultWorkspace(h, bytes);
    if (status == ACLBLAS_STATUS_SUCCESS) {
        workspace = static_cast<uint8_t*>(GetEffectiveWorkspace(h));
        if (workspace != nullptr)
            return ACLBLAS_STATUS_SUCCESS;
        status = ACLBLAS_STATUS_ALLOC_FAILED;
    }
    if (forPadding && status == ACLBLAS_STATUS_ALLOC_FAILED) {
        OP_LOGW(OP_TAG, "padded workspace of %zu bytes unavailable, retrying without padding", bytes);
    } else if (status == ACLBLAS_STATUS_EXECUTION_FAILED) {
        const aclError error = aclrtGetLastError(ACL_RT_THREAD_LEVEL);
        OP_LOGE(
            OP_TAG, "workspace preparation failed for %zu bytes, aclrtGetLastError=%d", bytes, static_cast<int>(error));
    } else {
        OP_LOGE(OP_TAG, "workspace preparation failed for %zu bytes, status=%d", bytes, static_cast<int>(status));
    }
    return status;
}

bool ValidOp(aclblasOperation_t op) { return op == ACLBLAS_OP_N || op == ACLBLAS_OP_T || op == ACLBLAS_OP_C; }

uint32_t VectorBlocks(uint32_t rows, uint32_t cols, uint32_t cores)
{
    const uint64_t tasks = CeilDiv<uint64_t>(rows, HGEMM_VECTOR_TILE) * cols;
    return static_cast<uint32_t>(std::min<uint64_t>(tasks, cores));
}

// Pad each operand once when unaligned transfers repeat across many Cube
// tiles. The last copy writes just the logical rows of each output column.
aclblasStatus_t RunPadded(
    aclblasHandle_t h, HgemmLayout t, uint8_t* a, uint8_t* b, uint8_t* c, uint32_t cubes, uint32_t vectors)
{
    const uint32_t m = CeilAlign(t.m, 16);
    const uint32_t n = CeilAlign(t.n, 16);
    const uint32_t k = CeilAlign(t.k, 16);
    const size_t bytesA = size_t(m) * k * sizeof(aclblasHalf);
    const size_t bytesB = size_t(n) * k * sizeof(aclblasHalf);
    const size_t bytesC = size_t(m) * n * sizeof(aclblasHalf);
    uint8_t* packedA = nullptr;
    const auto status = GetHgemmWorkspace(h, bytesA + bytesB + bytesC, packedA, true);
    if (status != ACLBLAS_STATUS_SUCCESS)
        return status;
    auto* packedB = packedA + bytesA;
    auto* packedC = packedB + bytesB;
    HgemmLayout cube = t;
    cube.lda = t.transA ? k : m;
    cube.ldb = t.transB ? n : k;
    cube.ldc = m;
    cube.k = k;
    (void)aclrtGetLastError(ACL_RT_THREAD_LEVEL);
    HgemmCopy(
        vectors, h->stream, a, packedA,
        {uint32_t(t.transA ? t.k : t.m), uint32_t(t.transA ? t.m : t.k), uint32_t(t.lda), uint32_t(cube.lda),
         t.transA ? m : k, true});
    if (LaunchStatus("pack A") != ACLBLAS_STATUS_SUCCESS)
        return ACLBLAS_STATUS_EXECUTION_FAILED;
    HgemmCopy(
        vectors, h->stream, b, packedB,
        {uint32_t(t.transB ? t.n : t.k), uint32_t(t.transB ? t.k : t.n), uint32_t(t.ldb), uint32_t(cube.ldb),
         t.transB ? k : n, true});
    if (LaunchStatus("pack B") != ACLBLAS_STATUS_SUCCESS)
        return ACLBLAS_STATUS_EXECUTION_FAILED;
    HgemmCube(cubes, h->stream, packedA, packedB, packedC, cube, true);
    if (LaunchStatus("padded Cube product") != ACLBLAS_STATUS_SUCCESS)
        return ACLBLAS_STATUS_EXECUTION_FAILED;
    HgemmCopy(vectors, h->stream, packedC, c, {uint32_t(t.m), uint32_t(t.n), m, uint32_t(t.ldc), uint32_t(t.n), false});
    return LaunchStatus("unpack C");
}

bool NeedsVectorProduct(const HgemmLayout& t)
{
    // ND2NZ strides are 16-bit. For smaller problems a vector dot product
    // also avoids a separate scaling and conversion launch.
    constexpr int MAX_CUBE_STRIDE = 65520;
    // At this scale a unit roundoff in FP32 becomes a unit roundoff in FP16.
    // Use compensated dot products before scaling to retain cancelling terms.
    constexpr float ROUNDING_RATIO = 8192.0f; // 2^(23 - 10)
    return t.alpha >= ROUNDING_RATIO || t.alpha <= -ROUNDING_RATIO || t.lda > MAX_CUBE_STRIDE ||
           t.ldb > MAX_CUBE_STRIDE || t.m > MAX_CUBE_STRIDE || t.n > MAX_CUBE_STRIDE ||
           t.k > static_cast<int>(HGEMM_MAX_CUBE_K) || (t.m <= 8 && t.n <= 8 && t.k <= 16);
}

bool ShouldPadCubeInputs(const HgemmLayout& t)
{
    const bool unalignedInputs = std::min(t.m, t.n) >= 1024 && t.lda % 16 && t.ldb % 16;
    return t.alpha == 1.0f && t.beta == 0.0f && (t.k < int(HGEMM_CUBE_TILE) || unalignedInputs) && t.k % 16 &&
           std::min(t.m, t.n) >= 4 * int(HGEMM_CUBE_TILE) && std::max(t.m, t.n) <= int(HGEMM_COPY_ELEMENTS);
}

aclblasStatus_t RunCubeProduct(
    aclblasHandle_t h, HgemmLayout t, uint8_t* a, uint8_t* b, uint8_t* c, uint32_t cubes, uint32_t vectors)
{
    // Parallelize a long reduction when the output only occupies one Cube tile.
    if (t.m <= int(HGEMM_CUBE_TILE) && t.n <= int(HGEMM_CUBE_TILE) && t.k >= 4 * int(HGEMM_K_PANEL))
        t.parts = CeilDiv(t.k, HGEMM_K_PANEL);
    HgemmLayout cube = t;
    const bool direct = t.parts == 1 && t.alpha == 1.0f && t.beta == 0.0f;
    cube.ldc = direct ? t.ldc : CeilAlign(t.m, 16);
    uint8_t* product = c;
    if (!direct) {
        const size_t bytes = static_cast<size_t>(cube.ldc) * cube.n * cube.parts * sizeof(float);
        const auto status = GetHgemmWorkspace(h, bytes, product, false);
        if (status != ACLBLAS_STATUS_SUCCESS)
            return status;
    }
    // A shallow reduction spends more time writing the result. Widen the
    // contiguous store when at least half the Cube cores still have work.
    if (direct && cube.k <= int(HGEMM_CUBE_TILE) && cube.k % 16 == 0 &&
        std::min(cube.m, cube.n) >= int(HGEMM_WIDE_TILE) &&
        CeilDiv(cube.m, HGEMM_WIDE_TILE) * CeilDiv(cube.n, HGEMM_WIDE_TILE) >= CeilDiv(cubes, 2U))
        cube.cubeTile = HGEMM_WIDE_TILE;
    const uint32_t tiles = CeilDiv(cube.m, cube.cubeTile) * CeilDiv(cube.n, cube.cubeTile);
    (void)aclrtGetLastError(ACL_RT_THREAD_LEVEL);
    HgemmCube(std::min(tiles * cube.parts, cubes), h->stream, a, b, product, cube, direct);
    const auto cubeStatus = LaunchStatus("Cube product");
    if (direct || cubeStatus != ACLBLAS_STATUS_SUCCESS)
        return cubeStatus;
    HgemmFinish(VectorBlocks(t.m, t.n, vectors), h->stream, product, c, t, cube.ldc);
    return LaunchStatus("product epilogue");
}

aclblasStatus_t RunProduct(aclblasHandle_t h, HgemmLayout t, uint8_t* a, uint8_t* b, uint8_t* c)
{
    const uint32_t vectors = GetAivCoreCount();
    const uint32_t cubes = GetAicCoreCount();
    if (!vectors || !cubes) {
        OP_LOGE(OP_TAG, "invalid core counts: AIV=%u AIC=%u", vectors, cubes);
        return ACLBLAS_STATUS_INTERNAL_ERROR;
    }
    if (NeedsVectorProduct(t)) {
        (void)aclrtGetLastError(ACL_RT_THREAD_LEVEL);
        HgemmDirect(VectorBlocks(t.m, t.n, vectors), h->stream, a, b, c, t);
        return LaunchStatus("vector product");
    }
    if (ShouldPadCubeInputs(t)) {
        const auto status = RunPadded(h, t, a, b, c, cubes, vectors);
        if (status != ACLBLAS_STATUS_ALLOC_FAILED)
            return status;
    }
    return RunCubeProduct(h, t, a, b, c, cubes, vectors);
}
bool ValidDimensions(bool ta, bool tb, int m, int n, int k, int lda, int ldb, int ldc)
{
    return m >= 0 && n >= 0 && k >= 0 && lda >= std::max(1, ta ? k : m) && ldb >= std::max(1, tb ? n : k) &&
           ldc >= std::max(1, m);
}

aclblasStatus_t ScaleOutput(aclblasHandle_t handle, HgemmLayout t, uint8_t* out)
{
    if (t.beta == 1.0f)
        return ACLBLAS_STATUS_SUCCESS;
    const uint32_t cores = GetAivCoreCount();
    if (!cores) {
        OP_LOGE(OP_TAG, "GetAivCoreCount returned zero for scaling C");
        return ACLBLAS_STATUS_INTERNAL_ERROR;
    }
    (void)aclrtGetLastError(ACL_RT_THREAD_LEVEL);
    HgemmFinish(VectorBlocks(t.m, t.n, cores), handle->stream, nullptr, out, t, 0);
    return LaunchStatus("scale C");
}
} // namespace

extern "C" aclblasStatus_t aclblasHgemm(
    aclblasHandle_t handle, aclblasOperation_t transa, aclblasOperation_t transb, int m, int n, int k,
    const aclblasHalf* alpha, const aclblasHalf* a, int lda, const aclblasHalf* b, int ldb, const aclblasHalf* beta,
    aclblasHalf* c, int ldc)
{
    if (!handle) {
        OP_LOGE(OP_TAG, "handle is nullptr");
        return ACLBLAS_STATUS_HANDLE_IS_NULLPTR;
    }
    if (!ValidOp(transa) || !ValidOp(transb)) {
        OP_LOGE(OP_TAG, "invalid operation: transa=%d transb=%d", static_cast<int>(transa), static_cast<int>(transb));
        return ACLBLAS_STATUS_INVALID_ENUM;
    }
    const bool ta = transa != ACLBLAS_OP_N;
    const bool tb = transb != ACLBLAS_OP_N;
    if (!ValidDimensions(ta, tb, m, n, k, lda, ldb, ldc)) {
        OP_LOGE(OP_TAG, "invalid dimensions: m=%d n=%d k=%d lda=%d ldb=%d ldc=%d", m, n, k, lda, ldb, ldc);
        return ACLBLAS_STATUS_INVALID_VALUE;
    }
    if (!alpha || !beta) {
        OP_LOGE(OP_TAG, "missing scalar: alphaNull=%d betaNull=%d", alpha == nullptr, beta == nullptr);
        return ACLBLAS_STATUS_INVALID_VALUE;
    }
    if (!m || !n)
        return ACLBLAS_STATUS_SUCCESS;
    // C 非空与标量值无关，提前校验，避免明显非法调用付出 Device 标量 D2H + 流同步代价
    if (!c) {
        OP_LOGE(OP_TAG, "c is nullptr");
        return ACLBLAS_STATUS_INVALID_VALUE;
    }
    aclblasHalf alphaValue{};
    aclblasHalf betaValue{};
    // issue #1799: alpha/beta 支持 Host/Device 两种位置，解析出 host 副本再使用
    const aclblasStatus_t scalarRet =
        ReadScalarsFromHostOrDevice(alpha, beta, handle->stream, alphaValue, betaValue, OP_TAG);
    if (scalarRet != ACLBLAS_STATUS_SUCCESS) {
        return scalarRet;
    }
    const HgemmLayout t{
        m, n, k, lda, ldb, ldc, ta, tb, blas_common::HalfToFloat(alphaValue), blas_common::HalfToFloat(betaValue)};
    const bool multiply = k && t.alpha != 0.0f;
    if (multiply && (!a || !b)) {
        OP_LOGE(OP_TAG, "missing matrix: aNull=%d bNull=%d", a == nullptr, b == nullptr);
        return ACLBLAS_STATUS_INVALID_VALUE;
    }
    auto* out = reinterpret_cast<uint8_t*>(c);
    if (!multiply)
        return ScaleOutput(handle, t, out);
    return RunProduct(
        handle, t, reinterpret_cast<uint8_t*>(const_cast<aclblasHalf*>(a)),
        reinterpret_cast<uint8_t*>(const_cast<aclblasHalf*>(b)), out);
}
