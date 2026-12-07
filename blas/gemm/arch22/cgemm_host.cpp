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

#include "log/log.h"
#include "cann_ops_blas.h"
#include "common/helper/aclblas_handle_internal.h"
#include "common/helper/complex_blas3_host_utils.h"
#include "common/helper/host_utils.h"
#include "cgemm_kernel.h"
#include "cgemm_tiling_data.h"

namespace {
constexpr const char* OP_TAG = "aclblasCgemm";

// Packed planes are row-aligned to 64B so every row start is a whole burst.
constexpr uint32_t CGEMM_PLANE_ALIGN = 16U;
inline uint64_t AlignPlane(uint64_t elements)
{
    return (elements + CGEMM_PLANE_ALIGN - 1U) / CGEMM_PLANE_ALIGN * CGEMM_PLANE_ALIGN;
}

inline bool IsComplexZero(const aclblasComplex& v) { return v.real == 0.0F && v.imag == 0.0F; }

inline bool IsComplexOne(const aclblasComplex& v) { return v.real == 1.0F && v.imag == 0.0F; }

inline aclblasStatus_t LaunchStatus()
{
    return aclrtGetLastError(ACL_RT_THREAD_LEVEL) == ACL_SUCCESS ? ACLBLAS_STATUS_SUCCESS :
                                                                   ACLBLAS_STATUS_EXECUTION_FAILED;
}

// Physical (stored) shape of an operand plus the row stride of its packed plane.
// op(X) is logicalRows x logicalCols; a transposed flag stores it as the
// transpose, so rows and cols swap.
struct CgemmPlaneShape {
    uint32_t rows;
    uint32_t cols;
    uint32_t packedLd;
};

inline CgemmPlaneShape ResolvePlane(bool transposed, uint32_t logicalRows, uint32_t logicalCols)
{
    CgemmPlaneShape p{};
    p.rows = transposed ? logicalCols : logicalRows;
    p.cols = transposed ? logicalRows : logicalCols;
    p.packedLd = static_cast<uint32_t>(AlignPlane(p.rows));
    return p;
}

inline uint64_t PlaneFloats(const CgemmPlaneShape& p) { return static_cast<uint64_t>(p.packedLd) * p.cols; }

// Trans-dependent leading dimensions. op(A) is m x k and op(B) is k x n, so the
// stored row count of each operand follows its own transpose flag.
static aclblasStatus_t ValidateCgemmLeadingDims(
    aclblasOperation_t transa, aclblasOperation_t transb, int m, int n, int k, int lda, int ldb, int ldc)
{
    const int ldaMin = (transa != ACLBLAS_OP_N) ? std::max(1, k) : std::max(1, m);
    if (lda < ldaMin) {
        OP_LOGE(OP_TAG, "lda=%d must be >= %d", lda, ldaMin);
        return ACLBLAS_STATUS_INVALID_VALUE;
    }
    const int ldbMin = (transb != ACLBLAS_OP_N) ? std::max(1, n) : std::max(1, k);
    if (ldb < ldbMin) {
        OP_LOGE(OP_TAG, "ldb=%d must be >= %d", ldb, ldbMin);
        return ACLBLAS_STATUS_INVALID_VALUE;
    }
    if (ldc < std::max(1, m)) {
        OP_LOGE(OP_TAG, "ldc=%d must be >= %d", ldc, std::max(1, m));
        return ACLBLAS_STATUS_INVALID_VALUE;
    }
    return ACLBLAS_STATUS_SUCCESS;
}

static aclblasStatus_t ValidateCgemmParams(
    aclblasHandle_t handle, aclblasOperation_t transa, aclblasOperation_t transb, int m, int n, int k,
    const aclblasComplex* alpha, int lda, int ldb, const aclblasComplex* beta, int ldc)
{
    if (handle == nullptr) {
        OP_LOGE(OP_TAG, "handle is nullptr");
        return ACLBLAS_STATUS_HANDLE_IS_NULLPTR;
    }
    if (transa != ACLBLAS_OP_N && transa != ACLBLAS_OP_T && transa != ACLBLAS_OP_C) {
        OP_LOGE(OP_TAG, "invalid transa=%d", static_cast<int>(transa));
        return ACLBLAS_STATUS_INVALID_ENUM;
    }
    if (transb != ACLBLAS_OP_N && transb != ACLBLAS_OP_T && transb != ACLBLAS_OP_C) {
        OP_LOGE(OP_TAG, "invalid transb=%d", static_cast<int>(transb));
        return ACLBLAS_STATUS_INVALID_ENUM;
    }
    if (m < 0 || n < 0 || k < 0) {
        OP_LOGE(OP_TAG, "m, n, k must be non-negative: m=%d n=%d k=%d", m, n, k);
        return ACLBLAS_STATUS_INVALID_VALUE;
    }
    const aclblasStatus_t ldRet = ValidateCgemmLeadingDims(transa, transb, m, n, k, lda, ldb, ldc);
    if (ldRet != ACLBLAS_STATUS_SUCCESS) {
        return ldRet;
    }
    if (alpha == nullptr) {
        OP_LOGE(OP_TAG, "alpha must not be nullptr");
        return ACLBLAS_STATUS_INVALID_VALUE;
    }
    if (beta == nullptr) {
        OP_LOGE(OP_TAG, "beta must not be nullptr");
        return ACLBLAS_STATUS_INVALID_VALUE;
    }
    return ACLBLAS_STATUS_SUCCESS;
}

// Each packed input consists of two aligned real planes. All four product
// planes share a padded leading dimension independent of the public ldc.
struct CgemmWorkspace {
    uint8_t* a;
    uint8_t* b;
    uint8_t* products;
};

aclblasStatus_t AllocateWorkspace(_aclblas_handle* h, const CgemmProductTiling& t, CgemmWorkspace& ws)
{
    uint64_t inputs = 0;
    uint64_t outputs = 0;
    uint64_t floats = 0;
    if (!CBlas3TryAddU64(t.planeA, t.planeB, &inputs) || !CBlas3TryMulU64(inputs, 2, &inputs) ||
        !CBlas3TryMulU64(t.planeC, CGEMM_PRODUCTS * t.parts, &outputs) || !CBlas3TryAddU64(inputs, outputs, &floats) ||
        floats > std::numeric_limits<size_t>::max() / sizeof(float)) {
        return ACLBLAS_STATUS_ALLOC_FAILED;
    }
    const auto status = EnsureDefaultWorkspace(h, static_cast<size_t>(floats) * sizeof(float));
    if (status != ACLBLAS_STATUS_SUCCESS) {
        return status;
    }
    ws.a = static_cast<uint8_t*>(GetEffectiveWorkspace(h));
    if (ws.a == nullptr) {
        return ACLBLAS_STATUS_ALLOC_FAILED;
    }
    ws.b = ws.a + 2 * t.planeA * sizeof(float);
    ws.products = ws.b + 2 * t.planeB * sizeof(float);
    return ACLBLAS_STATUS_SUCCESS;
}

CBlas3SplitTilingData SplitLayout(uint32_t ld, bool conjugate, const CgemmPlaneShape& shape)
{
    CBlas3SplitTilingData t{};
    t.rows = shape.rows;
    t.cols = shape.cols;
    t.lda = ld;
    t.packedLd = shape.packedLd;
    t.negateImag = conjugate;
    return t;
}
struct CgemmOperands {
    aclblasHandle_t handle;
    uint8_t* a;
    uint8_t* b;
    uint8_t* c;
    uint32_t aiv;
};

aclblasStatus_t ReadCgemmScalars(
    aclrtStream stream, const aclblasComplex* alpha, const aclblasComplex* beta, aclblasComplex& alphaValue,
    aclblasComplex& betaValue)
{
    const auto status = ReadScalarFromHostOrDevice(alpha, stream, alphaValue);
    if (status != ACLBLAS_STATUS_SUCCESS) {
        return status;
    }
    return ReadScalarFromHostOrDevice(beta, stream, betaValue);
}

bool UseDirect(const CgemmDirectTiling& t)
{
    // Strong scaling can amplify cancellation. Tiny matrices also fit one vector launch.
    const bool strongScale = std::max({t.ar, -t.ar, t.ai, -t.ai}) > 32.0F;
    return strongScale || (t.k != 0 && static_cast<uint64_t>(t.m) * t.n <= 4096U / t.k);
}

bool IsInterleavedAligned(const CgemmDirectTiling& t)
{
    return t.m % 4 == 0 && t.k % 4 == 0 && t.ldb % 4 == 0 && t.ldc % 4 == 0;
}

bool CanPackInterleaved(const CgemmDirectTiling& t)
{
    const bool overwrite = !t.transA && t.br == 0 && t.bi == 0;
    const bool stridesFit = t.ldb <= 0x1fffffff && t.ldc <= 0x1fffffff;
    return overwrite && stridesFit && t.k <= 128 && std::max(t.m, t.n) >= 512;
}

bool UseInterleaved(const CgemmDirectTiling& t, bool packed)
{
    const bool unitScalars = t.ar == 1 && t.ai == 0 && t.bi == 0 && (t.br == 0 || t.br == 1);
    const bool stridesFit = t.lda <= 0x1fffffff && t.ldb <= 0x3fffffff && t.ldc <= 0x3fffffff;
    const bool cubeFits = t.k <= CGEMM_MAX_CUBE_K / 2 && t.m <= 8192 && t.n <= 8192;
    const bool shortAxis = t.m <= 512 || t.n <= 512 || t.k <= 128;
    const bool enoughColumns = packed || t.n >= 128 || (t.m <= 4 * t.n && t.k <= 4 * t.n);
    return !t.transB && unitScalars && stridesFit && cubeFits && shortAxis && enoughColumns;
}

aclblasStatus_t RunInterleaved(const CgemmOperands& op, const CgemmDirectTiling& t, bool pack)
{
    const uint32_t rowStride = (t.m + 3) / 4 * 4;
    const uint32_t depthStride = (t.k + 3) / 4 * 4;
    const uint64_t additional = pack ? 2ULL * t.n * (rowStride + depthStride) : 0;
    const uint64_t bytes = (4ULL * rowStride * t.k + additional) * sizeof(float);
    const uint32_t aic = GetAicCoreCount();
    if (!aic) {
        return ACLBLAS_STATUS_INTERNAL_ERROR;
    }
    auto status = EnsureDefaultWorkspace(op.handle, bytes);
    if (status != ACLBLAS_STATUS_SUCCESS) {
        return status;
    }
    auto* packed = static_cast<uint8_t*>(GetEffectiveWorkspace(op.handle));
    auto* packedB = pack ? packed + 4ULL * rowStride * t.k * sizeof(float) : nullptr;
    auto* packedC = pack ? packedB + 2ULL * depthStride * t.n * sizeof(float) : op.c;
    (void)aclrtGetLastError(ACL_RT_THREAD_LEVEL);
    cgemm_expand_do(op.aiv, op.handle->stream, op.a, packed, op.b, packedB, t);
    status = LaunchStatus();
    if (status != ACLBLAS_STATUS_SUCCESS) {
        return status;
    }
    auto cube = t;
    if (pack) {
        cube.m = rowStride;
        cube.ldb = depthStride;
        cube.ldc = rowStride;
    }
    cgemm_interleaved_do(aic, op.handle->stream, packed, pack ? packedB : op.b, packedC, cube);
    status = LaunchStatus();
    if (status != ACLBLAS_STATUS_SUCCESS || !pack) {
        return status;
    }
    cgemm_unpack_do(op.aiv, op.handle->stream, packedC, op.c, t);
    return LaunchStatus();
}

CgemmProductTiling ProductLayout(
    const CgemmDirectTiling& d, const CgemmPlaneShape& pa, const CgemmPlaneShape& pb, uint32_t aic)
{
    CgemmProductTiling t{};
    const bool nn = !d.transA && !d.transB;
    // Padding spatial dimensions gives the Cube complete ND tiles.
    const bool padSpatial = nn && std::min(d.m, d.n) <= 128;
    t.m = padSpatial ? static_cast<uint32_t>(AlignPlane(d.m)) : d.m;
    t.n = padSpatial ? static_cast<uint32_t>(AlignPlane(d.n)) : d.n;
    t.ldA = pa.packedLd;
    t.ldB = pb.packedLd;
    t.ldC = static_cast<uint32_t>(AlignPlane(d.m));
    t.planeA = PlaneFloats(pa);
    t.planeB = PlaneFloats(pb) + static_cast<uint64_t>(pb.packedLd) * (t.n - d.n);
    t.planeC = static_cast<uint64_t>(t.ldC) * t.n;
    // Spread a long reduction across Cubes for narrow outputs.
    const bool narrow = d.m <= 64 && d.n <= 64;
    const bool splitDepth = nn && narrow && d.k >= 1024 && d.k <= CGEMM_MAX_CUBE_K;
    t.parts = splitDepth ? std::min(8U, std::max(1U, aic / CGEMM_PRODUCTS)) : 1;
    t.spatialTile = d.k >= 512 && static_cast<uint64_t>(d.m) * d.n <= 16384 ? 32 : CBLAS3_TILE_M;
    if (t.parts > 1) {
        t.spatialTile = 64;
    }
    return t;
}

aclblasStatus_t RunProducts(
    const CgemmOperands& op, const CgemmDirectTiling& d, CgemmProductTiling& t, CgemmWorkspace& ws)
{
    const auto aic = GetAicCoreCount();
    if (!aic) {
        return ACLBLAS_STATUS_INTERNAL_ERROR;
    }
    const auto pa = ResolvePlane(d.transA, d.m, d.k);
    const auto pb = ResolvePlane(d.transB, d.k, d.n);
    t = ProductLayout(d, pa, pb, aic);
    auto status = AllocateWorkspace(op.handle, t, ws);
    if (status != ACLBLAS_STATUS_SUCCESS) {
        return status;
    }
    CgemmSplitPair split{SplitLayout(d.lda, d.conjA, pa), SplitLayout(d.ldb, d.conjB, pb), t.n - d.n};
    (void)aclrtGetLastError(ACL_RT_THREAD_LEVEL);
    cgemm_split_kernel_do(op.aiv, op.handle->stream, op.a, op.b, ws.a, ws.b, split);
    status = LaunchStatus();
    if (status != ACLBLAS_STATUS_SUCCESS) {
        return status;
    }
    const uint64_t tilesM = (t.m + t.spatialTile - 1) / t.spatialTile;
    const uint64_t tilesN = (t.n + t.spatialTile - 1) / t.spatialTile;
    const auto blocks = static_cast<uint32_t>(std::min<uint64_t>(aic, CGEMM_PRODUCTS * t.parts * tilesM * tilesN));
    while (t.kBase < d.k) {
        t.kCount = std::min(CGEMM_MAX_CUBE_K, d.k - t.kBase);
        cgemm_products_do(blocks, op.handle->stream, ws.a, ws.b, ws.products, d.transA, d.transB, t);
        status = LaunchStatus();
        if (status != ACLBLAS_STATUS_SUCCESS) {
            return status;
        }
        t.kBase += t.kCount;
    }
    return ACLBLAS_STATUS_SUCCESS;
}

aclblasStatus_t RunCgemm(const CgemmOperands& op, const CgemmDirectTiling& t, bool multiply)
{
    if (multiply && UseDirect(t)) {
        (void)aclrtGetLastError(ACL_RT_THREAD_LEVEL);
        const uint32_t groups = std::min((t.m + 3U) / 4U, std::max(1U, op.aiv / t.n));
        cgemm_direct_do(std::min(op.aiv, groups * t.n), op.handle->stream, op.a, op.b, op.c, t);
        return LaunchStatus();
    }
    CgemmWorkspace ws{};
    CgemmProductTiling product{};
    if (multiply) {
        const bool aligned = IsInterleavedAligned(t);
        const bool pack = !aligned && CanPackInterleaved(t);
        if ((aligned || pack) && UseInterleaved(t, pack)) {
            return RunInterleaved(op, t, pack);
        }
        const auto status = RunProducts(op, t, product, ws);
        if (status != ACLBLAS_STATUS_SUCCESS) {
            return status;
        }
    }
    const CgemmCombineTilingData out{
        t.m,  t.n,  t.ldc, product.ldC, product.n, product.parts, static_cast<uint32_t>(multiply),
        t.ar, t.ai, t.br,  t.bi};
    (void)aclrtGetLastError(ACL_RT_THREAD_LEVEL);
    cgemm_combine_kernel_do(op.aiv, op.handle->stream, multiply ? ws.products : op.c, op.c, out);
    return LaunchStatus();
}
} // namespace

extern "C" aclblasStatus_t aclblasCgemm(
    aclblasHandle_t handle, aclblasOperation_t transa, aclblasOperation_t transb, int m, int n, int k,
    const aclblasComplex* alpha, const aclblasComplex* A, int lda, const aclblasComplex* B, int ldb,
    const aclblasComplex* beta, aclblasComplex* C, int ldc)
{
    auto status = ValidateCgemmParams(handle, transa, transb, m, n, k, alpha, lda, ldb, beta, ldc);
    if (status != ACLBLAS_STATUS_SUCCESS || m == 0 || n == 0) {
        return status;
    }
    aclblasComplex alphaValue{};
    aclblasComplex betaValue{};
    status = ReadCgemmScalars(handle->stream, alpha, beta, alphaValue, betaValue);
    if (status != ACLBLAS_STATUS_SUCCESS) {
        return status;
    }
    const bool multiply = k != 0 && !IsComplexZero(alphaValue);
    if (C == nullptr || (multiply && (A == nullptr || B == nullptr))) {
        return ACLBLAS_STATUS_INVALID_VALUE;
    }
    if (!multiply && IsComplexOne(betaValue)) {
        return ACLBLAS_STATUS_SUCCESS;
    }
    const uint32_t aiv = GetAivCoreCount();
    if (!aiv) {
        return ACLBLAS_STATUS_INTERNAL_ERROR;
    }
    const CgemmDirectTiling layout{
        static_cast<uint32_t>(m),
        static_cast<uint32_t>(n),
        static_cast<uint32_t>(k),
        static_cast<uint32_t>(lda),
        static_cast<uint32_t>(ldb),
        static_cast<uint32_t>(ldc),
        transa != ACLBLAS_OP_N,
        transb != ACLBLAS_OP_N,
        transa == ACLBLAS_OP_C,
        transb == ACLBLAS_OP_C,
        alphaValue.real,
        alphaValue.imag,
        betaValue.real,
        betaValue.imag};
    const CgemmOperands operands{
        handle, reinterpret_cast<uint8_t*>(const_cast<aclblasComplex*>(A)),
        reinterpret_cast<uint8_t*>(const_cast<aclblasComplex*>(B)), reinterpret_cast<uint8_t*>(C), aiv};
    return RunCgemm(operands, layout, multiply);
}
