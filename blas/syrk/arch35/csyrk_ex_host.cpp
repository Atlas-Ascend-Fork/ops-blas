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
 * \file csyrk_ex_host.cpp
 * \brief Host implementation of aclblasCsyrkEx for arch35 (Ascend 950PR).
 *
 *   C = alpha * op(A) * op(A)^T + beta * C  (symmetric, OP_C == OP_T, diag imag preserved)
 *   Supported (Atype, Ctype):
 *     - (ACL_COMPLEX64, ACL_COMPLEX64)
 *     - (ACL_INT8, ACL_COMPLEX64)  [interleaved (int8 real, int8 imag), 2 bytes/elem]
 *
 *   Dispatch:
 *     1. k == 0 or alpha == (0,0): quick return if beta == (1,0), else single SIMT beta-scale kernel.
 *     2. Small shapes ((n <= 64 && k <= 128) || (n <= 32 && k <= 256)): single SIMT direct kernel;
 *        medium fast-path (128 <= n <= 256 && k <= 128, complex64, alpha=(1,0), beta=(0,0)): fused on-chip 3M.
 *     3. General shapes: SIMT deinterleave -> 4M Cube GEMM (single-pass exact HF32 for int8;
 *        compensated HF32x3 for large complex64; native FP32 when triTiles < 4) -> Combine.
 */

#include <algorithm>
#include <cstdint>
#include "log/log.h"
#include "cann_ops_blas.h"
#include "csyrk_kernel.h"
#include "csyrk_ex_kernel.h"
#include "gemm/arch35/cgemm_kernel.h"
#include "gemm/arch35/gemm_host_common.h"
#include "common/helper/aclblas_handle_internal.h"
#include "common/helper/host_utils.h"
#include "common/helper/kernel_constant.h"
#include "ssyrk_tiling_data.h"

aclError CsyrkExOnchip(uint32_t, void*, uint8_t*, uint8_t*, uint8_t*, const CgemmOnchipTilingData&, bool);

namespace {

constexpr const char* OP_TAG = "aclblasCsyrkEx";
constexpr uint64_t GM_ALIGN = 32ULL;

bool MulU64(uint64_t a, uint64_t b, uint64_t& out)
{
    if (a != 0ULL && b > UINT64_MAX / a) {
        return false;
    }
    out = a * b;
    return true;
}

bool AddU64(uint64_t a, uint64_t b, uint64_t& out)
{
    if (a > UINT64_MAX - b) {
        return false;
    }
    out = a + b;
    return true;
}

aclblasStatus_t ValidateCsyrkExParams(
    aclblasHandle_t handle, aclblasFillMode_t uplo, aclblasOperation_t trans, int n, int k, const aclblasComplex* alpha,
    const void* A, aclDataType Atype, int lda, const aclblasComplex* beta, const aclblasComplex* C, aclDataType Ctype,
    int ldc)
{
    if (handle == nullptr) {
        OP_LOGE(OP_TAG, "handle is nullptr");
        return ACLBLAS_STATUS_HANDLE_IS_NULLPTR;
    }
    CHECK_RET(n >= 0, OP_LOGE(OP_TAG, "n must be >= 0, got %d", n); return ACLBLAS_STATUS_INVALID_VALUE);
    CHECK_RET(k >= 0, OP_LOGE(OP_TAG, "k must be >= 0, got %d", k); return ACLBLAS_STATUS_INVALID_VALUE);
    CHECK_RET(uplo == ACLBLAS_UPPER || uplo == ACLBLAS_LOWER,
              OP_LOGE(OP_TAG, "uplo must be UPPER or LOWER, got %d", static_cast<int>(uplo));
              return ACLBLAS_STATUS_INVALID_ENUM);
    CHECK_RET(trans == ACLBLAS_OP_N || trans == ACLBLAS_OP_T || trans == ACLBLAS_OP_C,
              OP_LOGE(OP_TAG, "trans must be OP_N/OP_T/OP_C, got %d", static_cast<int>(trans));
              return ACLBLAS_STATUS_INVALID_ENUM);
    const int minLda = std::max(1, (trans == ACLBLAS_OP_N) ? n : k);
    CHECK_RET(lda >= minLda, OP_LOGE(OP_TAG, "lda=%d < minLda=%d", lda, minLda); return ACLBLAS_STATUS_INVALID_VALUE);
    const int minLdc = std::max(1, n);
    CHECK_RET(ldc >= minLdc, OP_LOGE(OP_TAG, "ldc=%d < minLdc=%d", ldc, minLdc); return ACLBLAS_STATUS_INVALID_VALUE);
    CHECK_RET(alpha != nullptr, OP_LOGE(OP_TAG, "alpha is nullptr"); return ACLBLAS_STATUS_INVALID_VALUE);
    CHECK_RET(beta != nullptr, OP_LOGE(OP_TAG, "beta is nullptr"); return ACLBLAS_STATUS_INVALID_VALUE);
    CHECK_RET((Atype == ACL_COMPLEX64 || Atype == ACL_INT8) && Ctype == ACL_COMPLEX64,
              OP_LOGE(OP_TAG, "unsupported Atype=%d Ctype=%d", static_cast<int>(Atype), static_cast<int>(Ctype));
              return ACLBLAS_STATUS_NOT_SUPPORTED);
    if (n == 0) {
        return ACLBLAS_STATUS_SUCCESS;
    }
    CHECK_RET(C != nullptr, OP_LOGE(OP_TAG, "C is nullptr when n=%d", n); return ACLBLAS_STATUS_INVALID_VALUE);
    CHECK_RET(!(A == nullptr && k > 0), OP_LOGE(OP_TAG, "A is nullptr when n=%d k=%d", n, k);
              return ACLBLAS_STATUS_INVALID_VALUE);
    return ACLBLAS_STATUS_SUCCESS;
}

aclblasStatus_t ReadComplexScalars(
    const aclblasComplex* alpha, const aclblasComplex* beta, aclblasComplex& hAlpha, aclblasComplex& hBeta,
    aclrtStream stream)
{
    bool alphaIsDevice = false;
    bool betaIsDevice = false;
    aclblasStatus_t st = CheckPtrLocation(alpha, &alphaIsDevice);
    if (st != ACLBLAS_STATUS_SUCCESS) {
        return st;
    }
    st = CheckPtrLocation(beta, &betaIsDevice);
    if (st != ACLBLAS_STATUS_SUCCESS) {
        return st;
    }
    if (alphaIsDevice != betaIsDevice) {
        OP_LOGE(OP_TAG, "alpha and beta must be both host or both device pointers");
        return ACLBLAS_STATUS_INVALID_VALUE;
    }
    if (!alphaIsDevice) {
        hAlpha = *alpha;
        hBeta = *beta;
        return ACLBLAS_STATUS_SUCCESS;
    }
    aclError ret = aclrtMemcpyAsync(
        &hAlpha, sizeof(aclblasComplex), alpha, sizeof(aclblasComplex), ACL_MEMCPY_DEVICE_TO_HOST, stream);
    if (ret != ACL_SUCCESS) {
        return ACLBLAS_STATUS_INTERNAL_ERROR;
    }
    ret = aclrtMemcpyAsync(
        &hBeta, sizeof(aclblasComplex), beta, sizeof(aclblasComplex), ACL_MEMCPY_DEVICE_TO_HOST, stream);
    if (ret != ACL_SUCCESS) {
        return ACLBLAS_STATUS_INTERNAL_ERROR;
    }
    ret = aclrtSynchronizeStream(stream);
    if (ret != ACL_SUCCESS) {
        return ACLBLAS_STATUS_INTERNAL_ERROR;
    }
    return ACLBLAS_STATUS_SUCCESS;
}

CsyrkCubeTilingData BuildCubeTiling(
    uint32_t usedAicCoreNum, uint32_t n, uint32_t k, uint32_t arLdc, uint8_t isTransN, uint8_t triangleMode,
    uint8_t hf32)
{
    CsyrkCubeTilingData tiling{};
    tiling.n = n;
    tiling.k = k;
    tiling.arLdc = arLdc;
    tiling.tempLdc = n;
    tiling.usedCoreNum = usedAicCoreNum;
    tiling.isTransN = isTransN;
    tiling.triangleMode = triangleMode;
    tiling.hf32 = hf32;

    uint32_t coreDim = CeilDiv<uint32_t>(n, usedAicCoreNum);
    tiling.singleCoreM = std::max<uint32_t>(coreDim, SYRK_ARCH35_BASE_M);
    tiling.singleCoreN = std::max<uint32_t>(coreDim, SYRK_ARCH35_BASE_N);

    uint32_t tileM = std::min<uint32_t>(SYRK_ARCH35_DEFAULT_TILE_M, tiling.singleCoreM);
    uint32_t tileN = std::min<uint32_t>(SYRK_ARCH35_DEFAULT_TILE_N, tiling.singleCoreN);
    uint32_t tileKChunk = SYRK_ARCH35_DEFAULT_TILE_K_CHUNK;
    if (n < SYRK_ARCH35_DEFAULT_TILE_M) {
        tileM = std::min<uint32_t>(tiling.singleCoreM, CeilAlign<uint32_t>(n, SYRK_ARCH35_BASE_M));
    }
    if (n < SYRK_ARCH35_DEFAULT_TILE_N) {
        tileN = std::min<uint32_t>(tiling.singleCoreN, CeilAlign<uint32_t>(n, SYRK_ARCH35_BASE_N));
    }
    uint32_t alignedM = CeilAlign<uint32_t>(tileM, SYRK_ARCH35_BASE_M);
    uint32_t alignedN = CeilAlign<uint32_t>(tileN, SYRK_ARCH35_BASE_N);
    uint32_t l1Budget = SYRK_ARCH35_L1_SIZE_BYTES * SYRK_ARCH35_L1_USAGE_RATIO_NUM / SYRK_ARCH35_L1_USAGE_RATIO_DEN;
    uint32_t denom = SYRK_ARCH35_L1_BUF_NUM * SYRK_ARCH35_FP32_SIZE * (alignedM + alignedN);
    uint32_t maxAlignedK = (denom > 0U) ? (l1Budget / denom) : 0U;
    uint32_t maxKChunk =
        std::max<uint32_t>((maxAlignedK / SYRK_ARCH35_BASE_K) * SYRK_ARCH35_BASE_K, SYRK_ARCH35_BASE_K);
    tiling.tileM = tileM;
    tiling.tileN = tileN;
    tiling.tileKChunk = std::min<uint32_t>(tileKChunk, maxKChunk);
    return tiling;
}

aclblasStatus_t LaunchCsyrkExBetaOnly(
    _aclblas_handle* h, uint32_t n, uint32_t ldc, bool isUpper, const aclblasComplex& hBeta, aclblasComplex* C,
    uint32_t aivCoreNum)
{
    if (hBeta.real == 1.0f && hBeta.imag == 0.0f) {
        return ACLBLAS_STATUS_SUCCESS;
    }
    const uint64_t triElems = static_cast<uint64_t>(n) * (n + 1U) / 2ULL;
    const uint32_t blocks = std::max<uint32_t>(
        std::min<uint32_t>(static_cast<uint32_t>(CeilDiv<uint64_t>(triElems, SIMT_MAX_THREAD_NUM)), aivCoreNum), 1U);
    CsyrkExBetaScaleTilingData betaTiling{};
    betaTiling.n = n;
    betaTiling.ldc = ldc;
    betaTiling.isUpper = isUpper ? 1U : 0U;
    betaTiling.isBetaZero = (hBeta.real == 0.0f && hBeta.imag == 0.0f) ? 1U : 0U;
    betaTiling.betaReal = hBeta.real;
    betaTiling.betaImag = hBeta.imag;
    const aclError launchErr =
        csyrk_ex_beta_scale_kernel_do(reinterpret_cast<uint8_t*>(C), betaTiling, blocks, h->stream);
    if (launchErr != ACL_SUCCESS) {
        OP_LOGE(OP_TAG, "csyrk_ex_beta_scale_kernel_do launch failed: %d", static_cast<int>(launchErr));
        return ACLBLAS_STATUS_EXECUTION_FAILED;
    }
    return ACLBLAS_STATUS_SUCCESS;
}

aclblasStatus_t LaunchCsyrkExOnchip(
    _aclblas_handle* h, uint32_t n, uint32_t k, uint32_t lda, uint32_t ldc, bool isTransN, bool isUpper, const void* A,
    aclblasComplex* C, uint32_t aivCoreNum, uint32_t aicCoreNum)
{
    const uint32_t side = CeilDiv<uint32_t>(n, CGEMM_FUSED_TILE);
    CgemmOnchipTilingData data{n,  n, k, lda, lda, ldc, static_cast<uint8_t>(!isTransN), static_cast<uint8_t>(isTransN),
                               0U, 0U};
    const size_t inPlane = (static_cast<size_t>(n) * k + 127U) / 128U * 128U;
    aclblasStatus_t st = EnsureDefaultWorkspace(h, 3U * inPlane * sizeof(float) + 511U);
    if (st != ACLBLAS_STATUS_SUCCESS) {
        return st;
    }
    const uintptr_t addr = reinterpret_cast<uintptr_t>(GetEffectiveWorkspace(h));
    auto* packed = reinterpret_cast<uint8_t*>((addr + 511U) & ~uintptr_t(511U));
    if (k > 16U) {
        const uint32_t totalElems = n * k;
        const uint32_t packBlocks =
            std::max<uint32_t>(std::min<uint32_t>(CeilDiv<uint32_t>(totalElems, 256U), aivCoreNum), 1U);
        const aclError packErr = csyrk_ex_pack_onchip_kernel_do(
            reinterpret_cast<uint8_t*>(const_cast<void*>(A)), packed, totalElems, static_cast<uint32_t>(inPlane),
            packBlocks, h->stream);
        if (packErr != ACL_SUCCESS) {
            OP_LOGE(OP_TAG, "csyrk_ex_pack_onchip_kernel_do launch failed: %d", static_cast<int>(packErr));
            return ACLBLAS_STATUS_EXECUTION_FAILED;
        }
    }
    // issue #1788: onchip MIX 发射失败不返回假成功
    const aclError onchipErr = CsyrkExOnchip(
        std::min<uint32_t>(aicCoreNum, side * (side + 1U) / 2U), h->stream,
        reinterpret_cast<uint8_t*>(const_cast<void*>(A)), reinterpret_cast<uint8_t*>(C), packed, data, isUpper);
    if (onchipErr != ACL_SUCCESS) {
        OP_LOGE(OP_TAG, "CsyrkExOnchip launch failed: %d", static_cast<int>(onchipErr));
        return ACLBLAS_STATUS_EXECUTION_FAILED;
    }
    return ACLBLAS_STATUS_SUCCESS;
}

aclblasStatus_t LaunchCsyrkExDirect(
    _aclblas_handle* h, uint32_t n, uint32_t k, uint32_t lda, uint32_t ldc, bool isTransN, bool isUpper, bool isInt8,
    const aclblasComplex& hAlpha, const aclblasComplex& hBeta, const void* A, aclblasComplex* C, uint32_t aivCoreNum)
{
    CsyrkExDirectTilingData directTiling{};
    directTiling.n = n;
    directTiling.k = k;
    directTiling.lda = lda;
    directTiling.ldc = ldc;
    directTiling.isTransN = isTransN ? 1U : 0U;
    directTiling.isUpper = isUpper ? 1U : 0U;
    directTiling.isInt8 = isInt8 ? 1U : 0U;
    directTiling.alphaReal = hAlpha.real;
    directTiling.alphaImag = hAlpha.imag;
    directTiling.betaReal = hBeta.real;
    directTiling.betaImag = hBeta.imag;
    if (!isInt8 && isTransN && n <= 64U && k <= 128U && lda <= 65536U && ldc <= 65536U) {
        const uint32_t simdBlocks = std::max<uint32_t>(std::min<uint32_t>(n, aivCoreNum), 1U);
        const aclError launchErr = csyrk_ex_small_simd_kernel_do(
            reinterpret_cast<uint8_t*>(const_cast<void*>(A)), reinterpret_cast<uint8_t*>(C), directTiling, simdBlocks,
            h->stream);
        if (launchErr != ACL_SUCCESS) {
            OP_LOGE(OP_TAG, "csyrk_ex_small_simd_kernel_do launch failed: %d", static_cast<int>(launchErr));
            return ACLBLAS_STATUS_EXECUTION_FAILED;
        }
        return ACLBLAS_STATUS_SUCCESS;
    }
    constexpr uint32_t kDirectTile = 16U;
    const uint32_t G = CeilDiv<uint32_t>(n, kDirectTile);
    const uint32_t totalTiles = G * (G + 1U) / 2U;
    const uint32_t blocks = std::max<uint32_t>(std::min<uint32_t>(totalTiles, aivCoreNum), 1U);
    const aclError launchErr = csyrk_ex_direct_kernel_do(
        reinterpret_cast<uint8_t*>(const_cast<void*>(A)), reinterpret_cast<uint8_t*>(C), directTiling, blocks,
        h->stream);
    if (launchErr != ACL_SUCCESS) {
        OP_LOGE(OP_TAG, "csyrk_ex_direct_kernel_do launch failed: %d", static_cast<int>(launchErr));
        return ACLBLAS_STATUS_EXECUTION_FAILED;
    }
    return ACLBLAS_STATUS_SUCCESS;
}

// issue #1788: 返回发射状态；int8/hf32/fp32 分支为 csyrk_ex 自有 kernel_do（内含预清），
// csyrk_deinterleave_kernel_do 与 csyrk 算子共享（签名归 #1789 分批整改），此处调用点
// 做同型预清+判别；发射失败由上游 CubePipeline 中断后续阶段
aclblasStatus_t LaunchCsyrkExDeinterleave(
    const void* A, uint8_t* dAr, uint8_t* dAi, uint8_t* dArLow, uint8_t* dAiLow, uint32_t arRows, uint32_t arCols,
    uint32_t lda, uint32_t arLdc, bool isInt8, bool useHf32Compensated, uint32_t aivCoreNum, aclrtStream stream)
{
    const uint32_t deintBlocks = std::max<uint32_t>(std::min<uint32_t>(arCols, aivCoreNum), 1U);
    CsyrkDeinterleaveTilingData deintTiling{};
    deintTiling.nRows = arRows;
    deintTiling.nCols = arCols;
    deintTiling.lda = lda;
    deintTiling.outLdc = arLdc;
    deintTiling.colsPerCore = CeilDiv<uint32_t>(arCols, deintBlocks);
    auto* src = reinterpret_cast<uint8_t*>(const_cast<void*>(A));
    if (isInt8) {
        const aclError launchErr =
            csyrk_ex_deinterleave_int8_kernel_do(src, dAr, dAi, deintTiling, deintBlocks, stream);
        if (launchErr != ACL_SUCCESS) {
            OP_LOGE(OP_TAG, "csyrk_ex_deinterleave_int8_kernel_do launch failed: %d", static_cast<int>(launchErr));
            return ACLBLAS_STATUS_EXECUTION_FAILED;
        }
    } else if (useHf32Compensated) {
        const aclError launchErr =
            csyrk_ex_deinterleave_hf32_kernel_do(src, dAr, dAi, dArLow, dAiLow, deintTiling, deintBlocks, stream);
        if (launchErr != ACL_SUCCESS) {
            OP_LOGE(OP_TAG, "csyrk_ex_deinterleave_hf32_kernel_do launch failed: %d", static_cast<int>(launchErr));
            return ACLBLAS_STATUS_EXECUTION_FAILED;
        }
    } else if (arRows < 256U) {
        (void)aclrtGetLastError(ACL_RT_THREAD_LEVEL);
        csyrk_deinterleave_kernel_do(src, dAr, dAi, deintTiling, deintBlocks, stream);
        const aclError launchErr = aclrtGetLastError(ACL_RT_THREAD_LEVEL);
        if (launchErr != ACL_SUCCESS) {
            OP_LOGE(OP_TAG, "csyrk_deinterleave_kernel_do launch failed: %d", static_cast<int>(launchErr));
            return ACLBLAS_STATUS_EXECUTION_FAILED;
        }
    } else {
        const aclError launchErr =
            csyrk_ex_deinterleave_fp32_kernel_do(src, dAr, dAi, deintTiling, deintBlocks, stream);
        if (launchErr != ACL_SUCCESS) {
            OP_LOGE(OP_TAG, "csyrk_ex_deinterleave_fp32_kernel_do launch failed: %d", static_cast<int>(launchErr));
            return ACLBLAS_STATUS_EXECUTION_FAILED;
        }
    }
    return ACLBLAS_STATUS_SUCCESS;
}

// issue #1788: combine 通用路径 tiling 构造（从 LaunchCsyrkExCombine 拆出，控制单函数规模）
CsyrkCombineTilingData BuildCsyrkExCombineTiling(
    uint32_t n, uint32_t k, uint32_t arLdc, uint32_t ldc, bool isTransN, aclblasFillMode_t uplo, uint32_t usedAiv,
    bool isFast, bool useDirectDiag, const aclblasComplex& hAlpha, const aclblasComplex& hBeta)
{
    CsyrkCombineTilingData combineTiling{};
    combineTiling.n = n;
    combineTiling.ldc = ldc;
    combineTiling.tempLdc = n;
    combineTiling.k = k;
    combineTiling.arLdc = arLdc;
    combineTiling.rowsPerCore = CeilDiv<uint32_t>(n, usedAiv);
    combineTiling.isTransN = static_cast<uint8_t>(isTransN ? 1U : 0U);
    combineTiling.alphaReal = hAlpha.real;
    combineTiling.alphaImag = hAlpha.imag;
    combineTiling.betaReal = hBeta.real;
    combineTiling.betaImag = hBeta.imag;
    combineTiling.uploMode = static_cast<uint8_t>(uplo);
    combineTiling.isBetaZero = (hBeta.real == 0.0f && hBeta.imag == 0.0f) ? 1U : 0U;
    combineTiling.isFastCfg = isFast ? 1U : 0U;
    combineTiling.useDirectDiag = useDirectDiag ? 1U : 0U;
    return combineTiling;
}

// issue #1788: 返回发射状态；simd 分支为 csyrk_ex 自有 kernel_do（内含预清），
// csyrk_combine_simt_kernel_do / csyrk_combine_kernel_do 与 csyrk 算子共享（签名归
// #1789 分批整改），此处调用点做同型预清+判别
aclblasStatus_t LaunchCsyrkExCombine(
    uint8_t* dAr, uint8_t* dAi, uint8_t* dTemp, aclblasComplex* C, aclblasFillMode_t uplo, uint32_t n, uint32_t k,
    uint32_t arLdc, uint32_t ldc, bool isTransN, const aclblasComplex& hAlpha, const aclblasComplex& hBeta,
    uint32_t aivCoreNum, aclrtStream stream)
{
    const bool isUpper = (uplo == ACLBLAS_UPPER);
    const bool isFast = (hAlpha.real == 1.0f && hAlpha.imag == 0.0f && hBeta.real == 0.0f && hBeta.imag == 0.0f);
    const bool useDirectDiag = (k > 2048U);
    if (isFast && !useDirectDiag && n >= 128U) {
        const uint32_t simdBlocks = std::max<uint32_t>(std::min<uint32_t>(n, aivCoreNum), 1U);
        const aclError launchErr = csyrk_ex_combine_simd_kernel_do(
            dTemp, reinterpret_cast<uint8_t*>(C), n, ldc, isUpper ? 1U : 0U, simdBlocks, stream);
        if (launchErr != ACL_SUCCESS) {
            OP_LOGE(OP_TAG, "csyrk_ex_combine_simd_kernel_do launch failed: %d", static_cast<int>(launchErr));
            return ACLBLAS_STATUS_EXECUTION_FAILED;
        }
        return ACLBLAS_STATUS_SUCCESS;
    }
    uint32_t usedAiv = std::max<uint32_t>(
        (n <= 640U) ? std::min<uint32_t>(CeilDiv<uint32_t>(n, 16U), aivCoreNum) : std::min<uint32_t>(n, aivCoreNum),
        1U);
    const CsyrkCombineTilingData combineTiling =
        BuildCsyrkExCombineTiling(n, k, arLdc, ldc, isTransN, uplo, usedAiv, isFast, useDirectDiag, hAlpha, hBeta);
    if (isFast && n <= 256U && !useDirectDiag) {
        usedAiv = std::max<uint32_t>(std::min<uint32_t>(CeilDiv<uint32_t>(n, 4U), aivCoreNum), 1U);
        CsyrkCombineTilingData simtTiling = combineTiling;
        simtTiling.useSimt = 1U;
        simtTiling.rowsPerCore = CeilDiv<uint32_t>(n, usedAiv);
        uint32_t workPerCore = CeilDiv<uint32_t>(n, usedAiv) * n;
        simtTiling.simtThreads = CeilAlign<uint32_t>(std::min<uint32_t>(workPerCore, SIMT_MAX_THREAD_NUM), 128U);
        (void)aclrtGetLastError(ACL_RT_THREAD_LEVEL);
        csyrk_combine_simt_kernel_do(dAr, dAi, dTemp, reinterpret_cast<uint8_t*>(C), simtTiling, usedAiv, stream);
        const aclError launchErr = aclrtGetLastError(ACL_RT_THREAD_LEVEL);
        if (launchErr != ACL_SUCCESS) {
            OP_LOGE(OP_TAG, "csyrk_combine_simt_kernel_do launch failed: %d", static_cast<int>(launchErr));
            return ACLBLAS_STATUS_EXECUTION_FAILED;
        }
        return ACLBLAS_STATUS_SUCCESS;
    }
    (void)aclrtGetLastError(ACL_RT_THREAD_LEVEL);
    csyrk_combine_kernel_do(dAr, dAi, dTemp, reinterpret_cast<uint8_t*>(C), combineTiling, usedAiv, stream);
    const aclError launchErr = aclrtGetLastError(ACL_RT_THREAD_LEVEL);
    if (launchErr != ACL_SUCCESS) {
        OP_LOGE(OP_TAG, "csyrk_combine_kernel_do launch failed: %d", static_cast<int>(launchErr));
        return ACLBLAS_STATUS_EXECUTION_FAILED;
    }
    return ACLBLAS_STATUS_SUCCESS;
}

bool IsFastAlphaBeta(const aclblasComplex& hAlpha, const aclblasComplex& hBeta)
{
    return hAlpha.real == 1.0f && hAlpha.imag == 0.0f && hBeta.real == 0.0f && hBeta.imag == 0.0f;
}

bool CanUseCsyrkExOnchip(
    bool isInt8, const aclblasComplex& hAlpha, const aclblasComplex& hBeta, uint32_t n, uint32_t k, uint32_t lda,
    uint32_t ldc, bool isTransN)
{
    if (isInt8 || !IsFastAlphaBeta(hAlpha, hBeta)) {
        return false;
    }
    const uint32_t arRows = isTransN ? n : k;
    return n >= 128U && n <= 256U && k <= 128U && lda == arRows && ldc <= 16384U;
}

bool CanUseCsyrkExDirect(uint32_t n, uint32_t k) { return (n <= 64U && k <= 128U) || (n <= 32U && k <= 256U); }

aclblasStatus_t AllocateCsyrkExCubeWorkspace(
    _aclblas_handle* h, uint32_t arLdc, uint32_t arCols, uint32_t n, uint32_t tempLdc, bool useHf32Compensated,
    uint64_t& arBytes)
{
    uint64_t tempBytes = 0ULL;
    uint64_t total = 0ULL;
    const uint64_t arPlaneCount = useHf32Compensated ? 4ULL : 2ULL;
    const bool ok = MulU64(arLdc, static_cast<uint64_t>(arCols) * sizeof(float), arBytes) &&
                    MulU64(n, static_cast<uint64_t>(tempLdc) * 4ULL * sizeof(float), tempBytes) &&
                    MulU64(arBytes, arPlaneCount, total) && AddU64(total, tempBytes, total) &&
                    AddU64(total, GM_ALIGN - 1ULL, total);
    if (!ok) {
        return ACLBLAS_STATUS_ALLOC_FAILED;
    }
    total = (total / GM_ALIGN) * GM_ALIGN;
    if (total > ACLBLAS_MAX_WORKSPACE_SIZE) {
        return ACLBLAS_STATUS_ALLOC_FAILED;
    }
    return EnsureDefaultWorkspace(h, static_cast<size_t>(total));
}

aclblasStatus_t LaunchCsyrkExCubePipeline(
    _aclblas_handle* h, aclblasFillMode_t uplo, uint32_t n, uint32_t k, bool isTransN, bool isInt8,
    const aclblasComplex& hAlpha, const aclblasComplex& hBeta, const void* A, uint32_t lda, aclblasComplex* C,
    uint32_t ldc, uint32_t aivCoreNum, uint32_t aicCoreNum)
{
    const uint32_t arRows = isTransN ? n : k;
    const uint32_t arCols = isTransN ? k : n;
    const uint32_t arLdc = CeilAlign<uint32_t>(arRows, CSYRK_ARCH35_ELEMENTS_PER_BLOCK);
    const uint32_t tempLdc = CeilAlign<uint32_t>(n, CSYRK_ARCH35_ELEMENTS_PER_BLOCK);
    const uint32_t minFusedAic = std::min<uint32_t>(4U, aicCoreNum);
    const uint32_t usedAic =
        std::max<uint32_t>(std::min<uint32_t>(CeilDiv<uint32_t>(n, SYRK_ARCH35_BASE_M), aicCoreNum), minFusedAic);
    const bool enableHf32 = (usedAic >= 4U) && !(n <= 256U && k <= 512U);
    const bool useHf32Compensated = (!isInt8) && enableHf32;
    const uint8_t hf32Flag = enableHf32 ? 1U : 0U;

    uint64_t arBytes = 0ULL;
    aclblasStatus_t st = AllocateCsyrkExCubeWorkspace(h, arLdc, arCols, n, tempLdc, useHf32Compensated, arBytes);
    if (st != ACLBLAS_STATUS_SUCCESS) {
        return st;
    }

    uint8_t* ws = static_cast<uint8_t*>(GetEffectiveWorkspace(h));
    uint8_t* dAr = ws;
    uint8_t* dAi = dAr + arBytes;
    uint8_t* dArLow = useHf32Compensated ? (dAi + arBytes) : nullptr;
    uint8_t* dAiLow = useHf32Compensated ? (dArLow + arBytes) : nullptr;
    uint8_t* dTemp = useHf32Compensated ? (dAiLow + arBytes) : (dAi + arBytes);

    // issue #1788: 逐段判别发射状态，partial 失败不触发消费其结果的后续阶段
    const aclblasStatus_t deintStatus = LaunchCsyrkExDeinterleave(
        A, dAr, dAi, dArLow, dAiLow, arRows, arCols, lda, arLdc, isInt8, useHf32Compensated, aivCoreNum, h->stream);
    if (deintStatus != ACLBLAS_STATUS_SUCCESS) {
        return deintStatus;
    }
    const uint8_t triMode = (uplo == ACLBLAS_UPPER) ? 1U : 2U;
    CsyrkCubeTilingData cubeTiling =
        BuildCubeTiling(usedAic, n, k, arLdc, static_cast<uint8_t>(isTransN ? 1U : 0U), triMode, hf32Flag);
    (void)aclrtGetLastError(ACL_RT_THREAD_LEVEL);
    csyrk_cube_kernel_do(dAr, dAi, dTemp, cubeTiling, usedAic, h->stream, dArLow, dAiLow);
    const aclError cubeErr = aclrtGetLastError(ACL_RT_THREAD_LEVEL);
    if (cubeErr != ACL_SUCCESS) {
        OP_LOGE(OP_TAG, "csyrk_cube_kernel_do launch failed: %d", static_cast<int>(cubeErr));
        return ACLBLAS_STATUS_EXECUTION_FAILED;
    }
    const aclblasStatus_t combineStatus = LaunchCsyrkExCombine(
        dAr, dAi, dTemp, C, uplo, n, k, arLdc, ldc, isTransN, hAlpha, hBeta, aivCoreNum, h->stream);
    if (combineStatus != ACLBLAS_STATUS_SUCCESS) {
        return combineStatus;
    }
    return ACLBLAS_STATUS_SUCCESS;
}

aclblasStatus_t LaunchCsyrkExPipeline(
    _aclblas_handle* h, aclblasFillMode_t uplo, aclblasOperation_t trans, uint32_t n, uint32_t k,
    const aclblasComplex& hAlpha, const aclblasComplex& hBeta, const void* A, bool isInt8, uint32_t lda,
    aclblasComplex* C, uint32_t ldc)
{
    const uint32_t aivCoreNum = GetAivCoreCount();
    const uint32_t aicCoreNum = GetAicCoreCount();
    if (aivCoreNum == 0U || aicCoreNum == 0U) {
        OP_LOGE(OP_TAG, "core count is 0 (aiv=%u aic=%u)", aivCoreNum, aicCoreNum);
        return ACLBLAS_STATUS_INTERNAL_ERROR;
    }
    const bool isTransN = (trans == ACLBLAS_OP_N);
    const bool isUpper = (uplo == ACLBLAS_UPPER);
    if ((hAlpha.real == 0.0f && hAlpha.imag == 0.0f) || (k == 0U)) {
        return LaunchCsyrkExBetaOnly(h, n, ldc, isUpper, hBeta, C, aivCoreNum);
    }
    if (CanUseCsyrkExOnchip(isInt8, hAlpha, hBeta, n, k, lda, ldc, isTransN)) {
        return LaunchCsyrkExOnchip(h, n, k, lda, ldc, isTransN, isUpper, A, C, aivCoreNum, aicCoreNum);
    }
    if (CanUseCsyrkExDirect(n, k)) {
        return LaunchCsyrkExDirect(h, n, k, lda, ldc, isTransN, isUpper, isInt8, hAlpha, hBeta, A, C, aivCoreNum);
    }
    return LaunchCsyrkExCubePipeline(
        h, uplo, n, k, isTransN, isInt8, hAlpha, hBeta, A, lda, C, ldc, aivCoreNum, aicCoreNum);
}

} // namespace

extern "C" aclblasStatus_t aclblasCsyrkEx(
    aclblasHandle_t handle, aclblasFillMode_t uplo, aclblasOperation_t trans, int n, int k, const aclblasComplex* alpha,
    const void* A, aclDataType Atype, int lda, const aclblasComplex* beta, aclblasComplex* C, aclDataType Ctype,
    int ldc)
{
    aclblasStatus_t st = ValidateCsyrkExParams(handle, uplo, trans, n, k, alpha, A, Atype, lda, beta, C, Ctype, ldc);
    if (st != ACLBLAS_STATUS_SUCCESS) {
        return st;
    }
    if (n == 0) {
        return ACLBLAS_STATUS_SUCCESS;
    }
    auto* h = static_cast<_aclblas_handle*>(handle);
    aclblasComplex hAlpha{};
    aclblasComplex hBeta{};
    st = ReadComplexScalars(alpha, beta, hAlpha, hBeta, h->stream);
    if (st != ACLBLAS_STATUS_SUCCESS) {
        return st;
    }
    return LaunchCsyrkExPipeline(
        h, uplo, trans, static_cast<uint32_t>(n), static_cast<uint32_t>(k), hAlpha, hBeta, A, (Atype == ACL_INT8),
        static_cast<uint32_t>(lda), C, static_cast<uint32_t>(ldc));
}
