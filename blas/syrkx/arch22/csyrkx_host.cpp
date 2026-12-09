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
 * \file csyrkx_host.cpp
 * \brief aclblasCsyrkx host implementation for Atlas A2/A3 (arch22).
 */

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

#include "acl/acl.h"
#include "log/log.h"
#include "cann_ops_blas.h"
#include "common/helper/aclblas_handle_internal.h"
#include "common/helper/complex_blas3_host_utils.h"
#include "common/helper/host_utils.h"
#include "csyrkx_kernel.h"
#include "csyrkx_tiling_data.h"

namespace {
constexpr const char* OP_TAG = "aclblasCsyrkx";
constexpr uint32_t CSYRKX_TEMP_COUNT = 2U;   // Temp_r, Temp_i (fallback path)
constexpr uint32_t CSYRKX_PACKED_COUNT = 3U; // PA, QB, RB
constexpr uint32_t CSYRKX_ALIGN_FLOATS = 8U; // 32B alignment for fast MTE2/ND2NZ bursts
constexpr uint32_t CSYRKX_PACK_T_BUF = 2048U;

// Dispatch thresholds (pure geometry, tuned for Atlas A2/A3 20-AIC / 40-AIV):
//   - Tiny direct AIV (1 kernel, 0 ws): n <= 96 && k <= 64
//   - Skinny-N long-K direct AIV (1 kernel, 0 ws): n <= 32 && k > 64
//   - Cube Fused MIX (Phase 0 + 1 MIX AIC:AIV=1:2 kernel, 5MB L2 ring): n > 384 && 2*k <= singleK
//   - Cube Split-Phase (64x64 for n <= 384, or 128x128 multi-K-chunk for 2*k > singleK)
constexpr uint32_t CSYRKX_TINY_N_LIMIT = 96U;
constexpr uint32_t CSYRKX_TINY_K_LIMIT = 64U;
constexpr uint32_t CSYRKX_SKINNY_N_LIMIT = 32U;
constexpr uint32_t CSYRKX_BRCB_LOW_K_LIMIT = 8U;
constexpr uint32_t CSYRKX_SMALL_CUBE_N_LIMIT = 384U;
constexpr uint32_t CSYRKX_MIX_TRANS_PACK_K_LIMIT = 256U;

inline bool IsComplexZero(const aclblasComplex& v) { return v.real == 0.0F && v.imag == 0.0F; }

inline bool IsComplexOne(const aclblasComplex& v) { return v.real == 1.0F && v.imag == 0.0F; }

inline void ComputeRangeScale(
    const aclblasComplex& alphaVal, float& scaleDown, float& effAlphaRe, float& effAlphaIm)
{
    const bool enable = (std::fabs(alphaVal.real) <= 1.0e30F && std::fabs(alphaVal.imag) <= 1.0e30F);
    scaleDown = enable ? CSYRKX_RANGE_SCALE_DOWN : 1.0F;
    effAlphaRe = enable ? (alphaVal.real * CSYRKX_RANGE_SCALE_UP) : alphaVal.real;
    effAlphaIm = enable ? (alphaVal.imag * CSYRKX_RANGE_SCALE_UP) : alphaVal.imag;
}

inline CsyrkxSplitABTilingData BuildSplitABTiling(
    uint32_t n, uint32_t nPad, uint32_t k, uint32_t lda, uint32_t ldb, uint32_t activeAivs, float scaleDown)
{
    uint32_t chunkElems = 4096U;
    if (k * 2U < activeAivs && n > 512U) {
        const uint32_t targetChunks = std::max(1U, activeAivs / std::max(1U, k * 2U));
        chunkElems = std::min(4096U, std::max(256U, CeilAlign<uint32_t>(CeilDiv<uint32_t>(n, targetChunks), 64U)));
    }
    CsyrkxSplitABTilingData split{};
    split.rows = n;
    split.rowsPad = nPad;
    split.cols = k;
    split.lda = lda;
    split.ldb = ldb;
    split.packedLd = nPad;
    split.blockStride = nPad;
    split.colStride = nPad * 2U;
    split.chunkElems = chunkElems;
    split.scaleDown = scaleDown;
    return split;
}

inline CsyrkxPackTABTilingData BuildPackTABTiling(
    uint32_t n, uint32_t nPad, uint32_t k, uint32_t kGemm, uint32_t lda, uint32_t ldb, bool skipPA, float scaleDown)
{
    CsyrkxPackTABTilingData pack{};
    pack.n = n;
    pack.nPad = nPad;
    pack.k = k;
    pack.k2Pad = kGemm;
    pack.lda = lda;
    pack.ldb = ldb;
    pack.skipPA = skipPA ? 1U : 0U;
    pack.scaleDown = scaleDown;
    return pack;
}

aclblasStatus_t ValidateCsyrkxEnumsAndDims(
    aclblasFillMode_t uplo, aclblasOperation_t trans, int n, int k, int lda, int ldb, int ldc,
    const aclblasComplex* alpha, const aclblasComplex* beta)
{
    CHECK_RET(
        uplo == ACLBLAS_UPPER || uplo == ACLBLAS_LOWER,
        OP_LOGE(OP_TAG, "uplo must be ACLBLAS_UPPER(121) or ACLBLAS_LOWER(122), got %d", static_cast<int>(uplo));
        return ACLBLAS_STATUS_INVALID_ENUM);
    CHECK_RET(
        trans == ACLBLAS_OP_N || trans == ACLBLAS_OP_T || trans == ACLBLAS_OP_C,
        OP_LOGE(OP_TAG, "trans must be N(111), T(112) or C(113), got %d", static_cast<int>(trans));
        return ACLBLAS_STATUS_INVALID_ENUM);
    CHECK_RET(n >= 0, OP_LOGE(OP_TAG, "n must be >= 0, got %d", n); return ACLBLAS_STATUS_INVALID_VALUE);
    CHECK_RET(k >= 0, OP_LOGE(OP_TAG, "k must be >= 0, got %d", k); return ACLBLAS_STATUS_INVALID_VALUE);

    const int ldMin = (trans == ACLBLAS_OP_N) ? std::max(1, n) : std::max(1, k);
    CHECK_RET(
        lda >= ldMin, OP_LOGE(OP_TAG, "lda must be >= %d for trans=%d, got %d", ldMin, static_cast<int>(trans), lda);
        return ACLBLAS_STATUS_INVALID_VALUE);
    CHECK_RET(
        ldb >= ldMin, OP_LOGE(OP_TAG, "ldb must be >= %d for trans=%d, got %d", ldMin, static_cast<int>(trans), ldb);
        return ACLBLAS_STATUS_INVALID_VALUE);
    CHECK_RET(
        ldc >= std::max(1, n), OP_LOGE(OP_TAG, "ldc must be >= max(1,n)=%d, got %d", std::max(1, n), ldc);
        return ACLBLAS_STATUS_INVALID_VALUE);

    CHECK_RET(alpha != nullptr, OP_LOGE(OP_TAG, "alpha must not be nullptr"); return ACLBLAS_STATUS_INVALID_VALUE);
    CHECK_RET(beta != nullptr, OP_LOGE(OP_TAG, "beta must not be nullptr"); return ACLBLAS_STATUS_INVALID_VALUE);
    return ACLBLAS_STATUS_SUCCESS;
}

aclblasStatus_t ReadCsyrkxScalars(
    const aclblasComplex* alpha, const aclblasComplex* beta, aclblasComplex& alphaVal, aclblasComplex& betaVal,
    aclrtStream stream)
{
    aclblasStatus_t st = ReadScalarFromHostOrDevice(alpha, stream, alphaVal);
    if (st != ACLBLAS_STATUS_SUCCESS) {
        OP_LOGE(OP_TAG, "failed to read alpha, status=%d", static_cast<int>(st));
        return st;
    }
    st = ReadScalarFromHostOrDevice(beta, stream, betaVal);
    if (st != ACLBLAS_STATUS_SUCCESS) {
        OP_LOGE(OP_TAG, "failed to read beta, status=%d", static_cast<int>(st));
        return st;
    }
    return ACLBLAS_STATUS_SUCCESS;
}

struct CsyrkxHostArgs {
    _aclblas_handle* h;
    aclblasFillMode_t uplo;
    bool transposed;
    uint32_t n;
    uint32_t k;
    const aclblasComplex* A;
    uint32_t lda;
    const aclblasComplex* B;
    uint32_t ldb;
    aclblasComplex* C;
    uint32_t ldc;
    aclblasComplex alphaVal;
    aclblasComplex betaVal;
    bool isBetaZero;
    uint32_t aivCoreNum;
};

struct CsyrkxCubePlan {
    float scaleDown;
    float effAlphaRe;
    float effAlphaIm;
    uint32_t kChunk;
    bool useSmallTile;
    bool useMixTransPack;
    uint32_t kGemm;
    bool useMixCombine;
    uint32_t nPad;
    bool skipPA;
    uint32_t packedCount;
    uint32_t packedLd;
};

inline uint8_t* AsMutBytes(const aclblasComplex* ptr)
{
    return reinterpret_cast<uint8_t*>(const_cast<aclblasComplex*>(ptr));
}

inline CsyrkxDirectTilingData BuildDirectTiling(const CsyrkxHostArgs& args)
{
    CsyrkxDirectTilingData direct{};
    direct.n = args.n;
    direct.k = args.k;
    direct.lda = args.lda;
    direct.ldb = args.ldb;
    direct.ldc = args.ldc;
    direct.uploMode = static_cast<uint32_t>(args.uplo);
    direct.isTrans = args.transposed ? 1U : 0U;
    direct.isBetaZero = args.isBetaZero ? 1U : 0U;
    direct.alphaRe = args.alphaVal.real;
    direct.alphaIm = args.alphaVal.imag;
    direct.betaRe = args.betaVal.real;
    direct.betaIm = args.betaVal.imag;
    direct.scaleDown = 1.0F;
    return direct;
}

inline CsyrkxCombineTilingData BuildCombineTiling(
    const CsyrkxHostArgs& args, uint32_t tempLdc, bool skipAlphaTerm, float effAlphaRe, float effAlphaIm)
{
    CsyrkxCombineTilingData combine{};
    combine.n = args.n;
    combine.ldc = args.ldc;
    combine.tempLdc = tempLdc;
    combine.uploMode = static_cast<uint32_t>(args.uplo);
    combine.skipAlphaTerm = skipAlphaTerm ? 1U : 0U;
    combine.isBetaZero = args.isBetaZero ? 1U : 0U;
    combine.alphaRe = effAlphaRe;
    combine.alphaIm = effAlphaIm;
    combine.betaRe = args.betaVal.real;
    combine.betaIm = args.betaVal.imag;
    return combine;
}

void LaunchPhase0Pack(
    const CsyrkxHostArgs& args, const CsyrkxCubePlan& plan, uint8_t* bufPA, uint8_t* bufQB, uint8_t* bufRB)
{
    void* stream = args.h->stream;
    if (!args.transposed) {
        const CsyrkxSplitABTilingData split =
            BuildSplitABTiling(args.n, plan.nPad, args.k, args.lda, args.ldb, args.aivCoreNum, plan.scaleDown);
        const uint32_t chunksPerCol = CeilDiv<uint32_t>(args.n, split.chunkElems);
        const uint64_t splitTasks64 = static_cast<uint64_t>(args.k) * 2U * chunksPerCol;
        const uint32_t splitBlocks =
            static_cast<uint32_t>(std::min<uint64_t>(args.aivCoreNum, std::max<uint64_t>(1U, splitTasks64)));
        csyrkx_split_ab_kernel_do(splitBlocks, stream, AsMutBytes(args.A), AsMutBytes(args.B), bufPA, bufQB, bufRB,
                                  split);
        return;
    }
    if (plan.kGemm == 0U) {
        return;
    }
    const CsyrkxPackTABTilingData pack =
        BuildPackTABTiling(args.n, plan.nPad, args.k, plan.kGemm, args.lda, args.ldb, plan.skipPA, plan.scaleDown);
    const uint32_t packBatchCols =
        (plan.kGemm <= CSYRKX_PACK_T_BUF) ? std::max(1U, CSYRKX_PACK_T_BUF / plan.kGemm) : 1U;
    const uint32_t colBatches = CeilDiv<uint32_t>(args.n, packBatchCols);
    const uint32_t packTasks = colBatches * (plan.skipPA ? 1U : 2U) + ((plan.nPad > args.n) ? 1U : 0U);
    const uint32_t packBlocks = std::min(args.aivCoreNum, std::max(1U, packTasks));
    csyrkx_pack_ab_t_kernel_do(packBlocks, stream, AsMutBytes(args.A), AsMutBytes(args.B), bufPA, bufQB, bufRB, pack);
}

CsyrkxCubePlan BuildCubePlan(const CsyrkxHostArgs& args)
{
    CsyrkxCubePlan plan{};
    ComputeRangeScale(args.alphaVal, plan.scaleDown, plan.effAlphaRe, plan.effAlphaIm);
    plan.kChunk = csyrkx_gemm_single_k();
    plan.useSmallTile = (CeilAlign<uint32_t>(args.n, CSYRKX_ALIGN_FLOATS) <= CSYRKX_SMALL_CUBE_N_LIMIT);
    plan.useMixTransPack = args.transposed && (!plan.useSmallTile) && (args.k <= CSYRKX_MIX_TRANS_PACK_K_LIMIT);
    const bool useMixDirectLowK = (!plan.useSmallTile) && (!args.transposed || plan.useMixTransPack) && (args.k <= 32U);
    if (useMixDirectLowK) {
        plan.kGemm = CeilAlign<uint32_t>(args.k * 2U, 16U);
    } else if (args.transposed && !plan.useMixTransPack) {
        plan.kGemm = CeilAlign<uint32_t>(args.k * 2U, CSYRKX_ALIGN_FLOATS);
    } else {
        plan.kGemm = args.k * 2U;
    }
    plan.useMixCombine = (!plan.useSmallTile) && (plan.kGemm <= plan.kChunk);
    plan.nPad = CeilAlign<uint32_t>(args.n, plan.useMixCombine ? 16U : CSYRKX_ALIGN_FLOATS);
    plan.skipPA = args.transposed && (!plan.useMixTransPack) && (args.n == plan.nPad) && (args.lda == args.k) &&
        (plan.kGemm == args.k * 2U);
    plan.packedCount = plan.skipPA ? 2U : CSYRKX_PACKED_COUNT;
    plan.packedLd = (args.transposed && !plan.useMixTransPack) ? plan.kGemm : plan.nPad;
    return plan;
}

bool ComputeMixWorkspaceLayout(
    const CsyrkxCubePlan& plan, uint32_t mixUnits, uint64_t& ringStride, uint64_t& packedStride, uint64_t& totalBytes)
{
    uint64_t packedBytes = 0U;
    uint64_t packedTotal = 0U;
    uint64_t ringBytes = 0U;
    const uint64_t perUnitRingBytes =
        static_cast<uint64_t>(CSYRKX_MIX_RING_SLOTS) * 2U * CSYRKX_MIX_TILE_FLOATS * sizeof(float);
    return CBlas3TryMulU64(plan.nPad, plan.kGemm, &packedBytes) &&
        CBlas3TryMulU64(packedBytes, sizeof(float), &packedBytes) &&
        CBlas3TryAlignGm(packedBytes, &packedStride) &&
        CBlas3TryMulU64(packedStride, plan.packedCount, &packedTotal) &&
        CBlas3TryMulU64(mixUnits, perUnitRingBytes, &ringBytes) &&
        CBlas3TryAlignGm(ringBytes, &ringStride) &&
        CBlas3TryAddU64(ringStride, packedTotal, &totalBytes);
}

void DispatchMixFusedKernel(
    const CsyrkxHostArgs& args, const CsyrkxCubePlan& plan, uint32_t mixUnits, uint8_t* bufPA, uint8_t* bufQB,
    uint8_t* bufRB, uint8_t* ringBuf, const CBlas3GemmTilingData& gemm, const CsyrkxCombineTilingData& combine)
{
    void* stream = args.h->stream;
    uint8_t* ptrA = AsMutBytes(args.A);
    uint8_t* ptrB = AsMutBytes(args.B);
    uint8_t* ptrC = reinterpret_cast<uint8_t*>(args.C);
    if (!args.transposed) {
        const CsyrkxSplitABTilingData split =
            BuildSplitABTiling(args.n, plan.nPad, args.k, args.lda, args.ldb, mixUnits * 2U, plan.scaleDown);
        csyrkx_mix_fused_n_kernel_do(mixUnits, stream, ptrA, ptrB, bufPA, bufQB, bufRB, ringBuf, ptrC, split, gemm,
                                     combine);
    } else if (plan.useMixTransPack) {
        CsyrkxTransPackTABTilingData tpack{args.n, plan.nPad, args.k, args.lda, args.ldb, plan.scaleDown};
        csyrkx_mix_fused_t_trans_kernel_do(mixUnits, stream, ptrA, ptrB, bufPA, bufQB, bufRB, ringBuf, ptrC, tpack,
                                           gemm, combine);
    } else {
        const CsyrkxPackTABTilingData pack =
            BuildPackTABTiling(args.n, plan.nPad, args.k, plan.kGemm, args.lda, args.ldb, plan.skipPA, plan.scaleDown);
        csyrkx_mix_fused_t_kernel_do(mixUnits, stream, ptrA, ptrB, bufPA, bufQB, bufRB, ringBuf, ptrC, pack, gemm,
                                     combine);
    }
}

aclblasStatus_t RunMixFusedPipeline(const CsyrkxHostArgs& args, const CsyrkxCubePlan& plan, uint32_t aicCoreNum)
{
    const uint32_t mBlocks = CeilDiv<uint32_t>(plan.nPad, CBLAS3_TILE_M);
    const uint32_t triTiles = (mBlocks * (mBlocks + 1U)) / 2U;
    const uint32_t mixUnits = std::min(std::max(1U, triTiles), aicCoreNum);

    uint64_t ringStride = 0U;
    uint64_t packedStride = 0U;
    uint64_t totalBytes = 0U;
    if (!ComputeMixWorkspaceLayout(plan, mixUnits, ringStride, packedStride, totalBytes)) {
        return ACLBLAS_STATUS_ALLOC_FAILED;
    }

    const aclblasStatus_t wsRet = EnsureDefaultWorkspace(args.h, static_cast<size_t>(totalBytes));
    if (wsRet != ACLBLAS_STATUS_SUCCESS) {
        return wsRet;
    }
    uint8_t* ringBuf = static_cast<uint8_t*>(GetEffectiveWorkspace(args.h));
    uint8_t* p0 = ringBuf + ringStride;
    uint8_t* bufPA = plan.skipPA ? AsMutBytes(args.A) : p0;
    uint8_t* bufQB = plan.skipPA ? p0 : (p0 + packedStride);
    uint8_t* bufRB = plan.skipPA ? (p0 + packedStride) : (p0 + 2U * packedStride);

    CBlas3GemmTilingData gemm{};
    gemm.m = plan.nPad;
    gemm.n = plan.nPad;
    gemm.k = plan.kGemm;
    gemm.packedLd = plan.packedLd;
    gemm.ldc = CBLAS3_TILE_N;
    gemm.mBlocks = mBlocks;
    gemm.nBlocks = mBlocks;
    gemm.uploMode = static_cast<uint32_t>(args.uplo);
    gemm.transMode = (args.transposed && !plan.useMixTransPack) ? CBLAS3_GEMM_TRANS_RIGHT : CBLAS3_GEMM_TRANS_LEFT;
    gemm.kBase = 0U;
    gemm.kCount = plan.kGemm;
    gemm.enAtomic = 0U;

    const CsyrkxCombineTilingData combine =
        BuildCombineTiling(args, CBLAS3_TILE_N, false, plan.effAlphaRe, plan.effAlphaIm);
    DispatchMixFusedKernel(args, plan, mixUnits, bufPA, bufQB, bufRB, ringBuf, gemm, combine);
    return ACLBLAS_STATUS_SUCCESS;
}

aclblasStatus_t RunSplitPhaseCubePipeline(const CsyrkxHostArgs& args, const CsyrkxCubePlan& plan, uint32_t aicCoreNum)
{
    CBlas3RankKShape packedShape{};
    packedShape.n = plan.nPad;
    packedShape.k = plan.kGemm;
    packedShape.aRows = args.transposed ? plan.kGemm : plan.nPad;
    packedShape.aCols = args.transposed ? plan.nPad : plan.kGemm;
    packedShape.transMode = args.transposed ? CBLAS3_GEMM_TRANS_RIGHT : CBLAS3_GEMM_TRANS_LEFT;

    CBlas3Workspace ws{};
    const aclblasStatus_t wsRet =
        CBlas3PrepareWorkspace(args.h, packedShape, CSYRKX_TEMP_COUNT, plan.packedCount, false, ws, OP_TAG);
    if (wsRet != ACLBLAS_STATUS_SUCCESS) {
        return wsRet;
    }

    uint8_t* bufPA = plan.skipPA ? AsMutBytes(args.A) : ws.packed[0];
    uint8_t* bufQB = plan.skipPA ? ws.packed[0] : ws.packed[1];
    uint8_t* bufRB = plan.skipPA ? ws.packed[1] : ws.packed[2];
    LaunchPhase0Pack(args, plan, bufPA, bufQB, bufRB);

    const uint32_t tileM = plan.useSmallTile ? CSYRKX_SMALL_CUBE_TILE : CBLAS3_TILE_M;
    const uint32_t tileN = plan.useSmallTile ? CSYRKX_SMALL_CUBE_TILE : CBLAS3_TILE_N;
    CBlas3GemmTilingData gemm{};
    gemm.m = plan.nPad;
    gemm.n = plan.nPad;
    gemm.k = plan.kGemm;
    gemm.packedLd = plan.packedLd;
    gemm.ldc = ws.tempLdc;
    gemm.mBlocks = CeilDiv<uint32_t>(plan.nPad, tileM);
    gemm.nBlocks = CeilDiv<uint32_t>(plan.nPad, tileN);
    gemm.uploMode = static_cast<uint32_t>(args.uplo);
    gemm.transMode = packedShape.transMode;

    const uint32_t triTiles = (gemm.mBlocks * (gemm.mBlocks + 1U)) / 2U;
    const uint32_t gemmBlocks = std::min(std::max(1U, triTiles * 2U), aicCoreNum);
    void* stream = args.h->stream;
    for (uint32_t kBase = 0U; kBase < gemm.k; kBase += plan.kChunk) {
        gemm.kBase = kBase;
        gemm.kCount = std::min(plan.kChunk, gemm.k - kBase);
        gemm.enAtomic = (kBase == 0U) ? 0U : 1U;
        csyrkx_gemm_pair_kernel_do(gemmBlocks, stream, bufPA, bufQB, bufRB, ws.temp[0], ws.temp[1], gemm,
                                   plan.useSmallTile);
    }

    const CsyrkxCombineTilingData combine =
        BuildCombineTiling(args, ws.tempLdc, false, plan.effAlphaRe, plan.effAlphaIm);
    const CsyrkxDirectTilingData repairTiling = BuildDirectTiling(args);
    const uint32_t combineBlocks = std::min(args.aivCoreNum, std::max(1U, args.n));
    csyrkx_combine_kernel_do(
        combineBlocks, stream, ws.temp[0], ws.temp[1], reinterpret_cast<uint8_t*>(args.C), AsMutBytes(args.A),
        AsMutBytes(args.B), combine, repairTiling);
    return ACLBLAS_STATUS_SUCCESS;
}

aclblasStatus_t RunCubePipeline(const CsyrkxHostArgs& args)
{
    const uint32_t aicCoreNum = GetAicCoreCount();
    if (aicCoreNum == 0U) {
        OP_LOGE(OP_TAG, "GetAicCoreCount returned 0");
        return ACLBLAS_STATUS_INTERNAL_ERROR;
    }
    if (args.k > (std::numeric_limits<uint32_t>::max() - 16U) / 2U) {
        OP_LOGE(OP_TAG, "k*2 overflows uint32: k=%u", args.k);
        return ACLBLAS_STATUS_ALLOC_FAILED;
    }

    const CsyrkxCubePlan plan = BuildCubePlan(args);
    if (plan.useMixCombine) {
        return RunMixFusedPipeline(args, plan, aicCoreNum);
    }
    return RunSplitPhaseCubePipeline(args, plan, aicCoreNum);
}

bool ComputeDirectFixpipeWorkspace(
    uint32_t kSlice, uint32_t dfNPad, uint32_t dfN2Pad, uint32_t aicCoreNum, bool useWideRowTile, uint64_t& ringStride,
    uint64_t& aStride, uint64_t& totalBytes)
{
    const uint64_t perUnitRingBytes =
        static_cast<uint64_t>(CSYRKX_DF_RING_SLOTS) * CSYRKX_MIX_TILE_FLOATS * sizeof(float);
    const uint64_t extraFlagBytes = 4096ULL;
    (void)useWideRowTile;
    uint64_t aBytes = 0U;
    uint64_t bBytes = 0U;
    uint64_t bStride = 0U;
    uint64_t ringBytes = 0U;
    uint64_t abTotal = 0U;
    return CBlas3TryMulU64(kSlice, dfN2Pad, &aBytes) && CBlas3TryMulU64(aBytes, sizeof(float), &aBytes) &&
        CBlas3TryAlignGm(aBytes, &aStride) && CBlas3TryMulU64(kSlice, dfNPad, &bBytes) &&
        CBlas3TryMulU64(bBytes, sizeof(float), &bBytes) && CBlas3TryAlignGm(bBytes, &bStride) &&
        CBlas3TryMulU64(aicCoreNum, perUnitRingBytes, &ringBytes) &&
        CBlas3TryAddU64(ringBytes, extraFlagBytes, &ringBytes) && CBlas3TryAlignGm(ringBytes, &ringStride) &&
        CBlas3TryAddU64(aStride, bStride, &abTotal) && CBlas3TryAddU64(abTotal, ringStride, &totalBytes);
}

CsyrkxDirectFixpipeTilingData BuildDirectFixpipeTiling(
    const CsyrkxHostArgs& args, uint32_t kSlice, uint32_t dfNPad, uint32_t dfN2Pad, bool useWideRowTile)
{
    const bool enableScale = useWideRowTile
        ? !(std::fabs(args.alphaVal.real) <= 1.0e4F && std::fabs(args.alphaVal.imag) <= 1.0e4F)
        : (std::fabs(args.alphaVal.real) <= 1.0e30F && std::fabs(args.alphaVal.imag) <= 1.0e30F);
    CsyrkxDirectFixpipeTilingData df{};
    df.n = args.n;
    df.k = args.k;
    df.kSlice = kSlice;
    df.nPad = dfNPad;
    df.n2Pad = dfN2Pad;
    df.lda = args.lda;
    df.ldb = args.ldb;
    df.ldc = args.ldc;
    df.uploMode = static_cast<uint32_t>(args.uplo);
    df.isTrans = args.transposed ? 1U : 0U;
    df.isBetaZero = args.isBetaZero ? 1U : 0U;
    df.alphaRe = args.alphaVal.real;
    df.alphaIm = args.alphaVal.imag;
    df.scaleDown = enableScale ? CSYRKX_RANGE_SCALE_DOWN : 1.0F;
    df.scaleUp = enableScale ? CSYRKX_RANGE_SCALE_UP : 1.0F;
    return df;
}

aclblasStatus_t TryLaunchDirectFixpipePath(const CsyrkxHostArgs& args, bool& launched)
{
    launched = false;
    const bool useWideRowTile = (args.k <= 8U);
    const uint32_t dfNPad = useWideRowTile
        ? CeilAlign<uint32_t>(args.n, 64U)
        : (CeilAlign<uint32_t>(args.n, CBLAS3_TILE_M) + 64U);
    const uint32_t dfN2Pad = CeilAlign<uint32_t>(args.n * 2U, useWideRowTile ? 512U : CBLAS3_TILE_N);
    if (args.n <= CSYRKX_SMALL_CUBE_N_LIMIT || args.k > 32U || (!IsComplexOne(args.betaVal) && !args.isBetaZero) ||
        dfN2Pad > 65535U || dfNPad > 65535U) {
        return ACLBLAS_STATUS_SUCCESS;
    }
    const uint32_t aicCoreNum = GetAicCoreCount();
    if (aicCoreNum == 0U) {
        return ACLBLAS_STATUS_SUCCESS;
    }

    const uint32_t kSlice = CeilAlign<uint32_t>(args.k * 2U, 16U);
    uint64_t ringStride = 0U;
    uint64_t aStride = 0U;
    uint64_t totalBytes = 0U;
    if (!ComputeDirectFixpipeWorkspace(kSlice, dfNPad, dfN2Pad, aicCoreNum, useWideRowTile, ringStride, aStride,
                                       totalBytes)) {
        return ACLBLAS_STATUS_ALLOC_FAILED;
    }
    const aclblasStatus_t wsRet = EnsureDefaultWorkspace(args.h, static_cast<size_t>(totalBytes));
    if (wsRet != ACLBLAS_STATUS_SUCCESS) {
        return wsRet;
    }
    uint8_t* ringBuf = static_cast<uint8_t*>(GetEffectiveWorkspace(args.h));
    uint8_t* aPacked = ringBuf + ringStride;
    uint8_t* bPacked = aPacked + aStride;
    const CsyrkxDirectFixpipeTilingData df = BuildDirectFixpipeTiling(args, kSlice, dfNPad, dfN2Pad, useWideRowTile);
    csyrkx_direct_fixpipe_mix_kernel_do(aicCoreNum, args.h->stream, AsMutBytes(args.A), AsMutBytes(args.B), aPacked,
                                        bPacked, ringBuf, reinterpret_cast<uint8_t*>(args.C), df);
    launched = true;
    return ACLBLAS_STATUS_SUCCESS;
}

bool TryLaunchDirectAivPath(const CsyrkxHostArgs& args)
{
    void* stream = args.h->stream;
    if (args.n <= CSYRKX_TINY_N_LIMIT && args.k <= CSYRKX_TINY_K_LIMIT) {
        const CsyrkxDirectTilingData direct = BuildDirectTiling(args);
        const uint32_t blocks = std::min(args.aivCoreNum, std::max(1U, args.n));
        csyrkx_tiny_kernel_do(blocks, stream, AsMutBytes(args.A), AsMutBytes(args.B),
                              reinterpret_cast<uint8_t*>(args.C), direct);
        return true;
    }
    if (args.n <= CSYRKX_SKINNY_N_LIMIT || (args.n <= CSYRKX_TINY_N_LIMIT && args.k <= 384U)) {
        const CsyrkxDirectTilingData direct = BuildDirectTiling(args);
        const uint32_t numPairs = (args.n * (args.n + 1U)) / 2U;
        const uint32_t blocks = std::min(args.aivCoreNum, std::max(1U, numPairs));
        csyrkx_skinny_n_kernel_do(blocks, stream, AsMutBytes(args.A), AsMutBytes(args.B),
                                  reinterpret_cast<uint8_t*>(args.C), direct);
        return true;
    }
    return false;
}

aclblasStatus_t DispatchNonScaleCsyrkx(const CsyrkxHostArgs& args)
{
    if (TryLaunchDirectAivPath(args)) {
        return ACLBLAS_STATUS_SUCCESS;
    }
    bool launchedDf = false;
    const aclblasStatus_t dfSt = TryLaunchDirectFixpipePath(args, launchedDf);
    if (dfSt != ACLBLAS_STATUS_SUCCESS || launchedDf) {
        return dfSt;
    }
    if (args.k <= CSYRKX_BRCB_LOW_K_LIMIT) {
        const CsyrkxDirectTilingData direct = BuildDirectTiling(args);
        csyrkx_brcb_low_k_kernel_do(args.aivCoreNum, args.h->stream, AsMutBytes(args.A), AsMutBytes(args.B),
                                    reinterpret_cast<uint8_t*>(args.C), direct);
        return ACLBLAS_STATUS_SUCCESS;
    }
    return RunCubePipeline(args);
}

aclblasStatus_t LaunchCsyrkxKernel(
    _aclblas_handle* h, aclblasFillMode_t uplo, aclblasOperation_t trans, uint32_t n, uint32_t k,
    const aclblasComplex* alpha, const aclblasComplex* A, uint32_t lda, const aclblasComplex* B, uint32_t ldb,
    const aclblasComplex* beta, aclblasComplex* C, uint32_t ldc)
{
    aclblasComplex alphaVal{0.0F, 0.0F};
    aclblasComplex betaVal{0.0F, 0.0F};
    const aclblasStatus_t readRet = ReadCsyrkxScalars(alpha, beta, alphaVal, betaVal, h->stream);
    if (readRet != ACLBLAS_STATUS_SUCCESS) {
        return readRet;
    }
    const bool skipAlpha = IsComplexZero(alphaVal) || (k == 0U);
    if (C == nullptr) {
        OP_LOGE(OP_TAG, "C must not be nullptr when n > 0");
        return ACLBLAS_STATUS_INVALID_VALUE;
    }
    if (!skipAlpha && (A == nullptr || B == nullptr)) {
        OP_LOGE(OP_TAG, "A and B must not be nullptr when n > 0, k > 0, and alpha != 0");
        return ACLBLAS_STATUS_INVALID_VALUE;
    }
    if (skipAlpha && IsComplexOne(betaVal)) {
        return ACLBLAS_STATUS_SUCCESS;
    }
    const uint32_t aivCoreNum = GetAivCoreCount();
    if (aivCoreNum == 0U) {
        OP_LOGE(OP_TAG, "GetAivCoreCount returned 0");
        return ACLBLAS_STATUS_INTERNAL_ERROR;
    }
    const CsyrkxHostArgs args{
        h, uplo, (trans != ACLBLAS_OP_N), n, k, A, lda, B, ldb, C, ldc, alphaVal, betaVal, IsComplexZero(betaVal),
        aivCoreNum};
    if (skipAlpha) {
        const CsyrkxCombineTilingData combine = BuildCombineTiling(args, 0U, true, 0.0F, 0.0F);
        const CsyrkxDirectTilingData repairTiling = BuildDirectTiling(args);
        const uint32_t combineBlocks = std::min(aivCoreNum, std::max(1U, n));
        csyrkx_combine_kernel_do(
            combineBlocks, h->stream, nullptr, nullptr, reinterpret_cast<uint8_t*>(C), nullptr, nullptr, combine,
            repairTiling);
        return ACLBLAS_STATUS_SUCCESS;
    }
    return DispatchNonScaleCsyrkx(args);
}
} // namespace

// ============================================================================
//  Public API entry
// ============================================================================
extern "C" aclblasStatus_t aclblasCsyrkx(
    aclblasHandle_t handle, aclblasFillMode_t uplo, aclblasOperation_t trans, int n, int k, const aclblasComplex* alpha,
    const aclblasComplex* A, int lda, const aclblasComplex* B, int ldb, const aclblasComplex* beta, aclblasComplex* C,
    int ldc)
{
    if (handle == nullptr) {
        OP_LOGE(OP_TAG, "handle is nullptr");
        return ACLBLAS_STATUS_HANDLE_IS_NULLPTR;
    }

    const aclblasStatus_t checkSt = ValidateCsyrkxEnumsAndDims(uplo, trans, n, k, lda, ldb, ldc, alpha, beta);
    if (checkSt != ACLBLAS_STATUS_SUCCESS) {
        return checkSt;
    }

    if (n == 0) {
        return ACLBLAS_STATUS_SUCCESS;
    }

    return LaunchCsyrkxKernel(
        static_cast<_aclblas_handle*>(handle), uplo, trans, static_cast<uint32_t>(n), static_cast<uint32_t>(k), alpha,
        A, static_cast<uint32_t>(lda), B, static_cast<uint32_t>(ldb), beta, C, static_cast<uint32_t>(ldc));
}
