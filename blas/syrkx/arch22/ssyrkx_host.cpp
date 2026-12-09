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
#include <cmath>
#include <cstdint>

#include "acl/acl.h"
#include "cann_ops_blas.h"
#include "common/helper/aclblas_handle_internal.h"
#include "common/helper/complex_blas3_host_utils.h"
#include "common/helper/host_utils.h"
#include "log/log.h"
#include "ssyrkx_kernel.h"
#include "ssyrkx_tiling_data.h"

namespace {

constexpr const char* SSYRKX_TAG = "aclblasSsyrkx";
constexpr uint32_t SSYRKX_COL_BAND = 8U;
constexpr uint32_t SSYRKX_FLAG_SLOT_BYTES = 32U;

aclblasStatus_t ValidateSsyrkxStructure(
    aclblasHandle_t handle, aclblasFillMode_t uplo, aclblasOperation_t trans, int n, int k,
    const float* alpha, int lda, int ldb, const float* beta, int ldc)
{
    if (handle == nullptr) {
        OP_LOGE(SSYRKX_TAG, "handle is nullptr");
        return ACLBLAS_STATUS_HANDLE_IS_NULLPTR;
    }
    if (uplo != ACLBLAS_UPPER && uplo != ACLBLAS_LOWER) {
        OP_LOGE(SSYRKX_TAG, "invalid uplo=%d", static_cast<int>(uplo));
        return ACLBLAS_STATUS_INVALID_ENUM;
    }
    if (trans != ACLBLAS_OP_N && trans != ACLBLAS_OP_T && trans != ACLBLAS_OP_C) {
        OP_LOGE(SSYRKX_TAG, "invalid trans=%d", static_cast<int>(trans));
        return ACLBLAS_STATUS_INVALID_ENUM;
    }
    if (n < 0 || k < 0) {
        OP_LOGE(SSYRKX_TAG, "negative dimension n=%d k=%d", n, k);
        return ACLBLAS_STATUS_INVALID_VALUE;
    }
    const int minLd = std::max(1, (trans == ACLBLAS_OP_N) ? n : k);
    if (lda < minLd) {
        OP_LOGE(SSYRKX_TAG, "invalid lda=%d, expected >= %d", lda, minLd);
        return ACLBLAS_STATUS_INVALID_VALUE;
    }
    if (ldb < minLd) {
        OP_LOGE(SSYRKX_TAG, "invalid ldb=%d, expected >= %d", ldb, minLd);
        return ACLBLAS_STATUS_INVALID_VALUE;
    }
    if (ldc < std::max(1, n)) {
        OP_LOGE(SSYRKX_TAG, "invalid ldc=%d, expected >= %d", ldc, std::max(1, n));
        return ACLBLAS_STATUS_INVALID_VALUE;
    }
    if (alpha == nullptr || beta == nullptr) {
        OP_LOGE(SSYRKX_TAG, "alpha or beta is nullptr");
        return ACLBLAS_STATUS_INVALID_VALUE;
    }
    return ACLBLAS_STATUS_SUCCESS;
}

float ComputeSafeAccThreshold(float alphaVal, float betaVal)
{
    if (!std::isfinite(alphaVal) || !std::isfinite(betaVal) ||
        std::fabs(alphaVal) > 1.0e5F || std::fabs(betaVal) > 1.0e5F) {
        return -1.0F;
    }
    const float absAlpha = std::fabs(alphaVal);
    if (absAlpha <= 1.0F) {
        return 1.0e33F;
    }
    const float denom = (absAlpha > 1.0F) ? absAlpha : 1.0F;
    return std::max(1.0e15F, 1.0e33F / denom);
}

bool ShouldUseSmallDirectAiv(uint32_t nU, uint32_t kU)
{
    return (kU > 0U && kU <= 64U && nU <= 128U);
}

bool ShouldUseThinKAiv(uint32_t nU, uint32_t kU, float alphaVal, float betaVal)
{
    if (!(kU > 0U && kU <= 6U && nU > 128U && nU <= 2304U &&
          alphaVal == 1.0F && betaVal == 1.0F)) {
        return false;
    }
    const uint32_t aivCount = GetAivCoreCount();
    if (aivCount == 0U) {
        return false;
    }
    const uint32_t maxCw = CeilDiv(nU, 2U * aivCount);
    return (maxCw <= 32U);
}

bool ShouldUseMixFused(uint32_t nU, uint32_t kU, uint32_t ldaU, uint32_t ldbU)
{
    if (!(kU > 0U && kU <= 128U && nU > 128U && nU <= 2304U && ldaU <= 65535U && ldbU <= 65535U)) {
        return false;
    }
    const uint32_t maxUnits = std::min(GetAicCoreCount(), GetAivCoreCount() / 2U);
    if (maxUnits == 0U) {
        return false;
    }
    const uint32_t bandW = CeilDiv(nU, 2U * maxUnits);
    return (bandW <= SSYRKX_MIX_TILE_M);
}

bool ShouldTransposeABForCube(uint32_t nU, uint32_t kU, bool isTrans)
{
    return isTrans && nU > 2304U && kU <= 64U && ((kU % 8U) != 0U);
}

uint32_t DirectRowTileForK(uint32_t kU)
{
    if (kU <= 16U) {
        return 512U;
    }
    if (kU <= 32U) {
        return 256U;
    }
    return 128U;
}

struct SsyrkxDirectArgs {
    aclblasFillMode_t uplo;
    aclblasOperation_t trans;
    uint32_t n;
    uint32_t k;
    float alpha;
    const float* aPtr;
    uint32_t lda;
    const float* bPtr;
    uint32_t ldb;
    float beta;
    float* cPtr;
    uint32_t ldc;
};

SsyrkxDirectTilingData BuildDirectTilingData(
    const SsyrkxDirectArgs& args, uint32_t rowTile, uint32_t colBand)
{
    SsyrkxDirectTilingData tiling{};
    tiling.n = args.n;
    tiling.k = args.k;
    tiling.lda = args.lda;
    tiling.ldb = args.ldb;
    tiling.ldc = args.ldc;
    tiling.uploMode = (args.uplo == ACLBLAS_UPPER) ? SSYRKX_UPLO_UPPER : SSYRKX_UPLO_LOWER;
    tiling.rowTile = rowTile;
    tiling.colBand = colBand;
    tiling.alpha = args.alpha;
    tiling.beta = args.beta;
    tiling.safeAccThresh = ComputeSafeAccThreshold(args.alpha, args.beta);
    tiling.safeCThresh = ComputeSafeAccThreshold(args.beta, args.alpha);
    return tiling;
}

aclblasStatus_t LaunchSsyrkxDirect(_aclblas_handle* h, const SsyrkxDirectArgs& args)
{
    const uint32_t aivCount = GetAivCoreCount();
    if (aivCount == 0U) {
        OP_LOGE(SSYRKX_TAG, "GetAivCoreCount returned 0");
        return ACLBLAS_STATUS_INTERNAL_ERROR;
    }
    const uint32_t colBand = (args.n <= 4U) ? args.n : 4U;
    const uint32_t usedCores =
        (args.n <= 4U) ? 1U : std::max<uint32_t>(1U, std::min<uint32_t>(aivCount, CeilDiv(args.n, colBand)));
    const SsyrkxDirectTilingData tiling =
        BuildDirectTilingData(args, std::min<uint32_t>(args.n, DirectRowTileForK(args.k)), colBand);

    aclError err = ssyrkx_direct_launch(
        usedCores, h->stream,
        reinterpret_cast<uint8_t*>(const_cast<float*>(args.aPtr)),
        reinterpret_cast<uint8_t*>(const_cast<float*>(args.bPtr)),
        reinterpret_cast<uint8_t*>(args.cPtr),
        tiling, args.trans != ACLBLAS_OP_N);
    if (err != ACL_SUCCESS) {
        OP_LOGE(SSYRKX_TAG, "ssyrkx_direct_launch failed, err=%d", static_cast<int>(err));
        return ACLBLAS_STATUS_EXECUTION_FAILED;
    }
    return ACLBLAS_STATUS_SUCCESS;
}

aclblasStatus_t LaunchSsyrkxThinK(_aclblas_handle* h, const SsyrkxDirectArgs& args)
{
    const uint32_t aivCount = GetAivCoreCount();
    if (aivCount == 0U) {
        OP_LOGE(SSYRKX_TAG, "GetAivCoreCount returned 0");
        return ACLBLAS_STATUS_INTERNAL_ERROR;
    }
    const SsyrkxDirectTilingData tiling = BuildDirectTilingData(args, 1152U, 2U * aivCount);

    aclError err = ssyrkx_thin_k_launch(
        aivCount, h->stream,
        reinterpret_cast<uint8_t*>(const_cast<float*>(args.aPtr)),
        reinterpret_cast<uint8_t*>(const_cast<float*>(args.bPtr)),
        reinterpret_cast<uint8_t*>(args.cPtr),
        tiling, args.trans != ACLBLAS_OP_N);
    if (err != ACL_SUCCESS) {
        OP_LOGE(SSYRKX_TAG, "ssyrkx_thin_k_launch failed, err=%d", static_cast<int>(err));
        return ACLBLAS_STATUS_EXECUTION_FAILED;
    }
    return ACLBLAS_STATUS_SUCCESS;
}

struct MixWorkspaceLayout {
    uint32_t unitSlotFloats = 0U;
    uint64_t aTOff = 0U;
    uint64_t bTOff = 0U;
    uint64_t flagOff = 0U;
    uint64_t totalBytes = 0U;
};

bool ComputeMixWorkspaceLayout(
    uint32_t unitNum, uint32_t nU, uint32_t kU, uint32_t abLd, bool isTrans, MixWorkspaceLayout& out)
{
    // Both UPPER and LOWER use <=3 chunks with max stride 1152 floats (4608B, non-pow2).
    // Add +384 float stagger reserve and avoid 4KB multiples to prevent 20-way L2 set conflicts.
    const uint32_t maxBandCols = CeilDiv(nU, 2U * unitNum);
    out.unitSlotFloats = 3U * CeilAlign<uint32_t>(maxBandCols * 1152U, 128U) + 384U;
    if ((out.unitSlotFloats & 1023U) == 0U) {
        out.unitSlotFloats += 128U;
    }
    uint64_t ringBytes = 0U;
    if (!CBlas3TryMulU64(static_cast<uint64_t>(unitNum),
                         static_cast<uint64_t>(out.unitSlotFloats) * sizeof(float), &ringBytes) ||
        !CBlas3TryAlignGm(ringBytes, &ringBytes)) {
        return false;
    }
    uint64_t abBytes = 0U;
    if (isTrans && (!CBlas3TryMulU64(abLd, kU, &abBytes) ||
                    !CBlas3TryMulU64(abBytes, sizeof(float), &abBytes) ||
                    !CBlas3TryAlignGm(abBytes, &abBytes))) {
        return false;
    }
    uint64_t flagBytes = 0U;
    if (!CBlas3TryMulU64(static_cast<uint64_t>(2U * unitNum), SSYRKX_FLAG_SLOT_BYTES, &flagBytes) ||
        !CBlas3TryAlignGm(flagBytes, &flagBytes)) {
        return false;
    }
    out.totalBytes = ringBytes;
    out.aTOff = out.totalBytes;
    if (isTrans && !CBlas3TryAddU64(out.totalBytes, abBytes, &out.totalBytes)) {
        return false;
    }
    out.bTOff = out.totalBytes;
    if (isTrans && !CBlas3TryAddU64(out.totalBytes, abBytes, &out.totalBytes)) {
        return false;
    }
    out.flagOff = out.totalBytes;
    return CBlas3TryAddU64(out.totalBytes, flagBytes, &out.totalBytes);
}

SsyrkxMixTilingData BuildMixTilingData(
    const SsyrkxDirectArgs& args, uint32_t unitNum, uint32_t abLd,
    uint32_t rowTile, const MixWorkspaceLayout& layout)
{
    SsyrkxMixTilingData tiling{};
    tiling.n = args.n;
    tiling.k = args.k;
    tiling.lda = args.lda;
    tiling.ldb = args.ldb;
    tiling.ldc = args.ldc;
    tiling.abLd = abLd;
    tiling.uploMode = (args.uplo == ACLBLAS_UPPER) ? SSYRKX_UPLO_UPPER : SSYRKX_UPLO_LOWER;
    tiling.isTrans = (args.trans != ACLBLAS_OP_N) ? 1U : 0U;
    tiling.bandW = 2U * unitNum;
    tiling.slotsPerUnit = layout.unitSlotFloats;
    tiling.unitNum = unitNum;
    tiling.rowTile = rowTile;
    tiling.aTOff = layout.aTOff;
    tiling.bTOff = layout.bTOff;
    tiling.flagOff = layout.flagOff;
    tiling.alpha = args.alpha;
    tiling.beta = args.beta;
    tiling.safeAccThresh = ComputeSafeAccThreshold(args.alpha, args.beta);
    tiling.safeCThresh = ComputeSafeAccThreshold(args.beta, args.alpha);
    return tiling;
}

aclblasStatus_t LaunchSsyrkxMix(_aclblas_handle* h, const SsyrkxDirectArgs& args)
{
    const uint32_t unitNum = std::min(GetAicCoreCount(), GetAivCoreCount() / 2U);
    if (unitNum == 0U) {
        OP_LOGE(SSYRKX_TAG, "no AIC/AIV mix units available");
        return ACLBLAS_STATUS_INTERNAL_ERROR;
    }
    void* syncAddress = nullptr;
    if (aclrtGetHardwareSyncAddr(&syncAddress) != ACL_SUCCESS || syncAddress == nullptr) {
        OP_LOGE(SSYRKX_TAG, "aclrtGetHardwareSyncAddr failed");
        return ACLBLAS_STATUS_EXECUTION_FAILED;
    }

    const bool isTrans = (args.trans != ACLBLAS_OP_N);
    const uint32_t abLd = CeilAlign<uint32_t>(args.n + ((args.uplo == ACLBLAS_LOWER) ? 128U : 0U), 128U);
    const uint32_t maxRowTile = (args.k <= 32U || args.k > 64U) ? 128U : 64U;
    const uint32_t balancedTile = CeilAlign<uint32_t>(CeilDiv(args.n, unitNum), 16U);
    const uint32_t rowTile = std::max<uint32_t>(16U, std::min<uint32_t>(maxRowTile, balancedTile));

    MixWorkspaceLayout layout;
    if (!ComputeMixWorkspaceLayout(unitNum, args.n, args.k, abLd, isTrans, layout)) {
        return ACLBLAS_STATUS_ALLOC_FAILED;
    }
    aclblasStatus_t ret = EnsureDefaultWorkspace(h, static_cast<size_t>(layout.totalBytes));
    if (ret != ACLBLAS_STATUS_SUCCESS) {
        return ret;
    }
    uint8_t* ws = static_cast<uint8_t*>(GetEffectiveWorkspace(h));
    if (ws == nullptr) {
        OP_LOGE(SSYRKX_TAG, "GetEffectiveWorkspace returned nullptr");
        return ACLBLAS_STATUS_INTERNAL_ERROR;
    }

    const SsyrkxMixTilingData tiling = BuildMixTilingData(args, unitNum, abLd, rowTile, layout);
    aclError err = ssyrkx_mix_launch(
        unitNum, h->stream,
        reinterpret_cast<uint8_t*>(const_cast<float*>(args.aPtr)),
        reinterpret_cast<uint8_t*>(const_cast<float*>(args.bPtr)),
        reinterpret_cast<uint8_t*>(args.cPtr), ws, tiling, reinterpret_cast<uint64_t>(syncAddress));
    if (err != ACL_SUCCESS) {
        OP_LOGE(SSYRKX_TAG, "ssyrkx_mix_launch failed, err=%d", static_cast<int>(err));
        return ACLBLAS_STATUS_EXECUTION_FAILED;
    }
    return ACLBLAS_STATUS_SUCCESS;
}

bool AppendTransposeWorkspaceOffsets(
    uint32_t kU, uint32_t abLd, uint32_t transposeCores,
    uint64_t& totalBytes, uint64_t& aTOff, uint64_t& bTOff, uint64_t& flagOff)
{
    uint64_t abBytes = 0U;
    if (!CBlas3TryMulU64(abLd, kU, &abBytes) ||
        !CBlas3TryMulU64(abBytes, sizeof(float), &abBytes) ||
        !CBlas3TryAlignGm(abBytes, &abBytes)) {
        OP_LOGE(SSYRKX_TAG, "transpose workspace overflows 64 bits");
        return false;
    }
    uint64_t flagBytes = 0U;
    if (!CBlas3TryAlignGm(static_cast<uint64_t>(transposeCores) * SSYRKX_FLAG_SLOT_BYTES, &flagBytes)) {
        return false;
    }
    aTOff = totalBytes;
    if (!CBlas3TryAddU64(totalBytes, abBytes, &totalBytes)) {
        return false;
    }
    bTOff = totalBytes;
    if (!CBlas3TryAddU64(totalBytes, abBytes, &totalBytes)) {
        return false;
    }
    flagOff = totalBytes;
    return CBlas3TryAddU64(totalBytes, flagBytes, &totalBytes);
}

aclblasStatus_t PrepareSsyrkxWorkspace(
    _aclblas_handle* h, uint32_t nU, uint32_t kU, uint32_t tempLd,
    bool needTransposeAB, uint32_t abLd, uint32_t transposeCores,
    uint8_t*& tempBuf, uint8_t*& aTBuf, uint8_t*& bTBuf, uint8_t*& flagBuf)
{
    uint64_t totalBytes = 0U;
    if (!CBlas3TryMulU64(tempLd, nU, &totalBytes) ||
        !CBlas3TryMulU64(totalBytes, sizeof(float), &totalBytes) ||
        !CBlas3TryAlignGm(totalBytes, &totalBytes)) {
        OP_LOGE(SSYRKX_TAG, "workspace size overflows 64 bits");
        return ACLBLAS_STATUS_ALLOC_FAILED;
    }

    uint64_t aTOff = 0U;
    uint64_t bTOff = 0U;
    uint64_t flagOff = 0U;
    if (needTransposeAB &&
        !AppendTransposeWorkspaceOffsets(kU, abLd, transposeCores, totalBytes, aTOff, bTOff, flagOff)) {
        return ACLBLAS_STATUS_ALLOC_FAILED;
    }
    aclblasStatus_t ret = EnsureDefaultWorkspace(h, static_cast<size_t>(totalBytes));
    if (ret != ACLBLAS_STATUS_SUCCESS) {
        return ret;
    }
    uint8_t* base = static_cast<uint8_t*>(GetEffectiveWorkspace(h));
    if (base == nullptr) {
        OP_LOGE(SSYRKX_TAG, "GetEffectiveWorkspace returned nullptr");
        return ACLBLAS_STATUS_INTERNAL_ERROR;
    }
    tempBuf = base;
    if (needTransposeAB) {
        aTBuf = base + aTOff;
        bTBuf = base + bTOff;
        flagBuf = base + flagOff;
    }
    return ACLBLAS_STATUS_SUCCESS;
}

aclblasStatus_t LaunchSsyrkxGemm(
    _aclblas_handle* h, aclblasFillMode_t uplo, bool gemmIsTrans,
    uint32_t nU, uint32_t kU, uint32_t ldaU, uint32_t ldbU, uint32_t tempLd,
    uint8_t* aPtr, uint8_t* bPtr, uint8_t* tempBuf)
{
    const uint32_t aicCount = GetAicCoreCount();
    if (aicCount == 0U) {
        OP_LOGE(SSYRKX_TAG, "GetAicCoreCount returned 0");
        return ACLBLAS_STATUS_INTERNAL_ERROR;
    }

    SsyrkxGemmTilingData tiling{};
    tiling.n = nU;
    tiling.k = kU;
    tiling.lda = ldaU;
    tiling.ldb = ldbU;
    tiling.tempLd = tempLd;
    tiling.uploMode = (uplo == ACLBLAS_UPPER) ? SSYRKX_UPLO_UPPER : SSYRKX_UPLO_LOWER;
    tiling.mBlocks = CeilDiv(nU, SSYRKX_TILE_M);
    tiling.nBlocks = CeilDiv(nU, SSYRKX_TILE_N);

    const uint64_t triTiles = (static_cast<uint64_t>(tiling.mBlocks) * (tiling.mBlocks + 1U)) / 2U;
    const uint32_t usedAic = std::max<uint32_t>(1U, static_cast<uint32_t>(std::min<uint64_t>(triTiles, aicCount)));

    // issue #1804: check each K-chunk launch status and abort before combine on failure
    const uint32_t stepK = SSYRKX_SINGLE_K;
    for (uint32_t kBase = 0U; kBase < kU; kBase += stepK) {
        tiling.kBase = kBase;
        tiling.kCount = std::min(stepK, kU - kBase);
        tiling.enAtomic = (kBase == 0U) ? 0U : 1U;
        aclError err = ssyrkx_gemm_launch(usedAic, h->stream, bPtr, aPtr, tempBuf, tiling, gemmIsTrans);
        if (err != ACL_SUCCESS) {
            OP_LOGE(SSYRKX_TAG, "ssyrkx_gemm_launch failed at kBase=%u, err=%d", kBase, static_cast<int>(err));
            return ACLBLAS_STATUS_EXECUTION_FAILED;
        }
    }
    return ACLBLAS_STATUS_SUCCESS;
}

aclblasStatus_t LaunchSsyrkxCubeStage(
    _aclblas_handle* h, const SsyrkxDirectArgs& args, uint32_t aivCount,
    uint32_t& tempLd, uint32_t& transposeCores, uint8_t*& tempBuf, uint8_t*& flagBuf)
{
    const bool isTrans = (args.trans != ACLBLAS_OP_N);
    const bool useTransposeAB = ShouldTransposeABForCube(args.n, args.k, isTrans);
    const uint32_t abLd = CeilAlign<uint32_t>(args.n, 8U);
    const uint32_t transposeRowTile = (args.k <= 32U) ? 256U : 128U;
    const uint32_t transposeTasks = 2U * CeilDiv(args.n, transposeRowTile);
    transposeCores = useTransposeAB ? std::max<uint32_t>(1U, std::min<uint32_t>(aivCount, transposeTasks)) : 0U;
    tempLd = CeilAlign<uint32_t>(args.n, SSYRKX_TEMP_ALIGN);

    uint8_t* aTBuf = nullptr;
    uint8_t* bTBuf = nullptr;
    aclblasStatus_t ret = PrepareSsyrkxWorkspace(
        h, args.n, args.k, tempLd, useTransposeAB, abLd, transposeCores, tempBuf, aTBuf, bTBuf, flagBuf);
    if (ret != ACLBLAS_STATUS_SUCCESS) {
        return ret;
    }

    uint8_t* gemmAPtr = reinterpret_cast<uint8_t*>(const_cast<float*>(args.aPtr));
    uint8_t* gemmBPtr = reinterpret_cast<uint8_t*>(const_cast<float*>(args.bPtr));
    uint32_t gemmLda = args.lda;
    uint32_t gemmLdb = args.ldb;
    bool gemmIsTrans = isTrans;
    if (useTransposeAB) {
        SsyrkxTransposeTilingData transTiling{args.n, args.k, args.lda, args.ldb, abLd, transposeRowTile};
        aclError terr = ssyrkx_transpose_ab_launch(
            transposeCores, h->stream, gemmAPtr, gemmBPtr, aTBuf, bTBuf, flagBuf, transTiling);
        if (terr != ACL_SUCCESS) {
            OP_LOGE(SSYRKX_TAG, "ssyrkx_transpose_ab_launch failed, err=%d", static_cast<int>(terr));
            return ACLBLAS_STATUS_EXECUTION_FAILED;
        }
        gemmAPtr = aTBuf;
        gemmBPtr = bTBuf;
        gemmLda = abLd;
        gemmLdb = abLd;
        gemmIsTrans = false;
    }
    return LaunchSsyrkxGemm(
        h, args.uplo, gemmIsTrans, args.n, args.k, gemmLda, gemmLdb, tempLd, gemmAPtr, gemmBPtr, tempBuf);
}

aclblasStatus_t LaunchSsyrkxCombineStage(
    _aclblas_handle* h, const SsyrkxDirectArgs& args, uint32_t aivCount,
    bool hasTemp, uint32_t tempLd, uint32_t transposeCores, uint8_t* tempBuf, uint8_t* flagBuf)
{
    const uint32_t bandCols = (args.n < 16U) ? std::max<uint32_t>(1U, args.n) : SSYRKX_COL_BAND;
    const uint32_t numBands = (args.n + bandCols - 1U) / bandCols;
    const uint32_t combineCores = std::max<uint32_t>(1U, std::min<uint32_t>(aivCount, numBands));

    SsyrkxCombineTilingData combineTiling{};
    combineTiling.n = args.n;
    combineTiling.k = args.k;
    combineTiling.lda = args.lda;
    combineTiling.ldb = args.ldb;
    combineTiling.ldc = args.ldc;
    combineTiling.tempLd = tempLd;
    combineTiling.uploMode = (args.uplo == ACLBLAS_UPPER) ? SSYRKX_UPLO_UPPER : SSYRKX_UPLO_LOWER;
    combineTiling.isTrans = (args.trans != ACLBLAS_OP_N) ? 1U : 0U;
    combineTiling.hasTemp = hasTemp ? 1U : 0U;
    combineTiling.flagCount = transposeCores;
    combineTiling.alpha = args.alpha;
    combineTiling.beta = args.beta;
    combineTiling.safeTempThresh = ComputeSafeAccThreshold(args.alpha, args.beta);

    aclError err = ssyrkx_combine_launch(
        combineCores, h->stream,
        reinterpret_cast<uint8_t*>(const_cast<float*>(args.aPtr)),
        reinterpret_cast<uint8_t*>(const_cast<float*>(args.bPtr)),
        tempBuf, reinterpret_cast<uint8_t*>(args.cPtr), flagBuf, combineTiling);
    if (err != ACL_SUCCESS) {
        OP_LOGE(SSYRKX_TAG, "ssyrkx_combine_launch failed, err=%d", static_cast<int>(err));
        return ACLBLAS_STATUS_EXECUTION_FAILED;
    }
    return ACLBLAS_STATUS_SUCCESS;
}

aclblasStatus_t RunSsyrkxNpu(_aclblas_handle* h, const SsyrkxDirectArgs& args)
{
    const bool hasTemp = (args.k > 0U && args.alpha != 0.0F);
    if (!hasTemp && args.beta == 1.0F) {
        return ACLBLAS_STATUS_SUCCESS;
    }
    if (hasTemp && ShouldUseSmallDirectAiv(args.n, args.k)) {
        return LaunchSsyrkxDirect(h, args);
    }
    if (hasTemp && ShouldUseThinKAiv(args.n, args.k, args.alpha, args.beta)) {
        return LaunchSsyrkxThinK(h, args);
    }
    if (hasTemp && ShouldUseMixFused(args.n, args.k, args.lda, args.ldb)) {
        return LaunchSsyrkxMix(h, args);
    }

    const uint32_t aivCount = GetAivCoreCount();
    if (aivCount == 0U) {
        OP_LOGE(SSYRKX_TAG, "GetAivCoreCount returned 0");
        return ACLBLAS_STATUS_INTERNAL_ERROR;
    }
    uint32_t tempLd = SSYRKX_TEMP_ALIGN;
    uint32_t transposeCores = 0U;
    uint8_t* tempBuf = nullptr;
    uint8_t* flagBuf = nullptr;
    if (hasTemp) {
        aclblasStatus_t ret = LaunchSsyrkxCubeStage(h, args, aivCount, tempLd, transposeCores, tempBuf, flagBuf);
        if (ret != ACLBLAS_STATUS_SUCCESS) {
            return ret;
        }
    }
    return LaunchSsyrkxCombineStage(h, args, aivCount, hasTemp, tempLd, transposeCores, tempBuf, flagBuf);
}

} // namespace

extern "C" {
aclblasStatus_t aclblasSsyrkx(
    aclblasHandle_t handle, aclblasFillMode_t uplo, aclblasOperation_t trans, int n, int k,
    const float* alpha, const float* A, int lda, const float* B, int ldb,
    const float* beta, float* C, int ldc)
{
    aclblasStatus_t status = ValidateSsyrkxStructure(handle, uplo, trans, n, k, alpha, lda, ldb, beta, ldc);
    if (status != ACLBLAS_STATUS_SUCCESS) {
        return status;
    }
    if (n == 0) {
        return ACLBLAS_STATUS_SUCCESS;
    }

    auto* h = static_cast<_aclblas_handle*>(handle);
    float alphaVal = 0.0F;
    float betaVal = 0.0F;
    status = ReadScalarFromHostOrDevice(alpha, h->stream, alphaVal);
    if (status != ACLBLAS_STATUS_SUCCESS) {
        OP_LOGE(SSYRKX_TAG, "failed to read alpha");
        return status;
    }
    status = ReadScalarFromHostOrDevice(beta, h->stream, betaVal);
    if (status != ACLBLAS_STATUS_SUCCESS) {
        OP_LOGE(SSYRKX_TAG, "failed to read beta");
        return status;
    }

    if (C == nullptr) {
        OP_LOGE(SSYRKX_TAG, "C is nullptr");
        return ACLBLAS_STATUS_INVALID_VALUE;
    }
    if (k > 0 && alphaVal != 0.0F && (A == nullptr || B == nullptr)) {
        OP_LOGE(SSYRKX_TAG, "A or B is nullptr when k > 0 and alpha != 0");
        return ACLBLAS_STATUS_INVALID_VALUE;
    }

    const SsyrkxDirectArgs args{
        uplo, trans, static_cast<uint32_t>(n), static_cast<uint32_t>(k), alphaVal,
        A, static_cast<uint32_t>(lda), B, static_cast<uint32_t>(ldb),
        betaVal, C, static_cast<uint32_t>(ldc)};
    return RunSsyrkxNpu(h, args);
}
} // extern "C"
