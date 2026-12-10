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

#include "cann_ops_blas.h"
#include "cann_ops_blas_common.h"
#include "common/helper/aclblas_handle_internal.h"
#include "common/helper/dtype_cast.h"
#include "common/helper/host_utils.h"
#include "gemm_batched_kernel.h"
#include "gemm_batched_tiling_data.h"
#include "log/log.h"

namespace {

constexpr uint32_t kSplitKTile = 128;

inline GM_ADDR AsGmAddr(const void* ptr) { return reinterpret_cast<GM_ADDR>(const_cast<void*>(ptr)); }

inline bool IsValidOp(aclblasOperation_t op) { return op == ACLBLAS_OP_N || op == ACLBLAS_OP_T || op == ACLBLAS_OP_C; }

inline uint64_t CeilDiv64(uint64_t a, uint64_t b) { return (b == 0ULL) ? 0ULL : ((a + b - 1ULL) / b); }

inline uint32_t CeilDiv32(uint32_t a, uint32_t b) { return (b == 0U) ? 0U : ((a + b - 1U) / b); }

inline uint64_t AlignUp512(uint64_t bytes) { return ((bytes + 511ULL) / 512ULL) * 512ULL; }

inline uint32_t CachedAicCores(_aclblas_handle* h)
{
    if (h->cgemm_aic_cores == 0U) {
        h->cgemm_aic_cores = GetAicCoreCount();
    }
    return h->cgemm_aic_cores;
}

inline uint32_t CachedAivCores(_aclblas_handle* h)
{
    if (h->cgemm_aiv_cores == 0U) {
        h->cgemm_aiv_cores = GetAivCoreCount();
    }
    return h->cgemm_aiv_cores;
}

inline aclblasStatus_t ValidateDimsAndLds(
    const char* apiName, aclblasHandle_t handle, aclblasOperation_t transa, aclblasOperation_t transb, int m, int n,
    int k, int lda, int ldb, int ldc, int batchCount)
{
    if (handle == nullptr) {
        OP_LOGE(apiName, "handle is nullptr");
        return ACLBLAS_STATUS_HANDLE_IS_NULLPTR;
    }
    if (!IsValidOp(transa) || !IsValidOp(transb)) {
        OP_LOGE(apiName, "invalid transa=%d or transb=%d", static_cast<int>(transa), static_cast<int>(transb));
        return ACLBLAS_STATUS_INVALID_ENUM;
    }
    if (m < 0 || n < 0 || k < 0) {
        OP_LOGE(apiName, "invalid dims m=%d n=%d k=%d", m, n, k);
        return ACLBLAS_STATUS_INVALID_VALUE;
    }
    const int minLda = std::max(1, (transa != ACLBLAS_OP_N) ? k : m);
    const int minLdb = std::max(1, (transb != ACLBLAS_OP_N) ? n : k);
    const int minLdc = std::max(1, m);
    if (lda < minLda || ldb < minLdb || ldc < minLdc) {
        OP_LOGE(
            apiName, "invalid ld: lda=%d(min %d) ldb=%d(min %d) ldc=%d(min %d)", lda, minLda, ldb, minLdb, ldc, minLdc);
        return ACLBLAS_STATUS_INVALID_VALUE;
    }
    if (batchCount < 0) {
        OP_LOGE(apiName, "invalid batchCount=%d", batchCount);
        return ACLBLAS_STATUS_INVALID_VALUE;
    }
    return ACLBLAS_STATUS_SUCCESS;
}

template <typename ScalarT, typename PtrT, typename DecodeFn>
aclblasStatus_t ValidateScalarsAndArrays(
    const char* apiName, int m, int n, int k, const ScalarT* alpha, const PtrT* const Aarray[],
    const PtrT* const Barray[], const ScalarT* beta, PtrT* const Carray[], int batchCount, aclrtStream stream,
    DecodeFn decodeScalar, float& alphaVal, float& betaVal, bool& quickReturn, bool& scaleOnly)
{
    quickReturn = false;
    scaleOnly = false;
    if (alpha == nullptr || beta == nullptr) {
        OP_LOGE(apiName, "alpha or beta is nullptr");
        return ACLBLAS_STATUS_INVALID_VALUE;
    }
    if (batchCount == 0 || m == 0 || n == 0) {
        quickReturn = true;
        return ACLBLAS_STATUS_SUCCESS;
    }
    // issue #1810: probe alpha/beta via the shared helper in host_utils.h.
    ScalarT alphaRaw{};
    ScalarT betaRaw{};
    const aclblasStatus_t st = ResolveAlphaBetaHost(stream, apiName, alpha, beta, alphaRaw, betaRaw);
    if (st != ACLBLAS_STATUS_SUCCESS) {
        return st;
    }
    alphaVal = decodeScalar(alphaRaw);
    betaVal = decodeScalar(betaRaw);
    if (Carray == nullptr) {
        OP_LOGE(apiName, "Carray is nullptr");
        return ACLBLAS_STATUS_INVALID_VALUE;
    }
    if (k == 0 || alphaVal == 0.0f) {
        quickReturn = (betaVal == 1.0f);
        scaleOnly = !quickReturn;
        return ACLBLAS_STATUS_SUCCESS;
    }
    if (Aarray == nullptr || Barray == nullptr) {
        OP_LOGE(apiName, "Aarray or Barray is nullptr");
        return ACLBLAS_STATUS_INVALID_VALUE;
    }
    return ACLBLAS_STATUS_SUCCESS;
}

struct ProfileCand {
    uint32_t id;
    uint32_t h;
    uint32_t w;
    int minN;
    int minM;
};

inline uint32_t PickBestProfileByCost(
    const ProfileCand* cands, uint32_t count, int m, int n, int batchCount, uint32_t aicCores, uint64_t bwMult,
    uint32_t fallbackIdx, uint32_t& tileH, uint32_t& tileW)
{
    uint32_t bestIdx = fallbackIdx;
    uint64_t bestScore = std::numeric_limits<uint64_t>::max();
    for (uint32_t i = 0; i < count; ++i) {
        if (n <= cands[i].minN || m <= cands[i].minM) {
            continue;
        }
        const uint64_t r = CeilDiv64(static_cast<uint64_t>(n), cands[i].h);
        const uint64_t c = CeilDiv64(static_cast<uint64_t>(m), cands[i].w);
        const uint64_t waves = CeilDiv64(r * c * static_cast<uint64_t>(batchCount), aicCores);
        const uint64_t score = waves * cands[i].h * cands[i].w + waves * (cands[i].h + cands[i].w) * bwMult;
        if (score < bestScore) {
            bestScore = score;
            bestIdx = i;
        }
    }
    tileH = cands[bestIdx].h;
    tileW = cands[bestIdx].w;
    return cands[bestIdx].id;
}

inline bool TryPickDualLargeProfile(
    int m, int n, int batchCount, uint32_t aicCores, uint32_t idWide, uint32_t idTall, uint32_t& outId, uint32_t& tileH,
    uint32_t& tileW)
{
    const uint64_t tWide = CeilDiv64(static_cast<uint64_t>(n), 128ULL) * CeilDiv64(static_cast<uint64_t>(m), 256ULL) *
                           static_cast<uint64_t>(batchCount);
    const uint64_t tTall = CeilDiv64(static_cast<uint64_t>(n), 256ULL) * CeilDiv64(static_cast<uint64_t>(m), 128ULL) *
                           static_cast<uint64_t>(batchCount);
    if (tWide < aicCores && tTall < aicCores) {
        return false;
    }
    if (CeilDiv64(tWide, aicCores) <= CeilDiv64(tTall, aicCores)) {
        tileH = 128;
        tileW = 256;
        outId = idWide;
    } else {
        tileH = 256;
        tileW = 128;
        outId = idTall;
    }
    return true;
}

inline uint32_t ChooseSgemmProfile(
    int m, int n, int k, int batchCount, uint32_t aicCores, bool isMix, uint32_t& tileH, uint32_t& tileW)
{
    if (m <= 32 && n <= 32) {
        tileH = 32;
        tileW = 32;
        return 4;
    }
    if (!isMix && k <= 32 && m >= 512 && n >= 512) {
        tileH = 128;
        tileW = 128;
        return 7;
    }
    uint32_t dualId = 0;
    if (!isMix && k <= 64 && m >= 512 && n >= 512 &&
        TryPickDualLargeProfile(m, n, batchCount, aicCores, 5U, 6U, dualId, tileH, tileW)) {
        return dualId;
    }
    static constexpr ProfileCand kCands[4] = {
        {0, 128, 128, 64, 64},
        {1, 128, 64, 64, 0},
        {2, 64, 128, 0, 64},
        {3, 64, 64, 0, 0},
    };
    const uint64_t bwMult = 16ULL + static_cast<uint64_t>(std::min(k, 256)) / 4ULL;
    return PickBestProfileByCost(kCands, 4U, m, n, batchCount, aicCores, bwMult, 3U, tileH, tileW);
}

inline bool TryChooseHgemmSpecialProfile(
    int m, int n, int k, int batchCount, uint32_t aicCores, bool isMix, uint32_t& outId, uint32_t& tileH,
    uint32_t& tileW)
{
    if (m <= 32 && n <= 32) {
        tileH = 32;
        tileW = 32;
        outId = 6;
        return true;
    }
    if (!isMix && k <= 32 && m >= 512 && n >= 512) {
        const uint64_t t9 = CeilDiv64(static_cast<uint64_t>(n), 128ULL) * CeilDiv64(static_cast<uint64_t>(m), 256ULL) *
                            static_cast<uint64_t>(batchCount);
        if (t9 >= aicCores) {
            tileH = 128;
            tileW = 256;
            outId = 9;
            return true;
        }
    }
    const uint32_t skinnyMinTiles = std::max(1U, (aicCores * 3U) / 5U);
    if (n <= 64 && m >= 512 &&
        CeilDiv64(static_cast<uint64_t>(m), 256ULL) * static_cast<uint64_t>(batchCount) >= skinnyMinTiles) {
        tileH = 64;
        tileW = 256;
        outId = 7;
        return true;
    }
    if (m <= 64 && n >= 512 &&
        CeilDiv64(static_cast<uint64_t>(n), 256ULL) * static_cast<uint64_t>(batchCount) >= skinnyMinTiles) {
        tileH = 256;
        tileW = 64;
        outId = 8;
        return true;
    }
    if (m >= 256 && n >= 256 && k >= 128) {
        return TryPickDualLargeProfile(m, n, batchCount, aicCores, 0U, 1U, outId, tileH, tileW);
    }
    return false;
}

inline uint32_t ChooseHgemmProfile(
    int m, int n, int k, int batchCount, uint32_t aicCores, bool isMix, uint32_t& tileH, uint32_t& tileW)
{
    uint32_t specialId = 0;
    if (TryChooseHgemmSpecialProfile(m, n, k, batchCount, aicCores, isMix, specialId, tileH, tileW)) {
        return specialId;
    }
    static constexpr ProfileCand kCands[6] = {
        {0, 128, 256, 64, 128}, {1, 256, 128, 128, 64}, {2, 128, 128, 64, 64},
        {3, 64, 128, 0, 64},    {4, 128, 64, 64, 0},    {5, 64, 64, 0, 0},
    };
    const uint64_t bwMult = 64ULL + static_cast<uint64_t>(std::min(k, 512)) / 2ULL;
    return PickBestProfileByCost(kCands, 6U, m, n, batchCount, aicCores, bwMult, 5U, tileH, tileW);
}

inline bool ShouldUseSplitK(int m, int n, int k, int batchCount, uint32_t aicCores)
{
    if (k < 1024 || batchCount > 4) {
        return false;
    }
    const uint64_t grid128 = CeilDiv64(static_cast<uint64_t>(n), kSplitKTile) *
                             CeilDiv64(static_cast<uint64_t>(m), kSplitKTile) * static_cast<uint64_t>(batchCount);
    return grid128 <= aicCores / 2U;
}

using UnaryLaunchFn = void (*)(uint32_t, void*, GM_ADDR, GemmBatched22Tiling);
using TriLaunchFn = void (*)(uint32_t, void*, GM_ADDR, GM_ADDR, GM_ADDR, GemmBatched22Tiling);
using QuadLaunchFn = void (*)(uint32_t, void*, GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR, GemmBatched22Tiling);
using BinLaunchFn = void (*)(uint32_t, void*, GM_ADDR, GM_ADDR, GemmBatched22Tiling);
using ProfileFn = uint32_t (*)(int, int, int, int, uint32_t, bool, uint32_t&, uint32_t&);

struct BatchedDispatchOps {
    bool isHalf;
    uint32_t elemBytes;
    uint32_t alignElems;
    int shortKMax;
    int shortKMinMN;
    uint32_t shortKLdcMax;
    UnaryLaunchFn scaleLaunch;
    TriLaunchFn tiny1x1Launch;
    TriLaunchFn rank1Launch;
    TriLaunchFn ultraTinyLaunch;
    TriLaunchFn batch8Launch;
    TriLaunchFn tinyAivLaunch;
    QuadLaunchFn smallPackDirectLaunch;
    TriLaunchFn smallCubeLaunch;
    QuadLaunchFn smallCubeMixLaunch;
    TriLaunchFn prePackABLaunch;
    QuadLaunchFn shortKUnpackMixLaunch;
    TriLaunchFn splitKCubeLaunch;
    BinLaunchFn splitKMergeLaunch;
    TriLaunchFn cubeLaunch;
    QuadLaunchFn mixLaunch;
    ProfileFn chooseProfile;
};

struct DispatchContext {
    _aclblas_handle* h;
    GM_ADDR aGm;
    GM_ADDR bGm;
    GM_ADDR cGm;
    uint32_t aicCores;
    uint32_t aivCores;
    bool directOut;
    GemmBatched22Tiling t;
};

inline bool IsDenseLayout(const GemmBatched22Tiling& t)
{
    const int expLda = (t.transA != 0) ? t.k : t.m;
    const int expLdb = (t.transB != 0) ? t.n : t.k;
    return t.lda == expLda && t.ldb == expLdb && t.ldc == t.m;
}

inline bool TryDispatchTinyOrRank1Aiv(const BatchedDispatchOps& ops, const DispatchContext& ctx)
{
    const auto& t = ctx.t;
    if (t.m == 1 && t.n == 1 && t.k == 1) {
        ops.tiny1x1Launch(std::min(ctx.aivCores, t.batchCount), ctx.h->stream, ctx.aGm, ctx.bGm, ctx.cGm, t);
        return true;
    }
    if (t.k == 1) {
        const bool packedVec = (t.m == 1 && t.ldc == 1 && (t.transB != 0 || t.ldb == 1));
        const uint64_t work = packedVec ?
                                  static_cast<uint64_t>(t.batchCount) * CeilDiv64(static_cast<uint64_t>(t.n), 2048ULL) :
                                  static_cast<uint64_t>(t.batchCount) * static_cast<uint64_t>(t.n);
        const uint32_t blocks = static_cast<uint32_t>(std::min<uint64_t>(ctx.aivCores, std::max<uint64_t>(1U, work)));
        ops.rank1Launch(blocks, ctx.h->stream, ctx.aGm, ctx.bGm, ctx.cGm, t);
        return true;
    }
    if (t.m <= 4 && t.n <= 4 && t.k <= 4) {
        ops.ultraTinyLaunch(std::min(ctx.aivCores, t.batchCount), ctx.h->stream, ctx.aGm, ctx.bGm, ctx.cGm, t);
        return true;
    }
    return false;
}

inline bool TryDispatchSmallAiv(const BatchedDispatchOps& ops, const DispatchContext& ctx)
{
    if (TryDispatchTinyOrRank1Aiv(ops, ctx)) {
        return true;
    }
    const auto& t = ctx.t;
    const bool batch8Dims = (t.m <= 24 && t.n <= 40 && t.k <= 16 && t.m * t.n <= 640);
    if (!ctx.directOut && batch8Dims && t.batchCount >= 16U && IsDenseLayout(t)) {
        ops.batch8Launch(std::min(ctx.aivCores, t.batchCount), ctx.h->stream, ctx.aGm, ctx.bGm, ctx.cGm, t);
        return true;
    }
    if (!ops.isHalf && t.m <= 16 && t.n <= 16 && t.k <= 16 && t.batchCount <= 4U) {
        ops.tinyAivLaunch(std::min(ctx.aivCores, t.batchCount), ctx.h->stream, ctx.aGm, ctx.bGm, ctx.cGm, t);
        return true;
    }
    return false;
}

inline bool TryDispatchSmallPack(
    const BatchedDispatchOps& ops, DispatchContext& ctx, uint32_t blocks, uint32_t mPad, uint32_t nPad, uint32_t kPad,
    uint32_t group)
{
    auto& t = ctx.t;
    const uint32_t aPackD = (t.transB != 0) ? static_cast<uint32_t>(t.n) : static_cast<uint32_t>(t.k);
    const uint32_t bPackD = (t.transA != 0) ? static_cast<uint32_t>(t.k) : static_cast<uint32_t>(t.m);
    const bool unalignedAB =
        ((static_cast<uint32_t>(t.ldb) * ops.elemBytes) % 32U != 0U) || ((aPackD * ops.elemBytes) % 32U != 0U) ||
        ((static_cast<uint32_t>(t.lda) * ops.elemBytes) % 32U != 0U) || ((bPackD * ops.elemBytes) % 32U != 0U);
    if (!ctx.directOut || t.batchCount < 16U || !unalignedAB) {
        return false;
    }
    const uint32_t safeBlocks = std::max(1U, blocks);
    const uint64_t aSlotB = AlignUp512(static_cast<uint64_t>(group) * mPad * kPad * ops.elemBytes);
    const uint64_t bSlotB = AlignUp512(static_cast<uint64_t>(group) * kPad * nPad * ops.elemBytes);
    const size_t wsBytes = static_cast<size_t>(safeBlocks) * 2U * static_cast<size_t>(aSlotB + bSlotB);
    if (EnsureDefaultWorkspace(ctx.h, wsBytes) != ACLBLAS_STATUS_SUCCESS) {
        return false;
    }
    auto* ws = static_cast<uint8_t*>(GetEffectiveWorkspace(ctx.h));
    ops.smallPackDirectLaunch(safeBlocks, ctx.h->stream, ctx.aGm, ctx.bGm, ctx.cGm, ws, t);
    return true;
}

inline bool TryDispatchSmallCube(const BatchedDispatchOps& ops, DispatchContext& ctx)
{
    auto& t = ctx.t;
    if (t.m > 64 || t.n > 64 || t.k > 64 || t.lda > 65535 || t.ldb > 65535) {
        return false;
    }
    const uint32_t blocks = std::min(ctx.aicCores, t.batchCount);
    uint32_t mPad = 0;
    uint32_t nPad = 0;
    uint32_t kPad = 0;
    uint32_t group = 1;
    ComputeSmallCubeLayout(
        static_cast<uint32_t>(t.m), static_cast<uint32_t>(t.n), static_cast<uint32_t>(t.k), ops.elemBytes, mPad, nPad,
        kPad, group);
    if (TryDispatchSmallPack(ops, ctx, blocks, mPad, nPad, kPad, group)) {
        return true;
    }
    if (ctx.directOut) {
        if (ops.isHalf || t.m <= 48 || t.n <= 48 || t.k <= 48) {
            ops.smallCubeLaunch(blocks, ctx.h->stream, ctx.aGm, ctx.bGm, ctx.cGm, t);
            return true;
        }
        return false;
    }
    const uint32_t slotElems = group * mPad * nPad;
    const size_t ringBytes = static_cast<size_t>(blocks) * 2U * slotElems * sizeof(float);
    if (EnsureDefaultWorkspace(ctx.h, ringBytes) == ACLBLAS_STATUS_SUCCESS) {
        t.ringTileElems = slotElems;
        auto* ring = static_cast<uint8_t*>(GetEffectiveWorkspace(ctx.h));
        ops.smallCubeMixLaunch(blocks, ctx.h->stream, ctx.aGm, ctx.bGm, ctx.cGm, ring, t);
        return true;
    }
    return false;
}

struct ShortKPlan {
    uint32_t ldaPad;
    uint32_t ldbPad;
    uint32_t ldcPadCand;
    uint32_t mixBlocks;
    uint64_t ptrBytes;
    uint64_t abWsBytes;
    uint64_t ringBytes;
    bool useUnpackMix;
};

inline bool BuildShortKPlan(const BatchedDispatchOps& ops, const DispatchContext& ctx, ShortKPlan& plan)
{
    const auto& t = ctx.t;
    const bool unalignedLda = (static_cast<uint32_t>(t.lda) * ops.elemBytes) % 32U != 0U;
    const bool unalignedLdb = (static_cast<uint32_t>(t.ldb) * ops.elemBytes) % 32U != 0U;
    const bool unalignedLdc = (static_cast<uint32_t>(t.ldc) * ops.elemBytes) % 32U != 0U;
    const bool anyUnaligned = unalignedLda || unalignedLdb || unalignedLdc;
    if (!ctx.directOut || t.k > ops.shortKMax || t.m < ops.shortKMinMN || t.n < ops.shortKMinMN || !anyUnaligned) {
        return false;
    }
    const uint32_t aRows = (t.transA != 0) ? static_cast<uint32_t>(t.k) : static_cast<uint32_t>(t.m);
    const uint32_t aCols = (t.transA != 0) ? static_cast<uint32_t>(t.m) : static_cast<uint32_t>(t.k);
    const uint32_t bRows = (t.transB != 0) ? static_cast<uint32_t>(t.n) : static_cast<uint32_t>(t.k);
    const uint32_t bCols = (t.transB != 0) ? static_cast<uint32_t>(t.k) : static_cast<uint32_t>(t.n);
    plan.ldaPad = CeilDiv32(aRows, ops.alignElems) * ops.alignElems;
    plan.ldbPad = CeilDiv32(bRows, ops.alignElems) * ops.alignElems;
    if (plan.ldaPad * ops.elemBytes > 65536U || plan.ldbPad * ops.elemBytes > 65536U) {
        return false;
    }
    plan.ldcPadCand = CeilDiv32(static_cast<uint32_t>(t.m), 32U) * 32U;
    plan.useUnpackMix = (t.ldc == t.m) && unalignedLdc && (plan.ldcPadCand <= ops.shortKLdcMax);
    plan.ptrBytes = AlignUp512(static_cast<uint64_t>(t.batchCount) * sizeof(uint64_t));
    const uint64_t aMatBytes = AlignUp512(static_cast<uint64_t>(plan.ldaPad) * aCols * ops.elemBytes);
    const uint64_t bMatBytes = AlignUp512(static_cast<uint64_t>(plan.ldbPad) * bCols * ops.elemBytes);
    plan.abWsBytes = 2ULL * plan.ptrBytes + static_cast<uint64_t>(t.batchCount) * (aMatBytes + bMatBytes);
    plan.mixBlocks = static_cast<uint32_t>(
        std::min<uint64_t>(ctx.aicCores, CeilDiv64(static_cast<uint64_t>(t.n), 64ULL) * t.batchCount));
    plan.ringBytes = plan.useUnpackMix ?
                         (static_cast<uint64_t>(plan.mixBlocks) * 2ULL * 64ULL * plan.ldcPadCand * ops.elemBytes) :
                         0ULL;
    return (plan.abWsBytes + plan.ringBytes <= 64ULL * 1024ULL * 1024ULL);
}

inline bool TryDispatchUnalignedShortK(const BatchedDispatchOps& ops, const DispatchContext& ctx)
{
    ShortKPlan plan{};
    if (!BuildShortKPlan(ops, ctx, plan)) {
        return false;
    }
    const size_t totalWs = static_cast<size_t>(plan.abWsBytes + plan.ringBytes);
    if (EnsureDefaultWorkspace(ctx.h, totalWs) != ACLBLAS_STATUS_SUCCESS) {
        return false;
    }
    auto* ws = static_cast<uint8_t*>(GetEffectiveWorkspace(ctx.h));
    GemmBatched22Tiling tPack = ctx.t;
    tPack.splitK = plan.ldaPad;
    tPack.splitParts = plan.ldbPad;
    tPack.ringTileElems = 0U;
    ops.prePackABLaunch(ctx.aivCores, ctx.h->stream, ctx.aGm, ctx.bGm, ws, tPack);

    GemmBatched22Tiling tNext = ctx.t;
    tNext.lda = static_cast<int32_t>(plan.ldaPad);
    tNext.ldb = static_cast<int32_t>(plan.ldbPad);
    if (plan.useUnpackMix) {
        tNext.ringTileElems = plan.ldcPadCand;
        ops.shortKUnpackMixLaunch(
            plan.mixBlocks, ctx.h->stream, ws, ws + plan.ptrBytes, ctx.cGm, ws + plan.abWsBytes, tNext);
        return true;
    }
    tNext.profile = ops.isHalf ? ((ctx.t.k <= 32) ? 9U : 0U) : 7U;
    const uint64_t colsTile = ops.isHalf ? 256ULL : 128ULL;
    const uint64_t tasks = CeilDiv64(static_cast<uint64_t>(ctx.t.n), 128ULL) *
                           CeilDiv64(static_cast<uint64_t>(ctx.t.m), colsTile) * ctx.t.batchCount;
    const uint32_t cubeBlocks = static_cast<uint32_t>(std::min<uint64_t>(ctx.aicCores, tasks));
    ops.cubeLaunch(cubeBlocks, ctx.h->stream, ws, ws + plan.ptrBytes, ctx.cGm, tNext);
    return true;
}

inline bool IsHgemmFastCubeCandidate(const GemmBatched22Tiling& t)
{
    if (t.k < 63 || t.k > 4096 || t.lda > 65535 || t.ldb > 65535) {
        return false;
    }
    const bool matchTransA =
        (t.transA != 0 && t.m >= 255 && t.n >= 255 && t.m <= 1024 && t.n <= 1024 && t.batchCount >= 8U);
    const bool match512 = (t.m == 512 && t.n == 512 && t.k >= 1024 && t.batchCount >= 16U);
    return matchTransA || match512;
}

inline bool IsHgemmFastBResNT(const GemmBatched22Tiling& t)
{
    return !t.transA && t.transB && t.m == 512 && t.n == 512 && t.k == 1024;
}

inline bool TryDispatchHgemmFastCube(DispatchContext& ctx)
{
    auto& t = ctx.t;
    if (!IsHgemmFastCubeCandidate(t)) {
        return false;
    }
    const uint64_t rows = CeilDiv64(static_cast<uint64_t>(t.n), 128ULL);
    const uint64_t cols = CeilDiv64(static_cast<uint64_t>(t.m), 256ULL);
    if (rows >= 4U && cols >= 4U) {
        t.flags |= GB22_FLAG_SWIZZLE;
    }
    const uint32_t blocks = static_cast<uint32_t>(std::min<uint64_t>(ctx.aicCores, rows * cols * t.batchCount));
    if (ctx.directOut) {
        if (IsHgemmFastBResNT(t)) {
            t.profile = 1U;
            const uint32_t pairBlocks =
                static_cast<uint32_t>(std::min<uint64_t>(ctx.aicCores, 4ULL * static_cast<uint64_t>(t.batchCount)));
            HgemmBatched22FastCubeLaunch(pairBlocks, ctx.h->stream, ctx.aGm, ctx.bGm, ctx.cGm, t);
            return true;
        }
        HgemmBatched22FastCubeLaunch(blocks, ctx.h->stream, ctx.aGm, ctx.bGm, ctx.cGm, t);
        return true;
    }
    const uint32_t slotElems = 128U * 256U;
    const size_t ringBytes = static_cast<size_t>(blocks) * 2U * slotElems * sizeof(float);
    if (EnsureDefaultWorkspace(ctx.h, ringBytes) == ACLBLAS_STATUS_SUCCESS) {
        t.ringTileElems = slotElems;
        auto* ring = static_cast<uint8_t*>(GetEffectiveWorkspace(ctx.h));
        HgemmBatched22FastMixLaunch(blocks, ctx.h->stream, ctx.aGm, ctx.bGm, ctx.cGm, ring, t);
        return true;
    }
    t.flags &= ~GB22_FLAG_SWIZZLE;
    return false;
}

inline bool TryDispatchSplitK(const BatchedDispatchOps& ops, DispatchContext& ctx)
{
    auto& t = ctx.t;
    const bool enable =
        ShouldUseSplitK(t.m, t.n, t.k, static_cast<int>(t.batchCount), ctx.aicCores) || (ops.isHalf && t.k > 4096);
    if (!enable) {
        return false;
    }
    const uint64_t gridTiles = CeilDiv64(static_cast<uint64_t>(t.n), kSplitKTile) *
                               CeilDiv64(static_cast<uint64_t>(t.m), kSplitKTile) * t.batchCount;
    const uint32_t maxByCores = std::max(2U, static_cast<uint32_t>(ctx.aicCores / std::max<uint64_t>(1U, gridTiles)));
    const uint32_t minPartsByK = ops.isHalf ? 2U : 1U;
    const uint32_t maxByK = static_cast<uint32_t>(std::max<int>(static_cast<int>(minPartsByK), t.k / 256));
    const uint32_t parts = std::min(std::min(maxByCores, maxByK), ctx.aicCores);
    if (parts < 2U) {
        return false;
    }
    uint32_t splitK = CeilDiv32(CeilDiv32(static_cast<uint32_t>(t.k), parts), 16U) * 16U;
    if (ops.isHalf && splitK > 4096U) {
        splitK = 4096U;
    }
    const uint32_t actualParts = CeilDiv32(static_cast<uint32_t>(t.k), std::max(1U, splitK));
    const size_t wsBytes = static_cast<size_t>(gridTiles) * actualParts * kSplitKTile * kSplitKTile * sizeof(float);
    if (actualParts < 2U || EnsureDefaultWorkspace(ctx.h, wsBytes) != ACLBLAS_STATUS_SUCCESS) {
        return false;
    }
    t.splitK = splitK;
    t.splitParts = actualParts;
    auto* ws = static_cast<uint8_t*>(GetEffectiveWorkspace(ctx.h));
    const uint32_t cubeBlocks = static_cast<uint32_t>(std::min<uint64_t>(ctx.aicCores, gridTiles * actualParts));
    ops.splitKCubeLaunch(cubeBlocks, ctx.h->stream, ctx.aGm, ctx.bGm, ws, t);
    const uint32_t mergeBlocks = static_cast<uint32_t>(std::min<uint64_t>(ctx.aivCores, gridTiles * 16U));
    ops.splitKMergeLaunch(mergeBlocks, ctx.h->stream, ctx.cGm, ws, t);
    return true;
}

inline aclblasStatus_t DispatchMainCubeOrMix(const BatchedDispatchOps& ops, DispatchContext& ctx)
{
    auto& t = ctx.t;
    uint32_t tileH = 128;
    uint32_t tileW = 128;
    t.profile =
        ops.chooseProfile(t.m, t.n, t.k, static_cast<int>(t.batchCount), ctx.aicCores, !ctx.directOut, tileH, tileW);
    const uint64_t rows = CeilDiv64(static_cast<uint64_t>(t.n), tileH);
    const uint64_t cols = CeilDiv64(static_cast<uint64_t>(t.m), tileW);
    if (rows >= 4U && cols >= 4U) {
        t.flags |= GB22_FLAG_SWIZZLE;
    }
    const uint32_t blocks = static_cast<uint32_t>(std::min<uint64_t>(ctx.aicCores, rows * cols * t.batchCount));
    if (ctx.directOut) {
        ops.cubeLaunch(blocks, ctx.h->stream, ctx.aGm, ctx.bGm, ctx.cGm, t);
        return ACLBLAS_STATUS_SUCCESS;
    }
    const uint32_t slotElems = tileH * tileW;
    const size_t ringBytes = static_cast<size_t>(blocks) * 2U * slotElems * sizeof(float);
    const aclblasStatus_t wsSt = EnsureDefaultWorkspace(ctx.h, ringBytes);
    if (wsSt != ACLBLAS_STATUS_SUCCESS) {
        return wsSt;
    }
    t.ringTileElems = slotElems;
    auto* ring = static_cast<uint8_t*>(GetEffectiveWorkspace(ctx.h));
    ops.mixLaunch(blocks, ctx.h->stream, ctx.aGm, ctx.bGm, ctx.cGm, ring, t);
    return ACLBLAS_STATUS_SUCCESS;
}

inline DispatchContext BuildDispatchContext(
    _aclblas_handle* h, uint32_t aicCores, uint32_t aivCores, const BatchedDispatchOps& ops, aclblasOperation_t transa,
    aclblasOperation_t transb, int m, int n, int k, float alphaVal, GM_ADDR aGm, int lda, GM_ADDR bGm, int ldb,
    float betaVal, GM_ADDR cGm, int ldc, int batchCount)
{
    DispatchContext ctx{};
    ctx.h = h;
    ctx.aGm = aGm;
    ctx.bGm = bGm;
    ctx.cGm = cGm;
    ctx.aicCores = aicCores;
    ctx.aivCores = aivCores;
    ctx.directOut = (alphaVal == 1.0f && betaVal == 0.0f && (!ops.isHalf || k <= 4096));
    ctx.t.m = m;
    ctx.t.n = n;
    ctx.t.k = k;
    ctx.t.lda = lda;
    ctx.t.ldb = ldb;
    ctx.t.ldc = ldc;
    ctx.t.transA = (transa != ACLBLAS_OP_N) ? 1 : 0;
    ctx.t.transB = (transb != ACLBLAS_OP_N) ? 1 : 0;
    ctx.t.batchCount = static_cast<uint32_t>(batchCount);
    ctx.t.alpha = alphaVal;
    ctx.t.beta = betaVal;
    if (betaVal == 0.0f) {
        ctx.t.flags |= GB22_FLAG_BETA_ZERO;
    }
    return ctx;
}

inline aclblasStatus_t DispatchBatchedCompute(const BatchedDispatchOps& ops, DispatchContext& ctx)
{
    if (TryDispatchSmallAiv(ops, ctx) || TryDispatchSmallCube(ops, ctx)) {
        return ACLBLAS_STATUS_SUCCESS;
    }
    if (ctx.t.m <= 16 && ctx.t.n <= 16 && ctx.t.k <= 16) {
        ops.tinyAivLaunch(std::min(ctx.aivCores, ctx.t.batchCount), ctx.h->stream, ctx.aGm, ctx.bGm, ctx.cGm, ctx.t);
        return ACLBLAS_STATUS_SUCCESS;
    }
    if (TryDispatchUnalignedShortK(ops, ctx) || (ops.isHalf && TryDispatchHgemmFastCube(ctx)) ||
        TryDispatchSplitK(ops, ctx)) {
        return ACLBLAS_STATUS_SUCCESS;
    }
    return DispatchMainCubeOrMix(ops, ctx);
}

template <typename ScalarT, typename PtrT, typename DecodeFn>
aclblasStatus_t DispatchBatchedGemm(
    const char* apiName, const BatchedDispatchOps& ops, aclblasHandle_t handle, aclblasOperation_t transa,
    aclblasOperation_t transb, int m, int n, int k, const ScalarT* alpha, const PtrT* const Aarray[], int lda,
    const PtrT* const Barray[], int ldb, const ScalarT* beta, PtrT* const Carray[], int ldc, int batchCount,
    DecodeFn decodeScalar)
{
    aclblasStatus_t st = ValidateDimsAndLds(apiName, handle, transa, transb, m, n, k, lda, ldb, ldc, batchCount);
    if (st != ACLBLAS_STATUS_SUCCESS) {
        return st;
    }
    float alphaVal = 0.0f;
    float betaVal = 0.0f;
    bool quickReturn = false;
    bool scaleOnly = false;
    auto* h = reinterpret_cast<_aclblas_handle*>(handle);
    st = ValidateScalarsAndArrays(
        apiName, m, n, k, alpha, Aarray, Barray, beta, Carray, batchCount, h->stream, decodeScalar, alphaVal, betaVal,
        quickReturn, scaleOnly);
    if (st != ACLBLAS_STATUS_SUCCESS || quickReturn) {
        return st;
    }
    // issue #1420: 进入 cube 派发路径的静态 MDL Matmul 对 GM 步长的寻址宽度上限为
    // 16 位（实测 lda/ldb >= 65536 时结果静默错误），超限必须显式拒绝而不是返回
    // 成功但输出错值；scaleOnly/quickReturn 不读 A/B 无此限制，AIV tiny1x1/rank1/
    // ultraTiny 路径按 uint64 元素偏移寻址同样不受限，予以放行（对齐 smallCube/
    // hgemmFastCube/shortK 路径内同口径守卫的回落约定）
    const bool aivStrideSafe = (m == 1 && n == 1 && k == 1) || (k == 1) || (m <= 4 && n <= 4 && k <= 4);
    if (!scaleOnly && !aivStrideSafe && (lda > 65535 || ldb > 65535)) {
        OP_LOGE(apiName, "lda/ldb exceed 65535 (arch22 batched compute-path GM stride limit): lda=%d ldb=%d", lda, ldb);
        return ACLBLAS_STATUS_INVALID_VALUE;
    }
    const uint32_t aivCores = CachedAivCores(h);
    const uint32_t aicCores = CachedAicCores(h);
    if (aivCores == 0U || aicCores == 0U) {
        return ACLBLAS_STATUS_INTERNAL_ERROR;
    }
    DispatchContext ctx = BuildDispatchContext(
        h, aicCores, aivCores, ops, transa, transb, m, n, k, alphaVal, AsGmAddr(Aarray), lda, AsGmAddr(Barray), ldb,
        betaVal, AsGmAddr(Carray), ldc, batchCount);
    if (scaleOnly) {
        const uint64_t totalCols = static_cast<uint64_t>(batchCount) * static_cast<uint64_t>(n);
        ops.scaleLaunch(static_cast<uint32_t>(std::min<uint64_t>(aivCores, totalCols)), h->stream, ctx.cGm, ctx.t);
        return ACLBLAS_STATUS_SUCCESS;
    }
    return DispatchBatchedCompute(ops, ctx);
}

} // namespace

aclblasStatus_t aclblasSgemmBatched(
    aclblasHandle_t handle, aclblasOperation_t transa, aclblasOperation_t transb, int m, int n, int k,
    const float* alpha, const float* const Aarray[], int lda, const float* const Barray[], int ldb, const float* beta,
    float* const Carray[], int ldc, int batchCount)
{
    static constexpr BatchedDispatchOps kSgemmOps = {
        false,
        sizeof(float),
        8U,
        32,
        256,
        1024U,
        SgemmBatched22ScaleLaunch,
        SgemmBatched22Tiny1x1Launch,
        SgemmBatched22Rank1Launch,
        SgemmBatched22UltraTinyAivLaunch,
        SgemmBatched22Batch8AivLaunch,
        SgemmBatched22TinyAivLaunch,
        SgemmBatched22SmallPackDirectLaunch,
        SgemmBatched22SmallCubeLaunch,
        SgemmBatched22SmallCubeMixLaunch,
        SgemmBatched22PrePackABLaunch,
        SgemmBatched22ShortKUnpackMixLaunch,
        SgemmBatched22SplitKCubeLaunch,
        SgemmBatched22SplitKMergeLaunch,
        SgemmBatched22CubeLaunch,
        SgemmBatched22MixLaunch,
        ChooseSgemmProfile,
    };
    return DispatchBatchedGemm(
        "aclblasSgemmBatched", kSgemmOps, handle, transa, transb, m, n, k, alpha, Aarray, lda, Barray, ldb, beta,
        Carray, ldc, batchCount, [](float v) { return v; });
}

aclblasStatus_t aclblasHgemmBatched(
    aclblasHandle_t handle, aclblasOperation_t transa, aclblasOperation_t transb, int m, int n, int k,
    const aclblasHalf* alpha, const aclblasHalf* const Aarray[], int lda, const aclblasHalf* const Barray[], int ldb,
    const aclblasHalf* beta, aclblasHalf* const Carray[], int ldc, int batchCount)
{
    static constexpr BatchedDispatchOps kHgemmOps = {
        true,
        sizeof(aclblasHalf),
        16U,
        64,
        512,
        4096U,
        HgemmBatched22ScaleLaunch,
        HgemmBatched22Tiny1x1Launch,
        HgemmBatched22Rank1Launch,
        HgemmBatched22UltraTinyAivLaunch,
        HgemmBatched22Batch8AivLaunch,
        HgemmBatched22TinyAivLaunch,
        HgemmBatched22SmallPackDirectLaunch,
        HgemmBatched22SmallCubeLaunch,
        HgemmBatched22SmallCubeMixLaunch,
        HgemmBatched22PrePackABLaunch,
        HgemmBatched22ShortKUnpackMixLaunch,
        HgemmBatched22SplitKCubeLaunch,
        HgemmBatched22SplitKMergeLaunch,
        HgemmBatched22CubeLaunch,
        HgemmBatched22MixLaunch,
        ChooseHgemmProfile,
    };
    return DispatchBatchedGemm(
        "aclblasHgemmBatched", kHgemmOps, handle, transa, transb, m, n, k, alpha, Aarray, lda, Barray, ldb, beta,
        Carray, ldc, batchCount, [](aclblasHalf v) { return blas_common::HalfToFloat(v); });
}
