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
 * \file csyrkx_tiny_kernel.cpp
 * \brief aclblasCsyrkx direct AIV kernels (Tiny, Skinny-N long-K, and BRCB low-K) for arch22.
 */

#include "csyrkx_kernel_common.h"

using namespace AscendC;
using namespace csyrkx_arch22;

namespace {
// High-precision 48-bit 5-bucket double-float single (row, col) dot product for arbitrary k and extreme inputs.
// Marked noinline so hot paths suffer zero code bloat.
__attribute__((noinline)) __aicore__ void ComputePairExtremeDD(
    const GlobalTensor<float>& aGm, const GlobalTensor<float>& bGm, const GlobalTensor<float>& cGm,
    const LocalTensor<float>& aBuf, const LocalTensor<float>& bBuf, const LocalTensor<float>& cBuf,
    uint32_t row, uint32_t col, const CsyrkxDirectTilingData& t)
{
    const DataCopyPadExtParams<float> noPad{false, 0U, 0U, 0.0F};
    const uint64_t cOff = (static_cast<uint64_t>(col) * t.ldc + row) * cblas3::COMPLEX_ELENUM;
    const bool applyBeta = (t.isBetaZero == 0U);
    float cRe = 0.0F;
    float cIm = 0.0F;
    if (applyBeta) {
        DataCopyExtParams cP{1U, 2U * static_cast<uint32_t>(sizeof(float)), 0U, 0U, 0U};
        DataCopyPad(cBuf, cGm[cOff], cP, noPad);
        SetFlag<HardEvent::MTE2_S>(EVENT_ID1);
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID1);
        cRe = cBuf.GetValue(0U);
        cIm = cBuf.GetValue(1U);
    }

    float outRe = 0.0F;
    float outIm = 0.0F;
    ComputePairExtremeDDValue(aGm, bGm, aBuf, bBuf, row, col, t, applyBeta, cRe, cIm, outRe, outIm);

    cBuf.SetValue(0U, outRe);
    cBuf.SetValue(1U, outIm);
    SetFlag<HardEvent::S_MTE3>(EVENT_ID1);
    WaitFlag<HardEvent::S_MTE3>(EVENT_ID1);
    DataCopyExtParams outP{1U, 2U * static_cast<uint32_t>(sizeof(float)), 0U, 0U, 0U};
    DataCopyPad(cGm[cOff], cBuf, outP);
    SetFlag<HardEvent::MTE3_S>(EVENT_ID1);
    WaitFlag<HardEvent::MTE3_S>(EVENT_ID1);
    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
}

// Column-parallel 48-bit 5-bucket double-float fallback for small AIV kernels on extreme / cancellation inputs.
__attribute__((noinline)) __aicore__ void DirectSmallExtremeColumnsDD(
    const GlobalTensor<float>& aGm, const GlobalTensor<float>& bGm, const GlobalTensor<float>& cGm,
    const LocalTensor<float>& aBuf, const LocalTensor<float>& bBuf, const LocalTensor<float>& cBuf,
    const CsyrkxDirectTilingData& t, uint32_t coreIdx, uint32_t coreNum)
{
    const bool isUpper = (t.uploMode == CBLAS3_UPLO_UPPER);
    for (uint32_t col = coreIdx; col < t.n; col += coreNum) {
        const uint32_t rowBegin = isUpper ? 0U : col;
        const uint32_t rowEnd = isUpper ? (col + 1U) : t.n;
        for (uint32_t row = rowBegin; row < rowEnd; ++row) {
            ComputePairExtremeDD(aGm, bGm, cGm, aBuf, bBuf, cBuf, row, col, t);
        }
    }
}

// Tile-scoped 48-bit 5-bucket double-float fallback for brcb_low_k on extreme inputs.
__attribute__((noinline)) __aicore__ void DirectBrcbTileExtremeDD(
    const GlobalTensor<float>& aGm, const GlobalTensor<float>& bGm, const GlobalTensor<float>& cGm,
    const LocalTensor<float>& aBuf, const LocalTensor<float>& bBuf, const LocalTensor<float>& cBuf,
    uint32_t rowBase, uint32_t validRows, uint32_t colBase, uint32_t validCols, bool isDiag, bool isUpper,
    const CsyrkxDirectTilingData& t)
{
    for (uint32_t j = 0U; j < validCols; ++j) {
        const uint32_t col = colBase + j;
        const uint32_t rStart = (isDiag && !isUpper && col > rowBase) ? (col - rowBase) : 0U;
        const uint32_t rEnd = (isDiag && isUpper && col + 1U < rowBase + validRows) ? (col + 1U - rowBase) : validRows;
        for (uint32_t r = rStart; r < rEnd; ++r) {
            ComputePairExtremeDD(aGm, bGm, cGm, aBuf, bBuf, cBuf, rowBase + r, col, t);
        }
    }
}

constexpr float TINY_EXT_THRESH = 1.0e15F;

__aicore__ inline float ComputeMaxAbsPlanes(
    const LocalTensor<float>& arAll, const LocalTensor<float>& aiAll, uint32_t k, uint32_t rows, uint32_t halfStride,
    const LocalTensor<float>& maxBuf, const LocalTensor<float>& absBuf, const LocalTensor<float>& tmpA,
    const LocalTensor<float>& tmpB)
{
    Duplicate(maxBuf, 0.0F, halfStride);
    PipeBarrier<PIPE_V>();
    for (uint32_t p = 0U; p < k; ++p) {
        Abs(absBuf, arAll[p * halfStride], rows);
        PipeBarrier<PIPE_V>();
        Max(maxBuf, maxBuf, absBuf, rows);
        Abs(absBuf, aiAll[p * halfStride], rows);
        PipeBarrier<PIPE_V>();
        Max(maxBuf, maxBuf, absBuf, rows);
        PipeBarrier<PIPE_V>();
    }
    ReduceMax(tmpA, maxBuf, tmpB, halfStride, false);
    PipeBarrier<PIPE_V>();
    SetFlag<HardEvent::V_S>(EVENT_ID0);
    WaitFlag<HardEvent::V_S>(EVENT_ID0);
    return tmpA.GetValue(0U);
}

__aicore__ inline float ComputeMaxAbsB(
    const LocalTensor<float>& bStage, uint32_t numCols, uint32_t colLenFloats, uint32_t colStrideFloats,
    bool isContig, uint32_t halfStride, const LocalTensor<float>& maxBuf, const LocalTensor<float>& absBuf,
    const LocalTensor<float>& tmpA, const LocalTensor<float>& tmpB)
{
    Duplicate(maxBuf, 0.0F, halfStride);
    PipeBarrier<PIPE_V>();
    if (isContig) {
        const uint32_t total = numCols * colLenFloats;
        for (uint32_t off = 0U; off < total; off += halfStride) {
            const uint32_t len = (off + halfStride > total) ? (total - off) : halfStride;
            Abs(absBuf, bStage[off], len);
            PipeBarrier<PIPE_V>();
            Max(maxBuf, maxBuf, absBuf, len);
            PipeBarrier<PIPE_V>();
        }
    } else {
        for (uint32_t c = 0U; c < numCols; ++c) {
            const uint32_t base = c * colStrideFloats;
            for (uint32_t off = 0U; off < colLenFloats; off += halfStride) {
                const uint32_t len = (off + halfStride > colLenFloats) ? (colLenFloats - off) : halfStride;
                Abs(absBuf, bStage[base + off], len);
                PipeBarrier<PIPE_V>();
                Max(maxBuf, maxBuf, absBuf, len);
                PipeBarrier<PIPE_V>();
            }
        }
    }
    ReduceMax(tmpA, maxBuf, tmpB, halfStride, false);
    PipeBarrier<PIPE_V>();
    SetFlag<HardEvent::V_S>(EVENT_ID0);
    WaitFlag<HardEvent::V_S>(EVENT_ID0);
    return tmpA.GetValue(0U);
}

// ============================================================================
//  Direct AIV Tiny Kernels (n <= 96, k <= 64)
// ============================================================================
struct TinyCtx {
    GlobalTensor<float> aGm;
    GlobalTensor<float> bGm;
    GlobalTensor<float> cGm;
    LocalTensor<float> aStage;
    LocalTensor<float> bStage;
    LocalTensor<float> arAll;
    LocalTensor<float> aiAll;
    LocalTensor<float> cIn[2];
    LocalTensor<float> cOut[2];
    LocalTensor<float> accRe0;
    LocalTensor<float> accIm0;
    LocalTensor<float> accRe1;
    LocalTensor<float> accIm1;
    LocalTensor<float> crci;
    LocalTensor<float> cr;
    LocalTensor<float> ci;
    LocalTensor<float> tmpA;
    LocalTensor<float> tmpB;
    LocalTensor<float> s0;
    LocalTensor<float> s1;
    LocalTensor<float> interTmp;
    LocalTensor<int32_t> baseIdx;
    LocalTensor<int32_t> shiftBase;
    LocalTensor<uint32_t> shiftBaseU;
};

__aicore__ inline void InitTinyCtxFromSlab(
    const LocalTensor<float>& ub, TinyCtx& ctx, GM_ADDR a, GM_ADDR b, GM_ADDR c)
{
    ctx.aGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(a));
    ctx.bGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(b));
    ctx.cGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(c));

    constexpr uint32_t hs = TINY_AR_STRIDE; // 128 floats
    constexpr uint32_t stageFloats = TINY_MAX_K * TINY_N_PAD; // 12288 floats
    constexpr uint32_t arOff = 2U * stageFloats;
    constexpr uint32_t aiOff = arOff + (TINY_MAX_K + 1U) * hs;
    constexpr uint32_t cInOff = aiOff + (TINY_MAX_K + 1U) * hs;
    constexpr uint32_t cOutOff = cInOff + 2U * TINY_N_PAD;
    constexpr uint32_t accOff = cOutOff + 4U * hs;
    ctx.aStage = ub[0U];
    ctx.bStage = ub[stageFloats];
    ctx.arAll = ub[arOff];
    ctx.aiAll = ub[aiOff];
    ctx.cIn[0] = ub[cInOff];
    ctx.cIn[1] = ub[cInOff + TINY_N_PAD];
    ctx.cOut[0] = ub[cOutOff];
    ctx.cOut[1] = ub[cOutOff + 2U * hs];
    ctx.accRe0 = ub[accOff];
    ctx.accIm0 = ub[accOff + hs];
    ctx.accRe1 = ub[accOff + 2U * hs];
    ctx.accIm1 = ub[accOff + 3U * hs];
    ctx.crci = ub[accOff + 4U * hs];
    ctx.cr = ctx.crci;
    ctx.ci = ctx.crci[hs];
    ctx.tmpA = ub[accOff + 6U * hs];
    ctx.tmpB = ub[accOff + 7U * hs];
    ctx.s0 = ub[accOff + 8U * hs];
    ctx.s1 = ub[accOff + 9U * hs];
    ctx.interTmp = ub[accOff + 10U * hs];
    ctx.baseIdx = ub[accOff + 12U * hs].ReinterpretCast<int32_t>();
    ctx.shiftBase = ub[accOff + 13U * hs].ReinterpretCast<int32_t>();
    ctx.shiftBaseU = ctx.shiftBase.ReinterpretCast<uint32_t>();
}

template <bool IS_TRANS>
__aicore__ inline void IssueTinyPreloadDma(
    const TinyCtx& ctx, const CsyrkxDirectTilingData& tiling, uint32_t loadRows, bool aContig, bool bContig,
    uint32_t aPadF, uint32_t bPadF)
{
    DataCopyPadExtParams<float> padParams{false, 0U, 0U, 0.0F};
    const uint32_t totalBytes = tiling.n * tiling.k * cblas3::COMPLEX_ELENUM * static_cast<uint32_t>(sizeof(float));
    if (aContig) {
        DataCopyExtParams aP{1U, totalBytes, 0U, 0U, 0U};
        DataCopyPad(ctx.aStage, ctx.aGm[0U], aP, padParams);
    } else if constexpr (IS_TRANS) {
        LoadCols2DToUb(ctx.aStage, ctx.aGm, 0U, tiling.n, tiling.k, tiling.lda, aPadF, true);
    } else {
        LoadCols2DToUb(ctx.aStage, ctx.aGm, 0U, tiling.k, loadRows, tiling.lda, aPadF, true);
    }
    if (bContig) {
        DataCopyExtParams bP{1U, totalBytes, 0U, 0U, 0U};
        DataCopyPad(ctx.bStage, ctx.bGm[0U], bP, padParams);
    } else if constexpr (IS_TRANS) {
        LoadCols2DToUb(ctx.bStage, ctx.bGm, 0U, tiling.n, tiling.k, tiling.ldb, bPadF, true);
    } else {
        LoadCols2DToUb(ctx.bStage, ctx.bGm, 0U, tiling.k, tiling.n, tiling.ldb, bPadF, true);
    }
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
}

template <bool IS_TRANS>
__aicore__ inline bool CheckTinyExtremeAndGather(
    const TinyCtx& ctx, const CsyrkxDirectTilingData& tiling, uint32_t loadRows, uint32_t aColStrideF,
    uint32_t aColBytes, uint32_t bColStrideFloats, bool bContig)
{
    constexpr uint32_t hs = TINY_AR_STRIDE;
    const uint32_t outerCnt = IS_TRANS ? tiling.n : tiling.k;
    const uint32_t aColDim = IS_TRANS ? tiling.k : tiling.n;
    const uint32_t aCheckElems = outerCnt * aColStrideF;
    const uint32_t bCheckElems = outerCnt * bColStrideFloats;
    const bool useFastCheck = (aCheckElems <= TINY_MAX_K * hs) && (bCheckElems <= TINY_MAX_K * hs);
    bool extreme = false;
    if (useFastCheck) {
        Abs(ctx.arAll, ctx.aStage, aCheckElems);
        Abs(ctx.aiAll, ctx.bStage, bCheckElems);
        PipeBarrier<PIPE_V>();
        FastReduceMaxAbsToSlots(ctx.tmpA, ctx.arAll, ctx.crci, aCheckElems);
        FastReduceMaxAbsToSlots(ctx.tmpB, ctx.aiAll, ctx.crci[128U], bCheckElems);
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
        extreme = !(ReadFastReduceMaxSlots(ctx.tmpA, aCheckElems) <= TINY_EXT_THRESH) ||
            !(ReadFastReduceMaxSlots(ctx.tmpB, bCheckElems) <= TINY_EXT_THRESH);
    }

    LocalTensor<uint32_t> baseIdxU = ctx.baseIdx.ReinterpretCast<uint32_t>();
    const uint32_t pStepBytes =
        IS_TRANS ? (cblas3::COMPLEX_ELENUM * static_cast<uint32_t>(sizeof(float))) : aColBytes;
    for (uint32_t p = 0U; p < tiling.k; ++p) {
        const uint32_t pBytes = p * pStepBytes;
        Gather(ctx.arAll[p * hs], ctx.aStage, baseIdxU, pBytes, loadRows);
        Gather(ctx.aiAll[p * hs], ctx.aStage, baseIdxU, pBytes + static_cast<uint32_t>(sizeof(float)), loadRows);
    }
    PipeBarrier<PIPE_V>();

    if (!useFastCheck) {
        const float maxA =
            ComputeMaxAbsPlanes(ctx.arAll, ctx.aiAll, tiling.k, loadRows, hs, ctx.s0, ctx.s1, ctx.tmpA, ctx.tmpB);
        const float maxB = ComputeMaxAbsB(
            ctx.bStage, outerCnt, aColDim * cblas3::COMPLEX_ELENUM, bColStrideFloats, bContig, hs, ctx.s0, ctx.s1,
            ctx.tmpA, ctx.tmpB);
        extreme = !(maxA <= TINY_EXT_THRESH) || !(maxB <= TINY_EXT_THRESH);
    }
    return extreme;
}

template <bool IS_TRANS>
__aicore__ inline bool PreloadAndDeinterleaveTiny(
    const TinyCtx& ctx, const CsyrkxDirectTilingData& tiling, uint32_t loadRows, bool isUpper,
    uint32_t& bColStrideFloats)
{
    const uint32_t aColDim = IS_TRANS ? tiling.k : tiling.n;
    const bool aContig = (tiling.lda == aColDim);
    const bool bContig = (tiling.ldb == aColDim);
    const uint32_t aPadF = cblas3::AlignUpU((IS_TRANS ? tiling.k : loadRows) * cblas3::COMPLEX_ELENUM, 8U);
    const uint32_t bPadF = cblas3::AlignUpU(aColDim * cblas3::COMPLEX_ELENUM, 8U);
    const uint32_t aColStrideF = aContig ? (aColDim * cblas3::COMPLEX_ELENUM) : aPadF;
    const uint32_t aColBytes = aColStrideF * static_cast<uint32_t>(sizeof(float));
    bColStrideFloats = bContig ? (aColDim * cblas3::COMPLEX_ELENUM) : bPadF;

    IssueTinyPreloadDma<IS_TRANS>(ctx, tiling, loadRows, aContig, bContig, aPadF, bPadF);

    const uint32_t idxPairs = cblas3::AlignUpU(tiling.n, 8U);
    const uint32_t aIdxCount = IS_TRANS ? idxPairs : cblas3::AlignUpU(loadRows, 8U);
    const int32_t aStepBytes =
        IS_TRANS ? static_cast<int32_t>(aColBytes) : static_cast<int32_t>(cblas3::COMPLEX_ELENUM * sizeof(float));
    CreateVecIndex(ctx.baseIdx, 0, aIdxCount);
    PipeBarrier<PIPE_V>();
    Muls(ctx.baseIdx, ctx.baseIdx, aStepBytes, aIdxCount);
    PipeBarrier<PIPE_V>();
    if (!isUpper) {
        CreateVecIndex(ctx.shiftBase, 0, idxPairs);
        PipeBarrier<PIPE_V>();
        Muls(ctx.shiftBase, ctx.shiftBase, static_cast<int32_t>(sizeof(float)), idxPairs);
        PipeBarrier<PIPE_V>();
    }
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
    return CheckTinyExtremeAndGather<IS_TRANS>(
        ctx, tiling, loadRows, aColStrideF, aColBytes, bColStrideFloats, bContig);
}

__aicore__ inline void ApplyTinyRealBeta(
    const TinyCtx& ctx, const CsyrkxDirectTilingData& tiling, const LocalTensor<float>& srcRe,
    const LocalTensor<float>& srcIm, uint32_t cur, uint32_t runLen, bool applyBeta, bool (&outInFlight)[2],
    bool (&cInUsed)[2])
{
    const event_t outEv = (cur == 0U) ? EVENT_ID0 : EVENT_ID1;
    const event_t inEv = (cur == 0U) ? EVENT_ID2 : EVENT_ID3;
    const bool alphaIsOne = (tiling.alphaRe == 1.0F && tiling.alphaIm == 0.0F);
    if (!alphaIsOne) {
        ApplyAlphaScaleToCrCi(
            srcRe, srcIm, ctx.cr, ctx.ci, ctx.tmpA, ctx.tmpB, runLen, true, tiling.alphaRe, tiling.alphaIm, false);
    }
    if (outInFlight[cur]) {
        WaitFlag<HardEvent::MTE3_V>(outEv);
        outInFlight[cur] = false;
    }
    InterleavePlanes5HD(
        ctx.cOut[cur], ctx.interTmp, alphaIsOne ? srcRe : ctx.cr, alphaIsOne ? srcIm : ctx.ci, runLen);
    if (!applyBeta) {
        return;
    }
    WaitFlag<HardEvent::MTE2_V>(inEv);
    const uint32_t fElems = runLen * cblas3::COMPLEX_ELENUM;
    if (tiling.betaRe != 1.0F) {
        Muls(ctx.cIn[cur], ctx.cIn[cur], tiling.betaRe, fElems);
        PipeBarrier<PIPE_V>();
    }
    Add(ctx.cOut[cur], ctx.cOut[cur], ctx.cIn[cur], fElems);
    PipeBarrier<PIPE_V>();
    SetFlag<HardEvent::V_MTE2>(inEv);
    cInUsed[cur] = true;
}

__aicore__ inline void CombineAndStoreTinyCol(
    const TinyCtx& ctx, const CsyrkxDirectTilingData& tiling, uint32_t cur, uint32_t runLen, uint32_t colRem,
    bool isUpper, bool applyBeta, uint32_t cBytes, uint64_t cOff, bool (&outInFlight)[2], bool (&cInUsed)[2])
{
    const bool useShifted = (!isUpper && colRem > 0U);
    if (useShifted) {
        const uint32_t remBytes = colRem * static_cast<uint32_t>(sizeof(float));
        Gather(ctx.accRe1, ctx.accRe0, ctx.shiftBaseU, remBytes, runLen);
        Gather(ctx.accIm1, ctx.accIm0, ctx.shiftBaseU, remBytes, runLen);
        PipeBarrier<PIPE_V>();
    }
    const LocalTensor<float>& srcRe = useShifted ? ctx.accRe1 : ctx.accRe0;
    const LocalTensor<float>& srcIm = useShifted ? ctx.accIm1 : ctx.accIm0;
    const event_t outEv = (cur == 0U) ? EVENT_ID0 : EVENT_ID1;
    const event_t inEv = (cur == 0U) ? EVENT_ID2 : EVENT_ID3;

    if (tiling.betaIm == 0.0F) {
        ApplyTinyRealBeta(ctx, tiling, srcRe, srcIm, cur, runLen, applyBeta, outInFlight, cInUsed);
    } else {
        ApplyAlphaScaleToCrCi(
            srcRe, srcIm, ctx.cr, ctx.ci, ctx.tmpA, ctx.tmpB, runLen, true, tiling.alphaRe, tiling.alphaIm, false);
        if (applyBeta) {
            WaitFlag<HardEvent::MTE2_V>(inEv);
            ApplyBetaFromLoadedStage(
                ctx.cIn[cur], ctx.cr, ctx.ci, ctx.tmpA, ctx.tmpB, ctx.s0, ctx.s1, runLen, tiling.betaRe, tiling.betaIm);
            SetFlag<HardEvent::V_MTE2>(inEv);
            cInUsed[cur] = true;
        }
        if (outInFlight[cur]) {
            WaitFlag<HardEvent::MTE3_V>(outEv);
            outInFlight[cur] = false;
        }
        InterleavePlanes5HD(ctx.cOut[cur], ctx.interTmp, ctx.cr, ctx.ci, runLen);
    }

    SetFlag<HardEvent::V_MTE3>(outEv);
    WaitFlag<HardEvent::V_MTE3>(outEv);
    DataCopyExtParams outP{1U, cBytes, 0U, 0U, 0U};
    DataCopyPad(ctx.cGm[cOff], ctx.cOut[cur], outP);
    SetFlag<HardEvent::MTE3_V>(outEv);
    outInFlight[cur] = true;
}

template <bool IS_TRANS>
__aicore__ inline void ComputeTinyColumn(
    const TinyCtx& ctx, const CsyrkxDirectTilingData& tiling, uint32_t col, uint32_t cur, bool isUpper, bool applyBeta,
    uint32_t bColStrideFloats, bool (&outInFlight)[2], bool (&cInUsed)[2])
{
    constexpr uint32_t hs = TINY_AR_STRIDE;
    const uint32_t lo = isUpper ? 0U : col;
    const uint32_t hi = isUpper ? col : (tiling.n - 1U);
    const uint32_t runLen = hi - lo + 1U;
    const uint32_t colAligned = isUpper ? 0U : (col & ~7U);
    const uint32_t colRem = isUpper ? 0U : (col & 7U);
    const uint32_t computeRows = runLen + colRem;
    const uint8_t rep = static_cast<uint8_t>(cblas3::CeilDivU(computeRows, cblas3::ELENUM_REPEAT_FP32));
    const uint32_t cBytes = runLen * cblas3::COMPLEX_ELENUM * static_cast<uint32_t>(sizeof(float));
    const uint64_t cOff = (static_cast<uint64_t>(col) * tiling.ldc + lo) * cblas3::COMPLEX_ELENUM;

    if (applyBeta) {
        const event_t inEv = (cur == 0U) ? EVENT_ID2 : EVENT_ID3;
        if (cInUsed[cur]) {
            WaitFlag<HardEvent::V_MTE2>(inEv);
            cInUsed[cur] = false;
        }
        DataCopyPadExtParams<float> padParams{false, 0U, 0U, 0.0F};
        DataCopyExtParams cP{1U, cBytes, 0U, 0U, 0U};
        DataCopyPad(ctx.cIn[cur], ctx.cGm[cOff], cP, padParams);
        SetFlag<HardEvent::MTE2_V>(inEv);
    }

    SetVectorMask<float>(cblas3::ELENUM_REPEAT_FP32);
    Duplicate<float, false>(ctx.accRe0, 0.0F, cblas3::ELENUM_REPEAT_FP32, rep, 1, 8);
    Duplicate<float, false>(ctx.accIm0, 0.0F, cblas3::ELENUM_REPEAT_FP32, rep, 1, 8);
    PipeBarrier<PIPE_V>();

    for (uint32_t p = 0U; p < tiling.k; ++p) {
        const uint32_t bIdx = IS_TRANS
            ? (col * bColStrideFloats + p * cblas3::COMPLEX_ELENUM)
            : (p * bColStrideFloats + col * cblas3::COMPLEX_ELENUM);
        const float br = ctx.bStage.GetValue(bIdx);
        const float bi = ctx.bStage.GetValue(bIdx + 1U);
        const LocalTensor<float>& arP = ctx.arAll[p * hs + colAligned];
        const LocalTensor<float>& aiP = ctx.aiAll[p * hs + colAligned];
        Axpy<float, float, false>(ctx.accRe0, arP, br, cblas3::ELENUM_REPEAT_FP32, rep, {1, 1, 8, 8});
        Axpy<float, float, false>(ctx.accIm0, aiP, br, cblas3::ELENUM_REPEAT_FP32, rep, {1, 1, 8, 8});
        PipeBarrier<PIPE_V>();
        Axpy<float, float, false>(ctx.accRe0, aiP, -bi, cblas3::ELENUM_REPEAT_FP32, rep, {1, 1, 8, 8});
        Axpy<float, float, false>(ctx.accIm0, arP, bi, cblas3::ELENUM_REPEAT_FP32, rep, {1, 1, 8, 8});
        PipeBarrier<PIPE_V>();
    }
    CombineAndStoreTinyCol(ctx, tiling, cur, runLen, colRem, isUpper, applyBeta, cBytes, cOff, outInFlight, cInUsed);
}

__aicore__ inline void DrainTinySlots(const bool (&outInFlight)[2], const bool (&cInUsed)[2])
{
    for (uint32_t s = 0U; s < 2U; ++s) {
        if (outInFlight[s]) {
            WaitFlag<HardEvent::MTE3_V>(s == 0U ? EVENT_ID0 : EVENT_ID1);
        }
        if (cInUsed[s]) {
            WaitFlag<HardEvent::V_MTE2>(s == 0U ? EVENT_ID2 : EVENT_ID3);
        }
    }
}

template <bool IS_TRANS>
__aicore__ inline void TinyKernelBody(GM_ADDR a, GM_ADDR b, GM_ADDR c, const CsyrkxDirectTilingData& tiling)
{
    const uint32_t coreNum = static_cast<uint32_t>(GetBlockNum());
    if (coreNum == 0U || tiling.n == 0U || tiling.k == 0U || tiling.n > TINY_MAX_N || tiling.k > TINY_MAX_K) {
        return;
    }
    const uint32_t coreIdx = static_cast<uint32_t>(GetBlockIdx());
    const bool isUpper = (tiling.uploMode == CBLAS3_UPLO_UPPER);
    const bool applyBeta = (tiling.isBetaZero == 0U);
    const uint32_t loadRows = (isUpper && tiling.n <= coreNum && coreIdx < tiling.n) ? (coreIdx + 1U) : tiling.n;

    constexpr uint32_t TINY_UB_FLOATS = 44032U; // 172 KiB <= 192 KiB
    TPipe pipe;
    TBuf<TPosition::VECCALC> ubBuf;
    pipe.InitBuffer(ubBuf, TINY_UB_FLOATS * sizeof(float));
    TinyCtx ctx;
    InitTinyCtxFromSlab(ubBuf.Get<float>(), ctx, a, b, c);

    uint32_t bColStrideFloats = 0U;
    const bool extremeMode = PreloadAndDeinterleaveTiny<IS_TRANS>(ctx, tiling, loadRows, isUpper, bColStrideFloats);
    const bool extremeBeta = applyBeta &&
        (FabsF32(tiling.betaRe) > TINY_EXT_THRESH || FabsF32(tiling.betaIm) > TINY_EXT_THRESH);
    const bool smallComplex = (tiling.n <= 8U && tiling.k <= 8U && (tiling.alphaIm != 0.0F || tiling.betaIm != 0.0F));
    if (extremeMode || extremeBeta || smallComplex) {
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        DirectSmallExtremeColumnsDD(ctx.aGm, ctx.bGm, ctx.cGm, ctx.aStage, ctx.bStage, ctx.cOut[0], tiling, coreIdx,
                                    coreNum);
        return;
    }

    bool outInFlight[2] = {false, false};
    bool cInUsed[2] = {false, false};
    uint32_t cSlot = 0U;
    for (uint32_t wave = 0U; wave * coreNum < tiling.n; ++wave) {
        const uint32_t col = SnakeIdx(wave, coreIdx, coreNum);
        if (col < tiling.n) {
            ComputeTinyColumn<IS_TRANS>(ctx, tiling, col, cSlot & 1U, isUpper, applyBeta, bColStrideFloats, outInFlight,
                                        cInUsed);
            ++cSlot;
        }
    }
    DrainTinySlots(outInFlight, cInUsed);
}

// ============================================================================
//  Direct AIV Skinny-N Long-K Kernels (n <= 32 or n <= 96 && k <= 384)
// ============================================================================
struct SkinnyCtx {
    GlobalTensor<float> aGm;
    GlobalTensor<float> bGm;
    GlobalTensor<float> cGm;
    LocalTensor<float> aStage;
    LocalTensor<float> bStage;
    LocalTensor<float> ar;
    LocalTensor<float> ai;
    LocalTensor<float> br;
    LocalTensor<float> bi;
    LocalTensor<float> accRe;
    LocalTensor<float> accIm;
    LocalTensor<float> accReErr;
    LocalTensor<float> accImErr;
    LocalTensor<float> aHi;
    LocalTensor<float> aLo;
    LocalTensor<float> bHi;
    LocalTensor<float> bLo;
    LocalTensor<float> pVec;
    LocalTensor<float> peVec;
    LocalTensor<float> tmp0;
    LocalTensor<float> tmp1;
    LocalTensor<float> maxSlots;
    LocalTensor<float> maxWork;
    LocalTensor<int32_t> baseIdx;
    LocalTensor<int32_t> aIdxRe;
    LocalTensor<int32_t> aIdxIm;
    LocalTensor<int32_t> bIdxRe;
    LocalTensor<int32_t> bIdxIm;
    LocalTensor<float> cScalar;
};

template <bool IS_TRANS>
__aicore__ inline void InitSkinnyCtxFromSlab(
    const LocalTensor<float>& ub, SkinnyCtx& ctx, GM_ADDR a, GM_ADDR b, GM_ADDR c, uint32_t chunk)
{
    ctx.aGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(a));
    ctx.bGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(b));
    ctx.cGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(c));

    constexpr uint32_t stageFloats = IS_TRANS ? (SKINNY_DOT_CHUNK * cblas3::COMPLEX_ELENUM)
                                              : (SKINNY_N_K_CHUNK * SKINNY_N_PAD_FLOATS);
    const uint32_t v0 = 2U * stageFloats;
    const uint32_t idx0 = v0 + 16U * chunk + 160U;
    ctx.aStage = ub[0U];
    ctx.bStage = ub[stageFloats];
    ctx.ar = ub[v0];
    ctx.ai = ub[v0 + chunk];
    ctx.br = ub[v0 + 2U * chunk];
    ctx.bi = ub[v0 + 3U * chunk];
    ctx.accRe = ub[v0 + 4U * chunk];
    ctx.accIm = ub[v0 + 5U * chunk];
    ctx.accReErr = ub[v0 + 6U * chunk];
    ctx.accImErr = ub[v0 + 7U * chunk];
    ctx.aHi = ub[v0 + 8U * chunk];
    ctx.aLo = ub[v0 + 9U * chunk];
    ctx.bHi = ub[v0 + 10U * chunk];
    ctx.bLo = ub[v0 + 11U * chunk];
    ctx.pVec = ub[v0 + 12U * chunk];
    ctx.peVec = ub[v0 + 13U * chunk];
    ctx.tmp0 = ub[v0 + 14U * chunk];
    ctx.tmp1 = ub[v0 + 15U * chunk];
    ctx.maxSlots = ub[v0 + 16U * chunk];
    ctx.maxWork = ub[v0 + 16U * chunk + 32U];
    ctx.baseIdx = ub[idx0].ReinterpretCast<int32_t>();
    ctx.aIdxRe = ub[idx0 + chunk].ReinterpretCast<int32_t>();
    ctx.aIdxIm = ub[idx0 + 2U * chunk].ReinterpretCast<int32_t>();
    ctx.bIdxRe = ub[idx0 + 3U * chunk].ReinterpretCast<int32_t>();
    ctx.bIdxIm = ub[idx0 + 4U * chunk].ReinterpretCast<int32_t>();
    ctx.cScalar = ub[idx0 + 5U * chunk];
}

template <bool IS_TRANS>
__aicore__ inline void LoadSkinnyChunkPlanes(
    const SkinnyCtx& ctx, const CsyrkxDirectTilingData& tiling, uint64_t aColBase, uint64_t bColBase, uint32_t kOff,
    uint32_t len, uint32_t nPadFloats)
{
    DataCopyPadExtParams<float> padParams{false, 0U, 0U, 0.0F};
    if constexpr (IS_TRANS) {
        DataCopyExtParams inP{1U, len * cblas3::COMPLEX_ELENUM * static_cast<uint32_t>(sizeof(float)), 0U, 0U, 0U};
        const uint64_t kOffF = static_cast<uint64_t>(kOff) * cblas3::COMPLEX_ELENUM;
        DataCopyPad(ctx.aStage, ctx.aGm[aColBase + kOffF], inP, padParams);
        DataCopyPad(ctx.bStage, ctx.bGm[bColBase + kOffF], inP, padParams);
    } else {
        LoadCols2DToUb(ctx.aStage, ctx.aGm, kOff, len, tiling.n, tiling.lda, nPadFloats, false);
        LoadCols2DToUb(ctx.bStage, ctx.bGm, kOff, len, tiling.n, tiling.ldb, nPadFloats, false);
    }
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

    if constexpr (IS_TRANS) {
        const uint16_t reps = static_cast<uint16_t>(cblas3::CeilDivU(
            len * cblas3::COMPLEX_ELENUM * static_cast<uint32_t>(sizeof(float)), cblas3::BYTENUM_REPEAT));
        uint64_t rsvdCnt = 0U;
        GatherMask(ctx.ar, ctx.aStage, 1, false, 0, {1, reps, 8, 8}, rsvdCnt);
        GatherMask(ctx.ai, ctx.aStage, 2, false, 0, {1, reps, 8, 8}, rsvdCnt);
        GatherMask(ctx.br, ctx.bStage, 1, false, 0, {1, reps, 8, 8}, rsvdCnt);
        GatherMask(ctx.bi, ctx.bStage, 2, false, 0, {1, reps, 8, 8}, rsvdCnt);
    } else {
        Gather(ctx.ar, ctx.aStage, ctx.aIdxRe.ReinterpretCast<uint32_t>(), 0U, len);
        Gather(ctx.ai, ctx.aStage, ctx.aIdxIm.ReinterpretCast<uint32_t>(), 0U, len);
        Gather(ctx.br, ctx.bStage, ctx.bIdxRe.ReinterpretCast<uint32_t>(), 0U, len);
        Gather(ctx.bi, ctx.bStage, ctx.bIdxIm.ReinterpretCast<uint32_t>(), 0U, len);
    }
    PipeBarrier<PIPE_V>();
    SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
}

__aicore__ inline bool CheckSkinnyChunkExtreme(const SkinnyCtx& ctx, uint32_t len)
{
    Abs(ctx.aHi, ctx.ar, len);
    Abs(ctx.aLo, ctx.ai, len);
    Abs(ctx.bHi, ctx.br, len);
    Abs(ctx.bLo, ctx.bi, len);
    PipeBarrier<PIPE_V>();
    Max(ctx.aHi, ctx.aHi, ctx.aLo, len);
    Max(ctx.bHi, ctx.bHi, ctx.bLo, len);
    PipeBarrier<PIPE_V>();
    Max(ctx.aHi, ctx.aHi, ctx.bHi, len);
    PipeBarrier<PIPE_V>();
    FastReduceMaxAbsToSlots(ctx.maxSlots, ctx.aHi, ctx.maxWork, len);
    PipeBarrier<PIPE_V>();
    SetFlag<HardEvent::V_S>(EVENT_ID0);
    WaitFlag<HardEvent::V_S>(EVENT_ID0);
    return !(ReadFastReduceMaxSlots(ctx.maxSlots, len) <= 1.0e14F);
}

template <bool IS_TRANS>
__aicore__ inline bool AccumulateSkinnyDot(
    const SkinnyCtx& ctx, const CsyrkxDirectTilingData& tiling, uint32_t row, uint32_t col, uint32_t chunk,
    uint32_t nPadFloats)
{
    Duplicate(ctx.accRe, 0.0F, chunk);
    Duplicate(ctx.accIm, 0.0F, chunk);
    Duplicate(ctx.accReErr, 0.0F, chunk);
    Duplicate(ctx.accImErr, 0.0F, chunk);
    if constexpr (!IS_TRANS) {
        Adds(ctx.aIdxRe, ctx.baseIdx, static_cast<int32_t>(row * cblas3::COMPLEX_ELENUM * sizeof(float)), chunk);
        Adds(ctx.aIdxIm, ctx.baseIdx, static_cast<int32_t>((row * cblas3::COMPLEX_ELENUM + 1U) * sizeof(float)), chunk);
        Adds(ctx.bIdxRe, ctx.baseIdx, static_cast<int32_t>(col * cblas3::COMPLEX_ELENUM * sizeof(float)), chunk);
        Adds(ctx.bIdxIm, ctx.baseIdx, static_cast<int32_t>((col * cblas3::COMPLEX_ELENUM + 1U) * sizeof(float)), chunk);
    }
    PipeBarrier<PIPE_V>();

    const uint64_t aColBase = static_cast<uint64_t>(row) * tiling.lda * cblas3::COMPLEX_ELENUM;
    const uint64_t bColBase = static_cast<uint64_t>(col) * tiling.ldb * cblas3::COMPLEX_ELENUM;
    for (uint32_t kOff = 0U; kOff < tiling.k; kOff += chunk) {
        const uint32_t len = (kOff + chunk > tiling.k) ? (tiling.k - kOff) : chunk;
        LoadSkinnyChunkPlanes<IS_TRANS>(ctx, tiling, aColBase, bColBase, kOff, len, nPadFloats);
        if (CheckSkinnyChunkExtreme(ctx, len)) {
            return true;
        }
        VecTwoProdAccumulate(
            ctx.accRe, ctx.accReErr, ctx.ar, ctx.br, ctx.aHi, ctx.aLo, ctx.bHi, ctx.bLo, ctx.pVec, ctx.peVec, ctx.tmp0,
            ctx.tmp1, len, false);
        VecTwoProdAccumulate(
            ctx.accRe, ctx.accReErr, ctx.ai, ctx.bi, ctx.aHi, ctx.aLo, ctx.bHi, ctx.bLo, ctx.pVec, ctx.peVec, ctx.tmp0,
            ctx.tmp1, len, true);
        VecTwoProdAccumulate(
            ctx.accIm, ctx.accImErr, ctx.ar, ctx.bi, ctx.aHi, ctx.aLo, ctx.bHi, ctx.bLo, ctx.pVec, ctx.peVec, ctx.tmp0,
            ctx.tmp1, len, false);
        VecTwoProdAccumulate(
            ctx.accIm, ctx.accImErr, ctx.ai, ctx.br, ctx.aHi, ctx.aLo, ctx.bHi, ctx.bLo, ctx.pVec, ctx.peVec, ctx.tmp0,
            ctx.tmp1, len, false);
    }
    return false;
}

__aicore__ inline void ReduceAndStoreSkinnyPair(
    const SkinnyCtx& ctx, const CsyrkxDirectTilingData& tiling, uint32_t row, uint32_t col, uint32_t chunk,
    bool applyBeta)
{
    for (uint32_t half = chunk >> 1U; half >= 64U; half >>= 1U) {
        VecDDAddHalf(ctx.accRe, ctx.accReErr, ctx.aHi, ctx.aLo, ctx.bHi, half);
        VecDDAddHalf(ctx.accIm, ctx.accImErr, ctx.aHi, ctx.aLo, ctx.bHi, half);
    }
    SetFlag<HardEvent::V_S>(EVENT_ID0);
    WaitFlag<HardEvent::V_S>(EVENT_ID0);

    float sReHi = 0.0F;
    float sReLo = 0.0F;
    float sImHi = 0.0F;
    float sImLo = 0.0F;
    const uint32_t scalarRedLen = (chunk < 64U) ? chunk : 64U;
    for (uint32_t i = 0U; i < scalarRedLen; ++i) {
        FloatDDAdd(sReHi, sReLo, ctx.accRe.GetValue(i), ctx.accReErr.GetValue(i));
        FloatDDAdd(sImHi, sImLo, ctx.accIm.GetValue(i), ctx.accImErr.GetValue(i));
    }
    SetFlag<HardEvent::S_V>(EVENT_ID0);
    WaitFlag<HardEvent::S_V>(EVENT_ID0);

    const uint64_t cOff = (static_cast<uint64_t>(col) * tiling.ldc + row) * cblas3::COMPLEX_ELENUM;
    float cRe = 0.0F;
    float cIm = 0.0F;
    if (applyBeta) {
        DataCopyPadExtParams<float> padParams{false, 0U, 0U, 0.0F};
        DataCopyExtParams cP{1U, 2U * static_cast<uint32_t>(sizeof(float)), 0U, 0U, 0U};
        DataCopyPad(ctx.cScalar, ctx.cGm[cOff], cP, padParams);
        SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
        cRe = ctx.cScalar.GetValue(0U);
        cIm = ctx.cScalar.GetValue(1U);
    }
    float outRe = 0.0F;
    float outIm = 0.0F;
    FinalizeComplexDD(
        sReHi, sReLo, 0, sImHi, sImLo, 0, tiling.alphaRe, tiling.alphaIm, applyBeta, tiling.betaRe, tiling.betaIm, cRe,
        cIm, outRe, outIm);

    ctx.cScalar.SetValue(0U, outRe);
    ctx.cScalar.SetValue(1U, outIm);
    SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
    DataCopyExtParams outP{1U, 2U * static_cast<uint32_t>(sizeof(float)), 0U, 0U, 0U};
    DataCopyPad(ctx.cGm[cOff], ctx.cScalar, outP);
    SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
}

template <bool IS_TRANS>
__aicore__ inline void SkinnyKernelBody(GM_ADDR a, GM_ADDR b, GM_ADDR c, const CsyrkxDirectTilingData& tiling)
{
    const uint32_t coreNum = static_cast<uint32_t>(GetBlockNum());
    if (coreNum == 0U || tiling.n == 0U || tiling.k == 0U) {
        return;
    }
    const uint32_t coreIdx = static_cast<uint32_t>(GetBlockIdx());
    const bool isUpper = (tiling.uploMode == CBLAS3_UPLO_UPPER);
    const bool applyBeta = (tiling.isBetaZero == 0U);
    const uint32_t numPairs = (tiling.n * (tiling.n + 1U)) / 2U;

    const uint32_t nPadFloats = cblas3::AlignUpU(tiling.n * cblas3::COMPLEX_ELENUM, 8U);
    uint32_t chunk = SKINNY_DOT_CHUNK;
    if constexpr (!IS_TRANS) {
        const uint32_t maxStageFloats = SKINNY_N_K_CHUNK * SKINNY_N_PAD_FLOATS;
        const uint32_t rawChunk = (nPadFloats > 0U) ? (maxStageFloats / nPadFloats) : 1U;
        chunk = (rawChunk >= 128U) ? 128U : ((rawChunk >= 64U) ? 64U : 32U);
    }

    constexpr uint32_t SKINNY_UB_FLOATS = IS_TRANS ? 26000U : 20480U;
    TPipe pipe;
    TBuf<TPosition::VECCALC> ubBuf;
    pipe.InitBuffer(ubBuf, SKINNY_UB_FLOATS * sizeof(float));
    SkinnyCtx ctx;
    InitSkinnyCtxFromSlab<IS_TRANS>(ubBuf.Get<float>(), ctx, a, b, c, chunk);

    if constexpr (!IS_TRANS) {
        CreateVecIndex(ctx.baseIdx, 0, chunk);
        PipeBarrier<PIPE_V>();
        Muls(ctx.baseIdx, ctx.baseIdx, static_cast<int32_t>(nPadFloats * sizeof(float)), chunk);
        PipeBarrier<PIPE_V>();
    }

    for (uint32_t pairIdx = coreIdx; pairIdx < numPairs; pairIdx += coreNum) {
        uint32_t row = 0U;
        uint32_t col = 0U;
        MapPairIdxToRowCol(pairIdx, tiling.n, isUpper, row, col);
        if (AccumulateSkinnyDot<IS_TRANS>(ctx, tiling, row, col, chunk, nPadFloats)) {
            ComputePairExtremeDD(ctx.aGm, ctx.bGm, ctx.cGm, ctx.aStage, ctx.bStage, ctx.cScalar, row, col, tiling);
            continue;
        }
        ReduceAndStoreSkinnyPair(ctx, tiling, row, col, chunk, applyBeta);
    }
}

// ============================================================================
//  Direct AIV Brcb+MulAddDst Low-K Kernel (n > 96, k <= 8, general beta)
// ============================================================================
constexpr uint32_t BRCB_TILE_M = CBLAS3_TILE_M;
constexpr uint32_t BRCB_TILE_N = CBLAS3_TILE_N;
constexpr uint32_t BRCB_HALF_C = 64U;
constexpr uint32_t BRCB_BATCH_C = 16U;
constexpr uint32_t BRCB_UB_FLOATS = 43008U;

struct BrcbCtx {
    GlobalTensor<float> aGm;
    GlobalTensor<float> bGm;
    GlobalTensor<float> cGm;
    LocalTensor<float> ar;
    LocalTensor<float> ai;
    LocalTensor<float> negAi;
    LocalTensor<float> br;
    LocalTensor<float> bi;
    LocalTensor<float> brBrcb;
    LocalTensor<float> biBrcb;
    LocalTensor<float> outRe;
    LocalTensor<float> outIm;
    LocalTensor<float> tmpA;
    LocalTensor<float> prod0;
    LocalTensor<float> prod1;
    LocalTensor<float> prod2;
    LocalTensor<float> prod3;
    LocalTensor<float> scratch1;
    LocalTensor<float> interTmp;
    LocalTensor<float> cIn[2];
    LocalTensor<float> cOut[2];
    LocalTensor<int32_t> shiftIdxI[3];
    LocalTensor<uint32_t> shiftIdx[3];
    LocalTensor<int32_t> tBaseIdxAI;
    LocalTensor<int32_t> tBaseIdxBI;
    LocalTensor<int32_t> tTmpIdx0I;
    LocalTensor<int32_t> tTmpIdx1I;
    LocalTensor<uint32_t> tTmpIdx0U;
    LocalTensor<uint32_t> tTmpIdx1U;
    LocalTensor<float> maxSlotsA;
    LocalTensor<float> maxSlotsB;
    uint64_t srcOutReIm[16];
    uint64_t cOutPtr[2][16];
    uint64_t tmpAPtr[16];
    uint64_t interTmpPtr[16];
};

__aicore__ inline void InitBrcbCtx(const LocalTensor<float>& ub, BrcbCtx& ctx, GM_ADDR a, GM_ADDR b, GM_ADDR c)
{
    ctx.aGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(a));
    ctx.bGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(b));
    ctx.cGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(c));

    ctx.ar = ub[0U];
    ctx.ai = ub[1088U];
    ctx.negAi = ub[2176U];
    ctx.br = ub[3200U];
    ctx.bi = ub[3712U];
    ctx.brBrcb = ub[4288U];
    ctx.biBrcb = ub[5376U];
    ctx.outRe = ub[6464U];
    ctx.outIm = ub[8576U];
    ctx.tmpA = ub[10752U];
    ctx.prod0 = ub[10752U];
    ctx.prod1 = ub[12800U];
    ctx.prod2 = ub[14848U];
    ctx.prod3 = ub[16896U];
    ctx.scratch1 = ub[18944U];
    ctx.interTmp = ub[20992U];
    ctx.cIn[0] = ub[25088U];
    ctx.cIn[1] = ub[29184U];
    ctx.cOut[0] = ub[33280U];
    ctx.cOut[1] = ub[37376U];
    for (uint32_t r = 0U; r < 3U; ++r) {
        ctx.shiftIdxI[r] = ub[41472U + r * 256U].ReinterpretCast<int32_t>();
        ctx.shiftIdx[r] = ub[41472U + r * 256U].ReinterpretCast<uint32_t>();
    }
    ctx.tBaseIdxAI = ub[42240U].ReinterpretCast<int32_t>();
    ctx.tBaseIdxBI = ub[42368U].ReinterpretCast<int32_t>();
    ctx.tTmpIdx0I = ub[42496U].ReinterpretCast<int32_t>();
    ctx.tTmpIdx1I = ub[42624U].ReinterpretCast<int32_t>();
    ctx.tTmpIdx0U = ub[42496U].ReinterpretCast<uint32_t>();
    ctx.tTmpIdx1U = ub[42624U].ReinterpretCast<uint32_t>();
    ctx.maxSlotsA = ub[42752U];
    ctx.maxSlotsB = ub[42784U];
}

__aicore__ inline void InitBrcbPtrTables(BrcbCtx& ctx)
{
    const uint64_t outReBase = reinterpret_cast<uint64_t>(ctx.outRe.GetPhyAddr());
    const uint64_t outImBase = reinterpret_cast<uint64_t>(ctx.outIm.GetPhyAddr());
    const uint64_t tmpABase = reinterpret_cast<uint64_t>(ctx.tmpA.GetPhyAddr());
    const uint64_t interBase = reinterpret_cast<uint64_t>(ctx.interTmp.GetPhyAddr());
    for (uint32_t i = 0U; i < 8U; ++i) {
        ctx.srcOutReIm[i] = outReBase + i * 32U;
        ctx.srcOutReIm[8U + i] = outImBase + i * 32U;
    }
    for (uint32_t i = 0U; i < 16U; ++i) {
        ctx.tmpAPtr[i] = tmpABase + i * 32U;
        ctx.interTmpPtr[i] = interBase + i * 32U;
        ctx.cOutPtr[0][i] = reinterpret_cast<uint64_t>(ctx.cOut[0].GetPhyAddr()) + i * 32U;
        ctx.cOutPtr[1][i] = reinterpret_cast<uint64_t>(ctx.cOut[1].GetPhyAddr()) + i * 32U;
    }
}

__aicore__ inline void InitBrcbTables(
    BrcbCtx& ctx, const CsyrkxDirectTilingData& tiling, bool isUpper, bool fastTrans1D)
{
    if (!isUpper) {
        LocalTensor<int32_t> baseI = ctx.tmpA.ReinterpretCast<int32_t>();
        for (uint32_t f = 0U; f < 8U; ++f) {
            baseI.SetValue(f, static_cast<int32_t>(f * sizeof(float)));
        }
        SetFlag<HardEvent::S_V>(EVENT_ID2);
        WaitFlag<HardEvent::S_V>(EVENT_ID2);
        for (uint32_t span = 8U; span < 256U; span <<= 1U) {
            Adds(baseI[span], baseI, static_cast<int32_t>(span * sizeof(float)), span);
            PipeBarrier<PIPE_V>();
        }
        for (uint32_t r = 0U; r < 3U; ++r) {
            Adds(ctx.shiftIdxI[r], baseI, static_cast<int32_t>((r + 1U) * cblas3::COMPLEX_ELENUM * sizeof(float)),
                 256U);
        }
        PipeBarrier<PIPE_V>();
        for (uint32_t r = 0U; r < 3U; ++r) {
            Mins(ctx.shiftIdxI[r], ctx.shiftIdxI[r], static_cast<int32_t>(255U * sizeof(float)), 256U);
        }
        PipeBarrier<PIPE_V>();
    }
    if (fastTrans1D) {
        const int32_t stepA = static_cast<int32_t>(tiling.lda * cblas3::COMPLEX_ELENUM * sizeof(float));
        const int32_t stepB = static_cast<int32_t>(tiling.ldb * cblas3::COMPLEX_ELENUM * sizeof(float));
        for (uint32_t r = 0U; r < 8U; ++r) {
            ctx.tBaseIdxAI.SetValue(r, static_cast<int32_t>(r) * stepA);
            ctx.tBaseIdxBI.SetValue(r, static_cast<int32_t>(r) * stepB);
        }
        SetFlag<HardEvent::S_V>(EVENT_ID2);
        WaitFlag<HardEvent::S_V>(EVENT_ID2);
        for (uint32_t span = 8U; span < 128U; span <<= 1U) {
            Adds(ctx.tBaseIdxAI[span], ctx.tBaseIdxAI, static_cast<int32_t>(span) * stepA, span);
            if (span < 64U) {
                Adds(ctx.tBaseIdxBI[span], ctx.tBaseIdxBI, static_cast<int32_t>(span) * stepB, span);
            }
            PipeBarrier<PIPE_V>();
        }
    }
    InitBrcbPtrTables(ctx);
}

__aicore__ inline void TransposeBrcbMatrix5HD(
    uint64_t rawBase, uint64_t reBase, uint64_t imBase, uint32_t count, uint32_t planeCols, uint32_t rawStrideT,
    uint8_t transRep, uint16_t dstRepStride, uint16_t srcRepStride)
{
    uint64_t srcList[16];
    uint64_t dstList[16];
    for (uint32_t g = 0U; g < count; g += 16U) {
        for (uint32_t cIdx = 0U; cIdx < 16U; ++cIdx) {
            srcList[cIdx] = (g + cIdx < count) ? (rawBase + (g + cIdx) * rawStrideT * sizeof(float)) : rawBase;
        }
        for (uint32_t lane = 0U; lane < 8U; ++lane) {
            const uint32_t r = lane >> 1U;
            const uint64_t planeBase = ((lane & 1U) == 0U) ? reBase : imBase;
            dstList[2U * lane] = planeBase + (r * planeCols + g) * sizeof(float);
            dstList[2U * lane + 1U] = planeBase + (r * planeCols + g + 8U) * sizeof(float);
        }
        TransDataTo5HDParams p5hd(false, false, transRep, dstRepStride, srcRepStride);
        TransDataTo5HD<float>(dstList, srcList, p5hd);
    }
}

__aicore__ inline void GatherBrcbTrans1D(
    const BrcbCtx& ctx, uint32_t k, uint32_t validRows, uint32_t cCnt)
{
    for (uint32_t p = 0U; p < k; ++p) {
        const int32_t reOff = static_cast<int32_t>(p * cblas3::COMPLEX_ELENUM * sizeof(float));
        const int32_t imOff = reOff + static_cast<int32_t>(sizeof(float));
        Adds(ctx.tTmpIdx0I, ctx.tBaseIdxAI, reOff, 128U);
        Adds(ctx.tTmpIdx1I, ctx.tBaseIdxAI, imOff, 128U);
        PipeBarrier<PIPE_V>();
        Gather(ctx.ar[p * BRCB_TILE_N], ctx.tmpA, ctx.tTmpIdx0U, 0U, validRows);
        Gather(ctx.ai[p * BRCB_TILE_N], ctx.tmpA, ctx.tTmpIdx1U, 0U, validRows);
        Adds(ctx.tTmpIdx0I, ctx.tBaseIdxBI, reOff, 64U);
        Adds(ctx.tTmpIdx1I, ctx.tBaseIdxBI, imOff, 64U);
        PipeBarrier<PIPE_V>();
        Gather(ctx.br[p * BRCB_HALF_C], ctx.interTmp, ctx.tTmpIdx0U, 0U, cCnt);
        Gather(ctx.bi[p * BRCB_HALF_C], ctx.interTmp, ctx.tTmpIdx1U, 0U, cCnt);
        PipeBarrier<PIPE_V>();
    }
}

__aicore__ inline void LoadBrcbHalfTileTrans(
    const BrcbCtx& ctx, const CsyrkxDirectTilingData& tiling, uint32_t rowBase, uint32_t validRows,
    uint32_t halfColBase, uint32_t cCnt, bool fastTrans1D)
{
    const uint32_t k = tiling.k;
    const uint32_t kBlock = cblas3::AlignUpU(k, 4U);
    const uint32_t rawStrideT = kBlock * cblas3::COMPLEX_ELENUM;
    const DataCopyPadExtParams<float> noPad{false, 0U, 0U, 0.0F};
    if (fastTrans1D) {
        const uint32_t aBytes = validRows * tiling.lda * cblas3::COMPLEX_ELENUM * static_cast<uint32_t>(sizeof(float));
        const uint32_t bBytes = cCnt * tiling.ldb * cblas3::COMPLEX_ELENUM * static_cast<uint32_t>(sizeof(float));
        DataCopyExtParams aP{1U, aBytes, 0U, 0U, 0U};
        DataCopyExtParams bP{1U, bBytes, 0U, 0U, 0U};
        DataCopyPad(ctx.tmpA, ctx.aGm[static_cast<uint64_t>(rowBase) * tiling.lda * cblas3::COMPLEX_ELENUM], aP, noPad);
        DataCopyPad(ctx.interTmp, ctx.bGm[static_cast<uint64_t>(halfColBase) * tiling.ldb * cblas3::COMPLEX_ELENUM], bP,
                    noPad);
    } else {
        LoadCols2DToUb(ctx.prod0, ctx.aGm, rowBase, validRows, k, tiling.lda, rawStrideT, true, EVENT_ID2);
        LoadCols2DToUb(ctx.prod1, ctx.bGm, halfColBase, cCnt, k, tiling.ldb, rawStrideT, true, EVENT_ID2);
    }
    if (validRows < BRCB_TILE_N) {
        Duplicate(ctx.ar, 0.0F, k * BRCB_TILE_N);
        Duplicate(ctx.ai, 0.0F, k * BRCB_TILE_N);
    }
    if (cCnt < BRCB_HALF_C) {
        Duplicate(ctx.br, 0.0F, k * BRCB_HALF_C);
        Duplicate(ctx.bi, 0.0F, k * BRCB_HALF_C);
    }
    SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
    if (validRows < BRCB_TILE_N || cCnt < BRCB_HALF_C) {
        PipeBarrier<PIPE_V>();
    }
    if (fastTrans1D) {
        GatherBrcbTrans1D(ctx, k, validRows, cCnt);
        return;
    }
    const uint8_t transRep = static_cast<uint8_t>(kBlock / 4U);
    const uint16_t srcRepStride = (transRep == 1U) ? 0U : 1U;
    TransposeBrcbMatrix5HD(
        reinterpret_cast<uint64_t>(ctx.prod0.GetPhyAddr()), reinterpret_cast<uint64_t>(ctx.ar.GetPhyAddr()),
        reinterpret_cast<uint64_t>(ctx.ai.GetPhyAddr()), validRows, BRCB_TILE_N, rawStrideT, transRep,
        (transRep == 1U) ? 0U : 64U, srcRepStride);
    TransposeBrcbMatrix5HD(
        reinterpret_cast<uint64_t>(ctx.prod1.GetPhyAddr()), reinterpret_cast<uint64_t>(ctx.br.GetPhyAddr()),
        reinterpret_cast<uint64_t>(ctx.bi.GetPhyAddr()), cCnt, BRCB_HALF_C, rawStrideT, transRep,
        (transRep == 1U) ? 0U : 32U, srcRepStride);
    PipeBarrier<PIPE_V>();
}

__aicore__ inline void LoadBrcbHalfTileAB(
    const BrcbCtx& ctx, const CsyrkxDirectTilingData& tiling, uint32_t rowBase, uint32_t validRows,
    uint32_t halfColBase, uint32_t cCnt, bool isTrans, bool fastTrans1D)
{
    if (isTrans) {
        LoadBrcbHalfTileTrans(ctx, tiling, rowBase, validRows, halfColBase, cCnt, fastTrans1D);
        return;
    }
    const uint32_t k = tiling.k;
    LoadCols2DToUb(
        ctx.prod0, ctx.aGm[static_cast<uint64_t>(rowBase) * cblas3::COMPLEX_ELENUM], 0ULL, k, validRows, tiling.lda,
        BRCB_TILE_N * cblas3::COMPLEX_ELENUM, validRows < BRCB_TILE_N, EVENT_ID2);
    LoadCols2DToUb(
        ctx.prod1, ctx.bGm[static_cast<uint64_t>(halfColBase) * cblas3::COMPLEX_ELENUM], 0ULL, k, cCnt, tiling.ldb,
        BRCB_HALF_C * cblas3::COMPLEX_ELENUM, cCnt < BRCB_HALF_C, EVENT_ID2);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
    uint64_t rsvdCnt = 0U;
    GatherMask(ctx.ar, ctx.prod0, 1, false, 0, {1, static_cast<uint16_t>(k * 4U), 8, 8}, rsvdCnt);
    GatherMask(ctx.ai, ctx.prod0, 2, false, 0, {1, static_cast<uint16_t>(k * 4U), 8, 8}, rsvdCnt);
    GatherMask(ctx.br, ctx.prod1, 1, false, 0, {1, static_cast<uint16_t>(k * 2U), 8, 8}, rsvdCnt);
    GatherMask(ctx.bi, ctx.prod1, 2, false, 0, {1, static_cast<uint16_t>(k * 2U), 8, 8}, rsvdCnt);
    PipeBarrier<PIPE_V>();
}

__aicore__ inline bool CheckBrcbTileExtreme(const BrcbCtx& ctx, uint32_t k)
{
    const uint32_t aPlaneLen = k * BRCB_TILE_N;
    const uint32_t bPlaneLen = k * BRCB_HALF_C;
    Abs(ctx.prod0, ctx.ar, aPlaneLen);
    Abs(ctx.prod0[1024U], ctx.ai, aPlaneLen);
    Abs(ctx.prod1, ctx.br, bPlaneLen);
    Abs(ctx.prod1[512U], ctx.bi, bPlaneLen);
    Muls(ctx.negAi, ctx.ai, -1.0F, aPlaneLen);
    PipeBarrier<PIPE_V>();
    Max(ctx.prod0, ctx.prod0, ctx.prod0[1024U], aPlaneLen);
    Max(ctx.prod1, ctx.prod1, ctx.prod1[512U], bPlaneLen);
    PipeBarrier<PIPE_V>();
    FastReduceMaxAbsToSlots(ctx.maxSlotsA, ctx.prod0, ctx.prod2, aPlaneLen);
    FastReduceMaxAbsToSlots(ctx.maxSlotsB, ctx.prod1, ctx.prod2[128U], bPlaneLen);
    PipeBarrier<PIPE_V>();
    SetFlag<HardEvent::V_S>(EVENT_ID2);
    WaitFlag<HardEvent::V_S>(EVENT_ID2);
    return !(ReadFastReduceMaxSlots(ctx.maxSlotsA, aPlaneLen) <= TINY_EXT_THRESH) ||
        !(ReadFastReduceMaxSlots(ctx.maxSlotsB, bPlaneLen) <= TINY_EXT_THRESH);
}

__aicore__ inline void ApplyBrcbBatchAlpha(const BrcbCtx& ctx, const CsyrkxDirectTilingData& tiling, uint32_t elems)
{
    if (tiling.alphaIm == 0.0F) {
        if (tiling.alphaRe != 1.0F) {
            Muls(ctx.outRe, ctx.outRe, tiling.alphaRe, elems);
            Muls(ctx.outIm, ctx.outIm, tiling.alphaRe, elems);
            PipeBarrier<PIPE_V>();
        }
        return;
    }
    if (tiling.alphaRe == 0.0F) {
        Muls(ctx.prod1, ctx.outIm, -tiling.alphaIm, elems);
        Muls(ctx.prod3, ctx.outRe, tiling.alphaIm, elems);
        PipeBarrier<PIPE_V>();
        Adds(ctx.outRe, ctx.prod1, 0.0F, elems);
        Adds(ctx.outIm, ctx.prod3, 0.0F, elems);
        PipeBarrier<PIPE_V>();
        return;
    }
    Muls(ctx.prod0, ctx.outRe, tiling.alphaRe, elems);
    Muls(ctx.prod1, ctx.outIm, tiling.alphaIm, elems);
    Muls(ctx.prod2, ctx.outIm, tiling.alphaRe, elems);
    Muls(ctx.prod3, ctx.outRe, tiling.alphaIm, elems);
    PipeBarrier<PIPE_V>();
    Sub(ctx.outRe, ctx.prod0, ctx.prod1, elems);
    Add(ctx.outIm, ctx.prod2, ctx.prod3, elems);
    PipeBarrier<PIPE_V>();
}

__aicore__ inline void ComputeBrcbBatchFmaAndAlpha(
    const BrcbCtx& ctx, const CsyrkxDirectTilingData& tiling, uint32_t cOff, uint32_t bCols, bool twoHalves)
{
    const BinaryRepeatParams mulParams{1U, 1U, 0U, static_cast<uint8_t>(BRCB_TILE_N / 8U), 0U, 1U};
    const uint8_t brcbRep = static_cast<uint8_t>((bCols + 7U) >> 3U);
    const uint8_t mulRep = static_cast<uint8_t>(bCols);
    for (uint32_t p = 0U; p < tiling.k; ++p) {
        Brcb(ctx.brBrcb[p * 128U], ctx.br[p * BRCB_HALF_C + cOff], brcbRep, {1U, 8U});
        Brcb(ctx.biBrcb[p * 128U], ctx.bi[p * BRCB_HALF_C + cOff], brcbRep, {1U, 8U});
    }
    PipeBarrier<PIPE_V>();

    Mul(ctx.outRe, ctx.ar, ctx.brBrcb, 64ULL, mulRep, mulParams);
    Mul(ctx.outIm, ctx.ar, ctx.biBrcb, 64ULL, mulRep, mulParams);
    if (twoHalves) {
        Mul(ctx.outRe[64U], ctx.ar[64U], ctx.brBrcb, 64ULL, mulRep, mulParams);
        Mul(ctx.outIm[64U], ctx.ar[64U], ctx.biBrcb, 64ULL, mulRep, mulParams);
    }
    PipeBarrier<PIPE_V>();
    MulAddDst(ctx.outRe, ctx.negAi, ctx.biBrcb, 64ULL, mulRep, mulParams);
    MulAddDst(ctx.outIm, ctx.ai, ctx.brBrcb, 64ULL, mulRep, mulParams);
    if (twoHalves) {
        MulAddDst(ctx.outRe[64U], ctx.negAi[64U], ctx.biBrcb, 64ULL, mulRep, mulParams);
        MulAddDst(ctx.outIm[64U], ctx.ai[64U], ctx.brBrcb, 64ULL, mulRep, mulParams);
    }
    PipeBarrier<PIPE_V>();

    for (uint32_t p = 1U; p < tiling.k; ++p) {
        const uint32_t aOff = p * BRCB_TILE_N;
        const uint32_t bcOff = p * 128U;
        MulAddDst(ctx.outRe, ctx.ar[aOff], ctx.brBrcb[bcOff], 64ULL, mulRep, mulParams);
        MulAddDst(ctx.outIm, ctx.ar[aOff], ctx.biBrcb[bcOff], 64ULL, mulRep, mulParams);
        if (twoHalves) {
            MulAddDst(ctx.outRe[64U], ctx.ar[aOff + 64U], ctx.brBrcb[bcOff], 64ULL, mulRep, mulParams);
            MulAddDst(ctx.outIm[64U], ctx.ar[aOff + 64U], ctx.biBrcb[bcOff], 64ULL, mulRep, mulParams);
        }
        PipeBarrier<PIPE_V>();
        MulAddDst(ctx.outRe, ctx.negAi[aOff], ctx.biBrcb[bcOff], 64ULL, mulRep, mulParams);
        MulAddDst(ctx.outIm, ctx.ai[aOff], ctx.brBrcb[bcOff], 64ULL, mulRep, mulParams);
        if (twoHalves) {
            MulAddDst(ctx.outRe[64U], ctx.negAi[aOff + 64U], ctx.biBrcb[bcOff], 64ULL, mulRep, mulParams);
            MulAddDst(ctx.outIm[64U], ctx.ai[aOff + 64U], ctx.brBrcb[bcOff], 64ULL, mulRep, mulParams);
        }
        PipeBarrier<PIPE_V>();
    }
    ApplyBrcbBatchAlpha(ctx, tiling, bCols * BRCB_TILE_N);
}

__aicore__ inline void ShiftBrcbLowerDiagCols(
    const BrcbCtx& ctx, uint32_t cur, uint32_t cBegin, uint32_t cOff, uint32_t bCols, uint32_t validRows)
{
    for (uint32_t j = 0U; j < bCols; ++j) {
        const uint32_t localCol = cBegin + cOff + j;
        const uint32_t rem = localCol & 3U;
        if (rem != 0U && localCol < validRows) {
            const uint32_t baseRow = localCol & ~3U;
            const uint32_t fLen = (validRows - localCol) * cblas3::COMPLEX_ELENUM;
            Gather(
                ctx.interTmp[j * BRCB_TILE_N * cblas3::COMPLEX_ELENUM],
                ctx.cOut[cur][j * BRCB_TILE_N * cblas3::COMPLEX_ELENUM + baseRow * cblas3::COMPLEX_ELENUM],
                ctx.shiftIdx[rem - 1U], 0U, fLen);
        }
    }
    PipeBarrier<PIPE_V>();
    for (uint32_t j = 0U; j < bCols; ++j) {
        const uint32_t localCol = cBegin + cOff + j;
        if ((localCol & 3U) != 0U && localCol < validRows) {
            const uint32_t fLen = (validRows - localCol) * cblas3::COMPLEX_ELENUM;
            Adds(
                ctx.cOut[cur][j * BRCB_TILE_N * cblas3::COMPLEX_ELENUM],
                ctx.interTmp[j * BRCB_TILE_N * cblas3::COMPLEX_ELENUM], 0.0F, fLen);
        }
    }
    PipeBarrier<PIPE_V>();
}

__aicore__ inline void ApplyBrcbBetaAndLowerShift(
    const BrcbCtx& ctx, const CsyrkxDirectTilingData& tiling, uint32_t cur, uint32_t cBegin, uint32_t cOff,
    uint32_t bCols, uint32_t validRows, bool isDiag, bool isUpper, bool applyBeta, bool (&vWaitMte3)[2],
    bool (&vUsedForMte2)[2])
{
    const event_t ev = (cur == 0U) ? EVENT_ID0 : EVENT_ID1;
    const uint32_t batchElems = bCols * BRCB_TILE_N;
    if (!applyBeta) {
        if (vWaitMte3[cur]) {
            WaitFlag<HardEvent::MTE3_V>(ev);
            vWaitMte3[cur] = false;
        }
        InterleavePlanes5HDPrebuilt(ctx.cOutPtr[cur], ctx.interTmpPtr, ctx.srcOutReIm, batchElems);
    } else if (tiling.betaIm == 0.0F) {
        InterleavePlanes5HDPrebuilt(ctx.tmpAPtr, ctx.interTmpPtr, ctx.srcOutReIm, batchElems);
        WaitFlag<HardEvent::MTE2_V>(ev);
        const uint32_t fElems = batchElems * cblas3::COMPLEX_ELENUM;
        if (tiling.betaRe != 1.0F) {
            Muls(ctx.cIn[cur], ctx.cIn[cur], tiling.betaRe, fElems);
            PipeBarrier<PIPE_V>();
        }
        if (vWaitMte3[cur]) {
            WaitFlag<HardEvent::MTE3_V>(ev);
            vWaitMte3[cur] = false;
        }
        Add(ctx.cOut[cur], ctx.cIn[cur], ctx.tmpA, fElems);
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_MTE2>(ev);
        vUsedForMte2[cur] = true;
    } else {
        WaitFlag<HardEvent::MTE2_V>(ev);
        ApplyBetaFromLoadedStage(
            ctx.cIn[cur], ctx.outRe, ctx.outIm, ctx.prod0, ctx.prod2, ctx.prod3, ctx.scratch1, batchElems,
            tiling.betaRe, tiling.betaIm);
        SetFlag<HardEvent::V_MTE2>(ev);
        vUsedForMte2[cur] = true;
        if (vWaitMte3[cur]) {
            WaitFlag<HardEvent::MTE3_V>(ev);
            vWaitMte3[cur] = false;
        }
        InterleavePlanes5HDPrebuilt(ctx.cOutPtr[cur], ctx.interTmpPtr, ctx.srcOutReIm, batchElems);
    }
    if (isDiag && !isUpper) {
        ShiftBrcbLowerDiagCols(ctx, cur, cBegin, cOff, bCols, validRows);
    }
}

__aicore__ inline void StoreBrcbBatch(
    const BrcbCtx& ctx, const CsyrkxDirectTilingData& tiling, uint32_t cur, uint32_t rowBase, uint32_t validRows,
    uint32_t halfColBase, uint32_t cBegin, uint32_t cOff, uint32_t bCols, bool isDiag, bool isUpper, uint32_t colBytes,
    uint32_t ubGapBlocks, uint64_t cGmGapBytes, bool can2DC, uint64_t cBatchOff)
{
    const event_t ev = (cur == 0U) ? EVENT_ID0 : EVENT_ID1;
    SetFlag<HardEvent::V_MTE3>(ev);
    WaitFlag<HardEvent::V_MTE3>(ev);
    if (!isDiag) {
        if (bCols > 1U && can2DC) {
            DataCopyExtParams cOutP{
                static_cast<uint16_t>(bCols), colBytes, ubGapBlocks, static_cast<uint32_t>(cGmGapBytes), 0U};
            DataCopyPad(ctx.cGm[cBatchOff], ctx.cOut[cur], cOutP);
            return;
        }
        DataCopyExtParams cOutP{1U, colBytes, 0U, 0U, 0U};
        for (uint32_t j = 0U; j < bCols; ++j) {
            const uint64_t jOff =
                (static_cast<uint64_t>(halfColBase + cOff + j) * tiling.ldc + rowBase) * cblas3::COMPLEX_ELENUM;
            DataCopyPad(ctx.cGm[jOff], ctx.cOut[cur][j * BRCB_TILE_N * cblas3::COMPLEX_ELENUM], cOutP);
        }
        return;
    }
    for (uint32_t j = 0U; j < bCols; ++j) {
        const uint32_t localCol = cBegin + cOff + j;
        const uint32_t col = halfColBase + cOff + j;
        if (isUpper) {
            const uint32_t len = (localCol + 1U <= validRows) ? (localCol + 1U) : validRows;
            const uint64_t jOff = (static_cast<uint64_t>(col) * tiling.ldc + rowBase) * cblas3::COMPLEX_ELENUM;
            DataCopyExtParams cOutP{
                1U, len * cblas3::COMPLEX_ELENUM * static_cast<uint32_t>(sizeof(float)), 0U, 0U, 0U};
            DataCopyPad(ctx.cGm[jOff], ctx.cOut[cur][j * BRCB_TILE_N * cblas3::COMPLEX_ELENUM], cOutP);
        } else if (localCol < validRows) {
            const uint32_t len = validRows - localCol;
            const uint64_t jOff =
                (static_cast<uint64_t>(col) * tiling.ldc + (rowBase + localCol)) * cblas3::COMPLEX_ELENUM;
            const uint32_t ubOff = ((localCol & 3U) == 0U)
                ? (j * BRCB_TILE_N * cblas3::COMPLEX_ELENUM + localCol * cblas3::COMPLEX_ELENUM)
                : (j * BRCB_TILE_N * cblas3::COMPLEX_ELENUM);
            DataCopyExtParams cOutP{
                1U, len * cblas3::COMPLEX_ELENUM * static_cast<uint32_t>(sizeof(float)), 0U, 0U, 0U};
            DataCopyPad(ctx.cGm[jOff], ctx.cOut[cur][ubOff], cOutP);
        }
    }
}

__aicore__ inline void PrefetchBrcbC(
    const BrcbCtx& ctx, const CsyrkxDirectTilingData& tiling, uint32_t cur, uint32_t rowBase, uint32_t halfColBase,
    uint32_t cOff, uint32_t bCols, uint32_t colBytes, uint32_t ubGapBlocks, uint64_t cGmGapBytes, bool can2DC,
    uint64_t cBatchOff, bool (&vUsedForMte2)[2])
{
    const event_t ev = (cur == 0U) ? EVENT_ID0 : EVENT_ID1;
    const DataCopyPadExtParams<float> noPad{false, 0U, 0U, 0.0F};
    if (vUsedForMte2[cur]) {
        WaitFlag<HardEvent::V_MTE2>(ev);
        vUsedForMte2[cur] = false;
    }
    if (bCols > 1U && can2DC) {
        DataCopyExtParams cInP{
            static_cast<uint16_t>(bCols), colBytes, static_cast<uint32_t>(cGmGapBytes), ubGapBlocks, 0U};
        DataCopyPad(ctx.cIn[cur], ctx.cGm[cBatchOff], cInP, noPad);
    } else {
        DataCopyExtParams cInP{1U, colBytes, 0U, 0U, 0U};
        for (uint32_t j = 0U; j < bCols; ++j) {
            const uint64_t jOff =
                (static_cast<uint64_t>(halfColBase + cOff + j) * tiling.ldc + rowBase) * cblas3::COMPLEX_ELENUM;
            DataCopyPad(ctx.cIn[cur][j * BRCB_TILE_N * cblas3::COMPLEX_ELENUM], ctx.cGm[jOff], cInP, noPad);
        }
    }
    SetFlag<HardEvent::MTE2_V>(ev);
}

__aicore__ inline void StreamBrcbHalfTileBatches(
    const BrcbCtx& ctx, const CsyrkxDirectTilingData& tiling, uint32_t rowBase, uint32_t validRows,
    uint32_t halfColBase, uint32_t cBegin, uint32_t cCnt, bool isDiag, bool isUpper, bool applyBeta,
    bool (&vWaitMte3)[2], bool (&vUsedForMte2)[2], uint32_t& bSlot)
{
    const uint32_t colBytes = validRows * cblas3::COMPLEX_ELENUM * static_cast<uint32_t>(sizeof(float));
    const uint32_t ubGapBlocks = (BRCB_TILE_N / 4U) - cblas3::CeilDivU(validRows, 4U);
    const uint64_t cGmGapBytes =
        static_cast<uint64_t>(tiling.ldc - validRows) * cblas3::COMPLEX_ELENUM * sizeof(float);
    const bool can2DC = (cGmGapBytes <= MAX_2D_SRC_STRIDE);

    for (uint32_t cOff = 0U; cOff < cCnt; cOff += BRCB_BATCH_C) {
        const uint32_t bCols = (cOff + BRCB_BATCH_C > cCnt) ? (cCnt - cOff) : BRCB_BATCH_C;
        const uint32_t cur = bSlot & 1U;
        const uint64_t cBatchOff =
            (static_cast<uint64_t>(halfColBase + cOff) * tiling.ldc + rowBase) * cblas3::COMPLEX_ELENUM;
        if (applyBeta) {
            PrefetchBrcbC(ctx, tiling, cur, rowBase, halfColBase, cOff, bCols, colBytes, ubGapBlocks, cGmGapBytes,
                          can2DC, cBatchOff, vUsedForMte2);
        }
        ComputeBrcbBatchFmaAndAlpha(ctx, tiling, cOff, bCols, validRows > 64U);
        ApplyBrcbBetaAndLowerShift(
            ctx, tiling, cur, cBegin, cOff, bCols, validRows, isDiag, isUpper, applyBeta, vWaitMte3, vUsedForMte2);
        StoreBrcbBatch(
            ctx, tiling, cur, rowBase, validRows, halfColBase, cBegin, cOff, bCols, isDiag, isUpper, colBytes,
            ubGapBlocks, cGmGapBytes, can2DC, cBatchOff);
        SetFlag<HardEvent::MTE3_V>(cur == 0U ? EVENT_ID0 : EVENT_ID1);
        vWaitMte3[cur] = true;
        ++bSlot;
    }
}

__aicore__ inline void ProcessBrcbHalfTile(
    const BrcbCtx& ctx, const CsyrkxDirectTilingData& tiling, uint32_t mBlocks, uint32_t halfIdx, bool isUpper,
    bool isTrans, bool applyBeta, bool fastTrans1D, bool& hasPrevTile, bool (&vWaitMte3)[2], bool (&vUsedForMte2)[2],
    uint32_t& bSlot)
{
    uint32_t mb = 0U;
    uint32_t nb = 0U;
    ResolveMixTriTile(halfIdx >> 1U, mBlocks, isUpper, mb, nb);
    const uint32_t colBase = mb * BRCB_TILE_M;
    const uint32_t rowBase = nb * BRCB_TILE_N;
    const uint32_t validCols = (colBase + BRCB_TILE_M > tiling.n) ? (tiling.n - colBase) : BRCB_TILE_M;
    const uint32_t validRows = (rowBase + BRCB_TILE_N > tiling.n) ? (tiling.n - rowBase) : BRCB_TILE_N;
    const uint32_t splitCol = (validCols + 1U) / 2U;
    const uint32_t cBegin = ((halfIdx & 1U) == 0U) ? 0U : splitCol;
    const uint32_t cCnt = (((halfIdx & 1U) == 0U) ? splitCol : validCols) - cBegin;
    if (cCnt == 0U || validRows == 0U) {
        return;
    }
    const uint32_t halfColBase = colBase + cBegin;
    const bool isDiag = (mb == nb);
    if (hasPrevTile) {
        SetFlag<HardEvent::V_MTE2>(EVENT_ID2);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
    }
    hasPrevTile = true;

    LoadBrcbHalfTileAB(ctx, tiling, rowBase, validRows, halfColBase, cCnt, isTrans, fastTrans1D);
    if (CheckBrcbTileExtreme(ctx, tiling.k)) {
        DrainCombineSlots(vWaitMte3, vUsedForMte2);
        vWaitMte3[0] = false;
        vWaitMte3[1] = false;
        vUsedForMte2[0] = false;
        vUsedForMte2[1] = false;
        SetFlag<HardEvent::V_MTE2>(EVENT_ID2);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
        DirectBrcbTileExtremeDD(
            ctx.aGm, ctx.bGm, ctx.cGm, ctx.prod0, ctx.prod1, ctx.outRe, rowBase, validRows, halfColBase, cCnt, isDiag,
            isUpper, tiling);
        return;
    }
    StreamBrcbHalfTileBatches(
        ctx, tiling, rowBase, validRows, halfColBase, cBegin, cCnt, isDiag, isUpper, applyBeta, vWaitMte3, vUsedForMte2,
        bSlot);
}
} // namespace

// ============================================================================
//  Kernel Entries & Host Launch Wrappers (Tiny, Skinny, BRCB)
// ============================================================================
extern "C" __global__ __aicore__ void csyrkx_tiny_n_kernel(
    GM_ADDR a, GM_ADDR b, GM_ADDR c, CsyrkxDirectTilingData tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TinyKernelBody<false>(a, b, c, tiling);
}

extern "C" __global__ __aicore__ void csyrkx_tiny_t_kernel(
    GM_ADDR a, GM_ADDR b, GM_ADDR c, CsyrkxDirectTilingData tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TinyKernelBody<true>(a, b, c, tiling);
}

extern "C" __global__ __aicore__ void csyrkx_skinny_n_t_kernel(
    GM_ADDR a, GM_ADDR b, GM_ADDR c, CsyrkxDirectTilingData tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    SkinnyKernelBody<true>(a, b, c, tiling);
}

extern "C" __global__ __aicore__ void csyrkx_skinny_n_n_kernel(
    GM_ADDR a, GM_ADDR b, GM_ADDR c, CsyrkxDirectTilingData tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    SkinnyKernelBody<false>(a, b, c, tiling);
}

extern "C" __global__ __aicore__ void csyrkx_brcb_low_k_kernel(
    GM_ADDR a, GM_ADDR b, GM_ADDR c, CsyrkxDirectTilingData tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const uint32_t coreNum = static_cast<uint32_t>(GetBlockNum());
    const uint32_t coreIdx = static_cast<uint32_t>(GetBlockIdx());
    if (coreNum == 0U || tiling.n == 0U || tiling.k == 0U || tiling.k > 8U) {
        return;
    }

    TPipe pipe;
    TBuf<TPosition::VECCALC> ubBuf;
    pipe.InitBuffer(ubBuf, BRCB_UB_FLOATS * sizeof(float));
    BrcbCtx ctx;
    InitBrcbCtx(ubBuf.Get<float>(), ctx, a, b, c);

    const bool isUpper = (tiling.uploMode == CBLAS3_UPLO_UPPER);
    const bool isTrans = (tiling.isTrans != 0U);
    const bool applyBeta = (tiling.isBetaZero == 0U);
    const bool fastTrans1D = isTrans && (tiling.lda <= 16U) && (tiling.ldb <= 32U);
    InitBrcbTables(ctx, tiling, isUpper, fastTrans1D);

    const uint32_t mBlocks = cblas3::CeilDivU(tiling.n, BRCB_TILE_M);
    const uint32_t totalHalfTiles = mBlocks * (mBlocks + 1U);
    bool vWaitMte3[2] = {false, false};
    bool vUsedForMte2[2] = {false, false};
    bool hasPrevTile = (!isUpper || fastTrans1D);
    uint32_t bSlot = 0U;

    for (uint32_t halfIdx = coreIdx; halfIdx < totalHalfTiles; halfIdx += coreNum) {
        ProcessBrcbHalfTile(
            ctx, tiling, mBlocks, halfIdx, isUpper, isTrans, applyBeta, fastTrans1D, hasPrevTile, vWaitMte3,
            vUsedForMte2, bSlot);
    }
    DrainCombineSlots(vWaitMte3, vUsedForMte2);
}

void csyrkx_tiny_kernel_do(
    uint32_t blockDim, void* stream, GM_ADDR a, GM_ADDR b, GM_ADDR c, CsyrkxDirectTilingData tiling)
{
    if (tiling.isTrans != 0U) {
        csyrkx_tiny_t_kernel<<<blockDim, nullptr, stream>>>(a, b, c, tiling);
    } else {
        csyrkx_tiny_n_kernel<<<blockDim, nullptr, stream>>>(a, b, c, tiling);
    }
}

void csyrkx_skinny_n_kernel_do(
    uint32_t blockDim, void* stream, GM_ADDR a, GM_ADDR b, GM_ADDR c, CsyrkxDirectTilingData tiling)
{
    if (tiling.isTrans != 0U) {
        csyrkx_skinny_n_t_kernel<<<blockDim, nullptr, stream>>>(a, b, c, tiling);
    } else {
        csyrkx_skinny_n_n_kernel<<<blockDim, nullptr, stream>>>(a, b, c, tiling);
    }
}

void csyrkx_brcb_low_k_kernel_do(
    uint32_t blockDim, void* stream, GM_ADDR a, GM_ADDR b, GM_ADDR c, CsyrkxDirectTilingData tiling)
{
    csyrkx_brcb_low_k_kernel<<<blockDim, nullptr, stream>>>(a, b, c, tiling);
}
