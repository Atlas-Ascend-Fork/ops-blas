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
 * \file csyrkx_combine_common.h
 * \brief Shared 2D DMA, alpha/beta scale, 5HD interleave, and combine context helpers for arch22.
 */

#pragma once

#include "csyrkx_dd_vec.h"

namespace csyrkx_arch22 {
// ============================================================================
//  Shared 2D Column Loader (with optional hardware right zero-padding)
// ============================================================================
__aicore__ inline void LoadCols2DToUb(
    const LocalTensor<float>& dst, const GlobalTensor<float>& srcGm, uint64_t startCol, uint32_t colCount,
    uint32_t colElems, uint32_t ld, uint32_t padFloats, bool zeroPadTail = false, event_t syncEv = EVENT_ID0)
{
    const uint32_t colFloats = colElems * cblas3::COMPLEX_ELENUM;
    const uint32_t blockAlignFloats = cblas3::AlignUpU(colFloats, 8U);
    const uint32_t rightPad = zeroPadTail ? (blockAlignFloats - colFloats) : 0U;
    const uint32_t extraGapBlocks = (padFloats > blockAlignFloats) ? ((padFloats - blockAlignFloats) / 8U) : 0U;
    if (zeroPadTail && extraGapBlocks > 0U) {
        Duplicate(dst, 0.0F, colCount * padFloats);
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_MTE2>(syncEv);
        WaitFlag<HardEvent::V_MTE2>(syncEv);
    }
    DataCopyPadExtParams<float> padParams{rightPad > 0U, 0U, static_cast<uint8_t>(rightPad), 0.0F};
    const uint32_t blockBytes = colFloats * static_cast<uint32_t>(sizeof(float));
    const uint64_t gapBytes = static_cast<uint64_t>(ld - colElems) * cblas3::COMPLEX_ELENUM * sizeof(float);
    if (colCount > 1U && gapBytes <= MAX_2D_SRC_STRIDE) {
        DataCopyExtParams params{
            static_cast<uint16_t>(colCount), blockBytes, static_cast<uint32_t>(gapBytes), extraGapBlocks, 0U};
        DataCopyPad(dst, srcGm[startCol * ld * cblas3::COMPLEX_ELENUM], params, padParams);
    } else {
        DataCopyExtParams params{1U, blockBytes, 0U, 0U, 0U};
        for (uint32_t i = 0U; i < colCount; ++i) {
            const uint64_t off = (startCol + i) * ld * cblas3::COMPLEX_ELENUM;
            DataCopyPad(dst[i * padFloats], srcGm[off], params, padParams);
        }
    }
}

// ============================================================================
//  Shared Vector Epilogue with fast alpha=(1,0) / beta=(1,0) paths
// ============================================================================
__aicore__ inline void ApplyAlphaScaleToCrCi(
    const LocalTensor<float>& prIn, const LocalTensor<float>& piIn, const LocalTensor<float>& cr,
    const LocalTensor<float>& ci, const LocalTensor<float>& tmpA, const LocalTensor<float>& tmpB, uint32_t len,
    bool applyAlpha, float alphaRe, float alphaIm, bool prAlreadyInCrCi)
{
    if (!applyAlpha) {
        Duplicate(cr, 0.0F, len);
        Duplicate(ci, 0.0F, len);
        PipeBarrier<PIPE_V>();
        return;
    }
    if (alphaIm == 0.0F) {
        if (alphaRe == 1.0F) {
            if (!prAlreadyInCrCi) {
                Adds(cr, prIn, 0.0F, len);
                Adds(ci, piIn, 0.0F, len);
                PipeBarrier<PIPE_V>();
            }
            return;
        }
        Muls(cr, prIn, alphaRe, len);
        Muls(ci, piIn, alphaRe, len);
        PipeBarrier<PIPE_V>();
        return;
    }
    if (alphaRe != 0.0F) {
        Muls(cr, prIn, alphaRe, len);
        Muls(ci, piIn, alphaRe, len);
    } else {
        Duplicate(cr, 0.0F, len);
        Duplicate(ci, 0.0F, len);
    }
    Muls(tmpA, piIn, alphaIm, len);
    Muls(tmpB, prIn, alphaIm, len);
    PipeBarrier<PIPE_V>();
    Sub(cr, cr, tmpA, len);
    Add(ci, ci, tmpB, len);
    PipeBarrier<PIPE_V>();
}

__aicore__ inline void ApplyGeneralComplexBeta(
    const LocalTensor<float>& cr, const LocalTensor<float>& ci, const LocalTensor<float>& tmpA,
    const LocalTensor<float>& tmpB, const LocalTensor<float>& scratch0, const LocalTensor<float>& scratch1,
    uint32_t len, float betaRe, float betaIm)
{
    Muls(scratch0, tmpA, betaRe, len);
    Muls(scratch1, tmpB, betaIm, len);
    PipeBarrier<PIPE_V>();
    Sub(scratch0, scratch0, scratch1, len);
    PipeBarrier<PIPE_V>();
    Add(cr, cr, scratch0, len);
    PipeBarrier<PIPE_V>();
    Muls(scratch0, tmpB, betaRe, len);
    Muls(scratch1, tmpA, betaIm, len);
    PipeBarrier<PIPE_V>();
    Add(scratch0, scratch0, scratch1, len);
    PipeBarrier<PIPE_V>();
    Add(ci, ci, scratch0, len);
    PipeBarrier<PIPE_V>();
}

__aicore__ inline void ApplyBetaFromLoadedStage(
    const LocalTensor<float>& cStage, const LocalTensor<float>& cr, const LocalTensor<float>& ci,
    const LocalTensor<float>& tmpA, const LocalTensor<float>& tmpB, const LocalTensor<float>& scratch0,
    const LocalTensor<float>& scratch1, uint32_t len, float betaRe, float betaIm)
{
    uint64_t rsvdCnt = 0U;
    const uint16_t repeats = static_cast<uint16_t>(
        cblas3::CeilDivU(len * cblas3::COMPLEX_ELENUM * static_cast<uint32_t>(sizeof(float)), cblas3::BYTENUM_REPEAT));
    GatherMask(tmpA, cStage, 1, false, 0, {1, repeats, 8, 8}, rsvdCnt);
    GatherMask(tmpB, cStage, 2, false, 0, {1, repeats, 8, 8}, rsvdCnt);
    PipeBarrier<PIPE_V>();

    if (betaRe == 1.0F && betaIm == 0.0F) {
        Add(cr, cr, tmpA, len);
        Add(ci, ci, tmpB, len);
        PipeBarrier<PIPE_V>();
        return;
    }
    if (betaIm == 0.0F) {
        if (betaRe != 0.0F) {
            Muls(scratch0, tmpA, betaRe, len);
            Muls(scratch1, tmpB, betaRe, len);
            PipeBarrier<PIPE_V>();
            Add(cr, cr, scratch0, len);
            Add(ci, ci, scratch1, len);
            PipeBarrier<PIPE_V>();
        }
        return;
    }
    if (betaRe == 0.0F) {
        Muls(scratch0, tmpB, betaIm, len);
        Muls(scratch1, tmpA, betaIm, len);
        PipeBarrier<PIPE_V>();
        Sub(cr, cr, scratch0, len);
        Add(ci, ci, scratch1, len);
        PipeBarrier<PIPE_V>();
        return;
    }
    ApplyGeneralComplexBeta(cr, ci, tmpA, tmpB, scratch0, scratch1, len, betaRe, betaIm);
}

// Hardware 5HD transpose-based planar-to-interleaved complex pack:
//   (cr[0..N-1], ci[0..N-1]) -> dst[0..2N-1] = [cr0, ci0, cr1, ci1, ...]
// Uses two back-to-back TransDataTo5HD<float> instructions (~20x faster than indexed Gather
// and requires zero index table setup). N is rounded up to 64; caller buffers hold >= CeilAlign(N,64).
__aicore__ inline void InterleavePlanes5HD(
    const LocalTensor<float>& dst, const LocalTensor<float>& tmp, const LocalTensor<float>& cr,
    const LocalTensor<float>& ci, uint32_t complexElems)
{
    if (complexElems == 0U) {
        return;
    }
    const uint8_t repeats = static_cast<uint8_t>(cblas3::CeilDivU(complexElems, 64U));
    const uint16_t dstStride1 = (repeats == 1U) ? 0U : 16U;
    const uint16_t srcStride1 = (repeats == 1U) ? 0U : 8U;
    const uint16_t stride2 = (repeats == 1U) ? 0U : 16U;

    const uint64_t crBase = reinterpret_cast<uint64_t>(cr.GetPhyAddr());
    const uint64_t ciBase = reinterpret_cast<uint64_t>(ci.GetPhyAddr());
    const uint64_t tmpBase = reinterpret_cast<uint64_t>(tmp.GetPhyAddr());
    const uint64_t dstBase = reinterpret_cast<uint64_t>(dst.GetPhyAddr());

    uint64_t src1[16];
    uint64_t dst1[16];
    uint64_t dst2[16];
    for (uint32_t i = 0U; i < 8U; ++i) {
        src1[i] = crBase + i * 32U;
        src1[8U + i] = ciBase + i * 32U;
    }
    for (uint32_t i = 0U; i < 16U; ++i) {
        dst1[i] = tmpBase + i * 32U;
        dst2[i] = dstBase + i * 32U;
    }
    TransDataTo5HD<float>(dst1, src1, TransDataTo5HDParams(false, false, repeats, dstStride1, srcStride1));
    PipeBarrier<PIPE_V>();
    TransDataTo5HD<float>(dst2, dst1, TransDataTo5HDParams(false, false, repeats, stride2, stride2));
    PipeBarrier<PIPE_V>();
}

// Precomputed-table variant of InterleavePlanes5HD (zero per-call scalar address loop).
__aicore__ inline void InterleavePlanes5HDPrebuilt(
    const uint64_t (&dst2)[16], const uint64_t (&dst1)[16], const uint64_t (&src1)[16], uint32_t complexElems)
{
    if (complexElems == 0U) {
        return;
    }
    const uint8_t repeats = static_cast<uint8_t>(cblas3::CeilDivU(complexElems, 64U));
    const uint16_t dstStride1 = (repeats == 1U) ? 0U : 16U;
    const uint16_t srcStride1 = (repeats == 1U) ? 0U : 8U;
    const uint16_t stride2 = (repeats == 1U) ? 0U : 16U;
    TransDataTo5HD<float>(
        const_cast<uint64_t*>(dst1), const_cast<uint64_t*>(src1),
        TransDataTo5HDParams(false, false, repeats, dstStride1, srcStride1));
    PipeBarrier<PIPE_V>();
    TransDataTo5HD<float>(
        const_cast<uint64_t*>(dst2), const_cast<uint64_t*>(dst1),
        TransDataTo5HDParams(false, false, repeats, stride2, stride2));
    PipeBarrier<PIPE_V>();
}

// ============================================================================
//  Phase 2 Combine Context (Shared by Standalone Combine and Fused MIX AIV)
// ============================================================================
struct CsyrkxCombineCtx {
    GlobalTensor<float> prGm;
    GlobalTensor<float> piGm;
    GlobalTensor<float> cGm;
    LocalTensor<float> crci[2];
    LocalTensor<float> cr[2];
    LocalTensor<float> ci[2];
    LocalTensor<float> pr[2];
    LocalTensor<float> pi[2];
    LocalTensor<float> tmpA;
    LocalTensor<float> tmpB;
    LocalTensor<float> stage[2];
    LocalTensor<float> interleaveTmp;
    LocalTensor<float> cOut[2];
    LocalTensor<uint32_t> diagLowerIdxU;
    uint64_t srcCrCi[2][16];
    uint64_t interTmpPtr[16];
    uint64_t tmpAPtr[16];
    uint64_t cOutPtr[2][16];
    bool applyAlpha;
    bool applyBeta;
    bool alphaRealOnly;
};


__aicore__ inline void InitCombinePtrTables(CsyrkxCombineCtx& ctx)
{
    const uint64_t tmpABase = reinterpret_cast<uint64_t>(ctx.tmpA.GetPhyAddr());
    const uint64_t interBase = reinterpret_cast<uint64_t>(ctx.interleaveTmp.GetPhyAddr());
    for (uint32_t s = 0U; s < 2U; ++s) {
        const uint64_t crBase = reinterpret_cast<uint64_t>(ctx.cr[s].GetPhyAddr());
        const uint64_t ciBase = reinterpret_cast<uint64_t>(ctx.ci[s].GetPhyAddr());
        const uint64_t cOutBase = reinterpret_cast<uint64_t>(ctx.cOut[s].GetPhyAddr());
        for (uint32_t i = 0U; i < 8U; ++i) {
            ctx.srcCrCi[s][i] = crBase + i * 32U;
            ctx.srcCrCi[s][8U + i] = ciBase + i * 32U;
        }
        for (uint32_t i = 0U; i < 16U; ++i) {
            ctx.cOutPtr[s][i] = cOutBase + i * 32U;
        }
    }
    for (uint32_t i = 0U; i < 16U; ++i) {
        ctx.tmpAPtr[i] = tmpABase + i * 32U;
        ctx.interTmpPtr[i] = interBase + i * 32U;
    }
}

__aicore__ inline void BuildDiagLowerGatherIdx(const LocalTensor<float>& ub, CsyrkxCombineCtx& ctx)
{
    constexpr uint32_t chunk = COMBINE_CHUNK;
    constexpr uint32_t pairElems = chunk * cblas3::COMPLEX_ELENUM;
    LocalTensor<int32_t> diagIdxI = ub[7U * pairElems + 6U * chunk].ReinterpretCast<int32_t>();
    for (uint32_t dc = 0U; dc < 8U; ++dc) {
        for (uint32_t dr = 0U; dr < 8U; ++dr) {
            diagIdxI.SetValue(
                dc * 8U + dr, static_cast<int32_t>((dc * 8U + ((dc + dr) & 7U)) * sizeof(float)));
        }
    }
    SetFlag<HardEvent::S_V>(EVENT_ID0);
    WaitFlag<HardEvent::S_V>(EVENT_ID0);
    for (uint32_t k = 1U; k < 8U; ++k) {
        Adds(diagIdxI[k * 64U], diagIdxI, static_cast<int32_t>(k * 64U * sizeof(float)), 64U);
    }
    PipeBarrier<PIPE_V>();
    ctx.diagLowerIdxU = diagIdxI.ReinterpretCast<uint32_t>();
    SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
}

__aicore__ inline void InitCombineCtxFromSlab(
    const LocalTensor<float>& ub, CsyrkxCombineCtx& ctx, GM_ADDR pr, GM_ADDR pi, GM_ADDR c,
    const CsyrkxCombineTilingData& tiling, bool buildDiagLowerIdx)
{
    if (tiling.skipAlphaTerm == 0U && pr != nullptr && pi != nullptr) {
        ctx.prGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(pr));
        ctx.piGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(pi));
    }
    ctx.cGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(c));

    constexpr uint32_t chunk = COMBINE_CHUNK;
    constexpr uint32_t pairElems = chunk * cblas3::COMPLEX_ELENUM;
    ctx.crci[0] = ub[0U];
    ctx.crci[1] = ub[pairElems];
    ctx.cr[0] = ctx.crci[0];
    ctx.ci[0] = ctx.crci[0][chunk];
    ctx.cr[1] = ctx.crci[1];
    ctx.ci[1] = ctx.crci[1][chunk];
    ctx.pr[0] = ub[2U * pairElems];
    ctx.pr[1] = ub[2U * pairElems + chunk];
    ctx.pi[0] = ub[2U * pairElems + 2U * chunk];
    ctx.pi[1] = ub[2U * pairElems + 3U * chunk];
    ctx.tmpA = ub[2U * pairElems + 4U * chunk];
    ctx.tmpB = ub[2U * pairElems + 5U * chunk];
    ctx.stage[0] = ub[2U * pairElems + 6U * chunk];
    ctx.stage[1] = ub[3U * pairElems + 6U * chunk];
    ctx.interleaveTmp = ub[4U * pairElems + 6U * chunk];
    ctx.cOut[0] = ub[5U * pairElems + 6U * chunk];
    ctx.cOut[1] = ub[6U * pairElems + 6U * chunk];

    InitCombinePtrTables(ctx);
    if (buildDiagLowerIdx) {
        BuildDiagLowerGatherIdx(ub, ctx);
    }
    ctx.applyAlpha = (tiling.skipAlphaTerm == 0U);
    ctx.applyBeta = (tiling.isBetaZero == 0U);
    ctx.alphaRealOnly = ctx.applyAlpha && (tiling.alphaIm == 0.0F);
}

struct CombineJob {
    uint64_t tempOffset;
    uint64_t cOffset;
    uint32_t col;
    uint32_t row0;
    uint32_t len;
};

struct CombineIter {
    uint32_t wave;
    uint32_t off;
    uint32_t n;
    uint32_t coreIdx;
    uint32_t coreNum;
    uint32_t ldc;
    uint32_t tempLdc;
    bool isUpper;
};

// Snake (boustrophedon) index for triangular load balancing across cores.
__aicore__ inline uint32_t SnakeIdx(uint32_t wave, uint32_t coreIdx, uint32_t coreNum)
{
    return wave * coreNum + (((wave & 1U) == 0U) ? coreIdx : (coreNum - 1U - coreIdx));
}

__aicore__ inline bool NextCombineJob(CombineIter& it, CombineJob& job)
{
    while (it.wave * it.coreNum < it.n) {
        const uint32_t col = SnakeIdx(it.wave, it.coreIdx, it.coreNum);
        if (col >= it.n) {
            ++it.wave;
            it.off = 0U;
            continue;
        }
        const uint32_t lo = it.isUpper ? 0U : col;
        const uint32_t hi = it.isUpper ? col : (it.n - 1U);
        const uint32_t runLen = hi - lo + 1U;
        if (it.off < runLen) {
            const uint32_t len = (it.off + COMBINE_CHUNK > runLen) ? (runLen - it.off) : COMBINE_CHUNK;
            const uint32_t row = lo + it.off;
            job.tempOffset = static_cast<uint64_t>(col) * it.tempLdc + row;
            job.cOffset = (static_cast<uint64_t>(col) * it.ldc + row) * cblas3::COMPLEX_ELENUM;
            job.col = col;
            job.row0 = row;
            job.len = len;
            it.off += COMBINE_CHUNK;
            if (it.off >= runLen) {
                ++it.wave;
                it.off = 0U;
            }
            return true;
        }
        ++it.wave;
        it.off = 0U;
    }
    return false;
}

__aicore__ inline void IssueCombineLoad(
    const CsyrkxCombineCtx& ctx, const CombineJob& job, uint32_t s, const DataCopyPadExtParams<float>& padParams)
{
    DataCopyExtParams realParams{1U, job.len * static_cast<uint32_t>(sizeof(float)), 0U, 0U, 0U};
    DataCopyExtParams cParams{1U, job.len * cblas3::COMPLEX_ELENUM * static_cast<uint32_t>(sizeof(float)), 0U, 0U, 0U};
    if (ctx.applyAlpha) {
        if (ctx.alphaRealOnly) {
            DataCopyPad(ctx.cr[s], ctx.prGm[job.tempOffset], realParams, padParams);
            DataCopyPad(ctx.ci[s], ctx.piGm[job.tempOffset], realParams, padParams);
        } else {
            DataCopyPad(ctx.pr[s], ctx.prGm[job.tempOffset], realParams, padParams);
            DataCopyPad(ctx.pi[s], ctx.piGm[job.tempOffset], realParams, padParams);
        }
    }
    if (ctx.applyBeta) {
        DataCopyPad(ctx.stage[s], ctx.cGm[job.cOffset], cParams, padParams);
    }
    if (ctx.applyAlpha || ctx.applyBeta) {
        SetFlag<HardEvent::MTE2_V>(s == 0U ? EVENT_ID0 : EVENT_ID1);
    }
}


} // namespace csyrkx_arch22
