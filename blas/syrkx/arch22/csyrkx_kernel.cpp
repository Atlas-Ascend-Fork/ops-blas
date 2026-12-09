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
 * \file csyrkx_kernel.cpp
 * \brief aclblasCsyrkx Cube Phase 0/1/2 and Fused MIX kernels for Atlas A2/A3 (arch22).
 */

#include "csyrkx_kernel_common.h"

using namespace AscendC;
using namespace csyrkx_arch22;

namespace {
// ============================================================================
//  Fused MIX (1 AIC : 2 AIV) Direct Low-K & Matmul AIC Helpers
// ============================================================================
__aicore__ inline void IssueDirectLowKLoadL1(
    uint32_t l1Slot, const cblas3::GemmTile& tile, uint32_t kSlice, uint32_t packedLd,
    const LocalTensor<float>& qbDst, const LocalTensor<float>& rbDst, const LocalTensor<float>& paDst,
    const GlobalTensor<float>& qbGm, const GlobalTensor<float>& rbGm, const GlobalTensor<float>& paGm)
{
    const event_t ev = (l1Slot == 0U) ? EVENT_ID0 : EVENT_ID1;
    WaitFlag<HardEvent::MTE1_MTE2>(ev);
    Nd2NzParams aCopy{};
    aCopy.ndNum = 1U;
    aCopy.nValue = static_cast<uint16_t>(kSlice);
    aCopy.dValue = static_cast<uint16_t>(tile.rowCount);
    aCopy.srcNdMatrixStride = 0U;
    aCopy.srcDValue = static_cast<uint16_t>(packedLd);
    aCopy.dstNzC0Stride = static_cast<uint16_t>(kSlice);
    aCopy.dstNzNStride = 1U;
    aCopy.dstNzMatrixStride = 0U;
    Nd2NzParams paCopy = aCopy;
    paCopy.dValue = static_cast<uint16_t>(tile.colCount);

    DataCopy(qbDst, qbGm[tile.rowBase], aCopy);
    DataCopy(rbDst, rbGm[tile.rowBase], aCopy);
    DataCopy(paDst, paGm[tile.colBase], paCopy);
    SetFlag<HardEvent::MTE2_MTE1>(ev);
}

struct DirectLowKAicBufs {
    LocalTensor<float> qb1[2];
    LocalTensor<float> rb1[2];
    LocalTensor<float> pa1[2];
    LocalTensor<float> a2[2];
    LocalTensor<float> b2;
    LocalTensor<float> cPr1;
    LocalTensor<float> cPi1;
};

__aicore__ inline void InitDirectLowKAicBufs(DirectLowKAicBufs& b)
{
    constexpr uint32_t L1_TILE_ELEMS = CBLAS3_TILE_M * 64U;
    constexpr uint32_t L0C_TILE_ELEMS = CBLAS3_TILE_M * CBLAS3_TILE_N;
    constexpr uint64_t L1_TILE_BYTES = static_cast<uint64_t>(L1_TILE_ELEMS) * sizeof(float);
    constexpr uint64_t L0C_TILE_BYTES = static_cast<uint64_t>(L0C_TILE_ELEMS) * sizeof(float);
    AscendC::InitSocState();
    b.qb1[0] = LocalTensor<float>(TPosition::A1, 0ULL * L1_TILE_BYTES, L1_TILE_ELEMS);
    b.qb1[1] = LocalTensor<float>(TPosition::A1, 1ULL * L1_TILE_BYTES, L1_TILE_ELEMS);
    b.rb1[0] = LocalTensor<float>(TPosition::A1, 2ULL * L1_TILE_BYTES, L1_TILE_ELEMS);
    b.rb1[1] = LocalTensor<float>(TPosition::A1, 3ULL * L1_TILE_BYTES, L1_TILE_ELEMS);
    b.pa1[0] = LocalTensor<float>(TPosition::B1, 4ULL * L1_TILE_BYTES, L1_TILE_ELEMS);
    b.pa1[1] = LocalTensor<float>(TPosition::B1, 5ULL * L1_TILE_BYTES, L1_TILE_ELEMS);
    b.a2[0] = LocalTensor<float>(TPosition::A2, 0ULL * L1_TILE_BYTES, L1_TILE_ELEMS);
    b.a2[1] = LocalTensor<float>(TPosition::A2, 1ULL * L1_TILE_BYTES, L1_TILE_ELEMS);
    b.b2 = LocalTensor<float>(TPosition::B2, 0ULL, L1_TILE_ELEMS);
    b.cPr1 = LocalTensor<float>(TPosition::CO1, 0ULL, L0C_TILE_ELEMS);
    b.cPi1 = LocalTensor<float>(TPosition::CO1, L0C_TILE_BYTES, L0C_TILE_ELEMS);

    SetHF32Mode(false);
    SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
    SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
    SetFlag<HardEvent::M_MTE1>(EVENT_ID0);
    SetFlag<HardEvent::FIX_M>(EVENT_ID0);
    SetFlag<HardEvent::FIX_M>(EVENT_ID1);
}

__aicore__ inline void RunDirectLowKMmadPair(
    const DirectLowKAicBufs& b, uint16_t slot, uint32_t m, uint32_t n, uint32_t kSlice)
{
    const event_t evCur = (slot == 0U) ? EVENT_ID0 : EVENT_ID1;
    LoadData3DParamsV2<float> aLoad{};
    aLoad.l1H = 1U;
    aLoad.l1W = static_cast<uint16_t>(kSlice);
    aLoad.channelSize = static_cast<uint16_t>(m);
    aLoad.kExtension = static_cast<uint16_t>(m);
    aLoad.mExtension = static_cast<uint16_t>(kSlice);
    cube_load::InitUnitFilter(aLoad);
    aLoad.enTranspose = true;
    aLoad.fMatrixCtrl = false;

    LoadData3DParamsV2<float> bLoad = aLoad;
    bLoad.channelSize = static_cast<uint16_t>(n);
    bLoad.kExtension = static_cast<uint16_t>(n);

    MmadParams mmadP{};
    mmadP.m = static_cast<uint16_t>(m);
    mmadP.n = static_cast<uint16_t>(n);
    mmadP.k = static_cast<uint16_t>(kSlice);
    mmadP.cmatrixInitVal = true;
    mmadP.cmatrixSource = false;
    mmadP.kDirectionAlign = false;

    WaitFlag<HardEvent::MTE2_MTE1>(evCur);
    WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
    LoadData(b.b2, b.pa1[slot], bLoad);
    LoadData(b.a2[0], b.qb1[slot], aLoad);
    LoadData(b.a2[1], b.rb1[slot], aLoad);
    SetFlag<HardEvent::MTE1_MTE2>(evCur);
    SetFlag<HardEvent::MTE1_M>(EVENT_ID0);

    WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
    WaitFlag<HardEvent::FIX_M>(EVENT_ID0);
    Mmad(b.cPr1, b.a2[0], b.b2, mmadP);
    if ((m / 16U) * (n / 16U) < 10U) {
        PipeBarrier<PIPE_M>();
    }
    SetFlag<HardEvent::M_FIX>(EVENT_ID0);

    WaitFlag<HardEvent::FIX_M>(EVENT_ID1);
    Mmad(b.cPi1, b.a2[1], b.b2, mmadP);
    if ((m / 16U) * (n / 16U) < 10U) {
        PipeBarrier<PIPE_M>();
    }
    SetFlag<HardEvent::M_MTE1>(EVENT_ID0);
    SetFlag<HardEvent::M_FIX>(EVENT_ID1);
}

__aicore__ inline void StoreDirectLowKFixpipePair(
    const DirectLowKAicBufs& b, __gm__ float* ringBase, uint32_t unit, uint16_t slot, uint32_t m, uint32_t n)
{
    const uint64_t slotBase =
        static_cast<uint64_t>(unit * CSYRKX_MIX_RING_SLOTS + slot) * 2U * CSYRKX_MIX_TILE_FLOATS;
    GlobalTensor<float> cPr;
    GlobalTensor<float> cPi;
    cPr.SetGlobalBuffer(ringBase + slotBase, CSYRKX_MIX_TILE_FLOATS);
    cPi.SetGlobalBuffer(ringBase + slotBase + CSYRKX_MIX_TILE_FLOATS, CSYRKX_MIX_TILE_FLOATS);
    cPr.SetL2CacheHint(CacheMode::CACHE_MODE_PERSISTENT);
    cPi.SetL2CacheHint(CacheMode::CACHE_MODE_PERSISTENT);

    FixpipeParamsV220 store{};
    store.nSize = static_cast<uint16_t>(n);
    store.mSize = static_cast<uint16_t>(m);
    store.srcStride = static_cast<uint16_t>(m);
    store.dstStride = CBLAS3_TILE_N;
    store.ndNum = 1U;
    store.srcNdStride = 0U;
    store.dstNdStride = 0U;

    WaitFlag<HardEvent::M_FIX>(EVENT_ID0);
    Fixpipe(cPr, b.cPr1, store);
    SetFlag<HardEvent::FIX_M>(EVENT_ID0);
    WaitFlag<HardEvent::M_FIX>(EVENT_ID1);
    Fixpipe(cPi, b.cPi1, store);
    SetFlag<HardEvent::FIX_M>(EVENT_ID1);
    CrossCoreSetFlag<2, PIPE_FIX>(static_cast<uint16_t>(MIX_DATA_FLAG_BASE + slot));
}

__aicore__ inline cblas3::GemmTile LoadTriGemmTile(const CBlas3GemmTilingData& t, uint32_t triIdx, bool isUpper)
{
    uint32_t mb = 0U;
    uint32_t nb = 0U;
    ResolveMixTriTile(triIdx, t.mBlocks, isUpper, mb, nb);
    return ResolveGemmTileSized<CBLAS3_TILE_M, CBLAS3_TILE_N>(t, mb * t.mBlocks + nb);
}

__aicore__ inline void DrainDirectLowKAic(uint32_t localIter)
{
    WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
    WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
    WaitFlag<HardEvent::FIX_M>(EVENT_ID0);
    WaitFlag<HardEvent::FIX_M>(EVENT_ID1);
    const uint32_t drainCnt = (localIter < CSYRKX_MIX_RING_SLOTS) ? localIter : CSYRKX_MIX_RING_SLOTS;
    for (uint32_t d = 0U; d < drainCnt; ++d) {
        CrossCoreWaitFlag<2>(static_cast<uint16_t>(MIX_ACK_FLAG_BASE + ((localIter - 1U - d) & 1U)));
    }
}

__aicore__ inline void MixGemmDirectLowKAicBody(
    GM_ADDR pa, GM_ADDR qb, GM_ADDR rb, GM_ADDR ringBuf, const CBlas3GemmTilingData& t)
{
    const uint32_t unit = static_cast<uint32_t>(GetBlockIdx());
    const uint32_t numUnits = static_cast<uint32_t>(GetBlockNum());
    if (numUnits == 0U || t.mBlocks == 0U) {
        return;
    }
    const uint32_t triTiles = (t.mBlocks * (t.mBlocks + 1U)) / 2U;
    const bool isUpper = (t.uploMode == CBLAS3_UPLO_UPPER);
    const uint32_t kSlice = t.kCount;
    const uint64_t matElems = static_cast<uint64_t>(kSlice) * t.packedLd;

    GlobalTensor<float> paGm;
    GlobalTensor<float> qbGm;
    GlobalTensor<float> rbGm;
    paGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(pa), matElems);
    qbGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(qb), matElems);
    rbGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(rb), matElems);
    __gm__ float* ringBase = reinterpret_cast<__gm__ float*>(ringBuf);

    DirectLowKAicBufs b;
    InitDirectLowKAicBufs(b);
    CrossCoreWaitFlag<2>(MIX_P0_READY_FLAG);

    cblas3::GemmTile curTile{};
    if (unit < triTiles) {
        curTile = LoadTriGemmTile(t, unit, isUpper);
        IssueDirectLowKLoadL1(0U, curTile, kSlice, t.packedLd, b.qb1[0], b.rb1[0], b.pa1[0], qbGm, rbGm, paGm);
    }

    uint32_t localIter = 0U;
    for (uint32_t triIdx = unit; triIdx < triTiles; triIdx += numUnits) {
        const uint16_t slot = static_cast<uint16_t>(localIter & 1U);
        const uint32_t nxtSlot = slot ^ 1U;
        cblas3::GemmTile nxtTile{};
        if (triIdx + numUnits < triTiles) {
            nxtTile = LoadTriGemmTile(t, triIdx + numUnits, isUpper);
            IssueDirectLowKLoadL1(
                nxtSlot, nxtTile, kSlice, t.packedLd, b.qb1[nxtSlot], b.rb1[nxtSlot], b.pa1[nxtSlot], qbGm, rbGm, paGm);
        }
        RunDirectLowKMmadPair(b, slot, curTile.rowCount, curTile.colCount, kSlice);
        if (localIter >= CSYRKX_MIX_RING_SLOTS) {
            CrossCoreWaitFlag<2>(static_cast<uint16_t>(MIX_ACK_FLAG_BASE + slot));
        }
        StoreDirectLowKFixpipePair(b, ringBase, unit, slot, curTile.rowCount, curTile.colCount);
        curTile = nxtTile;
        ++localIter;
    }
    DrainDirectLowKAic(localIter);
}

template <class MM, uint32_t TRANS_MODE>
__aicore__ inline void RunMixMatmulTile(
    MM& mm, const cblas3::GemmTile& r, const CBlas3GemmTilingData& t, __gm__ float* paBase, __gm__ float* qbBase,
    __gm__ float* rbBase, __gm__ float* slotPrPtr, __gm__ float* slotPiPtr)
{
    GlobalTensor<float> aGlobal;
    GlobalTensor<float> bGlobal;
    GlobalTensor<float> dummyC;
    GlobalTensor<float> cPr;
    GlobalTensor<float> cPi;
    cPr.SetGlobalBuffer(slotPrPtr, CSYRKX_MIX_TILE_FLOATS);
    cPi.SetGlobalBuffer(slotPiPtr, CSYRKX_MIX_TILE_FLOATS);
    cPr.SetL2CacheHint(CacheMode::CACHE_MODE_PERSISTENT);
    cPi.SetL2CacheHint(CacheMode::CACHE_MODE_PERSISTENT);

    const uint32_t subK = (t.kCount > 1024U) ? 512U : t.kCount;
    for (uint32_t kOff = 0U; kOff < t.kCount; kOff += subK) {
        CBlas3GemmTilingData subT = t;
        subT.kBase = t.kBase + kOff;
        subT.kCount = (kOff + subK > t.kCount) ? (t.kCount - kOff) : subK;
        const uint8_t subAtomic = (kOff > 0U) ? 1U : 0U;
        mm.SetSingleShape(static_cast<int>(r.rowCount), static_cast<int>(r.colCount), static_cast<int>(subT.kCount));

        cblas3::ResolveGemmOperands<MM, TRANS_MODE>(r, subT, qbBase, paBase, slotPrPtr, aGlobal, bGlobal, dummyC);
        mm.SetTensorA(aGlobal, TRANS_MODE == CBLAS3_GEMM_TRANS_LEFT);
        mm.SetTensorB(bGlobal, TRANS_MODE == CBLAS3_GEMM_TRANS_RIGHT);
        mm.IterateAll(cPr, subAtomic);

        cblas3::ResolveGemmOperands<MM, TRANS_MODE>(r, subT, rbBase, paBase, slotPiPtr, aGlobal, bGlobal, dummyC);
        mm.SetTensorA(aGlobal, TRANS_MODE == CBLAS3_GEMM_TRANS_LEFT);
        mm.SetTensorB(bGlobal, TRANS_MODE == CBLAS3_GEMM_TRANS_RIGHT);
        mm.IterateAll(cPi, subAtomic);
    }
}

template <class MM, uint32_t TRANS_MODE>
__aicore__ inline void MixGemmAicBody(
    GM_ADDR pa, GM_ADDR qb, GM_ADDR rb, GM_ADDR ringBuf, const CBlas3GemmTilingData& t)
{
    if constexpr (TRANS_MODE == CBLAS3_GEMM_TRANS_LEFT) {
        if (t.kCount > 0U && t.kCount <= 64U && (t.kCount % 16U) == 0U && (t.m % 16U) == 0U && t.packedLd <= 65535U) {
            MixGemmDirectLowKAicBody(pa, qb, rb, ringBuf, t);
            return;
        }
    }
    const uint32_t unit = static_cast<uint32_t>(GetBlockIdx());
    const uint32_t numUnits = static_cast<uint32_t>(GetBlockNum());
    if (numUnits == 0U || t.mBlocks == 0U) {
        return;
    }

    const uint32_t triTiles = (t.mBlocks * (t.mBlocks + 1U)) / 2U;
    const bool isUpper = (t.uploMode == CBLAS3_UPLO_UPPER);
    __gm__ float* paBase = reinterpret_cast<__gm__ float*>(pa);
    __gm__ float* qbBase = reinterpret_cast<__gm__ float*>(qb);
    __gm__ float* rbBase = reinterpret_cast<__gm__ float*>(rb);
    __gm__ float* ringBase = reinterpret_cast<__gm__ float*>(ringBuf);

    TPipe pipe;
    MM mm;
    mm.SetSubBlockIdx(0);
    mm.Init(static_cast<const TCubeTiling*>(nullptr), &pipe);
    mm.DisableBias();
    cblas3::SetGemmOrgShape<MM, TRANS_MODE>(mm, t);
    CrossCoreWaitFlag<2>(MIX_P0_READY_FLAG);

    uint32_t localIter = 0U;
    for (uint32_t triIdx = unit; triIdx < triTiles; triIdx += numUnits) {
        const uint16_t slot = static_cast<uint16_t>(localIter & 1U);
        if (localIter >= CSYRKX_MIX_RING_SLOTS) {
            CrossCoreWaitFlag<2, PIPE_MTE2>(static_cast<uint16_t>(MIX_ACK_FLAG_BASE + slot));
        }
        const cblas3::GemmTile r = LoadTriGemmTile(t, triIdx, isUpper);
        const uint64_t slotBase =
            static_cast<uint64_t>(unit * CSYRKX_MIX_RING_SLOTS + slot) * 2U * CSYRKX_MIX_TILE_FLOATS;
        RunMixMatmulTile<MM, TRANS_MODE>(
            mm, r, t, paBase, qbBase, rbBase, ringBase + slotBase, ringBase + slotBase + CSYRKX_MIX_TILE_FLOATS);
        CrossCoreSetFlag<2, PIPE_FIX>(static_cast<uint16_t>(MIX_DATA_FLAG_BASE + slot));
        ++localIter;
    }

    mm.End();
    const uint32_t drainCnt = (localIter < CSYRKX_MIX_RING_SLOTS) ? localIter : CSYRKX_MIX_RING_SLOTS;
    for (uint32_t d = 0U; d < drainCnt; ++d) {
        CrossCoreWaitFlag<2, PIPE_MTE2>(static_cast<uint16_t>(MIX_ACK_FLAG_BASE + ((localIter - 1U - d) & 1U)));
    }
}

// ============================================================================
//  Fused MIX Combine AIV Helpers
// ============================================================================
struct MixRectJob {
    uint32_t c0;
    uint32_t bCols;
    uint32_t r0;
    uint32_t rectRows;
};

struct MixExtremeRepairRef {
    GM_ADDR a;
    GM_ADDR b;
    CsyrkxDirectTilingData dd;
};

__aicore__ inline void IssueMixRect2DLoad(
    const CsyrkxCombineCtx& ctx, const GlobalTensor<float>& slotPrGm, const GlobalTensor<float>& slotPiGm,
    const CsyrkxCombineTilingData& comb, uint32_t colBase, uint32_t rowBase, const MixRectJob& job, uint32_t s,
    const DataCopyPadExtParams<float>& padParams)
{
    const event_t ev = (s == 0U) ? EVENT_ID0 : EVENT_ID1;
    const uint64_t rOff = static_cast<uint64_t>(job.c0) * CBLAS3_TILE_N + job.r0;
    const LocalTensor<float>& dstR = ctx.alphaRealOnly ? ctx.cr[s] : ctx.pr[s];
    const LocalTensor<float>& dstI = ctx.alphaRealOnly ? ctx.ci[s] : ctx.pi[s];
    if (job.rectRows == CBLAS3_TILE_N) {
        const uint32_t totalFloats = job.bCols * CBLAS3_TILE_N;
        DataCopy(dstR, slotPrGm[rOff], totalFloats);
        DataCopy(dstI, slotPiGm[rOff], totalFloats);
    } else {
        DataCopyParams rP{
            static_cast<uint16_t>(job.bCols), static_cast<uint16_t>(job.rectRows >> 3U),
            static_cast<uint16_t>((CBLAS3_TILE_N - job.rectRows) >> 3U), 0U};
        DataCopy(dstR, slotPrGm[rOff], rP);
        DataCopy(dstI, slotPiGm[rOff], rP);
    }

    if (ctx.applyBeta) {
        const uint64_t cOff =
            (static_cast<uint64_t>(colBase + job.c0) * comb.ldc + (rowBase + job.r0)) * cblas3::COMPLEX_ELENUM;
        const uint32_t cGap =
            (comb.ldc - job.rectRows) * cblas3::COMPLEX_ELENUM * static_cast<uint32_t>(sizeof(float));
        DataCopyExtParams cP{
            static_cast<uint16_t>(job.bCols),
            job.rectRows * cblas3::COMPLEX_ELENUM * static_cast<uint32_t>(sizeof(float)), cGap, 0U, 0U};
        DataCopyPad(ctx.stage[s], ctx.cGm[cOff], cP, padParams);
    }
    SetFlag<HardEvent::MTE2_V>(ev);
}

__aicore__ inline void CombineBetaAndInterleaveToOut(
    const CsyrkxCombineCtx& ctx, const CsyrkxCombineTilingData& comb, uint32_t cur, uint32_t elems,
    bool (&vWaitMte3)[2])
{
    const event_t ev = (cur == 0U) ? EVENT_ID0 : EVENT_ID1;
    if (!ctx.applyBeta) {
        if (vWaitMte3[cur]) {
            WaitFlag<HardEvent::MTE3_V>(ev);
            vWaitMte3[cur] = false;
        }
        InterleavePlanes5HDPrebuilt(ctx.cOutPtr[cur], ctx.interTmpPtr, ctx.srcCrCi[cur], elems);
        return;
    }
    if (comb.betaIm == 0.0F) {
        InterleavePlanes5HDPrebuilt(ctx.tmpAPtr, ctx.interTmpPtr, ctx.srcCrCi[cur], elems);
        const uint32_t fElems = elems * cblas3::COMPLEX_ELENUM;
        const LocalTensor<float>& betaSrc = (comb.betaRe != 1.0F) ? ctx.interleaveTmp : ctx.stage[cur];
        if (comb.betaRe != 1.0F) {
            Muls(ctx.interleaveTmp, ctx.stage[cur], comb.betaRe, fElems);
            PipeBarrier<PIPE_V>();
        }
        if (vWaitMte3[cur]) {
            WaitFlag<HardEvent::MTE3_V>(ev);
            vWaitMte3[cur] = false;
        }
        Add(ctx.cOut[cur], betaSrc, ctx.tmpA, fElems);
        PipeBarrier<PIPE_V>();
        return;
    }
    ApplyBetaFromLoadedStage(
        ctx.stage[cur], ctx.cr[cur], ctx.ci[cur], ctx.tmpA, ctx.tmpB, ctx.interleaveTmp,
        ctx.interleaveTmp[COMBINE_CHUNK], elems, comb.betaRe, comb.betaIm);
    if (vWaitMte3[cur]) {
        WaitFlag<HardEvent::MTE3_V>(ev);
        vWaitMte3[cur] = false;
    }
    InterleavePlanes5HDPrebuilt(ctx.cOutPtr[cur], ctx.interTmpPtr, ctx.srcCrCi[cur], elems);
}

__aicore__ inline void RepairSingleCombineElem(
    const LocalTensor<float>& prBuf, const LocalTensor<float>& piBuf, const LocalTensor<float>& stageBuf,
    const LocalTensor<float>& tmpA, const LocalTensor<float>& tmpB, const GlobalTensor<float>& aGm,
    const GlobalTensor<float>& bGm, uint32_t idx, const CsyrkxCombineTilingData& comb, bool applyAlpha,
    const MixExtremeRepairRef* ref, bool canExact, uint32_t row, uint32_t col, bool& syncedMte2, float& outRe,
    float& outIm)
{
    const bool applyBeta = (comb.isBetaZero == 0U);
    const float cRe = applyBeta ? stageBuf.GetValue(idx * cblas3::COMPLEX_ELENUM) : 0.0F;
    const float cIm = applyBeta ? stageBuf.GetValue(idx * cblas3::COMPLEX_ELENUM + 1U) : 0.0F;
    if (!applyAlpha) {
        FinalizeComplexDD(
            0.0F, 0.0F, 0, 0.0F, 0.0F, 0, 0.0F, 0.0F, applyBeta, comb.betaRe, comb.betaIm, cRe, cIm, outRe, outIm);
        return;
    }
    if (canExact) {
        if (!syncedMte2) {
            SetFlag<HardEvent::V_MTE2>(EVENT_ID2);
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
            syncedMte2 = true;
        }
        ComputePairExtremeDDValue(aGm, bGm, tmpA, tmpB, row, col, ref->dd, applyBeta, cRe, cIm, outRe, outIm);
        return;
    }
    const float pr = prBuf.GetValue(idx);
    const float pi = piBuf.GetValue(idx);
    FinalizeComplexDD(
        pr, 0.0F, 0, pi, 0.0F, 0, comb.alphaRe, comb.alphaIm, applyBeta, comb.betaRe, comb.betaIm, cRe, cIm, outRe,
        outIm);
}

__aicore__ inline bool InitRepairRefGm(
    const MixExtremeRepairRef* ref, GlobalTensor<float>& aGm, GlobalTensor<float>& bGm)
{
    if (ref != nullptr && ref->a != nullptr && ref->b != nullptr) {
        aGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(ref->a));
        bGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(ref->b));
        return true;
    }
    return false;
}

// High-precision scalar repair for overflow / NaN cancellation in Combine and pure-scale paths.
// Marked noinline so hot Combine paths suffer zero code bloat or I-cache impact.
__attribute__((noinline)) __aicore__ void RepairCombineNaNInUb(
    const LocalTensor<float>& cOut, const LocalTensor<float>& prBuf, const LocalTensor<float>& piBuf,
    const LocalTensor<float>& stageBuf, const LocalTensor<float>& tmpA, const LocalTensor<float>& tmpB,
    uint32_t elems, const CsyrkxCombineTilingData& comb, bool applyAlpha, const MixExtremeRepairRef* ref,
    uint32_t col0, uint32_t row0, uint32_t colStride, uint32_t validRows)
{
    SetFlag<HardEvent::V_S>(EVENT_ID2);
    WaitFlag<HardEvent::V_S>(EVENT_ID2);
    bool repaired = false;
    bool syncedMte2 = false;
    GlobalTensor<float> aGm;
    GlobalTensor<float> bGm;
    const bool hasRef = applyAlpha && InitRepairRefGm(ref, aGm, bGm) && (colStride > 0U);
    for (uint32_t i = 0U; i < elems; ++i) {
        const float oRe = cOut.GetValue(i * cblas3::COMPLEX_ELENUM);
        const float oIm = cOut.GetValue(i * cblas3::COMPLEX_ELENUM + 1U);
        if (IsFiniteF32(oRe) && IsFiniteF32(oIm)) {
            continue;
        }
        const uint32_t dc = hasRef ? (i / colStride) : 0U;
        const uint32_t dr = hasRef ? (i - dc * colStride) : 0U;
        float outRe = oRe;
        float outIm = oIm;
        RepairSingleCombineElem(
            prBuf, piBuf, stageBuf, tmpA, tmpB, aGm, bGm, i, comb, applyAlpha, ref, hasRef && (dr < validRows),
            row0 + dr, col0 + dc, syncedMte2, outRe, outIm);
        cOut.SetValue(i * cblas3::COMPLEX_ELENUM, outRe);
        cOut.SetValue(i * cblas3::COMPLEX_ELENUM + 1U, outIm);
        repaired = true;
    }
    if (repaired) {
        SetFlag<HardEvent::S_V>(EVENT_ID2);
        WaitFlag<HardEvent::S_V>(EVENT_ID2);
        SetFlag<HardEvent::S_MTE3>(EVENT_ID2);
        WaitFlag<HardEvent::S_MTE3>(EVENT_ID2);
    }
}

__attribute__((noinline)) __aicore__ void RepairCombinePlanarNaNInUb(
    const LocalTensor<float>& crBuf, const LocalTensor<float>& ciBuf, const LocalTensor<float>& prBuf,
    const LocalTensor<float>& piBuf, const LocalTensor<float>& stageBuf, const LocalTensor<float>& tmpA,
    const LocalTensor<float>& tmpB, uint32_t elems, const CsyrkxCombineTilingData& comb,
    const MixExtremeRepairRef* ref, uint32_t colBase, uint32_t rowBase, uint32_t sub, bool isUpper)
{
    SetFlag<HardEvent::V_S>(EVENT_ID2);
    WaitFlag<HardEvent::V_S>(EVENT_ID2);
    bool repaired = false;
    bool syncedMte2 = false;
    GlobalTensor<float> aGm;
    GlobalTensor<float> bGm;
    const bool hasRef = InitRepairRefGm(ref, aGm, bGm);
    for (uint32_t i = 0U; i < elems; ++i) {
        const float oRe = crBuf.GetValue(i);
        const float oIm = ciBuf.GetValue(i);
        if (IsFiniteF32(oRe) && IsFiniteF32(oIm)) {
            continue;
        }
        const uint32_t dOff = (sub + 2U * (i >> 6U)) * 8U;
        const uint32_t col = colBase + dOff + ((i & 63U) >> 3U);
        const uint32_t row = rowBase + dOff + (i & 7U);
        const bool inTri = isUpper ? (row <= col) : (row >= col);
        float outRe = oRe;
        float outIm = oIm;
        RepairSingleCombineElem(
            prBuf, piBuf, stageBuf, tmpA, tmpB, aGm, bGm, i, comb, true, ref, hasRef && inTri, row, col, syncedMte2,
            outRe, outIm);
        crBuf.SetValue(i, outRe);
        ciBuf.SetValue(i, outIm);
        repaired = true;
    }
    if (repaired) {
        SetFlag<HardEvent::S_V>(EVENT_ID2);
        WaitFlag<HardEvent::S_V>(EVENT_ID2);
    }
}

__aicore__ inline void ApplyAlphaAndCombineBeta(
    const CsyrkxCombineCtx& ctx, const CsyrkxCombineTilingData& comb, uint32_t cur, uint32_t elems, bool applyAlpha,
    bool (&vWaitMte3)[2], const MixExtremeRepairRef* ref, uint32_t col0, uint32_t row0, uint32_t colStride,
    uint32_t validRows)
{
    ApplyAlphaScaleToCrCi(
        ctx.alphaRealOnly ? ctx.cr[cur] : ctx.pr[cur], ctx.alphaRealOnly ? ctx.ci[cur] : ctx.pi[cur], ctx.cr[cur],
        ctx.ci[cur], ctx.tmpA, ctx.tmpB, elems, applyAlpha, comb.alphaRe, comb.alphaIm, ctx.alphaRealOnly);
    CombineBetaAndInterleaveToOut(ctx, comb, cur, elems, vWaitMte3);
    const uint32_t fElems = elems * cblas3::COMPLEX_ELENUM;
    if (fElems == 0U) {
        return;
    }
    Abs(ctx.tmpA, ctx.cOut[cur], fElems);
    PipeBarrier<PIPE_V>();
    FastReduceSumAbsToSlots(ctx.interleaveTmp, ctx.tmpA, ctx.interleaveTmp[64U], fElems);
    PipeBarrier<PIPE_V>();
    SetFlag<HardEvent::V_S>(EVENT_ID2);
    WaitFlag<HardEvent::V_S>(EVENT_ID2);
    if (!(ReadFastReduceSumSlots(ctx.interleaveTmp, fElems) <= 3.4028234e38F)) {
        RepairCombineNaNInUb(
            ctx.cOut[cur], ctx.pr[cur], ctx.pi[cur], ctx.stage[cur], ctx.tmpA, ctx.tmpB, elems, comb, applyAlpha, ref,
            col0, row0, colStride, validRows);
    }
}

__aicore__ inline void ComputeAndStoreMixRect2D(
    const CsyrkxCombineCtx& ctx, const CsyrkxCombineTilingData& comb, const MixExtremeRepairRef* ref, uint32_t colBase,
    uint32_t rowBase, const MixRectJob& job, uint32_t cur, bool (&vWaitMte3)[2], bool (&vUsedForMte2)[2])
{
    const event_t ev = (cur == 0U) ? EVENT_ID0 : EVENT_ID1;
    WaitFlag<HardEvent::MTE2_V>(ev);
    const uint32_t elems = job.bCols * job.rectRows;
    ApplyAlphaAndCombineBeta(
        ctx, comb, cur, elems, true, vWaitMte3, ref, colBase + job.c0, rowBase + job.r0, job.rectRows, job.rectRows);
    SetFlag<HardEvent::V_MTE2>(ev);
    vUsedForMte2[cur] = true;

    SetFlag<HardEvent::V_MTE3>(ev);
    WaitFlag<HardEvent::V_MTE3>(ev);
    const uint64_t cOff =
        (static_cast<uint64_t>(colBase + job.c0) * comb.ldc + (rowBase + job.r0)) * cblas3::COMPLEX_ELENUM;
    const uint32_t cGap = (comb.ldc - job.rectRows) * cblas3::COMPLEX_ELENUM * static_cast<uint32_t>(sizeof(float));
    DataCopyExtParams outP{
        static_cast<uint16_t>(job.bCols),
        job.rectRows * cblas3::COMPLEX_ELENUM * static_cast<uint32_t>(sizeof(float)), 0U, cGap, 0U};
    DataCopyPad(ctx.cGm[cOff], ctx.cOut[cur], outP);
    SetFlag<HardEvent::MTE3_V>(ev);
    vWaitMte3[cur] = true;
}

__aicore__ inline void WaitSlotForMte2(uint32_t s, bool (&vUsedForMte2)[2])
{
    if (vUsedForMte2[s]) {
        WaitFlag<HardEvent::V_MTE2>(s == 0U ? EVENT_ID0 : EVENT_ID1);
        vUsedForMte2[s] = false;
    }
}

struct MixColJob {
    uint64_t rOff;
    uint64_t cOff;
    uint32_t col;
    uint32_t lo;
    uint32_t len;
};

__aicore__ inline bool NextMixColJob(
    uint32_t& cLocal, uint32_t validCols, uint32_t colBase, uint32_t rowBase, uint32_t validRows, uint32_t ldc,
    bool isUpper, MixColJob& job)
{
    const uint32_t tileRowHi = rowBase + validRows - 1U;
    while (cLocal < validCols) {
        const uint32_t col = colBase + cLocal;
        const uint32_t lo = isUpper ? rowBase : ((rowBase > col) ? rowBase : col);
        const uint32_t hi = isUpper ? ((tileRowHi < col) ? tileRowHi : col) : tileRowHi;
        const uint32_t curC = cLocal;
        cLocal += 2U;
        if (lo <= hi) {
            job.col = col;
            job.lo = lo;
            job.len = hi - lo + 1U;
            job.rOff = static_cast<uint64_t>(curC) * CBLAS3_TILE_N + (lo - rowBase);
            job.cOff = (static_cast<uint64_t>(col) * ldc + lo) * cblas3::COMPLEX_ELENUM;
            return true;
        }
    }
    return false;
}

__aicore__ inline void IssueMixColLoad(
    const CsyrkxCombineCtx& ctx, const GlobalTensor<float>& slotPrGm, const GlobalTensor<float>& slotPiGm,
    const MixColJob& job, uint32_t s, const DataCopyPadExtParams<float>& padParams)
{
    DataCopyExtParams rP{1U, job.len * static_cast<uint32_t>(sizeof(float)), 0U, 0U, 0U};
    DataCopyExtParams cP{1U, job.len * cblas3::COMPLEX_ELENUM * static_cast<uint32_t>(sizeof(float)), 0U, 0U, 0U};
    if (ctx.alphaRealOnly) {
        DataCopyPad(ctx.cr[s], slotPrGm[job.rOff], rP, padParams);
        DataCopyPad(ctx.ci[s], slotPiGm[job.rOff], rP, padParams);
    } else {
        DataCopyPad(ctx.pr[s], slotPrGm[job.rOff], rP, padParams);
        DataCopyPad(ctx.pi[s], slotPiGm[job.rOff], rP, padParams);
    }
    if (ctx.applyBeta) {
        DataCopyPad(ctx.stage[s], ctx.cGm[job.cOff], cP, padParams);
    }
    SetFlag<HardEvent::MTE2_V>(s == 0U ? EVENT_ID0 : EVENT_ID1);
}

struct MixCombineState {
    bool vWaitMte3[2];
    bool vUsedForMte2[2];
    uint32_t bSlot;
    DataCopyPadExtParams<float> padParams;
};

__aicore__ inline void MixCombineOffDiagAligned(
    const CsyrkxCombineCtx& ctx, const GlobalTensor<float>& slotPrGm, const GlobalTensor<float>& slotPiGm,
    const CsyrkxCombineTilingData& comb, const MixExtremeRepairRef* repairRef, uint32_t colBase, uint32_t rowBase,
    uint32_t cBegin, uint32_t cEnd, uint32_t alignedRows, MixCombineState& st)
{
    if (alignedRows == 0U) {
        return;
    }
    const uint32_t maxBatchCols = COMBINE_CHUNK / alignedRows;
    uint32_t cCur = cBegin;
    uint32_t bCur = (cCur + maxBatchCols > cEnd) ? (cEnd - cCur) : maxBatchCols;
    MixRectJob curJob{cCur, bCur, 0U, alignedRows};
    const uint32_t s0 = st.bSlot & 1U;
    WaitSlotForMte2(s0, st.vUsedForMte2);
    IssueMixRect2DLoad(ctx, slotPrGm, slotPiGm, comb, colBase, rowBase, curJob, s0, st.padParams);

    for (bool hasMore = true; hasMore;) {
        const uint32_t cur = st.bSlot & 1U;
        const uint32_t nxt = cur ^ 1U;
        const uint32_t cNxt = cCur + bCur;
        const bool hasNext = (cNxt < cEnd);
        uint32_t bNxt = 0U;
        MixRectJob nxtJob{};
        if (hasNext) {
            bNxt = (cNxt + maxBatchCols > cEnd) ? (cEnd - cNxt) : maxBatchCols;
            nxtJob = {cNxt, bNxt, 0U, alignedRows};
            WaitSlotForMte2(nxt, st.vUsedForMte2);
            IssueMixRect2DLoad(ctx, slotPrGm, slotPiGm, comb, colBase, rowBase, nxtJob, nxt, st.padParams);
        }
        ComputeAndStoreMixRect2D(ctx, comb, repairRef, colBase, rowBase, curJob, cur, st.vWaitMte3, st.vUsedForMte2);
        ++st.bSlot;
        hasMore = hasNext;
        cCur = cNxt;
        bCur = bNxt;
        curJob = nxtJob;
    }
}

__aicore__ inline void MixCombineOffDiagTail(
    const CsyrkxCombineCtx& ctx, const GlobalTensor<float>& slotPrGm, const GlobalTensor<float>& slotPiGm,
    const CsyrkxCombineTilingData& comb, const MixExtremeRepairRef* repairRef, uint32_t colBase, uint32_t rowBase,
    uint32_t cBegin, uint32_t cEnd, uint32_t alignedRows, uint32_t tailRows, MixCombineState& st)
{
    const uint32_t cCnt = cEnd - cBegin;
    const uint32_t s = st.bSlot & 1U;
    const event_t ev = (s == 0U) ? EVENT_ID0 : EVENT_ID1;
    WaitSlotForMte2(s, st.vUsedForMte2);

    const uint64_t rOff = static_cast<uint64_t>(cBegin) * CBLAS3_TILE_N + alignedRows;
    DataCopyExtParams rP{
        static_cast<uint16_t>(cCnt), tailRows * static_cast<uint32_t>(sizeof(float)),
        (CBLAS3_TILE_N - tailRows) * static_cast<uint32_t>(sizeof(float)), 0U, 0U};
    DataCopyPadExtParams<float> rPad{true, 0U, static_cast<uint8_t>(8U - tailRows), 0.0F};
    DataCopyPad(ctx.alphaRealOnly ? ctx.cr[s] : ctx.pr[s], slotPrGm[rOff], rP, rPad);
    DataCopyPad(ctx.alphaRealOnly ? ctx.ci[s] : ctx.pi[s], slotPiGm[rOff], rP, rPad);

    const uint32_t cBlocksGap = (tailRows <= 4U) ? 1U : 0U;
    const uint32_t cRightPad = (tailRows <= 4U) ? (8U - tailRows * 2U) : (16U - tailRows * 2U);
    const uint32_t cTailGap = (comb.ldc - tailRows) * cblas3::COMPLEX_ELENUM * static_cast<uint32_t>(sizeof(float));
    const uint64_t cOff =
        (static_cast<uint64_t>(colBase + cBegin) * comb.ldc + (rowBase + alignedRows)) * cblas3::COMPLEX_ELENUM;

    if (ctx.applyBeta) {
        DataCopyExtParams cInP{
            static_cast<uint16_t>(cCnt), tailRows * cblas3::COMPLEX_ELENUM * static_cast<uint32_t>(sizeof(float)),
            cTailGap, cBlocksGap, 0U};
        DataCopyPadExtParams<float> cPad{cRightPad > 0U, 0U, static_cast<uint8_t>(cRightPad), 0.0F};
        DataCopyPad(ctx.stage[s], ctx.cGm[cOff], cInP, cPad);
    }
    SetFlag<HardEvent::MTE2_V>(ev);
    WaitFlag<HardEvent::MTE2_V>(ev);

    ApplyAlphaAndCombineBeta(
        ctx, comb, s, cCnt * 8U, true, st.vWaitMte3, repairRef, colBase + cBegin, rowBase + alignedRows, 8U, tailRows);
    SetFlag<HardEvent::V_MTE2>(ev);
    st.vUsedForMte2[s] = true;
    SetFlag<HardEvent::V_MTE3>(ev);
    WaitFlag<HardEvent::V_MTE3>(ev);
    DataCopyExtParams cOutP{
        static_cast<uint16_t>(cCnt), tailRows * cblas3::COMPLEX_ELENUM * static_cast<uint32_t>(sizeof(float)),
        cBlocksGap, cTailGap, 0U};
    DataCopyPad(ctx.cGm[cOff], ctx.cOut[s], cOutP);
    SetFlag<HardEvent::MTE3_V>(ev);
    st.vWaitMte3[s] = true;
    ++st.bSlot;
}

__aicore__ inline void MixCombineDiagRects(
    const CsyrkxCombineCtx& ctx, const GlobalTensor<float>& slotPrGm, const GlobalTensor<float>& slotPiGm,
    const CsyrkxCombineTilingData& comb, const MixExtremeRepairRef* repairRef, uint32_t colBase, uint32_t rowBase,
    uint32_t sub, bool isUpper, MixCombineState& st)
{
    uint32_t sIdx = isUpper ? (1U + sub) : sub;
    const uint32_t sEnd = isUpper ? 16U : 15U;
    if (sIdx >= sEnd) {
        return;
    }
    MixRectJob curJob{sIdx * 8U, 8U, isUpper ? 0U : (sIdx * 8U + 8U), isUpper ? (sIdx * 8U) : (120U - sIdx * 8U)};
    const uint32_t s0 = st.bSlot & 1U;
    WaitSlotForMte2(s0, st.vUsedForMte2);
    IssueMixRect2DLoad(ctx, slotPrGm, slotPiGm, comb, colBase, rowBase, curJob, s0, st.padParams);

    for (bool hasMore = true; hasMore;) {
        const uint32_t cur = st.bSlot & 1U;
        const uint32_t nxt = cur ^ 1U;
        sIdx += 2U;
        const bool hasNext = (sIdx < sEnd);
        MixRectJob nxtJob{};
        if (hasNext) {
            nxtJob = {sIdx * 8U, 8U, isUpper ? 0U : (sIdx * 8U + 8U), isUpper ? (sIdx * 8U) : (120U - sIdx * 8U)};
            WaitSlotForMte2(nxt, st.vUsedForMte2);
            IssueMixRect2DLoad(ctx, slotPrGm, slotPiGm, comb, colBase, rowBase, nxtJob, nxt, st.padParams);
        }
        ComputeAndStoreMixRect2D(ctx, comb, repairRef, colBase, rowBase, curJob, cur, st.vWaitMte3, st.vUsedForMte2);
        ++st.bSlot;
        hasMore = hasNext;
        curJob = nxtJob;
    }
}

__aicore__ inline void LoadMixDiagCorners(
    const CsyrkxCombineCtx& ctx, const GlobalTensor<float>& slotPrGm, const GlobalTensor<float>& slotPiGm,
    const CsyrkxCombineTilingData& comb, uint32_t colBase, uint32_t rowBase, uint32_t sub, uint32_t s,
    const DataCopyPadExtParams<float>& padParams)
{
    DataCopyExtParams p8x8{
        8U, 8U * static_cast<uint32_t>(sizeof(float)), (CBLAS3_TILE_N - 8U) * static_cast<uint32_t>(sizeof(float)), 0U,
        0U};
    for (uint32_t k = 0U; k < 8U; ++k) {
        const uint32_t dOff = (sub + 2U * k) * 8U;
        const uint64_t rOff = static_cast<uint64_t>(dOff) * CBLAS3_TILE_N + dOff;
        DataCopyPad(ctx.pr[s][k * 64U], slotPrGm[rOff], p8x8, padParams);
        DataCopyPad(ctx.pi[s][k * 64U], slotPiGm[rOff], p8x8, padParams);
    }
    if (!ctx.applyBeta) {
        return;
    }
    const uint32_t c8Gap = (comb.ldc - 8U) * cblas3::COMPLEX_ELENUM * static_cast<uint32_t>(sizeof(float));
    DataCopyExtParams c8x8{8U, 8U * cblas3::COMPLEX_ELENUM * static_cast<uint32_t>(sizeof(float)), c8Gap, 0U, 0U};
    for (uint32_t k = 0U; k < 8U; ++k) {
        const uint32_t dOff = (sub + 2U * k) * 8U;
        const uint64_t cOff =
            (static_cast<uint64_t>(colBase + dOff) * comb.ldc + (rowBase + dOff)) * cblas3::COMPLEX_ELENUM;
        DataCopyPad(ctx.stage[s][k * 64U * cblas3::COMPLEX_ELENUM], ctx.cGm[cOff], c8x8, padParams);
    }
}

__aicore__ inline void ComputeMixDiagCornerBeta(
    const CsyrkxCombineCtx& ctx, const CsyrkxCombineTilingData& comb, const MixExtremeRepairRef* repairRef,
    uint32_t colBase, uint32_t rowBase, uint32_t sub, bool isUpper, uint32_t s)
{
    constexpr uint32_t cornerElems = 512U;
    ApplyAlphaScaleToCrCi(
        ctx.pr[s], ctx.pi[s], ctx.cr[s], ctx.ci[s], ctx.tmpA, ctx.tmpB, cornerElems, true, comb.alphaRe, comb.alphaIm,
        false);
    if (ctx.applyBeta) {
        ApplyBetaFromLoadedStage(
            ctx.stage[s], ctx.cr[s], ctx.ci[s], ctx.tmpA, ctx.tmpB, ctx.interleaveTmp,
            ctx.interleaveTmp[COMBINE_CHUNK], cornerElems, comb.betaRe, comb.betaIm);
    }
    constexpr uint32_t fCorner = cornerElems * cblas3::COMPLEX_ELENUM;
    Abs(ctx.tmpA, ctx.cr[s], cornerElems);
    Abs(ctx.tmpA[cornerElems], ctx.ci[s], cornerElems);
    PipeBarrier<PIPE_V>();
    FastReduceSumAbsToSlots(ctx.interleaveTmp, ctx.tmpA, ctx.interleaveTmp[64U], fCorner);
    PipeBarrier<PIPE_V>();
    SetFlag<HardEvent::V_S>(EVENT_ID2);
    WaitFlag<HardEvent::V_S>(EVENT_ID2);
    if (!(ReadFastReduceSumSlots(ctx.interleaveTmp, fCorner) <= 3.4028234e38F)) {
        RepairCombinePlanarNaNInUb(
            ctx.cr[s], ctx.ci[s], ctx.pr[s], ctx.pi[s], ctx.stage[s], ctx.tmpA, ctx.tmpB, cornerElems, comb, repairRef,
            colBase, rowBase, sub, isUpper);
    }
}

__aicore__ inline void MixCombineDiagCorners(
    const CsyrkxCombineCtx& ctx, const GlobalTensor<float>& slotPrGm, const GlobalTensor<float>& slotPiGm,
    const CsyrkxCombineTilingData& comb, const MixExtremeRepairRef* repairRef, uint32_t colBase, uint32_t rowBase,
    uint32_t sub, bool isUpper, MixCombineState& st)
{
    constexpr uint32_t cornerElems = 512U;
    const uint32_t s = st.bSlot & 1U;
    const event_t ev = (s == 0U) ? EVENT_ID0 : EVENT_ID1;
    WaitSlotForMte2(s, st.vUsedForMte2);
    LoadMixDiagCorners(ctx, slotPrGm, slotPiGm, comb, colBase, rowBase, sub, s, st.padParams);
    SetFlag<HardEvent::MTE2_V>(ev);
    WaitFlag<HardEvent::MTE2_V>(ev);

    ComputeMixDiagCornerBeta(ctx, comb, repairRef, colBase, rowBase, sub, isUpper, s);
    if (!isUpper) {
        Gather(ctx.tmpA, ctx.cr[s], ctx.diagLowerIdxU, 0U, cornerElems);
        Gather(ctx.tmpB, ctx.ci[s], ctx.diagLowerIdxU, 0U, cornerElems);
        PipeBarrier<PIPE_V>();
    }
    if (st.vWaitMte3[s]) {
        WaitFlag<HardEvent::MTE3_V>(ev);
        st.vWaitMte3[s] = false;
    }
    InterleavePlanes5HD(
        ctx.cOut[s], ctx.interleaveTmp, isUpper ? ctx.cr[s] : ctx.tmpA, isUpper ? ctx.ci[s] : ctx.tmpB, cornerElems);
    SetFlag<HardEvent::V_MTE2>(ev);
    st.vUsedForMte2[s] = true;

    SetFlag<HardEvent::V_MTE3>(ev);
    WaitFlag<HardEvent::V_MTE3>(ev);
    for (uint32_t k = 0U; k < 8U; ++k) {
        const uint32_t dOff = (sub + 2U * k) * 8U;
        for (uint32_t dc = 0U; dc < 8U; ++dc) {
            const uint32_t len = isUpper ? (dc + 1U) : (8U - dc);
            const uint32_t rStart = isUpper ? 0U : dc;
            const uint64_t cOff =
                (static_cast<uint64_t>(colBase + dOff + dc) * comb.ldc + (rowBase + dOff + rStart)) *
                cblas3::COMPLEX_ELENUM;
            DataCopyExtParams cP{1U, len * cblas3::COMPLEX_ELENUM * static_cast<uint32_t>(sizeof(float)), 0U, 0U, 0U};
            DataCopyPad(ctx.cGm[cOff], ctx.cOut[s][(k * 64U + dc * 8U) * cblas3::COMPLEX_ELENUM], cP);
        }
    }
    SetFlag<HardEvent::MTE3_V>(ev);
    st.vWaitMte3[s] = true;
    ++st.bSlot;
}

__aicore__ inline void MixCombinePerColFallback(
    const CsyrkxCombineCtx& ctx, const GlobalTensor<float>& slotPrGm, const GlobalTensor<float>& slotPiGm,
    const CsyrkxCombineTilingData& comb, const MixExtremeRepairRef* repairRef, uint32_t colBase, uint32_t rowBase,
    uint32_t validCols, uint32_t validRows, uint32_t sub, bool isUpper, MixCombineState& st)
{
    uint32_t cLocal = sub;
    MixColJob curJob{};
    if (!NextMixColJob(cLocal, validCols, colBase, rowBase, validRows, comb.ldc, isUpper, curJob)) {
        return;
    }
    const uint32_t s0 = st.bSlot & 1U;
    WaitSlotForMte2(s0, st.vUsedForMte2);
    IssueMixColLoad(ctx, slotPrGm, slotPiGm, curJob, s0, st.padParams);

    for (bool hasMore = true; hasMore;) {
        const uint32_t cur = st.bSlot & 1U;
        const uint32_t nxt = cur ^ 1U;
        const event_t ev = (cur == 0U) ? EVENT_ID0 : EVENT_ID1;
        MixColJob nxtJob{};
        const bool hasNext = NextMixColJob(cLocal, validCols, colBase, rowBase, validRows, comb.ldc, isUpper, nxtJob);
        if (hasNext) {
            WaitSlotForMte2(nxt, st.vUsedForMte2);
            IssueMixColLoad(ctx, slotPrGm, slotPiGm, nxtJob, nxt, st.padParams);
        }
        WaitFlag<HardEvent::MTE2_V>(ev);
        ApplyAlphaAndCombineBeta(
            ctx, comb, cur, curJob.len, true, st.vWaitMte3, repairRef, curJob.col, curJob.lo, curJob.len, curJob.len);
        SetFlag<HardEvent::V_MTE2>(ev);
        st.vUsedForMte2[cur] = true;
        SetFlag<HardEvent::V_MTE3>(ev);
        WaitFlag<HardEvent::V_MTE3>(ev);
        DataCopyExtParams cP{
            1U, curJob.len * cblas3::COMPLEX_ELENUM * static_cast<uint32_t>(sizeof(float)), 0U, 0U, 0U};
        DataCopyPad(ctx.cGm[curJob.cOff], ctx.cOut[cur], cP);
        SetFlag<HardEvent::MTE3_V>(ev);
        st.vWaitMte3[cur] = true;
        ++st.bSlot;
        hasMore = hasNext;
        curJob = nxtJob;
    }
}

__aicore__ inline uint32_t ClampTileExtent(uint32_t base, uint32_t total, uint32_t tileSize)
{
    if (base >= total) {
        return 0U;
    }
    return (base + tileSize > total) ? (total - base) : tileSize;
}

__aicore__ inline void MixCombineOffDiagTile(
    const CsyrkxCombineCtx& ctx, const GlobalTensor<float>& slotPrGm, const GlobalTensor<float>& slotPiGm,
    const CsyrkxCombineTilingData& comb, const MixExtremeRepairRef* repairRef, uint32_t colBase, uint32_t rowBase,
    uint32_t validCols, uint32_t validRows, uint32_t sub, MixCombineState& st)
{
    const uint32_t splitCol = (validCols + 1U) / 2U;
    const uint32_t cBegin = (sub == 0U) ? 0U : splitCol;
    const uint32_t cEnd = (sub == 0U) ? splitCol : validCols;
    if (cBegin >= cEnd) {
        return;
    }
    const uint32_t alignedRows = validRows & ~7U;
    const uint32_t tailRows = validRows - alignedRows;
    if (alignedRows > 0U) {
        MixCombineOffDiagAligned(
            ctx, slotPrGm, slotPiGm, comb, repairRef, colBase, rowBase, cBegin, cEnd, alignedRows, st);
    }
    if (tailRows > 0U) {
        MixCombineOffDiagTail(
            ctx, slotPrGm, slotPiGm, comb, repairRef, colBase, rowBase, cBegin, cEnd, alignedRows, tailRows, st);
    }
}

__aicore__ inline void MixCombineOneTile(
    const CsyrkxCombineCtx& ctx, __gm__ float* ringBase, const CsyrkxCombineTilingData& comb,
    const MixExtremeRepairRef* repairRef, uint32_t unit, uint16_t slot, uint32_t mb, uint32_t nb, uint32_t sub,
    bool isUpper, bool canBatch2D, bool canBatch2DRect, MixCombineState& st)
{
    const uint32_t colBase = mb * CBLAS3_TILE_M;
    const uint32_t rowBase = nb * CBLAS3_TILE_N;
    const uint32_t validCols = ClampTileExtent(colBase, comb.n, CBLAS3_TILE_M);
    const uint32_t validRows = ClampTileExtent(rowBase, comb.n, CBLAS3_TILE_N);
    if (validCols == 0U || validRows == 0U) {
        return;
    }
    const uint64_t slotBase =
        static_cast<uint64_t>(unit * CSYRKX_MIX_RING_SLOTS + slot) * 2U * CSYRKX_MIX_TILE_FLOATS;
    GlobalTensor<float> slotPrGm;
    GlobalTensor<float> slotPiGm;
    slotPrGm.SetGlobalBuffer(ringBase + slotBase, CSYRKX_MIX_TILE_FLOATS);
    slotPiGm.SetGlobalBuffer(ringBase + slotBase + CSYRKX_MIX_TILE_FLOATS, CSYRKX_MIX_TILE_FLOATS);
    slotPrGm.SetL2CacheHint(CacheMode::CACHE_MODE_PERSISTENT);
    slotPiGm.SetL2CacheHint(CacheMode::CACHE_MODE_PERSISTENT);

    const bool useOffDiag2D = (mb != nb) && ((validRows == CBLAS3_TILE_N) ? canBatch2D : canBatch2DRect);
    if (useOffDiag2D) {
        MixCombineOffDiagTile(
            ctx, slotPrGm, slotPiGm, comb, repairRef, colBase, rowBase, validCols, validRows, sub, st);
        return;
    }
    if (mb == nb && validCols == CBLAS3_TILE_M && validRows == CBLAS3_TILE_N && canBatch2DRect) {
        MixCombineDiagRects(ctx, slotPrGm, slotPiGm, comb, repairRef, colBase, rowBase, sub, isUpper, st);
        MixCombineDiagCorners(ctx, slotPrGm, slotPiGm, comb, repairRef, colBase, rowBase, sub, isUpper, st);
        return;
    }
    MixCombinePerColFallback(
        ctx, slotPrGm, slotPiGm, comb, repairRef, colBase, rowBase, validCols, validRows, sub, isUpper, st);
}

__aicore__ inline void MixCombineAivBody(
    const LocalTensor<float>& ub, GM_ADDR ringBuf, GM_ADDR c, const CBlas3GemmTilingData& gemm,
    const CsyrkxCombineTilingData& comb, const MixExtremeRepairRef* repairRef = nullptr)
{
    const uint32_t aivIdx = static_cast<uint32_t>(GetBlockIdx());
    const uint32_t unit = aivIdx >> 1U;
    const uint32_t sub = aivIdx & 1U;
    const uint32_t numUnits = static_cast<uint32_t>(GetBlockNum());
    if (numUnits == 0U || gemm.mBlocks == 0U || comb.n == 0U) {
        return;
    }

    const uint32_t triTiles = (gemm.mBlocks * (gemm.mBlocks + 1U)) / 2U;
    const bool isUpper = (comb.uploMode == CBLAS3_UPLO_UPPER);
    __gm__ float* ringBase = reinterpret_cast<__gm__ float*>(ringBuf);
    CsyrkxCombineCtx ctx;
    InitCombineCtxFromSlab(ub, ctx, nullptr, nullptr, c, comb, !isUpper);

    const bool canBatch2D = (comb.ldc >= CBLAS3_TILE_N) &&
        (static_cast<uint64_t>(comb.ldc - CBLAS3_TILE_N) * cblas3::COMPLEX_ELENUM * sizeof(float) <= MAX_2D_SRC_STRIDE);
    const bool canBatch2DRect = (comb.ldc >= 1U) &&
        (static_cast<uint64_t>(comb.ldc - 1U) * cblas3::COMPLEX_ELENUM * sizeof(float) <= MAX_2D_SRC_STRIDE);

    MixCombineState st{{false, false}, {false, false}, 0U, {false, 0U, 0U, 0.0F}};
    uint32_t localIter = 0U;
    for (uint32_t triIdx = unit; triIdx < triTiles; triIdx += numUnits) {
        const uint16_t slot = static_cast<uint16_t>(localIter & 1U);
        CrossCoreWaitFlag<2, PIPE_MTE2>(static_cast<uint16_t>(MIX_DATA_FLAG_BASE + slot));
        uint32_t mb = 0U;
        uint32_t nb = 0U;
        ResolveMixTriTile(triIdx, gemm.mBlocks, isUpper, mb, nb);
        MixCombineOneTile(
            ctx, ringBase, comb, repairRef, unit, slot, mb, nb, sub, isUpper, canBatch2D, canBatch2DRect, st);
        CrossCoreSetFlag<2, PIPE_MTE2>(static_cast<uint16_t>(MIX_ACK_FLAG_BASE + slot));
        ++localIter;
    }
    DrainCombineSlots(st.vWaitMte3, st.vUsedForMte2);
}

// ============================================================================
//  Shared Phase 0 Helpers (SplitAB, PackTAB, TransPackTAB)
// ============================================================================
__aicore__ inline void StoreSplitPlanes(
    const Phase0GmHandles& gm, uint64_t lo, uint64_t hi, const LocalTensor<float>& re, const LocalTensor<float>& im,
    const LocalTensor<float>& negIm, const DataCopyExtParams& outP, bool isB)
{
    if (!isB) {
        DataCopyPad(gm.paGm[lo], re, outP);
        DataCopyPad(gm.paGm[hi], im, outP);
        return;
    }
    DataCopyPad(gm.qbGm[lo], re, outP);
    DataCopyPad(gm.qbGm[hi], negIm, outP);
    DataCopyPad(gm.rbGm[lo], im, outP);
    DataCopyPad(gm.rbGm[hi], re, outP);
}

__aicore__ inline void ScaleOrNegatePlanes(
    const LocalTensor<float>& re, const LocalTensor<float>& im, const LocalTensor<float>& negIm, uint32_t len,
    bool isB, bool doScaleA, float scaleDown)
{
    if (!isB && doScaleA) {
        Muls(re, re, scaleDown, len);
        Muls(im, im, scaleDown, len);
        PipeBarrier<PIPE_V>();
    } else if (isB) {
        Muls(negIm, im, -1.0F, len);
        PipeBarrier<PIPE_V>();
    }
}

__aicore__ inline void SplitABBatched2D(
    const Phase0GmHandles& gm, const CsyrkxSplitABTilingData& tiling, uint32_t coreIdx, uint32_t coreNum,
    const LocalTensor<float>& stage, const LocalTensor<float>& re, const LocalTensor<float>& im,
    const LocalTensor<float>& negIm, uint64_t outGapBytes)
{
    const uint32_t maxBatchCols = cblas3::SPLIT_CHUNK / tiling.rowsPad;
    const uint32_t targetBatch = cblas3::CeilDivU(tiling.cols * 2U, coreNum);
    uint32_t batchCols = (targetBatch < maxBatchCols) ? targetBatch : maxBatchCols;
    if (batchCols == 0U) {
        batchCols = 1U;
    }
    const uint32_t colBatches = cblas3::CeilDivU(tiling.cols, batchCols);
    const uint32_t totalTasks = colBatches * 2U;
    const bool doScaleA = (tiling.scaleDown != 1.0F);
    for (uint32_t task = coreIdx; task < totalTasks; task += coreNum) {
        const bool isB = (task >= colBatches);
        const uint32_t col0 = (isB ? (task - colBatches) : task) * batchCols;
        const uint32_t bCols = (col0 + batchCols > tiling.cols) ? (tiling.cols - col0) : batchCols;
        const uint32_t totalComplex = bCols * tiling.rowsPad;
        LoadCols2DToUb(
            stage, isB ? gm.bGm : gm.aGm, col0, bCols, tiling.rows, isB ? tiling.ldb : tiling.lda,
            tiling.rowsPad * cblas3::COMPLEX_ELENUM, true);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

        const uint16_t repeats = static_cast<uint16_t>(cblas3::CeilDivU(
            totalComplex * cblas3::COMPLEX_ELENUM * static_cast<uint32_t>(sizeof(float)), cblas3::BYTENUM_REPEAT));
        uint64_t rsvdCnt = 0U;
        GatherMask(re, stage, 1, false, 0, {1, repeats, 8, 8}, rsvdCnt);
        GatherMask(im, stage, 2, false, 0, {1, repeats, 8, 8}, rsvdCnt);
        PipeBarrier<PIPE_V>();
        ScaleOrNegatePlanes(re, im, negIm, totalComplex, isB, doScaleA, tiling.scaleDown);

        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        const uint64_t dstLo = static_cast<uint64_t>(col0) * tiling.colStride;
        DataCopyExtParams outP{
            static_cast<uint16_t>(bCols), tiling.rowsPad * static_cast<uint32_t>(sizeof(float)), 0U,
            static_cast<uint32_t>(outGapBytes), 0U};
        StoreSplitPlanes(gm, dstLo, dstLo + tiling.blockStride, re, im, negIm, outP, isB);
        if (task + coreNum < totalTasks) {
            cblas3::SyncAfterChunkStore();
        }
    }
}

__aicore__ inline void PadSplitTailZeroAndSync(
    const LocalTensor<float>& re, const LocalTensor<float>& im, const LocalTensor<float>& negIm, uint32_t len,
    uint32_t tailPad, bool isLastChunk, bool isB)
{
    if (isLastChunk && tailPad > 0U) {
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
        for (uint32_t z = 0U; z < tailPad; ++z) {
            re.SetValue(len + z, 0.0F);
            im.SetValue(len + z, 0.0F);
            if (isB) {
                negIm.SetValue(len + z, 0.0F);
            }
        }
        SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
        return;
    }
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
}

__aicore__ inline void SplitABChunked1D(
    const Phase0GmHandles& gm, const CsyrkxSplitABTilingData& tiling, uint32_t coreIdx, uint32_t coreNum,
    const LocalTensor<float>& stage, const LocalTensor<float>& re, const LocalTensor<float>& im,
    const LocalTensor<float>& negIm)
{
    const uint32_t tailPad = tiling.rowsPad - tiling.rows;
    const uint32_t chunkSize =
        (tiling.chunkElems > 0U && tiling.chunkElems <= cblas3::SPLIT_CHUNK) ? tiling.chunkElems : cblas3::SPLIT_CHUNK;
    const uint32_t chunksPerCol = cblas3::CeilDivU(tiling.rows, chunkSize);
    if (chunksPerCol == 0U) {
        return;
    }
    const bool doScaleA = (tiling.scaleDown != 1.0F);
    const uint64_t colChunkTasks = static_cast<uint64_t>(tiling.cols) * chunksPerCol;
    const uint64_t totalTasks = colChunkTasks * 2U;
    for (uint64_t task = coreIdx; task < totalTasks; task += coreNum) {
        const bool isB = (task >= colChunkTasks);
        const uint64_t localTask = isB ? (task - colChunkTasks) : task;
        const uint32_t col = static_cast<uint32_t>(localTask / chunksPerCol);
        const uint32_t ch = static_cast<uint32_t>(localTask % chunksPerCol);
        const uint32_t base = ch * chunkSize;
        const uint32_t len = (base + chunkSize > tiling.rows) ? (tiling.rows - base) : chunkSize;
        const bool isLastChunk = (base + len == tiling.rows);
        const uint32_t writeLen = isLastChunk ? (len + tailPad) : len;
        const uint64_t srcColOffset =
            static_cast<uint64_t>(col) * (isB ? tiling.ldb : tiling.lda) * cblas3::COMPLEX_ELENUM;

        cblas3::LoadChunkDeinterleaved(isB ? gm.bGm : gm.aGm, srcColOffset, base, len, stage, re, im);
        ScaleOrNegatePlanes(re, im, negIm, len, isB, doScaleA, tiling.scaleDown);
        PadSplitTailZeroAndSync(re, im, negIm, len, tailPad, isLastChunk, isB);

        const uint64_t lo = static_cast<uint64_t>(col) * tiling.colStride + base;
        DataCopyExtParams outParams{1U, writeLen * static_cast<uint32_t>(sizeof(float)), 0U, 0U, 0U};
        StoreSplitPlanes(gm, lo, lo + tiling.blockStride, re, im, negIm, outParams, isB);
        if (task + coreNum < totalTasks) {
            cblas3::SyncAfterChunkStore();
        }
    }
}

__aicore__ inline void SplitABBody(
    GM_ADDR a, GM_ADDR b, GM_ADDR pa, GM_ADDR qb, GM_ADDR rb, const CsyrkxSplitABTilingData& tiling, uint32_t coreIdx,
    uint32_t coreNum, const LocalTensor<float>& ub)
{
    if (coreNum == 0U || tiling.cols == 0U || tiling.rows == 0U || tiling.rowsPad == 0U) {
        return;
    }
    Phase0GmHandles gm;
    BindPhase0Gm(gm, a, b, pa, qb, rb);

    constexpr uint32_t stageElems = cblas3::SPLIT_CHUNK * cblas3::COMPLEX_ELENUM;
    constexpr uint32_t bufElems = cblas3::SPLIT_CHUNK + 8U;
    LocalTensor<float> stage = ub[0U];
    LocalTensor<float> re = ub[stageElems];
    LocalTensor<float> im = ub[stageElems + bufElems];
    LocalTensor<float> negIm = ub[stageElems + 2U * bufElems];
    const uint64_t outGapBytes = static_cast<uint64_t>(tiling.colStride - tiling.rowsPad) * sizeof(float);

    if (tiling.rowsPad <= 2048U && tiling.cols >= 2U && outGapBytes <= MAX_2D_SRC_STRIDE) {
        SplitABBatched2D(gm, tiling, coreIdx, coreNum, stage, re, im, negIm, outGapBytes);
        return;
    }
    SplitABChunked1D(gm, tiling, coreIdx, coreNum, stage, re, im, negIm);
}

struct PackTABBufs {
    LocalTensor<float> src;
    LocalTensor<float> qbLoc;
    LocalTensor<float> rbLoc;
    LocalTensor<float> signMask;
    LocalTensor<int32_t> swapIdx;
    LocalTensor<int32_t> initIdx;
    LocalTensor<uint32_t> swapIdxU;
};

__aicore__ inline void ZeroPackTABTailRows(
    const Phase0GmHandles& gm, const CsyrkxPackTABTilingData& tiling, const LocalTensor<float>& qbLoc)
{
    constexpr uint32_t bufN = PACK_T_BUF;
    const uint64_t zeroFloats = static_cast<uint64_t>(tiling.nPad - tiling.n) * tiling.k2Pad;
    const uint64_t rowBaseOff = static_cast<uint64_t>(tiling.n) * tiling.k2Pad;
    Duplicate(qbLoc, 0.0F, bufN);
    PipeBarrier<PIPE_V>();
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    for (uint64_t zOff = 0U; zOff < zeroFloats; zOff += bufN) {
        const uint32_t zLen = (zOff + bufN > zeroFloats) ? static_cast<uint32_t>(zeroFloats - zOff) : bufN;
        DataCopyExtParams zP{1U, zLen * static_cast<uint32_t>(sizeof(float)), 0U, 0U, 0U};
        if (tiling.skipPA == 0U) {
            DataCopyPad(gm.paGm[rowBaseOff + zOff], qbLoc, zP);
        }
        DataCopyPad(gm.qbGm[rowBaseOff + zOff], qbLoc, zP);
        DataCopyPad(gm.rbGm[rowBaseOff + zOff], qbLoc, zP);
    }
    SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
}

__aicore__ inline void BuildPackTABTables(const PackTABBufs& b, float bScale)
{
    constexpr uint32_t bufN = PACK_T_BUF;
    constexpr uint32_t halfN = bufN / 2U;
    cblas3::BuildInterleaveIndex(
        b.initIdx, b.qbLoc.ReinterpretCast<int32_t>(), b.rbLoc.ReinterpretCast<int32_t>(), halfN, halfN);
    LocalTensor<uint32_t> initIdxU = b.initIdx.ReinterpretCast<uint32_t>();

    Duplicate(b.src, bScale, halfN);
    Duplicate(b.src[halfN], -bScale, halfN);
    PipeBarrier<PIPE_V>();
    Gather(b.signMask, b.src, initIdxU, 0U, bufN);
    PipeBarrier<PIPE_V>();

    LocalTensor<int32_t> srcI = b.src.ReinterpretCast<int32_t>();
    CreateVecIndex(srcI[halfN], 0, halfN);
    PipeBarrier<PIPE_V>();
    Muls(srcI[halfN], srcI[halfN], 8, halfN);
    PipeBarrier<PIPE_V>();
    Adds(srcI, srcI[halfN], 4, halfN);
    PipeBarrier<PIPE_V>();
    Gather(b.swapIdx, srcI, initIdxU, 0U, bufN);
    PipeBarrier<PIPE_V>();

    SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
}

__aicore__ inline void StorePackTABChunk(
    const Phase0GmHandles& gm, const PackTABBufs& b, uint64_t dstOff, uint32_t floats, bool isB, bool fromMte2,
    bool scaleA, float aScale, bool scaleB, float bScale)
{
    DataCopyExtParams outP{1U, floats * static_cast<uint32_t>(sizeof(float)), 0U, 0U, 0U};
    if (!isB) {
        if (!fromMte2) {
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        } else if (scaleA) {
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            Muls(b.src, b.src, aScale, floats);
            PipeBarrier<PIPE_V>();
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        } else {
            SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
        }
        DataCopyPad(gm.paGm[dstOff], b.src, outP);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
        return;
    }
    if (fromMte2) {
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    }
    Mul(b.qbLoc, b.src, b.signMask, floats);
    Gather(b.rbLoc, b.src, b.swapIdxU, 0U, floats);
    PipeBarrier<PIPE_V>();
    if (scaleB) {
        Muls(b.rbLoc, b.rbLoc, bScale, floats);
        PipeBarrier<PIPE_V>();
    }
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    DataCopyPad(gm.qbGm[dstOff], b.qbLoc, outP);
    DataCopyPad(gm.rbGm[dstOff], b.rbLoc, outP);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
    SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
}

__aicore__ inline void PackTABTask(
    const Phase0GmHandles& gm, const PackTABBufs& b, const CsyrkxPackTABTilingData& tiling, uint32_t col0,
    uint32_t bCols, bool isB, bool scaleA, float aScale, bool scaleB, float bScale)
{
    constexpr uint32_t bufN = PACK_T_BUF;
    const uint32_t ld = isB ? tiling.ldb : tiling.lda;
    const GlobalTensor<float>& inGm = isB ? gm.bGm : gm.aGm;
    const uint32_t k2Logical = tiling.k * cblas3::COMPLEX_ELENUM;

    if (tiling.k2Pad <= bufN) {
        const uint32_t totalFloats = bCols * tiling.k2Pad;
        const uint64_t dstOff = static_cast<uint64_t>(col0) * tiling.k2Pad;
        if (ld == tiling.k && tiling.k2Pad == k2Logical) {
            DataCopyPadExtParams<float> padParams{false, 0U, 0U, 0.0F};
            DataCopyExtParams inP{1U, totalFloats * static_cast<uint32_t>(sizeof(float)), 0U, 0U, 0U};
            DataCopyPad(b.src, inGm[static_cast<uint64_t>(col0) * ld * cblas3::COMPLEX_ELENUM], inP, padParams);
        } else {
            LoadCols2DToUb(b.src, inGm, col0, bCols, tiling.k, ld, tiling.k2Pad, true);
        }
        StorePackTABChunk(gm, b, dstOff, totalFloats, isB, true, scaleA, aScale, scaleB, bScale);
        return;
    }

    const uint64_t srcColOff = static_cast<uint64_t>(col0) * ld * cblas3::COMPLEX_ELENUM;
    const uint64_t dstColOff = static_cast<uint64_t>(col0) * tiling.k2Pad;
    for (uint32_t fOff = 0U; fOff < tiling.k2Pad; fOff += bufN) {
        const uint32_t writeFloats = (fOff + bufN > tiling.k2Pad) ? (tiling.k2Pad - fOff) : bufN;
        const uint32_t validFloats = (fOff < k2Logical)
            ? ((fOff + writeFloats > k2Logical) ? (k2Logical - fOff) : writeFloats)
            : 0U;
        if (validFloats > 0U) {
            const uint32_t rightPad = writeFloats - validFloats;
            DataCopyPadExtParams<float> padParams{rightPad > 0U, 0U, static_cast<uint8_t>(rightPad), 0.0F};
            DataCopyExtParams inP{1U, validFloats * static_cast<uint32_t>(sizeof(float)), 0U, 0U, 0U};
            DataCopyPad(b.src, inGm[srcColOff + fOff], inP, padParams);
        } else {
            Duplicate(b.src, 0.0F, writeFloats);
            PipeBarrier<PIPE_V>();
            SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        }
        StorePackTABChunk(gm, b, dstColOff + fOff, writeFloats, isB, validFloats > 0U, scaleA, aScale, scaleB, bScale);
    }
}

__aicore__ inline void PackTABBody(
    GM_ADDR a, GM_ADDR b, GM_ADDR pa, GM_ADDR qb, GM_ADDR rb, const CsyrkxPackTABTilingData& tiling, uint32_t coreIdx,
    uint32_t coreNum, const LocalTensor<float>& ub)
{
    if (coreNum == 0U || tiling.n == 0U || tiling.k == 0U || tiling.k2Pad == 0U) {
        return;
    }
    Phase0GmHandles gm;
    BindPhase0Gm(gm, a, b, pa, qb, rb);

    constexpr uint32_t bufN = PACK_T_BUF;
    PackTABBufs bufs;
    bufs.src = ub[0U];
    bufs.qbLoc = ub[bufN];
    bufs.rbLoc = ub[2U * bufN];
    bufs.signMask = ub[3U * bufN];
    bufs.swapIdx = ub[4U * bufN].ReinterpretCast<int32_t>();
    bufs.initIdx = ub[5U * bufN].ReinterpretCast<int32_t>();
    bufs.swapIdxU = bufs.swapIdx.ReinterpretCast<uint32_t>();

    const float aScale = (tiling.skipPA == 0U) ? tiling.scaleDown : 1.0F;
    const float bScale = (tiling.skipPA != 0U) ? tiling.scaleDown : 1.0F;
    const bool scaleA = (aScale != 1.0F);
    const bool scaleB = (bScale != 1.0F);
    bool tablesBuilt = false;

    const uint32_t batchCols = (tiling.k2Pad <= bufN) ? (bufN / tiling.k2Pad) : 1U;
    const uint32_t colBatches = cblas3::CeilDivU(tiling.n, batchCols);
    const uint32_t matrixTasks = colBatches * ((tiling.skipPA == 0U) ? 2U : 1U);
    const uint32_t totalTasks = matrixTasks + ((tiling.nPad > tiling.n) ? 1U : 0U);
    for (uint32_t task = coreIdx; task < totalTasks; task += coreNum) {
        if (task == matrixTasks) {
            ZeroPackTABTailRows(gm, tiling, bufs.qbLoc);
            continue;
        }
        const bool isB = (tiling.skipPA != 0U) || (task >= colBatches);
        if (isB && !tablesBuilt) {
            BuildPackTABTables(bufs, bScale);
            tablesBuilt = true;
        }
        const uint32_t batch = (tiling.skipPA == 0U && isB) ? (task - colBatches) : task;
        const uint32_t col0 = batch * batchCols;
        const uint32_t bCols = (col0 + batchCols > tiling.n) ? (tiling.n - col0) : batchCols;
        PackTABTask(gm, bufs, tiling, col0, bCols, isB, scaleA, aScale, scaleB, bScale);
    }
}

__aicore__ inline void TransposeAndScaleTile5HD(
    uint64_t rawBase, uint64_t reBase, uint64_t imBase, const LocalTensor<float>& re, const LocalTensor<float>& im,
    const LocalTensor<float>& negIm, uint32_t padCols, uint32_t kLen, uint32_t kWrite, uint32_t kBlock,
    uint32_t rawStride, bool isB, bool doScaleA, float scaleDown)
{
    constexpr uint32_t TILE_COLS = 64U;
    const uint8_t rep = static_cast<uint8_t>(kBlock / 4U);
    const uint16_t dstRepStride = (rep == 1U) ? 0U : 32U;
    const uint16_t srcRepStride = (rep == 1U) ? 0U : 1U;
    uint64_t srcList[16];
    uint64_t dstList[16];
    for (uint32_t g = 0U; g < padCols; g += 16U) {
        for (uint32_t c = 0U; c < 16U; ++c) {
            srcList[c] = (g + c < padCols) ? (rawBase + (g + c) * rawStride * sizeof(float)) : rawBase;
        }
        for (uint32_t lane = 0U; lane < 8U; ++lane) {
            const uint32_t r = lane >> 1U;
            const uint64_t planeBase = ((lane & 1U) == 0U) ? reBase : imBase;
            dstList[2U * lane] = planeBase + (r * TILE_COLS + g) * sizeof(float);
            dstList[2U * lane + 1U] = planeBase + (r * TILE_COLS + g + 8U) * sizeof(float);
        }
        TransDataTo5HDParams p5hd(false, false, rep, dstRepStride, srcRepStride);
        TransDataTo5HD<float>(dstList, srcList, p5hd);
    }
    PipeBarrier<PIPE_V>();

    ScaleOrNegatePlanes(re, im, negIm, kLen * TILE_COLS, isB, doScaleA, scaleDown);
    if (kWrite > kLen) {
        const uint32_t extraElems = (kWrite - kLen) * TILE_COLS;
        Duplicate(re[kLen * TILE_COLS], 0.0F, extraElems);
        Duplicate(im[kLen * TILE_COLS], 0.0F, extraElems);
        if (isB) {
            Duplicate(negIm[kLen * TILE_COLS], 0.0F, extraElems);
        }
        PipeBarrier<PIPE_V>();
    }
}

__aicore__ inline void StoreTransPackTile(
    const Phase0GmHandles& gm, const CsyrkxTransPackTABTilingData& tiling, const LocalTensor<float>& re,
    const LocalTensor<float>& im, const LocalTensor<float>& negIm, uint32_t col0, uint32_t padCols, uint32_t k0,
    uint32_t kWrite, bool isB)
{
    constexpr uint32_t TILE_COLS = 64U;
    const uint64_t rowStrideFloats = static_cast<uint64_t>(tiling.nPad) * 2U;
    const uint64_t dstLo = static_cast<uint64_t>(k0) * rowStrideFloats + col0;
    const uint64_t dstGapBytes = (rowStrideFloats - padCols) * sizeof(float);
    const uint32_t srcGapBlocks = (TILE_COLS - padCols) / 8U;

    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    if (kWrite > 1U && dstGapBytes <= MAX_2D_SRC_STRIDE) {
        DataCopyExtParams outP{
            static_cast<uint16_t>(kWrite), padCols * static_cast<uint32_t>(sizeof(float)), srcGapBlocks,
            static_cast<uint32_t>(dstGapBytes), 0U};
        StoreSplitPlanes(gm, dstLo, dstLo + tiling.nPad, re, im, negIm, outP, isB);
        return;
    }
    DataCopyExtParams outP{1U, padCols * static_cast<uint32_t>(sizeof(float)), 0U, 0U, 0U};
    for (uint32_t p = 0U; p < kWrite; ++p) {
        const uint64_t pLo = dstLo + static_cast<uint64_t>(p) * rowStrideFloats;
        StoreSplitPlanes(gm, pLo, pLo + tiling.nPad, re[p * TILE_COLS], im[p * TILE_COLS], negIm[p * TILE_COLS], outP,
                         isB);
    }
}

__aicore__ inline void TransPackOneTask(
    const Phase0GmHandles& gm, const CsyrkxTransPackTABTilingData& tiling, const LocalTensor<float>& raw,
    const LocalTensor<float>& re, const LocalTensor<float>& im, const LocalTensor<float>& negIm, uint64_t rawBase,
    uint64_t reBase, uint64_t imBase, uint32_t tileCols, uint32_t kStrips, uint32_t perMatTasks, bool padLowKTo8,
    uint32_t task)
{
    constexpr uint32_t TILE_K = 64U;
    if (kStrips == 0U) {
        return;
    }
    const bool isB = (task >= perMatTasks);
    const uint32_t localTask = isB ? (task - perMatTasks) : task;
    const uint32_t col0 = (localTask / kStrips) * tileCols;
    const uint32_t k0 = (localTask % kStrips) * TILE_K;
    const uint32_t padCols = ClampTileExtent(col0, tiling.nPad, tileCols);
    const uint32_t validCols = ClampTileExtent(col0, tiling.n, tileCols);
    const uint32_t kLen = ClampTileExtent(k0, tiling.k, TILE_K);
    const uint32_t kWrite = padLowKTo8 ? cblas3::AlignUpU(kLen, 8U) : kLen;
    const uint32_t kBlock = cblas3::AlignUpU(kLen, 4U);
    const uint32_t rawStride = kBlock * cblas3::COMPLEX_ELENUM;

    LoadTransPackRawTile(
        raw, isB ? gm.bGm : gm.aGm, col0, validCols, padCols, k0, kLen, isB ? tiling.ldb : tiling.lda, rawStride);
    TransposeAndScaleTile5HD(
        rawBase, reBase, imBase, re, im, negIm, padCols, kLen, kWrite, kBlock, rawStride, isB, tiling.scaleDown != 1.0F,
        tiling.scaleDown);
    StoreTransPackTile(gm, tiling, re, im, negIm, col0, padCols, k0, kWrite, isB);
}

__aicore__ inline void TransPackTABBody(
    GM_ADDR a, GM_ADDR b, GM_ADDR pa, GM_ADDR qb, GM_ADDR rb, const CsyrkxTransPackTABTilingData& tiling,
    uint32_t coreIdx, uint32_t coreNum, const LocalTensor<float>& ub)
{
    if (coreNum == 0U || tiling.n == 0U || tiling.k == 0U) {
        return;
    }
    Phase0GmHandles gm;
    BindPhase0Gm(gm, a, b, pa, qb, rb);

    constexpr uint32_t TILE_COLS = 64U;
    constexpr uint32_t TILE_K = 64U;
    LocalTensor<float> raw = ub[0U];
    LocalTensor<float> re = ub[8192U];
    LocalTensor<float> im = ub[12288U];
    LocalTensor<float> negIm = ub[16384U];
    const uint64_t rawBase = reinterpret_cast<uint64_t>(raw.GetPhyAddr());
    const uint64_t reBase = reinterpret_cast<uint64_t>(re.GetPhyAddr());
    const uint64_t imBase = reinterpret_cast<uint64_t>(im.GetPhyAddr());

    const uint32_t tileCols = (tiling.nPad <= 2560U && tiling.k <= 64U) ? 32U : TILE_COLS;
    const uint32_t kStrips = cblas3::CeilDivU(tiling.k, TILE_K);
    if (kStrips == 0U) {
        return;
    }
    const uint32_t perMatTasks = cblas3::CeilDivU(tiling.nPad, tileCols) * kStrips;
    const uint32_t totalTasks = perMatTasks * 2U;
    const bool padLowKTo8 = (kStrips == 1U && tiling.k <= 32U);

    for (uint32_t task = coreIdx; task < totalTasks; task += coreNum) {
        TransPackOneTask(
            gm, tiling, raw, re, im, negIm, rawBase, reBase, imBase, tileCols, kStrips, perMatTasks, padLowKTo8, task);
        if (task + coreNum < totalTasks) {
            SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
            SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        }
    }
}

__aicore__ inline void ZeroPackedTailRows(
    GM_ADDR pa, GM_ADDR qb, GM_ADDR rb, uint32_t validKRows, uint32_t totalKRows, uint32_t rowStride,
    uint32_t coreIdx, uint32_t coreNum, const LocalTensor<float>& ub)
{
    if (totalKRows <= validKRows || rowStride == 0U || coreNum == 0U) {
        return;
    }
    const uint32_t extraRows = totalKRows - validKRows;
    constexpr uint32_t zeroChunk = 4096U;
    const uint32_t chunksPerRow = cblas3::CeilDivU(rowStride, zeroChunk);
    if (chunksPerRow == 0U) {
        return;
    }
    SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
    LocalTensor<float> zBuf = ub[0U];
    const uint32_t zLen = (rowStride < zeroChunk) ? rowStride : zeroChunk;
    Duplicate(zBuf, 0.0F, zLen);
    PipeBarrier<PIPE_V>();
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);

    GlobalTensor<float> paGm;
    GlobalTensor<float> qbGm;
    GlobalTensor<float> rbGm;
    paGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(pa));
    qbGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(qb));
    rbGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(rb));

    const uint32_t totalTasks = extraRows * chunksPerRow;
    const uint32_t revIdx = coreNum - 1U - coreIdx;
    for (uint32_t task = revIdx; task < totalTasks; task += coreNum) {
        const uint32_t r = validKRows + (task / chunksPerRow);
        const uint32_t ch = task % chunksPerRow;
        const uint32_t off = ch * zeroChunk;
        const uint32_t len = (off + zeroChunk > rowStride) ? (rowStride - off) : zeroChunk;
        const uint64_t gmOff = static_cast<uint64_t>(r) * rowStride + off;
        DataCopyExtParams outP{1U, len * static_cast<uint32_t>(sizeof(float)), 0U, 0U, 0U};
        DataCopyPad(paGm[gmOff], zBuf, outP);
        DataCopyPad(qbGm[gmOff], zBuf, outP);
        DataCopyPad(rbGm[gmOff], zBuf, outP);
    }
}

__aicore__ inline void FinishMixPhase0AndCombine(
    const LocalTensor<float>& ub, GM_ADDR a, GM_ADDR b, GM_ADDR ringBuf, GM_ADDR c,
    const CBlas3GemmTilingData& gemmTiling, const CsyrkxCombineTilingData& combineTiling, uint32_t k, uint32_t lda,
    uint32_t ldb, uint32_t isTrans, float scaleDown)
{
    CrossCoreSetFlag<0, PIPE_MTE3>(MIX_P0_AIV_BARRIER_FLAG);
    CrossCoreWaitFlag<0>(MIX_P0_AIV_BARRIER_FLAG);
    CrossCoreSetFlag<2, PIPE_MTE3>(MIX_P0_READY_FLAG);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);

    MixExtremeRepairRef repairRef{};
    repairRef.a = a;
    repairRef.b = b;
    repairRef.dd.n = combineTiling.n;
    repairRef.dd.k = k;
    repairRef.dd.lda = lda;
    repairRef.dd.ldb = ldb;
    repairRef.dd.ldc = combineTiling.ldc;
    repairRef.dd.uploMode = combineTiling.uploMode;
    repairRef.dd.isTrans = isTrans;
    repairRef.dd.isBetaZero = combineTiling.isBetaZero;
    repairRef.dd.alphaRe = combineTiling.alphaRe * scaleDown;
    repairRef.dd.alphaIm = combineTiling.alphaIm * scaleDown;
    repairRef.dd.betaRe = combineTiling.betaRe;
    repairRef.dd.betaIm = combineTiling.betaIm;
    repairRef.dd.scaleDown = 1.0F;
    MixCombineAivBody(ub, ringBuf, c, gemmTiling, combineTiling, &repairRef);
}

__aicore__ inline void RunStandaloneCombineLoop(
    const CsyrkxCombineCtx& ctx, const CsyrkxCombineTilingData& tiling, const MixExtremeRepairRef* repairRef,
    CombineIter& it, CombineJob curJob, const DataCopyPadExtParams<float>& padParams)
{
    bool vWaitMte3[2] = {false, false};
    bool vUsedForMte2[2] = {false, false};
    uint32_t slot = 0U;
    IssueCombineLoad(ctx, curJob, 0U, padParams);

    for (bool hasMore = true; hasMore;) {
        const uint32_t cur = slot & 1U;
        const uint32_t nxt = cur ^ 1U;
        const event_t ev = (cur == 0U) ? EVENT_ID0 : EVENT_ID1;
        CombineJob nxtJob{};
        const bool hasNext = NextCombineJob(it, nxtJob);
        if (hasNext) {
            WaitSlotForMte2(nxt, vUsedForMte2);
            IssueCombineLoad(ctx, nxtJob, nxt, padParams);
        }
        if (ctx.applyAlpha || ctx.applyBeta) {
            WaitFlag<HardEvent::MTE2_V>(ev);
        }
        ApplyAlphaAndCombineBeta(
            ctx, tiling, cur, curJob.len, ctx.applyAlpha, vWaitMte3, repairRef, curJob.col, curJob.row0, curJob.len,
            curJob.len);
        SetFlag<HardEvent::V_MTE2>(ev);
        vUsedForMte2[cur] = true;
        SetFlag<HardEvent::V_MTE3>(ev);
        WaitFlag<HardEvent::V_MTE3>(ev);
        DataCopyExtParams cParams{
            1U, curJob.len * cblas3::COMPLEX_ELENUM * static_cast<uint32_t>(sizeof(float)), 0U, 0U, 0U};
        DataCopyPad(ctx.cGm[curJob.cOffset], ctx.cOut[cur], cParams);
        SetFlag<HardEvent::MTE3_V>(ev);
        vWaitMte3[cur] = true;
        hasMore = hasNext;
        curJob = nxtJob;
        ++slot;
    }
    DrainCombineSlots(vWaitMte3, vUsedForMte2);
}
template <uint32_t MODE, typename PackTilingT>
__aicore__ inline void MixFusedEntryBody(
    GM_ADDR a, GM_ADDR b, GM_ADDR pa, GM_ADDR qb, GM_ADDR rb, GM_ADDR ringBuf, GM_ADDR c, const PackTilingT& packTiling,
    const CBlas3GemmTilingData& gemmTiling, const CsyrkxCombineTilingData& combineTiling)
{
    if ASCEND_IS_AIC {
        if constexpr (MODE == 1U) {
            MixGemmAicBody<cblas3::MatmulTransRight, CBLAS3_GEMM_TRANS_RIGHT>(pa, qb, rb, ringBuf, gemmTiling);
        } else {
            MixGemmAicBody<cblas3::MatmulTransLeft, CBLAS3_GEMM_TRANS_LEFT>(pa, qb, rb, ringBuf, gemmTiling);
        }
    }
    if ASCEND_IS_AIV {
        TPipe pipe;
        TBuf<TPosition::VECCALC> ubBuf;
        pipe.InitBuffer(ubBuf, MIX_UB_FLOATS * sizeof(float));
        LocalTensor<float> ub = ubBuf.Get<float>();
        const uint32_t aivIdx = static_cast<uint32_t>(GetBlockIdx());
        const uint32_t aivNum = static_cast<uint32_t>(GetBlockNum()) * 2U;
        if constexpr (MODE == 0U) {
            SplitABBody(a, b, pa, qb, rb, packTiling, aivIdx, aivNum, ub);
            ZeroPackedTailRows(
                pa, qb, rb, packTiling.cols * 2U, gemmTiling.k, packTiling.rowsPad, aivIdx, aivNum, ub);
            FinishMixPhase0AndCombine(
                ub, a, b, ringBuf, c, gemmTiling, combineTiling, packTiling.cols, packTiling.lda, packTiling.ldb, 0U,
                packTiling.scaleDown);
        } else if constexpr (MODE == 1U) {
            PackTABBody(a, b, pa, qb, rb, packTiling, aivIdx, aivNum, ub);
            FinishMixPhase0AndCombine(
                ub, a, b, ringBuf, c, gemmTiling, combineTiling, packTiling.k, packTiling.lda, packTiling.ldb, 1U,
                packTiling.scaleDown);
        } else {
            TransPackTABBody(a, b, pa, qb, rb, packTiling, aivIdx, aivNum, ub);
            const uint32_t writtenKRows =
                (packTiling.k <= 32U) ? (cblas3::AlignUpU(packTiling.k, 8U) * 2U) : (packTiling.k * 2U);
            ZeroPackedTailRows(pa, qb, rb, writtenKRows, gemmTiling.k, packTiling.nPad, aivIdx, aivNum, ub);
            FinishMixPhase0AndCombine(
                ub, a, b, ringBuf, c, gemmTiling, combineTiling, packTiling.k, packTiling.lda, packTiling.ldb, 1U,
                packTiling.scaleDown);
        }
    }
}
} // namespace

// ============================================================================
//  Kernel Entries & Host Launch Wrappers (Phase 0 / 1 / 2 / Fused MIX)
// ============================================================================
extern "C" __global__ __aicore__ void csyrkx_split_ab_kernel(
    GM_ADDR a, GM_ADDR b, GM_ADDR pa, GM_ADDR qb, GM_ADDR rb, CsyrkxSplitABTilingData tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    TBuf<TPosition::VECCALC> ubBuf;
    pipe.InitBuffer(ubBuf, (cblas3::SPLIT_CHUNK * 5U + 24U) * sizeof(float));
    SplitABBody(
        a, b, pa, qb, rb, tiling, static_cast<uint32_t>(GetBlockIdx()), static_cast<uint32_t>(GetBlockNum()),
        ubBuf.Get<float>());
}

extern "C" __global__ __aicore__ void csyrkx_pack_ab_t_kernel(
    GM_ADDR a, GM_ADDR b, GM_ADDR pa, GM_ADDR qb, GM_ADDR rb, CsyrkxPackTABTilingData tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    TBuf<TPosition::VECCALC> ubBuf;
    pipe.InitBuffer(ubBuf, 6U * PACK_T_BUF * sizeof(float));
    PackTABBody(
        a, b, pa, qb, rb, tiling, static_cast<uint32_t>(GetBlockIdx()), static_cast<uint32_t>(GetBlockNum()),
        ubBuf.Get<float>());
}

extern "C" __global__ __aicore__ __schedmode__(1) void csyrkx_mix_fused_n_kernel(
    GM_ADDR a, GM_ADDR b, GM_ADDR pa, GM_ADDR qb, GM_ADDR rb, GM_ADDR ringBuf, GM_ADDR c,
    CsyrkxSplitABTilingData splitTiling, CBlas3GemmTilingData gemmTiling, CsyrkxCombineTilingData combineTiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    MixFusedEntryBody<0U>(a, b, pa, qb, rb, ringBuf, c, splitTiling, gemmTiling, combineTiling);
}

extern "C" __global__ __aicore__ __schedmode__(1) void csyrkx_mix_fused_t_kernel(
    GM_ADDR a, GM_ADDR b, GM_ADDR pa, GM_ADDR qb, GM_ADDR rb, GM_ADDR ringBuf, GM_ADDR c,
    CsyrkxPackTABTilingData packTiling, CBlas3GemmTilingData gemmTiling, CsyrkxCombineTilingData combineTiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    MixFusedEntryBody<1U>(a, b, pa, qb, rb, ringBuf, c, packTiling, gemmTiling, combineTiling);
}

extern "C" __global__ __aicore__ __schedmode__(1) void csyrkx_mix_fused_t_trans_kernel(
    GM_ADDR a, GM_ADDR b, GM_ADDR pa, GM_ADDR qb, GM_ADDR rb, GM_ADDR ringBuf, GM_ADDR c,
    CsyrkxTransPackTABTilingData packTiling, CBlas3GemmTilingData gemmTiling, CsyrkxCombineTilingData combineTiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    MixFusedEntryBody<2U>(a, b, pa, qb, rb, ringBuf, c, packTiling, gemmTiling, combineTiling);
}

extern "C" __global__ __aicore__ void csyrkx_gemm_pair_tl_128(
    GM_ADDR pa, GM_ADDR qb, GM_ADDR rb, GM_ADDR outR, GM_ADDR outI, CBlas3GemmTilingData tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    GemmPairBody<cblas3::MatmulTransLeft, CBLAS3_GEMM_TRANS_LEFT, CBLAS3_TILE_M, CBLAS3_TILE_N>(
        pa, qb, rb, outR, outI, tiling);
}

extern "C" __global__ __aicore__ void csyrkx_gemm_pair_tr_128(
    GM_ADDR pa, GM_ADDR qb, GM_ADDR rb, GM_ADDR outR, GM_ADDR outI, CBlas3GemmTilingData tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    GemmPairBody<cblas3::MatmulTransRight, CBLAS3_GEMM_TRANS_RIGHT, CBLAS3_TILE_M, CBLAS3_TILE_N>(
        pa, qb, rb, outR, outI, tiling);
}

extern "C" __global__ __aicore__ void csyrkx_gemm_pair_tl_64(
    GM_ADDR pa, GM_ADDR qb, GM_ADDR rb, GM_ADDR outR, GM_ADDR outI, CBlas3GemmTilingData tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    GemmPairBody<MatmulSmallTL, CBLAS3_GEMM_TRANS_LEFT, CSYRKX_SMALL_CUBE_TILE, CSYRKX_SMALL_CUBE_TILE>(
        pa, qb, rb, outR, outI, tiling);
}

extern "C" __global__ __aicore__ void csyrkx_gemm_pair_tr_64(
    GM_ADDR pa, GM_ADDR qb, GM_ADDR rb, GM_ADDR outR, GM_ADDR outI, CBlas3GemmTilingData tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    GemmPairBody<MatmulSmallTR, CBLAS3_GEMM_TRANS_RIGHT, CSYRKX_SMALL_CUBE_TILE, CSYRKX_SMALL_CUBE_TILE>(
        pa, qb, rb, outR, outI, tiling);
}

extern "C" __global__ __aicore__ void csyrkx_combine_kernel(
    GM_ADDR pr, GM_ADDR pi, GM_ADDR c, GM_ADDR a, GM_ADDR b, CsyrkxCombineTilingData tiling,
    CsyrkxDirectTilingData repairTiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const uint32_t coreNum = static_cast<uint32_t>(GetBlockNum());
    if (coreNum == 0U || tiling.n == 0U) {
        return;
    }
    const uint32_t coreIdx = static_cast<uint32_t>(GetBlockIdx());
    const bool isUpper = (tiling.uploMode == CBLAS3_UPLO_UPPER);

    TPipe pipe;
    TBuf<TPosition::VECCALC> ubBuf;
    pipe.InitBuffer(ubBuf, MIX_UB_FLOATS * sizeof(float));
    CsyrkxCombineCtx ctx;
    InitCombineCtxFromSlab(ubBuf.Get<float>(), ctx, pr, pi, c, tiling, false);

    MixExtremeRepairRef repairRef{a, b, repairTiling};
    DataCopyPadExtParams<float> padParams{false, 0U, 0U, 0.0F};
    CombineIter it{0U, 0U, tiling.n, coreIdx, coreNum, tiling.ldc, tiling.tempLdc, isUpper};
    CombineJob curJob{};
    if (!NextCombineJob(it, curJob)) {
        return;
    }
    RunStandaloneCombineLoop(ctx, tiling, &repairRef, it, curJob, padParams);
}

void csyrkx_split_ab_kernel_do(
    uint32_t blockDim, void* stream, GM_ADDR a, GM_ADDR b, GM_ADDR pa, GM_ADDR qb, GM_ADDR rb,
    CsyrkxSplitABTilingData tiling)
{
    csyrkx_split_ab_kernel<<<blockDim, nullptr, stream>>>(a, b, pa, qb, rb, tiling);
}

void csyrkx_pack_ab_t_kernel_do(
    uint32_t blockDim, void* stream, GM_ADDR a, GM_ADDR b, GM_ADDR pa, GM_ADDR qb, GM_ADDR rb,
    CsyrkxPackTABTilingData tiling)
{
    csyrkx_pack_ab_t_kernel<<<blockDim, nullptr, stream>>>(a, b, pa, qb, rb, tiling);
}

void csyrkx_mix_fused_n_kernel_do(
    uint32_t blockDim, void* stream, GM_ADDR a, GM_ADDR b, GM_ADDR pa, GM_ADDR qb, GM_ADDR rb, GM_ADDR ringBuf,
    GM_ADDR c, CsyrkxSplitABTilingData splitTiling, CBlas3GemmTilingData gemmTiling,
    CsyrkxCombineTilingData combineTiling)
{
    csyrkx_mix_fused_n_kernel<<<blockDim, nullptr, stream>>>(
        a, b, pa, qb, rb, ringBuf, c, splitTiling, gemmTiling, combineTiling);
}

void csyrkx_mix_fused_t_kernel_do(
    uint32_t blockDim, void* stream, GM_ADDR a, GM_ADDR b, GM_ADDR pa, GM_ADDR qb, GM_ADDR rb, GM_ADDR ringBuf,
    GM_ADDR c, CsyrkxPackTABTilingData packTiling, CBlas3GemmTilingData gemmTiling,
    CsyrkxCombineTilingData combineTiling)
{
    csyrkx_mix_fused_t_kernel<<<blockDim, nullptr, stream>>>(
        a, b, pa, qb, rb, ringBuf, c, packTiling, gemmTiling, combineTiling);
}

void csyrkx_mix_fused_t_trans_kernel_do(
    uint32_t blockDim, void* stream, GM_ADDR a, GM_ADDR b, GM_ADDR pa, GM_ADDR qb, GM_ADDR rb, GM_ADDR ringBuf,
    GM_ADDR c, CsyrkxTransPackTABTilingData packTiling, CBlas3GemmTilingData gemmTiling,
    CsyrkxCombineTilingData combineTiling)
{
    csyrkx_mix_fused_t_trans_kernel<<<blockDim, nullptr, stream>>>(
        a, b, pa, qb, rb, ringBuf, c, packTiling, gemmTiling, combineTiling);
}

void csyrkx_gemm_pair_kernel_do(
    uint32_t blockDim, void* stream, GM_ADDR pa, GM_ADDR qb, GM_ADDR rb, GM_ADDR outR, GM_ADDR outI,
    CBlas3GemmTilingData tiling, bool useSmallTile)
{
    if (useSmallTile) {
        if (tiling.transMode == CBLAS3_GEMM_TRANS_RIGHT) {
            csyrkx_gemm_pair_tr_64<<<blockDim, nullptr, stream>>>(pa, qb, rb, outR, outI, tiling);
        } else {
            csyrkx_gemm_pair_tl_64<<<blockDim, nullptr, stream>>>(pa, qb, rb, outR, outI, tiling);
        }
        return;
    }
    if (tiling.transMode == CBLAS3_GEMM_TRANS_RIGHT) {
        csyrkx_gemm_pair_tr_128<<<blockDim, nullptr, stream>>>(pa, qb, rb, outR, outI, tiling);
    } else {
        csyrkx_gemm_pair_tl_128<<<blockDim, nullptr, stream>>>(pa, qb, rb, outR, outI, tiling);
    }
}

void csyrkx_combine_kernel_do(
    uint32_t blockDim, void* stream, GM_ADDR pr, GM_ADDR pi, GM_ADDR c, GM_ADDR a, GM_ADDR b,
    CsyrkxCombineTilingData tiling, CsyrkxDirectTilingData repairTiling)
{
    csyrkx_combine_kernel<<<blockDim, nullptr, stream>>>(pr, pi, c, a, b, tiling, repairTiling);
}

uint32_t csyrkx_gemm_single_k() { return cblas3::SINGLE_K; }
