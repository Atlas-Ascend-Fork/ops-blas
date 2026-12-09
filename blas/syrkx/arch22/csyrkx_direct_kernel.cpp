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
 * \file csyrkx_direct_kernel.cpp
 * \brief Direct interleaved-complex single-GEMM L2-ring MIX kernels (Fixpipe and Wide) for arch22.
 */

#include "csyrkx_direct_pack_t.h"

using namespace AscendC;
using namespace csyrkx_arch22;

namespace {
constexpr uint16_t DF_DATA_FLAG_BASE = 4U;       // flags 4, 5, 6, 7 (AIC -> AIV, 4-slot L2 ring)
constexpr uint16_t DF_ACK_FLAG_BASE = 8U;        // flags 8, 9, 10, 11 (AIV -> AIC, 4-slot L2 ring)
constexpr uint16_t DF_P0_AIV_BARRIER_FLAG = 12U; // mode 0: all-AIV Phase 0 barrier
constexpr uint16_t DF_P0_READY_FLAG = 13U;       // mode 2: AIV -> AIC Phase 0 ready

enum class DirectPackKind : uint8_t {
    OP_N = 0U,
    OP_T_FAST = 1U,
    OP_T_5HD = 2U
};

struct DirectTileGeom {
    uint32_t colBase;
    uint32_t mValid;
    uint32_t rowBase;
    uint32_t nValid;
    uint32_t diagRowOff;
    bool isDiag;
};

struct DirectAicBuffers {
    LocalTensor<float> b1[2];
    LocalTensor<float> a1[2];
    LocalTensor<float> a2[2];
    LocalTensor<float> b2[2];
    LocalTensor<float> c1[2];
};

struct DirectAicGm {
    GlobalTensor<float> aPackGm;
    GlobalTensor<float> bPackGm;
    __gm__ float* ringBase;
};

struct DirectCombineTransfer {
    uint32_t cBegin;
    uint32_t cCnt;
    uint32_t tileStride;
    uint32_t colBytes;
    uint32_t usedBlocks;
    uint32_t ubGapBlocks;
    uint64_t cGmGapBytes;
    uint64_t cOffBase;
    bool can2DC;
    bool canAlignedDC;
};

__aicore__ inline uint32_t CountDirectFixpipeTiles(
    uint32_t mBlocks, uint32_t nHalfBlocks, uint32_t n, bool isUpper)
{
    uint32_t total = nHalfBlocks;
    if (isUpper) {
        for (uint32_t mb = 0U; mb < mBlocks; ++mb) {
            total += 2U * mb + ((mb * CBLAS3_TILE_M + 64U < n) ? 1U : 0U);
        }
        return total;
    }
    for (uint32_t mb = 0U; mb < mBlocks; ++mb) {
        if (2U * mb + 1U < nHalfBlocks) {
            total += nHalfBlocks - (2U * mb + 1U);
        }
    }
    return total;
}

__aicore__ inline DirectTileGeom ResolveDirectFixpipeOffUpper(uint32_t rem, uint32_t mBlocks, uint32_t n)
{
    DirectTileGeom r{};
    for (uint32_t mb = 0U; mb < mBlocks; ++mb) {
        const uint32_t fullCnt = 2U * mb;
        const uint32_t hasHalf = (mb * CBLAS3_TILE_M + 64U < n) ? 1U : 0U;
        const uint32_t cnt = fullCnt + hasHalf;
        if (rem < cnt) {
            const bool isFull = (rem < fullCnt);
            r.colBase = isFull ? (mb * CBLAS3_TILE_M) : (mb * CBLAS3_TILE_M + 64U);
            const uint32_t span = isFull ? CBLAS3_TILE_M : 64U;
            r.mValid = (r.colBase + span > n) ? (n - r.colBase) : span;
            r.rowBase = isFull ? (rem * 64U) : (mb * CBLAS3_TILE_M);
            r.nValid = 64U;
            return r;
        }
        rem -= cnt;
    }
    return r;
}

__aicore__ inline DirectTileGeom ResolveDirectFixpipeOffLower(
    uint32_t rem, uint32_t mBlocks, uint32_t nHalfBlocks, uint32_t n)
{
    DirectTileGeom r{};
    for (uint32_t mb = 0U; mb < mBlocks; ++mb) {
        if (2U * mb + 1U >= nHalfBlocks) {
            continue;
        }
        const uint32_t cnt = nHalfBlocks - (2U * mb + 1U);
        if (rem < cnt) {
            r.colBase = mb * CBLAS3_TILE_M;
            r.mValid = (rem == 0U) ? 64U : CBLAS3_TILE_M;
            r.rowBase = (2U * mb + 1U + rem) * 64U;
            r.nValid = (r.rowBase + 64U > n) ? (n - r.rowBase) : 64U;
            return r;
        }
        rem -= cnt;
    }
    return r;
}

__aicore__ inline DirectTileGeom ResolveDirectFixpipeTile(
    uint32_t tileIdx, uint32_t mBlocks, uint32_t nHalfBlocks, uint32_t n, bool isUpper)
{
    if (tileIdx < nHalfBlocks) {
        DirectTileGeom r{};
        r.colBase = tileIdx * 64U;
        r.rowBase = tileIdx * 64U;
        r.mValid = (r.colBase + 64U > n) ? (n - r.colBase) : 64U;
        r.nValid = r.mValid;
        r.isDiag = true;
        return r;
    }
    const uint32_t rem = tileIdx - nHalfBlocks;
    return isUpper ? ResolveDirectFixpipeOffUpper(rem, mBlocks, n)
                   : ResolveDirectFixpipeOffLower(rem, mBlocks, nHalfBlocks, n);
}

__aicore__ inline uint32_t CountDirectWideOffTiles(uint32_t mBlocks32, uint32_t nWideBlocks, bool isUpper)
{
    uint32_t off = 0U;
    if (isUpper) {
        for (uint32_t mb = 0U; mb < mBlocks32; ++mb) {
            off += mb >> 3U;
        }
        return off;
    }
    for (uint32_t mb = 0U; mb < mBlocks32; ++mb) {
        const uint32_t q = mb >> 3U;
        if (q + 1U < nWideBlocks) {
            off += nWideBlocks - (q + 1U);
        }
    }
    return off;
}

__aicore__ inline uint32_t DiagMbByOrder(uint32_t dIdx, uint32_t mBlocks32, bool isUpper)
{
    uint32_t rem = dIdx;
    for (uint32_t r = 0U; r < 8U; ++r) {
        const uint32_t sub8 = isUpper ? r : (7U - r);
        if (sub8 >= mBlocks32) {
            continue;
        }
        const uint32_t cnt = (mBlocks32 - 1U - sub8) / 8U + 1U;
        if (rem < cnt) {
            return rem * 8U + sub8;
        }
        rem -= cnt;
    }
    return 0U;
}

__aicore__ inline DirectTileGeom MakeDirectWideDiagTile(uint32_t mb, uint32_t n, bool isUpper)
{
    DirectTileGeom r{};
    const uint32_t q = mb >> 3U;
    const uint32_t sub8 = mb & 7U;
    r.colBase = mb * 32U;
    r.mValid = (r.colBase + 32U > n) ? (n - r.colBase) : 32U;
    r.isDiag = true;
    if (isUpper) {
        r.rowBase = q * 256U;
        r.diagRowOff = sub8 * 32U;
        const uint32_t maxRows = (sub8 + 1U) * 32U;
        r.nValid = (r.rowBase + maxRows > n) ? (n - r.rowBase) : maxRows;
    } else {
        r.diagRowOff = 0U;
        r.rowBase = mb * 32U;
        const uint32_t maxRows = (8U - sub8) * 32U;
        r.nValid = (r.rowBase + maxRows > n) ? (n - r.rowBase) : maxRows;
    }
    return r;
}

__aicore__ inline DirectTileGeom ResolveDirectWideOffTile(
    uint32_t rem, uint32_t mBlocks32, uint32_t nWideBlocks, uint32_t n, bool isUpper)
{
    DirectTileGeom r{};
    const uint32_t mbStart = isUpper ? 8U : 0U;
    for (uint32_t mb = mbStart; mb < mBlocks32; ++mb) {
        const uint32_t q = mb >> 3U;
        if (!isUpper && (q + 1U >= nWideBlocks)) {
            continue;
        }
        const uint32_t cnt = isUpper ? q : (nWideBlocks - (q + 1U));
        if (rem < cnt) {
            r.colBase = mb * 32U;
            r.mValid = (r.colBase + 32U > n) ? (n - r.colBase) : 32U;
            r.rowBase = (isUpper ? rem : (q + 1U + rem)) * 256U;
            r.nValid = isUpper ? 256U : ((r.rowBase + 256U > n) ? (n - r.rowBase) : 256U);
            return r;
        }
        rem -= cnt;
    }
    return r;
}

__aicore__ inline DirectTileGeom ResolveDirectWideTile(
    uint32_t tileIdx, uint32_t mBlocks32, uint32_t nWideBlocks, uint32_t offTiles, uint32_t numUnits,
    uint32_t n, bool isUpper)
{
    if (numUnits == 0U) {
        return DirectTileGeom{};
    }
    const uint32_t headDiag = (mBlocks32 < numUnits) ? mBlocks32 : numUnits;
    if (tileIdx < headDiag) {
        return MakeDirectWideDiagTile(DiagMbByOrder(tileIdx, mBlocks32, isUpper), n, isUpper);
    }
    if (tileIdx >= headDiag + offTiles) {
        const uint32_t tailPos = tileIdx - headDiag - offTiles;
        const uint32_t tailCnt = mBlocks32 - headDiag;
        const uint32_t dIdx = headDiag + (tailCnt - 1U - tailPos);
        return MakeDirectWideDiagTile(DiagMbByOrder(dIdx, mBlocks32, isUpper), n, isUpper);
    }
    return ResolveDirectWideOffTile(tileIdx - headDiag, mBlocks32, nWideBlocks, n, isUpper);
}

__aicore__ inline uint32_t DirectWideTileStride(uint32_t nValid)
{
    if (nValid <= 64U) {
        return 128U;
    }
    if (nValid <= 128U) {
        return 256U;
    }
    return 512U;
}

__aicore__ inline void InitDirectAicGmAndSync(
    DirectAicGm& gm, GM_ADDR aPacked, GM_ADDR bPacked, GM_ADDR ringBuf,
    const CsyrkxDirectFixpipeTilingData& t)
{
    gm.aPackGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(aPacked), static_cast<uint64_t>(t.kSlice) * t.n2Pad);
    gm.bPackGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(bPacked), static_cast<uint64_t>(t.kSlice) * t.nPad);
    gm.aPackGm.SetL2CacheHint(CacheMode::CACHE_MODE_PERSISTENT);
    gm.bPackGm.SetL2CacheHint(CacheMode::CACHE_MODE_PERSISTENT);
    gm.ringBase = reinterpret_cast<__gm__ float*>(ringBuf);

    AscendC::InitSocState();
    SetHF32Mode(false);
    SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
    SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
    SetFlag<HardEvent::M_MTE1>(EVENT_ID0);
    SetFlag<HardEvent::M_MTE1>(EVENT_ID1);
    SetFlag<HardEvent::FIX_M>(EVENT_ID0);
    SetFlag<HardEvent::FIX_M>(EVENT_ID1);
    CrossCoreWaitFlag<2>(DF_P0_READY_FLAG);
}

__aicore__ inline void InitDirectAicBuffers(
    DirectAicBuffers& buf, uint32_t b1Elems, uint32_t a1Elems, uint32_t l0cElems)
{
    const uint64_t b1Bytes = static_cast<uint64_t>(b1Elems) * sizeof(float);
    const uint64_t a1Bytes = static_cast<uint64_t>(a1Elems) * sizeof(float);
    const uint64_t l0cBytes = static_cast<uint64_t>(l0cElems) * sizeof(float);
    buf.b1[0] = LocalTensor<float>(TPosition::A1, 0ULL, b1Elems);
    buf.b1[1] = LocalTensor<float>(TPosition::A1, b1Bytes, b1Elems);
    buf.a1[0] = LocalTensor<float>(TPosition::B1, 2ULL * b1Bytes, a1Elems);
    buf.a1[1] = LocalTensor<float>(TPosition::B1, 2ULL * b1Bytes + a1Bytes, a1Elems);
    buf.a2[0] = LocalTensor<float>(TPosition::A2, 0ULL, b1Elems);
    buf.a2[1] = LocalTensor<float>(TPosition::A2, b1Bytes, b1Elems);
    buf.b2[0] = LocalTensor<float>(TPosition::B2, 0ULL, a1Elems);
    buf.b2[1] = LocalTensor<float>(TPosition::B2, a1Bytes, a1Elems);
    buf.c1[0] = LocalTensor<float>(TPosition::CO1, 0ULL, l0cElems);
    buf.c1[1] = LocalTensor<float>(TPosition::CO1, l0cBytes, l0cElems);
}

__aicore__ inline void IssueDirectInterleavedLoadL1(
    uint32_t slot, const DirectTileGeom& tile, uint32_t kSlice, uint32_t nPad, uint32_t n2Pad,
    const DirectAicBuffers& buf, const DirectAicGm& gm)
{
    const event_t ev = (slot == 0U) ? EVENT_ID0 : EVENT_ID1;
    const uint32_t mAligned = cblas3::AlignUpU(tile.mValid, 16U);
    const uint32_t nAligned = cblas3::AlignUpU(tile.nValid * cblas3::COMPLEX_ELENUM, 16U);
    WaitFlag<HardEvent::MTE1_MTE2>(ev);
    Nd2NzParams bPackCopy{};
    bPackCopy.ndNum = 1U;
    bPackCopy.nValue = static_cast<uint16_t>(kSlice);
    bPackCopy.dValue = static_cast<uint16_t>(mAligned);
    bPackCopy.srcNdMatrixStride = 0U;
    bPackCopy.srcDValue = static_cast<uint16_t>(nPad);
    bPackCopy.dstNzC0Stride = static_cast<uint16_t>(kSlice);
    bPackCopy.dstNzNStride = 1U;
    bPackCopy.dstNzMatrixStride = 0U;

    Nd2NzParams aPackCopy = bPackCopy;
    aPackCopy.dValue = static_cast<uint16_t>(nAligned);
    aPackCopy.srcDValue = static_cast<uint16_t>(n2Pad);

    DataCopy(buf.b1[slot], gm.bPackGm[tile.colBase], bPackCopy);
    DataCopy(buf.a1[slot], gm.aPackGm[tile.rowBase * cblas3::COMPLEX_ELENUM], aPackCopy);
    SetFlag<HardEvent::MTE2_MTE1>(ev);
}

__aicore__ inline void ExecuteDirectInterleavedMmad(
    uint32_t pipeSlot, uint32_t mAligned, uint32_t nAligned, uint32_t kSlice, const DirectAicBuffers& buf)
{
    const event_t evCur = (pipeSlot == 0U) ? EVENT_ID0 : EVENT_ID1;
    LoadData3DParamsV2<float> aLoad{};
    aLoad.l1H = 1U;
    aLoad.l1W = static_cast<uint16_t>(kSlice);
    aLoad.channelSize = static_cast<uint16_t>(mAligned);
    aLoad.kExtension = static_cast<uint16_t>(mAligned);
    aLoad.mExtension = static_cast<uint16_t>(kSlice);
    cube_load::InitUnitFilter(aLoad);
    aLoad.enTranspose = true;
    aLoad.fMatrixCtrl = false;

    LoadData3DParamsV2<float> bLoad = aLoad;
    bLoad.channelSize = static_cast<uint16_t>(nAligned);
    bLoad.kExtension = static_cast<uint16_t>(nAligned);

    MmadParams mmadP{};
    mmadP.m = static_cast<uint16_t>(mAligned);
    mmadP.n = static_cast<uint16_t>(nAligned);
    mmadP.k = static_cast<uint16_t>(kSlice);
    mmadP.cmatrixInitVal = true;
    mmadP.cmatrixSource = false;
    mmadP.kDirectionAlign = false;

    WaitFlag<HardEvent::MTE2_MTE1>(evCur);
    WaitFlag<HardEvent::M_MTE1>(evCur);
    LoadData(buf.b2[pipeSlot], buf.a1[pipeSlot], bLoad);
    LoadData(buf.a2[pipeSlot], buf.b1[pipeSlot], aLoad);
    SetFlag<HardEvent::MTE1_MTE2>(evCur);
    SetFlag<HardEvent::MTE1_M>(evCur);

    WaitFlag<HardEvent::MTE1_M>(evCur);
    WaitFlag<HardEvent::FIX_M>(evCur);
    Mmad(buf.c1[pipeSlot], buf.a2[pipeSlot], buf.b2[pipeSlot], mmadP);
    if ((mAligned / 16U) * (nAligned / 16U) < 10U) {
        PipeBarrier<PIPE_M>();
    }
    SetFlag<HardEvent::M_MTE1>(evCur);
    SetFlag<HardEvent::M_FIX>(evCur);
}

__aicore__ inline void StoreDirectInterleavedFixpipe(
    uint32_t unit, uint32_t localIter, uint32_t pipeSlot, const DirectTileGeom& tile, uint32_t mAligned,
    uint32_t dstStride, const DirectAicBuffers& buf, const DirectAicGm& gm)
{
    const event_t evCur = (pipeSlot == 0U) ? EVENT_ID0 : EVENT_ID1;
    const uint16_t ringSlot = static_cast<uint16_t>(localIter & 3U);
    if (localIter >= CSYRKX_DF_RING_SLOTS) {
        CrossCoreWaitFlag<2>(static_cast<uint16_t>(DF_ACK_FLAG_BASE + ringSlot));
    }

    const uint64_t slotBase =
        static_cast<uint64_t>(unit * CSYRKX_DF_RING_SLOTS + ringSlot) * CSYRKX_MIX_TILE_FLOATS;
    GlobalTensor<float> slotGm;
    slotGm.SetGlobalBuffer(gm.ringBase + slotBase, CSYRKX_MIX_TILE_FLOATS);
    slotGm.SetL2CacheHint(CacheMode::CACHE_MODE_PERSISTENT);

    FixpipeParamsV220 store{};
    store.nSize = static_cast<uint16_t>(tile.nValid * cblas3::COMPLEX_ELENUM);
    store.mSize = static_cast<uint16_t>(tile.mValid);
    store.srcStride = static_cast<uint16_t>(mAligned);
    store.dstStride = static_cast<uint16_t>(dstStride);
    store.ndNum = 1U;
    store.srcNdStride = 0U;
    store.dstNdStride = 0U;

    WaitFlag<HardEvent::M_FIX>(evCur);
    Fixpipe(slotGm, buf.c1[pipeSlot], store);
    SetFlag<HardEvent::FIX_M>(evCur);
    CrossCoreSetFlag<2, PIPE_FIX>(static_cast<uint16_t>(DF_DATA_FLAG_BASE + ringSlot));
}

__aicore__ inline void DrainDirectInterleavedAic(uint32_t localIter)
{
    WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
    WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
    WaitFlag<HardEvent::M_MTE1>(EVENT_ID1);
    WaitFlag<HardEvent::FIX_M>(EVENT_ID0);
    WaitFlag<HardEvent::FIX_M>(EVENT_ID1);

    const uint32_t drainCnt = (localIter < CSYRKX_DF_RING_SLOTS) ? localIter : CSYRKX_DF_RING_SLOTS;
    for (uint32_t d = 0U; d < drainCnt; ++d) {
        const uint16_t ringSlot = static_cast<uint16_t>((localIter - 1U - d) & 3U);
        CrossCoreWaitFlag<2>(static_cast<uint16_t>(DF_ACK_FLAG_BASE + ringSlot));
    }
}

template <bool IS_WIDE>
__aicore__ inline DirectTileGeom ResolveDirectInterleavedTile(
    uint32_t idx, uint32_t mBlocks, uint32_t nBlocks, uint32_t offTiles, uint32_t numUnits,
    uint32_t n, bool isUpper)
{
    if constexpr (IS_WIDE) {
        return ResolveDirectWideTile(idx, mBlocks, nBlocks, offTiles, numUnits, n, isUpper);
    }
    return ResolveDirectFixpipeTile(idx, mBlocks, nBlocks, n, isUpper);
}

template <bool IS_WIDE>
__aicore__ inline void DirectInterleavedAicBody(
    GM_ADDR aPacked, GM_ADDR bPacked, GM_ADDR ringBuf, const CsyrkxDirectFixpipeTilingData& t)
{
    const uint32_t unit = static_cast<uint32_t>(GetBlockIdx());
    const uint32_t numUnits = static_cast<uint32_t>(GetBlockNum());
    if (numUnits == 0U || t.n == 0U) {
        return;
    }

    const bool isUpper = (t.uploMode == CBLAS3_UPLO_UPPER);
    const uint32_t mBlocks = IS_WIDE ? cblas3::CeilDivU(t.n, 32U) : cblas3::CeilDivU(t.n, CBLAS3_TILE_M);
    const uint32_t nBlocks = IS_WIDE ? cblas3::CeilDivU(t.n, 256U) : cblas3::CeilDivU(t.n, 64U);
    const uint32_t offTiles = IS_WIDE ? CountDirectWideOffTiles(mBlocks, nBlocks, isUpper) : 0U;
    const uint32_t totalTiles =
        IS_WIDE ? (mBlocks + offTiles) : CountDirectFixpipeTiles(mBlocks, nBlocks, t.n, isUpper);

    DirectAicGm gm;
    InitDirectAicGmAndSync(gm, aPacked, bPacked, ringBuf, t);
    DirectAicBuffers buf;
    InitDirectAicBuffers(
        buf, IS_WIDE ? (32U * 16U) : (CBLAS3_TILE_M * 64U),
        IS_WIDE ? (512U * 16U) : (CBLAS3_TILE_M * 64U),
        IS_WIDE ? (32U * 512U) : (CBLAS3_TILE_M * CBLAS3_TILE_N));

    DirectTileGeom curTile{};
    if (unit < totalTiles) {
        curTile = ResolveDirectInterleavedTile<IS_WIDE>(unit, mBlocks, nBlocks, offTiles, numUnits, t.n, isUpper);
        IssueDirectInterleavedLoadL1(0U, curTile, t.kSlice, t.nPad, t.n2Pad, buf, gm);
    }

    uint32_t localIter = 0U;
    for (uint32_t tileIdx = unit; tileIdx < totalTiles; tileIdx += numUnits) {
        const uint32_t pipeSlot = localIter & 1U;
        DirectTileGeom nxtTile{};
        if (tileIdx + numUnits < totalTiles) {
            nxtTile = ResolveDirectInterleavedTile<IS_WIDE>(
                tileIdx + numUnits, mBlocks, nBlocks, offTiles, numUnits, t.n, isUpper);
            IssueDirectInterleavedLoadL1(pipeSlot ^ 1U, nxtTile, t.kSlice, t.nPad, t.n2Pad, buf, gm);
        }
        const uint32_t mAligned = cblas3::AlignUpU(curTile.mValid, 16U);
        const uint32_t nAligned = cblas3::AlignUpU(curTile.nValid * cblas3::COMPLEX_ELENUM, 16U);
        ExecuteDirectInterleavedMmad(pipeSlot, mAligned, nAligned, t.kSlice, buf);
        const uint32_t dstStride = IS_WIDE ? DirectWideTileStride(curTile.nValid) : CBLAS3_TILE_N;
        StoreDirectInterleavedFixpipe(unit, localIter, pipeSlot, curTile, mAligned, dstStride, buf, gm);
        curTile = nxtTile;
        ++localIter;
    }
    DrainDirectInterleavedAic(localIter);
}

__attribute__((noinline)) __aicore__ void InitDirectLowerShiftIdx(
    const LocalTensor<float>& ub, uint32_t idxBase, uint32_t colStride)
{
    LocalTensor<int32_t> baseI = ub[32768U].ReinterpretCast<int32_t>();
    LocalTensor<int32_t> shiftIdxI[3] = {
        ub[idxBase].ReinterpretCast<int32_t>(),
        ub[idxBase + colStride].ReinterpretCast<int32_t>(),
        ub[idxBase + 2U * colStride].ReinterpretCast<int32_t>()};
    for (uint32_t f = 0U; f < 8U; ++f) {
        baseI.SetValue(f, static_cast<int32_t>(f * sizeof(float)));
    }
    SetFlag<HardEvent::S_V>(EVENT_ID2);
    WaitFlag<HardEvent::S_V>(EVENT_ID2);
    for (uint32_t span = 8U; span < colStride; span <<= 1U) {
        Adds(baseI[span], baseI, static_cast<int32_t>(span * sizeof(float)), span);
        PipeBarrier<PIPE_V>();
    }
    for (uint32_t r = 0U; r < 3U; ++r) {
        Adds(shiftIdxI[r], baseI, static_cast<int32_t>((r + 1U) * 2U * sizeof(float)), colStride);
    }
    PipeBarrier<PIPE_V>();
    for (uint32_t r = 0U; r < 3U; ++r) {
        Mins(shiftIdxI[r], shiftIdxI[r], static_cast<int32_t>((colStride - 1U) * sizeof(float)), colStride);
    }
    PipeBarrier<PIPE_V>();
}

__attribute__((noinline)) __aicore__ void ApplyDirectLowerShift(
    const LocalTensor<float>& ub, uint32_t idxBase, uint32_t colStride, const LocalTensor<float>& outBuf,
    uint32_t cBegin, uint32_t cCnt, uint32_t nValid, uint32_t tileStride)
{
    LocalTensor<float> shiftTmp = ub[32768U];
    LocalTensor<uint32_t> shiftIdx[3] = {
        ub[idxBase].ReinterpretCast<uint32_t>(),
        ub[idxBase + colStride].ReinterpretCast<uint32_t>(),
        ub[idxBase + 2U * colStride].ReinterpretCast<uint32_t>()};
    for (uint32_t j = 0U; j < cCnt; ++j) {
        const uint32_t localCol = cBegin + j;
        const uint32_t rem = localCol & 3U;
        if (rem != 0U && localCol < nValid) {
            const uint32_t baseRow = localCol & ~3U;
            const uint32_t fLen = (nValid - localCol) * cblas3::COMPLEX_ELENUM;
            Gather(
                shiftTmp[j * tileStride],
                outBuf[j * tileStride + baseRow * cblas3::COMPLEX_ELENUM],
                shiftIdx[rem - 1U], 0U, fLen);
        }
    }
    PipeBarrier<PIPE_V>();
    for (uint32_t j = 0U; j < cCnt; ++j) {
        const uint32_t localCol = cBegin + j;
        if ((localCol & 3U) != 0U && localCol < nValid) {
            const uint32_t fLen = (nValid - localCol) * cblas3::COMPLEX_ELENUM;
            Adds(outBuf[j * tileStride], shiftTmp[j * tileStride], 0.0F, fLen);
        }
    }
    PipeBarrier<PIPE_V>();
}

__aicore__ inline DirectCombineTransfer MakeDirectCombineTransfer(
    const DirectTileGeom& tile, uint32_t cBegin, uint32_t cCnt, uint32_t tileStride, uint32_t ioRows,
    uint32_t ldc, bool allowAligned)
{
    DirectCombineTransfer xfer{};
    xfer.cBegin = cBegin;
    xfer.cCnt = cCnt;
    xfer.tileStride = tileStride;
    const uint32_t colFloats = ioRows * cblas3::COMPLEX_ELENUM;
    xfer.colBytes = colFloats * static_cast<uint32_t>(sizeof(float));
    xfer.usedBlocks = cblas3::CeilDivU(colFloats, 8U);
    xfer.ubGapBlocks = (tileStride / 8U) - xfer.usedBlocks;
    xfer.cGmGapBytes = static_cast<uint64_t>(ldc - ioRows) * cblas3::COMPLEX_ELENUM * sizeof(float);
    xfer.can2DC = (xfer.cGmGapBytes <= MAX_2D_SRC_STRIDE);
    xfer.canAlignedDC = allowAligned && ((ldc & 3U) == 0U) && ((tile.rowBase & 3U) == 0U) &&
        ((ioRows & 3U) == 0U) && ((xfer.cGmGapBytes >> 5U) <= MAX_2D_SRC_STRIDE);
    xfer.cOffBase =
        (static_cast<uint64_t>(tile.colBase + cBegin) * ldc + tile.rowBase) * cblas3::COMPLEX_ELENUM;
    return xfer;
}

__aicore__ inline void LoadDirectCombineC(
    const LocalTensor<float>& cDst, const GlobalTensor<float>& cGm, const DirectTileGeom& tile,
    const DirectCombineTransfer& xfer, uint32_t ldc)
{
    const DataCopyPadExtParams<float> noPad{false, 0U, 0U, 0.0F};
    if (xfer.canAlignedDC) {
        DataCopyParams cInP{
            static_cast<uint16_t>(xfer.cCnt), static_cast<uint16_t>(xfer.usedBlocks),
            static_cast<uint16_t>(xfer.cGmGapBytes >> 5U), static_cast<uint16_t>(xfer.ubGapBlocks)};
        DataCopy(cDst, cGm[xfer.cOffBase], cInP);
        return;
    }
    if (xfer.cCnt > 1U && xfer.can2DC) {
        DataCopyExtParams cInP{
            static_cast<uint16_t>(xfer.cCnt), xfer.colBytes, static_cast<uint32_t>(xfer.cGmGapBytes),
            xfer.ubGapBlocks, 0U};
        DataCopyPad(cDst, cGm[xfer.cOffBase], cInP, noPad);
        return;
    }
    DataCopyExtParams cInP{1U, xfer.colBytes, 0U, 0U, 0U};
    for (uint32_t j = 0U; j < xfer.cCnt; ++j) {
        const uint64_t jOff =
            (static_cast<uint64_t>(tile.colBase + xfer.cBegin + j) * ldc + tile.rowBase) *
            cblas3::COMPLEX_ELENUM;
        DataCopyPad(cDst[j * xfer.tileStride], cGm[jOff], cInP, noPad);
    }
}

__aicore__ inline void ReadDirectRingTileAndAck(
    const LocalTensor<float>& ringDst, __gm__ float* ringBase, uint32_t unit, uint16_t ringSlot,
    uint32_t cBegin, uint32_t fElems, uint32_t tileStride, event_t ev)
{
    const uint64_t slotBase =
        static_cast<uint64_t>(unit * CSYRKX_DF_RING_SLOTS + ringSlot) * CSYRKX_MIX_TILE_FLOATS;
    GlobalTensor<float> slotGm;
    slotGm.SetGlobalBuffer(ringBase + slotBase, CSYRKX_MIX_TILE_FLOATS);
    slotGm.SetL2CacheHint(CacheMode::CACHE_MODE_PERSISTENT);
    DataCopy(ringDst, slotGm[cBegin * tileStride], fElems);
    CrossCoreSetFlag<2, PIPE_MTE2>(static_cast<uint16_t>(DF_ACK_FLAG_BASE + ringSlot));
    SetFlag<HardEvent::MTE2_V>(ev);
    WaitFlag<HardEvent::MTE2_V>(ev);
}

__aicore__ inline void ApplyDirectScaleAdd(
    const LocalTensor<float>& ringBuf, const LocalTensor<float>& cBuf, float scaleUp, uint32_t fElems,
    bool applyBeta, event_t ev, bool& vWaitFlag)
{
    if (applyBeta) {
        if (scaleUp != 1.0F) {
            Axpy(cBuf, ringBuf, scaleUp, fElems);
        } else {
            Add(cBuf, cBuf, ringBuf, fElems);
        }
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_MTE2>(ev);
        vWaitFlag = true;
        return;
    }
    if (scaleUp != 1.0F) {
        Muls(ringBuf, ringBuf, scaleUp, fElems);
        PipeBarrier<PIPE_V>();
    }
}

__aicore__ inline void StoreDirectCombineRect(
    const GlobalTensor<float>& cGm, const LocalTensor<float>& outBuf, const DirectTileGeom& tile,
    const DirectCombineTransfer& xfer, uint32_t ldc)
{
    if (xfer.canAlignedDC) {
        DataCopyParams cOutP{
            static_cast<uint16_t>(xfer.cCnt), static_cast<uint16_t>(xfer.usedBlocks),
            static_cast<uint16_t>(xfer.ubGapBlocks), static_cast<uint16_t>(xfer.cGmGapBytes >> 5U)};
        DataCopy(cGm[xfer.cOffBase], outBuf, cOutP);
        return;
    }
    if (xfer.cCnt > 1U && xfer.can2DC) {
        DataCopyExtParams cOutP{
            static_cast<uint16_t>(xfer.cCnt), xfer.colBytes, xfer.ubGapBlocks,
            static_cast<uint32_t>(xfer.cGmGapBytes), 0U};
        DataCopyPad(cGm[xfer.cOffBase], outBuf, cOutP);
        return;
    }
    DataCopyExtParams cOutP{1U, xfer.colBytes, 0U, 0U, 0U};
    for (uint32_t j = 0U; j < xfer.cCnt; ++j) {
        const uint64_t jOff =
            (static_cast<uint64_t>(tile.colBase + xfer.cBegin + j) * ldc + tile.rowBase) *
            cblas3::COMPLEX_ELENUM;
        DataCopyPad(cGm[jOff], outBuf[j * xfer.tileStride], cOutP);
    }
}

__aicore__ inline void StoreDirectDiagCols(
    const GlobalTensor<float>& cGm, const LocalTensor<float>& outBuf, const DirectTileGeom& tile,
    uint32_t cBegin, uint32_t cCnt, uint32_t tileStride, uint32_t ldc, bool isUpper)
{
    for (uint32_t j = 0U; j < cCnt; ++j) {
        const uint32_t localCol = cBegin + j;
        const uint32_t col = tile.colBase + localCol;
        if (isUpper) {
            const uint32_t rawLen = tile.diagRowOff + localCol + 1U;
            const uint32_t len = (rawLen <= tile.nValid) ? rawLen : tile.nValid;
            const uint64_t jOff =
                (static_cast<uint64_t>(col) * ldc + tile.rowBase) * cblas3::COMPLEX_ELENUM;
            DataCopyExtParams cOutP{
                1U, len * cblas3::COMPLEX_ELENUM * static_cast<uint32_t>(sizeof(float)), 0U, 0U, 0U};
            DataCopyPad(cGm[jOff], outBuf[j * tileStride], cOutP);
        } else if (localCol < tile.nValid) {
            const uint32_t len = tile.nValid - localCol;
            const uint64_t jOff =
                (static_cast<uint64_t>(col) * ldc + (tile.rowBase + localCol)) * cblas3::COMPLEX_ELENUM;
            const uint32_t ubOff = ((localCol & 3U) == 0U)
                ? (j * tileStride + localCol * cblas3::COMPLEX_ELENUM)
                : (j * tileStride);
            DataCopyExtParams cOutP{
                1U, len * cblas3::COMPLEX_ELENUM * static_cast<uint32_t>(sizeof(float)), 0U, 0U, 0U};
            DataCopyPad(cGm[jOff], outBuf[ubOff], cOutP);
        }
    }
}

__aicore__ inline void DrainDirectCombineFlags(const bool mte3Wait[2], const bool vWait[2])
{
    for (uint32_t s = 0U; s < 2U; ++s) {
        const event_t ev = (s == 0U) ? EVENT_ID0 : EVENT_ID1;
        if (mte3Wait[s]) {
            WaitFlag<HardEvent::MTE3_MTE2>(ev);
        }
        if (vWait[s]) {
            WaitFlag<HardEvent::V_MTE2>(ev);
        }
    }
}

__aicore__ inline void WaitDirectCombineSlotReady(
    bool applyBeta, uint16_t ringSlot, event_t ev, bool& mte3Wait, bool& vWait)
{
    CrossCoreWaitFlag<2, PIPE_MTE2>(static_cast<uint16_t>(DF_DATA_FLAG_BASE + ringSlot));
    if (!applyBeta && mte3Wait) {
        WaitFlag<HardEvent::MTE3_MTE2>(ev);
        mte3Wait = false;
    }
    if (vWait) {
        WaitFlag<HardEvent::V_MTE2>(ev);
        vWait = false;
    }
}

__aicore__ inline void ProcessDirectFixpipeCombineTile(
    const LocalTensor<float>& ub, const LocalTensor<float>& ringBuf, const LocalTensor<float>& cBuf,
    const GlobalTensor<float>& cGm, __gm__ float* ringBase, const DirectTileGeom& tile, uint32_t unit,
    uint32_t sub, uint16_t ringSlot, event_t ev, const CsyrkxDirectFixpipeTilingData& t,
    bool& mte3Wait, bool& vWait)
{
    const bool isUpper = (t.uploMode == CBLAS3_UPLO_UPPER);
    const bool applyBeta = (t.isBetaZero == 0U);
    const uint32_t splitCol = (tile.mValid + 1U) / 2U;
    const uint32_t cBegin = (sub == 0U) ? 0U : splitCol;
    const uint32_t cCnt = ((sub == 0U) ? splitCol : tile.mValid) - cBegin;
    if (cCnt == 0U || tile.nValid == 0U) {
        CrossCoreWaitFlag<2, PIPE_MTE2>(static_cast<uint16_t>(DF_DATA_FLAG_BASE + ringSlot));
        CrossCoreSetFlag<2, PIPE_MTE2>(static_cast<uint16_t>(DF_ACK_FLAG_BASE + ringSlot));
        return;
    }
    const DirectCombineTransfer xfer =
        MakeDirectCombineTransfer(tile, cBegin, cCnt, CBLAS3_TILE_N, tile.nValid, t.ldc, false);
    if (applyBeta) {
        if (mte3Wait) {
            WaitFlag<HardEvent::MTE3_MTE2>(ev);
            mte3Wait = false;
        }
        LoadDirectCombineC(cBuf, cGm, tile, xfer, t.ldc);
    }
    WaitDirectCombineSlotReady(applyBeta, ringSlot, ev, mte3Wait, vWait);
    const uint32_t fElems = cCnt * CBLAS3_TILE_N;
    ReadDirectRingTileAndAck(ringBuf, ringBase, unit, ringSlot, cBegin, fElems, CBLAS3_TILE_N, ev);
    ApplyDirectScaleAdd(ringBuf, cBuf, t.scaleUp, fElems, applyBeta, ev, vWait);
    const LocalTensor<float>& outBuf = applyBeta ? cBuf : ringBuf;
    if (tile.isDiag && !isUpper) {
        ApplyDirectLowerShift(ub, 36864U, 128U, outBuf, cBegin, cCnt, tile.nValid, CBLAS3_TILE_N);
    }
    SetFlag<HardEvent::V_MTE3>(ev);
    WaitFlag<HardEvent::V_MTE3>(ev);
    if (!tile.isDiag) {
        StoreDirectCombineRect(cGm, outBuf, tile, xfer, t.ldc);
    } else {
        StoreDirectDiagCols(cGm, outBuf, tile, cBegin, cCnt, CBLAS3_TILE_N, t.ldc, isUpper);
    }
    SetFlag<HardEvent::MTE3_MTE2>(ev);
    mte3Wait = true;
}

__aicore__ inline void DirectFixpipeCombineAivBody(
    const LocalTensor<float>& ub, GM_ADDR ringBuf, GM_ADDR c, const CsyrkxDirectFixpipeTilingData& t)
{
    const uint32_t aivIdx = static_cast<uint32_t>(GetBlockIdx());
    const uint32_t unit = aivIdx >> 1U;
    const uint32_t sub = aivIdx & 1U;
    const uint32_t numUnits = static_cast<uint32_t>(GetBlockNum());
    if (numUnits == 0U || t.n == 0U) {
        return;
    }

    const bool isUpper = (t.uploMode == CBLAS3_UPLO_UPPER);
    const uint32_t mBlocks = cblas3::CeilDivU(t.n, CBLAS3_TILE_M);
    const uint32_t nHalfBlocks = cblas3::CeilDivU(t.n, 64U);
    const uint32_t totalTiles = CountDirectFixpipeTiles(mBlocks, nHalfBlocks, t.n, isUpper);
    __gm__ float* ringBase = reinterpret_cast<__gm__ float*>(ringBuf);
    GlobalTensor<float> cGm;
    cGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(c));

    LocalTensor<float> ringIn[2] = {ub[0U], ub[8192U]};
    LocalTensor<float> cIn[2] = {ub[16384U], ub[24576U]};
    if (!isUpper) {
        InitDirectLowerShiftIdx(ub, 36864U, 128U);
    }

    bool mte3Wait[2] = {false, false};
    bool vWait[2] = {false, false};
    uint32_t localIter = 0U;
    for (uint32_t tileIdx = unit; tileIdx < totalTiles; tileIdx += numUnits) {
        const uint16_t ringSlot = static_cast<uint16_t>(localIter & 3U);
        const uint32_t cur = localIter & 1U;
        const event_t ev = (cur == 0U) ? EVENT_ID0 : EVENT_ID1;
        const DirectTileGeom tile = ResolveDirectFixpipeTile(tileIdx, mBlocks, nHalfBlocks, t.n, isUpper);
        ProcessDirectFixpipeCombineTile(
            ub, ringIn[cur], cIn[cur], cGm, ringBase, tile, unit, sub, ringSlot, ev, t, mte3Wait[cur], vWait[cur]);
        ++localIter;
    }
    DrainDirectCombineFlags(mte3Wait, vWait);
}

template <bool IS_WIDE>
__aicore__ inline void DrainDirectRingSignals(
    uint32_t aivIdx, uint32_t numUnits, const CsyrkxDirectFixpipeTilingData& t)
{
    const uint32_t unit = aivIdx >> 1U;
    const bool isUpper = (t.uploMode == CBLAS3_UPLO_UPPER);
    const uint32_t mBlocks = IS_WIDE ? cblas3::CeilDivU(t.n, 32U) : cblas3::CeilDivU(t.n, CBLAS3_TILE_M);
    const uint32_t nBlocks = IS_WIDE ? cblas3::CeilDivU(t.n, 256U) : cblas3::CeilDivU(t.n, 64U);
    const uint32_t totalTiles = IS_WIDE
        ? (mBlocks + CountDirectWideOffTiles(mBlocks, nBlocks, isUpper))
        : CountDirectFixpipeTiles(mBlocks, nBlocks, t.n, isUpper);
    uint32_t localIter = 0U;
    for (uint32_t tileIdx = unit; tileIdx < totalTiles; tileIdx += numUnits) {
        const uint16_t ringSlot = static_cast<uint16_t>(localIter & 3U);
        CrossCoreWaitFlag<2, PIPE_MTE2>(static_cast<uint16_t>(DF_DATA_FLAG_BASE + ringSlot));
        CrossCoreSetFlag<2, PIPE_MTE2>(static_cast<uint16_t>(DF_ACK_FLAG_BASE + ringSlot));
        ++localIter;
    }
}

__aicore__ inline void LoadExtremeBCol(
    const GlobalTensor<float>& bGm, const LocalTensor<float>& bColUb, uint32_t col,
    const CsyrkxDirectFixpipeTilingData& t, float bRe[32], float bIm[32])
{
    const DataCopyPadExtParams<float> noPad{false, 0U, 0U, 0.0F};
    const bool isTrans = (t.isTrans != 0U);
    if (!isTrans) {
        DataCopyExtParams oneC{1U, 2U * static_cast<uint32_t>(sizeof(float)), 0U, 0U, 0U};
        for (uint32_t p = 0U; p < t.k; ++p) {
            const uint64_t off = (static_cast<uint64_t>(p) * t.ldb + col) * cblas3::COMPLEX_ELENUM;
            DataCopyPad(bColUb[p * 8U], bGm[off], oneC, noPad);
        }
    } else {
        DataCopyExtParams kC{1U, t.k * cblas3::COMPLEX_ELENUM * static_cast<uint32_t>(sizeof(float)), 0U, 0U, 0U};
        const uint64_t off = static_cast<uint64_t>(col) * t.ldb * cblas3::COMPLEX_ELENUM;
        DataCopyPad(bColUb, bGm[off], kC, noPad);
    }
    SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
    for (uint32_t p = 0U; p < t.k; ++p) {
        const uint32_t idx = isTrans ? (p * 2U) : (p * 8U);
        bRe[p] = bColUb.GetValue(idx);
        bIm[p] = bColUb.GetValue(idx + 1U);
    }
}

__aicore__ inline void LoadExtremeAChunkAndC(
    const GlobalTensor<float>& aGm, const GlobalTensor<float>& cGm, const LocalTensor<float>& aChunkUb,
    const LocalTensor<float>& cBufUb, uint32_t r0, uint32_t rCnt, uint32_t rBytes, uint64_t cOff,
    const CsyrkxDirectFixpipeTilingData& t)
{
    constexpr uint32_t CHUNK_F = 128U * cblas3::COMPLEX_ELENUM;
    const DataCopyPadExtParams<float> noPad{false, 0U, 0U, 0.0F};
    if (t.isTrans == 0U) {
        DataCopyExtParams aP{1U, rBytes, 0U, 0U, 0U};
        for (uint32_t p = 0U; p < t.k; ++p) {
            const uint64_t aOff = (static_cast<uint64_t>(p) * t.lda + r0) * cblas3::COMPLEX_ELENUM;
            DataCopyPad(aChunkUb[p * CHUNK_F], aGm[aOff], aP, noPad);
        }
    } else {
        const uint32_t kBytes = t.k * cblas3::COMPLEX_ELENUM * static_cast<uint32_t>(sizeof(float));
        DataCopyExtParams aP{1U, kBytes, 0U, 0U, 0U};
        for (uint32_t r = 0U; r < rCnt; ++r) {
            const uint64_t aOff = static_cast<uint64_t>(r0 + r) * t.lda * cblas3::COMPLEX_ELENUM;
            DataCopyPad(aChunkUb[r * 64U], aGm[aOff], aP, noPad);
        }
    }
    if (t.isBetaZero == 0U) {
        DataCopyExtParams cP{1U, rBytes, 0U, 0U, 0U};
        DataCopyPad(cBufUb, cGm[cOff], cP, noPad);
    }
    SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
}

__aicore__ inline void ComputeExtremeRowElem(
    const LocalTensor<float>& aChunkUb, const LocalTensor<float>& cBufUb, uint32_t r,
    const CsyrkxDirectFixpipeTilingData& t, const float bRe[32], const float bIm[32])
{
    constexpr uint32_t CHUNK_F = 128U * cblas3::COMPLEX_ELENUM;
    const bool isTrans = (t.isTrans != 0U);
    BucketedComplexDD acc;
    acc.Init();
    for (uint32_t p = 0U; p < t.k; ++p) {
        const uint32_t aIdx = isTrans ? (r * 64U + p * 2U) : (p * CHUNK_F + r * 2U);
        acc.AddProduct(aChunkUb.GetValue(aIdx), aChunkUb.GetValue(aIdx + 1U), bRe[p], bIm[p]);
    }
    float sReHi = 0.0F;
    float sReLo = 0.0F;
    float sImHi = 0.0F;
    float sImLo = 0.0F;
    int32_t expRe = 0;
    int32_t expIm = 0;
    acc.ReduceToDD(sReHi, sReLo, expRe, sImHi, sImLo, expIm);
    const bool applyBeta = (t.isBetaZero == 0U);
    const float cRe = applyBeta ? cBufUb.GetValue(r * 2U) : 0.0F;
    const float cIm = applyBeta ? cBufUb.GetValue(r * 2U + 1U) : 0.0F;
    float outRe = 0.0F;
    float outIm = 0.0F;
    FinalizeComplexDD(
        sReHi, sReLo, expRe, sImHi, sImLo, expIm, t.alphaRe, t.alphaIm, applyBeta, 1.0F, 0.0F, cRe, cIm, outRe, outIm);
    cBufUb.SetValue(r * 2U, outRe);
    cBufUb.SetValue(r * 2U + 1U, outIm);
}

// High-precision 48-bit 5-bucket double-float AIV fallback for extreme-magnitude inputs (|A| or |B| > 1e16)
// in DirectWide (k <= 8) and DirectFixpipe (k <= 32). Marked noinline for zero fast-path overhead.
template <bool IS_WIDE>
__attribute__((noinline)) __aicore__ void DirectExtremeAivFallback(
    GM_ADDR a, GM_ADDR b, GM_ADDR c, const CsyrkxDirectFixpipeTilingData& t, const LocalTensor<float>& ub)
{
    const uint32_t aivIdx = static_cast<uint32_t>(GetBlockIdx());
    const uint32_t numUnits = static_cast<uint32_t>(GetBlockNum());
    const uint32_t aivNum = numUnits * 2U;
    if (aivNum == 0U || t.n == 0U) {
        return;
    }
    DrainDirectRingSignals<IS_WIDE>(aivIdx, numUnits, t);

    GlobalTensor<float> aGm;
    GlobalTensor<float> bGm;
    GlobalTensor<float> cGm;
    aGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(a));
    bGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(b));
    cGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(c));

    constexpr uint32_t CHUNK = 128U;
    const bool isUpper = (t.uploMode == CBLAS3_UPLO_UPPER);
    LocalTensor<float> bColUb = ub[0U];
    LocalTensor<float> aChunkUb = ub[256U];
    LocalTensor<float> cBufUb = ub[8448U];

    for (uint32_t col = aivIdx; col < t.n; col += aivNum) {
        float bRe[32];
        float bIm[32];
        LoadExtremeBCol(bGm, bColUb, col, t, bRe, bIm);

        const uint32_t rowBegin = isUpper ? 0U : col;
        const uint32_t rowEnd = isUpper ? (col + 1U) : t.n;
        for (uint32_t r0 = rowBegin; r0 < rowEnd; r0 += CHUNK) {
            const uint32_t rCnt = (r0 + CHUNK > rowEnd) ? (rowEnd - r0) : CHUNK;
            const uint32_t rBytes = rCnt * cblas3::COMPLEX_ELENUM * static_cast<uint32_t>(sizeof(float));
            const uint64_t cOff = (static_cast<uint64_t>(col) * t.ldc + r0) * cblas3::COMPLEX_ELENUM;
            LoadExtremeAChunkAndC(aGm, cGm, aChunkUb, cBufUb, r0, rCnt, rBytes, cOff, t);
            for (uint32_t r = 0U; r < rCnt; ++r) {
                ComputeExtremeRowElem(aChunkUb, cBufUb, r, t, bRe, bIm);
            }
            SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
            DataCopyExtParams outP{1U, rBytes, 0U, 0U, 0U};
            DataCopyPad(cGm[cOff], cBufUb, outP);
            SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        }
    }
}

template <bool IS_UPPER>
__aicore__ inline void ApplyWideDiagMaskCombine(
    const LocalTensor<float>& ringBuf, const LocalTensor<float>& cBuf, const LocalTensor<uint16_t>& diagMask,
    const LocalTensor<uint16_t>& diagInvMask, const DirectTileGeom& tile, uint32_t cCnt, uint32_t tileStride,
    float scaleUp)
{
    const uint32_t fElems = cCnt * tileStride;
    if (scaleUp != 1.0F) {
        Muls(ringBuf, ringBuf, scaleUp, fElems);
        PipeBarrier<PIPE_V>();
    }
    Add(ringBuf, ringBuf, cBuf, fElems);
    PipeBarrier<PIPE_V>();
    const uint32_t diagBandU16 = IS_UPPER ? (tile.diagRowOff * 4U) : 0U;
    LocalTensor<uint16_t> rU16 = ringBuf.ReinterpretCast<uint16_t>()[diagBandU16];
    LocalTensor<uint16_t> cU16 = cBuf.ReinterpretCast<uint16_t>()[diagBandU16];
    const uint8_t diagRep = static_cast<uint8_t>(cCnt);
    const uint8_t bufRepStride = static_cast<uint8_t>(tileStride >> 3U);
    And(rU16, rU16, diagMask, 128ULL, diagRep, {1U, 1U, 1U, bufRepStride, bufRepStride, 8U});
    And(cU16, cU16, diagInvMask, 128ULL, diagRep, {1U, 1U, 1U, bufRepStride, bufRepStride, 8U});
    PipeBarrier<PIPE_V>();
    Or(rU16, rU16, cU16, 128ULL, diagRep, {1U, 1U, 1U, bufRepStride, bufRepStride, bufRepStride});
    PipeBarrier<PIPE_V>();
}

template <bool IS_UPPER>
__aicore__ inline DirectCombineTransfer PrepareDirectWideTransfer(
    const DirectTileGeom& tile, uint32_t sub, bool applyBeta, uint32_t ldc, uint32_t& cBegin, uint32_t& cCnt)
{
    const uint32_t splitCol = (tile.isDiag && applyBeta)
        ? ((tile.mValid > 16U) ? 16U : tile.mValid)
        : ((tile.mValid + 1U) / 2U);
    cBegin = (sub == 0U) ? 0U : splitCol;
    cCnt = ((sub == 0U) ? splitCol : tile.mValid) - cBegin;
    const uint32_t tileStride = DirectWideTileStride(tile.nValid);
    const bool shortUpper = IS_UPPER && tile.isDiag && applyBeta && (sub == 0U) &&
        (tile.diagRowOff + 16U < tile.nValid);
    const uint32_t ioRows = shortUpper ? (tile.diagRowOff + 16U) : tile.nValid;
    return MakeDirectCombineTransfer(tile, cBegin, cCnt, tileStride, ioRows, ldc, true);
}

template <bool IS_UPPER>
__aicore__ inline void StoreDirectWideTileOut(
    const LocalTensor<float>& ub, const GlobalTensor<float>& cGm, const LocalTensor<float>& outBuf,
    const DirectTileGeom& tile, const DirectCombineTransfer& xfer, uint32_t ldc, bool applyBeta, event_t ev)
{
    if constexpr (!IS_UPPER) {
        if (tile.isDiag && !applyBeta) {
            ApplyDirectLowerShift(ub, 40960U, 512U, outBuf, xfer.cBegin, xfer.cCnt, tile.nValid, xfer.tileStride);
        }
    }
    SetFlag<HardEvent::V_MTE3>(ev);
    WaitFlag<HardEvent::V_MTE3>(ev);
    if (!tile.isDiag || applyBeta) {
        StoreDirectCombineRect(cGm, outBuf, tile, xfer, ldc);
    } else {
        StoreDirectDiagCols(cGm, outBuf, tile, xfer.cBegin, xfer.cCnt, xfer.tileStride, ldc, IS_UPPER);
    }
}

template <bool IS_UPPER>
__aicore__ inline void ProcessDirectWideCombineTile(
    const LocalTensor<float>& ub, const LocalTensor<float>& ringBuf, const LocalTensor<float>& cBuf,
    const GlobalTensor<float>& cGm, __gm__ float* ringBase, const DirectTileGeom& tile, uint32_t unit,
    uint32_t sub, uint16_t ringSlot, event_t ev, const CsyrkxDirectFixpipeTilingData& t,
    bool& mte3Wait, bool& vWait)
{
    const bool applyBeta = (t.isBetaZero == 0U);
    uint32_t cBegin = 0U;
    uint32_t cCnt = 0U;
    const DirectCombineTransfer xfer = PrepareDirectWideTransfer<IS_UPPER>(tile, sub, applyBeta, t.ldc, cBegin, cCnt);
    if (cCnt == 0U || tile.nValid == 0U) {
        CrossCoreWaitFlag<2, PIPE_MTE2>(static_cast<uint16_t>(DF_DATA_FLAG_BASE + ringSlot));
        CrossCoreSetFlag<2, PIPE_MTE2>(static_cast<uint16_t>(DF_ACK_FLAG_BASE + ringSlot));
        return;
    }
    if (applyBeta) {
        if (mte3Wait) {
            WaitFlag<HardEvent::MTE3_MTE2>(ev);
            mte3Wait = false;
        }
        LoadDirectCombineC(cBuf, cGm, tile, xfer, t.ldc);
    }

    WaitDirectCombineSlotReady(applyBeta, ringSlot, ev, mte3Wait, vWait);
    const uint32_t fElems = cCnt * xfer.tileStride;
    ReadDirectRingTileAndAck(ringBuf, ringBase, unit, ringSlot, cBegin, fElems, xfer.tileStride, ev);

    bool wroteToRing = !applyBeta;
    if (tile.isDiag && applyBeta) {
        LocalTensor<uint16_t> diagMask = ub[32768U].ReinterpretCast<uint16_t>();
        LocalTensor<uint16_t> diagInvMask = ub[33792U].ReinterpretCast<uint16_t>();
        ApplyWideDiagMaskCombine<IS_UPPER>(
            ringBuf, cBuf, diagMask, diagInvMask, tile, cCnt, xfer.tileStride, t.scaleUp);
        wroteToRing = true;
    } else {
        ApplyDirectScaleAdd(ringBuf, cBuf, t.scaleUp, fElems, applyBeta, ev, vWait);
    }

    const LocalTensor<float>& outBuf = wroteToRing ? ringBuf : cBuf;
    StoreDirectWideTileOut<IS_UPPER>(ub, cGm, outBuf, tile, xfer, t.ldc, applyBeta, ev);
    SetFlag<HardEvent::MTE3_MTE2>(ev);
    mte3Wait = true;
}

template <bool IS_UPPER>
__aicore__ inline void DirectWideCombineAivBody(
    const LocalTensor<float>& ub, GM_ADDR ringBuf, GM_ADDR c, const CsyrkxDirectFixpipeTilingData& t)
{
    const uint32_t aivIdx = static_cast<uint32_t>(GetBlockIdx());
    const uint32_t unit = aivIdx >> 1U;
    const uint32_t sub = aivIdx & 1U;
    const uint32_t numUnits = static_cast<uint32_t>(GetBlockNum());
    if (numUnits == 0U || t.n == 0U) {
        return;
    }

    const uint32_t mHalfBlocks = cblas3::CeilDivU(t.n, 32U);
    const uint32_t nWideBlocks = cblas3::CeilDivU(t.n, 256U);
    const uint32_t offTiles = CountDirectWideOffTiles(mHalfBlocks, nWideBlocks, IS_UPPER);
    const uint32_t totalTiles = mHalfBlocks + offTiles;
    __gm__ float* ringBase = reinterpret_cast<__gm__ float*>(ringBuf);
    GlobalTensor<float> cGm;
    cGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(c));

    LocalTensor<float> ringIn[2] = {ub[0U], ub[8192U]};
    LocalTensor<float> cIn[2] = {ub[16384U], ub[24576U]};
    if constexpr (!IS_UPPER) {
        if (t.isBetaZero != 0U) {
            InitDirectLowerShiftIdx(ub, 40960U, 512U);
        }
    }

    bool mte3Wait[2] = {false, false};
    bool vWait[2] = {false, false};
    uint32_t localIter = 0U;
    for (uint32_t tileIdx = unit; tileIdx < totalTiles; tileIdx += numUnits) {
        const uint16_t ringSlot = static_cast<uint16_t>(localIter & 3U);
        const uint32_t cur = localIter & 1U;
        const event_t ev = (cur == 0U) ? EVENT_ID0 : EVENT_ID1;
        const DirectTileGeom tile =
            ResolveDirectWideTile(tileIdx, mHalfBlocks, nWideBlocks, offTiles, numUnits, t.n, IS_UPPER);
        ProcessDirectWideCombineTile<IS_UPPER>(
            ub, ringIn[cur], cIn[cur], cGm, ringBase, tile, unit, sub, ringSlot, ev, t, mte3Wait[cur], vWait[cur]);
        ++localIter;
    }
    DrainDirectCombineFlags(mte3Wait, vWait);
}

template <bool IS_UPPER>
__aicore__ inline void BuildWideDiagMasks(const LocalTensor<float>& ub, uint32_t sub)
{
    LocalTensor<uint16_t> diagMask = ub[32768U].ReinterpretCast<uint16_t>();
    LocalTensor<uint16_t> diagInvMask = ub[33792U].ReinterpretCast<uint16_t>();
    const uint16_t bgMask = IS_UPPER ? static_cast<uint16_t>(0x0000U) : static_cast<uint16_t>(0xFFFFU);
    const uint16_t bgInv = IS_UPPER ? static_cast<uint16_t>(0xFFFFU) : static_cast<uint16_t>(0x0000U);
    Duplicate<uint16_t>(diagMask, bgMask, 2048U);
    Duplicate<uint16_t>(diagInvMask, bgInv, 2048U);
    PipeBarrier<PIPE_V>();
    for (uint32_t j = 0U; j < 16U; ++j) {
        const uint32_t spanU16 = (sub * 16U + j + (IS_UPPER ? 1U : 0U)) * 4U;
        if (spanU16 > 0U) {
            Duplicate<uint16_t>(diagMask[j * 128U], bgInv, spanU16);
            Duplicate<uint16_t>(diagInvMask[j * 128U], bgMask, spanU16);
        }
    }
    PipeBarrier<PIPE_V>();
}

template <bool IS_UPPER>
__aicore__ inline bool PublishAndCheckWideExtremeFlag(
    GM_ADDR ringBuf, uint32_t aivIdx, uint32_t aivNum, bool localExtreme, bool applyBeta,
    const LocalTensor<float>& ub)
{
    const uint32_t numUnits = aivNum >> 1U;
    const uint64_t flagBaseOff =
        static_cast<uint64_t>(numUnits) * CSYRKX_DF_RING_SLOTS * CSYRKX_MIX_TILE_FLOATS;
    GlobalTensor<float> flagGm;
    flagGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(ringBuf) + flagBaseOff, 1024U);
    flagGm.SetL2CacheHint(CacheMode::CACHE_MODE_PERSISTENT);

    LocalTensor<float> flagOutUb = ub[41600U];
    LocalTensor<float> flagInUb = ub[41664U];
    LocalTensor<float> workUb = ub[42176U];

    Duplicate(flagOutUb, localExtreme ? 1.0F : 0.0F, 8U);
    PipeBarrier<PIPE_V>();
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    DataCopy(flagGm[static_cast<uint64_t>(aivIdx) * 8U], flagOutUb, 8U);

    CrossCoreSetFlag<0, PIPE_MTE3>(DF_P0_AIV_BARRIER_FLAG);
    CrossCoreWaitFlag<0>(DF_P0_AIV_BARRIER_FLAG);
    CrossCoreSetFlag<2, PIPE_MTE3>(DF_P0_READY_FLAG);

    const uint32_t totalFlagFloats = aivNum * 8U;
    DataCopy(flagInUb, flagGm, totalFlagFloats);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    if (applyBeta) {
        BuildWideDiagMasks<IS_UPPER>(ub, aivIdx & 1U);
    }
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    FastReduceMaxAbsToSlots(workUb, flagInUb, workUb[64U], totalFlagFloats);
    PipeBarrier<PIPE_V>();
    SetFlag<HardEvent::V_S>(EVENT_ID0);
    WaitFlag<HardEvent::V_S>(EVENT_ID0);
    return !(ReadFastReduceMaxSlots(workUb, totalFlagFloats) <= 0.5F);
}

template <DirectPackKind PACK_KIND, bool CHECK_EXTREME>
__aicore__ inline bool RunDirectPack(
    GM_ADDR a, GM_ADDR b, GM_ADDR aPacked, GM_ADDR bPacked, const CsyrkxDirectFixpipeTilingData& t,
    uint32_t aivIdx, uint32_t aivNum, const LocalTensor<float>& ub)
{
    if constexpr (PACK_KIND == DirectPackKind::OP_N) {
        return DirectFixpipePackNBody<CHECK_EXTREME>(a, b, aPacked, bPacked, t, aivIdx, aivNum, ub);
    }
    if constexpr (PACK_KIND == DirectPackKind::OP_T_FAST) {
        return DirectFixpipePackTFast1DBody<CHECK_EXTREME>(a, b, aPacked, bPacked, t, aivIdx, aivNum, ub);
    }
    return DirectFixpipePackT5HDBody<CHECK_EXTREME>(a, b, aPacked, bPacked, t, aivIdx, aivNum, ub);
}

template <DirectPackKind PACK_KIND, bool IS_UPPER>
__aicore__ inline void DirectWideAivRun(
    GM_ADDR a, GM_ADDR b, GM_ADDR aPacked, GM_ADDR bPacked, GM_ADDR ringBuf, GM_ADDR c,
    const CsyrkxDirectFixpipeTilingData& tiling)
{
    TPipe pipe;
    TBuf<TPosition::VECCALC> ubBuf;
    pipe.InitBuffer(ubBuf, MIX_UB_FLOATS * sizeof(float));
    LocalTensor<float> ub = ubBuf.Get<float>();
    const uint32_t aivIdx = static_cast<uint32_t>(GetBlockIdx());
    const uint32_t aivNum = static_cast<uint32_t>(GetBlockNum()) * 2U;
    const bool localExtreme =
        RunDirectPack<PACK_KIND, true>(a, b, aPacked, bPacked, tiling, aivIdx, aivNum, ub);
    const bool hasExtreme = PublishAndCheckWideExtremeFlag<IS_UPPER>(
        ringBuf, aivIdx, aivNum, localExtreme, tiling.isBetaZero == 0U, ub);
    if (hasExtreme) {
        DirectExtremeAivFallback<true>(a, b, c, tiling, ub);
    } else {
        DirectWideCombineAivBody<IS_UPPER>(ub, ringBuf, c, tiling);
    }
}

template <DirectPackKind PACK_KIND, bool IS_UPPER>
__aicore__ inline void DirectWideEntryBody(
    GM_ADDR a, GM_ADDR b, GM_ADDR aPacked, GM_ADDR bPacked, GM_ADDR ringBuf, GM_ADDR c,
    const CsyrkxDirectFixpipeTilingData& tiling)
{
    if ASCEND_IS_AIC {
        DirectInterleavedAicBody<true>(aPacked, bPacked, ringBuf, tiling);
    }
    if ASCEND_IS_AIV {
        DirectWideAivRun<PACK_KIND, IS_UPPER>(a, b, aPacked, bPacked, ringBuf, c, tiling);
    }
}

template <DirectPackKind PACK_KIND>
__aicore__ inline void DirectFixpipeEntryBody(
    GM_ADDR a, GM_ADDR b, GM_ADDR aPacked, GM_ADDR bPacked, GM_ADDR ringBuf, GM_ADDR c,
    const CsyrkxDirectFixpipeTilingData& tiling)
{
    if ASCEND_IS_AIC {
        DirectInterleavedAicBody<false>(aPacked, bPacked, ringBuf, tiling);
    }
    if ASCEND_IS_AIV {
        TPipe pipe;
        TBuf<TPosition::VECCALC> ubBuf;
        pipe.InitBuffer(ubBuf, MIX_UB_FLOATS * sizeof(float));
        LocalTensor<float> ub = ubBuf.Get<float>();
        const uint32_t aivIdx = static_cast<uint32_t>(GetBlockIdx());
        const uint32_t aivNum = static_cast<uint32_t>(GetBlockNum()) * 2U;
        const bool localExtreme =
            RunDirectPack<PACK_KIND, true>(a, b, aPacked, bPacked, tiling, aivIdx, aivNum, ub);
        const bool hasExtreme =
            PublishAndCheckWideExtremeFlag<true>(ringBuf, aivIdx, aivNum, localExtreme, false, ub);
        if (hasExtreme) {
            DirectExtremeAivFallback<false>(a, b, c, tiling, ub);
        } else {
            DirectFixpipeCombineAivBody(ub, ringBuf, c, tiling);
        }
    }
}
} // namespace

extern "C" __global__ __aicore__ __schedmode__(1) void csyrkx_direct_wide_n_u_kernel(
    GM_ADDR a, GM_ADDR b, GM_ADDR aPacked, GM_ADDR bPacked, GM_ADDR ringBuf, GM_ADDR c,
    CsyrkxDirectFixpipeTilingData tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    DirectWideEntryBody<DirectPackKind::OP_N, true>(a, b, aPacked, bPacked, ringBuf, c, tiling);
}

extern "C" __global__ __aicore__ __schedmode__(1) void csyrkx_direct_wide_n_l_kernel(
    GM_ADDR a, GM_ADDR b, GM_ADDR aPacked, GM_ADDR bPacked, GM_ADDR ringBuf, GM_ADDR c,
    CsyrkxDirectFixpipeTilingData tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    DirectWideEntryBody<DirectPackKind::OP_N, false>(a, b, aPacked, bPacked, ringBuf, c, tiling);
}

extern "C" __global__ __aicore__ __schedmode__(1) void csyrkx_direct_wide_t_fast_u_kernel(
    GM_ADDR a, GM_ADDR b, GM_ADDR aPacked, GM_ADDR bPacked, GM_ADDR ringBuf, GM_ADDR c,
    CsyrkxDirectFixpipeTilingData tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    DirectWideEntryBody<DirectPackKind::OP_T_FAST, true>(a, b, aPacked, bPacked, ringBuf, c, tiling);
}

extern "C" __global__ __aicore__ __schedmode__(1) void csyrkx_direct_wide_t_fast_l_kernel(
    GM_ADDR a, GM_ADDR b, GM_ADDR aPacked, GM_ADDR bPacked, GM_ADDR ringBuf, GM_ADDR c,
    CsyrkxDirectFixpipeTilingData tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    DirectWideEntryBody<DirectPackKind::OP_T_FAST, false>(a, b, aPacked, bPacked, ringBuf, c, tiling);
}

extern "C" __global__ __aicore__ __schedmode__(1) void csyrkx_direct_wide_t_5hd_kernel(
    GM_ADDR a, GM_ADDR b, GM_ADDR aPacked, GM_ADDR bPacked, GM_ADDR ringBuf, GM_ADDR c,
    CsyrkxDirectFixpipeTilingData tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    if ASCEND_IS_AIC {
        DirectInterleavedAicBody<true>(aPacked, bPacked, ringBuf, tiling);
    }
    if ASCEND_IS_AIV {
        if (tiling.uploMode == CBLAS3_UPLO_UPPER) {
            DirectWideAivRun<DirectPackKind::OP_T_5HD, true>(a, b, aPacked, bPacked, ringBuf, c, tiling);
        } else {
            DirectWideAivRun<DirectPackKind::OP_T_5HD, false>(a, b, aPacked, bPacked, ringBuf, c, tiling);
        }
    }
}

extern "C" __global__ __aicore__ __schedmode__(1) void csyrkx_direct_fixpipe_n_kernel(
    GM_ADDR a, GM_ADDR b, GM_ADDR aPacked, GM_ADDR bPacked, GM_ADDR ringBuf, GM_ADDR c,
    CsyrkxDirectFixpipeTilingData tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    DirectFixpipeEntryBody<DirectPackKind::OP_N>(a, b, aPacked, bPacked, ringBuf, c, tiling);
}

extern "C" __global__ __aicore__ __schedmode__(1) void csyrkx_direct_fixpipe_t_kernel(
    GM_ADDR a, GM_ADDR b, GM_ADDR aPacked, GM_ADDR bPacked, GM_ADDR ringBuf, GM_ADDR c,
    CsyrkxDirectFixpipeTilingData tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    DirectFixpipeEntryBody<DirectPackKind::OP_T_5HD>(a, b, aPacked, bPacked, ringBuf, c, tiling);
}

void csyrkx_direct_fixpipe_mix_kernel_do(
    uint32_t blockDim, void* stream, GM_ADDR a, GM_ADDR b, GM_ADDR aPacked, GM_ADDR bPacked, GM_ADDR ringBuf,
    GM_ADDR c, CsyrkxDirectFixpipeTilingData tiling)
{
    if (tiling.kSlice != 16U) {
        if (tiling.isTrans == 0U) {
            csyrkx_direct_fixpipe_n_kernel<<<blockDim, nullptr, stream>>>(
                a, b, aPacked, bPacked, ringBuf, c, tiling);
        } else {
            csyrkx_direct_fixpipe_t_kernel<<<blockDim, nullptr, stream>>>(
                a, b, aPacked, bPacked, ringBuf, c, tiling);
        }
        return;
    }
    const bool isUpper = (tiling.uploMode == CBLAS3_UPLO_UPPER);
    if (tiling.isTrans == 0U) {
        if (isUpper) {
            csyrkx_direct_wide_n_u_kernel<<<blockDim, nullptr, stream>>>(
                a, b, aPacked, bPacked, ringBuf, c, tiling);
        } else {
            csyrkx_direct_wide_n_l_kernel<<<blockDim, nullptr, stream>>>(
                a, b, aPacked, bPacked, ringBuf, c, tiling);
        }
        return;
    }
    if (tiling.k <= 8U && tiling.lda <= 16U && tiling.ldb <= 16U && tiling.n2Pad <= 8192U) {
        if (isUpper) {
            csyrkx_direct_wide_t_fast_u_kernel<<<blockDim, nullptr, stream>>>(
                a, b, aPacked, bPacked, ringBuf, c, tiling);
        } else {
            csyrkx_direct_wide_t_fast_l_kernel<<<blockDim, nullptr, stream>>>(
                a, b, aPacked, bPacked, ringBuf, c, tiling);
        }
        return;
    }
    csyrkx_direct_wide_t_5hd_kernel<<<blockDim, nullptr, stream>>>(
        a, b, aPacked, bPacked, ringBuf, c, tiling);
}
