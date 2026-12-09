/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cstdint>

#include "ssyrkx_kernel.h"
#include "ssyrkx_tiling_data.h"

#include "kernel_operator.h"

using namespace AscendC;

namespace {
constexpr uint32_t SSYRKX_THINK_STORAGE_BYTES = 188416U;
constexpr uint32_t SSYRKX_THINK_NUM_SLOTS = 5U;
constexpr uint32_t SSYRKX_THINK_CBUF_BASE = 19648U;   // % 128 == 64 (+256B mod 512B, BG1)
constexpr uint32_t SSYRKX_THINK_CBUF_STRIDE = 4736U;  // % 128 == 0; 5*4736 ends at 43328 <= 47104
constexpr uint32_t SSYRKX_THINK_CBUF_USABLE = 4672U;  // 4736 - 64 (for bgShift) >= 2*2304
constexpr uint32_t SSYRKX_THINK_RAWA_BASE =
    SSYRKX_THINK_CBUF_BASE + 2U * SSYRKX_THINK_CBUF_STRIDE; // 29120 (17984 floats free)

__aicore__ __attribute__((always_inline)) inline uint32_t ThinKAlignUp(uint32_t v, uint32_t a)
{
    if (a == 0U) {
        return v;
    }
    return ((v + a - 1U) / a) * a;
}

__aicore__ __attribute__((always_inline)) inline TEventID ThinKSlotEv(uint32_t s)
{
    if (s == 0U) {
        return EVENT_ID0;
    }
    if (s == 1U) {
        return EVENT_ID1;
    }
    if (s == 2U) {
        return EVENT_ID2;
    }
    if (s == 3U) {
        return EVENT_ID3;
    }
    return EVENT_ID4;
}

__aicore__ __attribute__((always_inline)) inline uint32_t NextThinKSlot(uint32_t s)
{
    const uint32_t nxt = s + 1U;
    return (nxt == SSYRKX_THINK_NUM_SLOTS) ? 0U : nxt;
}

struct ThinKBandReg {
    uint32_t c0;
    uint32_t cw;
    uint32_t bStride;
    uint32_t cornerRow0;
    uint32_t cornerLen;
    uint32_t r0;
    uint32_t rw;
    uint32_t cRowStride;
    uint32_t bgShift;
    uint32_t repTimes;
    uint32_t bcMax;
    uint32_t nBat;
    uint16_t ubGapBlocks;
};

struct ThinKCornerState {
    bool hasC0;
    bool hasC1;
    bool c0Issued;
    bool c1Issued;
    bool c1OrigIssued;
    uint32_t c0Slot;
    uint32_t c1Slot;
    uint32_t c1OrigSlot;
};

template <bool IS_UPPER, bool IS_TRANS>
__aicore__ __attribute__((always_inline)) inline ThinKBandReg MakeThinKBandReg(
    uint32_t bId, uint32_t totalBands, const SsyrkxDirectTilingData& t)
{
    ThinKBandReg bd{};
    const uint32_t safeBands = (totalBands > 0U) ? totalBands : 1U;
    const uint32_t c0 = static_cast<uint32_t>((static_cast<uint64_t>(bId) * t.n) / safeBands);
    const uint32_t c1 = static_cast<uint32_t>((static_cast<uint64_t>(bId + 1U) * t.n) / safeBands);
    const uint32_t cw = (c1 > c0) ? (c1 - c0) : 0U;
    const uint32_t c0Aligned = c0 & ~7U;
    bd.c0 = c0;
    bd.cw = cw;
    bd.bStride = IS_TRANS ? ((t.ldb == t.k) ? t.k : 8U) : 40U;
    bd.cornerRow0 = c0Aligned;
    if (cw == 0U) {
        return bd;
    }
    if constexpr (IS_UPPER) {
        bd.cornerLen = c1 - c0Aligned;
        bd.r0 = 0U;
        bd.rw = c0Aligned;
    } else {
        const uint32_t rSplitRaw = ThinKAlignUp(c1, 64U);
        const uint32_t rSplit = (rSplitRaw < t.n) ? rSplitRaw : t.n;
        bd.cornerLen = rSplit - c0Aligned;
        bd.r0 = rSplit;
        bd.rw = (t.n > rSplit) ? (t.n - rSplit) : 0U;
    }
    if (bd.rw > 0U) {
        bd.cRowStride = ThinKAlignUp(bd.rw, 128U);
        const uint32_t rowPad8 = ThinKAlignUp(bd.rw, 8U);
        bd.ubGapBlocks = static_cast<uint16_t>((bd.cRowStride - rowPad8) / 8U);
        bd.bgShift = (bd.r0 + 32U) & 64U;
        bd.repTimes = (bd.rw + 63U) >> 6U;
        uint32_t bcMax = SSYRKX_THINK_CBUF_USABLE / bd.cRowStride;
        bcMax = (bcMax == 0U) ? 1U : bcMax;
        const uint32_t cap = (bd.rw <= 512U) ? 8U : ((bd.rw <= 1152U) ? 4U : 2U);
        bd.bcMax = (bcMax > cap) ? cap : bcMax;
        bd.nBat = (cw + bd.bcMax - 1U) / bd.bcMax;
    }
    return bd;
}

__aicore__ __attribute__((always_inline)) inline void IssueThinKMte2Direct(
    const GlobalTensor<float>& cGm, const LocalTensor<float>& storage,
    const ThinKBandReg& bd, uint32_t locIdx, uint32_t slot, uint32_t ldc,
    const DataCopyPadExtParams<float>& padNoZero)
{
    const uint32_t cOff = locIdx * bd.bcMax;
    const uint32_t bc = (cOff + bd.bcMax > bd.cw) ? (bd.cw - cOff) : bd.bcMax;
    const TEventID ev = ThinKSlotEv(slot);
    const uint64_t gmOff = static_cast<uint64_t>(bd.c0 + cOff) * ldc + bd.r0;
    const DataCopyExtParams cIn{
        static_cast<uint16_t>(bc), bd.rw * static_cast<uint32_t>(sizeof(float)),
        (ldc - bd.rw) * static_cast<uint32_t>(sizeof(float)), bd.ubGapBlocks, 0U};
    LocalTensor<float> cSlot = storage[SSYRKX_THINK_CBUF_BASE + slot * SSYRKX_THINK_CBUF_STRIDE + bd.bgShift];
    WaitFlag<HardEvent::MTE3_MTE2>(ev);
    DataCopyPad(cSlot, cGm[gmOff], cIn, padNoZero);
    SetFlag<HardEvent::MTE2_V>(ev);
}

__aicore__ __attribute__((always_inline)) inline void IssueThinKBatchPair(
    const GlobalTensor<float>& cGm, const LocalTensor<float>& storage,
    const ThinKBandReg& bd0, const ThinKBandReg& bd1, uint32_t b, uint32_t slot,
    uint32_t ldc, const DataCopyPadExtParams<float>& padNoZero)
{
    if (b < bd0.nBat) {
        IssueThinKMte2Direct(cGm, storage, bd0, b, slot, ldc, padNoZero);
    } else {
        IssueThinKMte2Direct(cGm, storage, bd1, b - bd0.nBat, slot, ldc, padNoZero);
    }
}

template <bool IS_TRANS>
__aicore__ __attribute__((always_inline)) inline uint32_t LoadThinKBandB(
    const GlobalTensor<float>& bGm, const LocalTensor<float>& bDst,
    const ThinKBandReg& bd, const SsyrkxDirectTilingData& t, uint64_t bTotalElems,
    const DataCopyPadExtParams<float>& padNoZero)
{
    uint32_t shiftPack = 0U;
    if (bd.cw == 0U) {
        return shiftPack;
    }
    if constexpr (IS_TRANS) {
        if (t.ldb == t.k) {
            const DataCopyExtParams bIn{1U, bd.cw * t.k * static_cast<uint32_t>(sizeof(float)), 0U, 0U, 0U};
            DataCopyPad(bDst, bGm[static_cast<uint64_t>(bd.c0) * t.ldb], bIn, padNoZero);
        } else {
            const DataCopyExtParams bIn{
                static_cast<uint16_t>(bd.cw), t.k * static_cast<uint32_t>(sizeof(float)),
                (t.ldb - t.k) * static_cast<uint32_t>(sizeof(float)), 0U, 0U};
            DataCopyPad(bDst, bGm[static_cast<uint64_t>(bd.c0) * t.ldb], bIn, padNoZero);
        }
        return shiftPack;
    }
    for (uint32_t p = 0U; p < t.k; ++p) {
        const uint64_t off = static_cast<uint64_t>(p) * t.ldb + bd.c0;
        const uint64_t alignedOff = off & ~7ULL;
        const uint32_t sh = static_cast<uint32_t>(off & 7ULL);
        const uint32_t len8 = ThinKAlignUp(bd.cw + sh, 8U);
        if (alignedOff + len8 <= bTotalElems) {
            DataCopy(bDst[p * 40U], bGm[alignedOff], len8);
            shiftPack |= (sh << (p * 4U));
        } else {
            const DataCopyExtParams bIn{1U, bd.cw * static_cast<uint32_t>(sizeof(float)), 0U, 0U, 0U};
            DataCopyPad(bDst[p * 40U], bGm[off], bIn, padNoZero);
        }
    }
    return shiftPack;
}

template <bool IS_UPPER>
__aicore__ __attribute__((always_inline)) inline void FillThinKCornerMask(
    const LocalTensor<uint8_t>& cMask, const ThinKBandReg& bd)
{
    if (bd.cw == 0U || bd.cornerLen == 0U) {
        return;
    }
    auto maskU64 = cMask.ReinterpretCast<uint64_t>();
    if constexpr (IS_UPPER) {
        for (uint32_t g = 0U; g < bd.cw; ++g) {
            const uint32_t validLen = (bd.c0 + g + 1U) - bd.cornerRow0;
            const uint64_t m = (validLen >= 64U) ? ~0ULL : ((1ULL << validLen) - 1ULL);
            maskU64.SetValue(g, m);
        }
    } else {
        for (uint32_t g = 0U; g < bd.cw; ++g) {
            const uint32_t rOff = (bd.c0 + g) - bd.cornerRow0;
            const uint64_t mLo = (rOff >= 64U) ? 0ULL : ((~0ULL) << rOff);
            maskU64.SetValue(2U * g, mLo);
            maskU64.SetValue(2U * g + 1U, ~0ULL);
        }
    }
}

template <bool IS_UPPER>
__aicore__ __attribute__((always_inline)) inline void IssueThinKCornerMte2(
    const GlobalTensor<float>& cGm, const LocalTensor<float>& storage,
    const LocalTensor<float>& cOrigDst, const ThinKBandReg& bd, uint32_t slotC,
    bool loadOrigNow, uint32_t ldc, const DataCopyPadExtParams<float>& padNoZero)
{
    constexpr uint32_t C_STRIDE = IS_UPPER ? 64U : 128U;
    const TEventID ev = ThinKSlotEv(slotC);
    const uint32_t cbg = (bd.cornerRow0 + 32U) & 64U;
    LocalTensor<float> cSlot = storage[SSYRKX_THINK_CBUF_BASE + slotC * SSYRKX_THINK_CBUF_STRIDE + cbg];
    const uint32_t rowPad8 = ThinKAlignUp(bd.cornerLen, 8U);
    const uint16_t ubGapBlocks = static_cast<uint16_t>((C_STRIDE - rowPad8) / 8U);
    const uint64_t cCornerOff = static_cast<uint64_t>(bd.c0) * ldc + bd.cornerRow0;
    const DataCopyExtParams cIn{
        static_cast<uint16_t>(bd.cw), bd.cornerLen * static_cast<uint32_t>(sizeof(float)),
        (ldc - bd.cornerLen) * static_cast<uint32_t>(sizeof(float)), ubGapBlocks, 0U};

    WaitFlag<HardEvent::MTE3_MTE2>(ev);
    DataCopyPad(cSlot, cGm[cCornerOff], cIn, padNoZero);
    if (loadOrigNow) {
        DataCopyPad(cOrigDst, cGm[cCornerOff], cIn, padNoZero);
        SetFlag<HardEvent::MTE2_V>(ev);
    }
}

template <bool IS_UPPER, bool IS_TRANS>
__aicore__ __attribute__((always_inline)) inline void AccumThinKCornerKLoop(
    const LocalTensor<float>& cSlot, const LocalTensor<float>& aTile,
    const LocalTensor<float>& bSrcOrCorner, const LocalTensor<float>& bBcast,
    const LocalTensor<float>& tmpCorner, const ThinKBandReg& bd,
    uint32_t bShiftPack, bool maskReady, uint32_t aRowPad, uint32_t k)
{
    const uint8_t cwRep = static_cast<uint8_t>(bd.cw);
    const BrcbRepeatParams brcbParams{1U, 8U};
    const BinaryRepeatParams mulParams{1U, 1U, 0U, 8U, 0U, 1U};
    const BinaryRepeatParams addParams{1U, 1U, 1U, IS_UPPER ? 8U : 16U, IS_UPPER ? 8U : 16U, 8U};

    for (uint32_t p = 0U; p < k; ++p) {
        LocalTensor<float> aSlice = aTile[p * aRowPad + bd.cornerRow0];
        uint32_t bcastOff = 0U;
        if constexpr (IS_TRANS) {
            const uint8_t brcbRep = static_cast<uint8_t>((bd.cw + 7U) >> 3U);
            Brcb(bBcast, bSrcOrCorner[p * 32U], brcbRep, brcbParams);
        } else {
            const uint32_t sh = (bShiftPack >> (p * 4U)) & 7U;
            const uint8_t brcbRep = static_cast<uint8_t>((bd.cw + sh + 7U) >> 3U);
            Brcb(bBcast, bSrcOrCorner[p * 40U], brcbRep, brcbParams);
            bcastOff = sh * 8U;
        }
        PipeBarrier<PIPE_V>();
        if (!maskReady && p == 0U) {
            Mul<float, true>(tmpCorner, aSlice, bBcast[bcastOff], 64ULL, cwRep, mulParams);
        } else {
            Mul<float, false>(tmpCorner, aSlice, bBcast[bcastOff], 64ULL, cwRep, mulParams);
        }
        PipeBarrier<PIPE_V>();
        Add<float, false>(cSlot, cSlot, tmpCorner, 64ULL, cwRep, addParams);
        PipeBarrier<PIPE_V>();
        if constexpr (!IS_UPPER) {
            Mul<float, false>(tmpCorner, aSlice[64U], bBcast[bcastOff], 64ULL, cwRep, mulParams);
            PipeBarrier<PIPE_V>();
            Add<float, false>(cSlot[64U], cSlot[64U], tmpCorner, 64ULL, cwRep, addParams);
            PipeBarrier<PIPE_V>();
        }
    }
}

template <bool IS_UPPER, bool IS_TRANS>
__aicore__ __attribute__((always_inline)) inline void ComputeThinKCornerOne(
    const GlobalTensor<float>& cGm, const LocalTensor<float>& storage,
    const LocalTensor<float>& aTile, const LocalTensor<float>& bSrcOrCorner,
    const LocalTensor<uint8_t>& cMask, const LocalTensor<float>& cOrigCorner,
    const LocalTensor<float>& bBcast, const LocalTensor<float>& tmpCorner,
    const ThinKBandReg& bd, uint32_t bShiftPack, uint32_t slotC, bool needWaitAndLoadOrig, bool setOrigFree,
    bool maskReady, uint32_t aRowPad, const SsyrkxDirectTilingData& t,
    const DataCopyPadExtParams<float>& padNoZero)
{
    constexpr uint32_t C_STRIDE = IS_UPPER ? 64U : 128U;
    const TEventID ev = ThinKSlotEv(slotC);
    const uint32_t cbg = (bd.cornerRow0 + 32U) & 64U;
    LocalTensor<float> cSlot = storage[SSYRKX_THINK_CBUF_BASE + slotC * SSYRKX_THINK_CBUF_STRIDE + cbg];
    const uint32_t rowPad8 = ThinKAlignUp(bd.cornerLen, 8U);
    const uint16_t ubGapBlocks = static_cast<uint16_t>((C_STRIDE - rowPad8) / 8U);
    const uint64_t cCornerOff = static_cast<uint64_t>(bd.c0) * t.ldc + bd.cornerRow0;

    if (needWaitAndLoadOrig) {
        const DataCopyExtParams cIn{
            static_cast<uint16_t>(bd.cw), bd.cornerLen * static_cast<uint32_t>(sizeof(float)),
            (t.ldc - bd.cornerLen) * static_cast<uint32_t>(sizeof(float)), ubGapBlocks, 0U};
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID6);
        DataCopyPad(cOrigCorner, cGm[cCornerOff], cIn, padNoZero);
        SetFlag<HardEvent::MTE2_V>(ev);
    }

    WaitFlag<HardEvent::MTE2_V>(ev);
    AccumThinKCornerKLoop<IS_UPPER, IS_TRANS>(
        cSlot, aTile, bSrcOrCorner, bBcast, tmpCorner, bd, bShiftPack, maskReady, aRowPad, t.k);

    const BinaryRepeatParams selParams{1U, 1U, 1U, 8U, 8U, 8U};
    const uint8_t selRep = static_cast<uint8_t>(IS_UPPER ? bd.cw : (2U * bd.cw));
    Select<float, uint8_t, false>(
        cSlot, cMask, cSlot, cOrigCorner, SELMODE::VSEL_TENSOR_TENSOR_MODE, 64ULL, selRep, selParams);
    if (setOrigFree) {
        SetFlag<HardEvent::V_MTE2>(EVENT_ID6);
    }
    SetFlag<HardEvent::V_MTE3>(ev);
    WaitFlag<HardEvent::V_MTE3>(ev);
    const DataCopyExtParams cOut{
        static_cast<uint16_t>(bd.cw), bd.cornerLen * static_cast<uint32_t>(sizeof(float)),
        ubGapBlocks, (t.ldc - bd.cornerLen) * static_cast<uint32_t>(sizeof(float)), 0U};
    DataCopyPad(cGm[cCornerOff], cSlot, cOut);
    SetFlag<HardEvent::MTE3_MTE2>(ev);
}

__aicore__ __attribute__((always_inline)) inline void CopyRawACompact(
    const LocalTensor<float>& rawABuf, const GlobalTensor<float>& aGm, uint32_t rawElems,
    const DataCopyPadExtParams<float>& padNoZero)
{
    if ((rawElems & 7U) == 0U) {
        DataCopy(rawABuf, aGm[0U], rawElems);
    } else {
        const DataCopyExtParams inA{1U, rawElems * static_cast<uint32_t>(sizeof(float)), 0U, 0U, 0U};
        DataCopyPad(rawABuf, aGm[0U], inA, padNoZero);
    }
}

__aicore__ __attribute__((always_inline)) inline uint32_t PreIssueEarlyTwoBatches(
    const GlobalTensor<float>& cGm, const LocalTensor<float>& storage,
    const ThinKBandReg& bd0, const ThinKBandReg& bd1, uint32_t numBatches,
    uint32_t ldc, const DataCopyPadExtParams<float>& padNoZero)
{
    const uint32_t earlyPref = (numBatches < 2U) ? numBatches : 2U;
    for (uint32_t b = 0U; b < earlyPref; ++b) {
        IssueThinKBatchPair(cGm, storage, bd0, bd1, b, b, ldc, padNoZero);
    }
    return earlyPref;
}

__aicore__ __attribute__((always_inline)) inline uint32_t LoadThinKATrans(
    const GlobalTensor<float>& aGm, const GlobalTensor<float>& cGm,
    const LocalTensor<float>& storage, const LocalTensor<float>& aTile,
    const LocalTensor<int32_t>& idxI32, const ThinKBandReg& bd0, const ThinKBandReg& bd1,
    uint32_t numBatches, uint32_t aRowPad, uint32_t nPad8, const SsyrkxDirectTilingData& t,
    const DataCopyPadExtParams<float>& padNoZero)
{
    const bool compactA = (t.lda == t.k);
    LocalTensor<float> rawABuf = storage[compactA ? SSYRKX_THINK_RAWA_BASE : SSYRKX_THINK_CBUF_BASE];
    const uint32_t aInStride = compactA ? t.k : 8U;
    if (compactA) {
        CopyRawACompact(rawABuf, aGm, t.n * t.k, padNoZero);
    } else {
        const uint8_t kRightPad = static_cast<uint8_t>(8U - t.k);
        const DataCopyPadExtParams<float> kPadParams{true, 0U, kRightPad, 0.0F};
        const DataCopyExtParams inA{
            static_cast<uint16_t>(t.n), t.k * static_cast<uint32_t>(sizeof(float)),
            (t.lda - t.k) * static_cast<uint32_t>(sizeof(float)), 0U, 0U};
        DataCopyPad(rawABuf, aGm[0U], inA, kPadParams);
    }
    SetFlag<HardEvent::MTE2_V>(EVENT_ID6);

    uint32_t preIssued = 0U;
    if (compactA) {
        preIssued = PreIssueEarlyTwoBatches(cGm, storage, bd0, bd1, numBatches, t.ldc, padNoZero);
    }
    CreateVecIndex(idxI32, 0, nPad8);
    PipeBarrier<PIPE_V>();
    Muls(idxI32, idxI32, static_cast<int32_t>(aInStride * static_cast<uint32_t>(sizeof(float))), nPad8);
    PipeBarrier<PIPE_V>();

    WaitFlag<HardEvent::MTE2_V>(EVENT_ID6);
    auto idxU32 = idxI32.ReinterpretCast<uint32_t>();
    for (uint32_t p = 0U; p < t.k; ++p) {
        Gather(aTile[p * aRowPad], rawABuf, idxU32, p * static_cast<uint32_t>(sizeof(float)), t.n);
    }
    SetFlag<HardEvent::V_MTE2>(EVENT_ID6);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID6);
    return preIssued;
}

__aicore__ __attribute__((always_inline)) inline uint32_t LoadThinKANoTrans(
    const GlobalTensor<float>& aGm, const GlobalTensor<float>& cGm,
    const LocalTensor<float>& storage, const LocalTensor<float>& aTile,
    const LocalTensor<int32_t>& idxI32, const ThinKBandReg& bd0, const ThinKBandReg& bd1,
    uint32_t numBatches, uint32_t aRowPad, uint32_t nPad8, const SsyrkxDirectTilingData& t,
    const DataCopyPadExtParams<float>& padNoZero)
{
    if (t.lda != t.n) {
        const uint16_t ubGapBlocksA = static_cast<uint16_t>((aRowPad - nPad8) / 8U);
        const DataCopyExtParams inA{
            static_cast<uint16_t>(t.k), t.n * static_cast<uint32_t>(sizeof(float)),
            (t.lda - t.n) * static_cast<uint32_t>(sizeof(float)), ubGapBlocksA, 0U};
        DataCopyPad(aTile, aGm[0U], inA, padNoZero);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID6);
        return 0U;
    }

    LocalTensor<float> rawABuf = storage[SSYRKX_THINK_RAWA_BASE];
    CopyRawACompact(rawABuf, aGm, t.n * t.k, padNoZero);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID6);
    const uint32_t preIssued = PreIssueEarlyTwoBatches(cGm, storage, bd0, bd1, numBatches, t.ldc, padNoZero);

    if (((t.n & 7U) != 0U) && (t.k > 1U)) {
        CreateVecIndex(idxI32, 0, nPad8);
        PipeBarrier<PIPE_V>();
        Muls(idxI32, idxI32, static_cast<int32_t>(sizeof(float)), nPad8);
        PipeBarrier<PIPE_V>();
    }
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID6);
    auto idxU32 = idxI32.ReinterpretCast<uint32_t>();
    for (uint32_t p = 0U; p < t.k; ++p) {
        const uint32_t rawOff = p * t.n;
        const uint32_t rem = rawOff & 7U;
        if (rem == 0U) {
            Muls(aTile[p * aRowPad], rawABuf[rawOff], 1.0F, nPad8);
        } else {
            Gather(aTile[p * aRowPad], rawABuf[rawOff & ~7U], idxU32,
                   rem * static_cast<uint32_t>(sizeof(float)), t.n);
        }
    }
    SetFlag<HardEvent::V_MTE2>(EVENT_ID6);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID6);
    return preIssued;
}

__aicore__ __attribute__((always_inline)) inline void PrepareTransThinKBCorner(
    const LocalTensor<float>& storage, const LocalTensor<float>& bBuf0, const LocalTensor<float>& bBuf1,
    const LocalTensor<float>& bCorner0, const LocalTensor<float>& bCorner1,
    const ThinKBandReg& bd0, const ThinKBandReg& bd1, bool hasC0, bool hasC1, const SsyrkxDirectTilingData& t)
{
    LocalTensor<int32_t> idxBI32 = storage[46400U].ReinterpretCast<int32_t>();
    const uint32_t bInStride = (t.ldb == t.k) ? t.k : 8U;
    CreateVecIndex(idxBI32, 0, 32U);
    PipeBarrier<PIPE_V>();
    Muls(idxBI32, idxBI32, static_cast<int32_t>(bInStride * static_cast<uint32_t>(sizeof(float))), 32U);
    PipeBarrier<PIPE_V>();
    auto idxBU32 = idxBI32.ReinterpretCast<uint32_t>();
    if (hasC0) {
        for (uint32_t p = 0U; p < t.k; ++p) {
            Gather(bCorner0[p * 32U], bBuf0, idxBU32, p * static_cast<uint32_t>(sizeof(float)), bd0.cw);
        }
    }
    if (hasC1) {
        for (uint32_t p = 0U; p < t.k; ++p) {
            Gather(bCorner1[p * 32U], bBuf1, idxBU32, p * static_cast<uint32_t>(sizeof(float)), bd1.cw);
        }
    }
}

template <bool IS_UPPER>
__aicore__ __attribute__((always_inline)) inline void IssueThinKLookaheadMte2(
    const GlobalTensor<float>& cGm, const LocalTensor<float>& storage,
    const LocalTensor<float>& cOrigCorner0, const LocalTensor<float>& cOrigCorner1,
    const ThinKBandReg& bd0, const ThinKBandReg& bd1, uint32_t nb, uint32_t numBatches,
    uint32_t& ns, ThinKCornerState& cs, uint32_t ldc, const DataCopyPadExtParams<float>& padNoZero)
{
    if (nb < numBatches) {
        IssueThinKBatchPair(cGm, storage, bd0, bd1, nb, ns, ldc, padNoZero);
        ns = NextThinKSlot(ns);
        return;
    }
    if (nb == numBatches && cs.hasC0 && !cs.c0Issued) {
        IssueThinKCornerMte2<IS_UPPER>(cGm, storage, cOrigCorner0, bd0, ns, true, ldc, padNoZero);
        cs.c0Slot = ns;
        cs.c0Issued = true;
        ns = NextThinKSlot(ns);
        return;
    }
    if (nb == numBatches + 1U && cs.hasC1 && !cs.c1Issued) {
        IssueThinKCornerMte2<IS_UPPER>(cGm, storage, cOrigCorner1, bd1, ns, IS_UPPER || !cs.hasC0, ldc, padNoZero);
        cs.c1Slot = ns;
        cs.c1Issued = true;
        ns = NextThinKSlot(ns);
        return;
    }
    if (!IS_UPPER && nb == numBatches + 2U && cs.hasC0 && cs.hasC1 && cs.c1Issued && !cs.c1OrigIssued) {
        const TEventID evOrig1 = ThinKSlotEv(ns);
        const uint32_t rowPad8 = ThinKAlignUp(bd1.cornerLen, 8U);
        const uint16_t ubGapBlocks = static_cast<uint16_t>((128U - rowPad8) / 8U);
        const uint64_t cCornerOff = static_cast<uint64_t>(bd1.c0) * ldc + bd1.cornerRow0;
        const DataCopyExtParams cIn{
            static_cast<uint16_t>(bd1.cw), bd1.cornerLen * static_cast<uint32_t>(sizeof(float)),
            (ldc - bd1.cornerLen) * static_cast<uint32_t>(sizeof(float)), ubGapBlocks, 0U};
        LocalTensor<float> origSlot = storage[SSYRKX_THINK_CBUF_BASE + ns * SSYRKX_THINK_CBUF_STRIDE];
        WaitFlag<HardEvent::MTE3_MTE2>(evOrig1);
        DataCopyPad(origSlot, cGm[cCornerOff], cIn, padNoZero);
        SetFlag<HardEvent::MTE2_V>(ThinKSlotEv(cs.c1Slot));
        cs.c1OrigSlot = ns;
        cs.c1OrigIssued = true;
        ns = NextThinKSlot(ns);
    }
}

template <bool IS_TRANS>
__aicore__ __attribute__((always_inline)) inline void ComputeThinKBatchFirst(
    const LocalTensor<float>& cSlot, const LocalTensor<float>& aTile, const LocalTensor<float>& bSrc,
    const ThinKBandReg& bd, uint32_t bShiftPack, uint32_t cOff, uint32_t bc, uint32_t aRowPad, uint32_t k)
{
    const UnaryRepeatParams axpyRep{1U, 1U, 8U, 8U};
    const uint8_t rep = static_cast<uint8_t>(bd.repTimes);
    LocalTensor<float> aSlice0 = aTile[bd.r0];
    const uint32_t bIdx0 = IS_TRANS ? (cOff * bd.bStride) : ((bShiftPack & 7U) + cOff);
    Axpy<float, float, true>(cSlot, aSlice0, bSrc.GetValue(bIdx0), 64ULL, rep, axpyRep);
    for (uint32_t g = 1U; g < bc; ++g) {
        const float bVal = IS_TRANS ? bSrc.GetValue((cOff + g) * bd.bStride) : bSrc.GetValue(bIdx0 + g);
        Axpy<float, float, false>(cSlot[g * bd.cRowStride], aSlice0, bVal, 64ULL, rep, axpyRep);
    }
    for (uint32_t p = 1U; p < k; ++p) {
        PipeBarrier<PIPE_V>();
        LocalTensor<float> aSlice = aTile[p * aRowPad + bd.r0];
        const uint32_t bRowBase = IS_TRANS ? p : (p * 40U + ((bShiftPack >> (p * 4U)) & 7U) + cOff);
        for (uint32_t g = 0U; g < bc; ++g) {
            const float bVal = IS_TRANS ? bSrc.GetValue((cOff + g) * bd.bStride + p) : bSrc.GetValue(bRowBase + g);
            Axpy<float, float, false>(cSlot[g * bd.cRowStride], aSlice, bVal, 64ULL, rep, axpyRep);
        }
    }
}

template <bool IS_TRANS>
__aicore__ __attribute__((always_inline)) inline void ComputeThinKBatchUnrolled2(
    const LocalTensor<float>& cSlot, const LocalTensor<float>& aTile, const LocalTensor<float>& bSrc,
    const ThinKBandReg& bd, uint32_t bShiftPack, uint32_t cOff, uint32_t aRowPad, uint32_t k)
{
    const UnaryRepeatParams axpyRep{1U, 1U, 8U, 8U};
    const uint8_t rep = static_cast<uint8_t>(bd.repTimes);
    LocalTensor<float> cSlot1 = cSlot[bd.cRowStride];
    const uint32_t bOff0T = cOff * bd.bStride;
    const uint32_t bOff1T = bOff0T + bd.bStride;
    for (uint32_t p = 0U; p < k; ++p) {
        if (p > 0U) {
            PipeBarrier<PIPE_V>();
        }
        LocalTensor<float> aSlice = aTile[p * aRowPad + bd.r0];
        const uint32_t bRowBase = p * 40U + ((bShiftPack >> (p * 4U)) & 7U) + cOff;
        const float bv0 = IS_TRANS ? bSrc.GetValue(bOff0T + p) : bSrc.GetValue(bRowBase);
        const float bv1 = IS_TRANS ? bSrc.GetValue(bOff1T + p) : bSrc.GetValue(bRowBase + 1U);
        Axpy<float, float, false>(cSlot, aSlice, bv0, 64ULL, rep, axpyRep);
        Axpy<float, float, false>(cSlot1, aSlice, bv1, 64ULL, rep, axpyRep);
    }
}

template <bool IS_TRANS>
__aicore__ __attribute__((always_inline)) inline void ComputeThinKBatchUnrolled4(
    const LocalTensor<float>& cSlot, const LocalTensor<float>& aTile, const LocalTensor<float>& bSrc,
    const ThinKBandReg& bd, uint32_t bShiftPack, uint32_t cOff, uint32_t aRowPad, uint32_t k)
{
    const UnaryRepeatParams axpyRep{1U, 1U, 8U, 8U};
    const uint8_t rep = static_cast<uint8_t>(bd.repTimes);
    LocalTensor<float> cSlot1 = cSlot[bd.cRowStride];
    LocalTensor<float> cSlot2 = cSlot[2U * bd.cRowStride];
    LocalTensor<float> cSlot3 = cSlot[3U * bd.cRowStride];
    const uint32_t bOff0T = cOff * bd.bStride;
    for (uint32_t p = 0U; p < k; ++p) {
        if (p > 0U) {
            PipeBarrier<PIPE_V>();
        }
        LocalTensor<float> aSlice = aTile[p * aRowPad + bd.r0];
        const uint32_t bRowBase = p * 40U + ((bShiftPack >> (p * 4U)) & 7U) + cOff;
        const float bv0 = IS_TRANS ? bSrc.GetValue(bOff0T + p) : bSrc.GetValue(bRowBase);
        const float bv1 = IS_TRANS ? bSrc.GetValue(bOff0T + bd.bStride + p) : bSrc.GetValue(bRowBase + 1U);
        const float bv2 = IS_TRANS ? bSrc.GetValue(bOff0T + 2U * bd.bStride + p) : bSrc.GetValue(bRowBase + 2U);
        const float bv3 = IS_TRANS ? bSrc.GetValue(bOff0T + 3U * bd.bStride + p) : bSrc.GetValue(bRowBase + 3U);
        Axpy<float, float, false>(cSlot, aSlice, bv0, 64ULL, rep, axpyRep);
        Axpy<float, float, false>(cSlot1, aSlice, bv1, 64ULL, rep, axpyRep);
        Axpy<float, float, false>(cSlot2, aSlice, bv2, 64ULL, rep, axpyRep);
        Axpy<float, float, false>(cSlot3, aSlice, bv3, 64ULL, rep, axpyRep);
    }
}

template <bool IS_TRANS>
__aicore__ __attribute__((always_inline)) inline void ComputeThinKBatchGeneric(
    const LocalTensor<float>& cSlot, const LocalTensor<float>& aTile, const LocalTensor<float>& bSrc,
    const ThinKBandReg& bd, uint32_t bShiftPack, uint32_t cOff, uint32_t bc, uint32_t aRowPad, uint32_t k)
{
    const UnaryRepeatParams axpyRep{1U, 1U, 8U, 8U};
    const uint8_t rep = static_cast<uint8_t>(bd.repTimes);
    for (uint32_t p = 0U; p < k; ++p) {
        if (p > 0U) {
            PipeBarrier<PIPE_V>();
        }
        LocalTensor<float> aSlice = aTile[p * aRowPad + bd.r0];
        const uint32_t bRowBase = p * 40U + ((bShiftPack >> (p * 4U)) & 7U) + cOff;
        for (uint32_t g = 0U; g < bc; ++g) {
            const float bVal = IS_TRANS ? bSrc.GetValue((cOff + g) * bd.bStride + p) : bSrc.GetValue(bRowBase + g);
            Axpy<float, float, false>(cSlot[g * bd.cRowStride], aSlice, bVal, 64ULL, rep, axpyRep);
        }
    }
}

template <bool IS_TRANS>
__aicore__ __attribute__((always_inline)) inline void ExecuteThinKBatch(
    const GlobalTensor<float>& cGm, const LocalTensor<float>& storage,
    const LocalTensor<float>& aTile, const LocalTensor<float>& bSrc,
    const ThinKBandReg& bd, uint32_t bShiftPack, uint32_t b, uint32_t locIdx,
    uint32_t slot, uint32_t aRowPad, const SsyrkxDirectTilingData& t)
{
    const uint32_t cOff = locIdx * bd.bcMax;
    const uint32_t bc = (cOff + bd.bcMax > bd.cw) ? (bd.cw - cOff) : bd.bcMax;
    const TEventID ev = ThinKSlotEv(slot);
    LocalTensor<float> cSlot = storage[SSYRKX_THINK_CBUF_BASE + slot * SSYRKX_THINK_CBUF_STRIDE + bd.bgShift];

    WaitFlag<HardEvent::MTE2_V>(ev);
    if (b == 0U) {
        ComputeThinKBatchFirst<IS_TRANS>(cSlot, aTile, bSrc, bd, bShiftPack, cOff, bc, aRowPad, t.k);
    } else if (bc == 2U) {
        ComputeThinKBatchUnrolled2<IS_TRANS>(cSlot, aTile, bSrc, bd, bShiftPack, cOff, aRowPad, t.k);
    } else if (bc == 4U) {
        ComputeThinKBatchUnrolled4<IS_TRANS>(cSlot, aTile, bSrc, bd, bShiftPack, cOff, aRowPad, t.k);
    } else {
        ComputeThinKBatchGeneric<IS_TRANS>(cSlot, aTile, bSrc, bd, bShiftPack, cOff, bc, aRowPad, t.k);
    }
    SetFlag<HardEvent::V_MTE3>(ev);
    WaitFlag<HardEvent::V_MTE3>(ev);
    const uint64_t gmOff = static_cast<uint64_t>(bd.c0 + cOff) * t.ldc + bd.r0;
    const DataCopyExtParams cOut{
        static_cast<uint16_t>(bc), bd.rw * static_cast<uint32_t>(sizeof(float)),
        bd.ubGapBlocks, (t.ldc - bd.rw) * static_cast<uint32_t>(sizeof(float)), 0U};
    DataCopyPad(cGm[gmOff], cSlot, cOut);
    SetFlag<HardEvent::MTE3_MTE2>(ev);
}

template <bool IS_UPPER, bool IS_TRANS>
__aicore__ __attribute__((always_inline)) inline void FinalizeThinKCorners(
    const GlobalTensor<float>& cGm, const LocalTensor<float>& storage,
    const LocalTensor<float>& aTile, const LocalTensor<float>& bBuf0, const LocalTensor<float>& bBuf1,
    const LocalTensor<float>& bCorner0, const LocalTensor<float>& bCorner1,
    const LocalTensor<uint8_t>& cornerMask0, const LocalTensor<uint8_t>& cornerMask1,
    const LocalTensor<float>& cOrigCorner0, const LocalTensor<float>& cOrigCorner1,
    const ThinKBandReg& bd0, const ThinKBandReg& bd1, uint32_t bShift0, uint32_t bShift1,
    uint32_t numBatches, uint32_t s, ThinKCornerState& cs, uint32_t aRowPad,
    const SsyrkxDirectTilingData& t, const DataCopyPadExtParams<float>& padNoZero)
{
    WaitFlag<HardEvent::S_V>(EVENT_ID7);
    LocalTensor<float> bBcast = storage[43968U];
    LocalTensor<float> tmpCorner = storage[44352U];
    const bool maskReady = (numBatches > 0U);
    if (cs.hasC0) {
        if (!cs.c0Issued) {
            IssueThinKCornerMte2<IS_UPPER>(cGm, storage, cOrigCorner0, bd0, s, true, t.ldc, padNoZero);
            cs.c0Slot = s;
            s = NextThinKSlot(s);
        }
        ComputeThinKCornerOne<IS_UPPER, IS_TRANS>(
            cGm, storage, aTile, IS_TRANS ? bCorner0 : bBuf0, cornerMask0, cOrigCorner0, bBcast, tmpCorner,
            bd0, bShift0, cs.c0Slot, false, (!IS_UPPER && cs.hasC1 && !cs.c1OrigIssued),
            maskReady, aRowPad, t, padNoZero);
    }
    if (cs.hasC1) {
        const bool loadOrigNow = IS_UPPER || !cs.hasC0;
        if (!cs.c1Issued) {
            IssueThinKCornerMte2<IS_UPPER>(cGm, storage, cOrigCorner1, bd1, s, loadOrigNow, t.ldc, padNoZero);
            cs.c1Slot = s;
        }
        LocalTensor<float> c1OrigBuf = cs.c1OrigIssued
            ? storage[SSYRKX_THINK_CBUF_BASE + cs.c1OrigSlot * SSYRKX_THINK_CBUF_STRIDE]
            : cOrigCorner1;
        ComputeThinKCornerOne<IS_UPPER, IS_TRANS>(
            cGm, storage, aTile, IS_TRANS ? bCorner1 : bBuf1, cornerMask1, c1OrigBuf, bBcast, tmpCorner,
            bd1, bShift1, cs.c1Slot, (!loadOrigNow && !cs.c1OrigIssued), false,
            maskReady || cs.hasC0, aRowPad, t, padNoZero);
        if (cs.c1OrigIssued) {
            const TEventID evOrig1 = ThinKSlotEv(cs.c1OrigSlot);
            SetFlag<HardEvent::V_MTE3>(evOrig1);
            WaitFlag<HardEvent::V_MTE3>(evOrig1);
            SetFlag<HardEvent::MTE3_MTE2>(evOrig1);
        }
    }
}

__aicore__ __attribute__((always_inline)) inline void InitThinKSlotEvents()
{
    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID2);
    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID3);
    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID4);
}

__aicore__ __attribute__((always_inline)) inline void DrainThinKSlotEvents()
{
    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID2);
    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID3);
    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID4);
}

template <bool IS_UPPER, bool IS_TRANS>
__aicore__ __attribute__((always_inline)) inline void RunThinKMainPipeline(
    const GlobalTensor<float>& cGm, const LocalTensor<float>& storage,
    const LocalTensor<float>& aTile, const LocalTensor<float>& bBuf0, const LocalTensor<float>& bBuf1,
    const LocalTensor<float>& bCorner0, const LocalTensor<float>& bCorner1,
    const LocalTensor<uint8_t>& cornerMask0, const LocalTensor<uint8_t>& cornerMask1,
    const ThinKBandReg& bd0, const ThinKBandReg& bd1, uint32_t bShift0, uint32_t bShift1,
    uint32_t numBatches, ThinKCornerState& cs, uint32_t aRowPad,
    const SsyrkxDirectTilingData& t, const DataCopyPadExtParams<float>& padNoZero)
{
    LocalTensor<float> cOrigCorner0 = storage[15232U];
    LocalTensor<float> cOrigCorner1 = IS_UPPER ? storage[17280U] : storage[15232U];
    uint32_t s = 0U;
    uint32_t ns = 4U;
    for (uint32_t b = 0U; b < numBatches; ++b) {
        IssueThinKLookaheadMte2<IS_UPPER>(
            cGm, storage, cOrigCorner0, cOrigCorner1, bd0, bd1, b + 4U, numBatches, ns, cs, t.ldc, padNoZero);
        const bool isB0 = (b < bd0.nBat);
        ExecuteThinKBatch<IS_TRANS>(
            cGm, storage, aTile, isB0 ? bBuf0 : bBuf1, isB0 ? bd0 : bd1,
            isB0 ? bShift0 : bShift1, b, isB0 ? b : (b - bd0.nBat), s, aRowPad, t);
        s = NextThinKSlot(s);
    }
    FinalizeThinKCorners<IS_UPPER, IS_TRANS>(
        cGm, storage, aTile, bBuf0, bBuf1, bCorner0, bCorner1, cornerMask0, cornerMask1,
        cOrigCorner0, cOrigCorner1, bd0, bd1, bShift0, bShift1, numBatches, s, cs, aRowPad, t, padNoZero);
    DrainThinKSlotEvents();
}

template <bool IS_UPPER, bool IS_TRANS>
__aicore__ __attribute__((always_inline)) inline void PrepareThinKStartup(
    const GlobalTensor<float>& aGm, const GlobalTensor<float>& bGm, const GlobalTensor<float>& cGm,
    const LocalTensor<float>& storage, const ThinKBandReg& bd0, const ThinKBandReg& bd1,
    uint32_t numBatches, uint32_t aRowPad, uint32_t nPad8, const SsyrkxDirectTilingData& t,
    const DataCopyPadExtParams<float>& padNoZero, uint32_t& bShift0, uint32_t& bShift1, ThinKCornerState& cs)
{
    const uint64_t bElems = static_cast<uint64_t>(t.k) * t.ldb;
    LocalTensor<float> aTile = storage[0U];
    LocalTensor<float> bBuf0 = storage[13952U];
    LocalTensor<float> bBuf1 = storage[14464U];
    bShift0 = LoadThinKBandB<IS_TRANS>(bGm, bBuf0, bd0, t, bElems, padNoZero);
    bShift1 = LoadThinKBandB<IS_TRANS>(bGm, bBuf1, bd1, t, bElems, padNoZero);
    SetFlag<HardEvent::MTE2_S>(EVENT_ID5);
    InitThinKSlotEvents();

    LocalTensor<int32_t> idxI32 = storage[15232U].ReinterpretCast<int32_t>();
    const uint32_t preIssued = IS_TRANS
        ? LoadThinKATrans(aGm, cGm, storage, aTile, idxI32, bd0, bd1, numBatches, aRowPad, nPad8, t, padNoZero)
        : LoadThinKANoTrans(aGm, cGm, storage, aTile, idxI32, bd0, bd1, numBatches, aRowPad, nPad8, t, padNoZero);

    const uint32_t prefTarget = (numBatches < 4U) ? numBatches : 4U;
    for (uint32_t b = preIssued; b < prefTarget; ++b) {
        IssueThinKBatchPair(cGm, storage, bd0, bd1, b, b, t.ldc, padNoZero);
    }

    cs = ThinKCornerState{
        bd0.cw > 0U && bd0.cornerLen > 0U, bd1.cw > 0U && bd1.cornerLen > 0U, false, false, false, 0U, 0U, 0U};
    FillThinKCornerMask<IS_UPPER>(storage[14976U].ReinterpretCast<uint8_t>(), bd0);
    FillThinKCornerMask<IS_UPPER>(storage[15104U].ReinterpretCast<uint8_t>(), bd1);
    SetFlag<HardEvent::S_V>(EVENT_ID7);

    if constexpr (IS_TRANS) {
        PrepareTransThinKBCorner(
            storage, bBuf0, bBuf1, storage[43392U], storage[43648U], bd0, bd1, cs.hasC0, cs.hasC1, t);
    } else if (t.lda != t.n) {
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID6);
    }
    WaitFlag<HardEvent::MTE2_S>(EVENT_ID5);
}

template <bool IS_UPPER, bool IS_TRANS>
__aicore__ inline void RunThinKAivFastT(
    GM_ADDR aAddr, GM_ADDR bAddr, GM_ADDR cAddr, const SsyrkxDirectTilingData& t)
{
    const uint32_t aivIdx = static_cast<uint32_t>(GetBlockIdx());
    const uint32_t totalBands = t.colBand;
    if (aivIdx >= (totalBands >> 1U)) {
        return;
    }

    GlobalTensor<float> aGm;
    GlobalTensor<float> bGm;
    GlobalTensor<float> cGm;
    aGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(aAddr));
    bGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(bAddr));
    cGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(cAddr));

    TPipe pipe;
    TBuf<TPosition::VECCALC> storageBuf;
    pipe.InitBuffer(storageBuf, SSYRKX_THINK_STORAGE_BYTES);
    LocalTensor<float> storage = storageBuf.Get<float>();

    const uint32_t bFirst = IS_UPPER ? aivIdx : (totalBands - 1U - aivIdx);
    const ThinKBandReg bd0 = MakeThinKBandReg<IS_UPPER, IS_TRANS>(bFirst, totalBands, t);
    const ThinKBandReg bd1 = MakeThinKBandReg<IS_UPPER, IS_TRANS>((totalBands - 1U) - bFirst, totalBands, t);
    const uint32_t numBatches = bd0.nBat + bd1.nBat;
    const DataCopyPadExtParams<float> padNoZero{false, 0U, 0U, 0.0F};
    const uint32_t aRowPad = ThinKAlignUp(t.n, 128U);
    const uint32_t nPad8 = ThinKAlignUp(t.n, 8U);

    uint32_t bShift0 = 0U;
    uint32_t bShift1 = 0U;
    ThinKCornerState cs{};
    PrepareThinKStartup<IS_UPPER, IS_TRANS>(
        aGm, bGm, cGm, storage, bd0, bd1, numBatches, aRowPad, nPad8, t, padNoZero, bShift0, bShift1, cs);
    RunThinKMainPipeline<IS_UPPER, IS_TRANS>(
        cGm, storage, storage[0U], storage[13952U], storage[14464U], storage[43392U], storage[43648U],
        storage[14976U].ReinterpretCast<uint8_t>(), storage[15104U].ReinterpretCast<uint8_t>(),
        bd0, bd1, bShift0, bShift1, numBatches, cs, aRowPad, t, padNoZero);
}
} // namespace

extern "C" __global__ __aicore__ void ssyrkx_thin_k_u_n_kernel(
    GM_ADDR aAddr, GM_ADDR bAddr, GM_ADDR cAddr, const SsyrkxDirectTilingData tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    RunThinKAivFastT<true, false>(aAddr, bAddr, cAddr, tiling);
}

extern "C" __global__ __aicore__ void ssyrkx_thin_k_u_t_kernel(
    GM_ADDR aAddr, GM_ADDR bAddr, GM_ADDR cAddr, const SsyrkxDirectTilingData tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    RunThinKAivFastT<true, true>(aAddr, bAddr, cAddr, tiling);
}

extern "C" __global__ __aicore__ void ssyrkx_thin_k_l_n_kernel(
    GM_ADDR aAddr, GM_ADDR bAddr, GM_ADDR cAddr, const SsyrkxDirectTilingData tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    RunThinKAivFastT<false, false>(aAddr, bAddr, cAddr, tiling);
}

extern "C" __global__ __aicore__ void ssyrkx_thin_k_l_t_kernel(
    GM_ADDR aAddr, GM_ADDR bAddr, GM_ADDR cAddr, const SsyrkxDirectTilingData tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    RunThinKAivFastT<false, true>(aAddr, bAddr, cAddr, tiling);
}

aclError ssyrkx_thin_k_launch(
    uint32_t blockDim, void* stream, uint8_t* a, uint8_t* b, uint8_t* c,
    const SsyrkxDirectTilingData& tiling, bool isTrans)
{
    // issue #1804: pre-clear stale thread error before launch and return this launch status
    static_cast<void>(aclrtGetLastError(ACL_RT_THREAD_LEVEL));
    if (tiling.uploMode == SSYRKX_UPLO_UPPER) {
        if (isTrans) {
            ssyrkx_thin_k_u_t_kernel<<<blockDim, nullptr, stream>>>(a, b, c, tiling);
        } else {
            ssyrkx_thin_k_u_n_kernel<<<blockDim, nullptr, stream>>>(a, b, c, tiling);
        }
    } else {
        if (isTrans) {
            ssyrkx_thin_k_l_t_kernel<<<blockDim, nullptr, stream>>>(a, b, c, tiling);
        } else {
            ssyrkx_thin_k_l_n_kernel<<<blockDim, nullptr, stream>>>(a, b, c, tiling);
        }
    }
    return aclrtGetLastError(ACL_RT_THREAD_LEVEL);
}
