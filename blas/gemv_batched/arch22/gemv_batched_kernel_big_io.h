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
 * \file gemv_batched_kernel_big_io.h
 * \brief Large-vector ping-pong and half64 RMW device I/O helpers for arch22 aclblasGemvBatched.
 */

#pragma once

#include "gemv_batched_kernel_io.h"

namespace gemv_batched_arch22 {

template <typename T>
GEMV_INLINE void IssueHalf64RmwLoad(
    GlobalTensor<T> gm, int64_t startOff, uint32_t vecIdx, uint32_t cnt, LocalTensor<T> dstSlot, event_t evtMte2V)
{
    DataCopyPadExtParams<T> noPad{false, 0U, 0U, static_cast<T>(0.0F)};
    const uint32_t span = (cnt - 1U) * HALF64_STRIDE + 1U;
    DataCopyExtParams cp{1U, span * F16_BYTES, 0U, 0U, 0U};
    const uint64_t off = static_cast<uint64_t>(startOff + static_cast<int64_t>(vecIdx) * HALF64_STRIDE_I64);
    DataCopyPad(dstSlot, gm[off], cp, noPad);
    SetFlag<HardEvent::MTE2_V>(evtMte2V);
}

template <typename T>
GEMV_INLINE void MergeAndStoreHalf64Slot(
    GlobalTensor<T> gm, int64_t startOff, uint32_t vecIdx, uint32_t cnt, LocalTensor<uint16_t> srcU,
    LocalTensor<uint16_t> expU, LocalTensor<T> slotWin, LocalTensor<uint16_t> slotWinU, event_t curM2V, event_t curVM3,
    event_t curM3M2)
{
    uint64_t mask1[VEC_MASK_WORDS] = {1ULL, 0ULL};
    Brcb(
        expU, srcU, static_cast<uint8_t>((cnt + BLK_F32_MASK) / BLK_F32_ELEMS),
        BrcbRepeatParams(1U, static_cast<uint16_t>(VEC_REPEAT_BLK_STRIDE)));
    PipeBarrier<PIPE_V>();
    WaitFlag<HardEvent::MTE2_V>(curM2V);
    Copy(
        slotWinU, expU, mask1, static_cast<uint8_t>(cnt),
        CopyRepeatParams(1U, 1U, static_cast<uint8_t>(HALF64_COPY_DST_STRIDE_BLKS), 1U));
    PipeBarrier<PIPE_V>();
    SyncHard<HardEvent::V_MTE3>(curVM3);
    DataCopyExtParams cpOut{1U, ((cnt - 1U) * HALF64_STRIDE + 1U) * F16_BYTES, 0U, 0U, 0U};
    const uint64_t curOff = static_cast<uint64_t>(startOff + static_cast<int64_t>(vecIdx) * HALF64_STRIDE_I64);
    DataCopyPad(gm[curOff], slotWin, cpOut);
    SetFlag<HardEvent::MTE3_MTE2>(curM3M2);
}

template <typename T>
__aicore__ inline void StoreVec1DRmwHalf64(
    GlobalTensor<T> gm, int64_t startOff, uint32_t vecStart, uint32_t count, LocalTensor<T> ubSrc, LocalTensor<T> ubWin,
    uint32_t winBytes, LocalTensor<T> ubExp, event_t evtMte2V0, event_t evtMte2V1, event_t evtVMte3_0,
    event_t evtVMte3_1, event_t evtMte3Mte2_0, event_t evtMte3Mte2_1)
{
    if constexpr (sizeof(T) == F16_BYTES) {
        const uint32_t slotH = (winBytes / PING_PONG_SLOTS) / F16_BYTES;
        const uint32_t rawCap = (slotH - 1U) / HALF64_STRIDE + 1U;
        const uint32_t cap240 = (rawCap < HALF64_RMW_MAX_CHUNK) ? rawCap : HALF64_RMW_MAX_CHUNK;
        const uint32_t chunkCap = (cap240 & ~BLK_F16_MASK);
        LocalTensor<uint16_t> srcU = ubSrc.template ReinterpretCast<uint16_t>();
        LocalTensor<uint16_t> expU = ubExp.template ReinterpretCast<uint16_t>();
        LocalTensor<uint16_t> winU = ubWin.template ReinterpretCast<uint16_t>();
        uint32_t slot = 0U;
        bool used[PING_PONG_SLOTS] = {false, false};
        IssueHalf64RmwLoad<T>(gm, startOff, vecStart, (count < chunkCap) ? count : chunkCap, ubWin[0U], evtMte2V0);

        for (uint32_t done = 0U; done < count; done += chunkCap) {
            const uint32_t cnt = (count - done < chunkCap) ? (count - done) : chunkCap;
            const uint32_t nextDone = done + chunkCap;
            const uint32_t nextSlot = 1U - slot;
            if (nextDone < count) {
                if (used[nextSlot]) {
                    WaitFlag<HardEvent::MTE3_MTE2>((nextSlot == 0U) ? evtMte3Mte2_0 : evtMte3Mte2_1);
                }
                const uint32_t nextCnt = (count - nextDone < chunkCap) ? (count - nextDone) : chunkCap;
                IssueHalf64RmwLoad<T>(
                    gm, startOff, vecStart + nextDone, nextCnt, ubWin[nextSlot * slotH],
                    (nextSlot == 0U) ? evtMte2V0 : evtMte2V1);
            }
            MergeAndStoreHalf64Slot<T>(
                gm, startOff, vecStart + done, cnt, srcU[done], expU, ubWin[slot * slotH], winU[slot * slotH],
                (slot == 0U) ? evtMte2V0 : evtMte2V1, (slot == 0U) ? evtVMte3_0 : evtVMte3_1,
                (slot == 0U) ? evtMte3Mte2_0 : evtMte3Mte2_1);
            used[slot] = true;
            slot = nextSlot;
        }
        if (used[0]) {
            WaitFlag<HardEvent::MTE3_MTE2>(evtMte3Mte2_0);
        }
        if (used[1]) {
            WaitFlag<HardEvent::MTE3_MTE2>(evtMte3Mte2_1);
        }
    }
}

template <typename T>
GEMV_INLINE void LoadVecBig1DPingPong(
    GlobalTensor<T> gm, int64_t startOff, int64_t inc, uint64_t absInc, uint32_t vecStart, uint32_t count,
    uint32_t chunkCap1D, uint32_t slotStrideElems, LocalTensor<T> ubDst, LocalTensor<T> ubScratch,
    LocalTensor<uint32_t> ubOff, event_t evtMte2V0, event_t evtMte2V1, event_t evtVMte20, event_t evtVMte21)
{
    const uint32_t elemStepBytes = static_cast<uint32_t>(absInc * sizeof(T));
    const int32_t stepBytes = (inc > 0LL) ? static_cast<int32_t>(elemStepBytes) : -static_cast<int32_t>(elemStepBytes);
    uint32_t slot = 0U;
    uint32_t offBuiltFor = 0U;
    const uint32_t firstCnt = (count < chunkCap1D) ? count : chunkCap1D;
    const uint32_t firstSpan = static_cast<uint32_t>(static_cast<uint64_t>(firstCnt - 1U) * absInc + 1ULL);
    CopyFlat1D<T>(
        ubScratch[0U], gm, static_cast<uint64_t>(CalcStridedBasePhys(startOff, inc, vecStart, firstCnt)), firstSpan);
    SetFlag<HardEvent::MTE2_V>(evtMte2V0);

    for (uint32_t done = 0U; done < count; done += chunkCap1D) {
        const uint32_t chunk = (count - done < chunkCap1D) ? (count - done) : chunkCap1D;
        const uint32_t nextDone = done + chunkCap1D;
        const uint32_t nextSlot = 1U - slot;
        const event_t curMte2V = (slot == 0U) ? evtMte2V0 : evtMte2V1;
        const event_t curVMte2 = (slot == 0U) ? evtVMte20 : evtVMte21;
        if (nextDone < count) {
            const uint32_t nextChunk = (count - nextDone < chunkCap1D) ? (count - nextDone) : chunkCap1D;
            const uint32_t nextSpan = static_cast<uint32_t>(static_cast<uint64_t>(nextChunk - 1U) * absInc + 1ULL);
            if (done >= chunkCap1D) {
                WaitFlag<HardEvent::V_MTE2>((nextSlot == 0U) ? evtVMte20 : evtVMte21);
            }
            const int64_t nextBase = CalcStridedBasePhys(startOff, inc, vecStart + nextDone, nextChunk);
            CopyFlat1D<T>(ubScratch[nextSlot * slotStrideElems], gm, static_cast<uint64_t>(nextBase), nextSpan);
            SetFlag<HardEvent::MTE2_V>((nextSlot == 0U) ? evtMte2V0 : evtMte2V1);
        }
        UpdateGatherOffsets(ubOff, inc, elemStepBytes, stepBytes, chunk, offBuiltFor);
        WaitFlag<HardEvent::MTE2_V>(curMte2V);
        VecGather<T>(ubDst[done], ubScratch[slot * slotStrideElems], ubOff, chunk);
        if (nextDone + chunkCap1D < count) {
            SetFlag<HardEvent::V_MTE2>(curVMte2);
        }
        slot = nextSlot;
    }
    SyncHard<HardEvent::V_MTE2>(evtVMte20);
}

template <typename T>
GEMV_INLINE void LoadVecBig2DSingleBuf(
    GlobalTensor<T> gm, int64_t startOff, int64_t inc, uint64_t gapBytes, uint32_t vecStart, uint32_t count,
    LocalTensor<T> ubDst, LocalTensor<T> ubScratch, uint32_t scratchBytes, LocalTensor<uint32_t> ubOff,
    event_t evtMte2V0, event_t evtVMte20)
{
    constexpr uint32_t aElems = AlignElems<T>();
    DataCopyPadExtParams<T> noPad{false, 0U, 0U, static_cast<T>(0.0F)};
    const uint32_t rawSlots = scratchBytes / ALIGN_BYTES;
    const uint32_t rawCap = (rawSlots < OFF_MAX_ELEMS) ? rawSlots : OFF_MAX_ELEMS;
    const uint32_t chunkCap = (rawCap >= aElems) ? (rawCap & ~(aElems - 1U)) : rawCap;
    const int32_t stepBytes2D = (inc > 0LL) ? static_cast<int32_t>(ALIGN_BYTES) : -static_cast<int32_t>(ALIGN_BYTES);
    uint32_t offBuilt2D = 0U;
    for (uint32_t done = 0U; done < count;) {
        const uint32_t chunk = (count - done < chunkCap) ? (count - done) : chunkCap;
        const int64_t basePhys = CalcStridedBasePhys(startOff, inc, vecStart + done, chunk);
        DataCopyExtParams cp{
            static_cast<uint16_t>(chunk), static_cast<uint32_t>(sizeof(T)), static_cast<uint32_t>(gapBytes), 0U, 0U};
        DataCopyPad(ubScratch[0U], gm[static_cast<uint64_t>(basePhys)], cp, noPad);
        UpdateGatherOffsets(ubOff, inc, ALIGN_BYTES, stepBytes2D, chunk, offBuilt2D);
        SyncHard<HardEvent::MTE2_V>(evtMte2V0);
        VecGather<T>(ubDst[done], ubScratch[0U], ubOff, chunk);
        done += chunk;
        if (done < count) {
            SyncHard<HardEvent::V_MTE2>(evtVMte20);
        }
    }
    SyncHard<HardEvent::V_MTE2>(evtVMte20);
}

template <typename T>
__aicore__ inline void LoadVecFastBigCore(
    GlobalTensor<T> gm, int64_t startOff, int64_t inc, uint32_t vecStart, uint32_t count, LocalTensor<T> ubDst,
    LocalTensor<T> ubScratch, uint32_t scratchBytes, LocalTensor<uint32_t> ubOff, event_t evtMte2V0, event_t evtMte2V1,
    event_t evtVMte20, event_t evtVMte21)
{
    const uint64_t absInc = static_cast<uint64_t>(inc > 0LL ? inc : -inc);
    const uint64_t safeInc = (absInc == 0ULL) ? 1ULL : absInc;
    const uint64_t gapBytes = (safeInc - 1ULL) * static_cast<uint64_t>(sizeof(T));
    constexpr uint32_t aElems = AlignElems<T>();
    const uint32_t halfSlotElems = (scratchBytes / PING_PONG_SLOTS) / static_cast<uint32_t>(sizeof(T));
    const bool strideFits1D = (safeInc * static_cast<uint64_t>(sizeof(T)) <= BIG_LOAD_1D_MAX_STEP_BYTES);
    const uint32_t raw1DCap = strideFits1D ? static_cast<uint32_t>((halfSlotElems - 1U) / safeInc + 1ULL) : 0U;
    const uint32_t clamped1D = (raw1DCap < OFF_MAX_ELEMS) ? raw1DCap : OFF_MAX_ELEMS;
    const uint32_t chunkCap1D = (clamped1D >= aElems) ? (clamped1D & ~(aElems - 1U)) : clamped1D;
    if (strideFits1D && chunkCap1D >= BIG_LOAD_1D_MIN_CHUNK && count >= BIG_LOAD_1D_MIN_COUNT) {
        LoadVecBig1DPingPong<T>(
            gm, startOff, inc, safeInc, vecStart, count, chunkCap1D, (halfSlotElems & ~(aElems - 1U)), ubDst, ubScratch,
            ubOff, evtMte2V0, evtMte2V1, evtVMte20, evtVMte21);
        return;
    }
    LoadVecBig2DSingleBuf<T>(
        gm, startOff, inc, gapBytes, vecStart, count, ubDst, ubScratch, scratchBytes, ubOff, evtMte2V0, evtVMte20);
}

template <typename T>
__aicore__ inline void LoadVecFastBig(
    GlobalTensor<T> gm, int64_t startOff, int64_t inc, uint32_t vecStart, uint32_t count, LocalTensor<T> ubDst,
    LocalTensor<T> ubWin, LocalTensor<T> ubScratch, uint32_t scratchBytes, LocalTensor<uint32_t> ubOff,
    event_t evtMte2V0, event_t evtMte2V1, event_t evtVMte20, event_t evtVMte21)
{
    const uint64_t absInc = static_cast<uint64_t>(inc > 0LL ? inc : -inc);
    const uint64_t gapBytes = (absInc > 0ULL) ? ((absInc - 1ULL) * static_cast<uint64_t>(sizeof(T))) : 0ULL;
    if (absInc <= BIG_LOAD_MIN_STRIDE_U64 || count <= BIG_LOAD_MIN_COUNT || scratchBytes < BIG_IO_MIN_SCRATCH_BYTES ||
        gapBytes > UINT32_MAX_U64) {
        LoadVecFast<T>(gm, startOff, inc, vecStart, count, ubDst, ubWin, ubOff, evtMte2V0, evtVMte20);
        return;
    }
    LoadVecFastBigCore<T>(
        gm, startOff, inc, vecStart, count, ubDst, ubScratch, scratchBytes, ubOff, evtMte2V0, evtMte2V1, evtVMte20,
        evtVMte21);
}

template <typename T>
GEMV_INLINE void StoreVecFastBigPingPong(
    GlobalTensor<T> gm, int64_t startOff, int64_t inc, uint64_t gapBytes, uint32_t vecStart, uint32_t count,
    uint32_t chunkCap, uint32_t slotElems, LocalTensor<T> ubSrc, LocalTensor<T> ubScratch, LocalTensor<uint32_t> ubOff,
    event_t evtVMte3_0, event_t evtVMte3_1, event_t evtMte3V_0, event_t evtMte3V_1)
{
    constexpr uint32_t aElems = AlignElems<T>();
    uint32_t slot = 0U;
    bool slotUsed[PING_PONG_SLOTS] = {false, false};
    for (uint32_t done = 0U; done < count;) {
        const uint32_t chunk = (count - done < chunkCap) ? (count - done) : chunkCap;
        const event_t curVMte3 = (slot == 0U) ? evtVMte3_0 : evtVMte3_1;
        const event_t curMte3V = (slot == 0U) ? evtMte3V_0 : evtMte3V_1;
        LocalTensor<T> slotScr = ubScratch[slot * slotElems];
        if (slotUsed[slot]) {
            WaitFlag<HardEvent::MTE3_V>(curMte3V);
        }
        if (inc > 0LL) {
            VecExpandTo32BBlocks<T>(slotScr, ubSrc[done], chunk);
        } else {
            LocalTensor<T> revUb = slotScr[chunkCap * aElems];
            ReverseCopyToUb<T>(revUb, ubSrc[done], ubOff, chunk);
            VecExpandTo32BBlocks<T>(slotScr, revUb, chunk);
        }
        SyncHard<HardEvent::V_MTE3>(curVMte3);
        const int64_t basePhys = CalcStridedBasePhys(startOff, inc, vecStart + done, chunk);
        DataCopyExtParams cp{
            static_cast<uint16_t>(chunk), static_cast<uint32_t>(sizeof(T)), 0U, static_cast<uint32_t>(gapBytes), 0U};
        DataCopyPad(gm[static_cast<uint64_t>(basePhys)], slotScr, cp);
        SetFlag<HardEvent::MTE3_V>(curMte3V);
        slotUsed[slot] = true;
        slot = 1U - slot;
        done += chunk;
    }
    if (slotUsed[0]) {
        WaitFlag<HardEvent::MTE3_V>(evtMte3V_0);
    }
    if (slotUsed[1]) {
        WaitFlag<HardEvent::MTE3_V>(evtMte3V_1);
    }
}

template <typename T>
__aicore__ inline void StoreVecFastBigCore(
    GlobalTensor<T> gm, int64_t startOff, int64_t inc, uint32_t vecStart, uint32_t count, LocalTensor<T> ubSrc,
    LocalTensor<T> ubScratch, uint32_t scratchBytes, LocalTensor<uint32_t> ubOff, event_t evtVMte3_0,
    event_t evtVMte3_1, event_t evtMte3V_0, event_t evtMte3V_1)
{
    const uint64_t absInc = static_cast<uint64_t>(inc > 0LL ? inc : -inc);
    const uint64_t gapBytes = (absInc > 0ULL) ? ((absInc - 1ULL) * static_cast<uint64_t>(sizeof(T))) : 0ULL;
    constexpr uint32_t aElems = AlignElems<T>();
    const uint32_t totalBlocks = scratchBytes / ALIGN_BYTES;
    if (inc > 0LL && count <= BIG_STORE_DIRECT_MAX_COUNT && count <= totalBlocks) {
        VecExpandTo32BBlocks<T>(ubScratch, ubSrc, count);
        SyncHard<HardEvent::V_MTE3>(evtVMte3_0);
        const int64_t basePhys = startOff + static_cast<int64_t>(vecStart) * inc;
        DataCopyExtParams cp{
            static_cast<uint16_t>(count), static_cast<uint32_t>(sizeof(T)), 0U, static_cast<uint32_t>(gapBytes), 0U};
        DataCopyPad(gm[static_cast<uint64_t>(basePhys)], ubScratch, cp);
        SyncHard<HardEvent::MTE3_V>(evtMte3V_0);
        return;
    }
    const uint32_t halfBlocks = (scratchBytes / PING_PONG_SLOTS) / ALIGN_BYTES;
    const uint32_t negHalfBlocks = halfBlocks / PAIR_FACTOR;
    const uint32_t rawCap =
        (inc > 0LL) ? ((halfBlocks < BIG_STORE_PINGPONG_MAX_CHUNK) ? halfBlocks : BIG_STORE_PINGPONG_MAX_CHUNK) :
                      ((negHalfBlocks < BIG_STORE_PINGPONG_MAX_CHUNK) ? negHalfBlocks : BIG_STORE_PINGPONG_MAX_CHUNK);
    const uint32_t chunkCap = (rawCap >= aElems) ? (rawCap & ~(aElems - 1U)) : rawCap;
    const uint32_t slotElems = (halfBlocks & ~(aElems - 1U)) * aElems;
    StoreVecFastBigPingPong<T>(
        gm, startOff, inc, gapBytes, vecStart, count, chunkCap, slotElems, ubSrc, ubScratch, ubOff, evtVMte3_0,
        evtVMte3_1, evtMte3V_0, evtMte3V_1);
}

template <typename T>
__aicore__ inline void StoreVecFastBig(
    GlobalTensor<T> gm, int64_t startOff, int64_t inc, uint32_t vecStart, uint32_t count, LocalTensor<T> ubSrc,
    LocalTensor<T> ubWin, LocalTensor<T> ubScratch, uint32_t scratchBytes, LocalTensor<uint32_t> ubOff,
    LocalTensor<uint32_t> storeOffUb, event_t evtMte2V, event_t evtVMte2, event_t evtVMte3_0, event_t evtVMte3_1,
    event_t evtMte3V_0, event_t evtMte3V_1)
{
    const uint64_t absInc = static_cast<uint64_t>(inc > 0LL ? inc : -inc);
    const uint64_t gapBytes = (absInc > 0ULL) ? ((absInc - 1ULL) * static_cast<uint64_t>(sizeof(T))) : 0ULL;
    if (absInc <= SMALL_STRIDE_MAX_U64 || count <= BIG_STORE_MIN_COUNT || scratchBytes < BIG_IO_MIN_SCRATCH_BYTES ||
        gapBytes > UINT32_MAX_U64) {
        StoreVecFast<T>(
            gm, startOff, inc, vecStart, count, ubSrc, ubWin, ubOff, storeOffUb, evtMte2V, evtVMte2, evtVMte3_0,
            evtMte3V_0);
        return;
    }
    StoreVecFastBigCore<T>(
        gm, startOff, inc, vecStart, count, ubSrc, ubScratch, scratchBytes, ubOff, evtVMte3_0, evtVMte3_1, evtMte3V_0,
        evtMte3V_1);
}

} // namespace gemv_batched_arch22
