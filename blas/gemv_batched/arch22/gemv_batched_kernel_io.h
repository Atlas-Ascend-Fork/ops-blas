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
 * \file gemv_batched_kernel_io.h
 * \brief Strided vector load/store device helpers for arch22 aclblasGemvBatched.
 */

#pragma once

#include "gemv_batched_kernel_defs.h"

namespace gemv_batched_arch22 {

template <typename TOut, bool FastStep2 = false>
__aicore__ inline void InitStoreMergeOffsetsImpl(
    LocalTensor<uint32_t> storeOffUb, uint64_t absInc, uint32_t outDim, event_t evtVS, event_t evtSV)
{
    constexpr uint32_t aElems = AlignElems<TOut>();
    constexpr uint32_t elemBytes = static_cast<uint32_t>(sizeof(TOut));
    const uint32_t step = static_cast<uint32_t>(absInc);
    const uint32_t rawChunk = static_cast<uint32_t>((GM_WIN_MAX_SPAN - 1U) / absInc + 1ULL);
    const uint32_t clamped = (rawChunk < SMALL_STRIDE_MAX_CHUNK) ? rawChunk : SMALL_STRIDE_MAX_CHUNK;
    const uint32_t chunkCap = (clamped >= aElems) ? (clamped & ~(aElems - 1U)) : clamped;
    const uint32_t maxChunk = (outDim < chunkCap) ? outDim : chunkCap;
    const uint32_t maxSpan = (maxChunk > 0U) ? ((maxChunk - 1U) * step + 1U) : 1U;
    if constexpr (FastStep2) {
        if (step == SMALL_STRIDE_STEP2) {
            // Even lanes read the new values. Odd lanes retain the original data in the GM window.
            const uint32_t vecCnt = AlignUpU32(maxSpan, VEC_F32_ELEMS);
            LocalTensor<int32_t> offsets = storeOffUb.ReinterpretCast<int32_t>();
            BuildLinearByteOffsets(storeOffUb, 0, static_cast<int32_t>(elemBytes / PAIR_FACTOR), vecCnt);
            uint64_t oddLanes[VEC_MASK_WORDS] = {ODD_LANE_MASK_U64, 0ULL};
            const uint8_t repeats = static_cast<uint8_t>(vecCnt / VEC_F32_ELEMS);
            const UnaryRepeatParams params(
                1U, 1U, static_cast<uint8_t>(VEC_REPEAT_BLK_STRIDE), static_cast<uint8_t>(VEC_REPEAT_BLK_STRIDE));
            Muls(offsets, offsets, static_cast<int32_t>(PAIR_FACTOR), oddLanes, repeats, params);
            PipeBarrier<PIPE_V>();
            Adds(offsets, offsets, static_cast<int32_t>(GM_WIN_BASE * elemBytes), oddLanes, repeats, params);
            PipeBarrier<PIPE_V>();
            return;
        }
    }
    const uint32_t vecCnt = AlignUpU32(maxSpan, BLK_F32_ELEMS);

    BuildLinearByteOffsets(
        storeOffUb, static_cast<int32_t>(GM_WIN_BASE * elemBytes), static_cast<int32_t>(elemBytes), vecCnt);
    SyncHard<HardEvent::V_S>(evtVS);
    for (uint32_t k = 0U, p = 0U; p < maxSpan; ++k, p += step) {
        storeOffUb.SetValue(p, k * elemBytes);
    }
    SyncHard<HardEvent::S_V>(evtSV);
}

template <typename TOut, bool FastStep2 = false>
GEMV_INLINE void InitStoreMergeOffsets(
    LocalTensor<uint32_t> storeOffUb, int64_t incy64, uint32_t outDim, event_t evtVS, event_t evtSV)
{
    const uint64_t absInc = static_cast<uint64_t>(incy64 > 0LL ? incy64 : -incy64);
    if (absInc < SMALL_STRIDE_MIN_U64 || absInc > SMALL_STRIDE_MAX_U64) {
        return;
    }
    InitStoreMergeOffsetsImpl<TOut, FastStep2>(storeOffUb, absInc, outDim, evtVS, evtSV);
}

GEMV_INLINE int64_t CalcStridedBasePhys(int64_t startOff, int64_t inc, uint32_t vecIdx, uint32_t chunk)
{
    return (inc > 0LL) ? (startOff + static_cast<int64_t>(vecIdx) * inc) :
                         (startOff + static_cast<int64_t>(vecIdx + chunk - 1U) * inc);
}

GEMV_INLINE void UpdateGatherOffsets(
    LocalTensor<uint32_t> ubOff, int64_t inc, uint32_t elemStepBytes, int32_t stepBytes, uint32_t chunk,
    uint32_t& offBuiltFor)
{
    if (inc > 0LL) {
        if (offBuiltFor == 0U) {
            BuildLinearByteOffsets(ubOff, 0, stepBytes, chunk);
            offBuiltFor = chunk;
        }
    } else if (offBuiltFor != chunk) {
        const int32_t startBytes = static_cast<int32_t>((chunk - 1U) * elemStepBytes);
        BuildLinearByteOffsets(ubOff, startBytes, stepBytes, chunk);
        offBuiltFor = chunk;
    }
}

template <typename T>
GEMV_INLINE uint32_t ComputeLoadVecChunkCap(uint64_t absInc, bool isSmall, bool hugeGap)
{
    constexpr uint32_t aElems = AlignElems<T>();
    constexpr uint32_t winMaxElems = WIN_BYTES / static_cast<uint32_t>(sizeof(T));
    const uint64_t safeInc = (absInc == 0ULL) ? 1ULL : absInc;
    const uint32_t rawCap =
        isSmall ? static_cast<uint32_t>((winMaxElems - 1U) / safeInc + 1ULL) : (WIN_BYTES / ALIGN_BYTES);
    const uint32_t clampedCap = (rawCap < OFF_MAX_ELEMS) ? rawCap : OFF_MAX_ELEMS;
    if (hugeGap) {
        return 1U;
    }
    return (isSmall && clampedCap >= aElems) ? (clampedCap & ~(aElems - 1U)) : clampedCap;
}

template <typename T>
__aicore__ inline void LoadVecStrided(
    GlobalTensor<T> gm, int64_t startOff, int64_t inc, uint32_t vecStart, uint32_t count, LocalTensor<T> ubDst,
    LocalTensor<T> ubWin, LocalTensor<uint32_t> ubOff, event_t evtMte2V, event_t evtVMte2)
{
    DataCopyPadExtParams<T> noPad{false, 0U, 0U, static_cast<T>(0.0F)};
    const uint64_t absInc = static_cast<uint64_t>(inc > 0LL ? inc : -inc);
    const bool isSmall = (absInc <= SMALL_STRIDE_MAX_U64);
    const uint64_t gapBytes = (absInc - 1ULL) * static_cast<uint64_t>(sizeof(T));
    const bool hugeGap = (sizeof(T) == F32_BYTES && !isSmall && gapBytes > UINT32_MAX_U64);
    const uint32_t chunkCap = ComputeLoadVecChunkCap<T>(absInc, isSmall, hugeGap);
    const uint32_t elemStepBytes =
        isSmall ? static_cast<uint32_t>(absInc * static_cast<uint64_t>(sizeof(T))) : ALIGN_BYTES;
    const int32_t stepBytes = (inc > 0LL) ? static_cast<int32_t>(elemStepBytes) : -static_cast<int32_t>(elemStepBytes);

    uint32_t offBuiltFor = 0U;
    for (uint32_t done = 0U; done < count;) {
        const uint32_t chunk = (count - done < chunkCap) ? (count - done) : chunkCap;
        const int64_t basePhys = CalcStridedBasePhys(startOff, inc, vecStart + done, chunk);
        DataCopyExtParams cp;
        if (isSmall) {
            const uint32_t span = static_cast<uint32_t>(static_cast<uint64_t>(chunk - 1U) * absInc + 1ULL);
            cp = DataCopyExtParams{1U, static_cast<uint32_t>(span * sizeof(T)), 0U, 0U, 0U};
        } else {
            cp = DataCopyExtParams{
                static_cast<uint16_t>(chunk), static_cast<uint32_t>(sizeof(T)),
                (chunk > 1U) ? static_cast<uint32_t>(gapBytes) : 0U, 0U, 0U};
        }
        DataCopyPad(ubWin, gm[static_cast<uint64_t>(basePhys)], cp, noPad);
        UpdateGatherOffsets(ubOff, inc, elemStepBytes, stepBytes, chunk, offBuiltFor);
        SyncHard<HardEvent::MTE2_V>(evtMte2V);
        VecGather<T>(ubDst[done], ubWin, ubOff, chunk);
        done += chunk;
        if (done < count) {
            SyncHard<HardEvent::V_MTE2>(evtVMte2);
        }
    }
}

template <typename T>
GEMV_INLINE void LoadVecFast(
    GlobalTensor<T> gm, int64_t startOff, int64_t inc, uint32_t vecStart, uint32_t count, LocalTensor<T> ubDst,
    LocalTensor<T> ubWin, LocalTensor<uint32_t> ubOff, event_t evtMte2V, event_t evtVMte2)
{
    if (inc == 1LL) {
        DataCopyPadExtParams<T> noPad{false, 0U, 0U, static_cast<T>(0.0F)};
        const uint64_t off = static_cast<uint64_t>(startOff + static_cast<int64_t>(vecStart));
        DataCopyExtParams cp{1U, static_cast<uint32_t>(count * sizeof(T)), 0U, 0U, 0U};
        DataCopyPad(ubDst, gm[off], cp, noPad);
        SyncHard<HardEvent::MTE2_V>(evtMte2V);
        return;
    }
    LoadVecStrided<T>(gm, startOff, inc, vecStart, count, ubDst, ubWin, ubOff, evtMte2V, evtVMte2);
}

template <typename T>
GEMV_INLINE void ReverseCopyToUb(LocalTensor<T> dst, LocalTensor<T> src, LocalTensor<uint32_t> ubOff, uint32_t n)
{
    const int32_t startBytes = static_cast<int32_t>((n - 1U) * sizeof(T));
    const int32_t stepBytes = -static_cast<int32_t>(sizeof(T));
    BuildLinearByteOffsets(ubOff, startBytes, stepBytes, n);
    VecGather<T>(dst, src, ubOff, n);
}

template <typename T>
__aicore__ inline void StoreVecSmallStride(
    GlobalTensor<T> gm, int64_t startOff, int64_t inc, uint64_t absInc, uint32_t vecStart, uint32_t count,
    LocalTensor<T> ubSrc, LocalTensor<T> ubWin, LocalTensor<uint32_t> ubOff, LocalTensor<uint32_t> storeOffUb,
    event_t evtMte2V, event_t evtVMte2, event_t evtVMte3, event_t evtMte3V)
{
    constexpr uint32_t aElems = AlignElems<T>();
    const bool isNegUnit = (absInc == 1ULL);
    const uint64_t safeInc = (absInc == 0ULL) ? 1ULL : absInc;
    const uint32_t rawChunk =
        isNegUnit ? OFF_MAX_ELEMS : static_cast<uint32_t>((GM_WIN_MAX_SPAN - 1U) / safeInc + 1ULL);
    const uint32_t clamped = (!isNegUnit && rawChunk > SMALL_STRIDE_MAX_CHUNK) ? SMALL_STRIDE_MAX_CHUNK : rawChunk;
    const uint32_t chunkCap = (!isNegUnit && clamped >= aElems) ? (clamped & ~(aElems - 1U)) : clamped;
    DataCopyPadExtParams<T> noPad{false, 0U, 0U, static_cast<T>(0.0F)};
    LocalTensor<T> gmWin = ubWin[GM_WIN_BASE];
    LocalTensor<T> mergedOut = ubWin[MERGED_OUT_BASE];
    for (uint32_t done = 0U; done < count;) {
        const uint32_t chunk = (count - done < chunkCap) ? (count - done) : chunkCap;
        const uint32_t span = static_cast<uint32_t>(static_cast<uint64_t>(chunk - 1U) * absInc + 1ULL);
        const int64_t basePhys = CalcStridedBasePhys(startOff, inc, vecStart + done, chunk);
        DataCopyExtParams cpSpan{1U, static_cast<uint32_t>(span * sizeof(T)), 0U, 0U, 0U};
        if (!isNegUnit) {
            SyncHard<HardEvent::V_MTE2>(evtVMte2);
            DataCopyPad(gmWin, gm[static_cast<uint64_t>(basePhys)], cpSpan, noPad);
        }
        if (inc > 0LL) {
            BitExactCopyUb<T>(ubWin, ubSrc[done], chunk);
        } else {
            ReverseCopyToUb<T>(ubWin, ubSrc[done], ubOff, chunk);
        }
        LocalTensor<T> outBuf = ubWin;
        if (!isNegUnit) {
            SyncHard<HardEvent::MTE2_V>(evtMte2V);
            VecGather<T>(mergedOut, ubWin, storeOffUb, span);
            outBuf = mergedOut;
        }
        SyncHard<HardEvent::V_MTE3>(evtVMte3);
        DataCopyPad(gm[static_cast<uint64_t>(basePhys)], outBuf, cpSpan);
        SyncHard<HardEvent::MTE3_V>(evtMte3V);
        done += chunk;
    }
}

template <typename T>
__aicore__ inline void StoreVecLargeStride(
    GlobalTensor<T> gm, int64_t startOff, int64_t inc, uint64_t absInc, uint32_t vecStart, uint32_t count,
    LocalTensor<T> ubSrc, LocalTensor<T> ubWin, LocalTensor<uint32_t> ubOff, event_t evtVMte3, event_t evtMte3V)
{
    constexpr uint32_t aElems = AlignElems<T>();
    const uint64_t gapBytes = (absInc - 1ULL) * static_cast<uint64_t>(sizeof(T));
    constexpr uint32_t maxBlocks = WIN_BYTES / ALIGN_BYTES;
    const bool hugeGap = (sizeof(T) == F32_BYTES && gapBytes > UINT32_MAX_U64);
    const uint32_t chunkCap = hugeGap ? 1U : ((inc > 0LL) ? maxBlocks : NEG_LARGE_STRIDE_CHUNK);
    for (uint32_t done = 0U; done < count;) {
        const uint32_t chunk = (count - done < chunkCap) ? (count - done) : chunkCap;
        LocalTensor<T> expSrc = ubSrc[done];
        if (inc < 0LL && chunk > 1U) {
            expSrc = ubWin[NEG_LARGE_STRIDE_CHUNK * aElems];
            ReverseCopyToUb<T>(expSrc, ubSrc[done], ubOff, chunk);
        }
        VecExpandTo32BBlocks<T>(ubWin, expSrc, chunk);
        SyncHard<HardEvent::V_MTE3>(evtVMte3);
        const int64_t basePhys = CalcStridedBasePhys(startOff, inc, vecStart + done, chunk);
        DataCopyExtParams cp{
            static_cast<uint16_t>(chunk), static_cast<uint32_t>(sizeof(T)), 0U,
            (chunk > 1U) ? static_cast<uint32_t>(gapBytes) : 0U, 0U};
        DataCopyPad(gm[static_cast<uint64_t>(basePhys)], ubWin, cp);
        SyncHard<HardEvent::MTE3_V>(evtMte3V);
        done += chunk;
    }
}

template <typename T>
GEMV_INLINE void StoreVecUnit(
    GlobalTensor<T> gm, int64_t startOff, uint32_t vecStart, uint32_t count, LocalTensor<T> ubSrc, event_t evtVMte3,
    event_t evtMte3V)
{
    SyncHard<HardEvent::V_MTE3>(evtVMte3);
    const uint64_t off = static_cast<uint64_t>(startOff + static_cast<int64_t>(vecStart));
    DataCopyExtParams cp{1U, static_cast<uint32_t>(count * sizeof(T)), 0U, 0U, 0U};
    DataCopyPad(gm[off], ubSrc, cp);
    SyncHard<HardEvent::MTE3_V>(evtMte3V);
}

template <typename T>
__aicore__ inline void StoreVecUnitOrSmall(
    GlobalTensor<T> gm, int64_t startOff, int64_t inc, uint32_t vecStart, uint32_t count, LocalTensor<T> ubSrc,
    LocalTensor<T> ubWin, LocalTensor<uint32_t> ubOff, LocalTensor<uint32_t> storeOffUb, event_t evtMte2V,
    event_t evtVMte2, event_t evtVMte3, event_t evtMte3V)
{
    if (inc == 1LL) {
        StoreVecUnit<T>(gm, startOff, vecStart, count, ubSrc, evtVMte3, evtMte3V);
        return;
    }
    const uint64_t absInc = static_cast<uint64_t>(inc > 0LL ? inc : -inc);
    if constexpr (sizeof(T) == F32_BYTES) {
        if (absInc > SMALL_STRIDE_MAX_U64) {
            for (uint32_t i = 0U; i < count; ++i) {
                VecExpandTo32BBlocks<T>(ubWin, ubSrc[i], 1U);
                SyncHard<HardEvent::V_MTE3>(evtVMte3);
                const int64_t phys = startOff + static_cast<int64_t>(vecStart + i) * inc;
                DataCopyExtParams cp{1U, static_cast<uint32_t>(sizeof(T)), 0U, 0U, 0U};
                DataCopyPad(gm[static_cast<uint64_t>(phys)], ubWin, cp);
                SyncHard<HardEvent::MTE3_V>(evtMte3V);
            }
            return;
        }
    }
    StoreVecSmallStride<T>(
        gm, startOff, inc, absInc, vecStart, count, ubSrc, ubWin, ubOff, storeOffUb, evtMte2V, evtVMte2, evtVMte3,
        evtMte3V);
}

template <typename T>
GEMV_INLINE void StoreVecFast(
    GlobalTensor<T> gm, int64_t startOff, int64_t inc, uint32_t vecStart, uint32_t count, LocalTensor<T> ubSrc,
    LocalTensor<T> ubWin, LocalTensor<uint32_t> ubOff, LocalTensor<uint32_t> storeOffUb, event_t evtMte2V,
    event_t evtVMte2, event_t evtVMte3, event_t evtMte3V)
{
    if (inc == 1LL) {
        StoreVecUnit<T>(gm, startOff, vecStart, count, ubSrc, evtVMte3, evtMte3V);
        return;
    }
    const uint64_t absInc = static_cast<uint64_t>(inc > 0LL ? inc : -inc);
    if (absInc <= SMALL_STRIDE_MAX_U64) {
        StoreVecSmallStride<T>(
            gm, startOff, inc, absInc, vecStart, count, ubSrc, ubWin, ubOff, storeOffUb, evtMte2V, evtVMte2, evtVMte3,
            evtMte3V);
        return;
    }
    StoreVecLargeStride<T>(gm, startOff, inc, absInc, vecStart, count, ubSrc, ubWin, ubOff, evtVMte3, evtMte3V);
}

} // namespace gemv_batched_arch22
