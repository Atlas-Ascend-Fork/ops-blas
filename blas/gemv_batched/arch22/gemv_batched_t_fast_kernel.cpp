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
 * \file gemv_batched_t_fast_kernel.cpp
 * \brief Ascend C Trans=T/C fast-path kernels (TFlat, TFlatMid, T1Tiny, TSmallM, TSmallN)
 *        for aclblasGemvBatched on Atlas A2/A3 (arch22 / dav-2201).
 */

#include "gemv_batched_kernel_common.h"

using namespace AscendC;
using namespace gemv_batched_arch22;

namespace {

GEMV_INLINE void ComputeBatchRange(
    uint32_t blockIdx, uint32_t batchCount, uint32_t usedCoreNum, uint32_t& bBegin, uint32_t& bEnd)
{
    if (usedCoreNum == 0U) {
        bBegin = 0U;
        bEnd = 0U;
        return;
    }
    bBegin = static_cast<uint32_t>((static_cast<uint64_t>(blockIdx) * batchCount) / usedCoreNum);
    bEnd = static_cast<uint32_t>((static_cast<uint64_t>(blockIdx + 1U) * batchCount) / usedCoreNum);
}

GEMV_INLINE void InitPtrArrays(
    GM_ADDR aArray, GM_ADDR xArray, GM_ADDR yArray, uint32_t batchCount, GlobalTensor<uint64_t>& aArrGm,
    GlobalTensor<uint64_t>& xArrGm, GlobalTensor<uint64_t>& yArrGm)
{
    aArrGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(aArray), batchCount);
    xArrGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(xArray), batchCount);
    yArrGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(yArray), batchCount);
}

template <typename TIn, typename TOut>
GEMV_INLINE void SetBatchGlobalTensors(
    const GemvPtrCache& cache, const GemvBatchGeometry& geom, uint64_t yL2Off, GlobalTensor<TIn>& aGm,
    GlobalTensor<TIn>& xGm, GlobalTensor<TOut>& yGm)
{
    aGm.SetGlobalBuffer(reinterpret_cast<__gm__ TIn*>(cache.aPtr), geom.spanA);
    xGm.SetGlobalBuffer(reinterpret_cast<__gm__ TIn*>(cache.xPtr), geom.spanX);
    yGm.SetGlobalBuffer(reinterpret_cast<__gm__ TOut*>(cache.yPtr + yL2Off), geom.spanY);
}

struct TileLoopPlan {
    bool batchContigMode = true;
    uint32_t bBegin = 0U;
    uint32_t bEnd = 0U;
    uint64_t loopStart = 0ULL;
    uint64_t loopEnd = 0ULL;
    uint64_t loopStep = 1ULL;

    GEMV_INLINE void Init(uint32_t blockIdx, const GemvBatchedTilingData& tiling)
    {
        batchContigMode = (tiling.tilesPerBatch <= 1U);
        if (batchContigMode) {
            ComputeBatchRange(blockIdx, tiling.batchCount, tiling.usedCoreNum, bBegin, bEnd);
            loopStart = static_cast<uint64_t>(bBegin);
            loopEnd = static_cast<uint64_t>(bEnd);
            loopStep = 1ULL;
        } else {
            bBegin = 0U;
            bEnd = 0U;
            loopStart = static_cast<uint64_t>(blockIdx);
            loopEnd = static_cast<uint64_t>(tiling.batchCount) * tiling.tilesPerBatch;
            loopStep = static_cast<uint64_t>(tiling.usedCoreNum);
        }
    }

    GEMV_INLINE void DecodeTile(uint64_t tid, uint32_t tilesPerBatch, uint32_t& b, uint32_t& t) const
    {
        if (batchContigMode || tilesPerBatch == 0U) {
            b = static_cast<uint32_t>(tid);
            t = 0U;
            return;
        }
        b = static_cast<uint32_t>(tid / tilesPerBatch);
        const uint32_t remTid = static_cast<uint32_t>(tid - static_cast<uint64_t>(b) * tilesPerBatch);
        t = (remTid + b * TILE_PERM_PRIME_STEP) % tilesPerBatch;
    }
};

struct StreamMte3State {
    uint32_t slot = 0U;
    bool used0 = false;
    bool used1 = false;

    GEMV_INLINE bool IsCurUsed() const { return (slot == 0U) ? used0 : used1; }

    GEMV_INLINE void MarkCurAndFlip()
    {
        if (slot == 0U) {
            used0 = true;
            slot = 1U;
        } else {
            used1 = true;
            slot = 0U;
        }
    }

    GEMV_INLINE void Drain(const GemvCoreEvents& ev) const
    {
        if (used0) {
            WaitFlag<HardEvent::MTE3_V>(ev.mte3V0);
        }
        if (used1) {
            WaitFlag<HardEvent::MTE3_V>(ev.mte3V1);
        }
    }
};

template <typename TIn, typename TOut>
struct FastIoBufs {
    LocalTensor<TIn> aInAll;
    LocalTensor<float> a32;
    LocalTensor<TIn> xIn;
    LocalTensor<float> x32;
    LocalTensor<float> dots;
    LocalTensor<float> dotsOut;
    LocalTensor<TOut> y;
    LocalTensor<float> y32;
    LocalTensor<TIn> winIn;
    LocalTensor<TOut> winOut;
    LocalTensor<uint32_t> off;
    LocalTensor<uint32_t> storeOff;
    LocalTensor<uint64_t> ptr;

    template <uint32_t kAInElems, uint32_t kA32Elems, uint32_t kXPadElems>
    GEMV_INLINE void InitMatrixBufs(
        TPipe* pipe, TBuf<TPosition::VECCALC>& bAIn, TBuf<TPosition::VECCALC>& bA32, TBuf<TPosition::VECCALC>& bXIn,
        TBuf<TPosition::VECCALC>& bX32)
    {
        pipe->InitBuffer(bAIn, kAInElems * static_cast<uint32_t>(sizeof(TIn)));
        pipe->InitBuffer(bXIn, kXPadElems * static_cast<uint32_t>(sizeof(TIn)));
        aInAll = bAIn.Get<TIn>();
        xIn = bXIn.Get<TIn>();
        if constexpr (!std::is_same<TIn, float>::value) {
            pipe->InitBuffer(bA32, kA32Elems * sizeof(float));
            pipe->InitBuffer(bX32, kXPadElems * sizeof(float));
            a32 = bA32.Get<float>();
            x32 = bX32.Get<float>();
        }
    }

    template <uint32_t kOutBufElems>
    GEMV_INLINE void InitOutBufs(
        TPipe* pipe, TBuf<TPosition::VECCALC>& bDots, TBuf<TPosition::VECCALC>& bDotsOut, TBuf<TPosition::VECCALC>& bY,
        TBuf<TPosition::VECCALC>& bY32)
    {
        pipe->InitBuffer(bDots, kOutBufElems * sizeof(float));
        pipe->InitBuffer(bDotsOut, kOutBufElems * sizeof(float));
        pipe->InitBuffer(bY, kOutBufElems * sizeof(float));
        dots = bDots.Get<float>();
        dotsOut = bDotsOut.Get<float>();
        y = bY.Get<TOut>();
        if constexpr (!std::is_same<TOut, float>::value) {
            pipe->InitBuffer(bY32, kOutBufElems * sizeof(float));
            y32 = bY32.Get<float>();
        } else {
            y32 = y.template ReinterpretCast<float>();
        }
    }

    GEMV_INLINE void InitAuxBufs(
        TPipe* pipe, TBuf<TPosition::VECCALC>& bWin, TBuf<TPosition::VECCALC>& bOff,
        TBuf<TPosition::VECCALC>& bStoreOff, TBuf<TPosition::VECCALC>& bPtr)
    {
        InitAuxIoBufs<TIn, TOut>(pipe, bWin, bOff, bStoreOff, bPtr, winIn, winOut, off, storeOff, ptr);
    }
};

#define INIT_FAST_IO_TBUFS(ctxRef, pipePtr, aInN, a32N, xPadN, outN)                                 \
    TBuf<TPosition::VECCALC> bAIn;                                                                   \
    TBuf<TPosition::VECCALC> bA32;                                                                   \
    TBuf<TPosition::VECCALC> bXIn;                                                                   \
    TBuf<TPosition::VECCALC> bX32;                                                                   \
    TBuf<TPosition::VECCALC> bDots;                                                                  \
    TBuf<TPosition::VECCALC> bDotsOut;                                                               \
    TBuf<TPosition::VECCALC> bY;                                                                     \
    TBuf<TPosition::VECCALC> bY32;                                                                   \
    TBuf<TPosition::VECCALC> bWin;                                                                   \
    TBuf<TPosition::VECCALC> bOff;                                                                   \
    TBuf<TPosition::VECCALC> bStoreOff;                                                              \
    TBuf<TPosition::VECCALC> bPtr;                                                                   \
    (ctxRef).io.template InitMatrixBufs<(aInN), (a32N), (xPadN)>((pipePtr), bAIn, bA32, bXIn, bX32); \
    (ctxRef).io.template InitOutBufs<(outN)>((pipePtr), bDots, bDotsOut, bY, bY32);                  \
    (ctxRef).io.InitAuxBufs((pipePtr), bWin, bOff, bStoreOff, bPtr)

template <typename TIn, typename TOut>
GEMV_INLINE void FlushFastOutputBlock(
    GlobalTensor<TOut> yGm, const GemvBatchGeometry& geom, uint32_t yStart, uint32_t count,
    const GemvBatchedTilingData& tiling, bool betaZero, FastIoBufs<TIn, TOut>& io, const GemvCoreEvents& ev)
{
    ScaleAddBetaAndCast<TOut>(
        io.dotsOut, yGm, geom.startOffY, geom.incy64, yStart, count, tiling.alpha, tiling.beta, betaZero, io.y, io.y32,
        io.winOut, io.off, ev.mte2V2, ev.vMte22);
    LocalTensor<TOut> storeSrc = std::is_same<TOut, float>::value ? io.dotsOut.template ReinterpretCast<TOut>() : io.y;
    StoreVecFast<TOut>(
        yGm, geom.startOffY, geom.incy64, yStart, count, storeSrc, io.winOut, io.off, io.storeOff, ev.mte2V2, ev.vMte22,
        ev.vMte30, ev.mte3V0);
}

template <typename TOut>
GEMV_INLINE void StreamMte3StoreBlocks(
    GlobalTensor<TOut> yGm, const GemvBatchGeometry& geom, uint64_t gapYBytes, uint32_t yStart, uint32_t totalCnt,
    uint32_t slotBlocks, uint32_t slotElems, LocalTensor<TOut> storeSrc, LocalTensor<TOut> storeScrUb,
    LocalTensor<TOut> winOut, LocalTensor<uint32_t> offUb, const GemvCoreEvents& ev, StreamMte3State& st)
{
    for (uint32_t done = 0U; done < totalCnt; done += slotBlocks) {
        const uint32_t cnt = (totalCnt - done < slotBlocks) ? (totalCnt - done) : slotBlocks;
        const event_t curVM3 = (st.slot == 0U) ? ev.vMte30 : ev.vMte31;
        const event_t curM3V = (st.slot == 0U) ? ev.mte3V0 : ev.mte3V1;
        if (st.IsCurUsed()) {
            WaitFlag<HardEvent::MTE3_V>(curM3V);
        }
        LocalTensor<TOut> slotScr = storeScrUb[st.slot * slotElems];
        LocalTensor<TOut> expSrc = storeSrc[done];
        if (geom.incy64 < 0LL) {
            ReverseCopyToUb<TOut>(winOut, storeSrc[done], offUb, cnt);
            expSrc = winOut;
        }
        VecExpandTo32BBlocks<TOut>(slotScr, expSrc, cnt);
        SyncHard<HardEvent::V_MTE3>(curVM3);
        const uint64_t basePhys =
            static_cast<uint64_t>(CalcStridedBasePhys(geom.startOffY, geom.incy64, yStart + done, cnt));
        DataCopyExtParams cp{
            static_cast<uint16_t>(cnt), static_cast<uint32_t>(sizeof(TOut)), 0U, static_cast<uint32_t>(gapYBytes), 0U};
        DataCopyPad(yGm[basePhys], slotScr, cp);
        SetFlag<HardEvent::MTE3_V>(curM3V);
        st.MarkCurAndFlip();
    }
}

template <typename TIn, typename TOut>
GEMV_INLINE void PrepareShiftBankAndPrefetchA(
    GlobalTensor<TIn> aGm, GlobalTensor<TIn> xGm, const GemvBatchGeometry& geom, uint32_t m, uint32_t shiftStride,
    uint32_t colBegin, uint32_t firstCols, bool batchChanged, FastIoBufs<TIn, TOut>& io, LocalTensor<float> xShift,
    LocalTensor<uint32_t> shiftOff, const GemvCoreEvents& ev)
{
    LocalTensor<float> xPad = std::is_same<TIn, float>::value ? io.xIn.template ReinterpretCast<float>() : io.x32;
    if (batchChanged) {
        if constexpr (std::is_same<TIn, float>::value) {
            LoadVecFast<float>(
                xGm, geom.startOffX, geom.incx64, 0U, m, xPad[BLK_F32_ELEMS],
                io.winIn.template ReinterpretCast<float>(), io.off, ev.mte2V2, ev.vMte22);
        } else {
            LoadVecFast<TIn>(xGm, geom.startOffX, geom.incx64, 0U, m, io.xIn, io.winIn, io.off, ev.mte2V2, ev.vMte22);
        }
    }
    CopyFlat1D<TIn>(io.aInAll[0U], aGm, static_cast<uint64_t>(colBegin) * m, firstCols * m);
    SetFlag<HardEvent::MTE2_V>(ev.mte2V0);
    if (batchChanged) {
        if constexpr (!std::is_same<TIn, float>::value) {
            CastToF32<TIn>(xPad[BLK_F32_ELEMS], io.xIn, m);
        }
        Duplicate(xPad[0U], 0.0F, static_cast<int32_t>(BLK_F32_ELEMS));
        ZeroTailFloats(xPad, BLK_F32_ELEMS + m, AlignUpU32(BLK_F32_ELEMS + shiftStride, VEC_F32_ELEMS));
        Adds(xShift[0U], xPad[BLK_F32_ELEMS], 0.0F, static_cast<int32_t>(shiftStride));
        for (uint32_t s = 1U; s < BLK_F32_ELEMS; ++s) {
            Gather(
                xShift[s * shiftStride], xPad, shiftOff, (BLK_F32_ELEMS - s) * static_cast<uint32_t>(sizeof(float)),
                shiftStride);
        }
        PipeBarrier<PIPE_V>();
    }
}

template <typename TIn>
GEMV_INLINE void PrefetchNextATile(
    GlobalTensor<TIn> aGm, LocalTensor<TIn> aInAll, uint32_t slotElems, uint32_t nextSlot, uint32_t colBegin,
    uint32_t cOff, uint32_t nextOff, uint32_t totalC, uint32_t colTile, uint32_t m, const GemvCoreEvents& ev)
{
    if (nextOff >= totalC) {
        return;
    }
    const uint32_t nextCols = (totalC - nextOff < colTile) ? (totalC - nextOff) : colTile;
    const event_t nxtMte2V = (nextSlot == 0U) ? ev.mte2V0 : ev.mte2V1;
    const event_t nxtVMte2 = (nextSlot == 0U) ? ev.vMte20 : ev.vMte21;
    if (cOff >= colTile) {
        WaitFlag<HardEvent::V_MTE2>(nxtVMte2);
    }
    CopyFlat1D<TIn>(aInAll[nextSlot * slotElems], aGm, static_cast<uint64_t>(colBegin + nextOff) * m, nextCols * m);
    SetFlag<HardEvent::MTE2_V>(nxtMte2V);
}

template <typename TIn>
GEMV_INLINE LocalTensor<float> WaitAndCastATile(
    LocalTensor<TIn> aInAll, LocalTensor<float> a32Ub, uint32_t slotElems, uint32_t slot, uint32_t validElems,
    bool releaseEarly, const GemvCoreEvents& ev)
{
    const event_t curMte2V = (slot == 0U) ? ev.mte2V0 : ev.mte2V1;
    const event_t curVMte2 = (slot == 0U) ? ev.vMte20 : ev.vMte21;
    WaitFlag<HardEvent::MTE2_V>(curMte2V);
    LocalTensor<TIn> aSlotIn = aInAll[slot * slotElems];
    LocalTensor<float> aCur = std::is_same<TIn, float>::value ? aSlotIn.template ReinterpretCast<float>() : a32Ub;
    if constexpr (!std::is_same<TIn, float>::value) {
        Cast(aCur, aSlotIn, RoundMode::CAST_NONE, validElems);
        PipeBarrier<PIPE_V>();
        if (releaseEarly) {
            SetFlag<HardEvent::V_MTE2>(curVMte2);
        }
    }
    return aCur;
}

template <typename TIn, typename TOut>
struct FastTiledContext {
    GemvBatchedTilingData tiling;
    GemvBatchGeometry geom;
    GemvCoreEvents ev;
    GemvPtrCache ptrCache;
    TileLoopPlan plan;
    GlobalTensor<uint64_t> aArrayGm;
    GlobalTensor<uint64_t> xArrayGm;
    GlobalTensor<uint64_t> yArrayGm;
    FastIoBufs<TIn, TOut> io;
    bool betaZero;

    GEMV_INLINE bool Begin(
        GM_ADDR aArray, GM_ADDR xArray, GM_ADDR yArray, const GemvBatchedTilingData& tData, TPipe* pipe)
    {
        const uint32_t blockIdx = static_cast<uint32_t>(GetBlockIdx());
        if (tData.usedCoreNum == 0U || blockIdx >= tData.usedCoreNum || tData.batchCount == 0U || tData.m == 0U ||
            tData.tilesPerBatch == 0U) {
            return false;
        }
        tiling = tData;
        betaZero = (tiling.flags & GEMV_BATCHED_FLAG_BETA_ZERO) != 0U;
        geom.Init(tiling, false);
        InitPtrArrays(aArray, xArray, yArray, tiling.batchCount, aArrayGm, xArrayGm, yArrayGm);
        ev.InitBasic(pipe);
        plan.Init(blockIdx, tiling);
        return true;
    }

    template <bool AllowUnaligned = false>
    GEMV_INLINE bool PrepareTile(
        uint64_t tid, uint32_t outAlign, uint64_t yL2Off, uint32_t& colBegin, uint32_t& colEnd, bool& batchChanged,
        GlobalTensor<TIn>& aGm, GlobalTensor<TIn>& xGm, GlobalTensor<TOut>& yGm)
    {
        uint32_t b = 0U;
        uint32_t t = 0U;
        plan.DecodeTile(tid, tiling.tilesPerBatch, b, t);
        if constexpr (AllowUnaligned) {
            ComputeAlignedTileBounds(tiling.n, outAlign, tiling.tilesPerBatch, t, colBegin, colEnd);
        } else {
            ComputeGroupTileBounds(tiling.n, outAlign, tiling.tilesPerBatch, t, colBegin, colEnd);
        }
        if (colBegin >= colEnd) {
            return false;
        }
        batchChanged = ptrCache.FetchBatchPtrs(
            b, plan.bEnd, plan.batchContigMode, aArrayGm, xArrayGm, yArrayGm, io.ptr, ev.mte2S, ev.sMte2);
        SetBatchGlobalTensors<TIn, TOut>(ptrCache, geom, yL2Off, aGm, xGm, yGm);
        return true;
    }
};

template <typename Kernel, typename TIn, typename TOut>
GEMV_INLINE void RunShiftBankTile(
    Kernel* self, FastTiledContext<TIn, TOut>& ctx, uint64_t tid, uint32_t outAlign, uint32_t slotElems,
    uint32_t shiftStride, uint32_t colTile, LocalTensor<float> xShift, LocalTensor<uint32_t> shiftOff)
{
    uint32_t colBegin = 0U;
    uint32_t colEnd = 0U;
    bool batchChanged = false;
    GlobalTensor<TIn> aGm;
    GlobalTensor<TIn> xGm;
    GlobalTensor<TOut> yGm;
    if (!ctx.PrepareTile(tid, outAlign, 0ULL, colBegin, colEnd, batchChanged, aGm, xGm, yGm)) {
        return;
    }
    const uint32_t totalC = colEnd - colBegin;
    const uint32_t firstCols = (totalC < colTile) ? totalC : colTile;
    PrepareShiftBankAndPrefetchA<TIn, TOut>(
        aGm, xGm, ctx.geom, ctx.tiling.m, shiftStride, colBegin, firstCols, batchChanged, ctx.io, xShift, shiftOff,
        ctx.ev);
    uint32_t slot = 0U;
    uint32_t outBufStart = colBegin;
    uint32_t outBufCount = 0U;
    for (uint32_t cOff = 0U; cOff < totalC; cOff += colTile) {
        const uint32_t cCnt = (totalC - cOff < colTile) ? (totalC - cOff) : colTile;
        const uint32_t nextOff = cOff + colTile;
        const bool releaseEarly = (nextOff + colTile < totalC);
        PrefetchNextATile<TIn>(
            aGm, ctx.io.aInAll, slotElems, 1U - slot, colBegin, cOff, nextOff, totalC, colTile, ctx.tiling.m, ctx.ev);
        const uint32_t validElems = cCnt * ctx.tiling.m;
        LocalTensor<float> aCur =
            WaitAndCastATile<TIn>(ctx.io.aInAll, ctx.io.a32, slotElems, slot, validElems, releaseEarly, ctx.ev);
        self->ProcessColStep(
            aGm, yGm, aCur, cCnt, validElems, releaseEarly, nextOff >= totalC, slot, outBufStart, outBufCount);
        slot = 1U - slot;
    }
    SyncHard<HardEvent::V_MTE2>(ctx.ev.vMte22);
}

// ============================================================================
// Non-finite guard & exact per-column recompute for FlatPackT / FlatPackT-Mid
// ============================================================================
// In the shift-bank fast path, out-of-range neighbor lanes are multiplied by 0.0f.
// For all finite inputs, finite * 0.0f == 0.0f is exact; a cross-column leak can
// only occur when a neighbor element is NaN or +/-Inf, which produces NaN in the
// affected dot product and makes the reduced sum of dots non-finite. When any dot
// in a flush block is non-finite, recompute that range column-by-column with exact
// length m so neighboring columns never interact.
constexpr uint32_t RECOMPUTE_PROD_OFF = 576U;
constexpr uint32_t RECOMPUTE_SUM_OFF = PAIR_FACTOR * RECOMPUTE_PROD_OFF;

GEMV_INLINE void QueueDotSumCheck(LocalTensor<float> dots, LocalTensor<float> scratch, uint32_t cnt, event_t evtVS)
{
    LocalTensor<float> sumOut = scratch[VEC_F32_ELEMS];
    if (cnt <= VEC_F32_ELEMS) {
        WholeReduceSum(sumOut, dots, static_cast<int32_t>(cnt), 1, 1, 1, static_cast<int32_t>(VEC_REPEAT_BLK_STRIDE));
    } else {
        Adds(scratch, dots[0U], 0.0F, static_cast<int32_t>(VEC_F32_ELEMS));
        PipeBarrier<PIPE_V>();
        for (uint32_t off = VEC_F32_ELEMS; off < cnt; off += VEC_F32_ELEMS) {
            const uint32_t chunk = (cnt - off < VEC_F32_ELEMS) ? (cnt - off) : VEC_F32_ELEMS;
            Add(scratch, scratch, dots[off], static_cast<int32_t>(chunk));
            PipeBarrier<PIPE_V>();
        }
        WholeReduceSum(
            sumOut, scratch, static_cast<int32_t>(VEC_F32_ELEMS), 1, 1, 1, static_cast<int32_t>(VEC_REPEAT_BLK_STRIDE));
    }
    PipeBarrier<PIPE_V>();
    SetFlag<HardEvent::V_S>(evtVS);
}

GEMV_INLINE bool ConsumeDotSumCheck(LocalTensor<float> scratch, const GemvCoreEvents& ev)
{
    LocalTensor<float> sumOut = scratch[VEC_F32_ELEMS];
    WaitFlag<HardEvent::V_S>(ev.vS);
    const uint32_t bits = sumOut.template ReinterpretCast<uint32_t>().GetValue(0U);
    SyncHard<HardEvent::S_V>(ev.sV);
    return (bits & F32_EXP_MASK) == F32_EXP_MASK;
}

template <typename TIn>
GEMV_INLINE void RecomputeFlatRangeExact(
    GlobalTensor<TIn> aGm, LocalTensor<float> xShift, LocalTensor<float> workUb, LocalTensor<TIn> winIn,
    LocalTensor<float> dotsOut, uint32_t colStart, uint32_t colCnt, uint32_t m, const GemvCoreEvents& ev)
{
    LocalTensor<float> a32 = std::is_same<TIn, float>::value ? winIn.template ReinterpretCast<float>() : workUb[0U];
    LocalTensor<float> prod = workUb[RECOMPUTE_PROD_OFF];
    LocalTensor<float> sumOut = workUb[RECOMPUTE_SUM_OFF];
    DataCopyExtParams cpA{1U, static_cast<uint32_t>(m * sizeof(TIn)), 0U, 0U, 0U};
    DataCopyPadExtParams<TIn> noPadA{false, 0U, 0U, static_cast<TIn>(0.0F)};
    for (uint32_t j = 0U; j < colCnt; ++j) {
        DataCopyPad(winIn, aGm[static_cast<uint64_t>(colStart + j) * m], cpA, noPadA);
        SyncHard<HardEvent::MTE2_V>(ev.mte2V2);
        if constexpr (!std::is_same<TIn, float>::value) {
            Cast(a32, winIn, RoundMode::CAST_NONE, m);
            PipeBarrier<PIPE_V>();
        }
        Mul(prod, a32, xShift[0U], static_cast<int32_t>(m));
        PipeBarrier<PIPE_V>();
        for (uint32_t off = VEC_F32_ELEMS; off < m; off += VEC_F32_ELEMS) {
            const uint32_t chunk = (m - off < VEC_F32_ELEMS) ? (m - off) : VEC_F32_ELEMS;
            Add(prod[0U], prod[0U], prod[off], static_cast<int32_t>(chunk));
            PipeBarrier<PIPE_V>();
        }
        WholeReduceSum(
            sumOut, prod[0U], static_cast<int32_t>((m < VEC_F32_ELEMS) ? m : VEC_F32_ELEMS), 1, 1, 1,
            static_cast<int32_t>(VEC_REPEAT_BLK_STRIDE));
        SyncHard<HardEvent::V_S>(ev.vS);
        dotsOut.SetValue(j, sumOut.GetValue(0U));
        SyncHard<HardEvent::S_V>(ev.sV);
        SyncHard<HardEvent::V_MTE2>(ev.vMte22);
    }
}

template <typename TIn, typename TOut, bool kBetaZeroOnly = false>
GEMV_INLINE void GuardAndScaleFlatDots(
    GlobalTensor<TIn> aGm, GlobalTensor<TOut> yGm, const GemvBatchGeometry& geom, uint32_t yStart, uint32_t count,
    const GemvBatchedTilingData& tiling, bool betaZero, LocalTensor<float> xShift, LocalTensor<float> workUb,
    FastIoBufs<TIn, TOut>& io, const GemvCoreEvents& ev)
{
    QueueDotSumCheck(io.dotsOut, workUb, count, ev.vS);
    if constexpr (!kBetaZeroOnly) {
        if (!betaZero) {
            LoadVecFast<TOut>(
                yGm, geom.startOffY, geom.incy64, yStart, count, io.y, io.winOut, io.off, ev.mte2V2, ev.vMte22);
        }
    } else {
        (void)yGm;
        (void)geom;
        (void)betaZero;
    }
    if (__builtin_expect(ConsumeDotSumCheck(workUb, ev), 0)) {
        if constexpr (!kBetaZeroOnly) {
            if (!betaZero) {
                SyncHard<HardEvent::V_MTE2>(ev.vMte22);
            }
        }
        RecomputeFlatRangeExact<TIn>(aGm, xShift, workUb, io.winIn, io.dotsOut, yStart, count, tiling.m, ev);
    }
    if (tiling.alpha != 1.0F) {
        Muls(io.dotsOut, io.dotsOut, tiling.alpha, static_cast<int32_t>(count));
        PipeBarrier<PIPE_V>();
    }
    if constexpr (!kBetaZeroOnly) {
        if (!betaZero) {
            if constexpr (std::is_same<TOut, float>::value) {
                Axpy(io.dotsOut, io.y.template ReinterpretCast<float>(), tiling.beta, static_cast<int32_t>(count));
                PipeBarrier<PIPE_V>();
            } else {
                CastToF32<TOut>(io.y32, io.y, count);
                Axpy(io.dotsOut, io.y32, tiling.beta, static_cast<int32_t>(count));
                PipeBarrier<PIPE_V>();
            }
            SyncHard<HardEvent::V_MTE2>(ev.vMte22);
        }
    }
    if constexpr (!std::is_same<TOut, float>::value) {
        CastFromF32<TOut>(io.y, io.dotsOut, count);
    }
}

// ============================================================================
// Kernel 3A: Dedicated Lean Zero-Gather Shift-Bank FlatPackT Kernel (17 <= m <= 129)
// ============================================================================
template <typename TIn, typename TOut, bool singleTile = false>
class GemvBatchedTFlatKernel {
public:
    GEMV_INLINE void Process(
        GM_ADDR aArray, GM_ADDR xArray, GM_ADDR yArray, const GemvBatchedTilingData& tiling, TPipe* pipe)
    {
        if (!ctx_.Begin(aArray, xArray, yArray, tiling, pipe)) {
            return;
        }
        if constexpr (!singleTile) {
            if (!ctx_.plan.batchContigMode && tiling.batchCount >= tiling.usedCoreNum) {
                const uint64_t block = ctx_.plan.loopStart;
                const uint64_t totalTiles = ctx_.plan.loopEnd;
                ctx_.plan.loopStart = SafeDivU64Common(block * totalTiles, tiling.usedCoreNum);
                ctx_.plan.loopEnd = SafeDivU64Common((block + 1ULL) * totalTiles, tiling.usedCoreNum);
                ctx_.plan.loopStep = 1ULL;
            }
        }
        INIT_FAST_IO_TBUFS(
            ctx_, pipe, (singleTile ? 1U : PING_PONG_SLOTS) * kSlotElems, kSlotElems, kXPadElems, T_FLAT_OUT_BUF);
        TBuf<TPosition::VECCALC> bXShift;
        TBuf<TPosition::VECCALC> bWork;
        TBuf<TPosition::VECCALC> bStoreScr;
        TBuf<TPosition::VECCALC> bShiftOff;
        InitFlatState(pipe, bXShift, bWork, bStoreScr, bShiftOff);
        if constexpr (singleTile) {
            RunSingleTile(ctx_.plan.loopStart);
            return;
        }
        for (uint64_t tid = ctx_.plan.loopStart; tid < ctx_.plan.loopEnd; tid += ctx_.plan.loopStep) {
            RunShiftBankTile(this, ctx_, tid, kOutAlign, kSlotElems, shiftStride_, colTile_, xShift_, shiftOffUb_);
        }
        mte3State_.Drain(ctx_.ev);
    }

    GEMV_INLINE void ProcessColStep(
        GlobalTensor<TIn> aGm, GlobalTensor<TOut> yGm, LocalTensor<float> aCur, uint32_t cCnt, uint32_t validElems,
        bool releaseEarly, bool isLast, uint32_t slot, uint32_t& outBufStart, uint32_t& outBufCount)
    {
        const uint32_t curG = (cCnt + BLK_F32_MASK) / BLK_F32_ELEMS;
        ZeroTailFloats(
            aCur, validElems, AlignUpU32(curG * BLK_F32_ELEMS * ctx_.tiling.m + kFlatTailGuardElems, VEC_F32_ELEMS));
        ComputeFlatDots(aCur, curG, releaseEarly, slot);

        WholeReduceSum(
            ctx_.io.dotsOut[outBufCount], workUb_[0U], static_cast<int32_t>(VEC_F32_ELEMS),
            static_cast<int32_t>(curG * BLK_F32_ELEMS), 1, 1, static_cast<int32_t>(VEC_REPEAT_BLK_STRIDE));
        PipeBarrier<PIPE_V>();
        outBufCount += cCnt;
        FlushIfNeeded(aGm, yGm, isLast, outBufStart, outBufCount);
    }

private:
    static constexpr uint32_t kOutAlign = AlignElems<TOut>();
    static constexpr uint32_t kSingleTileSlotElems = 14592U;
    static constexpr uint32_t kSlotElems =
        singleTile ? kSingleTileSlotElems :
                     (std::is_same<TIn, float>::value ? T_SLOT_ELEMS_F32_FLAT : T_SLOT_ELEMS_F16_FLAT);
    static constexpr uint32_t kXPadElems = 256U;
    static constexpr uint32_t kFlatScrSlotBlocks = 64U;
    static constexpr uint32_t kFlatScrSlotElems = kFlatScrSlotBlocks * kOutAlign;
    static constexpr uint32_t kFlatTailGuardElems = 72U;
    static constexpr uint32_t kSlotGuardElems = 128U;
    static constexpr uint32_t kSingleMaxGroups = 14U;
    static constexpr uint32_t kOneSliceMaxGroups = 24U;
    static constexpr uint32_t kMultiSliceMaxGroups = 12U;
    static constexpr uint32_t kFlatShiftMaxStride = 192U;
    static constexpr uint32_t kFlatWorkElems = 12288U;
    static constexpr uint32_t kFlatWorkHalfElems = kFlatWorkElems / PAIR_FACTOR;
    static constexpr uint32_t kFlatShiftOffElems = 256U;
    static constexpr uint32_t kFlatGroupRepStrideBlks = BLK_F32_ELEMS * VEC_REPEAT_BLK_STRIDE;
    static constexpr uint32_t kFlatGroupVecElems = BLK_F32_ELEMS * VEC_F32_ELEMS;

    FastTiledContext<TIn, TOut> ctx_;
    StreamMte3State mte3State_{};
    LocalTensor<float> xShift_;
    LocalTensor<float> workUb_;
    LocalTensor<TOut> storeScrUb_;
    LocalTensor<uint32_t> shiftOffUb_;
    bool useStreamMte3_ = false;
    uint32_t nSlices_ = 1U;
    uint32_t shiftStride_ = VEC_F32_ELEMS;
    uint32_t colTile_ = BLK_F32_ELEMS;
    uint64_t gapYBytes_ = 0ULL;
    uint32_t blkOffK_[BLK_F32_ELEMS];
    uint32_t shiftOffK_[BLK_F32_ELEMS];

    GEMV_INLINE void RunSingleTile(uint64_t tid)
    {
        uint32_t colBegin = 0U;
        uint32_t colEnd = 0U;
        bool batchChanged = false;
        GlobalTensor<TIn> aGm;
        GlobalTensor<TIn> xGm;
        GlobalTensor<TOut> yGm;
        if (!ctx_.PrepareTile(tid, kOutAlign, 0ULL, colBegin, colEnd, batchChanged, aGm, xGm, yGm)) {
            return;
        }
        const uint32_t cols = colEnd - colBegin;
        PrepareShiftBankAndPrefetchA<TIn, TOut>(
            aGm, xGm, ctx_.geom, ctx_.tiling.m, shiftStride_, colBegin, cols, batchChanged, ctx_.io, xShift_,
            shiftOffUb_, ctx_.ev);
        const uint32_t validElems = cols * ctx_.tiling.m;
        LocalTensor<float> aCur =
            WaitAndCastATile<TIn>(ctx_.io.aInAll, ctx_.io.a32, kSlotElems, 0U, validElems, false, ctx_.ev);
        uint32_t outCount = 0U;
        ProcessColStep(aGm, yGm, aCur, cols, validElems, false, true, 0U, colBegin, outCount);
    }

    GEMV_INLINE void InitFlatState(
        TPipe* pipe, TBuf<TPosition::VECCALC>& bXShift, TBuf<TPosition::VECCALC>& bWork,
        TBuf<TPosition::VECCALC>& bStoreScr, TBuf<TPosition::VECCALC>& bShiftOff)
    {
        nSlices_ = (ctx_.tiling.m + BLK_F32_MASK + VEC_F32_MASK) / VEC_F32_ELEMS;
        shiftStride_ = nSlices_ * VEC_F32_ELEMS;
        const uint32_t maxGCap =
            singleTile ? kSingleMaxGroups : ((nSlices_ == 1U) ? kOneSliceMaxGroups : kMultiSliceMaxGroups);
        const uint32_t bySlot = SafeDivU32(kSlotElems - kSlotGuardElems, BLK_F32_ELEMS * ctx_.tiling.m);
        uint32_t maxG = (bySlot < maxGCap) ? ((bySlot > 0U) ? bySlot : 1U) : maxGCap;
        if constexpr (!singleTile && kOutAlign > BLK_F32_ELEMS) {
            maxG = (maxG >= PAIR_FACTOR) ? (maxG & ~1U) : PAIR_FACTOR;
        }
        colTile_ = maxG * BLK_F32_ELEMS;

        if constexpr (!singleTile) {
            ctx_.ev.InitPingPongExtra(pipe);
        }
        pipe->InitBuffer(bXShift, BLK_F32_ELEMS * kFlatShiftMaxStride * sizeof(float));
        pipe->InitBuffer(bWork, kFlatWorkElems * sizeof(float));
        pipe->InitBuffer(bShiftOff, kFlatShiftOffElems * sizeof(uint32_t));
        xShift_ = bXShift.Get<float>();
        workUb_ = bWork.Get<float>();
        shiftOffUb_ = bShiftOff.Get<uint32_t>();

        gapYBytes_ =
            (ctx_.geom.absIncy > 0ULL) ? ((ctx_.geom.absIncy - 1ULL) * static_cast<uint64_t>(sizeof(TOut))) : 0ULL;
        useStreamMte3_ = !singleTile && (ctx_.geom.absIncy > SMALL_STRIDE_MAX_U64) && (gapYBytes_ <= UINT32_MAX_U64);
        if constexpr (!singleTile) {
            if (useStreamMte3_) {
                ctx_.ev.InitStreamMte3(pipe);
                pipe->InitBuffer(bStoreScr, PING_PONG_SLOTS * kFlatScrSlotBlocks * ALIGN_BYTES);
                storeScrUb_ = bStoreScr.Get<TOut>();
            }
        }
        InitStoreMergeOffsets<TOut, singleTile>(
            ctx_.io.storeOff, ctx_.geom.incy64, ctx_.tiling.n, ctx_.ev.vS, ctx_.ev.sV);
        BuildLinearByteOffsets(shiftOffUb_, 0, static_cast<int32_t>(sizeof(float)), shiftStride_);
        const uint32_t m = ctx_.tiling.m;
        for (uint32_t k = 0U; k < BLK_F32_ELEMS; ++k) {
            const uint32_t pos = k * m;
            blkOffK_[k] = pos & ~BLK_F32_MASK;
            shiftOffK_[k] = (pos & BLK_F32_MASK) * shiftStride_;
        }
    }

    GEMV_INLINE void ComputeFlatDots(LocalTensor<float> aCur, uint32_t curG, bool releaseEarly, uint32_t slot)
    {
        LocalTensor<float> prod = workUb_[0U];
        const uint8_t gReps = static_cast<uint8_t>(curG);
        const BinaryRepeatParams mulSmallP(
            1U, 1U, 1U, static_cast<uint8_t>(kFlatGroupRepStrideBlks), static_cast<uint8_t>(ctx_.tiling.m), 0U);
        for (uint32_t k = 0U; k < BLK_F32_ELEMS; ++k) {
            Mul(prod[k * VEC_F32_ELEMS], aCur[blkOffK_[k]], xShift_[shiftOffK_[k]],
                static_cast<uint64_t>(VEC_F32_ELEMS), gReps, mulSmallP);
        }
        PipeBarrier<PIPE_V>();
        if constexpr (singleTile) {
            for (uint32_t sl = 1U; sl < nSlices_; ++sl) {
                const uint32_t sOff = sl * VEC_F32_ELEMS;
                for (uint32_t k = 0U; k < BLK_F32_ELEMS; ++k) {
                    MulAddDst(
                        prod[k * VEC_F32_ELEMS], aCur[blkOffK_[k] + sOff], xShift_[shiftOffK_[k] + sOff],
                        static_cast<uint64_t>(VEC_F32_ELEMS), gReps, mulSmallP);
                }
                PipeBarrier<PIPE_V>();
            }
            return;
        }
        if (nSlices_ > 1U) {
            LocalTensor<float> tmp = workUb_[kFlatWorkHalfElems];
            for (uint32_t sl = 1U; sl < nSlices_; ++sl) {
                const uint32_t sOff = sl * VEC_F32_ELEMS;
                for (uint32_t k = 0U; k < BLK_F32_ELEMS; ++k) {
                    Mul(tmp[k * VEC_F32_ELEMS], aCur[blkOffK_[k] + sOff], xShift_[shiftOffK_[k] + sOff],
                        static_cast<uint64_t>(VEC_F32_ELEMS), gReps, mulSmallP);
                }
                PipeBarrier<PIPE_V>();
                Add(prod, prod, tmp, static_cast<int32_t>(curG * kFlatGroupVecElems));
                PipeBarrier<PIPE_V>();
            }
        }
        if constexpr (std::is_same<TIn, float>::value) {
            if (releaseEarly) {
                SetFlag<HardEvent::V_MTE2>((slot == 0U) ? ctx_.ev.vMte20 : ctx_.ev.vMte21);
            }
        }
    }

    GEMV_INLINE void FlushIfNeeded(
        GlobalTensor<TIn> aGm, GlobalTensor<TOut> yGm, bool isLast, uint32_t& outBufStart, uint32_t& outBufCount)
    {
        if constexpr (!singleTile) {
            if (!isLast && outBufCount < T_FLAT_FLUSH_THRESH && (outBufCount + colTile_ <= T_FLAT_OUT_BUF)) {
                return;
            }
        }
        if (outBufCount == 0U) {
            return;
        }
        constexpr bool kBetaZeroOnly = singleTile || (sizeof(TIn) == F16_BYTES);
        GuardAndScaleFlatDots<TIn, TOut, kBetaZeroOnly>(
            aGm, yGm, ctx_.geom, outBufStart, outBufCount, ctx_.tiling, ctx_.betaZero, xShift_, workUb_, ctx_.io,
            ctx_.ev);
        LocalTensor<TOut> storeSrc =
            std::is_same<TOut, float>::value ? ctx_.io.dotsOut.template ReinterpretCast<TOut>() : ctx_.io.y;
        if constexpr (singleTile) {
            StoreVecSmallStride<TOut>(
                yGm, ctx_.geom.startOffY, ctx_.geom.incy64, ctx_.geom.absIncy, outBufStart, outBufCount, storeSrc,
                ctx_.io.winOut, ctx_.io.off, ctx_.io.storeOff, ctx_.ev.mte2V2, ctx_.ev.vMte22, ctx_.ev.vMte30,
                ctx_.ev.mte3V0);
        } else if (useStreamMte3_) {
            StreamMte3StoreBlocks<TOut>(
                yGm, ctx_.geom, gapYBytes_, outBufStart, outBufCount, kFlatScrSlotBlocks, kFlatScrSlotElems, storeSrc,
                storeScrUb_, ctx_.io.winOut, ctx_.io.off, ctx_.ev, mte3State_);
        } else {
            StoreVecUnitOrSmall<TOut>(
                yGm, ctx_.geom.startOffY, ctx_.geom.incy64, outBufStart, outBufCount, storeSrc, ctx_.io.winOut,
                ctx_.io.off, ctx_.io.storeOff, ctx_.ev.mte2V2, ctx_.ev.vMte22, ctx_.ev.vMte30, ctx_.ev.mte3V0);
        }
        outBufStart += outBufCount;
        outBufCount = 0U;
    }
};

// ============================================================================
// Kernel 3A2: Dedicated Lean Zero-Gather Shift-Bank FlatPackT-Mid Kernel (130 <= m <= 520)
// ============================================================================
template <typename TIn, typename TOut>
class GemvBatchedTFlatMidKernel {
public:
    GEMV_INLINE void Process(
        GM_ADDR aArray, GM_ADDR xArray, GM_ADDR yArray, const GemvBatchedTilingData& tiling, TPipe* pipe)
    {
        if (!ctx_.Begin(aArray, xArray, yArray, tiling, pipe)) {
            return;
        }
        if constexpr (sizeof(TIn) == F16_BYTES && std::is_same<TOut, float>::value) {
            if (!ctx_.plan.batchContigMode && !ctx_.betaZero && ctx_.geom.absIncx > SMALL_STRIDE_MAX_U64 &&
                ctx_.geom.absIncy > SMALL_STRIDE_MAX_U64) {
                // Keep neighboring column tiles on the same core to reuse the strided x.
                const uint64_t block = ctx_.plan.loopStart;
                const uint64_t totalTiles = ctx_.plan.loopEnd;
                ctx_.plan.loopStart = SafeDivU64Common(block * totalTiles, tiling.usedCoreNum);
                ctx_.plan.loopEnd = SafeDivU64Common((block + 1ULL) * totalTiles, tiling.usedCoreNum);
                ctx_.plan.loopStep = 1ULL;
            }
        }
        INIT_FAST_IO_TBUFS(ctx_, pipe, PING_PONG_SLOTS * kSlotElems, kSlotElems, kXPadElems, kMidOutBuf);
        TBuf<TPosition::VECCALC> bXShift;
        TBuf<TPosition::VECCALC> bWork;
        TBuf<TPosition::VECCALC> bSums;
        TBuf<TPosition::VECCALC> bShiftOff;
        InitMidState(pipe, bXShift, bWork, bSums, bShiftOff);
        for (uint64_t tid = ctx_.plan.loopStart; tid < ctx_.plan.loopEnd; tid += ctx_.plan.loopStep) {
            RunShiftBankTile(this, ctx_, tid, kOutAlign, kSlotElems, shiftStride_, colTile_, xShift_, shiftOffUb_);
        }
    }

    GEMV_INLINE void ProcessColStep(
        GlobalTensor<TIn> aGm, GlobalTensor<TOut> yGm, LocalTensor<float> aCur, uint32_t cCnt, uint32_t validElems,
        bool releaseEarly, bool isLast, uint32_t slot, uint32_t& outBufStart, uint32_t& outBufCount)
    {
        ZeroTailFloats(aCur, validElems, AlignUpU32(validElems + VEC_F32_ELEMS, VEC_F32_ELEMS));

        const uint32_t m = ctx_.tiling.m;
        const uint32_t ss = shiftStride_;
        uint32_t pos = 0U;
        for (uint32_t c = 0U; c < cCnt; ++c) {
            Mul(workUb_[c * ss], aCur[pos & ~BLK_F32_MASK], xShift_[(pos & BLK_F32_MASK) * ss],
                static_cast<int32_t>(ss));
            pos += m;
        }
        PipeBarrier<PIPE_V>();
        if constexpr (std::is_same<TIn, float>::value) {
            if (releaseEarly) {
                SetFlag<HardEvent::V_MTE2>((slot == 0U) ? ctx_.ev.vMte20 : ctx_.ev.vMte21);
            }
        }

        ReduceMidDots(ctx_.io.dotsOut[outBufCount], cCnt);
        outBufCount += cCnt;

        const bool alignedReady = (outBufCount >= kMidFlushThresh);
        if (isLast || alignedReady || (outBufCount + colTile_ > kMidOutBuf)) {
            const uint32_t flushCnt = outBufCount;
            if (flushCnt > 0U) {
                GuardAndScaleFlatDots<TIn, TOut>(
                    aGm, yGm, ctx_.geom, outBufStart, flushCnt, ctx_.tiling, ctx_.betaZero, xShift_, workUb_, ctx_.io,
                    ctx_.ev);
                LocalTensor<TOut> storeSrc =
                    std::is_same<TOut, float>::value ? ctx_.io.dotsOut.template ReinterpretCast<TOut>() : ctx_.io.y;
                StoreVecFast<TOut>(
                    yGm, ctx_.geom.startOffY, ctx_.geom.incy64, outBufStart, flushCnt, storeSrc, ctx_.io.winOut,
                    ctx_.io.off, ctx_.io.storeOff, ctx_.ev.mte2V2, ctx_.ev.vMte22, ctx_.ev.vMte30, ctx_.ev.mte3V0);
                outBufStart += flushCnt;
                outBufCount = 0U;
            }
        }
    }

private:
    static constexpr uint32_t kOutAlign = AlignElems<TOut>();
    static constexpr uint32_t kSlotElems = 8704U;
    static constexpr uint32_t kMaxCols = 16U;
    static constexpr uint32_t kXPadElems = 640U;
    static constexpr uint32_t kMidOutBuf = 512U;
    static constexpr uint32_t kMidFlushThresh = 384U;
    static constexpr uint32_t kMidDefaultShiftStride = 192U;
    static constexpr uint32_t kMidSlotGuardElems = 128U;
    static constexpr uint32_t kMidMaxShiftStride = 576U;
    static constexpr uint32_t kMidSumsPerCol = kMidMaxShiftStride / BLK_F32_ELEMS;
    static constexpr uint32_t kMidSumsRepStrideBlks = kMidSumsPerCol / BLK_F32_ELEMS;

    FastTiledContext<TIn, TOut> ctx_;
    LocalTensor<float> xShift_;
    LocalTensor<float> workUb_;
    LocalTensor<float> sumsUb_;
    LocalTensor<uint32_t> shiftOffUb_;
    uint32_t shiftStride_ = kMidDefaultShiftStride;
    uint32_t colTile_ = 1U;

    GEMV_INLINE void InitMidState(
        TPipe* pipe, TBuf<TPosition::VECCALC>& bXShift, TBuf<TPosition::VECCALC>& bWork,
        TBuf<TPosition::VECCALC>& bSums, TBuf<TPosition::VECCALC>& bShiftOff)
    {
        ctx_.ev.InitPingPongExtra(pipe);
        shiftStride_ = AlignUpU32(ctx_.tiling.m + BLK_F32_MASK, VEC_F32_ELEMS);
        const uint32_t bySlot = SafeDivU32(kSlotElems - kMidSlotGuardElems, ctx_.tiling.m);
        colTile_ = (bySlot < kMaxCols) ? ((bySlot > 0U) ? bySlot : 1U) : kMaxCols;

        pipe->InitBuffer(bXShift, BLK_F32_ELEMS * kMidMaxShiftStride * sizeof(float));
        pipe->InitBuffer(bWork, kMaxCols * kMidMaxShiftStride * sizeof(float));
        pipe->InitBuffer(bSums, kMaxCols * kMidSumsPerCol * sizeof(float));
        pipe->InitBuffer(bShiftOff, kXPadElems * sizeof(uint32_t));
        xShift_ = bXShift.Get<float>();
        workUb_ = bWork.Get<float>();
        sumsUb_ = bSums.Get<float>();
        shiftOffUb_ = bShiftOff.Get<uint32_t>();

        InitStoreMergeOffsets<TOut>(ctx_.io.storeOff, ctx_.geom.incy64, ctx_.tiling.n, ctx_.ev.vS, ctx_.ev.sV);
        BuildLinearByteOffsets(shiftOffUb_, 0, static_cast<int32_t>(sizeof(float)), shiftStride_);
    }

    GEMV_INLINE void ReduceMidDots(LocalTensor<float> dotDst, uint32_t cCnt)
    {
        BlockReduceSumContig(sumsUb_, workUb_, cCnt * shiftStride_);
        if (shiftStride_ <= REDUCE_CONTIG_BLOCK_ELEMS) {
            WholeReduceSum(
                dotDst, sumsUb_, static_cast<int32_t>(shiftStride_ / BLK_F32_ELEMS), static_cast<int32_t>(cCnt), 1, 1,
                static_cast<int32_t>(shiftStride_ / VEC_F32_ELEMS));
        } else {
            const uint8_t repBlks = static_cast<uint8_t>(kMidSumsRepStrideBlks);
            Add(sumsUb_[0U], sumsUb_[0U], sumsUb_[VEC_F32_ELEMS], static_cast<uint64_t>(BLK_F32_ELEMS),
                static_cast<uint8_t>(cCnt), BinaryRepeatParams(1U, 1U, 1U, repBlks, repBlks, repBlks));
            PipeBarrier<PIPE_V>();
            WholeReduceSum(
                dotDst, sumsUb_, static_cast<int32_t>(VEC_F32_ELEMS), static_cast<int32_t>(cCnt), 1, 1,
                static_cast<int32_t>(kMidSumsRepStrideBlks));
        }
        PipeBarrier<PIPE_V>();
    }
};

// ============================================================================
// Kernel 3A3: Dedicated Ultra-Lean Tiny-M=1 Trans=T/C Kernel (m == 1, n <= 16, beta == 0)
// ============================================================================
struct T1TinyTBufs {
    TBuf<TPosition::VECCALC> bufAIn;
    TBuf<TPosition::VECCALC> bufA32;
    TBuf<TPosition::VECCALC> bufXIn;
    TBuf<TPosition::VECCALC> bufXPack;
    TBuf<TPosition::VECCALC> bufX32;
    TBuf<TPosition::VECCALC> bufXExp;
    TBuf<TPosition::VECCALC> bufBrcb;
    TBuf<TPosition::VECCALC> bufOut;
    TBuf<TPosition::VECCALC> bufY;
    TBuf<TPosition::VECCALC> bufYSlot;
    TBuf<TPosition::VECCALC> bufYMerged;
    TBuf<TPosition::VECCALC> bufMergeOff;
    TBuf<TPosition::VECCALC> bufOff;
    TBuf<TPosition::VECCALC> bufContigOff;
    TBuf<TPosition::VECCALC> bufPtr;
};

template <typename TIn, typename TOut>
class GemvBatchedT1TinyKernel {
public:
    GEMV_INLINE void Process(
        GM_ADDR aArray, GM_ADDR xArray, GM_ADDR yArray, const GemvBatchedTilingData& tiling, TPipe* pipe)
    {
        const uint32_t blockIdx = static_cast<uint32_t>(GetBlockIdx());
        if (tiling.usedCoreNum == 0U || blockIdx >= tiling.usedCoreNum || tiling.batchCount == 0U) {
            return;
        }
        ComputeBatchRange(blockIdx, tiling.batchCount, tiling.usedCoreNum, bBegin_, bEnd_);
        if (bBegin_ >= bEnd_) {
            return;
        }
        T1TinyTBufs tbufs;
        InitState(aArray, xArray, yArray, tiling, pipe, tbufs);
        for (uint32_t b0 = bBegin_; b0 < bEnd_; b0 += kChunk) {
            ProcessChunk(b0);
        }
    }

private:
    static constexpr uint32_t kAElems = AlignElems<TIn>();
    static constexpr uint32_t kChunk = 32U;
    static constexpr uint32_t kSub = 8U;
    static constexpr uint32_t kTinyMaxN = 16U;
    static constexpr uint32_t kTinyBrcbElems = 128U;
    static constexpr uint32_t kTinyF32RepBlks = kTinyMaxN / BLK_F32_ELEMS;
    static constexpr uint32_t kMergeWinOff = 32U;
    static constexpr uint32_t kMergeSlotStride = 288U;
    static constexpr uint32_t kMergedOutStride = 256U;
    static constexpr uint32_t kContigWinOff = 512U;
    static constexpr uint32_t kContigMergeMax = 2048U;
    static constexpr uint32_t kSubMergeOff = kChunk * kTinyMaxN;
    static constexpr uint32_t kSubRevOff = kSubMergeOff + kMergedOutStride;

    GemvBatchedTilingData tiling_{};
    GemvCoreEvents ev_{};
    GlobalTensor<uint64_t> aArrayGm_;
    GlobalTensor<uint64_t> xArrayGm_;
    GlobalTensor<uint64_t> yArrayGm_;
    LocalTensor<TIn> aInUb_;
    LocalTensor<float> a32Ub_;
    LocalTensor<TIn> xInUb_;
    LocalTensor<TIn> xPackUb_;
    LocalTensor<float> x32Ub_;
    LocalTensor<float> xExpF_;
    LocalTensor<float> brcbUb_;
    LocalTensor<float> outF_;
    LocalTensor<TOut> yOutUb_;
    LocalTensor<TOut> ySlotUb_;
    LocalTensor<TOut> yMergedUb_;
    LocalTensor<uint32_t> mergeOffUb_;
    LocalTensor<uint32_t> offUb_;
    LocalTensor<uint32_t> contigOffUb_;
    LocalTensor<uint64_t> ptrUb_;

    uint32_t bBegin_ = 0U;
    uint32_t bEnd_ = 0U;
    uint32_t n_ = 0U;
    uint32_t absIncy_ = 1U;
    uint32_t spanY_ = 1U;
    uint32_t contigElemBytes_ = F32_BYTES;
    uint64_t aStrideB_ = 0ULL;
    uint64_t xStrideB_ = 0ULL;
    uint64_t yStrideB_ = 0ULL;
    bool nonUnitAlpha_ = false;
    bool contigOffReady_ = false;
    bool contigMergeReady_ = false;
    bool subOffReady_ = false;
    uint64_t yAddrs_[kSub] = {};

    GEMV_INLINE void InitState(
        GM_ADDR aArray, GM_ADDR xArray, GM_ADDR yArray, const GemvBatchedTilingData& tiling, TPipe* pipe,
        T1TinyTBufs& tb)
    {
        tiling_ = tiling;
        n_ = tiling_.n;
        absIncy_ = static_cast<uint32_t>(tiling_.incy > 0 ? tiling_.incy : -tiling_.incy);
        spanY_ = 1U + (n_ - 1U) * absIncy_;
        nonUnitAlpha_ = (tiling_.alpha != 1.0F);
        aStrideB_ = static_cast<uint64_t>(n_) * static_cast<uint64_t>(sizeof(TIn));
        xStrideB_ = static_cast<uint64_t>(sizeof(TIn));
        yStrideB_ = static_cast<uint64_t>(spanY_) * static_cast<uint64_t>(sizeof(TOut));
        const bool hshFast = (std::is_same<TIn, half>::value && std::is_same<TOut, half>::value && !nonUnitAlpha_);
        contigElemBytes_ = hshFast ? F16_BYTES : F32_BYTES;

        InitPtrArrays(aArray, xArray, yArray, tiling_.batchCount, aArrayGm_, xArrayGm_, yArrayGm_);
        pipe->InitBuffer(tb.bufAIn, kChunk * kTinyMaxN * sizeof(TIn));
        if constexpr (!std::is_same<TIn, float>::value) {
            pipe->InitBuffer(tb.bufA32, kChunk * kTinyMaxN * sizeof(float));
            pipe->InitBuffer(tb.bufX32, kChunk * sizeof(float));
            a32Ub_ = tb.bufA32.Get<float>();
            x32Ub_ = tb.bufX32.Get<float>();
        }
        pipe->InitBuffer(tb.bufXIn, kSub * kAElems * sizeof(TIn));
        pipe->InitBuffer(tb.bufXPack, kChunk * sizeof(TIn));
        pipe->InitBuffer(tb.bufXExp, kChunk * kTinyMaxN * sizeof(float));
        pipe->InitBuffer(tb.bufBrcb, kTinyBrcbElems * sizeof(float));
        pipe->InitBuffer(tb.bufOut, kChunk * kTinyMaxN * sizeof(float));
        if constexpr (!std::is_same<TOut, float>::value) {
            pipe->InitBuffer(tb.bufY, kChunk * kTinyMaxN * sizeof(TOut));
            yOutUb_ = tb.bufY.Get<TOut>();
        }
        if (tiling_.incy != 1) {
            pipe->InitBuffer(tb.bufYSlot, (kContigWinOff + kContigMergeMax) * sizeof(TOut));
            pipe->InitBuffer(tb.bufYMerged, kContigMergeMax * sizeof(TOut));
            pipe->InitBuffer(tb.bufMergeOff, kContigMergeMax * sizeof(uint32_t));
            ySlotUb_ = tb.bufYSlot.Get<TOut>();
            yMergedUb_ = tb.bufYMerged.Get<TOut>();
            mergeOffUb_ = tb.bufMergeOff.Get<uint32_t>();
        }
        pipe->InitBuffer(tb.bufOff, kSub * sizeof(uint32_t));
        pipe->InitBuffer(tb.bufContigOff, (kSubRevOff + kTinyMaxN) * sizeof(uint32_t));
        pipe->InitBuffer(tb.bufPtr, PTR_ARRAY_COUNT * kChunk * sizeof(uint64_t));

        aInUb_ = tb.bufAIn.Get<TIn>();
        xInUb_ = tb.bufXIn.Get<TIn>();
        xPackUb_ = tb.bufXPack.Get<TIn>();
        xExpF_ = tb.bufXExp.Get<float>();
        brcbUb_ = tb.bufBrcb.Get<float>();
        outF_ = tb.bufOut.Get<float>();
        offUb_ = tb.bufOff.Get<uint32_t>();
        contigOffUb_ = tb.bufContigOff.Get<uint32_t>();
        ptrUb_ = tb.bufPtr.Get<uint64_t>();
        ev_.InitBasic(pipe);
    }

    GEMV_INLINE bool CheckChunkContig(uint32_t cnt, uint64_t a0, uint64_t x0, uint64_t y0) const
    {
        if (cnt < PAIR_FACTOR) {
            return false;
        }
        for (uint32_t i = 1U; i < cnt; ++i) {
            if (ptrUb_.GetValue(i) != a0 + static_cast<uint64_t>(i) * aStrideB_ ||
                ptrUb_.GetValue(kChunk + i) != x0 + static_cast<uint64_t>(i) * xStrideB_ ||
                ptrUb_.GetValue(PTR_Y_SLOT * kChunk + i) != y0 + static_cast<uint64_t>(i) * yStrideB_) {
                return false;
            }
        }
        return true;
    }

    GEMV_INLINE void EnsureContigOffsets()
    {
        if (contigOffReady_) {
            return;
        }
        const uint32_t maxB = (bEnd_ - bBegin_ < kChunk) ? (bEnd_ - bBegin_) : kChunk;
        for (uint32_t i = 0U; i < maxB; ++i) {
            const uint32_t offVal = i * contigElemBytes_;
            const uint32_t baseJ = i * n_;
            for (uint32_t j = 0U; j < n_; ++j) {
                contigOffUb_.SetValue(baseJ + j, offVal);
            }
        }
        SyncHard<HardEvent::S_V>(ev_.sV);
        contigOffReady_ = true;
    }

    GEMV_INLINE void EnsureContigMergeOffsets()
    {
        if (contigMergeReady_ || tiling_.incy == 1) {
            return;
        }
        const uint32_t maxB = (bEnd_ - bBegin_ < kChunk) ? (bEnd_ - bBegin_) : kChunk;
        constexpr uint32_t elemB = static_cast<uint32_t>(sizeof(TOut));
        const bool negY = (tiling_.incy < 0);
        for (uint32_t i = 0U; i < maxB; ++i) {
            const uint32_t yBase = i * spanY_;
            const uint32_t nBase = i * n_;
            uint32_t idx = 0U;
            uint32_t nextHit = 0U;
            for (uint32_t p = 0U; p < spanY_; ++p) {
                uint32_t offElem = kContigWinOff + yBase + p;
                if (p == nextHit) {
                    offElem = nBase + (negY ? (n_ - 1U - idx) : idx);
                    ++idx;
                    nextHit += absIncy_;
                }
                mergeOffUb_.SetValue(yBase + p, offElem * elemB);
            }
        }
        SyncHard<HardEvent::S_V>(ev_.sV);
        contigMergeReady_ = true;
    }

    GEMV_INLINE void ProcessContigChunk(uint32_t cnt, uint64_t a0, uint64_t x0, uint64_t y0, bool moreChunks)
    {
        const uint32_t totalElems = cnt * n_;
        const uint32_t totalY = cnt * spanY_;
        GlobalTensor<TIn> aGmC;
        GlobalTensor<TIn> xGmC;
        GlobalTensor<TOut> yGmC;
        aGmC.SetGlobalBuffer(reinterpret_cast<__gm__ TIn*>(a0), totalElems);
        xGmC.SetGlobalBuffer(reinterpret_cast<__gm__ TIn*>(x0), cnt);
        yGmC.SetGlobalBuffer(reinterpret_cast<__gm__ TOut*>(y0), totalY);
        DataCopyPadExtParams<TIn> noPad1{false, 0U, 0U, static_cast<TIn>(0.0F)};
        DataCopyPadExtParams<TOut> noPadY{false, 0U, 0U, static_cast<TOut>(0.0F)};
        DataCopyExtParams cpXC{1U, static_cast<uint32_t>(cnt * sizeof(TIn)), 0U, 0U, 0U};
        DataCopyExtParams cpAC{1U, static_cast<uint32_t>(totalElems * sizeof(TIn)), 0U, 0U, 0U};
        DataCopyExtParams cpYC{1U, static_cast<uint32_t>(totalY * sizeof(TOut)), 0U, 0U, 0U};
        DataCopyPad(xPackUb_, xGmC[0], cpXC, noPad1);
        DataCopyPad(aInUb_, aGmC[0], cpAC, noPad1);
        if (absIncy_ > 1U) {
            DataCopyPad(ySlotUb_[kContigWinOff], yGmC[0], cpYC, noPadY);
        }
        SetFlag<HardEvent::MTE2_V>(ev_.mte2V0);
        EnsureContigOffsets();
        EnsureContigMergeOffsets();
        if (moreChunks) {
            SyncHard<HardEvent::S_MTE2>(ev_.sMte2);
        }
        WaitFlag<HardEvent::MTE2_V>(ev_.mte2V0);
        ComputeAndStoreContig(cnt, totalElems, totalY, yGmC, cpYC);
        if (moreChunks) {
            SyncHard<HardEvent::MTE3_V>(ev_.mte3V0);
            SyncHard<HardEvent::V_MTE2>(ev_.vMte20);
        }
    }

    GEMV_INLINE void EmitContigY(
        LocalTensor<TOut> computedUb, uint32_t totalElems, uint32_t totalY, GlobalTensor<TOut> yGmC,
        const DataCopyExtParams& cpYC)
    {
        if (tiling_.incy == 1) {
            SyncHard<HardEvent::V_MTE3>(ev_.vMte30);
            DataCopyPad(yGmC[0], computedUb, cpYC);
            return;
        }
        BitExactCopyUb<TOut>(ySlotUb_, computedUb, totalElems);
        VecGather<TOut>(yMergedUb_, ySlotUb_, mergeOffUb_, totalY);
        SyncHard<HardEvent::V_MTE3>(ev_.vMte30);
        DataCopyPad(yGmC[0], yMergedUb_, cpYC);
    }

    GEMV_INLINE void ComputeAndStoreContig(
        uint32_t cnt, uint32_t totalElems, uint32_t totalY, GlobalTensor<TOut> yGmC, const DataCopyExtParams& cpYC)
    {
        if constexpr (std::is_same<TIn, half>::value && std::is_same<TOut, half>::value) {
            if (!nonUnitAlpha_) {
                LocalTensor<half> xExpH = xExpF_.template ReinterpretCast<half>();
                VecGather<half>(xExpH, xPackUb_, contigOffUb_, totalElems);
                Mul(yOutUb_, aInUb_, xExpH, static_cast<int32_t>(totalElems));
                PipeBarrier<PIPE_V>();
                EmitContigY(yOutUb_, totalElems, totalY, yGmC, cpYC);
                return;
            }
        }
        LocalTensor<float> aSrc = std::is_same<TIn, float>::value ? aInUb_.template ReinterpretCast<float>() : a32Ub_;
        LocalTensor<float> xSrc = std::is_same<TIn, float>::value ? xPackUb_.template ReinterpretCast<float>() : x32Ub_;
        if constexpr (!std::is_same<TIn, float>::value) {
            Cast(xSrc, xPackUb_, RoundMode::CAST_NONE, cnt);
            Cast(aSrc, aInUb_, RoundMode::CAST_NONE, totalElems);
            PipeBarrier<PIPE_V>();
        }
        VecGather<float>(xExpF_, xSrc, contigOffUb_, totalElems);
        Mul(outF_, aSrc, xExpF_, static_cast<int32_t>(totalElems));
        PipeBarrier<PIPE_V>();
        if (nonUnitAlpha_) {
            Muls(outF_, outF_, tiling_.alpha, static_cast<int32_t>(totalElems));
            PipeBarrier<PIPE_V>();
        }
        StoreContigY(totalElems, totalY, yGmC, cpYC);
    }

    GEMV_INLINE void StoreContigY(
        uint32_t totalElems, uint32_t totalY, GlobalTensor<TOut> yGmC, const DataCopyExtParams& cpYC)
    {
        if constexpr (!std::is_same<TOut, float>::value) {
            CastFromF32<TOut>(yOutUb_, outF_, totalElems);
            EmitContigY(yOutUb_, totalElems, totalY, yGmC, cpYC);
        } else {
            EmitContigY(outF_.template ReinterpretCast<TOut>(), totalElems, totalY, yGmC, cpYC);
        }
    }

    GEMV_INLINE void ScatterStoreSub(LocalTensor<TOut> srcUb, uint32_t sc)
    {
        if (tiling_.incy == 1) {
            DataCopyExtParams cpY1{1U, static_cast<uint32_t>(n_ * sizeof(TOut)), 0U, 0U, 0U};
            SyncHard<HardEvent::V_MTE3>(ev_.vMte30);
            for (uint32_t i = 0U; i < sc; ++i) {
                GlobalTensor<TOut> yGmI;
                yGmI.SetGlobalBuffer(reinterpret_cast<__gm__ TOut*>(yAddrs_[i]), n_);
                DataCopyPad(yGmI[0], srcUb[i * kTinyMaxN], cpY1);
            }
            return;
        }
        const bool isNegUnit = (absIncy_ == 1U);
        if (isNegUnit) {
            for (uint32_t i = 0U; i < sc; ++i) {
                VecGather<TOut>(yMergedUb_[i * kMergedOutStride], srcUb[i * kTinyMaxN], contigOffUb_[kSubRevOff], n_);
            }
        } else {
            for (uint32_t i = 0U; i < sc; ++i) {
                LocalTensor<TOut> slot = ySlotUb_[i * kMergeSlotStride];
                if (tiling_.incy < 0) {
                    VecGather<TOut>(slot, srcUb[i * kTinyMaxN], contigOffUb_[kSubRevOff], n_);
                } else {
                    BitExactCopyUb<TOut>(slot, srcUb[i * kTinyMaxN], n_);
                }
                VecGather<TOut>(yMergedUb_[i * kMergedOutStride], slot, contigOffUb_[kSubMergeOff], spanY_);
            }
        }
        DataCopyExtParams cpYSpan{1U, static_cast<uint32_t>(spanY_ * sizeof(TOut)), 0U, 0U, 0U};
        SyncHard<HardEvent::V_MTE3>(ev_.vMte30);
        for (uint32_t i = 0U; i < sc; ++i) {
            GlobalTensor<TOut> yGmI;
            yGmI.SetGlobalBuffer(reinterpret_cast<__gm__ TOut*>(yAddrs_[i]), spanY_);
            DataCopyPad(yGmI[0], yMergedUb_[i * kMergedOutStride], cpYSpan);
        }
    }

    GEMV_INLINE void ComputeAndStoreSub(uint32_t sc)
    {
        if constexpr (std::is_same<TIn, half>::value && std::is_same<TOut, half>::value) {
            if (!nonUnitAlpha_) {
                LocalTensor<uint16_t> brcb16 = brcbUb_.template ReinterpretCast<uint16_t>();
                VecGather<half>(xPackUb_, xInUb_, offUb_, sc);
                Brcb(
                    brcb16, xPackUb_.template ReinterpretCast<uint16_t>(), 1U,
                    BrcbRepeatParams(1U, static_cast<uint16_t>(VEC_REPEAT_BLK_STRIDE)));
                PipeBarrier<PIPE_V>();
                Mul(yOutUb_, aInUb_, brcb16.template ReinterpretCast<half>(), static_cast<uint64_t>(n_),
                    static_cast<uint8_t>(sc), BinaryRepeatParams(1U, 1U, 0U, 1U, 1U, 1U));
                PipeBarrier<PIPE_V>();
                ScatterStoreSub(yOutUb_, sc);
                return;
            }
        }
        VecGather<TIn>(xPackUb_, xInUb_, offUb_, sc);
        LocalTensor<float> aSrc = std::is_same<TIn, float>::value ? aInUb_.template ReinterpretCast<float>() : a32Ub_;
        LocalTensor<float> xSrc = std::is_same<TIn, float>::value ? xPackUb_.template ReinterpretCast<float>() : x32Ub_;
        if constexpr (!std::is_same<TIn, float>::value) {
            Cast(xSrc, xPackUb_, RoundMode::CAST_NONE, sc);
            Cast(aSrc, aInUb_, RoundMode::CAST_NONE, sc * kTinyMaxN);
            PipeBarrier<PIPE_V>();
        }
        Brcb(brcbUb_, xSrc, 1U, BrcbRepeatParams(1U, static_cast<uint16_t>(VEC_REPEAT_BLK_STRIDE)));
        PipeBarrier<PIPE_V>();
        const uint8_t repBlks = static_cast<uint8_t>(kTinyF32RepBlks);
        Mul(outF_, aSrc, brcbUb_, static_cast<uint64_t>(n_), static_cast<uint8_t>(sc),
            BinaryRepeatParams(1U, 1U, 0U, repBlks, repBlks, 1U));
        PipeBarrier<PIPE_V>();
        if (nonUnitAlpha_) {
            Muls(outF_, outF_, tiling_.alpha, static_cast<int32_t>(sc * kTinyMaxN));
            PipeBarrier<PIPE_V>();
        }
        if constexpr (!std::is_same<TOut, float>::value) {
            CastFromF32<TOut>(yOutUb_, outF_, sc * kTinyMaxN);
            ScatterStoreSub(yOutUb_, sc);
        } else {
            ScatterStoreSub(outF_.template ReinterpretCast<TOut>(), sc);
        }
    }

    GEMV_INLINE void EnsureSubOffsetsReady()
    {
        if (subOffReady_) {
            return;
        }
        BuildLinearByteOffsets(offUb_, 0, static_cast<int32_t>(ALIGN_BYTES), kSub);
        if (tiling_.incy < 0) {
            BuildLinearByteOffsets(
                contigOffUb_[kSubRevOff], static_cast<int32_t>((n_ - 1U) * sizeof(TOut)),
                -static_cast<int32_t>(sizeof(TOut)), n_);
        }
        if (absIncy_ > 1U) {
            uint32_t idx = 0U;
            uint32_t nextHit = 0U;
            for (uint32_t p = 0U; p < spanY_; ++p) {
                uint32_t offElem = kMergeWinOff + p;
                if (p == nextHit) {
                    offElem = idx;
                    ++idx;
                    nextHit += absIncy_;
                }
                contigOffUb_.SetValue(kSubMergeOff + p, offElem * static_cast<uint32_t>(sizeof(TOut)));
            }
            SyncHard<HardEvent::S_V>(ev_.sV);
        }
        subOffReady_ = true;
    }

    GEMV_INLINE void ProcessScatteredChunk(uint32_t cnt, bool moreChunks)
    {
        EnsureSubOffsetsReady();
        DataCopyPadExtParams<TIn> noPad1{false, 0U, 0U, static_cast<TIn>(0.0F)};
        DataCopyPadExtParams<TOut> noPadY{false, 0U, 0U, static_cast<TOut>(0.0F)};
        DataCopyExtParams cpX1{1U, static_cast<uint32_t>(sizeof(TIn)), 0U, 0U, 0U};
        DataCopyExtParams cpA1{1U, static_cast<uint32_t>(n_ * sizeof(TIn)), 0U, 0U, 0U};
        DataCopyExtParams cpYSpan{1U, static_cast<uint32_t>(spanY_ * sizeof(TOut)), 0U, 0U, 0U};
        for (uint32_t s = 0U; s < cnt; s += kSub) {
            const uint32_t sc = (cnt - s < kSub) ? (cnt - s) : kSub;
            const bool moreSub = (s + kSub < cnt) || moreChunks;
            for (uint32_t i = 0U; i < sc; ++i) {
                GlobalTensor<TIn> aGmI;
                GlobalTensor<TIn> xGmI;
                aGmI.SetGlobalBuffer(reinterpret_cast<__gm__ TIn*>(ptrUb_.GetValue(s + i)), n_);
                xGmI.SetGlobalBuffer(reinterpret_cast<__gm__ TIn*>(ptrUb_.GetValue(kChunk + s + i)), 1ULL);
                DataCopyPad(xInUb_[i * kAElems], xGmI[0], cpX1, noPad1);
                DataCopyPad(aInUb_[i * kTinyMaxN], aGmI[0], cpA1, noPad1);
                const uint64_t yAddr = ptrUb_.GetValue(PTR_Y_SLOT * kChunk + s + i);
                yAddrs_[i] = yAddr;
                if (absIncy_ > 1U) {
                    GlobalTensor<TOut> yGmI;
                    yGmI.SetGlobalBuffer(reinterpret_cast<__gm__ TOut*>(yAddr), spanY_);
                    DataCopyPad(ySlotUb_[i * kMergeSlotStride + kMergeWinOff], yGmI[0], cpYSpan, noPadY);
                }
            }
            SyncHard<HardEvent::MTE2_V>(ev_.mte2V0);
            ComputeAndStoreSub(sc);
            if (moreSub) {
                SyncHard<HardEvent::MTE3_V>(ev_.mte3V0);
                SyncHard<HardEvent::V_MTE2>(ev_.vMte20);
            }
        }
        if (moreChunks) {
            SyncHard<HardEvent::S_MTE2>(ev_.sMte2);
        }
    }

    GEMV_INLINE void ProcessChunk(uint32_t b0)
    {
        const uint32_t cnt = (bEnd_ - b0 < kChunk) ? (bEnd_ - b0) : kChunk;
        const bool moreChunks = (b0 + kChunk < bEnd_);
        DataCopyPadExtParams<uint64_t> noPadP{false, 0U, 0U, 0ULL};
        DataCopyExtParams cpP{1U, static_cast<uint32_t>(cnt * sizeof(uint64_t)), 0U, 0U, 0U};
        DataCopyPad(ptrUb_[0], aArrayGm_[b0], cpP, noPadP);
        DataCopyPad(ptrUb_[kChunk], xArrayGm_[b0], cpP, noPadP);
        DataCopyPad(ptrUb_[PTR_Y_SLOT * kChunk], yArrayGm_[b0], cpP, noPadP);
        SyncHard<HardEvent::MTE2_S>(ev_.mte2S);

        const uint64_t a0 = ptrUb_.GetValue(0);
        const uint64_t x0 = ptrUb_.GetValue(kChunk);
        const uint64_t y0 = ptrUb_.GetValue(PTR_Y_SLOT * kChunk);
        const uint32_t maxB = (bEnd_ - bBegin_ < kChunk) ? (bEnd_ - bBegin_) : kChunk;
        const bool canContig = (tiling_.incy == 1) || (maxB * spanY_ <= kContigMergeMax);
        if (canContig && CheckChunkContig(cnt, a0, x0, y0)) {
            ProcessContigChunk(cnt, a0, x0, y0, moreChunks);
            return;
        }
        ProcessScatteredChunk(cnt, moreChunks);
    }
};

// ============================================================================
// Kernel 3B: Dedicated Lean Small-M Trans=T/C Kernel (m <= 16, lda == m)
// ============================================================================
template <typename TIn, typename TOut>
class GemvBatchedTSmallMKernel {
public:
    GEMV_INLINE void Process(
        GM_ADDR aArray, GM_ADDR xArray, GM_ADDR yArray, const GemvBatchedTilingData& tiling, TPipe* pipe)
    {
        if (!ctx_.Begin(aArray, xArray, yArray, tiling, pipe)) {
            return;
        }
        INIT_FAST_IO_TBUFS(ctx_, pipe, kSmallAElems, kSmallAElems, kSmallMXPadElems, T_SMALL_OUT_BUF);
        TBuf<TPosition::VECCALC> bufStoreScr;
        InitSmallMState(pipe, bufStoreScr);
        for (uint64_t tid = ctx_.plan.loopStart; tid < ctx_.plan.loopEnd; tid += ctx_.plan.loopStep) {
            ProcessTile(tid);
        }
        mte3State_.Drain(ctx_.ev);
    }

private:
    static constexpr uint32_t kOutAlign = AlignElems<TOut>();
    static constexpr uint32_t kSmallAElems = 8192U;
    static constexpr uint32_t kSmallMXPadElems = 128U;
    static constexpr uint32_t kSmallMMax = 16U;
    static constexpr uint32_t kScrSlotBlocks = 512U;
    static constexpr uint32_t kScrSlotElems = kScrSlotBlocks * kOutAlign;

    FastTiledContext<TIn, TOut> ctx_;
    StreamMte3State mte3State_{};
    LocalTensor<TOut> storeScrUb_;
    bool useStreamMte3_ = false;
    uint32_t safeChunk_ = kOutAlign;
    uint64_t gapYBytes_ = 0ULL;
    uint64_t yL2Off_ = 0ULL;
    float xLocal_[kSmallMMax];

    GEMV_INLINE void InitSmallMState(TPipe* pipe, TBuf<TPosition::VECCALC>& bufStoreScr)
    {
        InitStoreMergeOffsets<TOut>(ctx_.io.storeOff, ctx_.geom.incy64, ctx_.tiling.n, ctx_.ev.vS, ctx_.ev.sV);

        const uint32_t maxColsA = SafeDivU32(kSmallAElems, ctx_.tiling.m);
        const uint32_t colChunk = (maxColsA < T_SMALL_OUT_BUF) ? (maxColsA & ~(kOutAlign - 1U)) : T_SMALL_OUT_BUF;
        safeChunk_ = (colChunk > 0U) ? colChunk : kOutAlign;
        gapYBytes_ =
            (ctx_.geom.absIncy > 0ULL) ? ((ctx_.geom.absIncy - 1ULL) * static_cast<uint64_t>(sizeof(TOut))) : 0ULL;
        useStreamMte3_ = (ctx_.geom.absIncy > SMALL_STRIDE_MAX_U64) && (gapYBytes_ <= UINT32_MAX_U64);
        if (useStreamMte3_) {
            ctx_.ev.InitStreamMte3(pipe);
            pipe->InitBuffer(bufStoreScr, PING_PONG_SLOTS * kScrSlotBlocks * ALIGN_BYTES);
            storeScrUb_ = bufStoreScr.Get<TOut>();
        }
        const uint64_t totalYBytes =
            ctx_.geom.spanY * static_cast<uint64_t>(sizeof(TOut)) * static_cast<uint64_t>(ctx_.tiling.batchCount);
        yL2Off_ = GetL2BypassOffset(ctx_.geom.absIncy > SMALL_STRIDE_MAX_U64 && totalYBytes > L2_BYPASS_MIN_A_BYTES);
    }

    GEMV_INLINE void LoadXScalars(GlobalTensor<TIn> xGm)
    {
        const int64_t incx = (ctx_.tiling.m == 1U) ? 1LL : ctx_.geom.incx64;
        LoadVecFast<TIn>(
            xGm, ctx_.geom.startOffX, incx, 0U, ctx_.tiling.m, ctx_.io.xIn, ctx_.io.winIn, ctx_.io.off, ctx_.ev.mte2V2,
            ctx_.ev.vMte22);
        LocalTensor<float> x32 =
            std::is_same<TIn, float>::value ? ctx_.io.xIn.template ReinterpretCast<float>() : ctx_.io.x32;
        if constexpr (!std::is_same<TIn, float>::value) {
            CastToF32<TIn>(x32, ctx_.io.xIn, ctx_.tiling.m);
        }
        SyncHard<HardEvent::V_S>(ctx_.ev.vS);
        for (uint32_t r = 0U; r < ctx_.tiling.m; ++r) {
            xLocal_[r] = x32.GetValue(r);
        }
        SyncHard<HardEvent::S_V>(ctx_.ev.sV);
        SyncHard<HardEvent::S_MTE2>(ctx_.ev.sMte2);
    }

    GEMV_INLINE void ComputeChunkDots(uint32_t cCnt)
    {
        LocalTensor<float> aSrc =
            std::is_same<TIn, float>::value ? ctx_.io.aInAll.template ReinterpretCast<float>() : ctx_.io.a32;
        if (ctx_.tiling.m == 1U) {
            if constexpr (!std::is_same<TIn, float>::value) {
                CastToF32<TIn>(aSrc, ctx_.io.aInAll, cCnt);
            }
            Muls(ctx_.io.dotsOut, aSrc, xLocal_[0], static_cast<int32_t>(cCnt));
            PipeBarrier<PIPE_V>();
            return;
        }
        if constexpr (!std::is_same<TIn, float>::value) {
            CastToF32<TIn>(aSrc, ctx_.io.aInAll, cCnt * ctx_.tiling.m);
        }
        Duplicate(ctx_.io.dotsOut, 0.0F, static_cast<int32_t>(cCnt));
        BuildLinearByteOffsets(ctx_.io.off, 0, static_cast<int32_t>(ctx_.tiling.m * sizeof(float)), cCnt);
        for (uint32_t r = 0U; r < ctx_.tiling.m; ++r) {
            VecGatherBase<float>(ctx_.io.dots, aSrc, ctx_.io.off, r * static_cast<uint32_t>(sizeof(float)), cCnt);
            Axpy(ctx_.io.dotsOut, ctx_.io.dots, xLocal_[r], static_cast<int32_t>(cCnt));
            PipeBarrier<PIPE_V>();
        }
    }

    GEMV_INLINE void ProcessColChunk(GlobalTensor<TIn> aGm, GlobalTensor<TOut> yGm, uint32_t cStart, uint32_t cCnt)
    {
        CopyFlat1D<TIn>(ctx_.io.aInAll, aGm, static_cast<uint64_t>(cStart) * ctx_.tiling.m, cCnt * ctx_.tiling.m);
        SyncHard<HardEvent::MTE2_V>(ctx_.ev.mte2V2);
        ComputeChunkDots(cCnt);
        SyncHard<HardEvent::V_MTE2>(ctx_.ev.vMte22);

        ScaleAddBetaAndCast<TOut>(
            ctx_.io.dotsOut, yGm, ctx_.geom.startOffY, ctx_.geom.incy64, cStart, cCnt, ctx_.tiling.alpha,
            ctx_.tiling.beta, ctx_.betaZero, ctx_.io.y, ctx_.io.y32, ctx_.io.winOut, ctx_.io.off, ctx_.ev.mte2V2,
            ctx_.ev.vMte22);
        LocalTensor<TOut> storeSrc =
            std::is_same<TOut, float>::value ? ctx_.io.dotsOut.template ReinterpretCast<TOut>() : ctx_.io.y;
        if (useStreamMte3_) {
            StreamMte3StoreBlocks<TOut>(
                yGm, ctx_.geom, gapYBytes_, cStart, cCnt, kScrSlotBlocks, kScrSlotElems, storeSrc, storeScrUb_,
                ctx_.io.winOut, ctx_.io.off, ctx_.ev, mte3State_);
        } else {
            StoreVecUnitOrSmall<TOut>(
                yGm, ctx_.geom.startOffY, ctx_.geom.incy64, cStart, cCnt, storeSrc, ctx_.io.winOut, ctx_.io.off,
                ctx_.io.storeOff, ctx_.ev.mte2V2, ctx_.ev.vMte22, ctx_.ev.vMte30, ctx_.ev.mte3V0);
        }
    }

    GEMV_INLINE void ProcessTile(uint64_t tid)
    {
        uint32_t colBegin = 0U;
        uint32_t colEnd = 0U;
        bool batchChanged = false;
        GlobalTensor<TIn> aGm;
        GlobalTensor<TIn> xGm;
        GlobalTensor<TOut> yGm;
        if (!ctx_.template PrepareTile<true>(tid, kOutAlign, yL2Off_, colBegin, colEnd, batchChanged, aGm, xGm, yGm)) {
            return;
        }
        if (batchChanged) {
            LoadXScalars(xGm);
        }
        for (uint32_t cStart = colBegin; cStart < colEnd; cStart += safeChunk_) {
            const uint32_t cCnt = (colEnd - cStart < safeChunk_) ? (colEnd - cStart) : safeChunk_;
            ProcessColChunk(aGm, yGm, cStart, cCnt);
        }
    }
};

// ============================================================================
// Kernel 3B1b: Dedicated Standalone Single-Dot Kernel (bc==1, n==1, m<=64)
// ============================================================================
template <typename TIn, typename TOut>
class GemvBatchedSingleDotKernel {
public:
    GEMV_INLINE void Process(
        GM_ADDR aArray, GM_ADDR xArray, GM_ADDR yArray, const GemvBatchedTilingData& tiling, TPipe* pipe)
    {
        if (GetBlockIdx() != 0 || tiling.usedCoreNum == 0U || tiling.batchCount == 0U || tiling.m == 0U ||
            tiling.n == 0U) {
            return;
        }
        const uint32_t m = tiling.m;
        const bool betaZero = (tiling.flags & GEMV_BATCHED_FLAG_BETA_ZERO) != 0U;
        const uint64_t absIncx = (tiling.incx > 0) ? static_cast<uint64_t>(tiling.incx) :
                                                     static_cast<uint64_t>(-static_cast<int64_t>(tiling.incx));
        const bool unitX = (m == 1U || tiling.incx == 1);
        const uint32_t xSpan = unitX ? m : static_cast<uint32_t>(1ULL + static_cast<uint64_t>(m - 1U) * absIncx);

        TBuf<TPosition::VECCALC> bWork;
        pipe->InitBuffer(bWork, kSdWorkBytes);
        LocalTensor<uint8_t> work = bWork.Get<uint8_t>();
        const event_t evMte2S = static_cast<event_t>(pipe->FetchEventID(HardEvent::MTE2_S));
        const event_t evMte2V = static_cast<event_t>(pipe->FetchEventID(HardEvent::MTE2_V));
        const event_t evVMte3 = static_cast<event_t>(pipe->FetchEventID(HardEvent::V_MTE3));

        GlobalTensor<TIn> aGm;
        GlobalTensor<TIn> xGm;
        GlobalTensor<TOut> yGm;
        FetchSingleDotTensors(
            aArray, xArray, yArray, m, xSpan, work[kSdOffPtr].ReinterpretCast<uint64_t>(), evMte2S, aGm, xGm, yGm);

        CopyFlat1D<TIn>(work[kSdOffAIn].ReinterpretCast<TIn>(), aGm, 0ULL, m);
        CopyFlat1D<TIn>(work[unitX ? kSdOffXIn : kSdOffXWin].ReinterpretCast<TIn>(), xGm, 0ULL, xSpan);
        if (!betaZero) {
            CopyFlat1D<TOut>(work[kSdOffY].ReinterpretCast<TOut>(), yGm, 0ULL, 1U);
        }
        SetFlag<HardEvent::MTE2_V>(evMte2V);

        if (!unitX) {
            const int32_t stepBytes = static_cast<int32_t>(absIncx * sizeof(TIn));
            const int32_t startBytes = (tiling.incx > 0) ? 0 : static_cast<int32_t>((m - 1U) * absIncx * sizeof(TIn));
            BuildLinearByteOffsets(
                work[kSdOffIdx].ReinterpretCast<uint32_t>(), startBytes, (tiling.incx > 0) ? stepBytes : -stepBytes, m);
        }
        WaitFlag<HardEvent::MTE2_V>(evMte2V);
        ComputeAndStoreSingleDot(work, tiling, unitX, betaZero, yGm, evVMte3);
    }

private:
    static constexpr uint32_t kSingleDotPtrStrideU64 = 4U;
    static constexpr uint32_t kSdOffPtr = 0U;
    static constexpr uint32_t kSdOffAIn = 96U;
    static constexpr uint32_t kSdOffXIn = 352U;
    static constexpr uint32_t kSdOffA32 = 608U;
    static constexpr uint32_t kSdOffX32 = 864U;
    static constexpr uint32_t kSdOffDot = 1120U;
    static constexpr uint32_t kSdOffY = 1184U;
    static constexpr uint32_t kSdOffY32 = 1248U;
    static constexpr uint32_t kSdOffIdx = 1312U;
    static constexpr uint32_t kSdOffXWin = 1568U;
    static constexpr uint32_t kSdWorkBytes = 5664U;

    GEMV_INLINE void FetchSingleDotTensors(
        GM_ADDR aArray, GM_ADDR xArray, GM_ADDR yArray, uint32_t m, uint32_t xSpan, LocalTensor<uint64_t> ptrUb,
        event_t evMte2S, GlobalTensor<TIn>& aGm, GlobalTensor<TIn>& xGm, GlobalTensor<TOut>& yGm)
    {
        GlobalTensor<uint64_t> aArrGm;
        GlobalTensor<uint64_t> xArrGm;
        GlobalTensor<uint64_t> yArrGm;
        InitPtrArrays(aArray, xArray, yArray, 1U, aArrGm, xArrGm, yArrGm);
        DataCopyExtParams cpPtr{1U, static_cast<uint32_t>(sizeof(uint64_t)), 0U, 0U, 0U};
        DataCopyPadExtParams<uint64_t> noPadPtr{false, 0U, 0U, 0ULL};
        DataCopyPad(ptrUb[0], aArrGm[0], cpPtr, noPadPtr);
        DataCopyPad(ptrUb[kSingleDotPtrStrideU64], xArrGm[0], cpPtr, noPadPtr);
        DataCopyPad(ptrUb[PTR_Y_SLOT * kSingleDotPtrStrideU64], yArrGm[0], cpPtr, noPadPtr);
        SyncHard<HardEvent::MTE2_S>(evMte2S);
        aGm.SetGlobalBuffer(reinterpret_cast<__gm__ TIn*>(ptrUb.GetValue(0)), m);
        xGm.SetGlobalBuffer(reinterpret_cast<__gm__ TIn*>(ptrUb.GetValue(kSingleDotPtrStrideU64)), xSpan);
        yGm.SetGlobalBuffer(reinterpret_cast<__gm__ TOut*>(ptrUb.GetValue(PTR_Y_SLOT * kSingleDotPtrStrideU64)), 1U);
    }

    GEMV_INLINE void ComputeAndStoreSingleDot(
        LocalTensor<uint8_t> work, const GemvBatchedTilingData& tiling, bool unitX, bool betaZero,
        GlobalTensor<TOut> yGm, event_t evVMte3)
    {
        const uint32_t m = tiling.m;
        LocalTensor<TIn> aInUb = work[kSdOffAIn].ReinterpretCast<TIn>();
        LocalTensor<TIn> xInUb = work[kSdOffXIn].ReinterpretCast<TIn>();
        LocalTensor<float> a32 = std::is_same<TIn, float>::value ? aInUb.template ReinterpretCast<float>() :
                                                                   work[kSdOffA32].ReinterpretCast<float>();
        LocalTensor<float> x32 = std::is_same<TIn, float>::value ? xInUb.template ReinterpretCast<float>() :
                                                                   work[kSdOffX32].ReinterpretCast<float>();
        if (!unitX) {
            VecGather<TIn>(
                xInUb, work[kSdOffXWin].ReinterpretCast<TIn>(), work[kSdOffIdx].ReinterpretCast<uint32_t>(), m);
        }
        if constexpr (!std::is_same<TIn, float>::value) {
            Cast(a32, aInUb, RoundMode::CAST_NONE, m);
        }
        if (!unitX) {
            PipeBarrier<PIPE_V>();
        }
        if constexpr (!std::is_same<TIn, float>::value) {
            Cast(x32, xInUb, RoundMode::CAST_NONE, m);
            PipeBarrier<PIPE_V>();
        }
        LocalTensor<float> dotUb = work[kSdOffDot].ReinterpretCast<float>();
        LocalTensor<TOut> yUb = work[kSdOffY].ReinterpretCast<TOut>();
        Mul(a32, a32, x32, static_cast<int32_t>(m));
        PipeBarrier<PIPE_V>();
        WholeReduceSum(dotUb, a32, static_cast<int32_t>(m), 1, 1, 1, static_cast<int32_t>(VEC_REPEAT_BLK_STRIDE));
        PipeBarrier<PIPE_V>();
        if (tiling.alpha != 1.0F) {
            Muls(dotUb, dotUb, tiling.alpha, 1);
            PipeBarrier<PIPE_V>();
        }
        if (!betaZero) {
            if constexpr (std::is_same<TOut, float>::value) {
                Axpy(dotUb, yUb.template ReinterpretCast<float>(), tiling.beta, 1);
            } else {
                LocalTensor<float> y32 = work[kSdOffY32].ReinterpretCast<float>();
                CastToF32<TOut>(y32, yUb, 1U);
                Axpy(dotUb, y32, tiling.beta, 1);
            }
            PipeBarrier<PIPE_V>();
        }
        LocalTensor<TOut> storeSrc = std::is_same<TOut, float>::value ? dotUb.template ReinterpretCast<TOut>() : yUb;
        if constexpr (!std::is_same<TOut, float>::value) {
            CastFromF32<TOut>(yUb, dotUb, 1U);
        }
        SyncHard<HardEvent::V_MTE3>(evVMte3);
        DataCopyExtParams cpY{1U, static_cast<uint32_t>(sizeof(TOut)), 0U, 0U, 0U};
        DataCopyPad(yGm[0], storeSrc, cpY);
    }
};

// ============================================================================
// Kernel 3B2: Dedicated Ultra-Lean Small-N Trans=T/C Kernel
// ============================================================================
struct SmallNTBufs {
    TBuf<TPosition::VECCALC> bufAIn;
    TBuf<TPosition::VECCALC> bufA32;
    TBuf<TPosition::VECCALC> bufXWin;
    TBuf<TPosition::VECCALC> bufXIn;
    TBuf<TPosition::VECCALC> bufX32;
    TBuf<TPosition::VECCALC> bufSums;
    TBuf<TPosition::VECCALC> bufDots;
    TBuf<TPosition::VECCALC> bufY;
    TBuf<TPosition::VECCALC> bufYIn;
    TBuf<TPosition::VECCALC> bufYRev;
    TBuf<TPosition::VECCALC> bufY32;
    TBuf<TPosition::VECCALC> bufYWin;
    TBuf<TPosition::VECCALC> bufStoreScr;
    TBuf<TPosition::VECCALC> bufOff;
    TBuf<TPosition::VECCALC> bufYOff;
    TBuf<TPosition::VECCALC> bufPtr;
};

template <typename TIn, typename TOut>
class GemvBatchedTSmallNKernel {
public:
    GEMV_INLINE void Process(
        GM_ADDR aArray, GM_ADDR xArray, GM_ADDR yArray, const GemvBatchedTilingData& tiling, TPipe* pipe)
    {
        const uint32_t blockIdx = static_cast<uint32_t>(GetBlockIdx());
        if (tiling.usedCoreNum == 0U || blockIdx >= tiling.usedCoreNum || tiling.batchCount == 0U || tiling.m == 0U ||
            tiling.n == 0U) {
            return;
        }
        ComputeBatchRange(blockIdx, tiling.batchCount, tiling.usedCoreNum, bBegin_, bEnd_);
        if (bBegin_ >= bEnd_) {
            return;
        }
        SmallNTBufs tbufs;
        InitState(aArray, xArray, yArray, tiling, pipe, tbufs);
        IssueBatchLoad(bBegin_, 0U);
        for (uint32_t b = bBegin_; b < bEnd_; ++b) {
            ProcessBatch(b);
        }
        mte3State_.Drain(ev_);
    }

private:
    static constexpr uint32_t kSmallNAElems = 8192U;
    static constexpr uint32_t kMaxXElems = 512U;
    static constexpr uint32_t kSmallNMaxN = 64U;
    static constexpr uint32_t kXWinSlotElems = kMaxXElems * AlignElems<TIn>();
    static constexpr uint32_t kYWinSlotElems = kSmallNMaxN * AlignElems<TOut>();
    static constexpr uint32_t kScrElems = kSmallNMaxN * AlignElems<TOut>();

    GemvBatchedTilingData tiling_{};
    GemvBatchGeometry geom_{};
    GemvCoreEvents ev_{};
    GemvPtrCache ptrCache_{};
    StreamMte3State mte3State_{};
    GlobalTensor<uint64_t> aArrayGm_;
    GlobalTensor<uint64_t> xArrayGm_;
    GlobalTensor<uint64_t> yArrayGm_;
    LocalTensor<TIn> aInUb_;
    LocalTensor<float> a32Ub_;
    LocalTensor<TIn> xWinUb_;
    LocalTensor<TIn> xInUb_;
    LocalTensor<float> x32Ub_;
    LocalTensor<float> sumsUb_;
    LocalTensor<float> dotsUb_;
    LocalTensor<TOut> yUb_;
    LocalTensor<TOut> yInUb_;
    LocalTensor<TOut> yRevUb_;
    LocalTensor<float> y32Ub_;
    LocalTensor<TOut> yWinUb_;
    LocalTensor<TOut> storeScrUb_;
    LocalTensor<uint32_t> offUb_;
    LocalTensor<uint32_t> yOffUb_;
    LocalTensor<uint64_t> ptrUb_;

    uint32_t bBegin_ = 0U;
    uint32_t bEnd_ = 0U;
    bool betaZero_ = false;
    uint32_t rowStride_ = VEC_F32_ELEMS;
    uint32_t aligned64_ = VEC_F32_ELEMS;
    uint32_t lastBlk_ = 0U;
    uint32_t rem_ = 0U;
    int64_t basePhysX_ = 0LL;
    int64_t basePhysY_ = 0LL;
    uint32_t gapXBytes_ = 0U;
    uint32_t gapYBytes_ = 0U;
    uint64_t yAddrSlot_[PING_PONG_SLOTS] = {};

    GEMV_INLINE void InitBuffers(TPipe* pipe, SmallNTBufs& tb)
    {
        pipe->InitBuffer(tb.bufAIn, PING_PONG_SLOTS * kSmallNAElems * sizeof(TIn));
        if constexpr (!std::is_same<TIn, float>::value) {
            pipe->InitBuffer(tb.bufA32, kSmallNAElems * sizeof(float));
            pipe->InitBuffer(tb.bufX32, kMaxXElems * sizeof(float));
            a32Ub_ = tb.bufA32.Get<float>();
            x32Ub_ = tb.bufX32.Get<float>();
        }
        pipe->InitBuffer(tb.bufXWin, PING_PONG_SLOTS * kMaxXElems * ALIGN_BYTES);
        pipe->InitBuffer(tb.bufXIn, PING_PONG_SLOTS * kMaxXElems * sizeof(TIn));
        pipe->InitBuffer(tb.bufSums, REDUCE_SUMS_BUF_ELEMS * sizeof(float));
        pipe->InitBuffer(tb.bufDots, kSmallNMaxN * sizeof(float));
        pipe->InitBuffer(tb.bufY, kSmallNMaxN * sizeof(float));
        pipe->InitBuffer(tb.bufYIn, PING_PONG_SLOTS * kSmallNMaxN * sizeof(float));
        pipe->InitBuffer(tb.bufYRev, kSmallNMaxN * sizeof(float));
        if constexpr (!std::is_same<TOut, float>::value) {
            pipe->InitBuffer(tb.bufY32, kSmallNMaxN * sizeof(float));
            y32Ub_ = tb.bufY32.Get<float>();
        }
        pipe->InitBuffer(tb.bufYWin, PING_PONG_SLOTS * kSmallNMaxN * ALIGN_BYTES);
        pipe->InitBuffer(tb.bufStoreScr, PING_PONG_SLOTS * kSmallNMaxN * ALIGN_BYTES);
        pipe->InitBuffer(tb.bufOff, kMaxXElems * sizeof(uint32_t));
        pipe->InitBuffer(tb.bufYOff, kSmallNMaxN * sizeof(uint32_t));
        pipe->InitBuffer(tb.bufPtr, PTR_ARRAY_COUNT * PTR_CHUNK * sizeof(uint64_t));

        aInUb_ = tb.bufAIn.Get<TIn>();
        xWinUb_ = tb.bufXWin.Get<TIn>();
        xInUb_ = tb.bufXIn.Get<TIn>();
        sumsUb_ = tb.bufSums.Get<float>();
        dotsUb_ = tb.bufDots.Get<float>();
        yUb_ = tb.bufY.Get<TOut>();
        yInUb_ = tb.bufYIn.Get<TOut>();
        yRevUb_ = tb.bufYRev.Get<TOut>();
        yWinUb_ = tb.bufYWin.Get<TOut>();
        storeScrUb_ = tb.bufStoreScr.Get<TOut>();
        offUb_ = tb.bufOff.Get<uint32_t>();
        yOffUb_ = tb.bufYOff.Get<uint32_t>();
        ptrUb_ = tb.bufPtr.Get<uint64_t>();
    }

    GEMV_INLINE void InitOffsets()
    {
        const uint32_t m = tiling_.m;
        const uint32_t n = tiling_.n;
        if (geom_.incx64 > 1LL) {
            BuildLinearByteOffsets(offUb_, 0, static_cast<int32_t>(ALIGN_BYTES), m);
        } else if (geom_.incx64 < 0LL) {
            BuildLinearByteOffsets(
                offUb_, static_cast<int32_t>((m - 1U) * ALIGN_BYTES), -static_cast<int32_t>(ALIGN_BYTES), m);
        }
        if (!betaZero_ && geom_.incy64 != 1LL) {
            if (geom_.incy64 > 0LL) {
                BuildLinearByteOffsets(yOffUb_, 0, static_cast<int32_t>(ALIGN_BYTES), n);
            } else {
                BuildLinearByteOffsets(
                    yOffUb_, static_cast<int32_t>((n - 1U) * ALIGN_BYTES), -static_cast<int32_t>(ALIGN_BYTES), n);
            }
        } else if (geom_.incy64 < 0LL) {
            BuildLinearByteOffsets(
                yOffUb_, static_cast<int32_t>((n - 1U) * sizeof(TOut)), -static_cast<int32_t>(sizeof(TOut)), n);
        }
    }

    GEMV_INLINE void InitState(
        GM_ADDR aArray, GM_ADDR xArray, GM_ADDR yArray, const GemvBatchedTilingData& tiling, TPipe* pipe,
        SmallNTBufs& tb)
    {
        tiling_ = tiling;
        betaZero_ = (tiling_.flags & GEMV_BATCHED_FLAG_BETA_ZERO) != 0U;
        const uint32_t m = tiling_.m;
        const uint32_t n = tiling_.n;
        rowStride_ =
            (m <= REDUCE_CONTIG_BLOCK_ELEMS) ? AlignUpU32(m, VEC_F32_ELEMS) : AlignUpU32(m, REDUCE_CONTIG_BLOCK_ELEMS);
        aligned64_ = AlignUpU32(m, VEC_F32_ELEMS);
        lastBlk_ = (m / VEC_F32_ELEMS) * VEC_F32_ELEMS;
        rem_ = m & VEC_F32_MASK;

        geom_.Init(tiling_, false);
        InitPtrArrays(aArray, xArray, yArray, tiling_.batchCount, aArrayGm_, xArrayGm_, yArrayGm_);
        InitBuffers(pipe, tb);
        ev_.InitPingPong(pipe);
        ev_.InitStreamMte3(pipe);
        InitOffsets();

        gapXBytes_ = (geom_.absIncx > 0ULL) ? static_cast<uint32_t>((geom_.absIncx - 1ULL) * sizeof(TIn)) : 0U;
        gapYBytes_ = (geom_.absIncy > 0ULL) ? static_cast<uint32_t>((geom_.absIncy - 1ULL) * sizeof(TOut)) : 0U;
        basePhysX_ = CalcStridedBasePhys(geom_.startOffX, geom_.incx64, 0U, m);
        basePhysY_ = CalcStridedBasePhys(geom_.startOffY, geom_.incy64, 0U, n);
    }

    GEMV_INLINE void ComputeDotsShortStride(LocalTensor<float> aCur, LocalTensor<float> x32)
    {
        const uint32_t n = tiling_.n;
        const uint8_t repStride = static_cast<uint8_t>(rowStride_ / BLK_F32_ELEMS);
        const uint8_t colReps = static_cast<uint8_t>(n);
        const BinaryRepeatParams mulP(1U, 1U, 1U, repStride, repStride, 0U);
        if (rowStride_ == VEC_F32_ELEMS) {
            Mul(aCur, aCur, x32, static_cast<uint64_t>(tiling_.m), colReps, mulP);
            PipeBarrier<PIPE_V>();
            WholeReduceSum(
                dotsUb_, aCur, static_cast<int32_t>(tiling_.m), static_cast<int32_t>(n), 1, 1,
                static_cast<int32_t>(VEC_REPEAT_BLK_STRIDE));
            PipeBarrier<PIPE_V>();
            return;
        }
        const uint32_t fullSlices = tiling_.m / VEC_F32_ELEMS;
        for (uint32_t sl = 0U; sl < fullSlices; ++sl) {
            const uint32_t sOff = sl * VEC_F32_ELEMS;
            Mul(aCur[sOff], aCur[sOff], x32[sOff], static_cast<uint64_t>(VEC_F32_ELEMS), colReps, mulP);
        }
        if (rem_ != 0U) {
            Mul(aCur[lastBlk_], aCur[lastBlk_], x32[lastBlk_], static_cast<uint64_t>(rem_), colReps, mulP);
            PipeBarrier<PIPE_V>();
            uint64_t tailMask[VEC_MASK_WORDS] = {(~0ULL) << rem_, 0ULL};
            Duplicate(aCur[lastBlk_], 0.0F, tailMask, colReps, 1U, repStride);
        }
        PipeBarrier<PIPE_V>();
        BlockReduceSumContig(sumsUb_, aCur, n * rowStride_);
        WholeReduceSum(
            dotsUb_, sumsUb_, static_cast<int32_t>(rowStride_ / BLK_F32_ELEMS), static_cast<int32_t>(n), 1, 1,
            static_cast<int32_t>(rowStride_ / VEC_F32_ELEMS));
        PipeBarrier<PIPE_V>();
    }

    GEMV_INLINE void ComputeDotsLongStride(LocalTensor<float> aCur, LocalTensor<float> x32)
    {
        const uint32_t m = tiling_.m;
        const uint32_t n = tiling_.n;
        PipeBarrier<PIPE_V>();
        for (uint32_t c = 0U; c < n; ++c) {
            Mul(aCur[c * rowStride_], aCur[c * rowStride_], x32, static_cast<int32_t>(m));
        }
        if (rem_ != 0U || aligned64_ < rowStride_) {
            uint64_t tailMask[VEC_MASK_WORDS] = {(rem_ != 0U) ? ((~0ULL) << rem_) : 0ULL, 0ULL};
            PipeBarrier<PIPE_V>();
            for (uint32_t c = 0U; c < n; ++c) {
                const uint32_t off = c * rowStride_;
                if (rem_ != 0U) {
                    Duplicate(
                        aCur[off + lastBlk_], 0.0F, tailMask, 1U, 1U, static_cast<uint8_t>(VEC_REPEAT_BLK_STRIDE));
                }
                if (aligned64_ < rowStride_) {
                    Duplicate(aCur[off + aligned64_], 0.0F, static_cast<int32_t>(rowStride_ - aligned64_));
                }
            }
        }
        PipeBarrier<PIPE_V>();
        BlockReduceSumContig(sumsUb_, aCur, n * rowStride_);
        BlockReduceSumContig(aCur, sumsUb_, n * (rowStride_ / BLK_F32_ELEMS));
        WholeReduceSum(
            dotsUb_, aCur, static_cast<int32_t>(rowStride_ / VEC_F32_ELEMS), static_cast<int32_t>(n), 1, 1,
            static_cast<int32_t>(rowStride_ / REDUCE_CONTIG_BLOCK_ELEMS));
        PipeBarrier<PIPE_V>();
    }

    GEMV_INLINE void PrepareStridedYSlot(LocalTensor<TOut> slotScr, LocalTensor<TOut> storeSrc)
    {
        const uint32_t n = tiling_.n;
        LocalTensor<TOut> expSrc = storeSrc;
        if (geom_.incy64 < 0LL) {
            if (!betaZero_) {
                BuildLinearByteOffsets(
                    yOffUb_, static_cast<int32_t>((n - 1U) * sizeof(TOut)), -static_cast<int32_t>(sizeof(TOut)), n);
            }
            VecGather<TOut>(yRevUb_, storeSrc, yOffUb_, n);
            expSrc = yRevUb_;
            if (!betaZero_) {
                BuildLinearByteOffsets(
                    yOffUb_, static_cast<int32_t>((n - 1U) * ALIGN_BYTES), -static_cast<int32_t>(ALIGN_BYTES), n);
            }
        }
        VecExpandTo32BBlocks<TOut>(slotScr, expSrc, n);
    }

    GEMV_INLINE void ScaleAddAndStoreY(GlobalTensor<TOut> yGm, uint32_t slot, bool releaseAfterY, event_t curVMte2)
    {
        const uint32_t n = tiling_.n;
        if (tiling_.alpha != 1.0F) {
            Muls(dotsUb_, dotsUb_, tiling_.alpha, static_cast<int32_t>(n));
            PipeBarrier<PIPE_V>();
        }
        if (!betaZero_) {
            LocalTensor<TOut> yLoaded = (geom_.incy64 == 1LL) ? yInUb_[slot * kSmallNMaxN] : yUb_;
            if (geom_.incy64 != 1LL) {
                VecGather<TOut>(yUb_, yWinUb_[slot * kYWinSlotElems], yOffUb_, n);
            }
            if constexpr (std::is_same<TOut, float>::value) {
                Axpy(dotsUb_, yLoaded.template ReinterpretCast<float>(), tiling_.beta, static_cast<int32_t>(n));
                PipeBarrier<PIPE_V>();
            } else {
                CastToF32<TOut>(y32Ub_, yLoaded, n);
                Axpy(dotsUb_, y32Ub_, tiling_.beta, static_cast<int32_t>(n));
                PipeBarrier<PIPE_V>();
            }
            if (releaseAfterY) {
                SetFlag<HardEvent::V_MTE2>(curVMte2);
            }
        }
        LocalTensor<TOut> storeSrc = std::is_same<TOut, float>::value ? dotsUb_.template ReinterpretCast<TOut>() : yUb_;
        if constexpr (!std::is_same<TOut, float>::value) {
            CastFromF32<TOut>(yUb_, dotsUb_, n);
        }
        const event_t curVM3 = (mte3State_.slot == 0U) ? ev_.vMte30 : ev_.vMte31;
        const event_t curM3V = (mte3State_.slot == 0U) ? ev_.mte3V0 : ev_.mte3V1;
        if (mte3State_.IsCurUsed()) {
            WaitFlag<HardEvent::MTE3_V>(curM3V);
        }
        LocalTensor<TOut> slotScr = storeScrUb_[mte3State_.slot * kScrElems];
        if (geom_.incy64 == 1LL) {
            BitExactCopyUb<TOut>(slotScr, storeSrc, n);
        } else {
            PrepareStridedYSlot(slotScr, storeSrc);
        }
        SyncHard<HardEvent::V_MTE3>(curVM3);
        const bool unitY = (geom_.incy64 == 1LL);
        const uint64_t yOff = static_cast<uint64_t>(unitY ? geom_.startOffY : basePhysY_);
        DataCopyExtParams cpY =
            unitY ?
                DataCopyExtParams{1U, static_cast<uint32_t>(n * sizeof(TOut)), 0U, 0U, 0U} :
                DataCopyExtParams{static_cast<uint16_t>(n), static_cast<uint32_t>(sizeof(TOut)), 0U, gapYBytes_, 0U};
        DataCopyPad(yGm[yOff], slotScr, cpY);
        SetFlag<HardEvent::MTE3_V>(curM3V);
        mte3State_.MarkCurAndFlip();
    }

    GEMV_INLINE void IssueBatchLoad(uint32_t b, uint32_t slot)
    {
        (void)ptrCache_.FetchBatchPtrs(b, bEnd_, true, aArrayGm_, xArrayGm_, yArrayGm_, ptrUb_, ev_.mte2S, ev_.sMte2);
        GlobalTensor<TIn> aGm;
        GlobalTensor<TIn> xGm;
        GlobalTensor<TOut> yGm;
        SetBatchGlobalTensors<TIn, TOut>(ptrCache_, geom_, 0ULL, aGm, xGm, yGm);
        yAddrSlot_[slot] = ptrCache_.yPtr;

        DataCopyPadExtParams<TIn> noPadX{false, 0U, 0U, static_cast<TIn>(0.0F)};
        DataCopyPadExtParams<TOut> noPadY{false, 0U, 0U, static_cast<TOut>(0.0F)};
        if (geom_.incx64 == 1LL) {
            CopyFlat1D<TIn>(xInUb_[slot * kMaxXElems], xGm, static_cast<uint64_t>(geom_.startOffX), tiling_.m);
        } else {
            DataCopyExtParams cpX2D{
                static_cast<uint16_t>(tiling_.m), static_cast<uint32_t>(sizeof(TIn)), gapXBytes_, 0U, 0U};
            DataCopyPad(xWinUb_[slot * kXWinSlotElems], xGm[static_cast<uint64_t>(basePhysX_)], cpX2D, noPadX);
        }
        CopyMatrixTile2D<TIn>(aInUb_[slot * kSmallNAElems], aGm, 0ULL, tiling_.m, tiling_.n, geom_.uLda, rowStride_);
        if (!betaZero_) {
            if (geom_.incy64 == 1LL) {
                DataCopyExtParams cpY1D{1U, static_cast<uint32_t>(tiling_.n * sizeof(TOut)), 0U, 0U, 0U};
                DataCopyPad(yInUb_[slot * kSmallNMaxN], yGm[static_cast<uint64_t>(geom_.startOffY)], cpY1D, noPadY);
            } else {
                DataCopyExtParams cpY2DIn{
                    static_cast<uint16_t>(tiling_.n), static_cast<uint32_t>(sizeof(TOut)), gapYBytes_, 0U, 0U};
                DataCopyPad(yWinUb_[slot * kYWinSlotElems], yGm[static_cast<uint64_t>(basePhysY_)], cpY2DIn, noPadY);
            }
        }
        SetFlag<HardEvent::MTE2_V>((slot == 0U) ? ev_.mte2V0 : ev_.mte2V1);
    }

    GEMV_INLINE void ProcessBatch(uint32_t b)
    {
        const uint32_t slot = (b - bBegin_) & 1U;
        const uint32_t nextSlot = 1U - slot;
        const event_t curMte2V = (slot == 0U) ? ev_.mte2V0 : ev_.mte2V1;
        const event_t curVMte2 = (slot == 0U) ? ev_.vMte20 : ev_.vMte21;
        const event_t nxtVMte2 = (nextSlot == 0U) ? ev_.vMte20 : ev_.vMte21;

        if (b + 1U < bEnd_) {
            if (b > bBegin_) {
                WaitFlag<HardEvent::V_MTE2>(nxtVMte2);
            }
            IssueBatchLoad(b + 1U, nextSlot);
        }

        WaitFlag<HardEvent::MTE2_V>(curMte2V);
        LocalTensor<TIn> aSlot = aInUb_[slot * kSmallNAElems];
        LocalTensor<TIn> xSlot = xInUb_[slot * kMaxXElems];
        if (geom_.incx64 != 1LL) {
            VecGather<TIn>(xSlot, xWinUb_[slot * kXWinSlotElems], offUb_, tiling_.m);
        }
        LocalTensor<float> x32 = std::is_same<TIn, float>::value ? xSlot.template ReinterpretCast<float>() : x32Ub_;
        LocalTensor<float> aCur = std::is_same<TIn, float>::value ? aSlot.template ReinterpretCast<float>() : a32Ub_;
        const bool needRelease = (b + PING_PONG_SLOTS < bEnd_);
        if constexpr (!std::is_same<TIn, float>::value) {
            Cast(x32, xSlot, RoundMode::CAST_NONE, tiling_.m);
            Cast(aCur, aSlot, RoundMode::CAST_NONE, tiling_.n * rowStride_);
            PipeBarrier<PIPE_V>();
            if (needRelease && betaZero_) {
                SetFlag<HardEvent::V_MTE2>(curVMte2);
            }
        }
        if (rowStride_ > VEC_F32_ELEMS && rem_ != 0U) {
            uint64_t tailMask[VEC_MASK_WORDS] = {(~0ULL) << rem_, 0ULL};
            Duplicate(x32[lastBlk_], 0.0F, tailMask, 1U, 1U, static_cast<uint8_t>(VEC_REPEAT_BLK_STRIDE));
        }
        if (rowStride_ <= REDUCE_CONTIG_BLOCK_ELEMS) {
            ComputeDotsShortStride(aCur, x32);
        } else {
            ComputeDotsLongStride(aCur, x32);
        }
        if constexpr (std::is_same<TIn, float>::value) {
            if (needRelease && betaZero_) {
                SetFlag<HardEvent::V_MTE2>(curVMte2);
            }
        }
        GlobalTensor<TOut> yGm;
        yGm.SetGlobalBuffer(reinterpret_cast<__gm__ TOut*>(yAddrSlot_[slot]), geom_.spanY);
        ScaleAddAndStoreY(yGm, slot, needRelease && !betaZero_, curVMte2);
    }
};

template <typename TIn, typename TOut>
using GemvBatchedTFlatSingleKernel = GemvBatchedTFlatKernel<TIn, TOut, true>;

} // namespace

DEFINE_GEMV_BATCHED_5_KERNELS(gemv_batched_t_flat, GemvBatchedTFlatKernel)
DEFINE_GEMV_BATCHED_5_KERNELS(gemv_batched_t_flat_single, GemvBatchedTFlatSingleKernel)
DEFINE_GEMV_BATCHED_5_KERNELS(gemv_batched_t_flat_mid, GemvBatchedTFlatMidKernel)
DEFINE_GEMV_BATCHED_5_KERNELS(gemv_batched_t1_tiny, GemvBatchedT1TinyKernel)
DEFINE_GEMV_BATCHED_5_KERNELS(gemv_batched_t_smallm, GemvBatchedTSmallMKernel)
DEFINE_GEMV_BATCHED_5_KERNELS(gemv_batched_t_smalln, GemvBatchedTSmallNKernel)
DEFINE_GEMV_BATCHED_5_KERNELS(gemv_batched_single_dot, GemvBatchedSingleDotKernel)
