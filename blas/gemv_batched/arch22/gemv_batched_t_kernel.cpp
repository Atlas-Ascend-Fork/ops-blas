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
 * \file gemv_batched_t_kernel.cpp
 * \brief Trans=T/C kernels for aclblasGemvBatched on arch22 (general, big-M, row-pinned L2, and large-M).
 */

#include "gemv_batched_kernel_common.h"

using namespace AscendC;
using namespace gemv_batched_arch22;

namespace {

constexpr uint32_t T_BIGM_SLOT_ELEMS_F32 = 16384U;
constexpr uint32_t PIN_PTR_CHUNK = 64U;
constexpr uint64_t PIN_L2_BUDGET_BYTES = 188743680ULL;
constexpr uint64_t BIGM_L2_BYPASS_THRESHOLD = 100663296ULL;

GEMV_INLINE uint64_t SafeDivU64(uint64_t num, uint64_t den) { return (den == 0ULL) ? 0ULL : (num / den); }

GEMV_INLINE uint32_t SafeModU32(uint32_t num, uint32_t den) { return (den == 0U) ? 0U : (num % den); }

GEMV_INLINE void CopyDotsScalar(
    LocalTensor<float> dstUb, uint32_t dstOff, LocalTensor<float> srcUb, uint32_t srcOff, uint32_t count, event_t evtVS,
    event_t evtSV)
{
    SyncHard<HardEvent::V_S>(evtVS);
    for (uint32_t k = 0U; k < count; ++k) {
        dstUb.SetValue(dstOff + k, srcUb.GetValue(srcOff + k));
    }
    SyncHard<HardEvent::S_V>(evtSV);
}

GEMV_INLINE void ZeroX32Tail(LocalTensor<float> x32, uint32_t rCnt)
{
    const uint32_t xRem = rCnt & VEC_F32_MASK;
    if (xRem != 0U) {
        uint64_t xMask[VEC_MASK_WORDS] = {(~0ULL) << xRem, 0ULL};
        Duplicate(
            x32[(rCnt / VEC_F32_ELEMS) * VEC_F32_ELEMS], 0.0F, xMask, 1U, 1U,
            static_cast<uint8_t>(VEC_REPEAT_BLK_STRIDE));
        PipeBarrier<PIPE_V>();
    }
}

GEMV_INLINE void ReduceContig512Block(
    LocalTensor<float> dotDst, LocalTensor<float> aCur, LocalTensor<float> sumsUb, uint32_t cols, uint32_t rowStride)
{
    BlockReduceSumContig(sumsUb, aCur, cols * rowStride);
    BlockReduceSumContig(aCur, sumsUb, cols * (rowStride / BLK_F32_ELEMS));
    WholeReduceSum(
        dotDst, aCur, static_cast<int32_t>(rowStride / VEC_F32_ELEMS), static_cast<int32_t>(cols), 1, 1,
        static_cast<int32_t>(rowStride / REDUCE_CONTIG_BLOCK_ELEMS));
    PipeBarrier<PIPE_V>();
}

GEMV_INLINE void ReduceDotBlockMultiSlice(
    LocalTensor<float> aCur, LocalTensor<float> sumsUb, LocalTensor<float> dotsUb, uint32_t cols, uint32_t rowStride)
{
    if ((rowStride % REDUCE_CONTIG_BLOCK_ELEMS) == 0U &&
        (cols * (rowStride / BLK_F32_ELEMS)) <= REDUCE_SUMS_BUF_ELEMS) {
        ReduceContig512Block(dotsUb, aCur, sumsUb, cols, rowStride);
        return;
    }

    const uint8_t repStride = static_cast<uint8_t>(rowStride / BLK_F32_ELEMS);
    const uint8_t colReps = static_cast<uint8_t>(cols);
    const BinaryRepeatParams addParams(1U, 1U, 1U, repStride, repStride, repStride);
    uint32_t curSlices = rowStride / VEC_F32_ELEMS;
    while (curSlices > PAIR_FACTOR) {
        const uint32_t halfSlices = (curSlices + 1U) >> 1U;
        const uint32_t foldSlices = curSlices - halfSlices;
        for (uint32_t sl = 0U; sl < foldSlices; ++sl) {
            const uint32_t dstOff = sl * VEC_F32_ELEMS;
            const uint32_t srcOff = (halfSlices + sl) * VEC_F32_ELEMS;
            Add(aCur[dstOff], aCur[dstOff], aCur[srcOff], static_cast<uint64_t>(VEC_F32_ELEMS), colReps, addParams);
        }
        PipeBarrier<PIPE_V>();
        curSlices = halfSlices;
    }
    const BinaryRepeatParams finalAddParams(
        1U, 1U, 1U, static_cast<uint8_t>(VEC_REPEAT_BLK_STRIDE), repStride, repStride);
    Add(sumsUb, aCur[0U], aCur[VEC_F32_ELEMS], static_cast<uint64_t>(VEC_F32_ELEMS), colReps, finalAddParams);
    PipeBarrier<PIPE_V>();
    WholeReduceSum(
        dotsUb, sumsUb, static_cast<int32_t>(VEC_F32_ELEMS), static_cast<int32_t>(cols), 1, 1,
        static_cast<int32_t>(VEC_REPEAT_BLK_STRIDE));
    PipeBarrier<PIPE_V>();
}

GEMV_INLINE void ComputeDotBlock(
    LocalTensor<float> aCur, LocalTensor<float> x32, LocalTensor<float> sumsUb, LocalTensor<float> dotsUb,
    uint32_t cols, uint32_t rCnt, uint32_t rowStride)
{
    const uint32_t lastBlk = (rCnt / VEC_F32_ELEMS) * VEC_F32_ELEMS;
    const uint32_t rem = rCnt & VEC_F32_MASK;
    const uint8_t repStride = static_cast<uint8_t>(rowStride / BLK_F32_ELEMS);
    const uint8_t colReps = static_cast<uint8_t>(cols);
    const uint32_t numSlices = rowStride / VEC_F32_ELEMS;
    const BinaryRepeatParams mulParams(1U, 1U, 1U, repStride, repStride, 0U);

    if (rem != 0U) {
        uint64_t tailMask[VEC_MASK_WORDS] = {(~0ULL) << rem, 0ULL};
        Duplicate(aCur[lastBlk], 0.0F, tailMask, colReps, 1U, repStride);
        PipeBarrier<PIPE_V>();
    }
    for (uint32_t sl = 0U; sl < numSlices; ++sl) {
        const uint32_t sOff = sl * VEC_F32_ELEMS;
        Mul(aCur[sOff], aCur[sOff], x32[sOff], static_cast<uint64_t>(VEC_F32_ELEMS), colReps, mulParams);
    }
    PipeBarrier<PIPE_V>();

    if (rowStride == VEC_F32_ELEMS) {
        WholeReduceSum(
            dotsUb, aCur, static_cast<int32_t>(VEC_F32_ELEMS), static_cast<int32_t>(cols), 1, 1,
            static_cast<int32_t>(VEC_REPEAT_BLK_STRIDE));
        PipeBarrier<PIPE_V>();
        return;
    }
    ReduceDotBlockMultiSlice(aCur, sumsUb, dotsUb, cols, rowStride);
}

template <typename TIn, typename TOut>
struct TransTBuffers {
    LocalTensor<TIn> aIn;
    LocalTensor<float> a32;
    LocalTensor<TIn> xIn;
    LocalTensor<float> x32;
    LocalTensor<float> sums;
    LocalTensor<float> dots;
    LocalTensor<float> dotsOut;
    LocalTensor<TOut> y;
    LocalTensor<float> y32;
    LocalTensor<TIn> winIn;
    LocalTensor<TOut> winOut;
    LocalTensor<uint32_t> off;
    LocalTensor<uint32_t> storeOff;
    LocalTensor<uint64_t> ptr;

    template <uint32_t kSlotElems>
    GEMV_INLINE void InitMatrix(
        TPipe* pipe, TBuf<TPosition::VECCALC>& bAIn, TBuf<TPosition::VECCALC>& bA32, TBuf<TPosition::VECCALC>& bXIn,
        TBuf<TPosition::VECCALC>& bX32)
    {
        constexpr uint32_t aInBytes = PING_PONG_SLOTS * kSlotElems * static_cast<uint32_t>(sizeof(TIn));
        pipe->InitBuffer(bAIn, aInBytes);
        pipe->InitBuffer(bXIn, T_R_TILE * sizeof(TIn));
        aIn = bAIn.Get<TIn>();
        xIn = bXIn.Get<TIn>();
        if constexpr (!std::is_same<TIn, float>::value) {
            pipe->InitBuffer(bA32, kSlotElems * sizeof(float));
            pipe->InitBuffer(bX32, T_R_TILE * sizeof(float));
            a32 = bA32.Get<float>();
            x32 = bX32.Get<float>();
        } else {
            x32 = xIn.template ReinterpretCast<float>();
        }
    }

    GEMV_INLINE void InitOut(
        TPipe* pipe, TBuf<TPosition::VECCALC>& bSums, TBuf<TPosition::VECCALC>& bDots,
        TBuf<TPosition::VECCALC>& bDotsOut, TBuf<TPosition::VECCALC>& bY, TBuf<TPosition::VECCALC>& bY32)
    {
        pipe->InitBuffer(bSums, T_SUMS_COLS * VEC_F32_ELEMS * sizeof(float));
        pipe->InitBuffer(bDots, T_OUT_BUF * sizeof(float));
        pipe->InitBuffer(bDotsOut, T_OUT_BUF * sizeof(float));
        pipe->InitBuffer(bY, T_OUT_BUF * sizeof(float));
        sums = bSums.Get<float>();
        dots = bDots.Get<float>();
        dotsOut = bDotsOut.Get<float>();
        y = bY.Get<TOut>();
        if constexpr (!std::is_same<TOut, float>::value) {
            pipe->InitBuffer(bY32, T_OUT_BUF * sizeof(float));
            y32 = bY32.Get<float>();
        } else {
            y32 = y.template ReinterpretCast<float>();
        }
    }

    GEMV_INLINE void InitAux(
        TPipe* pipe, TBuf<TPosition::VECCALC>& bWin, TBuf<TPosition::VECCALC>& bOff,
        TBuf<TPosition::VECCALC>& bStoreOff, TBuf<TPosition::VECCALC>& bPtr)
    {
        InitAuxIoBufs<TIn, TOut>(pipe, bWin, bOff, bStoreOff, bPtr, winIn, winOut, off, storeOff, ptr);
    }
};

#define INIT_TRANS_T_TBUFS(pipePtr, slotElemsVal)                                     \
    TBuf<TPosition::VECCALC> bAIn;                                                    \
    TBuf<TPosition::VECCALC> bA32;                                                    \
    TBuf<TPosition::VECCALC> bXIn;                                                    \
    TBuf<TPosition::VECCALC> bX32;                                                    \
    TBuf<TPosition::VECCALC> bSums;                                                   \
    TBuf<TPosition::VECCALC> bDots;                                                   \
    TBuf<TPosition::VECCALC> bDotsOut;                                                \
    TBuf<TPosition::VECCALC> bY;                                                      \
    TBuf<TPosition::VECCALC> bY32;                                                    \
    TBuf<TPosition::VECCALC> bWin;                                                    \
    TBuf<TPosition::VECCALC> bOff;                                                    \
    TBuf<TPosition::VECCALC> bStoreOff;                                               \
    TBuf<TPosition::VECCALC> bPtr;                                                    \
    this->ub_.template InitMatrix<(slotElemsVal)>((pipePtr), bAIn, bA32, bXIn, bX32); \
    this->ub_.InitOut((pipePtr), bSums, bDots, bDotsOut, bY, bY32);                   \
    this->ub_.InitAux((pipePtr), bWin, bOff, bStoreOff, bPtr);                        \
    InitStoreMergeOffsets<TOut>(this->ub_.storeOff, this->geom_.incy64, this->tiling_.n, this->ev_.vS, this->ev_.sV)

template <typename TIn, typename TOut, uint32_t kSlotElems>
class TransTCommon {
protected:
    GEMV_INLINE bool InitCommon(
        GM_ADDR aArray, GM_ADDR xArray, GM_ADDR yArray, const GemvBatchedTilingData& tiling, TPipe* pipe)
    {
        blockIdx_ = static_cast<uint32_t>(GetBlockIdx());
        if (tiling.usedCoreNum == 0U || blockIdx_ >= tiling.usedCoreNum || tiling.batchCount == 0U ||
            tiling.tilesPerBatch == 0U) {
            return false;
        }
        tiling_ = tiling;
        betaZero_ = (tiling_.flags & GEMV_BATCHED_FLAG_BETA_ZERO) != 0U;
        geom_.Init(tiling_, false);

        aArrayGm_.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(aArray), tiling_.batchCount);
        xArrayGm_.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(xArray), tiling_.batchCount);
        yArrayGm_.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(yArray), tiling_.batchCount);

        ev_.InitPingPong(pipe);

        batchContigMode_ = (tiling_.tilesPerBatch == 1U);
        bBegin_ = 0U;
        bEnd_ = 0U;
        if (batchContigMode_) {
            const uint64_t b0 = static_cast<uint64_t>(blockIdx_) * tiling_.batchCount;
            const uint64_t b1 = static_cast<uint64_t>(blockIdx_ + 1U) * tiling_.batchCount;
            bBegin_ = static_cast<uint32_t>(SafeDivU64(b0, tiling_.usedCoreNum));
            bEnd_ = static_cast<uint32_t>(SafeDivU64(b1, tiling_.usedCoreNum));
        }
        return true;
    }

    GEMV_INLINE void FlushTransTOutput(GlobalTensor<TOut> yGm, uint32_t yStart, uint32_t count)
    {
        ScaleAddBetaAndCast<TOut>(
            ub_.dotsOut, yGm, geom_.startOffY, geom_.incy64, yStart, count, tiling_.alpha, tiling_.beta, betaZero_,
            ub_.y, ub_.y32, ub_.winOut, ub_.off, ev_.mte2V2, ev_.vMte22);
        LocalTensor<TOut> storeSrc =
            std::is_same<TOut, float>::value ? ub_.dotsOut.template ReinterpretCast<TOut>() : ub_.y;
        StoreVecFast<TOut>(
            yGm, geom_.startOffY, geom_.incy64, yStart, count, storeSrc, ub_.winOut, ub_.off, ub_.storeOff, ev_.mte2V2,
            ev_.vMte22, ev_.vMte30, ev_.mte3V0);
    }

    GEMV_INLINE bool PreparePermutedTile(
        uint64_t tid, uint64_t xL2Off, GlobalTensor<TIn>& aGm, GlobalTensor<TIn>& xGm, GlobalTensor<TOut>& yGm,
        uint32_t& colBegin, uint32_t& colEnd, bool& batchChanged)
    {
        uint32_t b = 0U;
        if (batchContigMode_) {
            b = static_cast<uint32_t>(tid);
            colBegin = 0U;
            colEnd = tiling_.n;
        } else {
            b = static_cast<uint32_t>(SafeDivU64(tid, tiling_.tilesPerBatch));
            const uint32_t remTid = static_cast<uint32_t>(tid - static_cast<uint64_t>(b) * tiling_.tilesPerBatch);
            const uint32_t t =
                (tiling_.tilesPerBatch == TILE_PERM_SPECIAL_TPB && tiling_.batchCount == TILE_PERM_SPECIAL_BATCH) ?
                    SafeModU32(remTid + TILE_PERM_SPECIAL_SHIFT, TILE_PERM_SPECIAL_TPB) :
                    SafeModU32(remTid + b * TILE_PERM_PRIME_STEP, tiling_.tilesPerBatch);
            const uint32_t tileAlign = (geom_.absIncy > SMALL_STRIDE_MAX_U64) ? BLK_F32_ELEMS : AlignElems<TOut>();
            ComputeGroupTileBounds(tiling_.n, tileAlign, tiling_.tilesPerBatch, t, colBegin, colEnd);
        }
        if (colBegin >= colEnd) {
            return false;
        }
        batchChanged = ptrCache_.FetchBatchPtrs(
            b, bEnd_, batchContigMode_, aArrayGm_, xArrayGm_, yArrayGm_, ub_.ptr, ev_.mte2S, ev_.sMte2);
        aGm.SetGlobalBuffer(reinterpret_cast<__gm__ TIn*>(ptrCache_.aPtr), geom_.spanA);
        xGm.SetGlobalBuffer(reinterpret_cast<__gm__ TIn*>(ptrCache_.xPtr + xL2Off), geom_.spanX);
        yGm.SetGlobalBuffer(reinterpret_cast<__gm__ TOut*>(ptrCache_.yPtr), geom_.spanY);
        return true;
    }

    GEMV_INLINE void PrefetchNextATile(
        GlobalTensor<TIn> aGm, uint32_t colBegin, uint32_t cOff, uint32_t totalC, uint32_t nextSlot, event_t nxtVMte2,
        event_t nxtMte2V)
    {
        const uint32_t nextOff = cOff + colTile_;
        if (nextOff >= totalC) {
            return;
        }
        const uint32_t nextCols = (totalC - nextOff < colTile_) ? (totalC - nextOff) : colTile_;
        if (cOff >= colTile_) {
            WaitFlag<HardEvent::V_MTE2>(nxtVMte2);
        }
        CopyMatrixTile2D<TIn>(
            ub_.aIn[nextSlot * kSlotElems], aGm, static_cast<uint64_t>(colBegin + nextOff) * geom_.uLda, tiling_.m,
            nextCols, geom_.uLda, rowStride_);
        SetFlag<HardEvent::MTE2_V>(nxtMte2V);
    }

    GEMV_INLINE LocalTensor<float> WaitAndCastATile(
        uint32_t slot, uint32_t cCnt, uint32_t nextOff, uint32_t totalC, event_t curMte2V, event_t curVMte2)
    {
        WaitFlag<HardEvent::MTE2_V>(curMte2V);
        LocalTensor<TIn> aSlotIn = ub_.aIn[slot * kSlotElems];
        LocalTensor<float> aCur = std::is_same<TIn, float>::value ? aSlotIn.template ReinterpretCast<float>() : ub_.a32;
        if constexpr (!std::is_same<TIn, float>::value) {
            Cast(aCur, aSlotIn, RoundMode::CAST_NONE, cCnt * rowStride_);
            PipeBarrier<PIPE_V>();
            if (nextOff + colTile_ < totalC) {
                SetFlag<HardEvent::V_MTE2>(curVMte2);
            }
        }
        return aCur;
    }

    template <typename Derived>
    GEMV_INLINE void FlushStepIfNeeded(
        Derived* self, GlobalTensor<TOut> yGm, bool isLast, uint32_t& outBufStart, uint32_t& outBufCount)
    {
        constexpr uint32_t outAlign = AlignElems<TOut>();
        const bool needFlush = isLast || (outBufCount >= T_FLUSH_THRESH && (outBufCount & (outAlign - 1U)) == 0U) ||
                               (outBufCount + colTile_ > T_OUT_BUF);
        if (!needFlush) {
            return;
        }
        const uint32_t flushCnt = isLast ? outBufCount : (outBufCount & ~(outAlign - 1U));
        if (flushCnt == 0U) {
            return;
        }
        self->FlushBlock(yGm, isLast, outBufStart, flushCnt);
        outBufStart += flushCnt;
        const uint32_t remOut = outBufCount - flushCnt;
        if (remOut > 0U) {
            CopyDotsScalar(ub_.dotsOut, 0U, ub_.dotsOut, flushCnt, remOut, ev_.vS, ev_.sV);
        }
        outBufCount = remOut;
    }

    template <typename Derived>
    GEMV_INLINE void RunColStep(
        Derived* self, GlobalTensor<TIn> aGm, GlobalTensor<TOut> yGm, uint32_t colBegin, uint32_t cOff, uint32_t totalC,
        uint32_t slot, uint32_t& outBufStart, uint32_t& outBufCount)
    {
        const uint32_t cCnt = (totalC - cOff < colTile_) ? (totalC - cOff) : colTile_;
        const uint32_t nextOff = cOff + colTile_;
        const uint32_t nextSlot = 1U - slot;
        const event_t curMte2V = (slot == 0U) ? ev_.mte2V0 : ev_.mte2V1;
        const event_t curVMte2 = (slot == 0U) ? ev_.vMte20 : ev_.vMte21;
        const event_t nxtMte2V = (nextSlot == 0U) ? ev_.mte2V0 : ev_.mte2V1;
        const event_t nxtVMte2 = (nextSlot == 0U) ? ev_.vMte20 : ev_.vMte21;

        PrefetchNextATile(aGm, colBegin, cOff, totalC, nextSlot, nxtVMte2, nxtMte2V);
        LocalTensor<float> aCur = WaitAndCastATile(slot, cCnt, nextOff, totalC, curMte2V, curVMte2);

        const bool fastDot = ((outBufCount % BLK_F32_ELEMS) == 0U && (outBufCount + cCnt) <= T_OUT_BUF);
        self->ComputeTileDots(aCur, fastDot ? ub_.dotsOut[outBufCount] : ub_.dots, cCnt);
        if (!fastDot) {
            CopyDotsScalar(ub_.dotsOut, outBufCount, ub_.dots, 0U, cCnt, ev_.vS, ev_.sV);
        }
        outBufCount += cCnt;

        if constexpr (std::is_same<TIn, float>::value) {
            if (nextOff + colTile_ < totalC) {
                SetFlag<HardEvent::V_MTE2>(curVMte2);
            }
        }
        FlushStepIfNeeded(self, yGm, nextOff >= totalC, outBufStart, outBufCount);
    }

    template <bool MayPrefetch = false, typename Derived>
    GEMV_INLINE void RunDoubleBufColLoop(
        Derived* self, GlobalTensor<TIn> aGm, GlobalTensor<TOut> yGm, uint32_t colBegin, uint32_t colEnd,
        bool firstPrefetched = false)
    {
        const uint32_t totalC = colEnd - colBegin;
        if constexpr (MayPrefetch) {
            if (!firstPrefetched) {
                const uint32_t firstCols = (totalC < colTile_) ? totalC : colTile_;
                CopyMatrixTile2D<TIn>(
                    ub_.aIn[0U], aGm, static_cast<uint64_t>(colBegin) * geom_.uLda, tiling_.m, firstCols, geom_.uLda,
                    rowStride_);
                SetFlag<HardEvent::MTE2_V>(ev_.mte2V0);
            }
        } else {
            (void)firstPrefetched;
            const uint32_t firstCols = (totalC < colTile_) ? totalC : colTile_;
            CopyMatrixTile2D<TIn>(
                ub_.aIn[0U], aGm, static_cast<uint64_t>(colBegin) * geom_.uLda, tiling_.m, firstCols, geom_.uLda,
                rowStride_);
            SetFlag<HardEvent::MTE2_V>(ev_.mte2V0);
        }

        uint32_t slot = 0U;
        uint32_t outBufStart = colBegin;
        uint32_t outBufCount = 0U;
        for (uint32_t cOff = 0U; cOff < totalC; cOff += colTile_) {
            RunColStep(self, aGm, yGm, colBegin, cOff, totalC, slot, outBufStart, outBufCount);
            slot = 1U - slot;
        }
        SyncHard<HardEvent::V_MTE2>(ev_.vMte22);
    }

    GemvBatchedTilingData tiling_;
    GemvBatchGeometry geom_;
    GemvCoreEvents ev_;
    GemvPtrCache ptrCache_;
    TransTBuffers<TIn, TOut> ub_;
    GlobalTensor<uint64_t> aArrayGm_;
    GlobalTensor<uint64_t> xArrayGm_;
    GlobalTensor<uint64_t> yArrayGm_;
    uint32_t blockIdx_ = 0U;
    uint32_t bBegin_ = 0U;
    uint32_t bEnd_ = 0U;
    uint32_t rowStride_ = 0U;
    uint32_t colTile_ = 1U;
    bool betaZero_ = false;
    bool batchContigMode_ = false;
};

template <typename TIn, typename TOut>
class GemvBatchedTKernel
    : private TransTCommon<TIn, TOut, std::is_same<TIn, float>::value ? T_SLOT_ELEMS_F32 : T_SLOT_ELEMS_F16> {
    static constexpr uint32_t kSlotElems = std::is_same<TIn, float>::value ? T_SLOT_ELEMS_F32 : T_SLOT_ELEMS_F16;
    friend class TransTCommon<TIn, TOut, kSlotElems>;

public:
    GEMV_INLINE void Process(
        GM_ADDR aArray, GM_ADDR xArray, GM_ADDR yArray, const GemvBatchedTilingData& tiling, TPipe* pipe)
    {
        if (!this->InitCommon(aArray, xArray, yArray, tiling, pipe)) {
            return;
        }
        INIT_TRANS_T_TBUFS(pipe, kSlotElems);
        this->rowStride_ = AlignUpU32(this->tiling_.m, VEC_F32_ELEMS);
        const uint32_t maxBySums = (this->rowStride_ == VEC_F32_ELEMS) ? T_FLUSH_THRESH : T_SUMS_COLS;
        const uint32_t rawMaxC = SafeDivU32(kSlotElems, this->rowStride_);
        const uint32_t cappedC = (rawMaxC < maxBySums) ? rawMaxC : maxBySums;
        this->colTile_ = (cappedC >= BLK_F32_ELEMS) ? (cappedC & ~BLK_F32_MASK) : ((cappedC > 0U) ? cappedC : 1U);

        const uint64_t totalTiles = static_cast<uint64_t>(this->tiling_.batchCount) * this->tiling_.tilesPerBatch;
        const uint64_t loopStart =
            this->batchContigMode_ ? static_cast<uint64_t>(this->bBegin_) : static_cast<uint64_t>(this->blockIdx_);
        const uint64_t loopEnd = this->batchContigMode_ ? static_cast<uint64_t>(this->bEnd_) : totalTiles;
        const uint64_t loopStep = this->batchContigMode_ ? 1ULL : static_cast<uint64_t>(this->tiling_.usedCoreNum);

        for (uint64_t tid = loopStart; tid < loopEnd; tid += loopStep) {
            RunTile(tid);
        }
    }

private:
    GEMV_INLINE void LoadBatchX(GlobalTensor<TIn> xGm)
    {
        LoadVecFast<TIn>(
            xGm, this->geom_.startOffX, this->geom_.incx64, 0U, this->tiling_.m, this->ub_.xIn, this->ub_.winIn,
            this->ub_.off, this->ev_.mte2V2, this->ev_.vMte22);
        if constexpr (!std::is_same<TIn, float>::value) {
            CastToF32<TIn>(this->ub_.x32, this->ub_.xIn, this->tiling_.m);
        }
        ZeroX32Tail(this->ub_.x32, this->tiling_.m);
    }

    GEMV_INLINE void ComputeTileDots(LocalTensor<float> aCur, LocalTensor<float> dotDst, uint32_t cCnt)
    {
        ComputeDotBlock(aCur, this->ub_.x32, this->ub_.sums, dotDst, cCnt, this->tiling_.m, this->rowStride_);
    }

    GEMV_INLINE void WriteFusedHalf64Burst(
        GlobalTensor<TOut> yGm, LocalTensor<TOut> yBurst, uint32_t ySpan, uint32_t flushCnt)
    {
        CastFromF32<TOut>(this->ub_.y, this->ub_.dotsOut, flushCnt);
        LocalTensor<uint16_t> srcU = this->ub_.y.template ReinterpretCast<uint16_t>();
        LocalTensor<uint16_t> expU = this->ub_.winOut.template ReinterpretCast<uint16_t>();
        LocalTensor<uint16_t> winU = yBurst.template ReinterpretCast<uint16_t>();
        Brcb(
            expU, srcU, static_cast<uint8_t>((flushCnt + BLK_F32_MASK) / BLK_F32_ELEMS),
            BrcbRepeatParams(1U, static_cast<uint16_t>(VEC_REPEAT_BLK_STRIDE)));
        PipeBarrier<PIPE_V>();
        uint64_t mask1[VEC_MASK_WORDS] = {1ULL, 0ULL};
        Copy(
            winU, expU, mask1, static_cast<uint8_t>(flushCnt),
            CopyRepeatParams(1U, 1U, static_cast<uint8_t>(HALF64_COPY_DST_STRIDE_BLKS), 1U));
        PipeBarrier<PIPE_V>();
        SyncHard<HardEvent::V_MTE3>(this->ev_.vMte30);
        DataCopyExtParams cpOut{1U, ySpan * F16_BYTES, 0U, 0U, 0U};
        DataCopyPad(yGm[static_cast<uint64_t>(this->geom_.startOffY)], yBurst, cpOut);
        SyncHard<HardEvent::MTE3_V>(this->ev_.mte3V0);
    }

    GEMV_INLINE bool TryFusedHalf64Flush(GlobalTensor<TOut> yGm, bool isLast, uint32_t outBufStart, uint32_t flushCnt)
    {
        if constexpr (sizeof(TOut) == F16_BYTES) {
            if (!this->batchContigMode_ || !isLast || outBufStart != 0U || this->geom_.incy64 != HALF64_STRIDE_I64 ||
                flushCnt > HALF64_RMW_MAX_CHUNK) {
                return false;
            }
            const uint32_t ySpan = (flushCnt - 1U) * HALF64_STRIDE + 1U;
            SyncHard<HardEvent::V_MTE2>(this->ev_.vMte20);
            LocalTensor<TOut> yBurst = this->ub_.aIn.template ReinterpretCast<TOut>();
            CopyFlat1D<TOut>(yBurst, yGm, static_cast<uint64_t>(this->geom_.startOffY), ySpan);
            SetFlag<HardEvent::MTE2_V>(this->ev_.mte2V0);
            if (this->tiling_.alpha != 1.0F) {
                Muls(this->ub_.dotsOut, this->ub_.dotsOut, this->tiling_.alpha, static_cast<int32_t>(flushCnt));
                PipeBarrier<PIPE_V>();
            }
            if (!this->betaZero_) {
                BuildLinearByteOffsets(this->ub_.off, 0, static_cast<int32_t>(HALF64_STEP_BYTES), flushCnt);
            }
            WaitFlag<HardEvent::MTE2_V>(this->ev_.mte2V0);
            if (!this->betaZero_) {
                VecGather<TOut>(this->ub_.y, yBurst, this->ub_.off, flushCnt);
                CastToF32<TOut>(this->ub_.y32, this->ub_.y, flushCnt);
                Axpy(this->ub_.dotsOut, this->ub_.y32, this->tiling_.beta, static_cast<int32_t>(flushCnt));
                PipeBarrier<PIPE_V>();
            }
            WriteFusedHalf64Burst(yGm, yBurst, ySpan, flushCnt);
            return true;
        }
        (void)yGm;
        (void)isLast;
        (void)outBufStart;
        (void)flushCnt;
        return false;
    }

    GEMV_INLINE void FlushBlock(GlobalTensor<TOut> yGm, bool isLast, uint32_t outBufStart, uint32_t flushCnt)
    {
        if (!TryFusedHalf64Flush(yGm, isLast, outBufStart, flushCnt)) {
            this->FlushTransTOutput(yGm, outBufStart, flushCnt);
        }
    }

    GEMV_INLINE void RunTile(uint64_t tid)
    {
        GlobalTensor<TIn> aGm;
        GlobalTensor<TIn> xGm;
        GlobalTensor<TOut> yGm;
        uint32_t colBegin = 0U;
        uint32_t colEnd = 0U;
        bool batchChanged = false;
        if (!this->PreparePermutedTile(tid, 0ULL, aGm, xGm, yGm, colBegin, colEnd, batchChanged)) {
            return;
        }
        if (batchChanged) {
            LoadBatchX(xGm);
        }
        this->RunDoubleBufColLoop(this, aGm, yGm, colBegin, colEnd);
    }
};

template <typename TIn, typename TOut>
class GemvBatchedTBigMKernel
    : private TransTCommon<TIn, TOut, std::is_same<TIn, float>::value ? T_BIGM_SLOT_ELEMS_F32 : T_SLOT_ELEMS_F16> {
    static constexpr uint32_t kSlotElems = std::is_same<TIn, float>::value ? T_BIGM_SLOT_ELEMS_F32 : T_SLOT_ELEMS_F16;
    friend class TransTCommon<TIn, TOut, kSlotElems>;

public:
    GEMV_INLINE void Process(
        GM_ADDR aArray, GM_ADDR xArray, GM_ADDR yArray, const GemvBatchedTilingData& tiling, TPipe* pipe)
    {
        if (!this->InitCommon(aArray, xArray, yArray, tiling, pipe)) {
            return;
        }
        INIT_TRANS_T_TBUFS(pipe, kSlotElems);
        InitRowTiling();

        const uint64_t totalTiles = static_cast<uint64_t>(this->tiling_.batchCount) * this->tiling_.tilesPerBatch;
        const uint64_t loopStart =
            this->batchContigMode_ ?
                static_cast<uint64_t>(this->bBegin_) :
                SafeDivU64(static_cast<uint64_t>(this->blockIdx_) * totalTiles, this->tiling_.usedCoreNum);
        const uint64_t loopEnd =
            this->batchContigMode_ ?
                static_cast<uint64_t>(this->bEnd_) :
                SafeDivU64(static_cast<uint64_t>(this->blockIdx_ + 1U) * totalTiles, this->tiling_.usedCoreNum);

        for (uint64_t tid = loopStart; tid < loopEnd; ++tid) {
            RunTile(tid);
        }
        if (mte3Pending_) {
            WaitFlag<HardEvent::MTE3_V>(this->ev_.mte3V0);
        }
    }

private:
    static constexpr int64_t kPrefetchXMinStride = 8LL;
    static constexpr int64_t kPrefetchXMaxStride = 64LL;

    GEMV_INLINE void InitRowTiling()
    {
        aInBytes_ = PING_PONG_SLOTS * kSlotElems * static_cast<uint32_t>(sizeof(TIn));
        rCnt_ = this->tiling_.m;
        this->rowStride_ = AlignUpU32(rCnt_, REDUCE_CONTIG_BLOCK_ELEMS);
        const uint32_t rawMaxC = SafeDivU32(kSlotElems, this->rowStride_);
        const uint32_t maxBySums = SafeDivU32(REDUCE_SUMS_BUF_ELEMS, this->rowStride_ / BLK_F32_ELEMS);
        const uint32_t cappedC = (rawMaxC < maxBySums) ? rawMaxC : maxBySums;
        this->colTile_ = (cappedC > 0U) ? ((cappedC < T_SUMS_COLS) ? cappedC : T_SUMS_COLS) : 1U;
        lastBlk_ = (rCnt_ / VEC_F32_ELEMS) * VEC_F32_ELEMS;
        rem_ = rCnt_ & VEC_F32_MASK;
        aligned64_ = AlignUpU32(rCnt_, VEC_F32_ELEMS);

        gapYBytes_ =
            (this->geom_.absIncy > 0ULL) ? ((this->geom_.absIncy - 1ULL) * static_cast<uint64_t>(sizeof(TOut))) : 0ULL;
        canDefer2DY_ = this->betaZero_ && (this->geom_.absIncx >= SMALL_STRIDE_MAX_U64) &&
                       (rCnt_ > BIG_LOAD_MIN_COUNT) && (this->geom_.absIncy > SMALL_STRIDE_MAX_U64) &&
                       (gapYBytes_ <= UINT32_MAX_U64);
        const uint64_t totalXBytes =
            this->geom_.spanX * static_cast<uint64_t>(sizeof(TIn)) * static_cast<uint64_t>(this->tiling_.batchCount);
        xL2Off_ =
            GetL2BypassOffset(this->geom_.absIncx > SMALL_STRIDE_MAX_U64 && totalXBytes >= BIGM_L2_BYPASS_THRESHOLD);
        mte3Pending_ = false;
    }

    GEMV_INLINE void LoadBatchXBig(GlobalTensor<TIn> xGm)
    {
        LoadVecFastBig<TIn>(
            xGm, this->geom_.startOffX, this->geom_.incx64, 0U, rCnt_, this->ub_.xIn, this->ub_.winIn, this->ub_.aIn,
            aInBytes_, this->ub_.off, this->ev_.mte2V0, this->ev_.mte2V1, this->ev_.vMte20, this->ev_.vMte21);
        if constexpr (!std::is_same<TIn, float>::value) {
            CastToF32<TIn>(this->ub_.x32, this->ub_.xIn, rCnt_);
        }
        if (rem_ != 0U) {
            uint64_t tailMask[VEC_MASK_WORDS] = {(~0ULL) << rem_, 0ULL};
            Duplicate(this->ub_.x32[lastBlk_], 0.0F, tailMask, 1U, 1U, static_cast<uint8_t>(VEC_REPEAT_BLK_STRIDE));
            PipeBarrier<PIPE_V>();
        }
    }

    GEMV_INLINE bool TryPrefetchAWithX(GlobalTensor<TIn> aGm, GlobalTensor<TIn> xGm, uint32_t colBegin, uint32_t colEnd)
    {
        if constexpr (!std::is_same<TIn, float>::value) {
            return false;
        }
        if (this->geom_.incx64 <= kPrefetchXMinStride || this->geom_.incx64 > kPrefetchXMaxStride) {
            return false;
        }
        const uint32_t incx = static_cast<uint32_t>(this->geom_.incx64);
        const uint32_t bySlot = (kSlotElems - 1U) / incx + 1U;
        const uint32_t firstCnt = ((bySlot < OFF_MAX_ELEMS) ? bySlot : OFF_MAX_ELEMS) & ~BLK_F32_MASK;
        if (rCnt_ <= firstCnt || rCnt_ > PAIR_FACTOR * firstCnt) {
            return false;
        }
        const uint32_t secondCnt = rCnt_ - firstCnt;
        CopyFlat1D<TIn>(this->ub_.aIn[0U], xGm, 0U, (firstCnt - 1U) * incx + 1U);
        SetFlag<HardEvent::MTE2_V>(this->ev_.mte2V0);
        CopyFlat1D<TIn>(this->ub_.aIn[kSlotElems], xGm, firstCnt * incx, (secondCnt - 1U) * incx + 1U);
        SetFlag<HardEvent::MTE2_V>(this->ev_.mte2V1);
        BuildLinearByteOffsets(this->ub_.off, 0, static_cast<int32_t>(incx * sizeof(TIn)), firstCnt);
        WaitFlag<HardEvent::MTE2_V>(this->ev_.mte2V0);
        VecGather<TIn>(this->ub_.xIn, this->ub_.aIn[0U], this->ub_.off, firstCnt);
        SyncHard<HardEvent::V_MTE2>(this->ev_.vMte20);

        const uint32_t cols = colEnd - colBegin;
        const uint32_t firstCols = (cols < this->colTile_) ? cols : this->colTile_;
        CopyMatrixTile2D<TIn>(
            this->ub_.aIn[0U], aGm, static_cast<uint64_t>(colBegin) * this->geom_.uLda, rCnt_, firstCols,
            this->geom_.uLda, this->rowStride_);
        SetFlag<HardEvent::MTE2_V>(this->ev_.mte2V0);

        WaitFlag<HardEvent::MTE2_V>(this->ev_.mte2V1);
        VecGather<TIn>(this->ub_.xIn[firstCnt], this->ub_.aIn[kSlotElems], this->ub_.off, secondCnt);
        ZeroX32Tail(this->ub_.x32, rCnt_);
        SyncHard<HardEvent::V_MTE2>(this->ev_.vMte21);
        return true;
    }

    GEMV_INLINE void ComputeTileDots(LocalTensor<float> aCur, LocalTensor<float> dotDst, uint32_t cCnt)
    {
        const uint32_t rs = this->rowStride_;
        const uint32_t rCnt = rCnt_;
        const uint32_t rem = rem_;
        const uint32_t aligned64 = aligned64_;
        const uint32_t lastBlk = lastBlk_;
        LocalTensor<float> x32 = this->ub_.x32;
        for (uint32_t c = 0U; c < cCnt; ++c) {
            Mul(aCur[c * rs], aCur[c * rs], x32, static_cast<int32_t>(rCnt));
        }
        if (rem != 0U || aligned64 < rs) {
            uint64_t tailMask[VEC_MASK_WORDS] = {(rem != 0U) ? ((~0ULL) << rem) : 0ULL, 0ULL};
            PipeBarrier<PIPE_V>();
            for (uint32_t c = 0U; c < cCnt; ++c) {
                const uint32_t off = c * rs;
                if (rem != 0U) {
                    Duplicate(aCur[off + lastBlk], 0.0F, tailMask, 1U, 1U, static_cast<uint8_t>(VEC_REPEAT_BLK_STRIDE));
                }
                if (aligned64 < rs) {
                    Duplicate(aCur[off + aligned64], 0.0F, static_cast<int32_t>(rs - aligned64));
                }
            }
        }
        PipeBarrier<PIPE_V>();
        ReduceContig512Block(dotDst, aCur, this->ub_.sums, cCnt, rs);
    }

    GEMV_INLINE void FlushDeferred2DY(
        GlobalTensor<TOut> yGm, LocalTensor<TOut> storeSrc, uint32_t outBufStart, uint32_t flushCnt)
    {
        constexpr uint32_t outAlign = AlignElems<TOut>();
        if (mte3Pending_) {
            WaitFlag<HardEvent::MTE3_V>(this->ev_.mte3V0);
            mte3Pending_ = false;
        }
        LocalTensor<TOut> expSrc = storeSrc;
        if (this->geom_.incy64 < 0LL) {
            expSrc = this->ub_.winOut[NEG_LARGE_STRIDE_CHUNK * outAlign];
            ReverseCopyToUb<TOut>(expSrc, storeSrc, this->ub_.off, flushCnt);
        }
        VecExpandTo32BBlocks<TOut>(this->ub_.winOut, expSrc, flushCnt);
        SyncHard<HardEvent::V_MTE3>(this->ev_.vMte30);
        const int64_t basePhys = CalcStridedBasePhys(this->geom_.startOffY, this->geom_.incy64, outBufStart, flushCnt);
        DataCopyExtParams cp{
            static_cast<uint16_t>(flushCnt), static_cast<uint32_t>(sizeof(TOut)), 0U, static_cast<uint32_t>(gapYBytes_),
            0U};
        DataCopyPad(yGm[static_cast<uint64_t>(basePhys)], this->ub_.winOut, cp);
        SetFlag<HardEvent::MTE3_V>(this->ev_.mte3V0);
        mte3Pending_ = true;
    }

    GEMV_INLINE void FlushBlock(GlobalTensor<TOut> yGm, bool isLast, uint32_t outBufStart, uint32_t flushCnt)
    {
        (void)isLast;
        ScaleAddBetaAndCast<TOut>(
            this->ub_.dotsOut, yGm, this->geom_.startOffY, this->geom_.incy64, outBufStart, flushCnt,
            this->tiling_.alpha, this->tiling_.beta, this->betaZero_, this->ub_.y, this->ub_.y32, this->ub_.winOut,
            this->ub_.off, this->ev_.mte2V2, this->ev_.vMte22);
        LocalTensor<TOut> storeSrc =
            std::is_same<TOut, float>::value ? this->ub_.dotsOut.template ReinterpretCast<TOut>() : this->ub_.y;
        if (canDefer2DY_ && flushCnt <= NEG_LARGE_STRIDE_CHUNK) {
            FlushDeferred2DY(yGm, storeSrc, outBufStart, flushCnt);
            return;
        }
        if (mte3Pending_) {
            WaitFlag<HardEvent::MTE3_V>(this->ev_.mte3V0);
            mte3Pending_ = false;
        }
        StoreVecFast<TOut>(
            yGm, this->geom_.startOffY, this->geom_.incy64, outBufStart, flushCnt, storeSrc, this->ub_.winOut,
            this->ub_.off, this->ub_.storeOff, this->ev_.mte2V2, this->ev_.vMte22, this->ev_.vMte30, this->ev_.mte3V0);
    }

    GEMV_INLINE void RunTile(uint64_t tid)
    {
        GlobalTensor<TIn> aGm;
        GlobalTensor<TIn> xGm;
        GlobalTensor<TOut> yGm;
        uint32_t colBegin = 0U;
        uint32_t colEnd = 0U;
        bool batchChanged = false;
        if (!this->PreparePermutedTile(tid, xL2Off_, aGm, xGm, yGm, colBegin, colEnd, batchChanged)) {
            return;
        }
        const bool firstPrefetched = batchChanged && TryPrefetchAWithX(aGm, xGm, colBegin, colEnd);
        if (batchChanged && !firstPrefetched) {
            LoadBatchXBig(xGm);
        }
        this->template RunDoubleBufColLoop<std::is_same<TIn, float>::value>(
            this, aGm, yGm, colBegin, colEnd, firstPrefetched);
    }

    uint32_t aInBytes_ = 0U;
    uint32_t rCnt_ = 0U;
    uint32_t lastBlk_ = 0U;
    uint32_t rem_ = 0U;
    uint32_t aligned64_ = 0U;
    uint64_t gapYBytes_ = 0ULL;
    uint64_t xL2Off_ = 0ULL;
    bool canDefer2DY_ = false;
    bool mte3Pending_ = false;
};

template <typename TIn, typename TOut>
class GemvBatchedTBigMPinKernel {
public:
    GEMV_INLINE void Process(
        GM_ADDR aArray, GM_ADDR xArray, GM_ADDR yArray, const GemvBatchedTilingData& tiling, TPipe* pipe)
    {
        if constexpr (sizeof(TIn) == F16_BYTES) {
            if (!InitState(aArray, xArray, yArray, tiling)) {
                return;
            }
            TBuf<TPosition::VECCALC> bAIn;
            TBuf<TPosition::VECCALC> bA32;
            TBuf<TPosition::VECCALC> bXScr;
            TBuf<TPosition::VECCALC> bXIn;
            TBuf<TPosition::VECCALC> bX32;
            TBuf<TPosition::VECCALC> bSums;
            TBuf<TPosition::VECCALC> bDots;
            TBuf<TPosition::VECCALC> bOff;
            TBuf<TPosition::VECCALC> bY;
            TBuf<TPosition::VECCALC> bYScr;
            TBuf<TPosition::VECCALC> bPtr;
            InitMatrixBuffers(pipe, bAIn, bA32, bXScr, bXIn, bX32);
            InitOutBuffers(pipe, bSums, bDots, bOff, bY, bYScr, bPtr);
            InitCopyParams();
            LoadPtrChunk(bBegin_, false);
            PreloadFirstX();

            xSlot_ = 0U;
            mte3Pending_ = false;
            for (uint32_t b = bBegin_; b < bEnd_; ++b) {
                RunBatch(b);
            }
            if (mte3Pending_) {
                WaitFlag<HardEvent::MTE3_V>(ev_.mte3V0);
            }
        }
    }

private:
    static constexpr uint32_t kPinXChunkElems = 128U;
    static constexpr uint32_t kPinColTile = 2U;
    static constexpr uint32_t kPinMaxRows = 4096U;
    static constexpr uint32_t kPinASlotElems = kPinColTile * kPinMaxRows;
    static constexpr uint32_t kPinXScrSlotElems = 16384U;
    static constexpr uint32_t kPinSumsElems = 1024U;
    static constexpr uint32_t kPinDotsElems = 128U;
    static constexpr uint32_t kPinOffElems = 256U;
    static constexpr uint32_t kPinMaxCols = 64U;
    static constexpr uint32_t kPinRotPrime = 7U;
    static constexpr uint64_t kPinAlignPadElems = 32ULL;

    GEMV_INLINE bool InitState(GM_ADDR aArray, GM_ADDR xArray, GM_ADDR yArray, const GemvBatchedTilingData& tiling)
    {
        const uint32_t blockIdx = static_cast<uint32_t>(GetBlockIdx());
        if (tiling.usedCoreNum == 0U || blockIdx >= tiling.usedCoreNum || tiling.batchCount == 0U) {
            return false;
        }
        bBegin_ =
            static_cast<uint32_t>(SafeDivU64(static_cast<uint64_t>(blockIdx) * tiling.batchCount, tiling.usedCoreNum));
        bEnd_ = static_cast<uint32_t>(
            SafeDivU64(static_cast<uint64_t>(blockIdx + 1U) * tiling.batchCount, tiling.usedCoreNum));
        rCnt_ = tiling.m;
        n_ = tiling.n;
        nXChunks_ = rCnt_ / kPinXChunkElems;
        colTiles_ = (n_ + 1U) / kPinColTile;
        if (bBegin_ >= bEnd_ || nXChunks_ == 0U || colTiles_ == 0U) {
            return false;
        }
        tiling_ = tiling;
        uLda_ = static_cast<uint64_t>(tiling_.lda);
        absIncx_ = static_cast<uint64_t>(tiling_.incx);
        absIncy_ = static_cast<uint64_t>(tiling_.incy);
        spanA_ = uLda_ * static_cast<uint64_t>(n_);
        spanX_ = 1ULL + static_cast<uint64_t>(rCnt_ - 1U) * absIncx_;
        spanY_ = 1ULL + static_cast<uint64_t>(n_ - 1U) * absIncy_;

        const uint64_t totalABytes =
            spanA_ * static_cast<uint64_t>(F16_BYTES) * static_cast<uint64_t>(tiling_.batchCount);
        pinChunks_ = 0U;
        if (totalABytes < PIN_L2_BUDGET_BYTES) {
            const uint64_t availXBytes = PIN_L2_BUDGET_BYTES - totalABytes;
            const uint64_t chunkBytesAll = static_cast<uint64_t>(tiling_.batchCount) *
                                           static_cast<uint64_t>(kPinXChunkElems) * absIncx_ *
                                           static_cast<uint64_t>(F16_BYTES);
            const uint64_t rawPin = SafeDivU64(availXBytes, chunkBytesAll);
            pinChunks_ = (rawPin < nXChunks_) ? static_cast<uint32_t>(rawPin) : nXChunks_;
        }
        xL2Off_ = GetL2BypassOffset(true);
        yL2Off_ = GetL2BypassOffset(true);

        aArrayGm_.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(aArray), tiling_.batchCount);
        xArrayGm_.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(xArray), tiling_.batchCount);
        yArrayGm_.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(yArray), tiling_.batchCount);
        return true;
    }

    GEMV_INLINE void InitMatrixBuffers(
        TPipe* pipe, TBuf<TPosition::VECCALC>& bAIn, TBuf<TPosition::VECCALC>& bA32, TBuf<TPosition::VECCALC>& bXScr,
        TBuf<TPosition::VECCALC>& bXIn, TBuf<TPosition::VECCALC>& bX32)
    {
        pipe->InitBuffer(bAIn, PING_PONG_SLOTS * kPinASlotElems * F16_BYTES);
        pipe->InitBuffer(bA32, kPinASlotElems * F32_BYTES);
        pipe->InitBuffer(bXScr, PING_PONG_SLOTS * kPinXScrSlotElems * F16_BYTES);
        pipe->InitBuffer(bXIn, PING_PONG_SLOTS * kPinMaxRows * F16_BYTES);
        pipe->InitBuffer(bX32, kPinMaxRows * F32_BYTES);
        aInAll_ = bAIn.Get<TIn>();
        a32_ = bA32.Get<float>();
        xScr_ = bXScr.Get<uint16_t>();
        xInAll_ = bXIn.Get<TIn>();
        x32_ = bX32.Get<float>();
    }

    GEMV_INLINE void InitOutBuffers(
        TPipe* pipe, TBuf<TPosition::VECCALC>& bSums, TBuf<TPosition::VECCALC>& bDots, TBuf<TPosition::VECCALC>& bOff,
        TBuf<TPosition::VECCALC>& bY, TBuf<TPosition::VECCALC>& bYScr, TBuf<TPosition::VECCALC>& bPtr)
    {
        pipe->InitBuffer(bSums, kPinSumsElems * F32_BYTES);
        pipe->InitBuffer(bDots, kPinDotsElems * F32_BYTES);
        pipe->InitBuffer(bOff, kPinOffElems * F32_BYTES);
        pipe->InitBuffer(bY, kPinMaxCols * F32_BYTES);
        pipe->InitBuffer(bYScr, kPinMaxCols * ALIGN_BYTES);
        pipe->InitBuffer(bPtr, PTR_ARRAY_COUNT * PIN_PTR_CHUNK * sizeof(uint64_t));
        sums_ = bSums.Get<float>();
        dots_ = bDots.Get<float>();
        offU_ = bOff.Get<uint32_t>();
        yUb_ = bY.Get<TOut>();
        yScr_ = bYScr.Get<TOut>();
        ptrUb_ = bPtr.Get<uint64_t>();
        BuildLinearByteOffsets(
            offU_, 0, static_cast<int32_t>(absIncx_ * static_cast<uint64_t>(F16_BYTES)), kPinXChunkElems);
        ev_.InitPingPong(pipe);
        ev_.InitPinExtra(pipe);
    }

    GEMV_INLINE void InitCopyParams()
    {
        const uint32_t xChunkSpan =
            static_cast<uint32_t>(static_cast<uint64_t>(kPinXChunkElems - 1U) * absIncx_ + 1ULL);
        dcX_ = DataCopyParams{
            1U, static_cast<uint16_t>((xChunkSpan + BLK_F16_ELEMS + BLK_F16_MASK) / BLK_F16_ELEMS), 0U, 0U};
        padX_ = DataCopyExtParams{1U, xChunkSpan * F16_BYTES, 0U, 0U, 0U};
        dcA2_ = DataCopyParams{1U, static_cast<uint16_t>((kPinColTile * rCnt_) / BLK_F16_ELEMS), 0U, 0U};
        dcA1_ = DataCopyParams{1U, static_cast<uint16_t>(rCnt_ / BLK_F16_ELEMS), 0U, 0U};
        const uint64_t yGapBytes = (absIncy_ > 0ULL) ? ((absIncy_ - 1ULL) * static_cast<uint64_t>(sizeof(TOut))) : 0ULL;
        cpY_ = DataCopyExtParams{
            static_cast<uint16_t>(n_), static_cast<uint32_t>(sizeof(TOut)), 0U, static_cast<uint32_t>(yGapBytes), 0U};
    }

    GEMV_INLINE void LoadPtrChunk(uint32_t startB, bool syncBefore)
    {
        if (syncBefore) {
            SyncHard<HardEvent::S_MTE2>(ev_.sMte2);
        }
        ptrBase_ = startB;
        ptrLen_ = (bEnd_ - startB < PIN_PTR_CHUNK) ? (bEnd_ - startB) : PIN_PTR_CHUNK;
        DataCopyExtParams cpP{1U, static_cast<uint32_t>(ptrLen_ * sizeof(uint64_t)), 0U, 0U, 0U};
        DataCopyPadExtParams<uint64_t> noPadP{false, 0U, 0U, 0ULL};
        DataCopyPad(ptrUb_[0U], aArrayGm_[ptrBase_], cpP, noPadP);
        DataCopyPad(ptrUb_[PIN_PTR_CHUNK], xArrayGm_[ptrBase_], cpP, noPadP);
        DataCopyPad(ptrUb_[PTR_Y_SLOT * PIN_PTR_CHUNK], yArrayGm_[ptrBase_], cpP, noPadP);
        SyncHard<HardEvent::MTE2_S>(ev_.mte2S);
    }

    GEMV_INLINE uint32_t IssueXChunk(
        uint32_t dstOff, GlobalTensor<uint16_t>& xNorm, GlobalTensor<uint16_t>& xByp, uint64_t xBaseAddr, uint32_t bIdx,
        uint32_t xc)
    {
        const uint64_t gmOff = static_cast<uint64_t>(xc) * static_cast<uint64_t>(kPinXChunkElems) * absIncx_;
        const uint32_t rotXc = SafeModU32(xc + bIdx * kPinRotPrime, nXChunks_);
        const bool usePin = (rotXc < pinChunks_);
        const uint32_t misBytes = static_cast<uint32_t>(xBaseAddr & ALIGN_MASK_U64);
        if (xc > 0U && xc + 1U < nXChunks_) {
            const uint64_t alignedAddr = (xBaseAddr & ~ALIGN_MASK_U64) + (usePin ? 0ULL : xL2Off_);
            GlobalTensor<uint16_t> xAln;
            xAln.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(alignedAddr), spanX_ + kPinAlignPadElems);
            DataCopy(xScr_[dstOff], xAln[gmOff], dcX_);
            return misBytes;
        }
        GlobalTensor<uint16_t>& srcGm = usePin ? xNorm : xByp;
        if (misBytes == 0U && xc + 1U < nXChunks_) {
            DataCopy(xScr_[dstOff], srcGm[gmOff], dcX_);
            return 0U;
        }
        DataCopyPadExtParams<uint16_t> noPadU16{false, 0U, 0U, 0U};
        DataCopyPad(xScr_[dstOff], srcGm[gmOff], padX_, noPadU16);
        return 0U;
    }

    GEMV_INLINE void PreloadFirstX()
    {
        const uint64_t xAddr0 = ptrUb_.GetValue(PIN_PTR_CHUNK);
        GlobalTensor<uint16_t> xNorm0;
        GlobalTensor<uint16_t> xByp0;
        xNorm0.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(xAddr0), spanX_);
        xByp0.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(xAddr0 + xL2Off_), spanX_);
        LocalTensor<uint16_t> dstX0 = xInAll_[0U].template ReinterpretCast<uint16_t>();
        uint32_t slotBaseBytes[PING_PONG_SLOTS] = {0U, 0U};
        slotBaseBytes[0] = IssueXChunk(0U, xNorm0, xByp0, xAddr0, bBegin_, 0U);
        SetFlag<HardEvent::MTE2_V>(ev_.mte2V2);
        for (uint32_t c = 0U; c < nXChunks_; ++c) {
            const uint32_t sl = c & 1U;
            const uint32_t nsl = 1U - sl;
            if (c + 1U < nXChunks_) {
                if (c >= 1U) {
                    WaitFlag<HardEvent::V_MTE2>(nsl ? ev_.vMte23 : ev_.vMte22);
                }
                slotBaseBytes[nsl] = IssueXChunk(nsl * kPinXScrSlotElems, xNorm0, xByp0, xAddr0, bBegin_, c + 1U);
                SetFlag<HardEvent::MTE2_V>(nsl ? ev_.mte2V3 : ev_.mte2V2);
            }
            WaitFlag<HardEvent::MTE2_V>(sl ? ev_.mte2V3 : ev_.mte2V2);
            Gather(
                dstX0[c * kPinXChunkElems], xScr_[sl * kPinXScrSlotElems], offU_, slotBaseBytes[sl], kPinXChunkElems);
            PipeBarrier<PIPE_V>();
            if (c + PING_PONG_SLOTS < nXChunks_) {
                SetFlag<HardEvent::V_MTE2>(sl ? ev_.vMte23 : ev_.vMte22);
            }
        }
        SyncHard<HardEvent::V_MTE2>(ev_.vMte22);
    }

    GEMV_INLINE void ResolveBatchAddrs(uint32_t b, bool hasNext, uint64_t& aAddr, uint64_t& yAddr, uint64_t& xNxtAddr)
    {
        if (b >= ptrBase_ + ptrLen_) {
            LoadPtrChunk(b, true);
        }
        const uint32_t localB = b - ptrBase_;
        aAddr = ptrUb_.GetValue(localB);
        yAddr = ptrUb_.GetValue(PTR_Y_SLOT * PIN_PTR_CHUNK + localB);
        xNxtAddr = 0ULL;
        if (!hasNext) {
            return;
        }
        if (localB + 1U < ptrLen_) {
            xNxtAddr = ptrUb_.GetValue(PIN_PTR_CHUNK + localB + 1U);
            return;
        }
        SyncHard<HardEvent::S_MTE2>(ev_.sMte2);
        DataCopyExtParams cp1{1U, static_cast<uint32_t>(sizeof(uint64_t)), 0U, 0U, 0U};
        DataCopyPadExtParams<uint64_t> noPadP{false, 0U, 0U, 0ULL};
        DataCopyPad(ptrUb_[0U], xArrayGm_[b + 1U], cp1, noPadP);
        SyncHard<HardEvent::MTE2_S>(ev_.mte2S);
        xNxtAddr = ptrUb_.GetValue(0U);
    }

    GEMV_INLINE void PrefetchNextBatchXInit(
        GlobalTensor<uint16_t>& xNxtNorm, GlobalTensor<uint16_t>& xNxtByp, uint64_t xNxtAddr, uint32_t nextB,
        uint32_t slotBaseBytes[PING_PONG_SLOTS], uint32_t& xcIssued)
    {
        slotBaseBytes[0] = IssueXChunk(0U, xNxtNorm, xNxtByp, xNxtAddr, nextB, 0U);
        SetFlag<HardEvent::MTE2_V>(ev_.mte2V2);
        xcIssued = 1U;
        if (nXChunks_ > 1U) {
            slotBaseBytes[1] = IssueXChunk(kPinXScrSlotElems, xNxtNorm, xNxtByp, xNxtAddr, nextB, 1U);
            SetFlag<HardEvent::MTE2_V>(ev_.mte2V3);
            xcIssued = PING_PONG_SLOTS;
        }
    }

    GEMV_INLINE void DrainNextXChunks(
        uint32_t ti, GlobalTensor<uint16_t>& xNxtNorm, GlobalTensor<uint16_t>& xNxtByp, LocalTensor<uint16_t> dstXNxt,
        uint64_t xNxtAddr, uint32_t nextB, uint32_t slotBaseBytes[PING_PONG_SLOTS], uint32_t& xcIssued,
        uint32_t& xcDone)
    {
        const uint32_t targetDone = SafeDivU32((ti + 1U) * nXChunks_, colTiles_);
        while (xcDone < targetDone) {
            const uint32_t xsl = xcDone & 1U;
            WaitFlag<HardEvent::MTE2_V>(xsl ? ev_.mte2V3 : ev_.mte2V2);
            Gather(
                dstXNxt[xcDone * kPinXChunkElems], xScr_[xsl * kPinXScrSlotElems], offU_, slotBaseBytes[xsl],
                kPinXChunkElems);
            PipeBarrier<PIPE_V>();
            ++xcDone;
            if (xcIssued < nXChunks_) {
                SyncHard<HardEvent::V_MTE2>(xsl ? ev_.vMte23 : ev_.vMte22);
                slotBaseBytes[xsl] = IssueXChunk(xsl * kPinXScrSlotElems, xNxtNorm, xNxtByp, xNxtAddr, nextB, xcIssued);
                SetFlag<HardEvent::MTE2_V>(xsl ? ev_.mte2V3 : ev_.mte2V2);
                ++xcIssued;
            }
        }
    }

    GEMV_INLINE void RunColTileLoop(
        GlobalTensor<TIn>& aGm, GlobalTensor<uint16_t>& xNxtNorm, GlobalTensor<uint16_t>& xNxtByp,
        LocalTensor<uint16_t> dstXNxt, uint64_t xNxtAddr, uint32_t nextB, bool hasNext,
        uint32_t slotBaseBytes[PING_PONG_SLOTS], uint32_t& xcIssued)
    {
        uint32_t xcDone = 0U;
        for (uint32_t ti = 0U; ti < colTiles_; ++ti) {
            const uint32_t col = ti * kPinColTile;
            const uint32_t cnt = (n_ - col < kPinColTile) ? (n_ - col) : kPinColTile;
            const uint32_t sl = ti & 1U;
            const uint32_t nsl = 1U - sl;

            if (ti + 1U < colTiles_) {
                if (ti >= 1U) {
                    WaitFlag<HardEvent::V_MTE2>(nsl ? ev_.vMte21 : ev_.vMte20);
                }
                const uint32_t ncnt =
                    (n_ - (col + kPinColTile) < kPinColTile) ? (n_ - (col + kPinColTile)) : kPinColTile;
                DataCopy(
                    aInAll_[nsl * kPinASlotElems], aGm[static_cast<uint64_t>(col + kPinColTile) * uLda_],
                    (ncnt == kPinColTile) ? dcA2_ : dcA1_);
                SetFlag<HardEvent::MTE2_V>(nsl ? ev_.mte2V1 : ev_.mte2V0);
            }

            WaitFlag<HardEvent::MTE2_V>(sl ? ev_.mte2V1 : ev_.mte2V0);
            Cast(a32_, aInAll_[sl * kPinASlotElems], RoundMode::CAST_NONE, cnt * rCnt_);
            PipeBarrier<PIPE_V>();
            if (ti + PING_PONG_SLOTS < colTiles_) {
                SetFlag<HardEvent::V_MTE2>(sl ? ev_.vMte21 : ev_.vMte20);
            }
            for (uint32_t c = 0U; c < cnt; ++c) {
                Mul(a32_[c * rCnt_], a32_[c * rCnt_], x32_, static_cast<int32_t>(rCnt_));
            }
            PipeBarrier<PIPE_V>();
            ReduceContig512Block(dots_[col], a32_, sums_, cnt, rCnt_);

            if (hasNext) {
                DrainNextXChunks(ti, xNxtNorm, xNxtByp, dstXNxt, xNxtAddr, nextB, slotBaseBytes, xcIssued, xcDone);
            }
        }
    }

    GEMV_INLINE void StoreBatchY(GlobalTensor<TOut>& yGm)
    {
        if (tiling_.alpha != 1.0F) {
            Muls(dots_, dots_, tiling_.alpha, static_cast<int32_t>(n_));
            PipeBarrier<PIPE_V>();
        }
        if (mte3Pending_) {
            WaitFlag<HardEvent::MTE3_V>(ev_.mte3V0);
            mte3Pending_ = false;
        }
        LocalTensor<TOut> storeSrc = std::is_same<TOut, float>::value ? dots_.template ReinterpretCast<TOut>() : yUb_;
        if constexpr (!std::is_same<TOut, float>::value) {
            CastFromF32<TOut>(yUb_, dots_, n_);
        }
        VecExpandTo32BBlocks<TOut>(yScr_, storeSrc, n_);
        SyncHard<HardEvent::V_MTE3>(ev_.vMte30);
        DataCopyPad(yGm[0U], yScr_, cpY_);
        SetFlag<HardEvent::MTE3_V>(ev_.mte3V0);
        mte3Pending_ = true;
    }

    GEMV_INLINE void RunBatch(uint32_t b)
    {
        const bool hasNext = (b + 1U < bEnd_);
        uint64_t aAddr = 0ULL;
        uint64_t yAddr = 0ULL;
        uint64_t xNxtAddr = 0ULL;
        ResolveBatchAddrs(b, hasNext, aAddr, yAddr, xNxtAddr);

        const uint32_t nxtXSlot = 1U - xSlot_;
        Cast(x32_, xInAll_[xSlot_ * kPinMaxRows], RoundMode::CAST_NONE, rCnt_);
        PipeBarrier<PIPE_V>();

        GlobalTensor<TIn> aGm;
        GlobalTensor<TOut> yGm;
        GlobalTensor<uint16_t> xNxtNorm;
        GlobalTensor<uint16_t> xNxtByp;
        aGm.SetGlobalBuffer(reinterpret_cast<__gm__ TIn*>(aAddr), spanA_);
        yGm.SetGlobalBuffer(reinterpret_cast<__gm__ TOut*>(yAddr + yL2Off_), spanY_);
        if (hasNext) {
            xNxtNorm.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(xNxtAddr), spanX_);
            xNxtByp.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(xNxtAddr + xL2Off_), spanX_);
        }
        LocalTensor<uint16_t> dstXNxt = xInAll_[nxtXSlot * kPinMaxRows].template ReinterpretCast<uint16_t>();

        DataCopy(aInAll_[0U], aGm[0U], (n_ >= kPinColTile) ? dcA2_ : dcA1_);
        SetFlag<HardEvent::MTE2_V>(ev_.mte2V0);
        uint32_t xcIssued = 0U;
        uint32_t slotBaseBytes[PING_PONG_SLOTS] = {0U, 0U};
        if (hasNext) {
            PrefetchNextBatchXInit(xNxtNorm, xNxtByp, xNxtAddr, b + 1U, slotBaseBytes, xcIssued);
        }

        RunColTileLoop(aGm, xNxtNorm, xNxtByp, dstXNxt, xNxtAddr, b + 1U, hasNext, slotBaseBytes, xcIssued);
        StoreBatchY(yGm);
        if (hasNext) {
            SyncHard<HardEvent::V_MTE2>(ev_.vMte20);
        }
        xSlot_ = nxtXSlot;
    }

    GemvBatchedTilingData tiling_;
    GemvCoreEvents ev_;
    GlobalTensor<uint64_t> aArrayGm_;
    GlobalTensor<uint64_t> xArrayGm_;
    GlobalTensor<uint64_t> yArrayGm_;
    LocalTensor<TIn> aInAll_;
    LocalTensor<float> a32_;
    LocalTensor<uint16_t> xScr_;
    LocalTensor<TIn> xInAll_;
    LocalTensor<float> x32_;
    LocalTensor<float> sums_;
    LocalTensor<float> dots_;
    LocalTensor<uint32_t> offU_;
    LocalTensor<TOut> yUb_;
    LocalTensor<TOut> yScr_;
    LocalTensor<uint64_t> ptrUb_;
    uint32_t bBegin_ = 0U;
    uint32_t bEnd_ = 0U;
    uint32_t rCnt_ = 0U;
    uint32_t n_ = 0U;
    uint32_t nXChunks_ = 0U;
    uint32_t colTiles_ = 0U;
    uint32_t pinChunks_ = 0U;
    uint32_t ptrBase_ = 0U;
    uint32_t ptrLen_ = 0U;
    uint32_t xSlot_ = 0U;
    uint64_t uLda_ = 0ULL;
    uint64_t absIncx_ = 0ULL;
    uint64_t absIncy_ = 0ULL;
    uint64_t spanA_ = 0ULL;
    uint64_t spanX_ = 0ULL;
    uint64_t spanY_ = 0ULL;
    uint64_t xL2Off_ = 0ULL;
    uint64_t yL2Off_ = 0ULL;
    DataCopyParams dcX_;
    DataCopyParams dcA2_;
    DataCopyParams dcA1_;
    DataCopyExtParams padX_;
    DataCopyExtParams cpY_;
    bool mte3Pending_ = false;
};

template <typename TIn, typename TOut>
class GemvBatchedTLargeMKernel
    : private TransTCommon<TIn, TOut, std::is_same<TIn, float>::value ? T_SLOT_ELEMS_F32 : T_SLOT_ELEMS_F16> {
    static constexpr uint32_t kSlotElems = std::is_same<TIn, float>::value ? T_SLOT_ELEMS_F32 : T_SLOT_ELEMS_F16;
    // Keep rowStride / 8 <= 192 (fits uint8_t repeat stride) and maxC * 192 <= 2048 (fits bSums).
    static constexpr uint32_t kLargeMRTile = 1536U;

public:
    GEMV_INLINE void Process(
        GM_ADDR aArray, GM_ADDR xArray, GM_ADDR yArray, const GemvBatchedTilingData& tiling, TPipe* pipe)
    {
        if (!this->InitCommon(aArray, xArray, yArray, tiling, pipe)) {
            return;
        }
        INIT_TRANS_T_TBUFS(pipe, kSlotElems);
        const uint32_t maxC = SafeDivU32(kSlotElems, kLargeMRTile);
        this->colTile_ = (maxC < T_SUMS_COLS) ? ((maxC > 0U) ? maxC : 1U) : T_SUMS_COLS;

        const uint64_t totalTiles = static_cast<uint64_t>(this->tiling_.batchCount) * this->tiling_.tilesPerBatch;
        for (uint64_t tid = static_cast<uint64_t>(this->blockIdx_); tid < totalTiles;
             tid += static_cast<uint64_t>(this->tiling_.usedCoreNum)) {
            RunTile(tid);
        }
    }

private:
    GEMV_INLINE void LoadSingleBatchPtrs(
        uint32_t b, GlobalTensor<TIn>& aGm, GlobalTensor<TIn>& xGm, GlobalTensor<TOut>& yGm)
    {
        DataCopyExtParams cpP{1U, static_cast<uint32_t>(sizeof(uint64_t)), 0U, 0U, 0U};
        DataCopyPadExtParams<uint64_t> noPadP{false, 0U, 0U, 0ULL};
        DataCopyPad(this->ub_.ptr[0U], this->aArrayGm_[b], cpP, noPadP);
        DataCopyPad(this->ub_.ptr[PTR_CHUNK], this->xArrayGm_[b], cpP, noPadP);
        DataCopyPad(this->ub_.ptr[PTR_Y_SLOT * PTR_CHUNK], this->yArrayGm_[b], cpP, noPadP);
        SyncHard<HardEvent::MTE2_S>(this->ev_.mte2S);
        aGm.SetGlobalBuffer(reinterpret_cast<__gm__ TIn*>(this->ub_.ptr.GetValue(0U)), this->geom_.spanA);
        xGm.SetGlobalBuffer(reinterpret_cast<__gm__ TIn*>(this->ub_.ptr.GetValue(PTR_CHUNK)), this->geom_.spanX);
        yGm.SetGlobalBuffer(
            reinterpret_cast<__gm__ TOut*>(this->ub_.ptr.GetValue(PTR_Y_SLOT * PTR_CHUNK)), this->geom_.spanY);
        SyncHard<HardEvent::S_MTE2>(this->ev_.sMte2);
    }

    GEMV_INLINE void AccumulateColStrip(GlobalTensor<TIn> aGm, GlobalTensor<TIn> xGm, uint32_t cStart, uint32_t cCnt)
    {
        Duplicate(this->ub_.dotsOut, 0.0F, static_cast<int32_t>(cCnt));
        PipeBarrier<PIPE_V>();
        for (uint32_t rStart = 0U; rStart < this->tiling_.m; rStart += kLargeMRTile) {
            const uint32_t rCnt = (this->tiling_.m - rStart < kLargeMRTile) ? (this->tiling_.m - rStart) : kLargeMRTile;
            const uint32_t rowStride = AlignUpU32(rCnt, VEC_F32_ELEMS);
            LoadVecFast<TIn>(
                xGm, this->geom_.startOffX, this->geom_.incx64, rStart, rCnt, this->ub_.xIn, this->ub_.winIn,
                this->ub_.off, this->ev_.mte2V2, this->ev_.vMte22);
            if constexpr (!std::is_same<TIn, float>::value) {
                CastToF32<TIn>(this->ub_.x32, this->ub_.xIn, rCnt);
            }
            ZeroX32Tail(this->ub_.x32, rCnt);
            CopyMatrixTile2D<TIn>(
                this->ub_.aIn[0U], aGm, static_cast<uint64_t>(cStart) * this->geom_.uLda + rStart, rCnt, cCnt,
                this->geom_.uLda, rowStride);
            SyncHard<HardEvent::MTE2_V>(this->ev_.mte2V0);
            LocalTensor<float> aCur =
                std::is_same<TIn, float>::value ? this->ub_.aIn[0U].template ReinterpretCast<float>() : this->ub_.a32;
            if constexpr (!std::is_same<TIn, float>::value) {
                Cast(aCur, this->ub_.aIn[0U], RoundMode::CAST_NONE, cCnt * rowStride);
                PipeBarrier<PIPE_V>();
            }
            ComputeDotBlock(aCur, this->ub_.x32, this->ub_.sums, this->ub_.dots, cCnt, rCnt, rowStride);
            Add(this->ub_.dotsOut, this->ub_.dotsOut, this->ub_.dots, static_cast<int32_t>(cCnt));
            PipeBarrier<PIPE_V>();
            SyncHard<HardEvent::V_MTE2>(this->ev_.vMte20);
        }
    }

    GEMV_INLINE void RunTile(uint64_t tid)
    {
        const uint32_t b = static_cast<uint32_t>(SafeDivU64(tid, this->tiling_.tilesPerBatch));
        const uint32_t t = static_cast<uint32_t>(tid - static_cast<uint64_t>(b) * this->tiling_.tilesPerBatch);
        uint32_t colBegin = 0U;
        uint32_t colEnd = this->tiling_.n;
        ComputeGroupTileBounds(this->tiling_.n, AlignElems<TOut>(), this->tiling_.tilesPerBatch, t, colBegin, colEnd);
        if (colBegin >= colEnd) {
            return;
        }
        GlobalTensor<TIn> aGm;
        GlobalTensor<TIn> xGm;
        GlobalTensor<TOut> yGm;
        LoadSingleBatchPtrs(b, aGm, xGm, yGm);

        for (uint32_t cStart = colBegin; cStart < colEnd; cStart += this->colTile_) {
            const uint32_t cCnt = (colEnd - cStart < this->colTile_) ? (colEnd - cStart) : this->colTile_;
            AccumulateColStrip(aGm, xGm, cStart, cCnt);
            this->FlushTransTOutput(yGm, cStart, cCnt);
        }
    }
};

// ============================================================================
// Dedicated FP32 1D-Burst Shift-Bank BigM Kernel (1985 <= m <= 2048, odd tight lda)
// ============================================================================
class GemvBatchedTBigMFlatF32Kernel {
    static constexpr uint32_t kSlotElems = 8320U;
    static constexpr uint32_t kColTile = 4U;
    static constexpr uint32_t kMaxShiftStride = 2112U;
    static constexpr uint32_t kXPadElems = 2176U;
    static constexpr uint32_t kSumColStride = 40U;
    static constexpr uint32_t kTmpSumsOff = 1024U;
    static constexpr uint32_t kPendingFlushBatch = 8U;

public:
    GEMV_INLINE void Process(
        GM_ADDR aArray, GM_ADDR xArray, GM_ADDR yArray, const GemvBatchedTilingData& tiling, TPipe* pipe)
    {
        if (!InitCoreState(aArray, xArray, yArray, tiling, pipe)) {
            return;
        }
        InitBuffers(pipe);
        const uint64_t totalTiles = static_cast<uint64_t>(tiling_.batchCount) * tiling_.tilesPerBatch;
        const uint64_t loopStart = batchContigMode_ ?
                                       static_cast<uint64_t>(bBegin_) :
                                       SafeDivU64(static_cast<uint64_t>(blockIdx_) * totalTiles, tiling_.usedCoreNum);
        const uint64_t loopEnd =
            batchContigMode_ ? static_cast<uint64_t>(bEnd_) :
                               SafeDivU64(static_cast<uint64_t>(blockIdx_ + 1U) * totalTiles, tiling_.usedCoreNum);
        for (uint64_t tid = loopStart; tid < loopEnd; ++tid) {
            RunTile(tid);
        }
        if (mte3Pending_) {
            WaitFlag<HardEvent::MTE3_V>(ev_.mte3V0);
        }
    }

private:
    GEMV_INLINE bool InitCoreState(
        GM_ADDR aArray, GM_ADDR xArray, GM_ADDR yArray, const GemvBatchedTilingData& tiling, TPipe* pipe)
    {
        if (tiling.usedCoreNum == 0U || tiling.batchCount == 0U || tiling.tilesPerBatch == 0U) {
            return false;
        }
        blockIdx_ = static_cast<uint32_t>(GetBlockIdx());
        if (blockIdx_ >= tiling.usedCoreNum) {
            return false;
        }
        tiling_ = tiling;
        m_ = tiling_.m;
        shiftStride_ = AlignUpU32(m_ + BLK_F32_MASK, VEC_F32_ELEMS);
        betaZero_ = (tiling_.flags & GEMV_BATCHED_FLAG_BETA_ZERO) != 0U;
        geom_.Init(tiling_, false);
        ev_.InitPingPong(pipe);
        aArrayGm_.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(aArray), tiling_.batchCount);
        xArrayGm_.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(xArray), tiling_.batchCount);
        yArrayGm_.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(yArray), tiling_.batchCount);
        gapYBytes_ = (geom_.absIncy > 0ULL) ? ((geom_.absIncy - 1ULL) * sizeof(float)) : 0ULL;
        canDefer2DY_ = betaZero_ && (geom_.absIncy > SMALL_STRIDE_MAX_U64) && (gapYBytes_ <= UINT32_MAX_U64);
        const uint64_t totalXBytes = geom_.spanX * sizeof(float) * static_cast<uint64_t>(tiling_.batchCount);
        xL2Off_ = GetL2BypassOffset(geom_.absIncx > SMALL_STRIDE_MAX_U64 && totalXBytes >= BIGM_L2_BYPASS_THRESHOLD);
        mte3Pending_ = false;
        batchContigMode_ = (tiling_.tilesPerBatch == 1U);
        bBegin_ = 0U;
        bEnd_ = 0U;
        if (batchContigMode_) {
            bBegin_ = static_cast<uint32_t>(
                SafeDivU64(static_cast<uint64_t>(blockIdx_) * tiling_.batchCount, tiling_.usedCoreNum));
            bEnd_ = static_cast<uint32_t>(
                SafeDivU64(static_cast<uint64_t>(blockIdx_ + 1U) * tiling_.batchCount, tiling_.usedCoreNum));
        }
        return true;
    }

    GEMV_INLINE void InitBuffers(TPipe* pipe)
    {
        pipe->InitBuffer(bAIn_, PING_PONG_SLOTS * kSlotElems * sizeof(float));
        pipe->InitBuffer(bXShift_, BLK_F32_ELEMS * kMaxShiftStride * sizeof(float));
        pipe->InitBuffer(bXPad_, kXPadElems * sizeof(float));
        pipe->InitBuffer(bWork_, kMaxShiftStride * sizeof(float));
        pipe->InitBuffer(bSums_, REDUCE_SUMS_BUF_ELEMS * sizeof(float));
        pipe->InitBuffer(bDotsOut_, T_OUT_BUF * sizeof(float));
        pipe->InitBuffer(bY_, T_OUT_BUF * sizeof(float));
        pipe->InitBuffer(bWin_, WIN_BYTES);
        pipe->InitBuffer(bOff_, OFF_MAX_ELEMS * sizeof(uint32_t));
        pipe->InitBuffer(bStoreOff_, GM_WIN_MAX_SPAN * sizeof(uint32_t));
        pipe->InitBuffer(bPtr_, PTR_ARRAY_COUNT * PTR_CHUNK * sizeof(uint64_t));

        aIn_ = bAIn_.Get<float>();
        xShift_ = bXShift_.Get<float>();
        xPad_ = bXPad_.Get<float>();
        workUb_ = bWork_.Get<float>();
        sumsUb_ = bSums_.Get<float>();
        dotsOut_ = bDotsOut_.Get<float>();
        yUb_ = bY_.Get<float>();
        winUb_ = bWin_.Get<float>();
        offUb_ = bOff_.Get<uint32_t>();
        storeOffUb_ = bStoreOff_.Get<uint32_t>();
        ptrUb_ = bPtr_.Get<uint64_t>();
        InitStoreMergeOffsets<float>(storeOffUb_, geom_.incy64, tiling_.n, ev_.vS, ev_.sV);
    }
    GEMV_INLINE void BuildXShiftBank(GlobalTensor<float> xGm)
    {
        if (mte3Pending_) {
            WaitFlag<HardEvent::MTE3_V>(ev_.mte3V0);
            mte3Pending_ = false;
        }
        LoadVecFastBig<float>(
            xGm, geom_.startOffX, geom_.incx64, 0U, m_, xPad_[BLK_F32_ELEMS], winUb_, aIn_,
            PING_PONG_SLOTS * kSlotElems * sizeof(float), offUb_, ev_.mte2V0, ev_.mte2V1, ev_.vMte20, ev_.vMte21);
        Duplicate(xPad_[0U], 0.0F, static_cast<int32_t>(BLK_F32_ELEMS));
        ZeroTailFloats(xPad_, BLK_F32_ELEMS + m_, kXPadElems);
        Adds(xShift_[0U], xPad_[BLK_F32_ELEMS], 0.0F, static_cast<int32_t>(shiftStride_));
        BuildLinearByteOffsets(offUb_, 0, static_cast<int32_t>(sizeof(float)), OFF_MAX_ELEMS);
        for (uint32_t s = 1U; s < BLK_F32_ELEMS; ++s) {
            const uint32_t baseOff = BLK_F32_ELEMS - s;
            for (uint32_t off = 0U; off < shiftStride_; off += OFF_MAX_ELEMS) {
                const uint32_t chunk = (shiftStride_ - off < OFF_MAX_ELEMS) ? (shiftStride_ - off) : OFF_MAX_ELEMS;
                Gather(
                    xShift_[s * shiftStride_ + off], xPad_[off], offUb_, baseOff * static_cast<uint32_t>(sizeof(float)),
                    chunk);
            }
        }
        PipeBarrier<PIPE_V>();
    }

    GEMV_INLINE void LoadFlatATile(
        GlobalTensor<float> aGm, uint32_t slot, uint32_t colStart, uint32_t cols, uint32_t& headShift,
        bool& needTailZero, uint32_t& validElems)
    {
        const uint64_t pos0 = static_cast<uint64_t>(colStart) * m_;
        const uint64_t base0 = pos0 & ~BLK_F32_MASK_U64;
        headShift = static_cast<uint32_t>(pos0 & BLK_F32_MASK_U64);
        validElems = headShift + cols * m_;
        const uint32_t alignedElems = AlignUpU32(validElems, BLK_F32_ELEMS);
        if (base0 + static_cast<uint64_t>(alignedElems) <= geom_.spanA &&
            (alignedElems / BLK_F32_ELEMS) <= MAX_DATACOPY_LEN_BLKS) {
            DataCopyParams cp{1U, static_cast<uint16_t>(alignedElems / BLK_F32_ELEMS), 0U, 0U};
            DataCopy(aIn_[slot * kSlotElems], aGm[base0], cp);
            needTailZero = (base0 + static_cast<uint64_t>(validElems + VEC_F32_ELEMS) > geom_.spanA);
        } else {
            CopyFlat1D<float>(aIn_[slot * kSlotElems], aGm, base0, validElems);
            needTailZero = true;
        }
    }

    GEMV_INLINE void RecomputeExactF32(GlobalTensor<float> aGm, uint32_t colStart, uint32_t colCnt)
    {
        if (mte3Pending_) {
            WaitFlag<HardEvent::MTE3_V>(ev_.mte3V0);
            mte3Pending_ = false;
        }
        DataCopyExtParams cpA{1U, static_cast<uint32_t>(m_ * sizeof(float)), 0U, 0U, 0U};
        DataCopyPadExtParams<float> noPadA{false, 0U, 0U, 0.0F};
        for (uint32_t j = 0U; j < colCnt; ++j) {
            DataCopyPad(winUb_, aGm[static_cast<uint64_t>(colStart + j) * m_], cpA, noPadA);
            SyncHard<HardEvent::MTE2_V>(ev_.mte2V2);
            Mul(workUb_, winUb_, xShift_[0U], static_cast<int32_t>(m_));
            PipeBarrier<PIPE_V>();
            for (uint32_t off = VEC_F32_ELEMS; off < m_; off += VEC_F32_ELEMS) {
                const uint32_t chunk = (m_ - off < VEC_F32_ELEMS) ? (m_ - off) : VEC_F32_ELEMS;
                Add(workUb_[0U], workUb_[0U], workUb_[off], static_cast<int32_t>(chunk));
                PipeBarrier<PIPE_V>();
            }
            WholeReduceSum(
                sumsUb_[kTmpSumsOff], workUb_[0U], static_cast<int32_t>(VEC_F32_ELEMS), 1, 1, 1,
                static_cast<int32_t>(VEC_REPEAT_BLK_STRIDE));
            SyncHard<HardEvent::V_S>(ev_.vS);
            dotsOut_.SetValue(j, sumsUb_[kTmpSumsOff].GetValue(0U));
            SyncHard<HardEvent::S_V>(ev_.sV);
            SyncHard<HardEvent::V_MTE2>(ev_.vMte22);
        }
    }

    GEMV_INLINE void CheckNonFiniteDots(
        GlobalTensor<float> aGm, GlobalTensor<float> yGm, uint32_t outBufStart, uint32_t flushCnt)
    {
        // Async non-finite dot guard to prevent cross-column NaN/Inf bleed.
        LocalTensor<float> sumOut = workUb_[VEC_F32_ELEMS];
        if (flushCnt <= VEC_F32_ELEMS) {
            WholeReduceSum(
                sumOut, dotsOut_, static_cast<int32_t>(flushCnt), 1, 1, 1, static_cast<int32_t>(VEC_REPEAT_BLK_STRIDE));
        } else {
            Adds(workUb_, dotsOut_[0U], 0.0F, static_cast<int32_t>(VEC_F32_ELEMS));
            PipeBarrier<PIPE_V>();
            for (uint32_t off = VEC_F32_ELEMS; off < flushCnt; off += VEC_F32_ELEMS) {
                const uint32_t chunk = (flushCnt - off < VEC_F32_ELEMS) ? (flushCnt - off) : VEC_F32_ELEMS;
                Add(workUb_, workUb_, dotsOut_[off], static_cast<int32_t>(chunk));
                PipeBarrier<PIPE_V>();
            }
            WholeReduceSum(
                sumOut, workUb_, static_cast<int32_t>(VEC_F32_ELEMS), 1, 1, 1,
                static_cast<int32_t>(VEC_REPEAT_BLK_STRIDE));
        }
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_S>(ev_.vS);
        if (!betaZero_) {
            LoadVecFast<float>(
                yGm, geom_.startOffY, geom_.incy64, outBufStart, flushCnt, yUb_, winUb_, offUb_, ev_.mte2V2,
                ev_.vMte22);
        }
        WaitFlag<HardEvent::V_S>(ev_.vS);
        const uint32_t bits = sumOut.ReinterpretCast<uint32_t>().GetValue(0U);
        SyncHard<HardEvent::S_V>(ev_.sV);
        if (__builtin_expect((bits & F32_EXP_MASK) == F32_EXP_MASK, 0)) {
            if (!betaZero_) {
                SyncHard<HardEvent::V_MTE2>(ev_.vMte22);
            }
            RecomputeExactF32(aGm, outBufStart, flushCnt);
        }
    }

    GEMV_INLINE void StoreDeferred2DY(GlobalTensor<float> yGm, uint32_t outBufStart, uint32_t flushCnt)
    {
        if (mte3Pending_) {
            WaitFlag<HardEvent::MTE3_V>(ev_.mte3V0);
            mte3Pending_ = false;
        }
        LocalTensor<float> expSrc = dotsOut_;
        if (geom_.incy64 < 0LL) {
            expSrc = winUb_[NEG_LARGE_STRIDE_CHUNK * BLK_F32_ELEMS];
            ReverseCopyToUb<float>(expSrc, dotsOut_, offUb_, flushCnt);
        }
        VecExpandTo32BBlocks<float>(winUb_, expSrc, flushCnt);
        SyncHard<HardEvent::V_MTE3>(ev_.vMte30);
        const int64_t basePhys = CalcStridedBasePhys(geom_.startOffY, geom_.incy64, outBufStart, flushCnt);
        DataCopyExtParams cp{
            static_cast<uint16_t>(flushCnt), static_cast<uint32_t>(sizeof(float)), 0U,
            static_cast<uint32_t>(gapYBytes_), 0U};
        DataCopyPad(yGm[static_cast<uint64_t>(basePhys)], winUb_, cp);
        SetFlag<HardEvent::MTE3_V>(ev_.mte3V0);
        mte3Pending_ = true;
    }

    GEMV_INLINE void GuardAndFlush(
        GlobalTensor<float> aGm, GlobalTensor<float> yGm, uint32_t outBufStart, uint32_t flushCnt)
    {
        CheckNonFiniteDots(aGm, yGm, outBufStart, flushCnt);
        if (tiling_.alpha != 1.0F) {
            Muls(dotsOut_, dotsOut_, tiling_.alpha, static_cast<int32_t>(flushCnt));
            PipeBarrier<PIPE_V>();
        }
        if (!betaZero_) {
            Axpy(dotsOut_, yUb_, tiling_.beta, static_cast<int32_t>(flushCnt));
            PipeBarrier<PIPE_V>();
            SyncHard<HardEvent::V_MTE2>(ev_.vMte22);
        }
        if (canDefer2DY_ && flushCnt <= NEG_LARGE_STRIDE_CHUNK) {
            StoreDeferred2DY(yGm, outBufStart, flushCnt);
            return;
        }
        if (mte3Pending_) {
            WaitFlag<HardEvent::MTE3_V>(ev_.mte3V0);
            mte3Pending_ = false;
        }
        StoreVecFast<float>(
            yGm, geom_.startOffY, geom_.incy64, outBufStart, flushCnt, dotsOut_, winUb_, offUb_, storeOffUb_,
            ev_.mte2V2, ev_.vMte22, ev_.vMte30, ev_.mte3V0);
    }

    GEMV_INLINE bool PrepareTile(
        uint64_t tid, GlobalTensor<float>& aGm, GlobalTensor<float>& xGm, GlobalTensor<float>& yGm, uint32_t& colBegin,
        uint32_t& colEnd)
    {
        uint32_t b = 0U;
        if (batchContigMode_) {
            b = static_cast<uint32_t>(tid);
            colBegin = 0U;
            colEnd = tiling_.n;
        } else {
            b = static_cast<uint32_t>(SafeDivU64(tid, tiling_.tilesPerBatch));
            const uint32_t localTid = static_cast<uint32_t>(tid - static_cast<uint64_t>(b) * tiling_.tilesPerBatch);
            const uint32_t permTile =
                (tiling_.tilesPerBatch == TILE_PERM_SPECIAL_TPB && tiling_.batchCount == TILE_PERM_SPECIAL_BATCH) ?
                    SafeModU32(localTid + TILE_PERM_SPECIAL_SHIFT, TILE_PERM_SPECIAL_TPB) :
                    SafeModU32(localTid + b * TILE_PERM_PRIME_STEP, tiling_.tilesPerBatch);
            ComputeGroupTileBounds(tiling_.n, BLK_F32_ELEMS, tiling_.tilesPerBatch, permTile, colBegin, colEnd);
        }
        if (colBegin >= colEnd) {
            return false;
        }
        const bool batchChanged = ptrCache_.FetchBatchPtrs(
            b, bEnd_, batchContigMode_, aArrayGm_, xArrayGm_, yArrayGm_, ptrUb_, ev_.mte2S, ev_.sMte2);
        aGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(ptrCache_.aPtr), geom_.spanA);
        xGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(ptrCache_.xPtr + xL2Off_), geom_.spanX);
        yGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(ptrCache_.yPtr), geom_.spanY);
        if (batchChanged) {
            BuildXShiftBank(xGm);
        }
        return true;
    }

    GEMV_INLINE void PrefetchSlot(
        GlobalTensor<float> aGm, uint32_t colBegin, uint32_t cOff, uint32_t totalC, uint32_t nextSlot,
        uint32_t& headShift, bool& tailZero, uint32_t& validElems)
    {
        const uint32_t nextOff = cOff + kColTile;
        if (nextOff >= totalC) {
            return;
        }
        const uint32_t nextCols = (totalC - nextOff < kColTile) ? (totalC - nextOff) : kColTile;
        if (cOff >= kColTile) {
            WaitFlag<HardEvent::V_MTE2>((nextSlot == 0U) ? ev_.vMte20 : ev_.vMte21);
        }
        LoadFlatATile(aGm, nextSlot, colBegin + nextOff, nextCols, headShift, tailZero, validElems);
        SetFlag<HardEvent::MTE2_V>((nextSlot == 0U) ? ev_.mte2V0 : ev_.mte2V1);
    }

    GEMV_INLINE void AccumulateSlotCols(
        LocalTensor<float> aCur, uint32_t hs, uint32_t cCnt, uint32_t validElems, uint32_t pendingSums,
        LocalTensor<float> tmpSums)
    {
        const uint32_t zEnd = AlignUpU32(validElems + VEC_F32_ELEMS, VEC_F32_ELEMS);
        ZeroTailFloats(aCur, validElems, (zEnd <= kSlotElems) ? zEnd : kSlotElems);
        for (uint32_t c = 0U; c < cCnt; ++c) {
            const uint32_t pos = hs + c * m_;
            Mul(workUb_, aCur[pos & ~BLK_F32_MASK], xShift_[(pos & BLK_F32_MASK) * shiftStride_],
                static_cast<int32_t>(shiftStride_));
            PipeBarrier<PIPE_V>();
            BlockReduceSumContig(tmpSums, workUb_, shiftStride_);
            BlockReduceSumContig(sumsUb_[(pendingSums + c) * kSumColStride], tmpSums, shiftStride_ / BLK_F32_ELEMS);
        }
    }

    GEMV_INLINE void ReduceAndMaybeFlush(
        GlobalTensor<float> aGm, GlobalTensor<float> yGm, uint32_t blkCnt, bool isLast, uint32_t& pendingSums,
        uint32_t& outBufStart, uint32_t& outBufCount)
    {
        if (pendingSums == kPendingFlushBatch || isLast) {
            WholeReduceSum(
                dotsOut_[outBufCount], sumsUb_, static_cast<int32_t>(blkCnt), static_cast<int32_t>(pendingSums), 1, 1,
                static_cast<int32_t>(kSumColStride / BLK_F32_ELEMS));
            PipeBarrier<PIPE_V>();
            outBufCount += pendingSums;
            pendingSums = 0U;
        }
        if (isLast || outBufCount >= T_FLUSH_THRESH) {
            GuardAndFlush(aGm, yGm, outBufStart, outBufCount);
            outBufStart += outBufCount;
            outBufCount = 0U;
        }
    }

    GEMV_INLINE void RunTile(uint64_t tid)
    {
        GlobalTensor<float> aGm;
        GlobalTensor<float> xGm;
        GlobalTensor<float> yGm;
        uint32_t colBegin = 0U;
        uint32_t colEnd = 0U;
        if (!PrepareTile(tid, aGm, xGm, yGm, colBegin, colEnd)) {
            return;
        }
        const uint32_t totalC = colEnd - colBegin;
        uint32_t headShift[PING_PONG_SLOTS] = {0U, 0U};
        bool tailZero[PING_PONG_SLOTS] = {false, false};
        uint32_t validElems[PING_PONG_SLOTS] = {0U, 0U};
        const uint32_t firstCols = (totalC < kColTile) ? totalC : kColTile;
        LoadFlatATile(aGm, 0U, colBegin, firstCols, headShift[0], tailZero[0], validElems[0]);
        SetFlag<HardEvent::MTE2_V>(ev_.mte2V0);

        uint32_t slot = 0U;
        uint32_t outBufStart = colBegin;
        uint32_t outBufCount = 0U;
        uint32_t pendingSums = 0U;
        const uint32_t blkCnt = shiftStride_ / VEC_F32_ELEMS;
        LocalTensor<float> tmpSums = sumsUb_[kTmpSumsOff];
        for (uint32_t cOff = 0U; cOff < totalC; cOff += kColTile) {
            const uint32_t cCnt = (totalC - cOff < kColTile) ? (totalC - cOff) : kColTile;
            const uint32_t nextOff = cOff + kColTile;
            const uint32_t nextSlot = 1U - slot;
            PrefetchSlot(
                aGm, colBegin, cOff, totalC, nextSlot, headShift[nextSlot], tailZero[nextSlot], validElems[nextSlot]);
            WaitFlag<HardEvent::MTE2_V>((slot == 0U) ? ev_.mte2V0 : ev_.mte2V1);
            AccumulateSlotCols(aIn_[slot * kSlotElems], headShift[slot], cCnt, validElems[slot], pendingSums, tmpSums);
            if (nextOff + kColTile < totalC) {
                SetFlag<HardEvent::V_MTE2>((slot == 0U) ? ev_.vMte20 : ev_.vMte21);
            }
            pendingSums += cCnt;
            ReduceAndMaybeFlush(aGm, yGm, blkCnt, nextOff >= totalC, pendingSums, outBufStart, outBufCount);
            slot = nextSlot;
        }
        SyncHard<HardEvent::V_MTE2>(ev_.vMte22);
    }

    GemvBatchedTilingData tiling_{};
    GemvBatchGeometry geom_{};
    GemvCoreEvents ev_{};
    GemvPtrCache ptrCache_{};
    GlobalTensor<uint64_t> aArrayGm_;
    GlobalTensor<uint64_t> xArrayGm_;
    GlobalTensor<uint64_t> yArrayGm_;
    TBuf<TPosition::VECCALC> bAIn_;
    TBuf<TPosition::VECCALC> bXShift_;
    TBuf<TPosition::VECCALC> bXPad_;
    TBuf<TPosition::VECCALC> bWork_;
    TBuf<TPosition::VECCALC> bSums_;
    TBuf<TPosition::VECCALC> bDotsOut_;
    TBuf<TPosition::VECCALC> bY_;
    TBuf<TPosition::VECCALC> bWin_;
    TBuf<TPosition::VECCALC> bOff_;
    TBuf<TPosition::VECCALC> bStoreOff_;
    TBuf<TPosition::VECCALC> bPtr_;
    LocalTensor<float> aIn_;
    LocalTensor<float> xShift_;
    LocalTensor<float> xPad_;
    LocalTensor<float> workUb_;
    LocalTensor<float> sumsUb_;
    LocalTensor<float> dotsOut_;
    LocalTensor<float> yUb_;
    LocalTensor<float> winUb_;
    LocalTensor<uint32_t> offUb_;
    LocalTensor<uint32_t> storeOffUb_;
    LocalTensor<uint64_t> ptrUb_;
    uint32_t blockIdx_ = 0U;
    uint32_t bBegin_ = 0U;
    uint32_t bEnd_ = 0U;
    uint32_t m_ = 0U;
    uint32_t shiftStride_ = kMaxShiftStride;
    uint64_t gapYBytes_ = 0ULL;
    uint64_t xL2Off_ = 0ULL;
    bool betaZero_ = false;
    bool batchContigMode_ = false;
    bool canDefer2DY_ = false;
    bool mte3Pending_ = false;
};

} // namespace

DEFINE_GEMV_BATCHED_5_KERNELS(gemv_batched_t, GemvBatchedTKernel)
DEFINE_GEMV_BATCHED_5_KERNELS(gemv_batched_t_bigm, GemvBatchedTBigMKernel)
DEFINE_GEMV_BATCHED_5_KERNELS(gemv_batched_t_bigm_pin, GemvBatchedTBigMPinKernel)
DEFINE_GEMV_BATCHED_5_KERNELS(gemv_batched_t_largem, GemvBatchedTLargeMKernel)

extern "C" __global__ __aicore__ void gemv_batched_t_bigm_flat_s_kernel(
    GM_ADDR aArray, GM_ADDR xArray, GM_ADDR yArray, GemvBatchedTilingData tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    AscendC::TPipe pipe;
    GemvBatchedTBigMFlatF32Kernel op;
    op.Process(aArray, xArray, yArray, tiling, &pipe);
}

aclError gemv_batched_t_bigm_flat_s_kernel_do(
    uint8_t* aArray, uint8_t* xArray, uint8_t* yArray, const GemvBatchedTilingData& tiling, uint32_t numBlocks,
    void* stream)
{
    gemv_batched_t_bigm_flat_s_kernel<<<numBlocks, nullptr, stream>>>(aArray, xArray, yArray, tiling);
    return ACL_SUCCESS;
}
