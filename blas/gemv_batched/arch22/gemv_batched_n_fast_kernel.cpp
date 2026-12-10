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
 * \file gemv_batched_n_fast_kernel.cpp
 * \brief Trans=N fast-path Ascend C kernels (NFull, N1, NSmallM, NFlat) for arch22 aclblasGemvBatched.
 */

#include "gemv_batched_kernel_common.h"

using namespace AscendC;
using namespace gemv_batched_arch22;

namespace {

GEMV_INLINE uint64_t SafeDivU64(uint64_t num, uint64_t den) { return (den == 0ULL) ? 0ULL : (num / den); }

GEMV_INLINE uint64_t SafeModU64(uint64_t num, uint64_t den) { return (den == 0ULL) ? 0ULL : (num % den); }

GEMV_INLINE bool CheckCoreValid(const GemvBatchedTilingData& tiling, uint32_t& blockIdx, bool requireN)
{
    blockIdx = static_cast<uint32_t>(GetBlockIdx());
    if (tiling.usedCoreNum == 0U || blockIdx >= tiling.usedCoreNum || tiling.batchCount == 0U || tiling.m == 0U) {
        return false;
    }
    return !requireN || (tiling.n != 0U);
}

GEMV_INLINE void ComputeBatchRange(
    uint32_t blockIdx, uint32_t batchCount, uint32_t usedCoreNum, uint32_t& bBegin, uint32_t& bEnd)
{
    const uint64_t coreNum = static_cast<uint64_t>(usedCoreNum);
    bBegin = static_cast<uint32_t>(SafeDivU64(static_cast<uint64_t>(blockIdx) * batchCount, coreNum));
    bEnd = static_cast<uint32_t>(SafeDivU64(static_cast<uint64_t>(blockIdx + 1U) * batchCount, coreNum));
}

GEMV_INLINE uint32_t ComputeMaxTileRows(uint32_t m, uint32_t rowAlign, uint32_t tilesPerBatch)
{
    if (tilesPerBatch == 0U || rowAlign == 0U) {
        return m;
    }
    const uint32_t mGroups = SafeDivU32(m + rowAlign - 1U, rowAlign);
    const uint32_t maxTileGroups = SafeDivU32(mGroups + tilesPerBatch - 1U, tilesPerBatch);
    const uint32_t rawRows = maxTileGroups * rowAlign;
    return (rawRows < m) ? rawRows : m;
}

GEMV_INLINE void ComputeRowAlignedTileBounds(
    uint32_t m, uint32_t rowAlign, uint32_t tilesPerBatch, uint32_t tileIdx, uint32_t& rowBegin, uint32_t& rowEnd)
{
    if (tilesPerBatch == 0U || rowAlign == 0U) {
        rowBegin = 0U;
        rowEnd = m;
        return;
    }
    const uint32_t mGroups = SafeDivU32(m + rowAlign - 1U, rowAlign);
    const uint32_t gStart = static_cast<uint32_t>(SafeDivU64(static_cast<uint64_t>(tileIdx) * mGroups, tilesPerBatch));
    const uint32_t gEnd =
        static_cast<uint32_t>(SafeDivU64(static_cast<uint64_t>(tileIdx + 1U) * mGroups, tilesPerBatch));
    rowBegin = gStart * rowAlign;
    const uint32_t rawEnd = gEnd * rowAlign;
    rowEnd = (rawEnd < m) ? rawEnd : m;
}

GEMV_INLINE void TreeReduceCols(LocalTensor<float> baseUb, uint32_t activeInit, uint32_t strideElems)
{
    uint32_t active = activeInit;
    while (active > 1U) {
        const uint32_t half = (active + 1U) >> 1U;
        const uint32_t fold = active - half;
        Add(baseUb[0U], baseUb[0U], baseUb[half * strideElems], static_cast<int32_t>(fold * strideElems));
        PipeBarrier<PIPE_V>();
        active = half;
    }
}

template <typename TIn, typename TOut>
struct GemvNFastIo {
    GemvBatchedTilingData tiling;
    GemvBatchGeometry geom;
    GemvCoreEvents ev;
    GemvPtrCache ptrCache;

    GlobalTensor<uint64_t> aArrayGm;
    GlobalTensor<uint64_t> xArrayGm;
    GlobalTensor<uint64_t> yArrayGm;

    LocalTensor<TIn> aInAll;
    LocalTensor<float> a32Ub;
    LocalTensor<float> accUb;
    LocalTensor<TIn> xInUb;
    LocalTensor<float> x32Ub;
    LocalTensor<TOut> yUb;
    LocalTensor<float> y32Ub;
    LocalTensor<TIn> winIn;
    LocalTensor<TOut> winOut;
    LocalTensor<uint32_t> offUb;
    LocalTensor<uint32_t> storeOffUb;
    LocalTensor<uint64_t> ptrUb;

    GEMV_INLINE void InitBase(
        GM_ADDR aArray, GM_ADDR xArray, GM_ADDR yArray, const GemvBatchedTilingData& tilingIn, TPipe* pipe)
    {
        tiling = tilingIn;
        geom.Init(tiling, true);
        aArrayGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(aArray), tiling.batchCount);
        xArrayGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(xArray), tiling.batchCount);
        yArrayGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(yArray), tiling.batchCount);
        ev.InitBasic(pipe);
    }

    GEMV_INLINE void InitAux(
        TPipe* pipe, TBuf<TPosition::VECCALC>& bWin, TBuf<TPosition::VECCALC>& bOff,
        TBuf<TPosition::VECCALC>& bStoreOff, TBuf<TPosition::VECCALC>& bPtr)
    {
        InitAuxIoBufs<TIn, TOut>(pipe, bWin, bOff, bStoreOff, bPtr, winIn, winOut, offUb, storeOffUb, ptrUb);
    }

    GEMV_INLINE void InitAX(
        TPipe* pipe, TBuf<TPosition::VECCALC>& bAIn, TBuf<TPosition::VECCALC>& bA32, TBuf<TPosition::VECCALC>& bAcc,
        TBuf<TPosition::VECCALC>& bXIn, TBuf<TPosition::VECCALC>& bX32, uint32_t aInBytes, uint32_t a32Elems,
        uint32_t xElems, uint32_t accElems)
    {
        pipe->InitBuffer(bAIn, aInBytes);
        pipe->InitBuffer(bAcc, accElems * sizeof(float));
        pipe->InitBuffer(bXIn, xElems * sizeof(TIn));
        aInAll = bAIn.Get<TIn>();
        accUb = bAcc.Get<float>();
        xInUb = bXIn.Get<TIn>();
        if constexpr (!std::is_same<TIn, float>::value) {
            pipe->InitBuffer(bA32, a32Elems * sizeof(float));
            pipe->InitBuffer(bX32, xElems * sizeof(float));
            a32Ub = bA32.Get<float>();
            x32Ub = bX32.Get<float>();
        } else {
            x32Ub = xInUb.template ReinterpretCast<float>();
        }
    }

    GEMV_INLINE void InitY(
        TPipe* pipe, TBuf<TPosition::VECCALC>& bY, TBuf<TPosition::VECCALC>& bY32, uint32_t yBytes, uint32_t y32Bytes)
    {
        pipe->InitBuffer(bY, yBytes);
        yUb = bY.Get<TOut>();
        if constexpr (!std::is_same<TOut, float>::value) {
            if (y32Bytes > 0U) {
                pipe->InitBuffer(bY32, y32Bytes);
                y32Ub = bY32.Get<float>();
            }
        } else {
            y32Ub = accUb;
        }
    }

    GEMV_INLINE bool FetchBatchGms(
        uint32_t b, uint32_t bEnd, bool batchContig, uint64_t aL2Off, uint64_t aSpan, uint64_t xSpan,
        GlobalTensor<TIn>& aGm, GlobalTensor<TIn>& xGm, GlobalTensor<TOut>& yGm)
    {
        const bool changed =
            ptrCache.FetchBatchPtrs(b, bEnd, batchContig, aArrayGm, xArrayGm, yArrayGm, ptrUb, ev.mte2S, ev.sMte2);
        aGm.SetGlobalBuffer(reinterpret_cast<__gm__ TIn*>(ptrCache.aPtr + aL2Off), aSpan);
        xGm.SetGlobalBuffer(reinterpret_cast<__gm__ TIn*>(ptrCache.xPtr), xSpan);
        yGm.SetGlobalBuffer(reinterpret_cast<__gm__ TOut*>(ptrCache.yPtr), geom.spanY);
        return changed;
    }

    GEMV_INLINE LocalTensor<TOut> ScaleAddBetaChunkedAndCast(
        GlobalTensor<TOut> yGm, uint32_t rowBegin, uint32_t tileRows, bool betaZero, event_t evtMte2V, event_t evtVMte2)
    {
        if (tiling.alpha != 1.0F) {
            Muls(accUb, accUb, tiling.alpha, static_cast<int32_t>(tileRows));
            PipeBarrier<PIPE_V>();
        }
        if (!betaZero) {
            for (uint32_t yOff = 0U; yOff < tileRows; yOff += N_Y_CHUNK) {
                const uint32_t yCnt = (tileRows - yOff < N_Y_CHUNK) ? (tileRows - yOff) : N_Y_CHUNK;
                LoadVecFast<TOut>(
                    yGm, geom.startOffY, geom.incy64, rowBegin + yOff, yCnt, yUb, winOut, offUb, evtMte2V, evtVMte2);
                if constexpr (std::is_same<TOut, float>::value) {
                    Axpy(accUb[yOff], yUb.template ReinterpretCast<float>(), tiling.beta, static_cast<int32_t>(yCnt));
                } else {
                    CastToF32<TOut>(y32Ub, yUb, yCnt);
                    Axpy(accUb[yOff], y32Ub, tiling.beta, static_cast<int32_t>(yCnt));
                }
                PipeBarrier<PIPE_V>();
                SyncHard<HardEvent::V_MTE2>(evtVMte2);
            }
        }
        if constexpr (std::is_same<TOut, float>::value) {
            return accUb.template ReinterpretCast<TOut>();
        } else {
            CastFromF32<TOut>(yUb, accUb, tileRows);
            return yUb;
        }
    }
};

#define INIT_N_FAST_TBUFS(ioRef, pipePtr, aInB, a32E, xE, accE, yB, y32B)                  \
    TBuf<TPosition::VECCALC> bAIn;                                                         \
    TBuf<TPosition::VECCALC> bA32;                                                         \
    TBuf<TPosition::VECCALC> bAcc;                                                         \
    TBuf<TPosition::VECCALC> bXIn;                                                         \
    TBuf<TPosition::VECCALC> bX32;                                                         \
    TBuf<TPosition::VECCALC> bY;                                                           \
    TBuf<TPosition::VECCALC> bY32;                                                         \
    TBuf<TPosition::VECCALC> bWin;                                                         \
    TBuf<TPosition::VECCALC> bOff;                                                         \
    TBuf<TPosition::VECCALC> bStoreOff;                                                    \
    TBuf<TPosition::VECCALC> bPtr;                                                         \
    (ioRef).InitAux((pipePtr), bWin, bOff, bStoreOff, bPtr);                               \
    (ioRef).InitAX((pipePtr), bAIn, bA32, bAcc, bXIn, bX32, (aInB), (a32E), (xE), (accE)); \
    (ioRef).InitY((pipePtr), bY, bY32, (yB), (y32B))

// ============================================================================
// Trans=N Full-Row-Tile Kernel (m <= 4096 per tile, column-tiled ping-pong)
// ============================================================================
template <typename TIn, typename TOut>
class GemvBatchedNFullKernel {
public:
    GEMV_INLINE void Process(
        GM_ADDR aArray, GM_ADDR xArray, GM_ADDR yArray, const GemvBatchedTilingData& tiling, TPipe* pipe)
    {
        uint32_t blockIdx = 0U;
        if (!CheckCoreValid(tiling, blockIdx, true) || tiling.tilesPerBatch == 0U) {
            return;
        }
        const uint32_t yBytes = std::is_same<TOut, float>::value ?
                                    static_cast<uint32_t>(N_Y_CHUNK * sizeof(float)) :
                                    static_cast<uint32_t>(N_FULL_MAX_ROWS * sizeof(TOut));
        INIT_N_FAST_TBUFS(
            io_, pipe, A_IN_BYTES, SLOT_ELEMS, N_X_TILE, N_FULL_MAX_ROWS, yBytes,
            static_cast<uint32_t>(N_Y_CHUNK * sizeof(float)));
        TBuf<TPosition::VECCALC> bufBrcb;
        InitState(blockIdx, aArray, xArray, yArray, tiling, pipe, bufBrcb);
        for (uint64_t tid = loopStart_; tid < loopEnd_; tid += loopStep_) {
            ProcessSingleTile(tid, (tid + loopStep_ < loopEnd_));
        }
    }

private:
    static constexpr uint32_t A_ELEMS = AlignElems<TIn>();
    static constexpr uint32_t OUT_ALIGN = AlignElems<TOut>();
    static constexpr uint32_t ROW_ALIGN = (A_ELEMS > OUT_ALIGN) ? A_ELEMS : OUT_ALIGN;
    static constexpr uint32_t SLOT_ELEMS = std::is_same<TIn, float>::value ? N_SLOT_ELEMS_F32 : N_SLOT_ELEMS_F16;
    static constexpr uint32_t A_IN_BYTES = PING_PONG_SLOTS * SLOT_ELEMS * static_cast<uint32_t>(sizeof(TIn));
    static constexpr uint32_t BRCB_COL_SLOTS = 72U;
    static constexpr uint32_t FULL_MAX_COL_TILE = 64U;

    GemvNFastIo<TIn, TOut> io_;
    LocalTensor<float> brcbUb_;

    bool betaZero_ = false;
    bool batchContigMode_ = false;
    bool batchMajorSplit_ = false;
    bool hoistX_ = false;
    uint32_t bBegin_ = 0U;
    uint32_t bEnd_ = 0U;
    uint64_t loopStart_ = 0ULL;
    uint64_t loopEnd_ = 0ULL;
    uint64_t loopStep_ = 1ULL;
    uint64_t aL2Off_ = 0ULL;

    GEMV_INLINE void InitState(
        uint32_t blockIdx, GM_ADDR aArray, GM_ADDR xArray, GM_ADDR yArray, const GemvBatchedTilingData& tiling,
        TPipe* pipe, TBuf<TPosition::VECCALC>& bufBrcb)
    {
        betaZero_ = (tiling.flags & GEMV_BATCHED_FLAG_BETA_ZERO) != 0U;
        batchContigMode_ = (tiling.tilesPerBatch == 1U);
        batchMajorSplit_ = (!batchContigMode_ && tiling.batchCount >= tiling.usedCoreNum);
        hoistX_ = (tiling.n <= N_X_TILE);

        io_.InitBase(aArray, xArray, yArray, tiling, pipe);
        io_.ev.InitPingPongExtra(pipe);
        io_.ev.InitStreamMte3(pipe);
        io_.ev.InitMte3Mte2(pipe);
        pipe->InitBuffer(bufBrcb, BRCB_COL_SLOTS * BLK_F32_ELEMS * sizeof(float));
        brcbUb_ = bufBrcb.Get<float>();

        const uint32_t maxTileRows = ComputeMaxTileRows(tiling.m, ROW_ALIGN, tiling.tilesPerBatch);
        InitStoreMergeOffsets<TOut>(io_.storeOffUb, io_.geom.incy64, maxTileRows, io_.ev.vS, io_.ev.sV);

        if (batchContigMode_) {
            ComputeBatchRange(blockIdx, tiling.batchCount, tiling.usedCoreNum, bBegin_, bEnd_);
        }
        const uint64_t totalTiles = static_cast<uint64_t>(tiling.batchCount) * tiling.tilesPerBatch;
        loopStart_ = batchContigMode_ ? static_cast<uint64_t>(bBegin_) : static_cast<uint64_t>(blockIdx);
        loopEnd_ = batchContigMode_ ? static_cast<uint64_t>(bEnd_) : totalTiles;
        loopStep_ = batchContigMode_ ? 1ULL : static_cast<uint64_t>(tiling.usedCoreNum);

        const uint64_t totalABytes =
            io_.geom.spanA * static_cast<uint64_t>(sizeof(TIn)) * static_cast<uint64_t>(tiling.batchCount);
        const uint64_t totalYBytes =
            io_.geom.spanY * static_cast<uint64_t>(sizeof(TOut)) * static_cast<uint64_t>(tiling.batchCount);
        aL2Off_ = GetL2BypassOffset(
            io_.geom.absIncy > SMALL_STRIDE_MAX_U64 && totalABytes > L2_BYPASS_MIN_A_BYTES &&
            totalYBytes >= L2_BYPASS_MIN_Y_BYTES);
    }

    GEMV_INLINE void DecodeTileId(uint64_t tid, uint32_t& b, uint32_t& t) const
    {
        if (batchContigMode_) {
            b = static_cast<uint32_t>(tid);
            t = 0U;
            return;
        }
        if (batchMajorSplit_) {
            b = static_cast<uint32_t>(SafeModU64(tid, io_.tiling.batchCount));
            t = static_cast<uint32_t>(SafeDivU64(tid, io_.tiling.batchCount));
            return;
        }
        b = static_cast<uint32_t>(SafeDivU64(tid, io_.tiling.tilesPerBatch));
        t = static_cast<uint32_t>(SafeModU64(tid, io_.tiling.tilesPerBatch));
    }

    GEMV_INLINE void ComputeTileParams(
        uint32_t tileRows, uint32_t& rowsAligned, uint32_t& colTile, uint32_t& mulRows) const
    {
        const uint32_t rowsAlignedBase = AlignUpU32(tileRows, A_ELEMS);
        const uint32_t rowsAligned64 = AlignUpU32(tileRows, VEC_F32_ELEMS);
        const bool padTo64 = ((tileRows & VEC_F32_MASK) != 0U) && (rowsAligned64 <= N_FULL_MAX_ROWS) &&
                             (SafeDivU32(SLOT_ELEMS, rowsAligned64) >= BLK_F32_ELEMS);
        rowsAligned = padTo64 ? rowsAligned64 : rowsAlignedBase;
        const uint32_t rawColCap = SafeDivU32(SLOT_ELEMS, rowsAligned);
        colTile = (rawColCap > 0U) ? ((rawColCap < FULL_MAX_COL_TILE) ? rawColCap : FULL_MAX_COL_TILE) : 1U;
        mulRows = padTo64 ? rowsAligned64 : tileRows;
    }

    GEMV_INLINE void ScaleAndAccumulateCols(
        LocalTensor<float> aCur, uint32_t xOffInBlk, uint32_t cCnt, uint32_t tileRows, uint32_t rowsAligned,
        uint32_t mulRows)
    {
        const uint32_t full64 = mulRows / VEC_F32_ELEMS;
        const uint32_t rem64 = mulRows & VEC_F32_MASK;
        const BinaryRepeatParams mulRowP(
            1U, 1U, 0U, static_cast<uint8_t>(VEC_REPEAT_BLK_STRIDE), static_cast<uint8_t>(VEC_REPEAT_BLK_STRIDE), 0U);
        for (uint32_t c = 0U; c < cCnt; ++c) {
            LocalTensor<float> colPtr = aCur[c * rowsAligned];
            LocalTensor<float> xBrcb = brcbUb_[(xOffInBlk + c) * BLK_F32_ELEMS];
            if (full64 > 0U) {
                Mul(colPtr, colPtr, xBrcb, static_cast<uint64_t>(VEC_F32_ELEMS), static_cast<uint8_t>(full64), mulRowP);
            }
            if (rem64 > 0U) {
                Mul(colPtr[full64 * VEC_F32_ELEMS], colPtr[full64 * VEC_F32_ELEMS], xBrcb, static_cast<uint64_t>(rem64),
                    1U, mulRowP);
            }
        }
        PipeBarrier<PIPE_V>();
        TreeReduceCols(aCur, cCnt, rowsAligned);
        Add(io_.accUb, io_.accUb, aCur[0U], static_cast<int32_t>(tileRows));
        PipeBarrier<PIPE_V>();
    }

    GEMV_INLINE void ProcessColTile(
        GlobalTensor<TIn> aGm, uint32_t xStart, uint32_t xCnt, uint32_t cOff, uint32_t rowBegin, uint32_t tileRows,
        uint32_t rowsAligned, uint32_t colTile, uint32_t mulRows, uint32_t& slot)
    {
        const uint32_t cCnt = (xCnt - cOff < colTile) ? (xCnt - cOff) : colTile;
        const uint32_t nextOff = cOff + colTile;
        const uint32_t nextSlot = 1U - slot;
        const event_t curMte2V = (slot == 0U) ? io_.ev.mte2V0 : io_.ev.mte2V1;
        const event_t curVMte2 = (slot == 0U) ? io_.ev.vMte20 : io_.ev.vMte21;
        if (nextOff < xCnt) {
            const uint32_t nextCols = (xCnt - nextOff < colTile) ? (xCnt - nextOff) : colTile;
            if (cOff >= colTile) {
                WaitFlag<HardEvent::V_MTE2>((nextSlot == 0U) ? io_.ev.vMte20 : io_.ev.vMte21);
            }
            CopyMatrixTile2D<TIn>(
                io_.aInAll[nextSlot * SLOT_ELEMS], aGm,
                static_cast<uint64_t>(xStart + nextOff) * io_.geom.uLda + rowBegin, tileRows, nextCols, io_.geom.uLda,
                rowsAligned);
            SetFlag<HardEvent::MTE2_V>((nextSlot == 0U) ? io_.ev.mte2V0 : io_.ev.mte2V1);
        }

        const uint32_t xBlk = cOff & ~BLK_F32_MASK;
        const uint32_t xOffInBlk = cOff & BLK_F32_MASK;
        Brcb(
            brcbUb_, io_.x32Ub[xBlk], static_cast<uint8_t>((xOffInBlk + cCnt + BLK_F32_MASK) / BLK_F32_ELEMS),
            BrcbRepeatParams(1U, static_cast<uint16_t>(VEC_REPEAT_BLK_STRIDE)));
        PipeBarrier<PIPE_V>();

        WaitFlag<HardEvent::MTE2_V>(curMte2V);
        LocalTensor<TIn> aSlotIn = io_.aInAll[slot * SLOT_ELEMS];
        LocalTensor<float> aCur =
            std::is_same<TIn, float>::value ? aSlotIn.template ReinterpretCast<float>() : io_.a32Ub;
        if constexpr (!std::is_same<TIn, float>::value) {
            Cast(aCur, aSlotIn, RoundMode::CAST_NONE, cCnt * rowsAligned);
            PipeBarrier<PIPE_V>();
            if (nextOff + colTile < xCnt) {
                SetFlag<HardEvent::V_MTE2>(curVMte2);
            }
        }
        ScaleAndAccumulateCols(aCur, xOffInBlk, cCnt, tileRows, rowsAligned, mulRows);
        if constexpr (std::is_same<TIn, float>::value) {
            if (nextOff + colTile < xCnt) {
                SetFlag<HardEvent::V_MTE2>(curVMte2);
            }
        }
        slot = nextSlot;
    }

    GEMV_INLINE void ProcessXTile(
        GlobalTensor<TIn> aGm, GlobalTensor<TIn> xGm, uint32_t xStart, uint32_t rowBegin, uint32_t tileRows,
        uint32_t rowsAligned, uint32_t colTile, uint32_t mulRows, bool& batchChanged)
    {
        const uint32_t xCnt = (io_.tiling.n - xStart < N_X_TILE) ? (io_.tiling.n - xStart) : N_X_TILE;
        if (!hoistX_ || batchChanged) {
            LoadVecFast<TIn>(
                xGm, io_.geom.startOffX, io_.geom.incx64, xStart, xCnt, io_.xInUb, io_.winIn, io_.offUb, io_.ev.mte2V2,
                io_.ev.vMte22);
            if constexpr (!std::is_same<TIn, float>::value) {
                CastToF32<TIn>(io_.x32Ub, io_.xInUb, xCnt);
            }
            batchChanged = false;
        }
        uint32_t slot = 0U;
        const uint32_t firstCols = (xCnt < colTile) ? xCnt : colTile;
        CopyMatrixTile2D<TIn>(
            io_.aInAll[0U], aGm, static_cast<uint64_t>(xStart) * io_.geom.uLda + rowBegin, tileRows, firstCols,
            io_.geom.uLda, rowsAligned);
        SetFlag<HardEvent::MTE2_V>(io_.ev.mte2V0);
        for (uint32_t cOff = 0U; cOff < xCnt; cOff += colTile) {
            ProcessColTile(aGm, xStart, xCnt, cOff, rowBegin, tileRows, rowsAligned, colTile, mulRows, slot);
        }
        if (!hoistX_) {
            SyncHard<HardEvent::V_MTE2>(io_.ev.vMte22);
        }
    }

    GEMV_INLINE void StoreTileResult(GlobalTensor<TOut> yGm, uint32_t rowBegin, uint32_t tileRows, bool hasMoreTiles)
    {
        LocalTensor<TOut> storeSrc =
            io_.ScaleAddBetaChunkedAndCast(yGm, rowBegin, tileRows, betaZero_, io_.ev.mte2V2, io_.ev.vMte22);
        if constexpr (sizeof(TOut) == F16_BYTES) {
            if (io_.geom.incy64 == HALF64_STRIDE_I64 && tileRows >= HALF64_RMW_MIN_ROWS && batchContigMode_) {
                StoreVec1DRmwHalf64<TOut>(
                    yGm, io_.geom.startOffY, rowBegin, tileRows, storeSrc, io_.aInAll.template ReinterpretCast<TOut>(),
                    A_IN_BYTES, io_.winOut, io_.ev.mte2V0, io_.ev.mte2V1, io_.ev.vMte30, io_.ev.vMte31,
                    io_.ev.mte3Mte20, io_.ev.mte3Mte21);
                SyncHard<HardEvent::V_MTE2>(io_.ev.vMte22);
                return;
            }
        }
        StoreVecFastBig<TOut>(
            yGm, io_.geom.startOffY, io_.geom.incy64, rowBegin, tileRows, storeSrc, io_.winOut,
            io_.aInAll.template ReinterpretCast<TOut>(), A_IN_BYTES, io_.offUb, io_.storeOffUb, io_.ev.mte2V2,
            io_.ev.vMte22, io_.ev.vMte30, io_.ev.vMte31, io_.ev.mte3V0, io_.ev.mte3V1);
        if (hasMoreTiles) {
            SyncHard<HardEvent::V_MTE2>(io_.ev.vMte22);
        }
    }

    GEMV_INLINE void ProcessSingleTile(uint64_t tid, bool hasMoreTiles)
    {
        uint32_t b = 0U;
        uint32_t t = 0U;
        DecodeTileId(tid, b, t);
        uint32_t rowBegin = 0U;
        uint32_t rowEnd = 0U;
        ComputeRowAlignedTileBounds(io_.tiling.m, ROW_ALIGN, io_.tiling.tilesPerBatch, t, rowBegin, rowEnd);
        if (rowBegin >= rowEnd) {
            return;
        }
        GlobalTensor<TIn> aGm;
        GlobalTensor<TIn> xGm;
        GlobalTensor<TOut> yGm;
        bool batchChanged =
            io_.FetchBatchGms(b, bEnd_, batchContigMode_, aL2Off_, io_.geom.spanA, io_.geom.spanX, aGm, xGm, yGm);

        const uint32_t tileRows = rowEnd - rowBegin;
        uint32_t rowsAligned = 0U;
        uint32_t colTile = 1U;
        uint32_t mulRows = 0U;
        ComputeTileParams(tileRows, rowsAligned, colTile, mulRows);

        Duplicate(io_.accUb, 0.0F, static_cast<int32_t>(rowsAligned));
        PipeBarrier<PIPE_V>();
        for (uint32_t xStart = 0U; xStart < io_.tiling.n; xStart += N_X_TILE) {
            ProcessXTile(aGm, xGm, xStart, rowBegin, tileRows, rowsAligned, colTile, mulRows, batchChanged);
        }
        SyncHard<HardEvent::V_MTE2>(io_.ev.vMte22);
        StoreTileResult(yGm, rowBegin, tileRows, hasMoreTiles);
    }
};

// ============================================================================
// Dedicated Ultra-Tiny Trans=N n==1 Kernel
// - Batched 8-batch pipelined fast path for m <= 64, beta == 0, tilesPerBatch == 1
// ============================================================================
template <typename TIn, typename TOut>
class GemvBatchedN1Kernel {
public:
    GEMV_INLINE void Process(
        GM_ADDR aArray, GM_ADDR xArray, GM_ADDR yArray, const GemvBatchedTilingData& tiling, TPipe* pipe)
    {
        uint32_t blockIdx = 0U;
        if (!CheckCoreValid(tiling, blockIdx, false) || tiling.tilesPerBatch == 0U) {
            return;
        }
        INIT_N_FAST_TBUFS(
            io_, pipe, static_cast<uint32_t>(N_FULL_MAX_ROWS * sizeof(TIn)), N_FULL_MAX_ROWS, N1_X_ELEMS,
            N_FULL_MAX_ROWS, static_cast<uint32_t>(N_FULL_MAX_ROWS * sizeof(TOut)),
            static_cast<uint32_t>(N_Y_CHUNK * sizeof(float)));
        TBuf<TPosition::VECCALC> bufBrcb;
        InitState(blockIdx, aArray, xArray, yArray, tiling, pipe, bufBrcb);
        const uint64_t gapYBytes =
            (io_.geom.absIncy > 0ULL) ? ((io_.geom.absIncy - 1ULL) * static_cast<uint64_t>(sizeof(TOut))) : 0ULL;
        if (batchContigMode_ && betaZero_ && io_.tiling.m <= TINY_M_STRIDE && io_.geom.incy64 > SMALL_STRIDE_MAX_I64 &&
            gapYBytes <= UINT32_MAX_U64 && bBegin_ < bEnd_) {
            RunTinyFastPath(gapYBytes);
            return;
        }
        RunGeneralPath(blockIdx);
    }

private:
    static constexpr uint32_t A_ELEMS = AlignElems<TIn>();
    static constexpr uint32_t OUT_ALIGN = AlignElems<TOut>();
    static constexpr uint32_t ROW_ALIGN = (A_ELEMS > OUT_ALIGN) ? A_ELEMS : OUT_ALIGN;
    static constexpr uint32_t TINY_B = 8U;
    static constexpr uint32_t TINY_M_STRIDE = 64U;
    static constexpr uint32_t N1_X_ELEMS = 256U;
    static constexpr uint32_t N1_BRCB_ELEMS = 256U;
    static constexpr uint32_t N1_GATHER_DST_OFF = 128U;

    GemvNFastIo<TIn, TOut> io_;
    LocalTensor<float> brcbUb_;

    bool betaZero_ = false;
    bool batchContigMode_ = false;
    uint32_t bBegin_ = 0U;
    uint32_t bEnd_ = 0U;

    GEMV_INLINE void InitState(
        uint32_t blockIdx, GM_ADDR aArray, GM_ADDR xArray, GM_ADDR yArray, const GemvBatchedTilingData& tiling,
        TPipe* pipe, TBuf<TPosition::VECCALC>& bufBrcb)
    {
        betaZero_ = (tiling.flags & GEMV_BATCHED_FLAG_BETA_ZERO) != 0U;
        batchContigMode_ = (tiling.tilesPerBatch == 1U);
        io_.InitBase(aArray, xArray, yArray, tiling, pipe);
        pipe->InitBuffer(bufBrcb, N1_BRCB_ELEMS * sizeof(float));
        brcbUb_ = bufBrcb.Get<float>();
        if (batchContigMode_) {
            ComputeBatchRange(blockIdx, tiling.batchCount, tiling.usedCoreNum, bBegin_, bEnd_);
        }
    }

    GEMV_INLINE void LoadTinyBatchGroup(uint32_t b0, uint32_t cntB, uint64_t* yPtrs)
    {
        DataCopyPadExtParams<TIn> noPad1{false, 0U, 0U, static_cast<TIn>(0.0F)};
        DataCopyPadExtParams<uint64_t> noPadP{false, 0U, 0U, 0ULL};
        DataCopyExtParams cpP{1U, static_cast<uint32_t>(cntB * sizeof(uint64_t)), 0U, 0U, 0U};
        DataCopyExtParams cpX1{1U, static_cast<uint32_t>(sizeof(TIn)), 0U, 0U, 0U};
        DataCopyExtParams cpA1{1U, static_cast<uint32_t>(io_.tiling.m * sizeof(TIn)), 0U, 0U, 0U};

        DataCopyPad(io_.ptrUb[0U], io_.aArrayGm[b0], cpP, noPadP);
        DataCopyPad(io_.ptrUb[PTR_CHUNK], io_.xArrayGm[b0], cpP, noPadP);
        DataCopyPad(io_.ptrUb[PTR_Y_SLOT * PTR_CHUNK], io_.yArrayGm[b0], cpP, noPadP);
        SyncHard<HardEvent::MTE2_S>(io_.ev.mte2S);

        for (uint32_t i = 0U; i < cntB; ++i) {
            GlobalTensor<TIn> aGmI;
            GlobalTensor<TIn> xGmI;
            aGmI.SetGlobalBuffer(reinterpret_cast<__gm__ TIn*>(io_.ptrUb.GetValue(i)), io_.geom.uLda);
            xGmI.SetGlobalBuffer(reinterpret_cast<__gm__ TIn*>(io_.ptrUb.GetValue(PTR_CHUNK + i)), 1ULL);
            yPtrs[i] = io_.ptrUb.GetValue(PTR_Y_SLOT * PTR_CHUNK + i);
            DataCopyPad(io_.xInUb[i * A_ELEMS], xGmI[0U], cpX1, noPad1);
            DataCopyPad(io_.aInAll[i * TINY_M_STRIDE], aGmI[0U], cpA1, noPad1);
        }
        SyncHard<HardEvent::MTE2_V>(io_.ev.mte2V0);
    }

    GEMV_INLINE void ComputeAndStoreTinyGroup(uint32_t cntB, const uint64_t* yPtrs, uint64_t gapYBytes)
    {
        LocalTensor<float> aSrc =
            std::is_same<TIn, float>::value ? io_.aInAll.template ReinterpretCast<float>() : io_.a32Ub;
        LocalTensor<float> x32 = std::is_same<TIn, float>::value ?
                                     io_.xInUb.template ReinterpretCast<float>()[N1_GATHER_DST_OFF] :
                                     io_.x32Ub;
        if constexpr (std::is_same<TIn, float>::value) {
            VecGather<float>(x32, io_.xInUb.template ReinterpretCast<float>(), io_.offUb, cntB);
        } else {
            LocalTensor<TIn> xComp = io_.xInUb[N1_GATHER_DST_OFF];
            VecGather<TIn>(xComp, io_.xInUb, io_.offUb, cntB);
            Cast(x32, xComp, RoundMode::CAST_NONE, cntB);
            Cast(aSrc, io_.aInAll, RoundMode::CAST_NONE, cntB * TINY_M_STRIDE);
            PipeBarrier<PIPE_V>();
        }
        Brcb(brcbUb_, x32, 1U, BrcbRepeatParams(1U, static_cast<uint16_t>(VEC_REPEAT_BLK_STRIDE)));
        PipeBarrier<PIPE_V>();
        Mul(io_.accUb, aSrc, brcbUb_, static_cast<uint64_t>(VEC_F32_ELEMS), static_cast<uint8_t>(cntB),
            BinaryRepeatParams(
                1U, 1U, 0U, static_cast<uint8_t>(VEC_REPEAT_BLK_STRIDE), static_cast<uint8_t>(VEC_REPEAT_BLK_STRIDE),
                1U));
        PipeBarrier<PIPE_V>();
        if (io_.tiling.alpha != 1.0F) {
            Muls(io_.accUb, io_.accUb, io_.tiling.alpha, static_cast<int32_t>(cntB * TINY_M_STRIDE));
            PipeBarrier<PIPE_V>();
        }
        LocalTensor<TOut> storeSrc =
            std::is_same<TOut, float>::value ? io_.accUb.template ReinterpretCast<TOut>() : io_.yUb;
        if constexpr (!std::is_same<TOut, float>::value) {
            CastFromF32<TOut>(io_.yUb, io_.accUb, cntB * TINY_M_STRIDE);
        }
        for (uint32_t i = 0U; i < cntB; ++i) {
            VecExpandTo32BBlocks<TOut>(
                io_.winOut[i * TINY_M_STRIDE * OUT_ALIGN], storeSrc[i * TINY_M_STRIDE], io_.tiling.m);
        }
        SyncHard<HardEvent::V_MTE3>(io_.ev.vMte30);
        DataCopyExtParams cpY{
            static_cast<uint16_t>(io_.tiling.m), static_cast<uint32_t>(sizeof(TOut)), 0U,
            static_cast<uint32_t>(gapYBytes), 0U};
        for (uint32_t i = 0U; i < cntB; ++i) {
            GlobalTensor<TOut> yGmI;
            yGmI.SetGlobalBuffer(reinterpret_cast<__gm__ TOut*>(yPtrs[i]), io_.geom.spanY);
            DataCopyPad(yGmI[0U], io_.winOut[i * TINY_M_STRIDE * OUT_ALIGN], cpY);
        }
    }

    GEMV_INLINE void RunTinyFastPath(uint64_t gapYBytes)
    {
        BuildLinearByteOffsets(io_.offUb, 0, static_cast<int32_t>(A_ELEMS * sizeof(TIn)), TINY_B);
        for (uint32_t b0 = bBegin_; b0 < bEnd_; b0 += TINY_B) {
            const uint32_t cntB = (bEnd_ - b0 < TINY_B) ? (bEnd_ - b0) : TINY_B;
            uint64_t yPtrs[TINY_B];
            LoadTinyBatchGroup(b0, cntB, yPtrs);
            ComputeAndStoreTinyGroup(cntB, yPtrs, gapYBytes);
            if (b0 + TINY_B < bEnd_) {
                SyncHard<HardEvent::MTE3_V>(io_.ev.mte3V0);
                SyncHard<HardEvent::V_MTE2>(io_.ev.vMte20);
                SyncHard<HardEvent::S_MTE2>(io_.ev.sMte2);
            }
        }
    }

    GEMV_INLINE void ProcessGeneralTile(uint64_t tid)
    {
        const uint32_t b = batchContigMode_ ? static_cast<uint32_t>(tid) :
                                              static_cast<uint32_t>(SafeDivU64(tid, io_.tiling.tilesPerBatch));
        const uint32_t t = batchContigMode_ ? 0U : static_cast<uint32_t>(SafeModU64(tid, io_.tiling.tilesPerBatch));
        uint32_t rowBegin = 0U;
        uint32_t rowEnd = 0U;
        ComputeRowAlignedTileBounds(io_.tiling.m, ROW_ALIGN, io_.tiling.tilesPerBatch, t, rowBegin, rowEnd);
        if (rowBegin >= rowEnd) {
            return;
        }
        const uint32_t tileRows = rowEnd - rowBegin;
        GlobalTensor<TIn> aGm;
        GlobalTensor<TIn> xGm;
        GlobalTensor<TOut> yGm;
        (void)io_.FetchBatchGms(b, bEnd_, batchContigMode_, 0ULL, io_.geom.uLda, 1ULL, aGm, xGm, yGm);

        DataCopyPadExtParams<TIn> noPad1{false, 0U, 0U, static_cast<TIn>(0.0F)};
        DataCopyExtParams cpX1{1U, static_cast<uint32_t>(sizeof(TIn)), 0U, 0U, 0U};
        DataCopyPad(io_.xInUb, xGm[0U], cpX1, noPad1);
        CopyFlat1D<TIn>(io_.aInAll, aGm, static_cast<uint64_t>(rowBegin), tileRows);
        SyncHard<HardEvent::MTE2_V>(io_.ev.mte2V0);

        LocalTensor<float> aCur =
            std::is_same<TIn, float>::value ? io_.aInAll.template ReinterpretCast<float>() : io_.a32Ub;
        if constexpr (!std::is_same<TIn, float>::value) {
            Cast(io_.x32Ub, io_.xInUb, RoundMode::CAST_NONE, 1);
            Cast(aCur, io_.aInAll, RoundMode::CAST_NONE, tileRows);
            PipeBarrier<PIPE_V>();
        }
        Brcb(brcbUb_, io_.x32Ub, 1U, BrcbRepeatParams(1U, static_cast<uint16_t>(VEC_REPEAT_BLK_STRIDE)));
        PipeBarrier<PIPE_V>();
        const uint8_t reps = static_cast<uint8_t>((tileRows + VEC_F32_MASK) / VEC_F32_ELEMS);
        Mul(io_.accUb, aCur, brcbUb_, static_cast<uint64_t>(VEC_F32_ELEMS), reps,
            BinaryRepeatParams(
                1U, 1U, 0U, static_cast<uint8_t>(VEC_REPEAT_BLK_STRIDE), static_cast<uint8_t>(VEC_REPEAT_BLK_STRIDE),
                0U));
        PipeBarrier<PIPE_V>();

        if (!betaZero_) {
            SyncHard<HardEvent::V_MTE2>(io_.ev.vMte20);
        }
        LocalTensor<TOut> storeSrc =
            io_.ScaleAddBetaChunkedAndCast(yGm, rowBegin, tileRows, betaZero_, io_.ev.mte2V0, io_.ev.vMte20);
        StoreVecFast<TOut>(
            yGm, io_.geom.startOffY, io_.geom.incy64, rowBegin, tileRows, storeSrc, io_.winOut, io_.offUb,
            io_.storeOffUb, io_.ev.mte2V0, io_.ev.vMte20, io_.ev.vMte30, io_.ev.mte3V0);
        SyncHard<HardEvent::V_MTE2>(io_.ev.vMte20);
    }

    GEMV_INLINE void RunGeneralPath(uint32_t blockIdx)
    {
        const uint32_t maxTileRows = ComputeMaxTileRows(io_.tiling.m, ROW_ALIGN, io_.tiling.tilesPerBatch);
        InitStoreMergeOffsets<TOut>(io_.storeOffUb, io_.geom.incy64, maxTileRows, io_.ev.vS, io_.ev.sV);
        const uint64_t totalTiles = static_cast<uint64_t>(io_.tiling.batchCount) * io_.tiling.tilesPerBatch;
        const uint64_t loopStart = batchContigMode_ ? static_cast<uint64_t>(bBegin_) : static_cast<uint64_t>(blockIdx);
        const uint64_t loopEnd = batchContigMode_ ? static_cast<uint64_t>(bEnd_) : totalTiles;
        const uint64_t loopStep = batchContigMode_ ? 1ULL : static_cast<uint64_t>(io_.tiling.usedCoreNum);
        for (uint64_t tid = loopStart; tid < loopEnd; tid += loopStep) {
            ProcessGeneralTile(tid);
        }
    }
};

// ============================================================================
// Dedicated Lean Trans=N Small-M Kernel (m <= 16, lda == m, n >= 64)
// ============================================================================
template <typename TIn, typename TOut>
class GemvBatchedNSmallMKernel {
public:
    GEMV_INLINE void Process(
        GM_ADDR aArray, GM_ADDR xArray, GM_ADDR yArray, const GemvBatchedTilingData& tiling, TPipe* pipe)
    {
        uint32_t blockIdx = 0U;
        if (!CheckCoreValid(tiling, blockIdx, true)) {
            return;
        }
        INIT_N_FAST_TBUFS(
            io_, pipe, A_IN_BYTES, SLOT_ELEMS, N_X_TILE, SMALLM_ACC_ELEMS, VEC_F32_ELEMS * sizeof(float),
            VEC_F32_ELEMS * sizeof(float));
        TBuf<TPosition::VECCALC> bufWork;
        InitState(blockIdx, aArray, xArray, yArray, tiling, pipe, bufWork);
        for (uint32_t b = bBegin_; b < bEnd_; ++b) {
            ProcessBatch(b);
        }
    }

private:
    static constexpr uint32_t SLOT_ELEMS = std::is_same<TIn, float>::value ? N_SLOT_ELEMS_F32 : N_SLOT_ELEMS_F16;
    static constexpr uint32_t A_IN_BYTES = PING_PONG_SLOTS * SLOT_ELEMS * static_cast<uint32_t>(sizeof(TIn));
    static constexpr uint32_t SMALLM_ACC_ELEMS = 256U;
    static constexpr uint32_t SMALLM_WORK_ELEMS = 2048U;
    static constexpr uint32_t SMALLM_DELTA_OFF = 128U;
    static constexpr uint32_t SMALLM_SUMS_OFF = 1024U;

    GemvNFastIo<TIn, TOut> io_;
    LocalTensor<float> deltaUb_;
    LocalTensor<float> row32_;
    LocalTensor<float> sums64_;

    bool betaZero_ = false;
    uint32_t bBegin_ = 0U;
    uint32_t bEnd_ = 0U;
    uint32_t safeChunk_ = 1U;

    GEMV_INLINE void InitState(
        uint32_t blockIdx, GM_ADDR aArray, GM_ADDR xArray, GM_ADDR yArray, const GemvBatchedTilingData& tiling,
        TPipe* pipe, TBuf<TPosition::VECCALC>& bufWork)
    {
        betaZero_ = (tiling.flags & GEMV_BATCHED_FLAG_BETA_ZERO) != 0U;
        io_.InitBase(aArray, xArray, yArray, tiling, pipe);
        pipe->InitBuffer(bufWork, SMALLM_WORK_ELEMS * sizeof(float));

        deltaUb_ = io_.accUb[SMALLM_DELTA_OFF];
        LocalTensor<float> workUb = bufWork.Get<float>();
        row32_ = workUb[0U];
        sums64_ = workUb[SMALLM_SUMS_OFF];

        InitStoreMergeOffsets<TOut>(io_.storeOffUb, io_.geom.incy64, tiling.m, io_.ev.vS, io_.ev.sV);
        ComputeBatchRange(blockIdx, tiling.batchCount, tiling.usedCoreNum, bBegin_, bEnd_);

        const uint32_t maxColsByA = SafeDivU32(PING_PONG_SLOTS * SLOT_ELEMS, tiling.m);
        const uint32_t maxCols = (maxColsByA < N_X_TILE) ? maxColsByA : N_X_TILE;
        const uint32_t colChunk = (maxCols >= VEC_F32_ELEMS) ? (maxCols & ~VEC_F32_MASK) : maxCols;
        const uint32_t rawSafeChunk = (colChunk < OFF_MAX_ELEMS) ? colChunk : OFF_MAX_ELEMS;
        safeChunk_ = (rawSafeChunk > 0U) ? rawSafeChunk : 1U;
    }

    GEMV_INLINE void AccumulateChunkM1(uint32_t cCnt)
    {
        if constexpr (std::is_same<TIn, float>::value) {
            Mul(row32_, io_.aInAll.template ReinterpretCast<float>(), io_.x32Ub, static_cast<int32_t>(cCnt));
        } else {
            CastToF32<TIn>(io_.a32Ub, io_.aInAll, cCnt);
            Mul(row32_, io_.a32Ub, io_.x32Ub, static_cast<int32_t>(cCnt));
        }
        PipeBarrier<PIPE_V>();
        FoldVecTo64(sums64_, row32_, cCnt);
    }

    GEMV_INLINE void AccumulateChunkMultiM(uint32_t cCnt)
    {
        const uint32_t m = io_.tiling.m;
        BuildLinearByteOffsets(io_.offUb, 0, static_cast<int32_t>(m * sizeof(TIn)), cCnt);
        for (uint32_t r = 0U; r < m; ++r) {
            if constexpr (std::is_same<TIn, float>::value) {
                VecGatherBase<float>(
                    row32_, io_.aInAll.template ReinterpretCast<float>(), io_.offUb, r * sizeof(float), cCnt);
            } else {
                VecGatherBase<TIn>(io_.winIn, io_.aInAll, io_.offUb, r * sizeof(TIn), cCnt);
                CastToF32<TIn>(row32_, io_.winIn, cCnt);
            }
            Mul(row32_, row32_, io_.x32Ub, static_cast<int32_t>(cCnt));
            PipeBarrier<PIPE_V>();
            FoldVecTo64(sums64_[r * VEC_F32_ELEMS], row32_, cCnt);
        }
    }

    GEMV_INLINE void ProcessColChunk(GlobalTensor<TIn> aGm, GlobalTensor<TIn> xGm, uint32_t cStart, uint32_t cCnt)
    {
        const uint32_t m = io_.tiling.m;
        LoadVecFast<TIn>(
            xGm, io_.geom.startOffX, io_.geom.incx64, cStart, cCnt, io_.xInUb, io_.winIn, io_.offUb, io_.ev.mte2V0,
            io_.ev.vMte20);
        if constexpr (!std::is_same<TIn, float>::value) {
            CastToF32<TIn>(io_.x32Ub, io_.xInUb, cCnt);
        }
        CopyFlat1D<TIn>(io_.aInAll, aGm, static_cast<uint64_t>(cStart) * m, cCnt * m);
        SyncHard<HardEvent::MTE2_V>(io_.ev.mte2V0);

        if (m == 1U) {
            AccumulateChunkM1(cCnt);
        } else {
            AccumulateChunkMultiM(cCnt);
        }
        WholeReduceSum(
            deltaUb_, sums64_, static_cast<int32_t>(VEC_F32_ELEMS), static_cast<int32_t>(m), 1, 1,
            static_cast<int32_t>(VEC_REPEAT_BLK_STRIDE));
        PipeBarrier<PIPE_V>();
        Add(io_.accUb, io_.accUb, deltaUb_, static_cast<int32_t>(m));
        PipeBarrier<PIPE_V>();
        SyncHard<HardEvent::V_MTE2>(io_.ev.vMte20);
    }

    GEMV_INLINE void ProcessBatch(uint32_t b)
    {
        GlobalTensor<TIn> aGm;
        GlobalTensor<TIn> xGm;
        GlobalTensor<TOut> yGm;
        (void)io_.FetchBatchGms(b, bEnd_, true, 0ULL, io_.geom.spanA, io_.geom.spanX, aGm, xGm, yGm);

        Duplicate(io_.accUb, 0.0F, static_cast<int32_t>(VEC_F32_ELEMS));
        PipeBarrier<PIPE_V>();
        for (uint32_t cStart = 0U; cStart < io_.tiling.n; cStart += safeChunk_) {
            const uint32_t cCnt = (io_.tiling.n - cStart < safeChunk_) ? (io_.tiling.n - cStart) : safeChunk_;
            ProcessColChunk(aGm, xGm, cStart, cCnt);
        }
        ScaleAddBetaAndCast<TOut>(
            io_.accUb, yGm, io_.geom.startOffY, io_.geom.incy64, 0U, io_.tiling.m, io_.tiling.alpha, io_.tiling.beta,
            betaZero_, io_.yUb, io_.y32Ub, io_.winOut, io_.offUb, io_.ev.mte2V0, io_.ev.vMte20);
        LocalTensor<TOut> storeSrc =
            std::is_same<TOut, float>::value ? io_.accUb.template ReinterpretCast<TOut>() : io_.yUb;
        StoreVecFast<TOut>(
            yGm, io_.geom.startOffY, io_.geom.incy64, 0U, io_.tiling.m, storeSrc, io_.winOut, io_.offUb, io_.storeOffUb,
            io_.ev.mte2V0, io_.ev.vMte20, io_.ev.vMte30, io_.ev.mte3V0);
    }
};

// ============================================================================
// Dedicated Lean Zero-Gather Phase-Bucket FlatPackN Kernel
// ============================================================================
template <typename TIn, typename TOut>
class GemvBatchedNFlatKernel {
public:
    GEMV_INLINE void Process(
        GM_ADDR aArray, GM_ADDR xArray, GM_ADDR yArray, const GemvBatchedTilingData& tiling, TPipe* pipe)
    {
        uint32_t blockIdx = 0U;
        if (!CheckCoreValid(tiling, blockIdx, true)) {
            return;
        }
        INIT_N_FAST_TBUFS(
            io_, pipe, A_IN_BYTES, SLOT_ELEMS, N_X_TILE, FLAT_ACC_ELEMS, FLAT_Y_ELEMS * sizeof(float), 0U);
        TBuf<TPosition::VECCALC> bFlatTmp;
        TBuf<TPosition::VECCALC> bBrcb;
        TBuf<TPosition::VECCALC> bFlatOff;
        scr2DUb_ = bStoreOff.template Get<TOut>();
        InitFlatState(blockIdx, aArray, xArray, yArray, tiling, pipe, bFlatTmp, bBrcb, bFlatOff);
        RunFlatBatches();
    }

private:
    static constexpr uint32_t SLOT_ELEMS =
        std::is_same<TIn, float>::value ? N_SLOT_ELEMS_F32_FLAT : N_SLOT_ELEMS_F16_FLAT;
    static constexpr uint32_t A_IN_BYTES = PING_PONG_SLOTS * SLOT_ELEMS * static_cast<uint32_t>(sizeof(TIn));
    static constexpr uint32_t FLAT_ACC_ELEMS = 1792U;
    static constexpr uint32_t FLAT_Y_ELEMS = 256U;
    static constexpr uint32_t FLAT_BUCKET_OFF = 256U;
    static constexpr uint32_t FLAT_TMP_ELEMS = 11968U;
    static constexpr uint32_t FLAT_BRCB_ELEMS = 1024U;
    static constexpr uint32_t FLAT_OFF_ELEMS = 192U;
    static constexpr uint32_t FLAT_MAX_GROUPS = 16U;
    static constexpr uint32_t FLAT_DEFER_MAX_M = 128U;
    static constexpr uint32_t BUCKET_FOLD_HALF = 4U;
    static constexpr uint32_t BUCKET_FOLD_QUARTER = 2U;

    GemvNFastIo<TIn, TOut> io_;

    LocalTensor<float> accBucketAll_;
    LocalTensor<float> tmpUb_;
    LocalTensor<float> brcbUb_;
    LocalTensor<TOut> scr2DUb_;
    LocalTensor<uint32_t> linearOffUb_;

    uint32_t lenStride_ = 0U;
    uint32_t grpElems_ = 0U;
    uint32_t maxG_ = 1U;
    uint32_t colTile_ = BLK_F32_ELEMS;
    uint32_t bBegin_ = 0U;
    uint32_t bEnd_ = 0U;
    uint64_t gapYBytes_ = 0ULL;
    bool singleTile_ = false;
    bool defer2DY_ = false;
    bool mte3Pending_ = false;
    uint32_t startKArr_[BLK_F32_ELEMS];
    uint32_t dstKArr_[BLK_F32_ELEMS];

    GEMV_INLINE void InitFlatTables()
    {
        const uint32_t m = io_.tiling.m;
        InitStoreMergeOffsets<TOut>(io_.storeOffUb, io_.geom.incy64, m, io_.ev.vS, io_.ev.sV);
        BuildLinearByteOffsets(linearOffUb_, 0, static_cast<int32_t>(sizeof(float)), m);
        for (uint32_t k = 0U; k < BLK_F32_ELEMS; ++k) {
            startKArr_[k] = (k * m) & ~BLK_F32_MASK;
            dstKArr_[k] = k * lenStride_;
        }
    }

    GEMV_INLINE void InitFlatState(
        uint32_t blockIdx, GM_ADDR aArray, GM_ADDR xArray, GM_ADDR yArray, const GemvBatchedTilingData& tiling,
        TPipe* pipe, TBuf<TPosition::VECCALC>& bFlatTmp, TBuf<TPosition::VECCALC>& bBrcb,
        TBuf<TPosition::VECCALC>& bFlatOff)
    {
        const uint32_t m = tiling.m;
        lenStride_ = AlignUpU32(m + BLK_F32_MASK, BLK_F32_ELEMS);
        grpElems_ = BLK_F32_ELEMS * lenStride_;
        const uint32_t byTmp = SafeDivU32(FLAT_TMP_ELEMS, grpElems_);
        const uint32_t bySlot = SafeDivU32(SLOT_ELEMS - VEC_F32_ELEMS, BLK_F32_ELEMS * m);
        const uint32_t byN = (tiling.n + BLK_F32_MASK) / BLK_F32_ELEMS;
        uint32_t gCap = (byTmp < bySlot) ? byTmp : bySlot;
        gCap = (gCap < byN) ? gCap : byN;
        gCap = (gCap < FLAT_MAX_GROUPS) ? gCap : FLAT_MAX_GROUPS;
        maxG_ = (gCap > 0U) ? gCap : 1U;
        colTile_ = maxG_ * BLK_F32_ELEMS;

        io_.InitBase(aArray, xArray, yArray, tiling, pipe);
        io_.ev.InitPingPongExtra(pipe);
        pipe->InitBuffer(bFlatTmp, FLAT_TMP_ELEMS * sizeof(float));
        pipe->InitBuffer(bBrcb, FLAT_BRCB_ELEMS * sizeof(float));
        pipe->InitBuffer(bFlatOff, FLAT_OFF_ELEMS * sizeof(uint32_t));

        accBucketAll_ = io_.accUb[FLAT_BUCKET_OFF];
        tmpUb_ = bFlatTmp.Get<float>();
        brcbUb_ = bBrcb.Get<float>();
        linearOffUb_ = bFlatOff.Get<uint32_t>();
        InitFlatTables();

        ComputeBatchRange(blockIdx, tiling.batchCount, tiling.usedCoreNum, bBegin_, bEnd_);
        singleTile_ = (tiling.n <= colTile_);
        gapYBytes_ =
            (io_.geom.absIncy > 0ULL) ? ((io_.geom.absIncy - 1ULL) * static_cast<uint64_t>(sizeof(TOut))) : 0ULL;
        defer2DY_ =
            (io_.geom.incy64 > SMALL_STRIDE_MAX_I64) && (m <= FLAT_DEFER_MAX_M) && (gapYBytes_ <= UINT32_MAX_U64);
        mte3Pending_ = false;
    }

    GEMV_INLINE void RunPhaseMulSlice(
        LocalTensor<float> aCur, uint32_t sliceOff, uint64_t mask, uint8_t gReps, bool isFirstTile)
    {
        // Each broadcast group holds eight consecutive X values in separate 32-byte blocks.
        const BinaryRepeatParams mulParams(
            1U, 1U, 0U, static_cast<uint8_t>(lenStride_), static_cast<uint8_t>(io_.tiling.m),
            static_cast<uint8_t>(VEC_REPEAT_BLK_STRIDE));
        if (isFirstTile) {
            for (uint32_t k = 0U; k < BLK_F32_ELEMS; ++k) {
                Mul(tmpUb_[dstKArr_[k] + sliceOff], aCur[startKArr_[k] + sliceOff], brcbUb_[k * BLK_F32_ELEMS], mask,
                    gReps, mulParams);
            }
            return;
        }
        for (uint32_t k = 0U; k < BLK_F32_ELEMS; ++k) {
            MulAddDst(
                tmpUb_[dstKArr_[k] + sliceOff], aCur[startKArr_[k] + sliceOff], brcbUb_[k * BLK_F32_ELEMS], mask, gReps,
                mulParams);
        }
    }

    GEMV_INLINE void AccumulatePhaseBuckets(LocalTensor<float> aCur, uint32_t curG, bool isFirstTile)
    {
        const uint8_t gReps = static_cast<uint8_t>(curG);
        for (uint32_t sliceOff = 0U; sliceOff < lenStride_; sliceOff += VEC_F32_ELEMS) {
            const uint32_t rem = lenStride_ - sliceOff;
            const uint64_t mask =
                (rem < VEC_F32_ELEMS) ? static_cast<uint64_t>(rem) : static_cast<uint64_t>(VEC_F32_ELEMS);
            RunPhaseMulSlice(aCur, sliceOff, mask, gReps, isFirstTile);
        }
        PipeBarrier<PIPE_V>();
    }

    GEMV_INLINE void ProcessColTile(
        GlobalTensor<TIn> aGm, uint32_t xStart, uint32_t xCnt, uint32_t cOff, uint32_t& slot)
    {
        const uint32_t m = io_.tiling.m;
        const uint32_t cCnt = (xCnt - cOff < colTile_) ? (xCnt - cOff) : colTile_;
        const uint32_t nextOff = cOff + colTile_;
        const uint32_t nextSlot = 1U - slot;
        const event_t curMte2V = (slot == 0U) ? io_.ev.mte2V0 : io_.ev.mte2V1;
        const event_t curVMte2 = (slot == 0U) ? io_.ev.vMte20 : io_.ev.vMte21;

        if (nextOff < xCnt) {
            const uint32_t nextCols = (xCnt - nextOff < colTile_) ? (xCnt - nextOff) : colTile_;
            if (cOff >= colTile_) {
                WaitFlag<HardEvent::V_MTE2>((nextSlot == 0U) ? io_.ev.vMte20 : io_.ev.vMte21);
            }
            CopyFlat1D<TIn>(
                io_.aInAll[nextSlot * SLOT_ELEMS], aGm, static_cast<uint64_t>(xStart + nextOff) * m, nextCols * m);
            SetFlag<HardEvent::MTE2_V>((nextSlot == 0U) ? io_.ev.mte2V0 : io_.ev.mte2V1);
        }

        const uint32_t curG = (cCnt + BLK_F32_MASK) / BLK_F32_ELEMS;
        Brcb(
            brcbUb_, io_.x32Ub[cOff], static_cast<uint8_t>(curG),
            BrcbRepeatParams(1U, static_cast<uint16_t>(VEC_REPEAT_BLK_STRIDE)));
        PipeBarrier<PIPE_V>();

        WaitFlag<HardEvent::MTE2_V>(curMte2V);
        LocalTensor<TIn> aSlotIn = io_.aInAll[slot * SLOT_ELEMS];
        LocalTensor<float> aCur =
            std::is_same<TIn, float>::value ? aSlotIn.template ReinterpretCast<float>() : io_.a32Ub;
        const uint32_t validElems = cCnt * m;
        if constexpr (!std::is_same<TIn, float>::value) {
            Cast(aCur, aSlotIn, RoundMode::CAST_NONE, validElems);
            PipeBarrier<PIPE_V>();
            if (nextOff + colTile_ < xCnt) {
                SetFlag<HardEvent::V_MTE2>(curVMte2);
            }
        }
        if ((cCnt & BLK_F32_MASK) != 0U) {
            ZeroTailFloats(aCur, validElems, AlignUpU32(curG * BLK_F32_ELEMS * m + VEC_F32_ELEMS, VEC_F32_ELEMS));
        }
        AccumulatePhaseBuckets(aCur, curG, (xStart == 0U && cOff == 0U));
        if constexpr (std::is_same<TIn, float>::value) {
            if (nextOff + colTile_ < xCnt) {
                SetFlag<HardEvent::V_MTE2>(curVMte2);
            }
        }
        slot = nextSlot;
    }

    GEMV_INLINE void ProcessXTile(GlobalTensor<TIn> aGm, GlobalTensor<TIn> xGm, uint32_t xStart)
    {
        const uint32_t m = io_.tiling.m;
        const uint32_t xCnt = (io_.tiling.n - xStart < N_X_TILE) ? (io_.tiling.n - xStart) : N_X_TILE;
        const uint32_t firstCols = (xCnt < colTile_) ? xCnt : colTile_;
        CopyFlat1D<TIn>(io_.aInAll[0U], aGm, static_cast<uint64_t>(xStart) * m, firstCols * m);
        SetFlag<HardEvent::MTE2_V>(io_.ev.mte2V0);
        LoadVecFast<TIn>(
            xGm, io_.geom.startOffX, io_.geom.incx64, xStart, xCnt, io_.xInUb, io_.winIn, io_.offUb, io_.ev.mte2V2,
            io_.ev.vMte22);
        if constexpr (!std::is_same<TIn, float>::value) {
            CastToF32<TIn>(io_.x32Ub, io_.xInUb, xCnt);
        }
        const uint32_t xPadEnd = AlignUpU32(xCnt, BLK_F32_ELEMS);
        if (xCnt < xPadEnd) {
            ZeroTailFloats(io_.x32Ub, xCnt, AlignUpU32(xCnt, VEC_F32_ELEMS));
        }
        uint32_t slot = 0U;
        for (uint32_t cOff = 0U; cOff < xCnt; cOff += colTile_) {
            ProcessColTile(aGm, xStart, xCnt, cOff, slot);
        }
        if (xStart + N_X_TILE < io_.tiling.n) {
            SyncHard<HardEvent::V_MTE2>(io_.ev.vMte22);
        }
    }

    GEMV_INLINE void MergePhaseBucketsAndStore(GlobalTensor<TOut> yGm, bool hasMoreBatches)
    {
        const uint32_t m = io_.tiling.m;
        TreeReduceCols(tmpUb_, singleTile_ ? ((io_.tiling.n + BLK_F32_MASK) / BLK_F32_ELEMS) : maxG_, grpElems_);

        Adds(accBucketAll_[0U], tmpUb_[0U], 0.0F, static_cast<int32_t>(m));
        for (uint32_t k = 1U; k < BLK_F32_ELEMS; ++k) {
            const uint32_t shiftK = (k * m) & BLK_F32_MASK;
            if (shiftK == 0U) {
                Adds(accBucketAll_[k * lenStride_], tmpUb_[k * lenStride_], 0.0F, static_cast<int32_t>(m));
            } else {
                Gather(
                    accBucketAll_[k * lenStride_], tmpUb_[k * lenStride_], linearOffUb_,
                    shiftK * static_cast<uint32_t>(sizeof(float)), m);
            }
        }
        PipeBarrier<PIPE_V>();
        Add(accBucketAll_[0U], accBucketAll_[0U], accBucketAll_[BUCKET_FOLD_HALF * lenStride_],
            static_cast<int32_t>(BUCKET_FOLD_HALF * lenStride_));
        PipeBarrier<PIPE_V>();
        Add(accBucketAll_[0U], accBucketAll_[0U], accBucketAll_[BUCKET_FOLD_QUARTER * lenStride_],
            static_cast<int32_t>(BUCKET_FOLD_QUARTER * lenStride_));
        PipeBarrier<PIPE_V>();
        Add(io_.accUb, accBucketAll_[0U], accBucketAll_[lenStride_], static_cast<int32_t>(m));
        PipeBarrier<PIPE_V>();

        if (io_.tiling.alpha != 1.0F) {
            Muls(io_.accUb, io_.accUb, io_.tiling.alpha, static_cast<int32_t>(m));
            PipeBarrier<PIPE_V>();
        }
        LocalTensor<TOut> storeSrc =
            std::is_same<TOut, float>::value ? io_.accUb.template ReinterpretCast<TOut>() : io_.yUb;
        if constexpr (!std::is_same<TOut, float>::value) {
            CastFromF32<TOut>(io_.yUb, io_.accUb, m);
        }
        StoreFlatResult(yGm, storeSrc, hasMoreBatches);
    }

    GEMV_INLINE void StoreFlatResult(GlobalTensor<TOut> yGm, LocalTensor<TOut> storeSrc, bool hasMoreBatches)
    {
        const uint32_t m = io_.tiling.m;
        if (defer2DY_) {
            if (mte3Pending_) {
                WaitFlag<HardEvent::MTE3_V>(io_.ev.mte3V0);
                mte3Pending_ = false;
            }
            VecExpandTo32BBlocks<TOut>(scr2DUb_, storeSrc, m);
            SyncHard<HardEvent::V_MTE3>(io_.ev.vMte30);
            DataCopyExtParams cp2D{
                static_cast<uint16_t>(m), static_cast<uint32_t>(sizeof(TOut)), 0U, static_cast<uint32_t>(gapYBytes_),
                0U};
            DataCopyPad(yGm[static_cast<uint64_t>(io_.geom.startOffY)], scr2DUb_, cp2D);
            SetFlag<HardEvent::MTE3_V>(io_.ev.mte3V0);
            mte3Pending_ = true;
        } else {
            StoreVecFast<TOut>(
                yGm, io_.geom.startOffY, io_.geom.incy64, 0U, m, storeSrc, io_.winOut, io_.offUb, io_.storeOffUb,
                io_.ev.mte2V2, io_.ev.vMte22, io_.ev.vMte30, io_.ev.mte3V0);
        }
        if (hasMoreBatches) {
            SyncHard<HardEvent::V_MTE2>(io_.ev.vMte22);
        }
    }

    GEMV_INLINE void ProcessBatch(uint32_t b, bool hasMoreBatches)
    {
        GlobalTensor<TIn> aGm;
        GlobalTensor<TIn> xGm;
        GlobalTensor<TOut> yGm;
        (void)io_.FetchBatchGms(b, bEnd_, true, 0ULL, io_.geom.spanA, io_.geom.spanX, aGm, xGm, yGm);

        for (uint32_t xStart = 0U; xStart < io_.tiling.n; xStart += N_X_TILE) {
            ProcessXTile(aGm, xGm, xStart);
        }
        MergePhaseBucketsAndStore(yGm, hasMoreBatches);
    }

    GEMV_INLINE void RunFlatBatches()
    {
        for (uint32_t b = bBegin_; b < bEnd_; ++b) {
            ProcessBatch(b, (b + 1U < bEnd_));
        }
        if (mte3Pending_) {
            WaitFlag<HardEvent::MTE3_V>(io_.ev.mte3V0);
        }
    }
};

} // namespace

DEFINE_GEMV_BATCHED_5_KERNELS(gemv_batched_n_full, GemvBatchedNFullKernel)
DEFINE_GEMV_BATCHED_5_KERNELS(gemv_batched_n1, GemvBatchedN1Kernel)
DEFINE_GEMV_BATCHED_5_KERNELS(gemv_batched_n_smallm, GemvBatchedNSmallMKernel)
DEFINE_GEMV_BATCHED_5_KERNELS(gemv_batched_n_flat, GemvBatchedNFlatKernel)
