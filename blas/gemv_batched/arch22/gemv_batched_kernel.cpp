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
 * \file gemv_batched_kernel.cpp
 * \brief Ascend C device kernels for aclblasGemvBatched (arch22 / dav-2201):
 *        Scale-only, Trans=N compact-row tiled, and high-precision Dekker double-float paths.
 */

#include "gemv_batched_kernel_common.h"

using namespace AscendC;
using namespace gemv_batched_arch22;

namespace {

// ============================================================================
// Kernel 1: Scale-Only (alpha == 0.0f)
// ============================================================================
template <typename TOut>
class GemvBatchedScaleKernel {
public:
    GEMV_INLINE void Process(GM_ADDR yArray, const GemvBatchedTilingData& tiling, TPipe* pipe)
    {
        blockIdx_ = static_cast<uint32_t>(GetBlockIdx());
        if (tiling.usedCoreNum == 0U || blockIdx_ >= tiling.usedCoreNum || tiling.batchCount == 0U ||
            tiling.tilesPerBatch == 0U) {
            return;
        }
        tiling_ = tiling;
        yDim_ = (tiling_.trans == GEMV_BATCHED_TRANS_N) ? tiling_.m : tiling_.n;
        betaZero_ = (tiling_.flags & GEMV_BATCHED_FLAG_BETA_ZERO) != 0U;
        geom_.Init(tiling_, tiling_.trans == GEMV_BATCHED_TRANS_N);
        yArrayGm_.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(yArray), tiling_.batchCount);

        InitBuffers(pipe);
        ev_.InitBasic(pipe);
        InitStoreMergeOffsets<TOut>(storeOffUb_, geom_.incy64, yDim_, ev_.vS, ev_.sV);

        const uint64_t totalTiles = static_cast<uint64_t>(tiling_.batchCount) * tiling_.tilesPerBatch;
        for (uint64_t tid = blockIdx_; tid < totalTiles; tid += tiling_.usedCoreNum) {
            ProcessTile(tid);
        }
    }

private:
    GEMV_INLINE void InitBuffers(TPipe* pipe)
    {
        pipe->InitBuffer(bufY_, SCALE_TILE_ELEMS * sizeof(float));
        if constexpr (!std::is_same<TOut, float>::value) {
            pipe->InitBuffer(bufY32_, SCALE_TILE_ELEMS * sizeof(float));
            y32Ub_ = bufY32_.Get<float>();
        }
        pipe->InitBuffer(bufWin_, WIN_BYTES);
        pipe->InitBuffer(bufOff_, OFF_MAX_ELEMS * sizeof(uint32_t));
        pipe->InitBuffer(bufStoreOff_, GM_WIN_MAX_SPAN * sizeof(uint32_t));
        pipe->InitBuffer(bufPtr_, PTR_CHUNK * sizeof(uint64_t));

        yUb_ = bufY_.Get<TOut>();
        winUb_ = bufWin_.Get<TOut>();
        offUb_ = bufOff_.Get<uint32_t>();
        storeOffUb_ = bufStoreOff_.Get<uint32_t>();
        ptrUb_ = bufPtr_.Get<uint64_t>();
    }

    GEMV_INLINE void ProcessTile(uint64_t tid)
    {
        const uint32_t tpb = tiling_.tilesPerBatch;
        if (tpb == 0U) {
            return;
        }
        const uint32_t b = static_cast<uint32_t>(tid / tpb);
        const uint32_t t = static_cast<uint32_t>(tid % tpb);
        const uint32_t yStart = static_cast<uint32_t>((static_cast<uint64_t>(t) * yDim_) / tpb);
        const uint32_t yEnd = static_cast<uint32_t>((static_cast<uint64_t>(t + 1U) * yDim_) / tpb);
        if (yStart >= yEnd) {
            return;
        }

        DataCopyExtParams cpP{1U, static_cast<uint32_t>(sizeof(uint64_t)), 0U, 0U, 0U};
        DataCopyPadExtParams<uint64_t> noPadP{false, 0U, 0U, 0ULL};
        DataCopyPad(ptrUb_, yArrayGm_[b], cpP, noPadP);
        SyncHard<HardEvent::MTE2_S>(ev_.mte2S);
        const uint64_t yPtr = ptrUb_.GetValue(0);
        SyncHard<HardEvent::S_MTE2>(ev_.sMte2);

        GlobalTensor<TOut> yGm;
        yGm.SetGlobalBuffer(reinterpret_cast<__gm__ TOut*>(yPtr), geom_.spanY);

        for (uint32_t off = yStart; off < yEnd; off += SCALE_TILE_ELEMS) {
            const uint32_t cnt = (yEnd - off < SCALE_TILE_ELEMS) ? (yEnd - off) : SCALE_TILE_ELEMS;
            ProcessChunk(yGm, off, cnt);
        }
    }

    GEMV_INLINE void ProcessChunk(GlobalTensor<TOut> yGm, uint32_t off, uint32_t cnt)
    {
        if (betaZero_) {
            if constexpr (std::is_same<TOut, float>::value) {
                Duplicate(yUb_, 0.0F, static_cast<int32_t>(cnt));
            } else {
                Duplicate(y32Ub_, 0.0F, static_cast<int32_t>(cnt));
                PipeBarrier<PIPE_V>();
                CastFromF32<TOut>(yUb_, y32Ub_, cnt);
            }
            PipeBarrier<PIPE_V>();
        } else {
            LoadVecFast<TOut>(
                yGm, geom_.startOffY, geom_.incy64, off, cnt, yUb_, winUb_, offUb_, ev_.mte2V0, ev_.vMte20);
            if constexpr (std::is_same<TOut, float>::value) {
                Muls(yUb_, yUb_, tiling_.beta, static_cast<int32_t>(cnt));
                PipeBarrier<PIPE_V>();
            } else {
                CastToF32<TOut>(y32Ub_, yUb_, cnt);
                Muls(y32Ub_, y32Ub_, tiling_.beta, static_cast<int32_t>(cnt));
                PipeBarrier<PIPE_V>();
                CastFromF32<TOut>(yUb_, y32Ub_, cnt);
            }
        }
        StoreVecFast<TOut>(
            yGm, geom_.startOffY, geom_.incy64, off, cnt, yUb_, winUb_, offUb_, storeOffUb_, ev_.mte2V0, ev_.vMte20,
            ev_.vMte30, ev_.mte3V0);
        SyncHard<HardEvent::V_MTE2>(ev_.vMte20);
    }

    GemvBatchedTilingData tiling_{};
    GemvBatchGeometry geom_{};
    GemvCoreEvents ev_{};
    GlobalTensor<uint64_t> yArrayGm_;
    TBuf<TPosition::VECCALC> bufY_;
    TBuf<TPosition::VECCALC> bufY32_;
    TBuf<TPosition::VECCALC> bufWin_;
    TBuf<TPosition::VECCALC> bufOff_;
    TBuf<TPosition::VECCALC> bufStoreOff_;
    TBuf<TPosition::VECCALC> bufPtr_;
    LocalTensor<TOut> yUb_;
    LocalTensor<float> y32Ub_;
    LocalTensor<TOut> winUb_;
    LocalTensor<uint32_t> offUb_;
    LocalTensor<uint32_t> storeOffUb_;
    LocalTensor<uint64_t> ptrUb_;
    uint32_t blockIdx_ = 0U;
    uint32_t yDim_ = 0U;
    bool betaZero_ = false;
};

// ============================================================================
// Kernel 2: Trans=N Compact-Row Tiled Path (N_ROW_TILE=256)
// ============================================================================
template <typename TIn, typename TOut>
class GemvBatchedNKernel {
public:
    GEMV_INLINE void Process(
        GM_ADDR aArray, GM_ADDR xArray, GM_ADDR yArray, const GemvBatchedTilingData& tiling, TPipe* pipe)
    {
        blockIdx_ = static_cast<uint32_t>(GetBlockIdx());
        if (tiling.usedCoreNum == 0U || blockIdx_ >= tiling.usedCoreNum || tiling.batchCount == 0U ||
            tiling.tilesPerBatch == 0U) {
            return;
        }
        InitState(aArray, xArray, yArray, tiling);
        TBuf<TPosition::VECCALC> bAIn;
        TBuf<TPosition::VECCALC> bA32;
        TBuf<TPosition::VECCALC> bAcc;
        TBuf<TPosition::VECCALC> bBrcb;
        TBuf<TPosition::VECCALC> bXIn;
        TBuf<TPosition::VECCALC> bX32;
        TBuf<TPosition::VECCALC> bY;
        TBuf<TPosition::VECCALC> bY32;
        TBuf<TPosition::VECCALC> bWin;
        TBuf<TPosition::VECCALC> bOff;
        TBuf<TPosition::VECCALC> bStoreOff;
        TBuf<TPosition::VECCALC> bPtr;
        InitMatrixBuffers(pipe, bAIn, bA32, bAcc, bBrcb, bXIn, bX32);
        InitOutAuxBuffers(pipe, bY, bY32, bWin, bOff, bStoreOff, bPtr);
        ev_.InitPingPong(pipe);
        InitSchedule();

        for (uint64_t tid = loopStart_; tid < loopEnd_; tid += loopStep_) {
            ProcessTile(tid);
        }
    }

private:
    static constexpr uint32_t A_ELEMS = AlignElems<TIn>();
    static constexpr uint32_t OUT_ALIGN = AlignElems<TOut>();
    static constexpr uint32_t ROW_ALIGN = (A_ELEMS > OUT_ALIGN) ? A_ELEMS : OUT_ALIGN;
    static constexpr uint32_t SLOT_ELEMS = std::is_same<TIn, float>::value ? N_SLOT_ELEMS_F32 : N_SLOT_ELEMS_F16;
    static constexpr uint32_t A_IN_BYTES = PING_PONG_SLOTS * SLOT_ELEMS * static_cast<uint32_t>(sizeof(TIn));
    static constexpr uint32_t BRCB_COL_CAP = 256U;

    GEMV_INLINE void InitState(GM_ADDR aArray, GM_ADDR xArray, GM_ADDR yArray, const GemvBatchedTilingData& tiling)
    {
        tiling_ = tiling;
        betaZero_ = (tiling_.flags & GEMV_BATCHED_FLAG_BETA_ZERO) != 0U;
        batchContigMode_ = (tiling_.tilesPerBatch == 1U);
        hoistX_ = (tiling_.n <= N_X_TILE);
        geom_.Init(tiling_, true);

        aArrayGm_.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(aArray), tiling_.batchCount);
        xArrayGm_.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(xArray), tiling_.batchCount);
        yArrayGm_.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(yArray), tiling_.batchCount);
    }

    GEMV_INLINE void InitMatrixBuffers(
        TPipe* pipe, TBuf<TPosition::VECCALC>& bAIn, TBuf<TPosition::VECCALC>& bA32, TBuf<TPosition::VECCALC>& bAcc,
        TBuf<TPosition::VECCALC>& bBrcb, TBuf<TPosition::VECCALC>& bXIn, TBuf<TPosition::VECCALC>& bX32)
    {
        pipe->InitBuffer(bAIn, A_IN_BYTES);
        pipe->InitBuffer(bAcc, N_ROW_TILE * sizeof(float));
        pipe->InitBuffer(bBrcb, BRCB_COL_CAP * BLK_F32_ELEMS * sizeof(float));
        pipe->InitBuffer(bXIn, N_X_TILE * sizeof(TIn));
        aInAll_ = bAIn.Get<TIn>();
        accUb_ = bAcc.Get<float>();
        brcbUb_ = bBrcb.Get<float>();
        xInUb_ = bXIn.Get<TIn>();
        if constexpr (std::is_same<TIn, float>::value) {
            x32Ub_ = xInUb_.template ReinterpretCast<float>();
        } else {
            pipe->InitBuffer(bA32, SLOT_ELEMS * sizeof(float));
            pipe->InitBuffer(bX32, N_X_TILE * sizeof(float));
            a32Ub_ = bA32.Get<float>();
            x32Ub_ = bX32.Get<float>();
        }
    }

    GEMV_INLINE void InitOutAuxBuffers(
        TPipe* pipe, TBuf<TPosition::VECCALC>& bY, TBuf<TPosition::VECCALC>& bY32, TBuf<TPosition::VECCALC>& bWin,
        TBuf<TPosition::VECCALC>& bOff, TBuf<TPosition::VECCALC>& bStoreOff, TBuf<TPosition::VECCALC>& bPtr)
    {
        pipe->InitBuffer(bY, N_ROW_TILE * sizeof(float));
        if constexpr (!std::is_same<TOut, float>::value) {
            pipe->InitBuffer(bY32, N_ROW_TILE * sizeof(float));
            y32Ub_ = bY32.Get<float>();
        }
        pipe->InitBuffer(bWin, WIN_BYTES);
        pipe->InitBuffer(bOff, OFF_MAX_ELEMS * sizeof(uint32_t));
        pipe->InitBuffer(bStoreOff, GM_WIN_MAX_SPAN * sizeof(uint32_t));
        pipe->InitBuffer(bPtr, PTR_ARRAY_COUNT * PTR_CHUNK * sizeof(uint64_t));
        yUb_ = bY.Get<TOut>();
        winInUb_ = bWin.Get<TIn>();
        winOutUb_ = bWin.Get<TOut>();
        offUb_ = bOff.Get<uint32_t>();
        storeOffUb_ = bStoreOff.Get<uint32_t>();
        ptrUb_ = bPtr.Get<uint64_t>();
    }

    GEMV_INLINE void InitSchedule()
    {
        mGroups_ = (tiling_.m + ROW_ALIGN - 1U) / ROW_ALIGN;
        const uint32_t maxTileGroups = SafeDivU32(mGroups_ + tiling_.tilesPerBatch - 1U, tiling_.tilesPerBatch);
        const uint32_t maxTileRows = (maxTileGroups * ROW_ALIGN < tiling_.m) ? (maxTileGroups * ROW_ALIGN) : tiling_.m;
        const uint32_t maxStoreRows = (maxTileRows < N_ROW_TILE) ? maxTileRows : N_ROW_TILE;
        InitStoreMergeOffsets<TOut>(storeOffUb_, geom_.incy64, maxStoreRows, ev_.vS, ev_.sV);

        const uint64_t totalTiles = static_cast<uint64_t>(tiling_.batchCount) * tiling_.tilesPerBatch;
        const uint32_t uCores = tiling_.usedCoreNum;
        bBegin_ = (batchContigMode_ && uCores > 0U) ?
                      static_cast<uint32_t>((static_cast<uint64_t>(blockIdx_) * tiling_.batchCount) / uCores) :
                      0U;
        bEnd_ = (batchContigMode_ && uCores > 0U) ?
                    static_cast<uint32_t>((static_cast<uint64_t>(blockIdx_ + 1U) * tiling_.batchCount) / uCores) :
                    0U;
        loopStart_ = batchContigMode_ ? static_cast<uint64_t>(bBegin_) : static_cast<uint64_t>(blockIdx_);
        loopEnd_ = batchContigMode_ ? static_cast<uint64_t>(bEnd_) : totalTiles;
        loopStep_ = batchContigMode_ ? 1ULL : static_cast<uint64_t>(uCores);
    }

    GEMV_INLINE void ProcessTile(uint64_t tid)
    {
        const uint32_t tpb = tiling_.tilesPerBatch;
        if (tpb == 0U) {
            return;
        }
        const uint32_t b = batchContigMode_ ? static_cast<uint32_t>(tid) : static_cast<uint32_t>(tid / tpb);
        const uint32_t t = batchContigMode_ ? 0U : static_cast<uint32_t>(tid % tpb);
        const uint32_t gStart = static_cast<uint32_t>((static_cast<uint64_t>(t) * mGroups_) / tpb);
        const uint32_t gEnd = static_cast<uint32_t>((static_cast<uint64_t>(t + 1U) * mGroups_) / tpb);
        const uint32_t rowBegin = gStart * ROW_ALIGN;
        const uint32_t rawEnd = gEnd * ROW_ALIGN;
        const uint32_t rowEnd = (rawEnd < tiling_.m) ? rawEnd : tiling_.m;
        if (rowBegin >= rowEnd) {
            return;
        }

        const bool batchChanged = ptrCache_.FetchBatchPtrs(
            b, bEnd_, batchContigMode_, aArrayGm_, xArrayGm_, yArrayGm_, ptrUb_, ev_.mte2S, ev_.sMte2);
        aGm_.SetGlobalBuffer(reinterpret_cast<__gm__ TIn*>(ptrCache_.aPtr), geom_.spanA);
        xGm_.SetGlobalBuffer(reinterpret_cast<__gm__ TIn*>(ptrCache_.xPtr), geom_.spanX);
        yGm_.SetGlobalBuffer(reinterpret_cast<__gm__ TOut*>(ptrCache_.yPtr), geom_.spanY);

        if (hoistX_ && batchChanged) {
            if (tid != loopStart_) {
                SyncHard<HardEvent::V_MTE2>(ev_.vMte22);
            }
            LoadVecFast<TIn>(
                xGm_, geom_.startOffX, geom_.incx64, 0U, tiling_.n, xInUb_, winInUb_, offUb_, ev_.mte2V2, ev_.vMte22);
            if constexpr (!std::is_same<TIn, float>::value) {
                CastToF32<TIn>(x32Ub_, xInUb_, tiling_.n);
            }
        }

        for (uint32_t rowStart = rowBegin; rowStart < rowEnd; rowStart += N_ROW_TILE) {
            const uint32_t rCnt = (rowEnd - rowStart < N_ROW_TILE) ? (rowEnd - rowStart) : N_ROW_TILE;
            ProcessRowTile(rowStart, rCnt);
        }
    }

    GEMV_INLINE void ProcessRowTile(uint32_t rowStart, uint32_t rCnt)
    {
        const uint32_t rowsStride = AlignUpU32(rCnt, VEC_F32_ELEMS);
        const uint32_t rawColCap = SafeDivU32(SLOT_ELEMS, rowsStride);
        const uint32_t colCap = (rawColCap < MAX_COL_TILE_REPEAT_ALIGNED) ? rawColCap : MAX_COL_TILE_REPEAT_ALIGNED;
        const uint32_t colTile = (colCap >= BLK_F32_ELEMS) ? (colCap & ~BLK_F32_MASK) : ((colCap > 0U) ? colCap : 1U);
        const uint8_t repStride = static_cast<uint8_t>(rowsStride / BLK_F32_ELEMS);
        const uint32_t rSlices = rowsStride / VEC_F32_ELEMS;
        const BinaryRepeatParams mulParams(1U, 1U, 0U, repStride, repStride, 1U);

        Duplicate(accUb_, 0.0F, static_cast<int32_t>(rowsStride));
        PipeBarrier<PIPE_V>();

        for (uint32_t xStart = 0U; xStart < tiling_.n; xStart += N_X_TILE) {
            AccumulateXTile(rowStart, rCnt, rowsStride, colTile, rSlices, mulParams, xStart);
        }

        ScaleAddBetaAndCast<TOut>(
            accUb_, yGm_, geom_.startOffY, geom_.incy64, rowStart, rCnt, tiling_.alpha, tiling_.beta, betaZero_, yUb_,
            y32Ub_, winOutUb_, offUb_, ev_.mte2V2, ev_.vMte22);
        LocalTensor<TOut> storeSrc = std::is_same<TOut, float>::value ? accUb_.template ReinterpretCast<TOut>() : yUb_;
        StoreVecFast<TOut>(
            yGm_, geom_.startOffY, geom_.incy64, rowStart, rCnt, storeSrc, winOutUb_, offUb_, storeOffUb_, ev_.mte2V2,
            ev_.vMte22, ev_.vMte30, ev_.mte3V0);
        SyncHard<HardEvent::V_MTE2>(ev_.vMte22);
    }

    GEMV_INLINE void AccumulateXTile(
        uint32_t rowStart, uint32_t rCnt, uint32_t rowsStride, uint32_t colTile, uint32_t rSlices,
        const BinaryRepeatParams& mulParams, uint32_t xStart)
    {
        const uint32_t xCnt = (tiling_.n - xStart < N_X_TILE) ? (tiling_.n - xStart) : N_X_TILE;
        if (!hoistX_) {
            LoadVecFast<TIn>(
                xGm_, geom_.startOffX, geom_.incx64, xStart, xCnt, xInUb_, winInUb_, offUb_, ev_.mte2V2, ev_.vMte22);
            if constexpr (!std::is_same<TIn, float>::value) {
                CastToF32<TIn>(x32Ub_, xInUb_, xCnt);
            }
        }

        uint32_t slot = 0U;
        const uint32_t firstCols = (xCnt < colTile) ? xCnt : colTile;
        CopyMatrixTile2D<TIn>(
            aInAll_[0], aGm_, static_cast<uint64_t>(xStart) * geom_.uLda + rowStart, rCnt, firstCols, geom_.uLda,
            rowsStride);
        SetFlag<HardEvent::MTE2_V>(ev_.mte2V0);

        for (uint32_t cOff = 0U; cOff < xCnt; cOff += colTile) {
            AccumulateColChunk(rowStart, rCnt, rowsStride, colTile, rSlices, mulParams, xStart, xCnt, cOff, slot);
            slot = 1U - slot;
        }
        if (!hoistX_) {
            SyncHard<HardEvent::V_MTE2>(ev_.vMte22);
        }
    }

    GEMV_INLINE void AccumulateColChunk(
        uint32_t rowStart, uint32_t rCnt, uint32_t rowsStride, uint32_t colTile, uint32_t rSlices,
        const BinaryRepeatParams& mulParams, uint32_t xStart, uint32_t xCnt, uint32_t cOff, uint32_t slot)
    {
        const uint32_t cCnt = (xCnt - cOff < colTile) ? (xCnt - cOff) : colTile;
        const uint32_t nextOff = cOff + colTile;
        const uint32_t nextSlot = 1U - slot;
        const event_t curMte2V = (slot == 0U) ? ev_.mte2V0 : ev_.mte2V1;
        const event_t curVMte2 = (slot == 0U) ? ev_.vMte20 : ev_.vMte21;
        const event_t nxtMte2V = (nextSlot == 0U) ? ev_.mte2V0 : ev_.mte2V1;
        const event_t nxtVMte2 = (nextSlot == 0U) ? ev_.vMte20 : ev_.vMte21;

        if (nextOff < xCnt) {
            const uint32_t nextCols = (xCnt - nextOff < colTile) ? (xCnt - nextOff) : colTile;
            if (cOff >= colTile) {
                WaitFlag<HardEvent::V_MTE2>(nxtVMte2);
            }
            CopyMatrixTile2D<TIn>(
                aInAll_[nextSlot * SLOT_ELEMS], aGm_, static_cast<uint64_t>(xStart + nextOff) * geom_.uLda + rowStart,
                rCnt, nextCols, geom_.uLda, rowsStride);
            SetFlag<HardEvent::MTE2_V>(nxtMte2V);
        }

        Brcb(
            brcbUb_, x32Ub_[cOff], static_cast<uint8_t>((cCnt + BLK_F32_MASK) / BLK_F32_ELEMS),
            BrcbRepeatParams(1U, static_cast<uint16_t>(VEC_REPEAT_BLK_STRIDE)));
        PipeBarrier<PIPE_V>();

        WaitFlag<HardEvent::MTE2_V>(curMte2V);
        LocalTensor<TIn> aSlotIn = aInAll_[slot * SLOT_ELEMS];
        LocalTensor<float> aCur = std::is_same<TIn, float>::value ? aSlotIn.template ReinterpretCast<float>() : a32Ub_;
        if constexpr (!std::is_same<TIn, float>::value) {
            Cast(aCur, aSlotIn, RoundMode::CAST_NONE, cCnt * rowsStride);
            PipeBarrier<PIPE_V>();
            if (nextOff + colTile < xCnt) {
                SetFlag<HardEvent::V_MTE2>(curVMte2);
            }
        }

        MulAndReduceColumns(aCur, rCnt, cCnt, rowsStride, rSlices, mulParams);
        if constexpr (std::is_same<TIn, float>::value) {
            if (nextOff + colTile < xCnt) {
                SetFlag<HardEvent::V_MTE2>(curVMte2);
            }
        }
    }

    GEMV_INLINE void MulAndReduceColumns(
        LocalTensor<float> aCur, uint32_t rCnt, uint32_t cCnt, uint32_t rowsStride, uint32_t rSlices,
        const BinaryRepeatParams& mulParams)
    {
        const uint8_t mulReps = static_cast<uint8_t>(cCnt);
        for (uint32_t sl = 0U; sl < rSlices; ++sl) {
            Mul(aCur[sl * VEC_F32_ELEMS], aCur[sl * VEC_F32_ELEMS], brcbUb_, static_cast<uint64_t>(VEC_F32_ELEMS),
                mulReps, mulParams);
        }
        PipeBarrier<PIPE_V>();

        uint32_t active = cCnt;
        while (active > 1U) {
            const uint32_t half = (active + 1U) >> 1U;
            const uint32_t fold = active - half;
            Add(aCur[0U], aCur[0U], aCur[half * rowsStride], static_cast<int32_t>(fold * rowsStride));
            PipeBarrier<PIPE_V>();
            active = half;
        }
        Add(accUb_, accUb_, aCur[0U], static_cast<int32_t>(rCnt));
        PipeBarrier<PIPE_V>();
    }

    GemvBatchedTilingData tiling_{};
    GemvBatchGeometry geom_{};
    GemvCoreEvents ev_{};
    GemvPtrCache ptrCache_{};
    GlobalTensor<uint64_t> aArrayGm_;
    GlobalTensor<uint64_t> xArrayGm_;
    GlobalTensor<uint64_t> yArrayGm_;
    GlobalTensor<TIn> aGm_;
    GlobalTensor<TIn> xGm_;
    GlobalTensor<TOut> yGm_;
    LocalTensor<TIn> aInAll_;
    LocalTensor<float> a32Ub_;
    LocalTensor<float> accUb_;
    LocalTensor<float> brcbUb_;
    LocalTensor<TIn> xInUb_;
    LocalTensor<float> x32Ub_;
    LocalTensor<TOut> yUb_;
    LocalTensor<float> y32Ub_;
    LocalTensor<TIn> winInUb_;
    LocalTensor<TOut> winOutUb_;
    LocalTensor<uint32_t> offUb_;
    LocalTensor<uint32_t> storeOffUb_;
    LocalTensor<uint64_t> ptrUb_;
    uint32_t blockIdx_ = 0U;
    uint32_t mGroups_ = 0U;
    uint32_t bBegin_ = 0U;
    uint32_t bEnd_ = 0U;
    uint64_t loopStart_ = 0ULL;
    uint64_t loopEnd_ = 0ULL;
    uint64_t loopStep_ = 1ULL;
    bool betaZero_ = false;
    bool batchContigMode_ = false;
    bool hoistX_ = false;
};

// ============================================================================
// Kernel 3: High-Precision Dekker Double-Float Kernel (|alpha| >= 64.0f)
// ============================================================================
constexpr uint32_t HP_ROW_TILE = 256U;
constexpr uint32_t HP_X_TILE = 512U;
constexpr uint32_t HP_R_TILE = 512U;
constexpr uint32_t HP_OUT_BUF = 256U;
constexpr uint32_t HP_BUF_PAD_ELEMS = BLK_F16_ELEMS;
constexpr uint32_t HP_PTR_X_SLOT = 4U; // 32B aligned uint64_t slot offset
constexpr uint32_t HP_PTR_Y_SLOT = 8U; // 64B aligned uint64_t slot offset
constexpr uint32_t HP_FOLD_STAGE_32 = 32U;
constexpr uint32_t HP_FOLD_STAGE_16 = 16U;
constexpr float DEKKER_F32_SPLIT = 4097.0F; // 2^12 + 1 for IEEE-754 float32 Veltkamp split

GEMV_INLINE void SplitF32Scalar(float a, float& hi, float& lo)
{
    const volatile float cV = DEKKER_F32_SPLIT * a;
    const float c = cV;
    const volatile float cMinusA = c - a;
    const volatile float hiV = c - cMinusA;
    hi = hiV;
    lo = a - hi;
}

GEMV_INLINE void TwoSumScalar(float& sHi, float& sLo, float aHi, float aLo)
{
    const volatile float tV = sHi + aHi;
    const float t = tV;
    const volatile float vV = t - sHi;
    const float v = vV;
    const volatile float tMinusV = t - v;
    const float e = (sHi - tMinusV) + (aHi - v) + sLo + aLo;
    const volatile float nhV = t + e;
    sHi = nhV;
    const volatile float nhMinusT = sHi - t;
    sLo = e - nhMinusT;
}

GEMV_INLINE void SplitF32Vec(
    LocalTensor<float> hi, LocalTensor<float> lo, LocalTensor<float> a, LocalTensor<float> t1, LocalTensor<float> t2,
    int32_t n)
{
    Muls(t1, a, DEKKER_F32_SPLIT, n);
    PipeBarrier<PIPE_V>();
    Sub(t2, t1, a, n);
    PipeBarrier<PIPE_V>();
    Sub(hi, t1, t2, n);
    PipeBarrier<PIPE_V>();
    Sub(lo, a, hi, n);
    PipeBarrier<PIPE_V>();
}

GEMV_INLINE void TwoSumVec(
    LocalTensor<float> sHi, LocalTensor<float> sLo, LocalTensor<float> pHi, LocalTensor<float> pLo, bool hasPLo,
    LocalTensor<float> t1, LocalTensor<float> t2, LocalTensor<float> t3, LocalTensor<float> t4, uint32_t cnt)
{
    const int32_t n = static_cast<int32_t>(cnt);
    Add(t1, sHi, pHi, n);
    PipeBarrier<PIPE_V>();
    Sub(t2, t1, sHi, n);
    PipeBarrier<PIPE_V>();
    Sub(t3, t1, t2, n);
    PipeBarrier<PIPE_V>();
    Sub(t4, sHi, t3, n);
    PipeBarrier<PIPE_V>();
    Sub(t3, pHi, t2, n);
    PipeBarrier<PIPE_V>();
    Add(t4, t4, t3, n);
    PipeBarrier<PIPE_V>();
    Add(t4, t4, sLo, n);
    PipeBarrier<PIPE_V>();
    if (hasPLo) {
        Add(t4, t4, pLo, n);
        PipeBarrier<PIPE_V>();
    }
    Add(sHi, t1, t4, n);
    PipeBarrier<PIPE_V>();
    Sub(t2, sHi, t1, n);
    PipeBarrier<PIPE_V>();
    Sub(sLo, t4, t2, n);
    PipeBarrier<PIPE_V>();
}

GEMV_INLINE void TwoProdVecScalar(
    LocalTensor<float> pHi, LocalTensor<float> pLo, LocalTensor<float> a, float b, LocalTensor<float> aHi,
    LocalTensor<float> aLo, LocalTensor<float> t1, LocalTensor<float> t2, uint32_t cnt)
{
    const int32_t n = static_cast<int32_t>(cnt);
    float bHi = 0.0F;
    float bLo = 0.0F;
    SplitF32Scalar(b, bHi, bLo);
    SplitF32Vec(aHi, aLo, a, t1, t2, n);

    Muls(pHi, a, b, n);
    PipeBarrier<PIPE_V>();
    Muls(pLo, aHi, bHi, n);
    PipeBarrier<PIPE_V>();
    Sub(pLo, pLo, pHi, n);
    PipeBarrier<PIPE_V>();
    Muls(t1, aHi, bLo, n);
    PipeBarrier<PIPE_V>();
    Add(pLo, pLo, t1, n);
    PipeBarrier<PIPE_V>();
    Muls(t1, aLo, bHi, n);
    PipeBarrier<PIPE_V>();
    Add(pLo, pLo, t1, n);
    PipeBarrier<PIPE_V>();
    Muls(t1, aLo, bLo, n);
    PipeBarrier<PIPE_V>();
    Add(pLo, pLo, t1, n);
    PipeBarrier<PIPE_V>();
}

GEMV_INLINE void TwoProdVecVec(
    LocalTensor<float> pHi, LocalTensor<float> pLo, LocalTensor<float> a, LocalTensor<float> b, LocalTensor<float> aHi,
    LocalTensor<float> aLo, LocalTensor<float> bHi, LocalTensor<float> bLo, LocalTensor<float> t1,
    LocalTensor<float> t2, uint32_t cnt)
{
    const int32_t n = static_cast<int32_t>(cnt);
    SplitF32Vec(aHi, aLo, a, t1, t2, n);
    SplitF32Vec(bHi, bLo, b, t1, t2, n);

    Mul(pHi, a, b, n);
    PipeBarrier<PIPE_V>();
    Mul(pLo, aHi, bHi, n);
    PipeBarrier<PIPE_V>();
    Sub(pLo, pLo, pHi, n);
    PipeBarrier<PIPE_V>();
    Mul(t1, aHi, bLo, n);
    PipeBarrier<PIPE_V>();
    Add(pLo, pLo, t1, n);
    PipeBarrier<PIPE_V>();
    Mul(t1, aLo, bHi, n);
    PipeBarrier<PIPE_V>();
    Add(pLo, pLo, t1, n);
    PipeBarrier<PIPE_V>();
    Mul(t1, aLo, bLo, n);
    PipeBarrier<PIPE_V>();
    Add(pLo, pLo, t1, n);
    PipeBarrier<PIPE_V>();
}

template <typename TIn, typename TOut>
class GemvBatchedHpKernel {
public:
    GEMV_INLINE void Process(
        GM_ADDR aArray, GM_ADDR xArray, GM_ADDR yArray, const GemvBatchedTilingData& tiling, TPipe* pipe)
    {
        blockIdx_ = static_cast<uint32_t>(GetBlockIdx());
        if (tiling.usedCoreNum == 0U || blockIdx_ >= tiling.usedCoreNum || tiling.batchCount == 0U ||
            tiling.tilesPerBatch == 0U) {
            return;
        }
        tiling_ = tiling;
        isOpN_ = (tiling_.trans == GEMV_BATCHED_TRANS_N);
        yDim_ = isOpN_ ? tiling_.m : tiling_.n;
        betaZero_ = (tiling_.flags & GEMV_BATCHED_FLAG_BETA_ZERO) != 0U;
        geom_.Init(tiling_, isOpN_);

        aArrGm_.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(aArray), tiling_.batchCount);
        xArrGm_.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(xArray), tiling_.batchCount);
        yArrGm_.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(yArray), tiling_.batchCount);

        InitIoBuffers(pipe);
        InitDekkerBuffers(pipe);
        ev_.InitBasic(pipe);
        InitStoreMergeOffsets<TOut>(storeOffUb_, geom_.incy64, yDim_, ev_.vS, ev_.sV);

        const uint64_t totalTiles = static_cast<uint64_t>(tiling_.batchCount) * tiling_.tilesPerBatch;
        for (uint64_t tid = blockIdx_; tid < totalTiles; tid += tiling_.usedCoreNum) {
            ProcessTile(tid);
        }
    }

private:
    GEMV_INLINE void InitIoBuffers(TPipe* pipe)
    {
        pipe->InitBuffer(bufWin_, WIN_BYTES);
        pipe->InitBuffer(bufOff_, OFF_MAX_ELEMS * sizeof(uint32_t));
        pipe->InitBuffer(bufStoreOff_, GM_WIN_MAX_SPAN * sizeof(uint32_t));
        pipe->InitBuffer(bufPtr_, PTR_CHUNK * sizeof(uint64_t));
        pipe->InitBuffer(bufAIn_, (HP_R_TILE + HP_BUF_PAD_ELEMS) * sizeof(float));
        pipe->InitBuffer(bufXIn_, (HP_X_TILE + HP_BUF_PAD_ELEMS) * sizeof(float));
        if constexpr (!std::is_same<TIn, float>::value) {
            pipe->InitBuffer(bufA32_, (HP_R_TILE + HP_BUF_PAD_ELEMS) * sizeof(float));
            pipe->InitBuffer(bufX32_, (HP_X_TILE + HP_BUF_PAD_ELEMS) * sizeof(float));
        }
        pipe->InitBuffer(bufY_, (HP_ROW_TILE + HP_BUF_PAD_ELEMS) * sizeof(float));
        if constexpr (!std::is_same<TOut, float>::value) {
            pipe->InitBuffer(bufY32_, (HP_ROW_TILE + HP_BUF_PAD_ELEMS) * sizeof(float));
        }

        winInUb_ = bufWin_.Get<TIn>();
        winOutUb_ = bufWin_.Get<TOut>();
        offUb_ = bufOff_.Get<uint32_t>();
        storeOffUb_ = bufStoreOff_.Get<uint32_t>();
        ptrUb_ = bufPtr_.Get<uint64_t>();
        aInUb_ = bufAIn_.Get<TIn>();
        xInUb_ = bufXIn_.Get<TIn>();
        yUb_ = bufY_.Get<TOut>();
        if constexpr (std::is_same<TIn, float>::value) {
            a32Ub_ = aInUb_.template ReinterpretCast<float>();
            x32Ub_ = xInUb_.template ReinterpretCast<float>();
        } else {
            a32Ub_ = bufA32_.Get<float>();
            x32Ub_ = bufX32_.Get<float>();
        }
        if constexpr (std::is_same<TOut, float>::value) {
            y32Ub_ = yUb_.template ReinterpretCast<float>();
        } else {
            y32Ub_ = bufY32_.Get<float>();
        }
    }

    GEMV_INLINE void InitDekkerBuffers(TPipe* pipe)
    {
        pipe->InitBuffer(bufAccHi_, HP_ROW_TILE * sizeof(float));
        pipe->InitBuffer(bufAccLo_, HP_ROW_TILE * sizeof(float));
        pipe->InitBuffer(bufPHi_, HP_R_TILE * sizeof(float));
        pipe->InitBuffer(bufPLo_, HP_R_TILE * sizeof(float));
        pipe->InitBuffer(bufAHi_, HP_R_TILE * sizeof(float));
        pipe->InitBuffer(bufALo_, HP_R_TILE * sizeof(float));
        pipe->InitBuffer(bufBHi_, HP_R_TILE * sizeof(float));
        pipe->InitBuffer(bufBLo_, HP_R_TILE * sizeof(float));
        pipe->InitBuffer(bufT1_, HP_R_TILE * sizeof(float));
        pipe->InitBuffer(bufT2_, HP_R_TILE * sizeof(float));
        pipe->InitBuffer(bufT3_, HP_R_TILE * sizeof(float));
        pipe->InitBuffer(bufT4_, HP_R_TILE * sizeof(float));
        pipe->InitBuffer(bufLaneHi_, VEC_F32_ELEMS * sizeof(float));
        pipe->InitBuffer(bufLaneLo_, VEC_F32_ELEMS * sizeof(float));

        accHi_ = bufAccHi_.Get<float>();
        accLo_ = bufAccLo_.Get<float>();
        pHi_ = bufPHi_.Get<float>();
        pLo_ = bufPLo_.Get<float>();
        aHi_ = bufAHi_.Get<float>();
        aLo_ = bufALo_.Get<float>();
        bHi_ = bufBHi_.Get<float>();
        bLo_ = bufBLo_.Get<float>();
        t1_ = bufT1_.Get<float>();
        t2_ = bufT2_.Get<float>();
        t3_ = bufT3_.Get<float>();
        t4_ = bufT4_.Get<float>();
        laneHi_ = bufLaneHi_.Get<float>();
        laneLo_ = bufLaneLo_.Get<float>();
    }

    GEMV_INLINE void ProcessTile(uint64_t tid)
    {
        const uint32_t tpb = tiling_.tilesPerBatch;
        if (tpb == 0U) {
            return;
        }
        const uint32_t b = static_cast<uint32_t>(tid / tpb);
        const uint32_t t = static_cast<uint32_t>(tid % tpb);
        const uint32_t outBegin = static_cast<uint32_t>((static_cast<uint64_t>(t) * yDim_) / tpb);
        const uint32_t outEnd = static_cast<uint32_t>((static_cast<uint64_t>(t + 1U) * yDim_) / tpb);
        if (outBegin >= outEnd) {
            return;
        }

        DataCopyExtParams cpP{1U, static_cast<uint32_t>(sizeof(uint64_t)), 0U, 0U, 0U};
        DataCopyPadExtParams<uint64_t> noPadP{false, 0U, 0U, 0ULL};
        DataCopyPad(ptrUb_[0], aArrGm_[b], cpP, noPadP);
        DataCopyPad(ptrUb_[HP_PTR_X_SLOT], xArrGm_[b], cpP, noPadP);
        DataCopyPad(ptrUb_[HP_PTR_Y_SLOT], yArrGm_[b], cpP, noPadP);
        SyncHard<HardEvent::MTE2_S>(ev_.mte2S);
        const uint64_t aPtr = ptrUb_.GetValue(0);
        const uint64_t xPtr = ptrUb_.GetValue(HP_PTR_X_SLOT);
        const uint64_t yPtr = ptrUb_.GetValue(HP_PTR_Y_SLOT);
        SyncHard<HardEvent::S_MTE2>(ev_.sMte2);

        aGm_.SetGlobalBuffer(reinterpret_cast<__gm__ TIn*>(aPtr), geom_.spanA);
        xGm_.SetGlobalBuffer(reinterpret_cast<__gm__ TIn*>(xPtr), geom_.spanX);
        yGm_.SetGlobalBuffer(reinterpret_cast<__gm__ TOut*>(yPtr), geom_.spanY);

        if (isOpN_) {
            ProcessOpN(outBegin, outEnd);
        } else {
            ProcessOpT(outBegin, outEnd);
        }
    }

    GEMV_INLINE void ProcessOpN(uint32_t outBegin, uint32_t outEnd)
    {
        for (uint32_t rowStart = outBegin; rowStart < outEnd; rowStart += HP_ROW_TILE) {
            const uint32_t rCnt = (outEnd - rowStart < HP_ROW_TILE) ? (outEnd - rowStart) : HP_ROW_TILE;
            Duplicate(accHi_, 0.0F, static_cast<int32_t>(rCnt));
            Duplicate(accLo_, 0.0F, static_cast<int32_t>(rCnt));
            PipeBarrier<PIPE_V>();

            for (uint32_t xStart = 0U; xStart < tiling_.n; xStart += HP_X_TILE) {
                AccumulateOpNXTile(rowStart, rCnt, xStart);
            }
            FinalizeAndStoreTile(rowStart, rCnt);
        }
    }

    GEMV_INLINE void AccumulateOpNXTile(uint32_t rowStart, uint32_t rCnt, uint32_t xStart)
    {
        const uint32_t xCnt = (tiling_.n - xStart < HP_X_TILE) ? (tiling_.n - xStart) : HP_X_TILE;
        LoadVecFast<TIn>(
            xGm_, geom_.startOffX, geom_.incx64, xStart, xCnt, xInUb_, winInUb_, offUb_, ev_.mte2V0, ev_.vMte20);
        if constexpr (!std::is_same<TIn, float>::value) {
            CastToF32<TIn>(x32Ub_, xInUb_, xCnt);
        }
        SyncHard<HardEvent::MTE2_S>(ev_.mte2S);
        SyncHard<HardEvent::V_S>(ev_.vS);

        for (uint32_t c = 0U; c < xCnt; ++c) {
            const float xVal = x32Ub_.GetValue(c);
            CopyFlat1D<TIn>(aInUb_, aGm_, static_cast<uint64_t>(xStart + c) * geom_.uLda + rowStart, rCnt);
            SyncHard<HardEvent::MTE2_V>(ev_.mte2V0);
            if constexpr (!std::is_same<TIn, float>::value) {
                CastToF32<TIn>(a32Ub_, aInUb_, rCnt);
            }
            if constexpr (std::is_same<TIn, float>::value) {
                TwoProdVecScalar(pHi_, pLo_, a32Ub_, xVal, aHi_, aLo_, t1_, t2_, rCnt);
                TwoSumVec(accHi_, accLo_, pHi_, pLo_, true, t1_, t2_, t3_, t4_, rCnt);
            } else {
                Muls(pHi_, a32Ub_, xVal, static_cast<int32_t>(rCnt));
                PipeBarrier<PIPE_V>();
                TwoSumVec(accHi_, accLo_, pHi_, pLo_, false, t1_, t2_, t3_, t4_, rCnt);
            }
            SyncHard<HardEvent::V_MTE2>(ev_.vMte20);
        }
        SyncHard<HardEvent::S_MTE2>(ev_.sMte2);
        SyncHard<HardEvent::S_V>(ev_.sV);
        SyncHard<HardEvent::V_MTE2>(ev_.vMte20);
    }

    GEMV_INLINE void ProcessOpT(uint32_t outBegin, uint32_t outEnd)
    {
        for (uint32_t colStart = outBegin; colStart < outEnd; colStart += HP_OUT_BUF) {
            const uint32_t cCnt = (outEnd - colStart < HP_OUT_BUF) ? (outEnd - colStart) : HP_OUT_BUF;
            Duplicate(accHi_, 0.0F, static_cast<int32_t>(cCnt));
            Duplicate(accLo_, 0.0F, static_cast<int32_t>(cCnt));
            PipeBarrier<PIPE_V>();
            SyncHard<HardEvent::V_S>(ev_.vS);

            for (uint32_t rStart = 0U; rStart < tiling_.m; rStart += HP_R_TILE) {
                AccumulateOpTRTile(colStart, cCnt, rStart);
            }
            SyncHard<HardEvent::S_V>(ev_.sV);
            FinalizeAndStoreTile(colStart, cCnt);
        }
    }

    GEMV_INLINE void AccumulateOpTRTile(uint32_t colStart, uint32_t cCnt, uint32_t rStart)
    {
        const uint32_t rCnt = (tiling_.m - rStart < HP_R_TILE) ? (tiling_.m - rStart) : HP_R_TILE;
        const uint32_t rPadded = AlignUpU32(rCnt, VEC_F32_ELEMS);
        LoadVecFast<TIn>(
            xGm_, geom_.startOffX, geom_.incx64, rStart, rCnt, xInUb_, winInUb_, offUb_, ev_.mte2V0, ev_.vMte20);
        if constexpr (!std::is_same<TIn, float>::value) {
            CastToF32<TIn>(x32Ub_, xInUb_, rCnt);
        }
        ZeroTailFloats(x32Ub_, rCnt, rPadded);

        for (uint32_t c = 0U; c < cCnt; ++c) {
            AccumulateOpTCol(colStart + c, c, rStart, rCnt, rPadded);
        }
        SyncHard<HardEvent::V_MTE2>(ev_.vMte20);
    }

    GEMV_INLINE void AccumulateOpTCol(
        uint32_t colIdx, uint32_t localC, uint32_t rStart, uint32_t rCnt, uint32_t rPadded)
    {
        CopyFlat1D<TIn>(aInUb_, aGm_, static_cast<uint64_t>(colIdx) * geom_.uLda + rStart, rCnt);
        SyncHard<HardEvent::MTE2_V>(ev_.mte2V0);
        if constexpr (!std::is_same<TIn, float>::value) {
            CastToF32<TIn>(a32Ub_, aInUb_, rCnt);
        }
        ZeroTailFloats(a32Ub_, rCnt, rPadded);

        constexpr bool hasPLo = std::is_same<TIn, float>::value;
        if constexpr (hasPLo) {
            TwoProdVecVec(pHi_, pLo_, a32Ub_, x32Ub_, aHi_, aLo_, bHi_, bLo_, t1_, t2_, rPadded);
        } else {
            Mul(pHi_, a32Ub_, x32Ub_, static_cast<int32_t>(rPadded));
            PipeBarrier<PIPE_V>();
        }
        ReduceProductToAcc(localC, rPadded);
    }

    GEMV_INLINE void ReduceProductToAcc(uint32_t localC, uint32_t rPadded)
    {
        constexpr bool hasPLo = std::is_same<TIn, float>::value;
        Adds(laneHi_, pHi_, 0.0F, static_cast<int32_t>(VEC_F32_ELEMS));
        if constexpr (hasPLo) {
            Adds(laneLo_, pLo_, 0.0F, static_cast<int32_t>(VEC_F32_ELEMS));
        } else {
            Duplicate(laneLo_, 0.0F, static_cast<int32_t>(VEC_F32_ELEMS));
        }
        PipeBarrier<PIPE_V>();

        for (uint32_t off = VEC_F32_ELEMS; off < rPadded; off += VEC_F32_ELEMS) {
            TwoSumVec(laneHi_, laneLo_, pHi_[off], pLo_[off], hasPLo, t1_, t2_, t3_, t4_, VEC_F32_ELEMS);
        }
        TwoSumVec(
            laneHi_, laneLo_, laneHi_[HP_FOLD_STAGE_32], laneLo_[HP_FOLD_STAGE_32], true, t1_, t2_, t3_, t4_,
            HP_FOLD_STAGE_32);
        TwoSumVec(
            laneHi_, laneLo_, laneHi_[HP_FOLD_STAGE_16], laneLo_[HP_FOLD_STAGE_16], true, t1_, t2_, t3_, t4_,
            HP_FOLD_STAGE_16);
        TwoSumVec(
            laneHi_, laneLo_, laneHi_[BLK_F32_ELEMS], laneLo_[BLK_F32_ELEMS], true, t1_, t2_, t3_, t4_, BLK_F32_ELEMS);

        SyncHard<HardEvent::V_S>(ev_.vS);
        float curHi = accHi_.GetValue(localC);
        float curLo = accLo_.GetValue(localC);
        for (uint32_t k = 0U; k < BLK_F32_ELEMS; ++k) {
            TwoSumScalar(curHi, curLo, laneHi_.GetValue(k), laneLo_.GetValue(k));
        }
        accHi_.SetValue(localC, curHi);
        accLo_.SetValue(localC, curLo);
        SyncHard<HardEvent::S_V>(ev_.sV);
        SyncHard<HardEvent::V_MTE2>(ev_.vMte20);
    }

    GEMV_INLINE void FinalizeAndStoreTile(uint32_t outStart, uint32_t cnt)
    {
        TwoProdVecScalar(pHi_, pLo_, accHi_, tiling_.alpha, aHi_, aLo_, t1_, t2_, cnt);
        Muls(bHi_, accLo_, tiling_.alpha, static_cast<int32_t>(cnt));
        PipeBarrier<PIPE_V>();
        TwoSumVec(pHi_, pLo_, bHi_, bLo_, false, t1_, t2_, t3_, t4_, cnt);

        if (!betaZero_) {
            LoadVecFast<TOut>(
                yGm_, geom_.startOffY, geom_.incy64, outStart, cnt, yUb_, winOutUb_, offUb_, ev_.mte2V0, ev_.vMte20);
            if constexpr (!std::is_same<TOut, float>::value) {
                CastToF32<TOut>(y32Ub_, yUb_, cnt);
            }
            TwoProdVecScalar(bHi_, bLo_, y32Ub_, tiling_.beta, aHi_, aLo_, t1_, t2_, cnt);
            TwoSumVec(pHi_, pLo_, bHi_, bLo_, true, t1_, t2_, t3_, t4_, cnt);
            SyncHard<HardEvent::V_MTE2>(ev_.vMte20);
        }
        Add(pHi_, pHi_, pLo_, static_cast<int32_t>(cnt));
        PipeBarrier<PIPE_V>();

        if constexpr (std::is_same<TOut, float>::value) {
            StoreVecFast<float>(
                yGm_, geom_.startOffY, geom_.incy64, outStart, cnt, pHi_, winOutUb_, offUb_, storeOffUb_, ev_.mte2V0,
                ev_.vMte20, ev_.vMte30, ev_.mte3V0);
        } else {
            CastFromF32<TOut>(yUb_, pHi_, cnt);
            StoreVecFast<TOut>(
                yGm_, geom_.startOffY, geom_.incy64, outStart, cnt, yUb_, winOutUb_, offUb_, storeOffUb_, ev_.mte2V0,
                ev_.vMte20, ev_.vMte30, ev_.mte3V0);
        }
        SyncHard<HardEvent::V_MTE2>(ev_.vMte20);
    }

    GemvBatchedTilingData tiling_{};
    GemvBatchGeometry geom_{};
    GemvCoreEvents ev_{};
    GlobalTensor<uint64_t> aArrGm_;
    GlobalTensor<uint64_t> xArrGm_;
    GlobalTensor<uint64_t> yArrGm_;
    GlobalTensor<TIn> aGm_;
    GlobalTensor<TIn> xGm_;
    GlobalTensor<TOut> yGm_;
    TBuf<TPosition::VECCALC> bufWin_;
    TBuf<TPosition::VECCALC> bufOff_;
    TBuf<TPosition::VECCALC> bufStoreOff_;
    TBuf<TPosition::VECCALC> bufPtr_;
    TBuf<TPosition::VECCALC> bufAIn_;
    TBuf<TPosition::VECCALC> bufXIn_;
    TBuf<TPosition::VECCALC> bufA32_;
    TBuf<TPosition::VECCALC> bufX32_;
    TBuf<TPosition::VECCALC> bufY_;
    TBuf<TPosition::VECCALC> bufY32_;
    TBuf<TPosition::VECCALC> bufAccHi_;
    TBuf<TPosition::VECCALC> bufAccLo_;
    TBuf<TPosition::VECCALC> bufPHi_;
    TBuf<TPosition::VECCALC> bufPLo_;
    TBuf<TPosition::VECCALC> bufAHi_;
    TBuf<TPosition::VECCALC> bufALo_;
    TBuf<TPosition::VECCALC> bufBHi_;
    TBuf<TPosition::VECCALC> bufBLo_;
    TBuf<TPosition::VECCALC> bufT1_;
    TBuf<TPosition::VECCALC> bufT2_;
    TBuf<TPosition::VECCALC> bufT3_;
    TBuf<TPosition::VECCALC> bufT4_;
    TBuf<TPosition::VECCALC> bufLaneHi_;
    TBuf<TPosition::VECCALC> bufLaneLo_;
    LocalTensor<TIn> winInUb_;
    LocalTensor<TOut> winOutUb_;
    LocalTensor<uint32_t> offUb_;
    LocalTensor<uint32_t> storeOffUb_;
    LocalTensor<uint64_t> ptrUb_;
    LocalTensor<TIn> aInUb_;
    LocalTensor<TIn> xInUb_;
    LocalTensor<float> a32Ub_;
    LocalTensor<float> x32Ub_;
    LocalTensor<TOut> yUb_;
    LocalTensor<float> y32Ub_;
    LocalTensor<float> accHi_;
    LocalTensor<float> accLo_;
    LocalTensor<float> pHi_;
    LocalTensor<float> pLo_;
    LocalTensor<float> aHi_;
    LocalTensor<float> aLo_;
    LocalTensor<float> bHi_;
    LocalTensor<float> bLo_;
    LocalTensor<float> t1_;
    LocalTensor<float> t2_;
    LocalTensor<float> t3_;
    LocalTensor<float> t4_;
    LocalTensor<float> laneHi_;
    LocalTensor<float> laneLo_;
    uint32_t blockIdx_ = 0U;
    uint32_t yDim_ = 0U;
    bool isOpN_ = false;
    bool betaZero_ = false;
};

} // namespace

// ============================================================================
// Scale-only entry points (3 output dtypes: float, half, bfloat16_t)
// ============================================================================
extern "C" __global__ __aicore__ void gemv_batched_scale_f32_kernel(GM_ADDR yArray, GemvBatchedTilingData tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    GemvBatchedScaleKernel<float> op;
    op.Process(yArray, tiling, &pipe);
}

extern "C" __global__ __aicore__ void gemv_batched_scale_f16_kernel(GM_ADDR yArray, GemvBatchedTilingData tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    GemvBatchedScaleKernel<half> op;
    op.Process(yArray, tiling, &pipe);
}

extern "C" __global__ __aicore__ void gemv_batched_scale_bf16_kernel(GM_ADDR yArray, GemvBatchedTilingData tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    GemvBatchedScaleKernel<bfloat16_t> op;
    op.Process(yArray, tiling, &pipe);
}

aclError gemv_batched_scale_kernel_do(
    uint8_t* yArray, const GemvBatchedTilingData& tiling, uint32_t numBlocks, void* stream)
{
    switch (tiling.dtype) {
        case GEMV_BATCHED_DTYPE_HSH:
            gemv_batched_scale_f16_kernel<<<numBlocks, nullptr, stream>>>(yArray, tiling);
            break;
        case GEMV_BATCHED_DTYPE_TST:
            gemv_batched_scale_bf16_kernel<<<numBlocks, nullptr, stream>>>(yArray, tiling);
            break;
        default:
            gemv_batched_scale_f32_kernel<<<numBlocks, nullptr, stream>>>(yArray, tiling);
            break;
    }
    return aclrtGetLastError(ACL_RT_THREAD_LEVEL);
}

// ============================================================================
// Trans=N & High-Precision entry points (5 variants each)
// ============================================================================
DEFINE_GEMV_BATCHED_5_KERNELS(gemv_batched_n, GemvBatchedNKernel)
DEFINE_GEMV_BATCHED_5_KERNELS(gemv_batched_hp, GemvBatchedHpKernel)
