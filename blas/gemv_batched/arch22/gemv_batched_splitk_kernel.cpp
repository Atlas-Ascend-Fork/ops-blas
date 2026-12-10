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
 * \file gemv_batched_splitk_kernel.cpp
 * \brief Ascend C Split-K Trans=N kernels (general and lean small-M) for arch22 aclblasGemvBatched.
 */

#include "gemv_batched_kernel_common.h"

using namespace AscendC;
using namespace gemv_batched_arch22;

namespace {

constexpr uint32_t SK_PTR_X_SLOT = 8U;
constexpr uint32_t SK_PTR_Y_SLOT = 16U;
constexpr uint32_t SK_TINY_M_MAX = 32U;
constexpr uint32_t SK_TINY_M_GATHER_OFF = 3072U;
constexpr uint32_t SK_TINY_M_DELTA_OFF = 1024U;
constexpr uint32_t SK_GENERAL_MAX_COL_TILE = 64U;
constexpr uint32_t SK_SMALL_MAX_M = 256U;

GEMV_INLINE uint32_t SafeModU32(uint32_t num, uint32_t den) { return (den == 0U) ? 0U : (num % den); }

GEMV_INLINE uint32_t SplitRangeBound(uint32_t idx, uint32_t total, uint32_t splits)
{
    if (splits == 0U) {
        return 0U;
    }
    return static_cast<uint32_t>((static_cast<uint64_t>(idx) * total) / splits);
}

GEMV_INLINE void TreeFoldRows(LocalTensor<float> buf, uint32_t count, uint32_t rowStride)
{
    uint32_t active = count;
    while (active > 1U) {
        const uint32_t half = (active + 1U) >> 1U;
        const uint32_t fold = active - half;
        Add(buf[0U], buf[0U], buf[half * rowStride], static_cast<int32_t>(fold * rowStride));
        PipeBarrier<PIPE_V>();
        active = half;
    }
}

template <typename TIn, typename TOut>
class SplitKBase {
protected:
    GEMV_INLINE SplitKBase() {}

    GEMV_INLINE bool InitSplitKState(GM_ADDR workspace, const GemvBatchedTilingData& tiling, TPipe* pipe)
    {
        tiling_ = tiling;
        kSplits_ = tiling.tilesPerBatch;
        m_ = tiling.m;
        n_ = tiling.n;
        if (kSplits_ == 0U || m_ == 0U || n_ == 0U || tiling.batchCount == 0U) {
            return false;
        }
        mAligned16_ = AlignUpU32(m_, BLK_F16_ELEMS);
        betaZero_ = (tiling.flags & GEMV_BATCHED_FLAG_BETA_ZERO) != 0U;
        geom_.Init(tiling, true);

        const uint32_t blockIdx = static_cast<uint32_t>(GetBlockIdx());
        b_ = SafeDivU32(blockIdx, kSplits_);
        s_ = SafeModU32(blockIdx, kSplits_);

        wsGm_.SetGlobalBuffer(
            reinterpret_cast<__gm__ float*>(workspace),
            static_cast<uint64_t>(tiling.batchCount) * kSplits_ * mAligned16_);
        ev_.InitPingPong(pipe);
        ev_.InitMte3S(pipe);
        return true;
    }

    GEMV_INLINE void InitSplitKMatBufs(
        TPipe* pipe, uint32_t accElems, TBuf<TPosition::VECCALC>& bAIn, TBuf<TPosition::VECCALC>& bA32,
        TBuf<TPosition::VECCALC>& bAcc, TBuf<TPosition::VECCALC>& bXIn, TBuf<TPosition::VECCALC>& bX32)
    {
        pipe->InitBuffer(bAIn, PING_PONG_SLOTS * SK_SLOT_ELEMS * sizeof(TIn));
        pipe->InitBuffer(bAcc, accElems * sizeof(float));
        pipe->InitBuffer(bXIn, SK_X_TILE * sizeof(TIn));
        aInAll_ = bAIn.Get<TIn>();
        accUb_ = bAcc.Get<float>();
        xInUb_ = bXIn.Get<TIn>();
        if constexpr (!std::is_same<TIn, float>::value) {
            pipe->InitBuffer(bA32, SK_SLOT_ELEMS * sizeof(float));
            pipe->InitBuffer(bX32, SK_X_TILE * sizeof(float));
            a32Ub_ = bA32.Get<float>();
            x32Ub_ = bX32.Get<float>();
        }
    }

    GEMV_INLINE void InitSplitKOutBufs(
        TPipe* pipe, uint32_t yElems, TBuf<TPosition::VECCALC>& bSums, TBuf<TPosition::VECCALC>& bY,
        TBuf<TPosition::VECCALC>& bY32)
    {
        pipe->InitBuffer(bSums, REDUCE_SUMS_BUF_ELEMS * sizeof(float));
        pipe->InitBuffer(bY, yElems * sizeof(float));
        sumsUb_ = bSums.Get<float>();
        yUb_ = bY.Get<TOut>();
        if constexpr (!std::is_same<TOut, float>::value) {
            pipe->InitBuffer(bY32, yElems * sizeof(float));
            y32Ub_ = bY32.Get<float>();
        }
    }

    GEMV_INLINE void InitSplitKAuxBufs(
        TPipe* pipe, TBuf<TPosition::VECCALC>& bWin, TBuf<TPosition::VECCALC>& bOff,
        TBuf<TPosition::VECCALC>& bStoreOff, TBuf<TPosition::VECCALC>& bPtr)
    {
        pipe->InitBuffer(bWin, WIN_BYTES);
        pipe->InitBuffer(bOff, OFF_MAX_ELEMS * sizeof(uint32_t));
        pipe->InitBuffer(bStoreOff, GM_WIN_MAX_SPAN * sizeof(uint32_t));
        pipe->InitBuffer(bPtr, PTR_CHUNK * sizeof(uint64_t));
        winIn_ = bWin.Get<TIn>();
        winOut_ = bWin.Get<TOut>();
        offUb_ = bOff.Get<uint32_t>();
        storeOffUb_ = bStoreOff.Get<uint32_t>();
        ptrUb_ = bPtr.Get<uint64_t>();
    }

    GEMV_INLINE void FinishSplitKInit(GM_ADDR aArray, GM_ADDR xArray, GM_ADDR yArray)
    {
        LoadBatchPtrs(aArray, xArray, yArray);
        Duplicate(accUb_, 0.0F, static_cast<int32_t>(mAligned16_));
        PipeBarrier<PIPE_V>();
    }

    GEMV_INLINE void LoadBatchPtrs(GM_ADDR aArray, GM_ADDR xArray, GM_ADDR yArray)
    {
        GlobalTensor<uint64_t> aArrayGm;
        GlobalTensor<uint64_t> xArrayGm;
        GlobalTensor<uint64_t> yArrayGm;
        aArrayGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(aArray), tiling_.batchCount);
        xArrayGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(xArray), tiling_.batchCount);
        yArrayGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(yArray), tiling_.batchCount);

        DataCopyExtParams cpP{1U, static_cast<uint32_t>(sizeof(uint64_t)), 0U, 0U, 0U};
        DataCopyPadExtParams<uint64_t> noPadP{false, 0U, 0U, 0ULL};
        DataCopyPad(ptrUb_[0], aArrayGm[b_], cpP, noPadP);
        DataCopyPad(ptrUb_[SK_PTR_X_SLOT], xArrayGm[b_], cpP, noPadP);
        DataCopyPad(ptrUb_[SK_PTR_Y_SLOT], yArrayGm[b_], cpP, noPadP);
        SyncHard<HardEvent::MTE2_S>(ev_.mte2S);
        const uint64_t aPtr = ptrUb_.GetValue(0);
        const uint64_t xPtr = ptrUb_.GetValue(SK_PTR_X_SLOT);
        const uint64_t yPtr = ptrUb_.GetValue(SK_PTR_Y_SLOT);
        SyncHard<HardEvent::S_MTE2>(ev_.sMte2);

        aGm_.SetGlobalBuffer(reinterpret_cast<__gm__ TIn*>(aPtr), geom_.spanA);
        xGm_.SetGlobalBuffer(reinterpret_cast<__gm__ TIn*>(xPtr), geom_.spanX);
        yGm_.SetGlobalBuffer(reinterpret_cast<__gm__ TOut*>(yPtr), geom_.spanY);
    }

    GEMV_INLINE LocalTensor<float> LoadXTile(uint32_t xStart, uint32_t xCnt)
    {
        LoadVecFast<TIn>(
            xGm_, geom_.startOffX, geom_.incx64, xStart, xCnt, xInUb_, winIn_, offUb_, ev_.mte2V2, ev_.vMte22);
        if constexpr (std::is_same<TIn, float>::value) {
            return xInUb_.template ReinterpretCast<float>();
        } else {
            CastToF32<TIn>(x32Ub_, xInUb_, xCnt);
            return x32Ub_;
        }
    }

    GEMV_INLINE void PrefetchNextSlot(
        uint32_t xStart, uint32_t xCnt, uint32_t cOff, uint32_t colTile, uint32_t nextSlot, uint32_t rowStride)
    {
        const uint32_t nextOff = cOff + colTile;
        if (nextOff >= xCnt) {
            return;
        }
        const uint32_t nextCols = (xCnt - nextOff < colTile) ? (xCnt - nextOff) : colTile;
        const event_t nxtMte2V = (nextSlot == 0U) ? ev_.mte2V0 : ev_.mte2V1;
        const event_t nxtVMte2 = (nextSlot == 0U) ? ev_.vMte20 : ev_.vMte21;
        if (cOff >= colTile) {
            WaitFlag<HardEvent::V_MTE2>(nxtVMte2);
        }
        CopyMatrixTile2D<TIn>(
            aInAll_[nextSlot * SK_SLOT_ELEMS], aGm_, static_cast<uint64_t>(xStart + nextOff) * geom_.uLda, m_, nextCols,
            geom_.uLda, rowStride);
        SetFlag<HardEvent::MTE2_V>(nxtMte2V);
    }

    GEMV_INLINE LocalTensor<float> PrepareSlotF32(
        uint32_t slot, uint32_t cCnt, uint32_t xCnt, uint32_t nextOff, uint32_t colTile, uint32_t rowStride)
    {
        const event_t curMte2V = (slot == 0U) ? ev_.mte2V0 : ev_.mte2V1;
        const event_t curVMte2 = (slot == 0U) ? ev_.vMte20 : ev_.vMte21;
        WaitFlag<HardEvent::MTE2_V>(curMte2V);
        LocalTensor<TIn> aSlotIn = aInAll_[slot * SK_SLOT_ELEMS];
        if constexpr (std::is_same<TIn, float>::value) {
            return aSlotIn.template ReinterpretCast<float>();
        } else {
            Cast(a32Ub_, aSlotIn, RoundMode::CAST_NONE, cCnt * rowStride);
            PipeBarrier<PIPE_V>();
            if (nextOff + colTile < xCnt) {
                SetFlag<HardEvent::V_MTE2>(curVMte2);
            }
            return a32Ub_;
        }
    }

    GEMV_INLINE void ReleaseFloatSlot(uint32_t slot, uint32_t xCnt, uint32_t nextOff, uint32_t colTile)
    {
        if constexpr (std::is_same<TIn, float>::value) {
            if (nextOff + colTile < xCnt) {
                SetFlag<HardEvent::V_MTE2>((slot == 0U) ? ev_.vMte20 : ev_.vMte21);
            }
        }
    }

    GEMV_INLINE void PublishPartialAndComputeReduceRange(uint32_t& rBegin, uint32_t& rEnd)
    {
        constexpr uint32_t outAlign = AlignElems<TOut>();
        SyncHard<HardEvent::V_MTE3>(ev_.vMte30);
        const uint64_t wsOff = static_cast<uint64_t>(b_ * kSplits_ + s_) * mAligned16_;
        DataCopyParams cpWsOut{1U, static_cast<uint16_t>(mAligned16_ / BLK_F32_ELEMS), 0U, 0U};
        DataCopy(wsGm_[wsOff], accUb_, cpWsOut);
        SyncHard<HardEvent::MTE3_S>(ev_.mte3S);

        SyncAll();

        const uint32_t mGroups = SafeDivU32(m_ + outAlign - 1U, outAlign);
        const uint32_t gStart = SplitRangeBound(s_, mGroups, kSplits_);
        const uint32_t gEnd = SplitRangeBound(s_ + 1U, mGroups, kSplits_);
        rBegin = gStart * outAlign;
        const uint32_t rawREnd = gEnd * outAlign;
        rEnd = (rawREnd < m_) ? rawREnd : m_;
    }

    GemvBatchedTilingData tiling_;
    GemvBatchGeometry geom_;
    GemvCoreEvents ev_;
    uint32_t b_;
    uint32_t s_;
    uint32_t kSplits_;
    uint32_t m_;
    uint32_t n_;
    uint32_t mAligned16_;
    bool betaZero_;

    GlobalTensor<TIn> aGm_;
    GlobalTensor<TIn> xGm_;
    GlobalTensor<TOut> yGm_;
    GlobalTensor<float> wsGm_;

    LocalTensor<TIn> aInAll_;
    LocalTensor<float> a32Ub_;
    LocalTensor<float> accUb_;
    LocalTensor<TIn> xInUb_;
    LocalTensor<float> x32Ub_;
    LocalTensor<float> sumsUb_;
    LocalTensor<TOut> yUb_;
    LocalTensor<float> y32Ub_;
    LocalTensor<TIn> winIn_;
    LocalTensor<TOut> winOut_;
    LocalTensor<uint32_t> offUb_;
    LocalTensor<uint32_t> storeOffUb_;
    LocalTensor<uint64_t> ptrUb_;
};

#define INIT_SPLITK_TBUFS(pipePtr, accE, yE, aArr, xArr, yArr)                \
    TBuf<TPosition::VECCALC> bAIn;                                            \
    TBuf<TPosition::VECCALC> bA32;                                            \
    TBuf<TPosition::VECCALC> bAcc;                                            \
    TBuf<TPosition::VECCALC> bXIn;                                            \
    TBuf<TPosition::VECCALC> bX32;                                            \
    TBuf<TPosition::VECCALC> bSums;                                           \
    TBuf<TPosition::VECCALC> bY;                                              \
    TBuf<TPosition::VECCALC> bY32;                                            \
    TBuf<TPosition::VECCALC> bWin;                                            \
    TBuf<TPosition::VECCALC> bOff;                                            \
    TBuf<TPosition::VECCALC> bStoreOff;                                       \
    TBuf<TPosition::VECCALC> bPtr;                                            \
    this->InitSplitKMatBufs((pipePtr), (accE), bAIn, bA32, bAcc, bXIn, bX32); \
    this->InitSplitKOutBufs((pipePtr), (yE), bSums, bY, bY32);                \
    this->InitSplitKAuxBufs((pipePtr), bWin, bOff, bStoreOff, bPtr);          \
    this->FinishSplitKInit((aArr), (xArr), (yArr))

// ============================================================================
// Kernel 2B: General Split-K for Trans=N (small batchCount, large n, m <= 4096)
// ============================================================================
template <typename TIn, typename TOut>
class GemvBatchedNSplitKKernel : private SplitKBase<TIn, TOut> {
public:
    GEMV_INLINE GemvBatchedNSplitKKernel() {}

    GEMV_INLINE void Process(
        GM_ADDR aArray, GM_ADDR xArray, GM_ADDR yArray, GM_ADDR workspace, const GemvBatchedTilingData& tiling,
        TPipe* pipe)
    {
        if (!this->InitSplitKState(workspace, tiling, pipe)) {
            return;
        }
        INIT_SPLITK_TBUFS(pipe, SK_MAX_M, SK_RED_TILE, aArray, xArray, yArray);
        const uint32_t cBegin = SplitRangeBound(this->s_, this->n_, this->kSplits_);
        const uint32_t cEnd = SplitRangeBound(this->s_ + 1U, this->n_, this->kSplits_);
        if (cBegin < cEnd) {
            if (this->m_ <= SK_TINY_M_MAX) {
                ComputePhase1TinyM(cBegin, cEnd);
            } else {
                ComputePhase1General(cBegin, cEnd);
            }
        }
        uint32_t rBegin = 0U;
        uint32_t rEnd = 0U;
        this->PublishPartialAndComputeReduceRange(rBegin, rEnd);
        if (rBegin < rEnd) {
            ReducePhase2(rBegin, rEnd);
        }
    }

private:
    GEMV_INLINE void ComputeTinyMChunk(LocalTensor<float> x32, LocalTensor<float> row32, uint32_t cCnt)
    {
        if (this->m_ == 1U) {
            if constexpr (std::is_same<TIn, float>::value) {
                Mul(row32, this->aInAll_.template ReinterpretCast<float>(), x32, static_cast<int32_t>(cCnt));
            } else {
                CastToF32<TIn>(this->a32Ub_, this->aInAll_, cCnt);
                Mul(row32, this->a32Ub_, x32, static_cast<int32_t>(cCnt));
            }
            PipeBarrier<PIPE_V>();
            FoldVecTo64(this->sumsUb_, row32, cCnt);
            return;
        }
        BuildLinearByteOffsets(this->offUb_, 0, static_cast<int32_t>(this->m_ * sizeof(TIn)), cCnt);
        for (uint32_t r = 0U; r < this->m_; ++r) {
            if constexpr (std::is_same<TIn, float>::value) {
                VecGatherBase<float>(
                    row32, this->aInAll_.template ReinterpretCast<float>(), this->offUb_, r * sizeof(float), cCnt);
            } else {
                LocalTensor<TIn> gathered = this->winIn_[SK_TINY_M_GATHER_OFF];
                VecGatherBase<TIn>(gathered, this->aInAll_, this->offUb_, r * sizeof(TIn), cCnt);
                CastToF32<TIn>(row32, gathered, cCnt);
            }
            Mul(row32, row32, x32, static_cast<int32_t>(cCnt));
            PipeBarrier<PIPE_V>();
            FoldVecTo64(this->sumsUb_[r * VEC_F32_ELEMS], row32, cCnt);
        }
    }

    GEMV_INLINE void ComputePhase1TinyM(uint32_t cBegin, uint32_t cEnd)
    {
        const uint32_t maxColsA = SafeDivU32(PING_PONG_SLOTS * SK_SLOT_ELEMS, this->m_);
        const uint32_t colChunk = (maxColsA < SK_X_TILE) ? maxColsA : SK_X_TILE;
        const uint32_t safeChunk = (colChunk < OFF_MAX_ELEMS) ? colChunk : OFF_MAX_ELEMS;
        if (safeChunk == 0U) {
            return;
        }
        LocalTensor<float> winF32 = this->winIn_.template ReinterpretCast<float>();
        LocalTensor<float> row32 = winF32[0U];
        LocalTensor<float> deltaUb = winF32[SK_TINY_M_DELTA_OFF];

        for (uint32_t cStart = cBegin; cStart < cEnd; cStart += safeChunk) {
            const uint32_t cCnt = (cEnd - cStart < safeChunk) ? (cEnd - cStart) : safeChunk;
            LocalTensor<float> x32 = this->LoadXTile(cStart, cCnt);
            CopyFlat1D<TIn>(this->aInAll_, this->aGm_, static_cast<uint64_t>(cStart) * this->m_, cCnt * this->m_);
            SyncHard<HardEvent::MTE2_V>(this->ev_.mte2V2);
            ComputeTinyMChunk(x32, row32, cCnt);
            WholeReduceSum(
                deltaUb, this->sumsUb_, static_cast<int32_t>(VEC_F32_ELEMS), static_cast<int32_t>(this->m_), 1, 1,
                static_cast<int32_t>(VEC_REPEAT_BLK_STRIDE));
            PipeBarrier<PIPE_V>();
            Add(this->accUb_, this->accUb_, deltaUb, static_cast<int32_t>(this->m_));
            PipeBarrier<PIPE_V>();
            SyncHard<HardEvent::V_MTE2>(this->ev_.vMte22);
        }
    }

    GEMV_INLINE void ProcessGeneralXTile(
        LocalTensor<float> x32, uint32_t xStart, uint32_t xCnt, uint32_t colTile, uint32_t rowsAligned)
    {
        uint32_t slot = 0U;
        const uint32_t firstCols = (xCnt < colTile) ? xCnt : colTile;
        CopyMatrixTile2D<TIn>(
            this->aInAll_[0], this->aGm_, static_cast<uint64_t>(xStart) * this->geom_.uLda, this->m_, firstCols,
            this->geom_.uLda, rowsAligned);
        SetFlag<HardEvent::MTE2_V>(this->ev_.mte2V0);

        for (uint32_t cOff = 0U; cOff < xCnt; cOff += colTile) {
            const uint32_t cCnt = (xCnt - cOff < colTile) ? (xCnt - cOff) : colTile;
            const uint32_t nextOff = cOff + colTile;
            const uint32_t nextSlot = 1U - slot;
            this->PrefetchNextSlot(xStart, xCnt, cOff, colTile, nextSlot, rowsAligned);
            LocalTensor<float> aCur = this->PrepareSlotF32(slot, cCnt, xCnt, nextOff, colTile, rowsAligned);
            for (uint32_t c = 0U; c < cCnt; ++c) {
                Axpy(this->accUb_, aCur[c * rowsAligned], x32.GetValue(cOff + c), static_cast<int32_t>(this->m_));
                PipeBarrier<PIPE_V>();
            }
            this->ReleaseFloatSlot(slot, xCnt, nextOff, colTile);
            slot = nextSlot;
        }
    }

    GEMV_INLINE void ComputePhase1General(uint32_t cBegin, uint32_t cEnd)
    {
        constexpr uint32_t aElems = AlignElems<TIn>();
        const uint32_t rowsAligned = AlignUpU32(this->m_, aElems);
        const uint32_t rawColCap = SafeDivU32(SK_SLOT_ELEMS, rowsAligned);
        const uint32_t colTile =
            (rawColCap > 0U) ? ((rawColCap < SK_GENERAL_MAX_COL_TILE) ? rawColCap : SK_GENERAL_MAX_COL_TILE) : 1U;

        for (uint32_t xStart = cBegin; xStart < cEnd; xStart += SK_X_TILE) {
            const uint32_t xCnt = (cEnd - xStart < SK_X_TILE) ? (cEnd - xStart) : SK_X_TILE;
            LocalTensor<float> x32 = this->LoadXTile(xStart, xCnt);
            SyncHard<HardEvent::MTE2_S>(this->ev_.mte2S);
            SyncHard<HardEvent::V_S>(this->ev_.vS);
            ProcessGeneralXTile(x32, xStart, xCnt, colTile, rowsAligned);
            SyncHard<HardEvent::S_MTE2>(this->ev_.sMte2);
            SyncHard<HardEvent::S_V>(this->ev_.sV);
            SyncHard<HardEvent::V_MTE2>(this->ev_.vMte22);
        }
    }

    GEMV_INLINE void LoadWorkspaceChunkGeneral(
        uint64_t wsOff, uint32_t kCnt, uint32_t rStart, uint32_t rCnt, uint32_t rAligned8)
    {
        if (((this->mAligned16_ - rAligned8) / BLK_F32_ELEMS) < MAX_DATACOPY_STRIDE_BLKS &&
            (rStart % BLK_F32_ELEMS) == 0U) {
            DataCopyParams cpIn{
                static_cast<uint16_t>(kCnt), static_cast<uint16_t>(rAligned8 / BLK_F32_ELEMS),
                static_cast<uint16_t>((this->mAligned16_ - rAligned8) / BLK_F32_ELEMS), 0U};
            DataCopy(this->sumsUb_, this->wsGm_[wsOff], cpIn);
        } else {
            DataCopyExtParams cpIn{
                static_cast<uint16_t>(kCnt), static_cast<uint32_t>(rCnt * sizeof(float)),
                static_cast<uint32_t>((this->mAligned16_ - rCnt) * sizeof(float)), 0U, 0U};
            DataCopyPadExtParams<float> noPad{false, 0U, 0U, 0.0F};
            DataCopyPad(this->sumsUb_, this->wsGm_[wsOff], cpIn, noPad);
        }
    }

    GEMV_INLINE void ReduceTileGeneral(uint32_t rStart, uint32_t rCnt)
    {
        const uint32_t rAligned8 = AlignUpU32(rCnt, BLK_F32_ELEMS);
        Duplicate(this->accUb_, 0.0F, static_cast<int32_t>(rAligned8));
        PipeBarrier<PIPE_V>();

        const uint32_t rawKBatch = SafeDivU32(REDUCE_SUMS_BUF_ELEMS, rAligned8);
        const uint32_t maxKBatch = (rawKBatch > 0U) ? rawKBatch : 1U;
        const uint64_t baseBatchWs = static_cast<uint64_t>(this->b_ * this->kSplits_) * this->mAligned16_ + rStart;
        for (uint32_t k0 = 0U; k0 < this->kSplits_; k0 += maxKBatch) {
            const uint32_t kCnt = (this->kSplits_ - k0 < maxKBatch) ? (this->kSplits_ - k0) : maxKBatch;
            LoadWorkspaceChunkGeneral(
                baseBatchWs + static_cast<uint64_t>(k0) * this->mAligned16_, kCnt, rStart, rCnt, rAligned8);
            SyncHard<HardEvent::MTE2_V>(this->ev_.mte2V2);
            for (uint32_t j = 0U; j < kCnt; ++j) {
                Add(this->accUb_, this->accUb_, this->sumsUb_[j * rAligned8], static_cast<int32_t>(rCnt));
                PipeBarrier<PIPE_V>();
            }
            SyncHard<HardEvent::V_MTE2>(this->ev_.vMte22);
        }

        ScaleAddBetaAndCast<TOut>(
            this->accUb_, this->yGm_, this->geom_.startOffY, this->geom_.incy64, rStart, rCnt, this->tiling_.alpha,
            this->tiling_.beta, this->betaZero_, this->yUb_, this->y32Ub_, this->winOut_, this->offUb_,
            this->ev_.mte2V2, this->ev_.vMte22);
        LocalTensor<TOut> storeSrc =
            std::is_same<TOut, float>::value ? this->accUb_.template ReinterpretCast<TOut>() : this->yUb_;
        StoreVecFast<TOut>(
            this->yGm_, this->geom_.startOffY, this->geom_.incy64, rStart, rCnt, storeSrc, this->winOut_, this->offUb_,
            this->storeOffUb_, this->ev_.mte2V2, this->ev_.vMte22, this->ev_.vMte30, this->ev_.mte3V0);
    }

    GEMV_INLINE void ReducePhase2(uint32_t rBegin, uint32_t rEnd)
    {
        const uint32_t maxRed = (rEnd - rBegin < SK_RED_TILE) ? (rEnd - rBegin) : SK_RED_TILE;
        InitStoreMergeOffsets<TOut>(this->storeOffUb_, this->geom_.incy64, maxRed, this->ev_.vS, this->ev_.sV);
        for (uint32_t rStart = rBegin; rStart < rEnd; rStart += SK_RED_TILE) {
            const uint32_t rCnt = (rEnd - rStart < SK_RED_TILE) ? (rEnd - rStart) : SK_RED_TILE;
            ReduceTileGeneral(rStart, rCnt);
        }
    }
};

// ============================================================================
// Kernel 2B2: Dedicated Lean Split-K for Trans=N (32 < m <= 256, tiny I-cache)
// ============================================================================
template <typename TIn, typename TOut>
class GemvBatchedNSplitKSmallKernel : private SplitKBase<TIn, TOut> {
public:
    GEMV_INLINE GemvBatchedNSplitKSmallKernel() {}

    GEMV_INLINE void Process(
        GM_ADDR aArray, GM_ADDR xArray, GM_ADDR yArray, GM_ADDR workspace, const GemvBatchedTilingData& tiling,
        TPipe* pipe)
    {
        if (!this->InitSplitKState(workspace, tiling, pipe)) {
            return;
        }
        INIT_SPLITK_TBUFS(pipe, SK_SMALL_MAX_M, SK_SMALL_MAX_M, aArray, xArray, yArray);
        const uint32_t cBegin = SplitRangeBound(this->s_, this->n_, this->kSplits_);
        const uint32_t cEnd = SplitRangeBound(this->s_ + 1U, this->n_, this->kSplits_);
        if (cBegin < cEnd) {
            ComputePhase1Small(cBegin, cEnd);
        }
        uint32_t rBegin = 0U;
        uint32_t rEnd = 0U;
        this->PublishPartialAndComputeReduceRange(rBegin, rEnd);
        if (rBegin < rEnd) {
            ReducePhase2Small(rBegin, rEnd);
        }
    }

private:
    GEMV_INLINE void ProcessSmallXTile(
        LocalTensor<float> x32, uint32_t xStart, uint32_t xCnt, uint32_t colTile, uint32_t rowsStride)
    {
        const uint8_t repStride = static_cast<uint8_t>(rowsStride / BLK_F32_ELEMS);
        const BinaryRepeatParams mulParams(1U, 1U, 0U, repStride, repStride, 1U);
        const uint32_t rSlices = rowsStride / VEC_F32_ELEMS;

        uint32_t slot = 0U;
        const uint32_t firstCols = (xCnt < colTile) ? xCnt : colTile;
        CopyMatrixTile2D<TIn>(
            this->aInAll_[0], this->aGm_, static_cast<uint64_t>(xStart) * this->geom_.uLda, this->m_, firstCols,
            this->geom_.uLda, rowsStride);
        SetFlag<HardEvent::MTE2_V>(this->ev_.mte2V0);

        for (uint32_t cOff = 0U; cOff < xCnt; cOff += colTile) {
            const uint32_t cCnt = (xCnt - cOff < colTile) ? (xCnt - cOff) : colTile;
            const uint32_t nextOff = cOff + colTile;
            const uint32_t nextSlot = 1U - slot;
            this->PrefetchNextSlot(xStart, xCnt, cOff, colTile, nextSlot, rowsStride);

            Brcb(
                this->sumsUb_, x32[cOff], static_cast<uint8_t>((cCnt + BLK_F32_MASK) / BLK_F32_ELEMS),
                BrcbRepeatParams(1U, static_cast<uint16_t>(VEC_REPEAT_BLK_STRIDE)));
            PipeBarrier<PIPE_V>();

            LocalTensor<float> aCur = this->PrepareSlotF32(slot, cCnt, xCnt, nextOff, colTile, rowsStride);
            const uint8_t mulReps = static_cast<uint8_t>(cCnt);
            for (uint32_t sl = 0U; sl < rSlices; ++sl) {
                Mul(aCur[sl * VEC_F32_ELEMS], aCur[sl * VEC_F32_ELEMS], this->sumsUb_,
                    static_cast<uint64_t>(VEC_F32_ELEMS), mulReps, mulParams);
            }
            PipeBarrier<PIPE_V>();
            TreeFoldRows(aCur, cCnt, rowsStride);
            Add(this->accUb_, this->accUb_, aCur[0U], static_cast<int32_t>(this->m_));
            PipeBarrier<PIPE_V>();

            this->ReleaseFloatSlot(slot, xCnt, nextOff, colTile);
            slot = nextSlot;
        }
    }

    GEMV_INLINE void ComputePhase1Small(uint32_t cBegin, uint32_t cEnd)
    {
        const uint32_t rowsStride = AlignUpU32(this->m_, VEC_F32_ELEMS);
        const uint32_t rawColCap = SafeDivU32(SK_SLOT_ELEMS, rowsStride);
        const uint32_t colCap = (rawColCap < MAX_COL_TILE_REPEAT_ALIGNED) ?
                                    ((rawColCap >= BLK_F32_ELEMS) ? (rawColCap & ~BLK_F32_MASK) : rawColCap) :
                                    MAX_COL_TILE_REPEAT_ALIGNED;
        const uint32_t colTile = (colCap > 0U) ? colCap : 1U;

        for (uint32_t xStart = cBegin; xStart < cEnd; xStart += SK_X_TILE) {
            const uint32_t xCnt = (cEnd - xStart < SK_X_TILE) ? (cEnd - xStart) : SK_X_TILE;
            LocalTensor<float> x32 = this->LoadXTile(xStart, xCnt);
            ProcessSmallXTile(x32, xStart, xCnt, colTile, rowsStride);
            SyncHard<HardEvent::V_MTE2>(this->ev_.vMte22);
        }
    }

    GEMV_INLINE void LoadYSmall(uint32_t rBegin, uint32_t rCnt, int64_t basePhysY, uint64_t gapYBytes)
    {
        constexpr uint32_t outAlign = AlignElems<TOut>();
        DataCopyPadExtParams<TOut> noPadY{false, 0U, 0U, static_cast<TOut>(0.0F)};
        if (this->geom_.incy64 == 1LL) {
            DataCopyExtParams cpY1{1U, static_cast<uint32_t>(rCnt * sizeof(TOut)), 0U, 0U, 0U};
            DataCopyPad(this->yUb_, this->yGm_[static_cast<uint64_t>(basePhysY)], cpY1, noPadY);
            SyncHard<HardEvent::MTE2_V>(this->ev_.mte2V2);
            return;
        }
        if (gapYBytes <= UINT32_MAX_U64) {
            DataCopyExtParams cpY2{
                static_cast<uint16_t>(rCnt), static_cast<uint32_t>(sizeof(TOut)), static_cast<uint32_t>(gapYBytes), 0U,
                0U};
            DataCopyPad(this->winOut_, this->yGm_[static_cast<uint64_t>(basePhysY)], cpY2, noPadY);
            const int32_t startB = (this->geom_.incy64 > 0LL) ? 0 : static_cast<int32_t>((rCnt - 1U) * ALIGN_BYTES);
            const int32_t stepB =
                (this->geom_.incy64 > 0LL) ? static_cast<int32_t>(ALIGN_BYTES) : -static_cast<int32_t>(ALIGN_BYTES);
            BuildLinearByteOffsets(this->offUb_, startB, stepB, rCnt);
        } else {
            DataCopyExtParams cp1{1U, static_cast<uint32_t>(sizeof(TOut)), 0U, 0U, 0U};
            for (uint32_t i = 0U; i < rCnt; ++i) {
                const int64_t phys = this->geom_.startOffY + static_cast<int64_t>(rBegin + i) * this->geom_.incy64;
                DataCopyPad(this->winOut_[i * outAlign], this->yGm_[static_cast<uint64_t>(phys)], cp1, noPadY);
            }
            BuildLinearByteOffsets(this->offUb_, 0, static_cast<int32_t>(ALIGN_BYTES), rCnt);
        }
        SyncHard<HardEvent::MTE2_V>(this->ev_.mte2V2);
        VecGather<TOut>(this->yUb_, this->winOut_, this->offUb_, rCnt);
    }

    GEMV_INLINE void StoreYSmall(
        uint32_t rBegin, uint32_t rCnt, int64_t basePhysY, uint64_t gapYBytes, LocalTensor<TOut> storeSrc)
    {
        constexpr uint32_t outAlign = AlignElems<TOut>();
        if (this->geom_.incy64 == 1LL) {
            SyncHard<HardEvent::V_MTE3>(this->ev_.vMte30);
            DataCopyExtParams cpY1{1U, static_cast<uint32_t>(rCnt * sizeof(TOut)), 0U, 0U, 0U};
            DataCopyPad(this->yGm_[static_cast<uint64_t>(basePhysY)], storeSrc, cpY1);
        } else if (gapYBytes <= UINT32_MAX_U64) {
            if (this->geom_.incy64 > 0LL) {
                VecExpandTo32BBlocks<TOut>(this->winOut_, storeSrc, rCnt);
            } else {
                LocalTensor<TOut> revUb = this->winOut_[NEG_LARGE_STRIDE_CHUNK * outAlign];
                ReverseCopyToUb<TOut>(revUb, storeSrc, this->offUb_, rCnt);
                VecExpandTo32BBlocks<TOut>(this->winOut_, revUb, rCnt);
            }
            SyncHard<HardEvent::V_MTE3>(this->ev_.vMte30);
            DataCopyExtParams cpY2{
                static_cast<uint16_t>(rCnt), static_cast<uint32_t>(sizeof(TOut)), 0U, static_cast<uint32_t>(gapYBytes),
                0U};
            DataCopyPad(this->yGm_[static_cast<uint64_t>(basePhysY)], this->winOut_, cpY2);
        } else {
            VecExpandTo32BBlocks<TOut>(this->winOut_, storeSrc, rCnt);
            SyncHard<HardEvent::V_MTE3>(this->ev_.vMte30);
            DataCopyExtParams cp1{1U, static_cast<uint32_t>(sizeof(TOut)), 0U, 0U, 0U};
            for (uint32_t i = 0U; i < rCnt; ++i) {
                const int64_t phys = this->geom_.startOffY + static_cast<int64_t>(rBegin + i) * this->geom_.incy64;
                DataCopyPad(this->yGm_[static_cast<uint64_t>(phys)], this->winOut_[i * outAlign], cp1);
            }
        }
        SyncHard<HardEvent::MTE3_V>(this->ev_.mte3V0);
    }

    GEMV_INLINE void ApplyAlphaBetaAndStoreSmall(uint32_t rBegin, uint32_t rCnt)
    {
        if (this->tiling_.alpha != 1.0F) {
            Muls(this->accUb_, this->accUb_, this->tiling_.alpha, static_cast<int32_t>(rCnt));
            PipeBarrier<PIPE_V>();
        }
        const uint64_t gapYBytes =
            (this->geom_.absIncy > 0ULL) ? ((this->geom_.absIncy - 1ULL) * static_cast<uint64_t>(sizeof(TOut))) : 0ULL;
        const int64_t basePhysY = CalcStridedBasePhys(this->geom_.startOffY, this->geom_.incy64, rBegin, rCnt);
        if (!this->betaZero_) {
            LoadYSmall(rBegin, rCnt, basePhysY, gapYBytes);
            if constexpr (std::is_same<TOut, float>::value) {
                Axpy(
                    this->accUb_, this->yUb_.template ReinterpretCast<float>(), this->tiling_.beta,
                    static_cast<int32_t>(rCnt));
            } else {
                CastToF32<TOut>(this->y32Ub_, this->yUb_, rCnt);
                Axpy(this->accUb_, this->y32Ub_, this->tiling_.beta, static_cast<int32_t>(rCnt));
            }
            PipeBarrier<PIPE_V>();
        }
        LocalTensor<TOut> storeSrc =
            std::is_same<TOut, float>::value ? this->accUb_.template ReinterpretCast<TOut>() : this->yUb_;
        if constexpr (!std::is_same<TOut, float>::value) {
            CastFromF32<TOut>(this->yUb_, this->accUb_, rCnt);
        }
        StoreYSmall(rBegin, rCnt, basePhysY, gapYBytes, storeSrc);
    }

    GEMV_INLINE void ReducePhase2Small(uint32_t rBegin, uint32_t rEnd)
    {
        const uint32_t rCnt = rEnd - rBegin;
        const uint32_t rAligned8 = AlignUpU32(rCnt, BLK_F32_ELEMS);
        Duplicate(this->accUb_, 0.0F, static_cast<int32_t>(rAligned8));
        PipeBarrier<PIPE_V>();

        const uint32_t rawKBatch = SafeDivU32(REDUCE_SUMS_BUF_ELEMS, rAligned8);
        const uint32_t maxKBatch = (rawKBatch > 0U) ? rawKBatch : 1U;
        const uint64_t baseBatchWs = static_cast<uint64_t>(this->b_ * this->kSplits_) * this->mAligned16_ + rBegin;
        for (uint32_t k0 = 0U; k0 < this->kSplits_; k0 += maxKBatch) {
            const uint32_t kCnt = (this->kSplits_ - k0 < maxKBatch) ? (this->kSplits_ - k0) : maxKBatch;
            DataCopyParams cpIn{
                static_cast<uint16_t>(kCnt), static_cast<uint16_t>(rAligned8 / BLK_F32_ELEMS),
                static_cast<uint16_t>((this->mAligned16_ - rAligned8) / BLK_F32_ELEMS), 0U};
            DataCopy(this->sumsUb_, this->wsGm_[baseBatchWs + static_cast<uint64_t>(k0) * this->mAligned16_], cpIn);
            SyncHard<HardEvent::MTE2_V>(this->ev_.mte2V2);
            TreeFoldRows(this->sumsUb_, kCnt, rAligned8);
            Add(this->accUb_, this->accUb_, this->sumsUb_[0U], static_cast<int32_t>(rCnt));
            PipeBarrier<PIPE_V>();
            SyncHard<HardEvent::V_MTE2>(this->ev_.vMte22);
        }
        ApplyAlphaBetaAndStoreSmall(rBegin, rCnt);
    }
};

} // namespace

DEFINE_GEMV_BATCHED_5_SPLITK_KERNELS(gemv_batched_n_splitk, GemvBatchedNSplitKKernel)
DEFINE_GEMV_BATCHED_5_SPLITK_KERNELS(gemv_batched_n_splitk_small, GemvBatchedNSplitKSmallKernel)
