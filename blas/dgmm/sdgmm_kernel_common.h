/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#pragma once

#include <cstdint>
#include "kernel_operator.h"

namespace aclblas_sdgmm {

using namespace AscendC;

constexpr uint32_t ALIGN_ELEMS = 8U;
constexpr uint32_t QUE_DEPTH = 2U;
constexpr uint32_t MAX_BATCH_COLS = 1024U;

struct VecLoadSpec {
    uint32_t logicalStart;
    uint32_t count;
    uint32_t xLen;
    int32_t incx;
    bool forVector;
};

struct ColBatchSpec {
    uint32_t colStart;
    uint32_t rowStart;
    uint32_t curM;
    uint32_t batchCols;
    uint32_t ld;
};

__aicore__ inline uint32_t AlignUp8(uint32_t v) { return ((v + ALIGN_ELEMS - 1U) / ALIGN_ELEMS) * ALIGN_ELEMS; }

__aicore__ inline uint64_t CalcXIndex(uint32_t logicalIdx, uint32_t xLen, int32_t incx)
{
    if (incx > 0) {
        return static_cast<uint64_t>(logicalIdx) * static_cast<uint64_t>(incx);
    }
    const uint64_t absIncx = static_cast<uint64_t>(-static_cast<int64_t>(incx));
    return static_cast<uint64_t>(xLen - 1U - logicalIdx) * absIncx;
}

template <HardEvent Evt>
__aicore__ inline void SyncEvent(TPipe* pipe)
{
    const event_t eid = static_cast<event_t>(pipe->FetchEventID(Evt));
    SetFlag<Evt>(eid);
    WaitFlag<Evt>(eid);
}

__aicore__ inline void ZeroTailUb(LocalTensor<float>& dstUb, uint32_t count)
{
    const uint32_t alignedCount = AlignUp8(count);
    for (uint32_t i = count; i < alignedCount; ++i) {
        dstUb.SetValue(i, 0.0F);
    }
}

__aicore__ inline uint32_t CalcBatchCols(
    uint32_t curM, uint32_t alignedM, uint32_t tileM, uint32_t lda, uint32_t ldc, uint32_t maxCols)
{
    if (alignedM == 0U) {
        return 1U;
    }
    uint32_t batch = tileM / alignedM;
    if (batch > maxCols) {
        batch = maxCols;
    }
    if (batch > MAX_BATCH_COLS) {
        batch = MAX_BATCH_COLS;
    }
    if (batch > 1U) {
        const uint64_t aStrideBytes = static_cast<uint64_t>(lda - curM) * sizeof(float);
        const uint64_t cStrideBytes = static_cast<uint64_t>(ldc - curM) * sizeof(float);
        if (aStrideBytes > UINT32_MAX || cStrideBytes > UINT32_MAX) {
            batch = 1U;
        }
    }
    return (batch == 0U) ? 1U : batch;
}

template <typename TilingT, uint32_t ModeLeftVal, uint32_t WinMaxElems>
class SdgmmKernelCommon {
public:
    __aicore__ inline SdgmmKernelCommon() = default;

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR A, GM_ADDR C, const TilingT& tiling, TPipe* pipe)
    {
        tiling_ = tiling;
        pipe_ = pipe;
        if (!CalcCoreBounds()) {
            return;
        }
        BindGlobalBuffers(x, A, C);
        InitBuffers();
    }

    __aicore__ inline void Process()
    {
        if (!active_) {
            return;
        }
        ubX_ = bufX_.Get<float>();
        ubWin_ = (tiling_.incx != 1) ? bufWin_.Get<float>() : ubX_;
        if (tiling_.mode == ModeLeftVal) {
            ProcessLeft();
        } else {
            ProcessRight();
        }
    }

private:
    static_assert(WinMaxElems >= ALIGN_ELEMS, "WinMaxElems must hold at least one 32B-aligned gather chunk");
    // Max |incx| vectorized via ubWin_ Gather (arch22 4096 -> 585, arch35 8192 -> 1170);
    // strides with |incx| > MAX_GATHER_STRIDE fall back to scalar xGm_.GetValue() reads.
    static constexpr uint32_t MAX_GATHER_STRIDE = (WinMaxElems - 1U) / (ALIGN_ELEMS - 1U);

    __aicore__ inline bool CalcCoreBounds()
    {
        const uint32_t blockIdx = GetBlockIdx();
        if (tiling_.mBlocks == 0U || tiling_.tileM == 0U || tiling_.m == 0U || tiling_.n == 0U) {
            active_ = false;
            return false;
        }
        const uint32_t colBlockIdx = blockIdx / tiling_.mBlocks;
        const uint32_t mBlockIdx = blockIdx % tiling_.mBlocks;
        startCol_ =
            colBlockIdx * tiling_.perCoreN + ((colBlockIdx < tiling_.remainder) ? colBlockIdx : tiling_.remainder);
        endCol_ = startCol_ + tiling_.perCoreN + ((colBlockIdx < tiling_.remainder) ? 1U : 0U);
        if (endCol_ > tiling_.n) {
            endCol_ = tiling_.n;
        }

        const uint32_t startTile = mBlockIdx * tiling_.perCoreMTile +
                                   ((mBlockIdx < tiling_.mTileRemainder) ? mBlockIdx : tiling_.mTileRemainder);
        const uint32_t tileCount = tiling_.perCoreMTile + ((mBlockIdx < tiling_.mTileRemainder) ? 1U : 0U);
        startM_ = startTile * tiling_.tileM;
        endM_ = startM_ + tileCount * tiling_.tileM;
        if (endM_ > tiling_.m) {
            endM_ = tiling_.m;
        }
        active_ = (tiling_.m > 0U) && (tiling_.n > 0U) && (startCol_ < endCol_) && (startM_ < endM_);
        return active_;
    }

    __aicore__ inline void BindGlobalBuffers(GM_ADDR x, GM_ADDR A, GM_ADDR C)
    {
        const uint32_t xLen = (tiling_.mode == ModeLeftVal) ? tiling_.m : tiling_.n;
        const uint64_t absIncx = (tiling_.incx >= 0) ? static_cast<uint64_t>(tiling_.incx) :
                                                       static_cast<uint64_t>(-static_cast<int64_t>(tiling_.incx));
        const uint64_t xTotalEl = static_cast<uint64_t>(xLen - 1U) * absIncx + 1ULL;
        xGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(x), xTotalEl);
        aGm_.SetGlobalBuffer(
            reinterpret_cast<__gm__ float*>(A), static_cast<uint64_t>(tiling_.n) * static_cast<uint64_t>(tiling_.lda));
        cGm_.SetGlobalBuffer(
            reinterpret_cast<__gm__ float*>(C), static_cast<uint64_t>(tiling_.n) * static_cast<uint64_t>(tiling_.ldc));
    }

    __aicore__ inline void InitBuffers()
    {
        const uint32_t bufBytes = tiling_.tileM * static_cast<uint32_t>(sizeof(float));
        pipe_->InitBuffer(inQueA_, QUE_DEPTH, bufBytes);
        pipe_->InitBuffer(outQueC_, QUE_DEPTH, bufBytes);
        pipe_->InitBuffer(bufX_, bufBytes);
        if (tiling_.incx != 1) {
            pipe_->InitBuffer(bufWin_, WinMaxElems * static_cast<uint32_t>(sizeof(float)));
        }
    }

    __aicore__ inline void GatherChunk(LocalTensor<int32_t>& idxBuf, uint32_t off, uint32_t curChunk, int32_t incx)
    {
        const uint64_t absIncx =
            (incx > 0) ? static_cast<uint64_t>(incx) : static_cast<uint64_t>(-static_cast<int64_t>(incx));
        const int32_t strideBytes = static_cast<int32_t>(absIncx * sizeof(float));
        SyncEvent<HardEvent::MTE2_V>(pipe_);
        CreateVecIndex(idxBuf, 0, curChunk);
        PipeBarrier<PIPE_V>();
        if (incx > 0) {
            Muls(idxBuf, idxBuf, strideBytes, static_cast<int32_t>(curChunk));
        } else {
            Muls(idxBuf, idxBuf, -strideBytes, static_cast<int32_t>(curChunk));
            PipeBarrier<PIPE_V>();
            const int32_t baseOff = static_cast<int32_t>(curChunk - 1U) * strideBytes;
            Adds(idxBuf, idxBuf, baseOff, static_cast<int32_t>(curChunk));
        }
        PipeBarrier<PIPE_V>();
        Gather(ubX_[off], ubWin_, idxBuf.ReinterpretCast<uint32_t>(), 0U, curChunk);
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void LoadXViaGather(const VecLoadSpec& spec, uint64_t absIncx)
    {
        if (absIncx == 0ULL) {
            return;
        }
        const uint32_t rawChunk = static_cast<uint32_t>((WinMaxElems - 1U) / absIncx + 1U);
        const uint32_t chunkElems = (rawChunk / ALIGN_ELEMS) * ALIGN_ELEMS;
        if (chunkElems == 0U) {
            return;
        }
        DataCopyPadExtParams<float> noPad{false, 0U, 0U, 0.0F};
        LocalTensor<int32_t> idxBuf = inQueA_.AllocTensor<int32_t>();

        for (uint32_t off = 0U; off < spec.count; off += chunkElems) {
            const uint32_t curChunk = ((spec.count - off) > chunkElems) ? chunkElems : (spec.count - off);
            const uint64_t idxFirst = CalcXIndex(spec.logicalStart + off, spec.xLen, spec.incx);
            const uint64_t idxLast = CalcXIndex(spec.logicalStart + off + curChunk - 1U, spec.xLen, spec.incx);
            const uint64_t winStart = (idxFirst < idxLast) ? idxFirst : idxLast;
            const uint64_t winSpan = ((idxFirst < idxLast) ? (idxLast - idxFirst) : (idxFirst - idxLast)) + 1ULL;
            if (off > 0U) {
                SyncEvent<HardEvent::V_MTE2>(pipe_);
            }
            DataCopyExtParams cpWin{1U, static_cast<uint32_t>(winSpan * sizeof(float)), 0U, 0U, 0U};
            DataCopyPad(ubWin_, xGm_[winStart], cpWin, noPad);
            GatherChunk(idxBuf, off, curChunk, spec.incx);
        }
        inQueA_.FreeTensor(idxBuf);
        if (!spec.forVector) {
            SyncEvent<HardEvent::V_S>(pipe_);
        }
    }

    __aicore__ inline void LoadXRange(const VecLoadSpec& spec)
    {
        const uint8_t rightPad = static_cast<uint8_t>((ALIGN_ELEMS - (spec.count % ALIGN_ELEMS)) % ALIGN_ELEMS);
        DataCopyPadExtParams<float> padZero{rightPad != 0U, 0U, rightPad, 0.0F};
        if (spec.incx == 1) {
            DataCopyExtParams cpX{1U, spec.count * static_cast<uint32_t>(sizeof(float)), 0U, 0U, 0U};
            DataCopyPad(ubX_, xGm_[spec.logicalStart], cpX, padZero);
            if (spec.forVector) {
                SyncEvent<HardEvent::MTE2_V>(pipe_);
            } else {
                SyncEvent<HardEvent::MTE2_S>(pipe_);
            }
            return;
        }
        const uint64_t absIncx = (spec.incx > 0) ? static_cast<uint64_t>(spec.incx) :
                                                   static_cast<uint64_t>(-static_cast<int64_t>(spec.incx));
        if (absIncx != 0ULL && absIncx <= MAX_GATHER_STRIDE) {
            LoadXViaGather(spec, absIncx);
            return;
        }
        for (uint32_t i = 0U; i < spec.count; ++i) {
            ubX_.SetValue(i, xGm_.GetValue(CalcXIndex(spec.logicalStart + i, spec.xLen, spec.incx)));
        }
        ZeroTailUb(ubX_, spec.count);
        if (spec.forVector) {
            SyncEvent<HardEvent::S_V>(pipe_);
        }
    }

    __aicore__ inline void CopyAColsIn(const ColBatchSpec& spec)
    {
        LocalTensor<float> ubA = inQueA_.AllocTensor<float>();
        const uint64_t aOff = static_cast<uint64_t>(spec.colStart) * spec.ld + spec.rowStart;
        DataCopyPadExtParams<float> noPad{false, 0U, 0U, 0.0F};
        if (spec.batchCols == 1U || (spec.curM == spec.ld && (spec.curM % ALIGN_ELEMS) == 0U)) {
            DataCopyExtParams cp{1U, static_cast<uint32_t>(spec.batchCols * spec.curM * sizeof(float)), 0U, 0U, 0U};
            DataCopyPad(ubA, aGm_[aOff], cp, noPad);
        } else {
            const uint32_t srcStride = static_cast<uint32_t>((spec.ld - spec.curM) * sizeof(float));
            DataCopyExtParams cp{
                static_cast<uint16_t>(spec.batchCols), static_cast<uint32_t>(spec.curM * sizeof(float)), srcStride, 0U,
                0U};
            DataCopyPad(ubA, aGm_[aOff], cp, noPad);
        }
        inQueA_.EnQue(ubA);
    }

    __aicore__ inline void CopyCColsOut(const ColBatchSpec& spec)
    {
        LocalTensor<float> ubC = outQueC_.DeQue<float>();
        const uint64_t cOff = static_cast<uint64_t>(spec.colStart) * spec.ld + spec.rowStart;
        if (spec.batchCols == 1U || (spec.curM == spec.ld && (spec.curM % ALIGN_ELEMS) == 0U)) {
            DataCopyExtParams cp{1U, static_cast<uint32_t>(spec.batchCols * spec.curM * sizeof(float)), 0U, 0U, 0U};
            DataCopyPad(cGm_[cOff], ubC, cp);
        } else {
            const uint32_t dstStride = static_cast<uint32_t>((spec.ld - spec.curM) * sizeof(float));
            DataCopyExtParams cp{
                static_cast<uint16_t>(spec.batchCols), static_cast<uint32_t>(spec.curM * sizeof(float)), 0U, dstStride,
                0U};
            DataCopyPad(cGm_[cOff], ubC, cp);
        }
        outQueC_.FreeTensor(ubC);
    }

    __aicore__ inline void ProcessRightBatched(uint32_t colChunk, uint32_t chunkCols, uint32_t curM)
    {
        const uint32_t alignedM = AlignUp8(curM);
        const uint32_t maxBatch = CalcBatchCols(curM, alignedM, tiling_.tileM, tiling_.lda, tiling_.ldc, chunkCols);
        for (uint32_t j = 0U; j < chunkCols; j += maxBatch) {
            const uint32_t curBatch = ((chunkCols - j) > maxBatch) ? maxBatch : (chunkCols - j);
            CopyAColsIn(ColBatchSpec{colChunk + j, startM_, curM, curBatch, tiling_.lda});
            LocalTensor<float> ubA = inQueA_.DeQue<float>();
            LocalTensor<float> ubC = outQueC_.AllocTensor<float>();
            for (uint32_t k = 0U; k < curBatch; ++k) {
                Muls(ubC[k * alignedM], ubA[k * alignedM], ubX_.GetValue(j + k), static_cast<int32_t>(curM));
            }
            outQueC_.EnQue(ubC);
            inQueA_.FreeTensor(ubA);
            CopyCColsOut(ColBatchSpec{colChunk + j, startM_, curM, curBatch, tiling_.ldc});
        }
    }

    __aicore__ inline void ProcessRightTiled(uint32_t colChunk, uint32_t chunkCols)
    {
        for (uint32_t j = 0U; j < chunkCols; ++j) {
            const float xj = ubX_.GetValue(j);
            for (uint32_t row = startM_; row < endM_; row += tiling_.tileM) {
                const uint32_t curM = ((endM_ - row) > tiling_.tileM) ? tiling_.tileM : (endM_ - row);
                CopyAColsIn(ColBatchSpec{colChunk + j, row, curM, 1U, tiling_.lda});
                LocalTensor<float> ubA = inQueA_.DeQue<float>();
                LocalTensor<float> ubC = outQueC_.AllocTensor<float>();
                Muls(ubC, ubA, xj, static_cast<int32_t>(curM));
                outQueC_.EnQue(ubC);
                inQueA_.FreeTensor(ubA);
                CopyCColsOut(ColBatchSpec{colChunk + j, row, curM, 1U, tiling_.ldc});
            }
        }
    }

    __aicore__ inline void ProcessRight()
    {
        const uint32_t totalM = endM_ - startM_;
        for (uint32_t colChunk = startCol_; colChunk < endCol_; colChunk += tiling_.tileM) {
            const uint32_t chunkCols = ((endCol_ - colChunk) > tiling_.tileM) ? tiling_.tileM : (endCol_ - colChunk);
            if (colChunk > startCol_) {
                SyncEvent<HardEvent::S_MTE2>(pipe_);
            }
            LoadXRange(VecLoadSpec{colChunk, chunkCols, tiling_.n, tiling_.incx, false});
            if (totalM <= tiling_.tileM) {
                ProcessRightBatched(colChunk, chunkCols, totalM);
            } else {
                ProcessRightTiled(colChunk, chunkCols);
            }
        }
    }

    __aicore__ inline void ProcessLeft()
    {
        const uint32_t totalCols = endCol_ - startCol_;
        for (uint32_t row = startM_; row < endM_; row += tiling_.tileM) {
            const uint32_t curM = ((endM_ - row) > tiling_.tileM) ? tiling_.tileM : (endM_ - row);
            const uint32_t alignedM = AlignUp8(curM);
            if (row > startM_) {
                SyncEvent<HardEvent::V_MTE2>(pipe_);
                if (tiling_.incx != 1) {
                    SyncEvent<HardEvent::V_S>(pipe_);
                }
            }
            LoadXRange(VecLoadSpec{row, curM, tiling_.m, tiling_.incx, true});

            const uint32_t maxBatch = CalcBatchCols(curM, alignedM, tiling_.tileM, tiling_.lda, tiling_.ldc, totalCols);
            for (uint32_t rep = 1U; rep < maxBatch; rep <<= 1U) {
                const uint32_t copyCols = ((maxBatch - rep) < rep) ? (maxBatch - rep) : rep;
                DataCopy(ubX_[rep * alignedM], ubX_[0], copyCols * alignedM);
                PipeBarrier<PIPE_V>();
            }
            for (uint32_t j = startCol_; j < endCol_; j += maxBatch) {
                const uint32_t curBatch = ((endCol_ - j) > maxBatch) ? maxBatch : (endCol_ - j);
                CopyAColsIn(ColBatchSpec{j, row, curM, curBatch, tiling_.lda});
                LocalTensor<float> ubA = inQueA_.DeQue<float>();
                LocalTensor<float> ubC = outQueC_.AllocTensor<float>();
                Mul(ubC, ubA, ubX_, static_cast<int32_t>(curBatch * alignedM));
                outQueC_.EnQue(ubC);
                inQueA_.FreeTensor(ubA);
                CopyCColsOut(ColBatchSpec{j, row, curM, curBatch, tiling_.ldc});
            }
        }
    }

    TPipe* pipe_{nullptr};
    GlobalTensor<float> xGm_;
    GlobalTensor<float> aGm_;
    GlobalTensor<float> cGm_;
    TQue<TPosition::VECIN, QUE_DEPTH> inQueA_;
    TQue<TPosition::VECOUT, QUE_DEPTH> outQueC_;
    TBuf<TPosition::VECCALC> bufX_;
    TBuf<TPosition::VECCALC> bufWin_;
    LocalTensor<float> ubX_;
    LocalTensor<float> ubWin_;
    TilingT tiling_{};
    uint32_t startCol_{0U};
    uint32_t endCol_{0U};
    uint32_t startM_{0U};
    uint32_t endM_{0U};
    bool active_{false};
};

} // namespace aclblas_sdgmm
