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
#include "acl/acl.h"
#include "kernel_operator.h"
#include "sger_tiling_data.h"
#include "common/helper/kernel_constant.h"

using namespace AscendC;

namespace {

constexpr uint32_t ALIGN_ELEMS = 8U;
constexpr uint32_t MAX_GATHER_STRIDE = (SGER_ARCH35_WIN_MAX_ELEMS - 1U) / (ALIGN_ELEMS - 1U);
constexpr uint32_t MAX_BATCH_COLS = 1024U;

struct VecLoadSpec {
    uint32_t logicalStart;
    uint32_t count;
    uint32_t totalLen;
    int32_t inc;
    bool forVector;
};

struct BatchCopySpec {
    uint64_t aOff;
    uint32_t curM;
    uint32_t curBatch;
    uint8_t rightPad;
};

__aicore__ inline uint32_t AlignUp8(uint32_t v) { return ((v + ALIGN_ELEMS - 1U) / ALIGN_ELEMS) * ALIGN_ELEMS; }

__aicore__ inline uint64_t CalcStridedIdx(uint32_t logicalIdx, uint32_t totalLen, int32_t inc)
{
    if (inc > 0) {
        return static_cast<uint64_t>(logicalIdx) * static_cast<uint64_t>(inc);
    }
    const uint64_t absInc = static_cast<uint64_t>(-static_cast<int64_t>(inc));
    return static_cast<uint64_t>(totalLen - 1U - logicalIdx) * absInc;
}

template <HardEvent EVT>
__aicore__ inline void SyncEvent(TPipe* pipe)
{
    const event_t eid = static_cast<event_t>(pipe->FetchEventID(EVT));
    SetFlag<EVT>(eid);
    WaitFlag<EVT>(eid);
}

__aicore__ inline void ZeroTailUb(LocalTensor<float>& dstUb, uint32_t count)
{
    const uint32_t alignedCount = AlignUp8(count);
    for (uint32_t i = count; i < alignedCount; ++i) {
        dstUb.SetValue(i, 0.0F);
    }
}

class SgerKernel {
public:
    __aicore__ inline SgerKernel() = default;

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR A, const SgerTilingData& tiling, TPipe* pipeIn)
    {
        tiling_ = tiling;
        pipe_ = pipeIn;
        if (!CalcCoreBounds()) {
            return;
        }
        InitBuffers(x, y, A);
    }

    __aicore__ inline void Process()
    {
        if (!active_) {
            return;
        }
        ubX_ = bufX_.Get<float>();
        ubTmp_ = bufTmp_.Get<float>();
        ubY_ = bufY_.Get<float>();
        ubWin_ = (tiling_.incx != 1 || tiling_.incy != 1) ? bufWin_.Get<float>() : ubY_;

        for (uint32_t colChunk = startCol_; colChunk < endCol_; colChunk += SGER_ARCH35_Y_CHUNK) {
            const uint32_t chunkCols =
                ((endCol_ - colChunk) > SGER_ARCH35_Y_CHUNK) ? SGER_ARCH35_Y_CHUNK : (endCol_ - colChunk);
            if (colChunk > startCol_) {
                SyncEvent<HardEvent::S_MTE2>(pipe_);
                if (tiling_.incy != 1) {
                    SyncEvent<HardEvent::V_MTE2>(pipe_);
                }
            }
            const VecLoadSpec ySpec{colChunk, chunkCols, tiling_.n, tiling_.incy, false};
            LoadVecRange(yGM_, ubY_, ySpec);
            if (tiling_.incy != 1 && tiling_.incx != 1) {
                SyncEvent<HardEvent::V_MTE2>(pipe_);
            }
            ProcessColChunk(colChunk, chunkCols);
        }
    }

private:
    __aicore__ inline bool CalcCoreBounds()
    {
        const uint32_t blockIdx = GetBlockIdx();
        if (tiling_.mBlocks == 0U || tiling_.colBlocks == 0U || tiling_.tileM == 0U) {
            active_ = false;
            return false;
        }
        const uint32_t colBlock = blockIdx / tiling_.mBlocks;
        const uint32_t mBlock = blockIdx % tiling_.mBlocks;
        if (colBlock >= tiling_.colBlocks) {
            active_ = false;
            return false;
        }
        startCol_ = colBlock * tiling_.perCoreN + ((colBlock < tiling_.colRemainder) ? colBlock : tiling_.colRemainder);
        endCol_ = startCol_ + tiling_.perCoreN + ((colBlock < tiling_.colRemainder) ? 1U : 0U);

        const uint32_t startTile =
            mBlock * tiling_.perCoreMTile + ((mBlock < tiling_.mTileRemainder) ? mBlock : tiling_.mTileRemainder);
        const uint32_t tileCount = tiling_.perCoreMTile + ((mBlock < tiling_.mTileRemainder) ? 1U : 0U);
        startM_ = startTile * tiling_.tileM;
        endM_ = startM_ + tileCount * tiling_.tileM;
        if (endM_ > tiling_.m) {
            endM_ = tiling_.m;
        }
        active_ = (startCol_ < endCol_) && (startM_ < endM_);
        return active_;
    }

    __aicore__ inline void InitBuffers(GM_ADDR x, GM_ADDR y, GM_ADDR A)
    {
        const uint64_t absIncx = (tiling_.incx < 0) ? static_cast<uint64_t>(-static_cast<int64_t>(tiling_.incx)) :
                                                      static_cast<uint64_t>(tiling_.incx);
        const uint64_t absIncy = (tiling_.incy < 0) ? static_cast<uint64_t>(-static_cast<int64_t>(tiling_.incy)) :
                                                      static_cast<uint64_t>(tiling_.incy);
        aGM_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(A), static_cast<uint64_t>(tiling_.n) * tiling_.lda);
        xGM_.SetGlobalBuffer(
            reinterpret_cast<__gm__ float*>(x), static_cast<uint64_t>(tiling_.m - 1U) * absIncx + 1ULL);
        yGM_.SetGlobalBuffer(
            reinterpret_cast<__gm__ float*>(y), static_cast<uint64_t>(tiling_.n - 1U) * absIncy + 1ULL);

        const uint32_t tileBytes = tiling_.tileM * static_cast<uint32_t>(sizeof(float));
        pipe_->InitBuffer(aInQue_, BUFFER_NUM, tileBytes);
        pipe_->InitBuffer(aOutQue_, BUFFER_NUM, tileBytes);
        pipe_->InitBuffer(bufX_, tileBytes);
        pipe_->InitBuffer(bufTmp_, tileBytes);
        pipe_->InitBuffer(bufY_, SGER_ARCH35_Y_CHUNK * static_cast<uint32_t>(sizeof(float)));
        if (tiling_.incx != 1 || tiling_.incy != 1) {
            pipe_->InitBuffer(bufWin_, SGER_ARCH35_WIN_MAX_ELEMS * static_cast<uint32_t>(sizeof(float)));
        }
    }

    __aicore__ inline void GatherChunkToUb(
        LocalTensor<float>& dstUb, LocalTensor<int32_t>& idxBuf, uint32_t off, uint32_t curChunk, int32_t inc)
    {
        const uint64_t absInc =
            (inc > 0) ? static_cast<uint64_t>(inc) : static_cast<uint64_t>(-static_cast<int64_t>(inc));
        const int32_t strideBytes = static_cast<int32_t>(absInc * sizeof(float));
        CreateVecIndex(idxBuf, 0, curChunk);
        PipeBarrier<PIPE_V>();
        if (inc > 0) {
            Muls(idxBuf, idxBuf, strideBytes, static_cast<int32_t>(curChunk));
        } else {
            Muls(idxBuf, idxBuf, -strideBytes, static_cast<int32_t>(curChunk));
            PipeBarrier<PIPE_V>();
            const int32_t baseOff = static_cast<int32_t>((curChunk - 1U) * static_cast<uint32_t>(strideBytes));
            Adds(idxBuf, idxBuf, baseOff, static_cast<int32_t>(curChunk));
        }
        PipeBarrier<PIPE_V>();
        Gather(dstUb[off], ubWin_, idxBuf.ReinterpretCast<uint32_t>(), 0U, curChunk);
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void LoadVecViaGather(
        GlobalTensor<float>& gm, LocalTensor<float>& dstUb, const VecLoadSpec& spec, uint64_t absInc)
    {
        if (absInc == 0ULL) {
            return;
        }
        const uint32_t rawChunk = static_cast<uint32_t>((SGER_ARCH35_WIN_MAX_ELEMS - 1U) / absInc + 1U);
        const uint32_t chunkElems = (rawChunk / ALIGN_ELEMS) * ALIGN_ELEMS;
        DataCopyPadExtParams<float> noPad{false, 0U, 0U, 0.0F};
        LocalTensor<int32_t> idxBuf = aInQue_.AllocTensor<int32_t>();

        for (uint32_t off = 0U; off < spec.count; off += chunkElems) {
            const uint32_t curChunk = ((spec.count - off) > chunkElems) ? chunkElems : (spec.count - off);
            const uint64_t idxFirst = CalcStridedIdx(spec.logicalStart + off, spec.totalLen, spec.inc);
            const uint64_t idxLast = CalcStridedIdx(spec.logicalStart + off + curChunk - 1U, spec.totalLen, spec.inc);
            const uint64_t winStart = (idxFirst < idxLast) ? idxFirst : idxLast;
            const uint64_t winSpan = ((idxFirst < idxLast) ? (idxLast - idxFirst) : (idxFirst - idxLast)) + 1ULL;
            if (off > 0U) {
                SyncEvent<HardEvent::V_MTE2>(pipe_);
            }
            DataCopyExtParams cpWin{1U, static_cast<uint32_t>(winSpan * sizeof(float)), 0U, 0U, 0U};
            DataCopyPad(ubWin_, gm[winStart], cpWin, noPad);
            SyncEvent<HardEvent::MTE2_V>(pipe_);
            GatherChunkToUb(dstUb, idxBuf, off, curChunk, spec.inc);
        }
        aInQue_.FreeTensor(idxBuf);

        if ((spec.count % ALIGN_ELEMS) != 0U) {
            SyncEvent<HardEvent::V_S>(pipe_);
            ZeroTailUb(dstUb, spec.count);
            if (spec.forVector) {
                SyncEvent<HardEvent::S_V>(pipe_);
            }
        } else if (!spec.forVector) {
            SyncEvent<HardEvent::V_S>(pipe_);
        }
    }

    __aicore__ inline void LoadVecRange(GlobalTensor<float>& gm, LocalTensor<float>& dstUb, const VecLoadSpec& spec)
    {
        if (spec.inc == 1) {
            const uint8_t rightPad = static_cast<uint8_t>((ALIGN_ELEMS - (spec.count % ALIGN_ELEMS)) % ALIGN_ELEMS);
            DataCopyPadExtParams<float> padZero{rightPad != 0U, 0U, rightPad, 0.0F};
            DataCopyExtParams cp{1U, spec.count * static_cast<uint32_t>(sizeof(float)), 0U, 0U, 0U};
            DataCopyPad(dstUb, gm[spec.logicalStart], cp, padZero);
            if (spec.forVector) {
                SyncEvent<HardEvent::MTE2_V>(pipe_);
            } else {
                SyncEvent<HardEvent::MTE2_S>(pipe_);
            }
            return;
        }
        const uint64_t absInc =
            (spec.inc > 0) ? static_cast<uint64_t>(spec.inc) : static_cast<uint64_t>(-static_cast<int64_t>(spec.inc));
        if (absInc != 0U && absInc <= MAX_GATHER_STRIDE) {
            LoadVecViaGather(gm, dstUb, spec, absInc);
            return;
        }
        for (uint32_t i = 0U; i < spec.count; ++i) {
            dstUb.SetValue(i, gm.GetValue(CalcStridedIdx(spec.logicalStart + i, spec.totalLen, spec.inc)));
        }
        ZeroTailUb(dstUb, spec.count);
        if (spec.forVector) {
            SyncEvent<HardEvent::S_V>(pipe_);
        }
    }

    __aicore__ inline uint32_t CalcBatchCols(uint32_t curM, uint32_t alignedM, uint32_t maxCols) const
    {
        if (alignedM == 0U) {
            return 1U;
        }
        uint32_t batch = tiling_.tileM / alignedM;
        if (batch > maxCols) {
            batch = maxCols;
        }
        if (batch > MAX_BATCH_COLS) {
            batch = MAX_BATCH_COLS;
        }
        if (batch > 1U) {
            const uint64_t strideBytes = static_cast<uint64_t>(tiling_.lda - curM) * sizeof(float);
            if (strideBytes > UINT32_MAX) {
                batch = 1U;
            }
        }
        return (batch == 0U) ? 1U : batch;
    }

    __aicore__ inline void CopyABatchIn(const BatchCopySpec& spec)
    {
        LocalTensor<float> aIn = aInQue_.AllocTensor<float>();
        DataCopyPadExtParams<float> padZero{spec.rightPad != 0U, 0U, spec.rightPad, 0.0F};
        if (spec.curBatch == 1U || (spec.curM == tiling_.lda && spec.rightPad == 0U)) {
            DataCopyExtParams cp{1U, static_cast<uint32_t>(spec.curBatch * spec.curM * sizeof(float)), 0U, 0U, 0U};
            DataCopyPad(aIn, aGM_[spec.aOff], cp, padZero);
        } else {
            const uint32_t srcStride = static_cast<uint32_t>((tiling_.lda - spec.curM) * sizeof(float));
            DataCopyExtParams cp{
                static_cast<uint16_t>(spec.curBatch), static_cast<uint32_t>(spec.curM * sizeof(float)), srcStride, 0U,
                0U};
            DataCopyPad(aIn, aGM_[spec.aOff], cp, padZero);
        }
        aInQue_.EnQue(aIn);
    }

    __aicore__ inline void CopyABatchOut(const BatchCopySpec& spec)
    {
        LocalTensor<float> aWr = aOutQue_.DeQue<float>();
        if (spec.curBatch == 1U || (spec.curM == tiling_.lda && spec.rightPad == 0U)) {
            DataCopyExtParams cp{1U, static_cast<uint32_t>(spec.curBatch * spec.curM * sizeof(float)), 0U, 0U, 0U};
            DataCopyPad(aGM_[spec.aOff], aWr, cp);
        } else {
            const uint32_t dstStride = static_cast<uint32_t>((tiling_.lda - spec.curM) * sizeof(float));
            DataCopyExtParams cp{
                static_cast<uint16_t>(spec.curBatch), static_cast<uint32_t>(spec.curM * sizeof(float)), 0U, dstStride,
                0U};
            DataCopyPad(aGM_[spec.aOff], aWr, cp);
        }
        aOutQue_.FreeTensor(aWr);
    }

    __aicore__ inline void ComputeBatch(uint32_t yOff, uint32_t curM, uint32_t alignedM, uint32_t curBatch)
    {
        LocalTensor<float> aLocal = aInQue_.DeQue<float>();
        LocalTensor<float> aOut = aOutQue_.AllocTensor<float>();
        for (uint32_t k = 0U; k < curBatch; ++k) {
            const float alphaY = tiling_.alpha * ubY_.GetValue(yOff + k);
            Muls(ubTmp_, ubX_, alphaY, static_cast<int32_t>(curM));
            PipeBarrier<PIPE_V>();
            Add(aOut[k * alignedM], aLocal[k * alignedM], ubTmp_, static_cast<int32_t>(curM));
            if (k + 1U < curBatch) {
                PipeBarrier<PIPE_V>();
            }
        }
        aInQue_.FreeTensor(aLocal);
        aOutQue_.EnQue(aOut);
    }

    __aicore__ inline void ProcessColChunk(uint32_t colChunk, uint32_t chunkCols)
    {
        for (uint32_t rowOff = startM_; rowOff < endM_; rowOff += tiling_.tileM) {
            const uint32_t curM = ((endM_ - rowOff) > tiling_.tileM) ? tiling_.tileM : (endM_ - rowOff);
            const uint32_t alignedM = AlignUp8(curM);
            if (rowOff > startM_ || colChunk > startCol_) {
                SyncEvent<HardEvent::V_MTE2>(pipe_);
                if (tiling_.incx != 1) {
                    SyncEvent<HardEvent::V_S>(pipe_);
                }
            }
            const VecLoadSpec xSpec{rowOff, curM, tiling_.m, tiling_.incx, true};
            LoadVecRange(xGM_, ubX_, xSpec);
            const uint32_t maxBatch = CalcBatchCols(curM, alignedM, chunkCols);
            const uint8_t rightPad = static_cast<uint8_t>((ALIGN_ELEMS - (curM % ALIGN_ELEMS)) % ALIGN_ELEMS);
            for (uint32_t c = 0U; c < chunkCols; c += maxBatch) {
                const uint32_t curBatch = ((chunkCols - c) > maxBatch) ? maxBatch : (chunkCols - c);
                const uint64_t aOff = static_cast<uint64_t>(colChunk + c) * tiling_.lda + rowOff;
                const BatchCopySpec cpSpec{aOff, curM, curBatch, rightPad};
                CopyABatchIn(cpSpec);
                ComputeBatch(c, curM, alignedM, curBatch);
                CopyABatchOut(cpSpec);
            }
        }
    }

    TPipe* pipe_{nullptr};
    TQue<TPosition::VECIN, BUFFER_NUM> aInQue_;
    TQue<TPosition::VECOUT, BUFFER_NUM> aOutQue_;
    TBuf<TPosition::VECCALC> bufX_;
    TBuf<TPosition::VECCALC> bufTmp_;
    TBuf<TPosition::VECCALC> bufY_;
    TBuf<TPosition::VECCALC> bufWin_;
    LocalTensor<float> ubX_;
    LocalTensor<float> ubTmp_;
    LocalTensor<float> ubY_;
    LocalTensor<float> ubWin_;
    GlobalTensor<float> aGM_;
    GlobalTensor<float> xGM_;
    GlobalTensor<float> yGM_;
    SgerTilingData tiling_{};
    uint32_t startCol_{0U};
    uint32_t endCol_{0U};
    uint32_t startM_{0U};
    uint32_t endM_{0U};
    bool active_{false};
};

} // namespace

__global__ __aicore__ void sger_kernel(GM_ADDR x, GM_ADDR y, GM_ADDR A, const SgerTilingData tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    SgerKernel op;
    op.Init(x, y, A, tiling, &pipe);
    op.Process();
}

aclError sger_arch35_kernel_do(
    GM_ADDR x, GM_ADDR y, GM_ADDR A, const SgerTilingData& tiling, uint32_t numBlocks, void* stream)
{
    (void)aclrtGetLastError(ACL_RT_THREAD_LEVEL);
    sger_kernel<<<numBlocks, nullptr, stream>>>(x, y, A, tiling);
    return aclrtGetLastError(ACL_RT_THREAD_LEVEL);
}
