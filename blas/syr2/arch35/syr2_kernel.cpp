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
#include "cann_ops_blas_common.h"
#include "common/helper/kernel_constant.h"
#include "kernel_operator.h"
#include "syr2_tiling_data.h"

using namespace AscendC;

namespace {

constexpr uint32_t ALIGN_ELEMS = 8U;
constexpr uint32_t QUE_DEPTH = BUFFER_NUM;
constexpr uint32_t MAX_BATCH_COLS = SYR2_ARCH35_COL_CHUNK;
constexpr uint32_t MAX_GATHER_STRIDE = (SYR2_ARCH35_WIN_MAX_ELEMS - 1U) / (ALIGN_ELEMS - 1U);

struct VecLoadSpec {
    uint32_t logicalStart;
    uint32_t count;
    int64_t inc;
    bool forVector;
};

struct BatchCopySpec {
    uint32_t colBase;
    uint32_t rowOff;
    uint32_t curM;
    uint32_t batchCols;
};

__aicore__ inline uint32_t AlignUp8(uint32_t v) { return ((v + ALIGN_ELEMS - 1U) / ALIGN_ELEMS) * ALIGN_ELEMS; }

__aicore__ inline uint64_t CalcStridedIdx(uint32_t logicalIdx, uint32_t totalLen, int64_t inc)
{
    if (inc > 0) {
        return static_cast<uint64_t>(logicalIdx) * static_cast<uint64_t>(inc);
    }
    const uint64_t absInc = static_cast<uint64_t>(-inc);
    return static_cast<uint64_t>(totalLen - 1U - logicalIdx) * absInc;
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

class Syr2Kernel {
public:
    __aicore__ inline Syr2Kernel() = default;

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR A, const Syr2TilingData& tiling, TPipe* pipeIn)
    {
        tiling_ = tiling;
        pipe_ = pipeIn;
        if (!CalcCorePairRange()) {
            return;
        }
        BindGlobalBuffers(x, y, A);
        InitBuffers();
    }

    __aicore__ inline void Process()
    {
        if (!active_) {
            return;
        }
        ubXRow_ = bufXRow_.Get<float>();
        ubYRow_ = bufYRow_.Get<float>();
        ubXCol_ = bufXCol_.Get<float>();
        ubYCol_ = bufYCol_.Get<float>();
        ubWin_ = (tiling_.incx != 1 || tiling_.incy != 1) ? bufWin_.Get<float>() : ubXCol_;

        ProcessColInterval(leftStart_, leftEnd_);
        if (rightStart_ < rightEnd_) {
            ProcessColInterval(rightStart_, rightEnd_);
        }
    }

private:
    __aicore__ inline bool CalcCorePairRange()
    {
        const uint32_t blockIdx = GetBlockIdx();
        if (tiling_.numBlocks == 0U || tiling_.n == 0U || tiling_.tileM == 0U || blockIdx >= tiling_.numBlocks) {
            active_ = false;
            return false;
        }
        const uint32_t basePairs = tiling_.numPairs / tiling_.numBlocks;
        const uint32_t remPairs = tiling_.numPairs % tiling_.numBlocks;
        const uint32_t pStart = blockIdx * basePairs + ((blockIdx < remPairs) ? blockIdx : remPairs);
        const uint32_t pCount = basePairs + ((blockIdx < remPairs) ? 1U : 0U);
        if (pCount == 0U) {
            active_ = false;
            return false;
        }
        leftStart_ = pStart;
        leftEnd_ = pStart + pCount;
        const uint32_t rawRightStart = tiling_.n - leftEnd_;
        rightStart_ = (rawRightStart < leftEnd_) ? leftEnd_ : rawRightStart;
        rightEnd_ = tiling_.n - leftStart_;
        active_ = true;
        return true;
    }

    __aicore__ inline void BindGlobalBuffers(GM_ADDR x, GM_ADDR y, GM_ADDR A)
    {
        const uint64_t absIncx =
            (tiling_.incx > 0) ? static_cast<uint64_t>(tiling_.incx) : static_cast<uint64_t>(-tiling_.incx);
        const uint64_t absIncy =
            (tiling_.incy > 0) ? static_cast<uint64_t>(tiling_.incy) : static_cast<uint64_t>(-tiling_.incy);
        xGM_.SetGlobalBuffer(
            reinterpret_cast<__gm__ float*>(x), static_cast<uint64_t>(tiling_.n - 1U) * absIncx + 1ULL);
        yGM_.SetGlobalBuffer(
            reinterpret_cast<__gm__ float*>(y), static_cast<uint64_t>(tiling_.n - 1U) * absIncy + 1ULL);
        aGM_.SetGlobalBuffer(
            reinterpret_cast<__gm__ float*>(A), static_cast<uint64_t>(tiling_.n) * static_cast<uint64_t>(tiling_.lda));
    }

    __aicore__ inline void InitBuffers()
    {
        const uint32_t tileBytes = tiling_.tileM * static_cast<uint32_t>(sizeof(float));
        const uint32_t colBytes = SYR2_ARCH35_COL_CHUNK * static_cast<uint32_t>(sizeof(float));
        pipe_->InitBuffer(aInQue_, QUE_DEPTH, tileBytes);
        pipe_->InitBuffer(aOutQue_, QUE_DEPTH, tileBytes);
        pipe_->InitBuffer(bufXRow_, tileBytes);
        pipe_->InitBuffer(bufYRow_, tileBytes);
        pipe_->InitBuffer(bufXCol_, colBytes);
        pipe_->InitBuffer(bufYCol_, colBytes);
        if (tiling_.incx != 1 || tiling_.incy != 1) {
            pipe_->InitBuffer(bufWin_, SYR2_ARCH35_WIN_MAX_ELEMS * static_cast<uint32_t>(sizeof(float)));
        }
    }

    __aicore__ inline void GatherChunk(
        LocalTensor<float>& dstUb, LocalTensor<int32_t>& idxBuf, uint32_t off, uint32_t curChunk)
    {
        const uint64_t absInc =
            (activeGatherInc_ > 0) ? static_cast<uint64_t>(activeGatherInc_) : static_cast<uint64_t>(-activeGatherInc_);
        const int32_t strideBytes = static_cast<int32_t>(absInc * sizeof(float));
        SyncEvent<HardEvent::MTE2_V>(pipe_);
        CreateVecIndex(idxBuf, 0, curChunk);
        PipeBarrier<PIPE_V>();
        if (activeGatherInc_ > 0) {
            Muls(idxBuf, idxBuf, strideBytes, static_cast<int32_t>(curChunk));
        } else {
            Muls(idxBuf, idxBuf, -strideBytes, static_cast<int32_t>(curChunk));
            PipeBarrier<PIPE_V>();
            const int32_t baseOff = static_cast<int32_t>(curChunk - 1U) * strideBytes;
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
        const uint32_t rawChunk = static_cast<uint32_t>((SYR2_ARCH35_WIN_MAX_ELEMS - 1U) / absInc + 1U);
        const uint32_t chunkElems = (rawChunk / ALIGN_ELEMS) * ALIGN_ELEMS;
        if (chunkElems == 0U) {
            return;
        }
        activeGatherInc_ = spec.inc;
        DataCopyPadExtParams<float> noPad{false, 0U, 0U, 0.0F};
        LocalTensor<int32_t> idxBuf = aInQue_.AllocTensor<int32_t>();

        for (uint32_t off = 0U; off < spec.count; off += chunkElems) {
            const uint32_t curChunk = ((spec.count - off) > chunkElems) ? chunkElems : (spec.count - off);
            const uint64_t idxFirst = CalcStridedIdx(spec.logicalStart + off, tiling_.n, spec.inc);
            const uint64_t idxLast = CalcStridedIdx(spec.logicalStart + off + curChunk - 1U, tiling_.n, spec.inc);
            const uint64_t winStart = (idxFirst < idxLast) ? idxFirst : idxLast;
            const uint64_t winSpan = ((idxFirst < idxLast) ? (idxLast - idxFirst) : (idxFirst - idxLast)) + 1ULL;
            if (off > 0U) {
                SyncEvent<HardEvent::V_MTE2>(pipe_);
            }
            DataCopyExtParams cpWin{1U, static_cast<uint32_t>(winSpan * sizeof(float)), 0U, 0U, 0U};
            DataCopyPad(ubWin_, gm[winStart], cpWin, noPad);
            GatherChunk(dstUb, idxBuf, off, curChunk);
        }
        aInQue_.FreeTensor(idxBuf);
        if (!spec.forVector) {
            SyncEvent<HardEvent::V_S>(pipe_);
        }
    }

    __aicore__ inline void LoadVecRange(GlobalTensor<float>& gm, LocalTensor<float>& dstUb, const VecLoadSpec& spec)
    {
        const uint8_t rightPad = static_cast<uint8_t>((ALIGN_ELEMS - (spec.count % ALIGN_ELEMS)) % ALIGN_ELEMS);
        DataCopyPadExtParams<float> padZero{rightPad != 0U, 0U, rightPad, 0.0F};
        if (spec.inc == 1) {
            DataCopyExtParams cp{1U, spec.count * static_cast<uint32_t>(sizeof(float)), 0U, 0U, 0U};
            DataCopyPad(dstUb, gm[spec.logicalStart], cp, padZero);
            if (spec.forVector) {
                SyncEvent<HardEvent::MTE2_V>(pipe_);
            } else {
                SyncEvent<HardEvent::MTE2_S>(pipe_);
            }
            return;
        }
        const uint64_t absInc = (spec.inc > 0) ? static_cast<uint64_t>(spec.inc) : static_cast<uint64_t>(-spec.inc);
        if (absInc != 0ULL && absInc <= MAX_GATHER_STRIDE) {
            LoadVecViaGather(gm, dstUb, spec, absInc);
            return;
        }
        for (uint32_t i = 0U; i < spec.count; ++i) {
            dstUb.SetValue(i, gm.GetValue(CalcStridedIdx(spec.logicalStart + i, tiling_.n, spec.inc)));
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
        const uint64_t aOff = static_cast<uint64_t>(spec.colBase) * tiling_.lda + spec.rowOff;
        if (spec.batchCols > 1U && spec.curM == tiling_.lda && (spec.curM % ALIGN_ELEMS) == 0U) {
            DataCopyExtParams cp1d{1U, spec.batchCols * spec.curM * static_cast<uint32_t>(sizeof(float)), 0U, 0U, 0U};
            DataCopyPad(aIn, aGM_[aOff], cp1d, DataCopyPadExtParams<float>{false, 0U, 0U, 0.0F});
        } else {
            const uint32_t srcStride =
                (spec.batchCols > 1U) ? ((tiling_.lda - spec.curM) * static_cast<uint32_t>(sizeof(float))) : 0U;
            DataCopyExtParams cp2d{
                static_cast<uint16_t>(spec.batchCols), spec.curM * static_cast<uint32_t>(sizeof(float)), srcStride, 0U,
                0U};
            DataCopyPad(aIn, aGM_[aOff], cp2d, DataCopyPadExtParams<float>{false, 0U, 0U, 0.0F});
        }
        aInQue_.EnQue(aIn);
    }

    __aicore__ inline void ComputeABatch(const BatchCopySpec& spec, uint32_t colChunkBase, uint32_t alignedM)
    {
        LocalTensor<float> aIn = aInQue_.DeQue<float>();
        LocalTensor<float> aOut = aOutQue_.AllocTensor<float>();
        DataCopy(aOut, aIn, spec.batchCols * alignedM);
        aInQue_.FreeTensor(aIn);
        PipeBarrier<PIPE_V>();
        for (uint32_t b = 0U; b < spec.batchCols; ++b) {
            const uint32_t cIdx = (spec.colBase - colChunkBase) + b;
            const float scaleX = ubYCol_.GetValue(cIdx);
            const float scaleY = ubXCol_.GetValue(cIdx);
            Axpy(aOut[b * alignedM], ubXRow_, scaleX, spec.curM);
            PipeBarrier<PIPE_V>();
            Axpy(aOut[b * alignedM], ubYRow_, scaleY, spec.curM);
        }
        aOutQue_.EnQue(aOut);
    }

    __aicore__ inline void CopyABatchOut(const BatchCopySpec& spec)
    {
        LocalTensor<float> aOut = aOutQue_.DeQue<float>();
        const uint64_t aOff = static_cast<uint64_t>(spec.colBase) * tiling_.lda + spec.rowOff;
        if (spec.batchCols > 1U && spec.curM == tiling_.lda && (spec.curM % ALIGN_ELEMS) == 0U) {
            DataCopyExtParams cp1d{1U, spec.batchCols * spec.curM * static_cast<uint32_t>(sizeof(float)), 0U, 0U, 0U};
            DataCopyPad(aGM_[aOff], aOut, cp1d);
        } else {
            const uint32_t dstStride =
                (spec.batchCols > 1U) ? ((tiling_.lda - spec.curM) * static_cast<uint32_t>(sizeof(float))) : 0U;
            DataCopyExtParams cp2d{
                static_cast<uint16_t>(spec.batchCols), spec.curM * static_cast<uint32_t>(sizeof(float)), 0U, dstStride,
                0U};
            DataCopyPad(aGM_[aOff], aOut, cp2d);
        }
        aOutQue_.FreeTensor(aOut);
    }

    __aicore__ inline void ProcessInteriorTile(uint32_t colBase, uint32_t chunkCols, uint32_t rowOff, uint32_t curM)
    {
        const uint32_t alignedM = AlignUp8(curM);
        const uint32_t batchCols = CalcBatchCols(curM, alignedM, chunkCols);
        for (uint32_t c = 0U; c < chunkCols; c += batchCols) {
            const uint32_t curBatch = ((chunkCols - c) > batchCols) ? batchCols : (chunkCols - c);
            const BatchCopySpec spec{colBase + c, rowOff, curM, curBatch};
            CopyABatchIn(spec);
            ComputeABatch(spec, colBase, alignedM);
            CopyABatchOut(spec);
        }
    }

    __aicore__ inline void ProcessDiagColumn(uint32_t col, uint32_t rowStart, uint32_t rowLen, uint32_t cIdx)
    {
        const uint32_t xOff = rowStart - diagTileRowOff_;
        const uint32_t alignedLen = AlignUp8(rowLen);
        const float scaleX = ubYCol_.GetValue(cIdx);
        const float scaleY = ubXCol_.GetValue(cIdx);

        LocalTensor<float> aIn = aInQue_.AllocTensor<float>();
        const uint64_t aOff = static_cast<uint64_t>(col) * tiling_.lda + rowStart;
        DataCopyExtParams cp{1U, rowLen * static_cast<uint32_t>(sizeof(float)), 0U, 0U, 0U};
        DataCopyPad(aIn, aGM_[aOff], cp, DataCopyPadExtParams<float>{false, 0U, 0U, 0.0F});
        aInQue_.EnQue(aIn);

        LocalTensor<float> aInDeq = aInQue_.DeQue<float>();
        LocalTensor<float> aOut = aOutQue_.AllocTensor<float>();
        DataCopy(aOut, aInDeq, alignedLen);
        aInQue_.FreeTensor(aInDeq);
        PipeBarrier<PIPE_V>();
        if ((xOff % ALIGN_ELEMS) == 0U) {
            Axpy(aOut, ubXRow_[xOff], scaleX, rowLen);
            PipeBarrier<PIPE_V>();
            Axpy(aOut, ubYRow_[xOff], scaleY, rowLen);
        } else {
            SyncEvent<HardEvent::V_S>(pipe_);
            for (uint32_t i = 0U; i < rowLen; ++i) {
                const float v =
                    aOut.GetValue(i) + scaleX * ubXRow_.GetValue(xOff + i) + scaleY * ubYRow_.GetValue(xOff + i);
                aOut.SetValue(i, v);
            }
            SyncEvent<HardEvent::S_V>(pipe_);
        }
        aOutQue_.EnQue(aOut);

        LocalTensor<float> aOutDeq = aOutQue_.DeQue<float>();
        DataCopyPad(aGM_[aOff], aOutDeq, cp);
        aOutQue_.FreeTensor(aOutDeq);
    }

    __aicore__ inline void ProcessDiagTile(uint32_t colBase, uint32_t chunkCols, uint32_t rowOff, uint32_t curM)
    {
        diagTileRowOff_ = rowOff;
        const uint32_t rowEnd = rowOff + curM;
        for (uint32_t c = 0U; c < chunkCols; ++c) {
            const uint32_t col = colBase + c;
            const uint32_t rStart = (tiling_.uplo == ACLBLAS_UPPER) ? rowOff : ((col > rowOff) ? col : rowOff);
            const uint32_t rEnd =
                (tiling_.uplo == ACLBLAS_UPPER) ? ((col + 1U < rowEnd) ? (col + 1U) : rowEnd) : rowEnd;
            if (rStart < rEnd) {
                ProcessDiagColumn(col, rStart, rEnd - rStart, c);
            }
        }
    }

    __aicore__ inline void ProcessRowRange(
        uint32_t colBase, uint32_t chunkCols, uint32_t rangeStart, uint32_t rangeEnd, bool isInterior)
    {
        for (uint32_t rowOff = rangeStart; rowOff < rangeEnd; rowOff += tiling_.tileM) {
            const uint32_t curM = ((rangeEnd - rowOff) > tiling_.tileM) ? tiling_.tileM : (rangeEnd - rowOff);
            if (hasLoadedRows_) {
                SyncEvent<HardEvent::V_MTE2>(pipe_);
                SyncEvent<HardEvent::S_MTE2>(pipe_);
            }
            LoadVecRange(xGM_, ubXRow_, VecLoadSpec{rowOff, curM, tiling_.incx, true});
            if (tiling_.incx != 1 && tiling_.incy != 1) {
                SyncEvent<HardEvent::V_MTE2>(pipe_);
            }
            LoadVecRange(yGM_, ubYRow_, VecLoadSpec{rowOff, curM, tiling_.incy, true});
            hasLoadedRows_ = true;
            if (isInterior) {
                ProcessInteriorTile(colBase, chunkCols, rowOff, curM);
            } else {
                ProcessDiagTile(colBase, chunkCols, rowOff, curM);
            }
        }
    }

    __aicore__ inline void ProcessColChunk(uint32_t colBase, uint32_t chunkCols)
    {
        if (tiling_.uplo == ACLBLAS_UPPER) {
            if (colBase > 0U) {
                ProcessRowRange(colBase, chunkCols, 0U, colBase, true);
            }
            ProcessRowRange(colBase, chunkCols, colBase, colBase + chunkCols, false);
        } else {
            ProcessRowRange(colBase, chunkCols, colBase, colBase + chunkCols, false);
            if (colBase + chunkCols < tiling_.n) {
                ProcessRowRange(colBase, chunkCols, colBase + chunkCols, tiling_.n, true);
            }
        }
    }

    __aicore__ inline void ProcessColInterval(uint32_t cStart, uint32_t cEnd)
    {
        for (uint32_t colBase = cStart; colBase < cEnd; colBase += SYR2_ARCH35_COL_CHUNK) {
            const uint32_t chunkCols =
                ((cEnd - colBase) > SYR2_ARCH35_COL_CHUNK) ? SYR2_ARCH35_COL_CHUNK : (cEnd - colBase);
            if (hasLoadedCols_) {
                SyncEvent<HardEvent::S_MTE2>(pipe_);
                if (tiling_.incx != 1 || tiling_.incy != 1) {
                    SyncEvent<HardEvent::V_MTE2>(pipe_);
                }
            }
            LoadVecRange(xGM_, ubXCol_, VecLoadSpec{colBase, chunkCols, tiling_.incx, true});
            if (tiling_.incx != 1 && tiling_.incy != 1) {
                SyncEvent<HardEvent::V_MTE2>(pipe_);
            }
            LoadVecRange(yGM_, ubYCol_, VecLoadSpec{colBase, chunkCols, tiling_.incy, true});
            const uint32_t alignedCols = AlignUp8(chunkCols);
            Muls(ubXCol_, ubXCol_, tiling_.alpha, alignedCols);
            Muls(ubYCol_, ubYCol_, tiling_.alpha, alignedCols);
            SyncEvent<HardEvent::V_S>(pipe_);
            if (tiling_.incx != 1 || tiling_.incy != 1) {
                SyncEvent<HardEvent::V_MTE2>(pipe_);
            }
            hasLoadedCols_ = true;
            ProcessColChunk(colBase, chunkCols);
        }
    }

    Syr2TilingData tiling_{};
    TPipe* pipe_{nullptr};
    GlobalTensor<float> xGM_;
    GlobalTensor<float> yGM_;
    GlobalTensor<float> aGM_;
    TQue<QuePosition::VECIN, QUE_DEPTH> aInQue_;
    TQue<QuePosition::VECOUT, QUE_DEPTH> aOutQue_;
    TBuf<TPosition::VECCALC> bufXRow_;
    TBuf<TPosition::VECCALC> bufYRow_;
    TBuf<TPosition::VECCALC> bufXCol_;
    TBuf<TPosition::VECCALC> bufYCol_;
    TBuf<TPosition::VECCALC> bufWin_;
    LocalTensor<float> ubXRow_;
    LocalTensor<float> ubYRow_;
    LocalTensor<float> ubXCol_;
    LocalTensor<float> ubYCol_;
    LocalTensor<float> ubWin_;
    uint32_t leftStart_{0U};
    uint32_t leftEnd_{0U};
    uint32_t rightStart_{0U};
    uint32_t rightEnd_{0U};
    uint32_t diagTileRowOff_{0U};
    int64_t activeGatherInc_{1};
    bool active_{false};
    bool hasLoadedCols_{false};
    bool hasLoadedRows_{false};
};

} // namespace

__global__ __aicore__ void syr2_kernel(GM_ADDR x, GM_ADDR y, GM_ADDR A, const Syr2TilingData tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    Syr2Kernel kernel;
    kernel.Init(x, y, A, tiling, &pipe);
    kernel.Process();
}

aclError syr2_kernel_do(
    uint8_t* x, uint8_t* y, uint8_t* A, const Syr2TilingData& tiling, uint32_t numBlocks, void* stream)
{
    (void)aclrtGetLastError(ACL_RT_THREAD_LEVEL);
    syr2_kernel<<<numBlocks, nullptr, stream>>>(x, y, A, tiling);
    return aclrtGetLastError(ACL_RT_THREAD_LEVEL);
}
