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
#include "sger_tiling.h"

using namespace AscendC;

namespace {

constexpr uint32_t ALIGN_ELEMS = 8U;
constexpr uint32_t QUE_DEPTH = 2U;
constexpr uint32_t TILE_M_ELEMS = 4096U;
constexpr uint32_t Y_CHUNK_COLS = 128U;
constexpr uint32_t WIN_MAX_ELEMS = 4096U;
constexpr uint32_t MAX_BATCH_COLS = 128U;
constexpr uint32_t MAX_GATHER_STRIDE = (WIN_MAX_ELEMS - 1U) / (ALIGN_ELEMS - 1U);

struct VecLoadSpec {
    uint32_t logicalStart;
    uint32_t count;
    uint32_t totalLen;
    int32_t inc;
    bool forVector;
};

struct BatchCopySpec {
    uint32_t colBase;
    uint32_t rowOff;
    uint32_t curM;
    uint32_t batchCols;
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

class SgerKernel {
public:
    __aicore__ inline SgerKernel() = default;

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR A, const SgerTilingData& tiling, TPipe* pipeIn)
    {
        pipe_ = pipeIn;
        m_ = tiling.m;
        n_ = tiling.n;
        lda_ = tiling.lda;
        incx_ = tiling.incx;
        incy_ = tiling.incy;
        alpha_ = tiling.alpha;
        tileM_ = TILE_M_ELEMS;
        colsPerBlock_ = tiling.colsPerBlock;
        if (!CalcCoreBounds(tiling.useCoreNum)) {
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
        ubX_ = bufX_.Get<float>();
        ubY_ = bufY_.Get<float>();
        ubWin_ = (incx_ != 1 || incy_ != 1) ? bufWin_.Get<float>() : ubY_;

        for (uint32_t colChunk = 0U; colChunk < colCount_; colChunk += Y_CHUNK_COLS) {
            const uint32_t chunkCols = ((colCount_ - colChunk) > Y_CHUNK_COLS) ? Y_CHUNK_COLS : (colCount_ - colChunk);
            if (colChunk > 0U) {
                SyncEvent<HardEvent::S_MTE2>(pipe_);
                if (incy_ != 1) {
                    SyncEvent<HardEvent::V_MTE2>(pipe_);
                }
            }
            const VecLoadSpec ySpec{colStart_ + colChunk, chunkCols, n_, incy_, false};
            LoadVecRange(yGM_, ubY_, ySpec);
            if (incy_ != 1 && incx_ != 1) {
                SyncEvent<HardEvent::V_MTE2>(pipe_);
            }
            ProcessColChunk(colChunk, chunkCols);
        }
    }

private:
    __aicore__ inline bool CalcCoreBounds(uint32_t useCoreNum)
    {
        const uint32_t blockIdx = GetBlockIdx();
        if (m_ == 0U || n_ == 0U || tileM_ == 0U || colsPerBlock_ == 0U || blockIdx >= useCoreNum) {
            active_ = false;
            return false;
        }
        colStart_ = blockIdx * colsPerBlock_;
        if (colStart_ >= n_) {
            active_ = false;
            return false;
        }
        const uint32_t remainCols = n_ - colStart_;
        colCount_ = (remainCols < colsPerBlock_) ? remainCols : colsPerBlock_;
        active_ = (colCount_ > 0U);
        return active_;
    }

    __aicore__ inline void BindGlobalBuffers(GM_ADDR x, GM_ADDR y, GM_ADDR A)
    {
        const uint64_t absIncx =
            (incx_ > 0) ? static_cast<uint64_t>(incx_) : static_cast<uint64_t>(-static_cast<int64_t>(incx_));
        const uint64_t absIncy =
            (incy_ > 0) ? static_cast<uint64_t>(incy_) : static_cast<uint64_t>(-static_cast<int64_t>(incy_));
        xGM_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(x), static_cast<uint64_t>(m_ - 1U) * absIncx + 1ULL);
        yGM_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(y), static_cast<uint64_t>(n_ - 1U) * absIncy + 1ULL);
        aGM_.SetGlobalBuffer(
            reinterpret_cast<__gm__ float*>(A), static_cast<uint64_t>(n_) * static_cast<uint64_t>(lda_));
    }

    __aicore__ inline void InitBuffers()
    {
        const uint32_t tileBytes = tileM_ * static_cast<uint32_t>(sizeof(float));
        pipe_->InitBuffer(aInQue_, QUE_DEPTH, tileBytes);
        pipe_->InitBuffer(aOutQue_, QUE_DEPTH, tileBytes);
        pipe_->InitBuffer(bufX_, tileBytes);
        pipe_->InitBuffer(bufY_, Y_CHUNK_COLS * static_cast<uint32_t>(sizeof(float)));
        if (incx_ != 1 || incy_ != 1) {
            pipe_->InitBuffer(bufWin_, WIN_MAX_ELEMS * static_cast<uint32_t>(sizeof(float)));
        }
    }

    __aicore__ inline void GatherChunk(
        LocalTensor<float>& dstUb, LocalTensor<int32_t>& idxBuf, uint32_t off, uint32_t curChunk)
    {
        const uint64_t absInc = (activeInc_ > 0) ? static_cast<uint64_t>(activeInc_) :
                                                   static_cast<uint64_t>(-static_cast<int64_t>(activeInc_));
        const int32_t strideBytes = static_cast<int32_t>(absInc * sizeof(float));
        SyncEvent<HardEvent::MTE2_V>(pipe_);
        CreateVecIndex(idxBuf, 0, curChunk);
        PipeBarrier<PIPE_V>();
        if (activeInc_ > 0) {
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
        const uint32_t rawChunk = static_cast<uint32_t>((WIN_MAX_ELEMS - 1U) / absInc + 1U);
        const uint32_t chunkElems = (rawChunk / ALIGN_ELEMS) * ALIGN_ELEMS;
        if (chunkElems == 0U) {
            return;
        }
        activeInc_ = spec.inc;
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
        const uint64_t absInc =
            (spec.inc > 0) ? static_cast<uint64_t>(spec.inc) : static_cast<uint64_t>(-static_cast<int64_t>(spec.inc));
        if (absInc != 0ULL && absInc <= MAX_GATHER_STRIDE) {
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
        uint32_t batch = tileM_ / alignedM;
        if (batch > maxCols) {
            batch = maxCols;
        }
        if (batch > MAX_BATCH_COLS) {
            batch = MAX_BATCH_COLS;
        }
        if (batch > 1U) {
            const uint64_t strideBytes = static_cast<uint64_t>(lda_ - curM) * sizeof(float);
            if (strideBytes > UINT32_MAX) {
                batch = 1U;
            }
        }
        return (batch == 0U) ? 1U : batch;
    }

    __aicore__ inline void CopyABatchIn(const BatchCopySpec& spec)
    {
        LocalTensor<float> aIn = aInQue_.AllocTensor<float>();
        const uint64_t aOff = static_cast<uint64_t>(spec.colBase) * lda_ + spec.rowOff;
        if (spec.batchCols > 1U && spec.curM == lda_ && (spec.curM % ALIGN_ELEMS) == 0U) {
            DataCopyExtParams cp1d{1U, spec.batchCols * spec.curM * static_cast<uint32_t>(sizeof(float)), 0U, 0U, 0U};
            DataCopyPad(aIn, aGM_[aOff], cp1d, DataCopyPadExtParams<float>{false, 0U, 0U, 0.0F});
        } else {
            const uint32_t srcStride =
                (spec.batchCols > 1U) ? ((lda_ - spec.curM) * static_cast<uint32_t>(sizeof(float))) : 0U;
            DataCopyExtParams cp2d{
                static_cast<uint16_t>(spec.batchCols), spec.curM * static_cast<uint32_t>(sizeof(float)), srcStride, 0U,
                0U};
            DataCopyPad(aIn, aGM_[aOff], cp2d, DataCopyPadExtParams<float>{false, 0U, 0U, 0.0F});
        }
        aInQue_.EnQue(aIn);
    }

    __aicore__ inline void ComputeABatch(const BatchCopySpec& spec, uint32_t colChunk, uint32_t alignedM)
    {
        LocalTensor<float> aIn = aInQue_.DeQue<float>();
        LocalTensor<float> aOut = aOutQue_.AllocTensor<float>();
        DataCopy(aOut, aIn, spec.batchCols * alignedM);
        aInQue_.FreeTensor(aIn);
        PipeBarrier<PIPE_V>();
        for (uint32_t b = 0U; b < spec.batchCols; ++b) {
            const float scale = alpha_ * ubY_.GetValue((spec.colBase - colStart_ - colChunk) + b);
            Axpy(aOut[b * alignedM], ubX_, scale, spec.curM);
        }
        aOutQue_.EnQue(aOut);
    }

    __aicore__ inline void CopyABatchOut(const BatchCopySpec& spec)
    {
        LocalTensor<float> aOut = aOutQue_.DeQue<float>();
        const uint64_t aOff = static_cast<uint64_t>(spec.colBase) * lda_ + spec.rowOff;
        if (spec.batchCols > 1U && spec.curM == lda_ && (spec.curM % ALIGN_ELEMS) == 0U) {
            DataCopyExtParams cp1d{1U, spec.batchCols * spec.curM * static_cast<uint32_t>(sizeof(float)), 0U, 0U, 0U};
            DataCopyPad(aGM_[aOff], aOut, cp1d);
        } else {
            const uint32_t dstStride =
                (spec.batchCols > 1U) ? ((lda_ - spec.curM) * static_cast<uint32_t>(sizeof(float))) : 0U;
            DataCopyExtParams cp2d{
                static_cast<uint16_t>(spec.batchCols), spec.curM * static_cast<uint32_t>(sizeof(float)), 0U, dstStride,
                0U};
            DataCopyPad(aGM_[aOff], aOut, cp2d);
        }
        aOutQue_.FreeTensor(aOut);
    }

    __aicore__ inline void ProcessColChunk(uint32_t colChunk, uint32_t chunkCols)
    {
        for (uint32_t rowOff = 0U; rowOff < m_; rowOff += tileM_) {
            const uint32_t curM = ((m_ - rowOff) > tileM_) ? tileM_ : (m_ - rowOff);
            const uint32_t alignedM = AlignUp8(curM);
            if (rowOff > 0U || colChunk > 0U) {
                SyncEvent<HardEvent::V_MTE2>(pipe_);
                if (incx_ != 1) {
                    SyncEvent<HardEvent::S_MTE2>(pipe_);
                }
            }
            const VecLoadSpec xSpec{rowOff, curM, m_, incx_, true};
            LoadVecRange(xGM_, ubX_, xSpec);

            const uint32_t batchCols = CalcBatchCols(curM, alignedM, chunkCols);
            for (uint32_t c = 0U; c < chunkCols; c += batchCols) {
                const uint32_t curBatch = ((chunkCols - c) > batchCols) ? batchCols : (chunkCols - c);
                const BatchCopySpec spec{colStart_ + colChunk + c, rowOff, curM, curBatch};
                CopyABatchIn(spec);
                ComputeABatch(spec, colChunk, alignedM);
                CopyABatchOut(spec);
            }
        }
    }

    TPipe* pipe_{nullptr};
    GlobalTensor<float> xGM_;
    GlobalTensor<float> yGM_;
    GlobalTensor<float> aGM_;
    TQue<QuePosition::VECIN, QUE_DEPTH> aInQue_;
    TQue<QuePosition::VECOUT, QUE_DEPTH> aOutQue_;
    TBuf<TPosition::VECCALC> bufX_;
    TBuf<TPosition::VECCALC> bufY_;
    TBuf<TPosition::VECCALC> bufWin_;
    LocalTensor<float> ubX_;
    LocalTensor<float> ubY_;
    LocalTensor<float> ubWin_;
    uint32_t m_{0U};
    uint32_t n_{0U};
    uint32_t lda_{0U};
    uint32_t tileM_{0U};
    uint32_t colsPerBlock_{0U};
    uint32_t colStart_{0U};
    uint32_t colCount_{0U};
    int32_t incx_{1};
    int32_t incy_{1};
    int32_t activeInc_{1};
    float alpha_{0.0F};
    bool active_{false};
};

} // namespace

__global__ __aicore__ void sger_kernel(const SgerTilingData tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    SgerKernel kernel;
    kernel.Init(
        reinterpret_cast<GM_ADDR>(tiling.x), reinterpret_cast<GM_ADDR>(tiling.y), reinterpret_cast<GM_ADDR>(tiling.A),
        tiling, &pipe);
    kernel.Process();
}

void sger_kernel_do(const SgerTilingData& tiling, uint32_t numBlocks, void* stream)
{
    sger_kernel<<<numBlocks, nullptr, stream>>>(tiling);
}
