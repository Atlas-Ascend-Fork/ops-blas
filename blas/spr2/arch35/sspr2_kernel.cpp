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
#include "sspr2_tiling_data.h"

using namespace AscendC;

namespace {

constexpr uint32_t ALIGN_ELEMS = 8U;
constexpr uint32_t QUE_DEPTH = BUFFER_NUM;
constexpr uint32_t MAX_GATHER_STRIDE = (SSPR2_ARCH35_WIN_MAX_ELEMS - 1U) / (ALIGN_ELEMS - 1U);

struct VecLoadSpec {
    uint32_t logicalStart;
    uint32_t count;
    int64_t inc;
    bool forVector;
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

__aicore__ inline uint64_t PackedColOffset(uint32_t col, uint32_t rowStart, uint32_t n, uint32_t uplo)
{
    const uint64_t col64 = static_cast<uint64_t>(col);
    if (uplo == ACLBLAS_UPPER) {
        return (col64 * (col64 + 1ULL)) / 2ULL + static_cast<uint64_t>(rowStart);
    }
    const uint64_t base = (col64 * (2ULL * static_cast<uint64_t>(n) - col64 + 1ULL)) / 2ULL;
    return base + static_cast<uint64_t>(rowStart - col);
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

class Sspr2Kernel {
public:
    __aicore__ inline Sspr2Kernel() = default;

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR ap, const Sspr2TilingData& tiling, TPipe* pipeIn)
    {
        tiling_ = tiling;
        pipe_ = pipeIn;
        if (!CalcCorePairRange()) {
            return;
        }
        BindGlobalBuffers(x, y, ap);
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

    __aicore__ inline void BindGlobalBuffers(GM_ADDR x, GM_ADDR y, GM_ADDR ap)
    {
        const uint64_t absIncx =
            (tiling_.incx > 0) ? static_cast<uint64_t>(tiling_.incx) : static_cast<uint64_t>(-tiling_.incx);
        const uint64_t absIncy =
            (tiling_.incy > 0) ? static_cast<uint64_t>(tiling_.incy) : static_cast<uint64_t>(-tiling_.incy);
        const uint64_t apLen = (static_cast<uint64_t>(tiling_.n) * (static_cast<uint64_t>(tiling_.n) + 1ULL)) / 2ULL;
        xGM_.SetGlobalBuffer(
            reinterpret_cast<__gm__ float*>(x), static_cast<uint64_t>(tiling_.n - 1U) * absIncx + 1ULL);
        yGM_.SetGlobalBuffer(
            reinterpret_cast<__gm__ float*>(y), static_cast<uint64_t>(tiling_.n - 1U) * absIncy + 1ULL);
        apGM_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(ap), apLen);
    }

    __aicore__ inline void InitBuffers()
    {
        const uint32_t tileBytes = tiling_.tileM * static_cast<uint32_t>(sizeof(float));
        const uint32_t colBytes = SSPR2_ARCH35_COL_CHUNK * static_cast<uint32_t>(sizeof(float));
        pipe_->InitBuffer(apInQue_, QUE_DEPTH, tileBytes);
        pipe_->InitBuffer(apOutQue_, QUE_DEPTH, tileBytes);
        pipe_->InitBuffer(bufXRow_, tileBytes);
        pipe_->InitBuffer(bufYRow_, tileBytes);
        pipe_->InitBuffer(bufXCol_, colBytes);
        pipe_->InitBuffer(bufYCol_, colBytes);
        if (tiling_.incx != 1 || tiling_.incy != 1) {
            pipe_->InitBuffer(bufWin_, SSPR2_ARCH35_WIN_MAX_ELEMS * static_cast<uint32_t>(sizeof(float)));
        }
    }

    __aicore__ inline void GatherChunk(
        LocalTensor<float>& dstUb, LocalTensor<int32_t>& idxBuf, uint32_t off, uint32_t curChunk)
    {
        const uint64_t absInc =
            (activeInc_ > 0) ? static_cast<uint64_t>(activeInc_) : static_cast<uint64_t>(-activeInc_);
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
        const uint32_t rawChunk = static_cast<uint32_t>((SSPR2_ARCH35_WIN_MAX_ELEMS - 1U) / absInc + 1U);
        const uint32_t chunkElems = (rawChunk / ALIGN_ELEMS) * ALIGN_ELEMS;
        if (chunkElems == 0U) {
            return;
        }
        activeInc_ = spec.inc;
        DataCopyPadExtParams<float> noPad{false, 0U, 0U, 0.0F};
        LocalTensor<int32_t> idxBuf = apInQue_.AllocTensor<int32_t>();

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
        apInQue_.FreeTensor(idxBuf);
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

    __aicore__ inline void UpdatePackedSlice(uint32_t col, uint32_t rowStart, uint32_t rowLen, uint32_t cIdx)
    {
        const uint32_t xOff = rowStart - tileRowOff_;
        const uint32_t alignedLen = AlignUp8(rowLen);
        const float scaleX = ubYCol_.GetValue(cIdx);
        const float scaleY = ubXCol_.GetValue(cIdx);
        const uint64_t apOff = PackedColOffset(col, rowStart, tiling_.n, tiling_.uplo);
        DataCopyExtParams cp{1U, rowLen * static_cast<uint32_t>(sizeof(float)), 0U, 0U, 0U};

        LocalTensor<float> apIn = apInQue_.AllocTensor<float>();
        DataCopyPad(apIn, apGM_[apOff], cp, DataCopyPadExtParams<float>{false, 0U, 0U, 0.0F});
        apInQue_.EnQue(apIn);

        LocalTensor<float> apInDeq = apInQue_.DeQue<float>();
        LocalTensor<float> apOut = apOutQue_.AllocTensor<float>();
        DataCopy(apOut, apInDeq, alignedLen);
        apInQue_.FreeTensor(apInDeq);
        PipeBarrier<PIPE_V>();
        if ((xOff % ALIGN_ELEMS) == 0U) {
            Axpy(apOut, ubXRow_[xOff], scaleX, rowLen);
            PipeBarrier<PIPE_V>();
            Axpy(apOut, ubYRow_[xOff], scaleY, rowLen);
        } else {
            SyncEvent<HardEvent::V_S>(pipe_);
            for (uint32_t i = 0U; i < rowLen; ++i) {
                const float v =
                    apOut.GetValue(i) + scaleX * ubXRow_.GetValue(xOff + i) + scaleY * ubYRow_.GetValue(xOff + i);
                apOut.SetValue(i, v);
            }
            SyncEvent<HardEvent::S_V>(pipe_);
        }
        apOutQue_.EnQue(apOut);

        LocalTensor<float> apOutDeq = apOutQue_.DeQue<float>();
        DataCopyPad(apGM_[apOff], apOutDeq, cp);
        apOutQue_.FreeTensor(apOutDeq);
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
            tileRowOff_ = rowOff;
            const uint32_t rowEnd = rowOff + curM;
            for (uint32_t c = 0U; c < chunkCols; ++c) {
                const uint32_t col = colBase + c;
                const uint32_t rStart =
                    isInterior ? rowOff : ((tiling_.uplo == ACLBLAS_UPPER) ? rowOff : ((col > rowOff) ? col : rowOff));
                const uint32_t rEnd =
                    isInterior ?
                        rowEnd :
                        ((tiling_.uplo == ACLBLAS_UPPER) ? ((col + 1U < rowEnd) ? (col + 1U) : rowEnd) : rowEnd);
                if (rStart < rEnd) {
                    UpdatePackedSlice(col, rStart, rEnd - rStart, c);
                }
            }
        }
    }

    __aicore__ inline void ProcessColInterval(uint32_t cStart, uint32_t cEnd)
    {
        for (uint32_t colBase = cStart; colBase < cEnd; colBase += SSPR2_ARCH35_COL_CHUNK) {
            const uint32_t chunkCols =
                ((cEnd - colBase) > SSPR2_ARCH35_COL_CHUNK) ? SSPR2_ARCH35_COL_CHUNK : (cEnd - colBase);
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
    }

    Sspr2TilingData tiling_{};
    TPipe* pipe_{nullptr};
    GlobalTensor<float> xGM_;
    GlobalTensor<float> yGM_;
    GlobalTensor<float> apGM_;
    TQue<QuePosition::VECIN, QUE_DEPTH> apInQue_;
    TQue<QuePosition::VECOUT, QUE_DEPTH> apOutQue_;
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
    uint32_t tileRowOff_{0U};
    int64_t activeInc_{1};
    bool active_{false};
    bool hasLoadedCols_{false};
    bool hasLoadedRows_{false};
};

} // namespace

__global__ __aicore__ void sspr2_kernel(GM_ADDR x, GM_ADDR y, GM_ADDR ap, const Sspr2TilingData tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    Sspr2Kernel kernel;
    kernel.Init(x, y, ap, tiling, &pipe);
    kernel.Process();
}

aclError sspr2_kernel_do(
    uint8_t* x, uint8_t* y, uint8_t* ap, const Sspr2TilingData& tiling, uint32_t numBlocks, void* stream)
{
    (void)aclrtGetLastError(ACL_RT_THREAD_LEVEL);
    sspr2_kernel<<<numBlocks, nullptr, stream>>>(x, y, ap, tiling);
    return aclrtGetLastError(ACL_RT_THREAD_LEVEL);
}
