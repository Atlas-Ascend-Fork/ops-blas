/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file icamax_kernel.cpp
 * \brief Device side implementation and kernel entry of aclblasIcamax (arch22, Atlas A2/A3).
 */

#include "icamax_kernel.h"

namespace Icamax {

__aicore__ inline float AbsScalar(float value) { return value >= 0.0F ? value : -value; }

__aicore__ inline uint32_t MinU32(uint32_t lhs, uint32_t rhs) { return lhs < rhs ? lhs : rhs; }

// Index carried as a raw 32-bit pattern in a float slot so (value, index) moves as one 8-byte copy.
__aicore__ inline float PackIndexBits(uint32_t index)
{
    union IndexBits {
        uint32_t raw;
        float value;
    } bits;
    bits.raw = index;
    return bits.value;
}

__aicore__ inline uint32_t UnpackIndexBits(float value)
{
    union IndexBits {
        uint32_t raw;
        float value;
    } bits;
    bits.value = value;
    return bits.raw;
}

__aicore__ inline void IcamaxKernel::Init(GM_ADDR x, GM_ADDR result, GM_ADDR workspace, const IcamaxTilingData& tiling)
{
    blockIdx_ = static_cast<uint32_t>(GetBlockIdx());
    usedCoreNum_ = tiling.usedCoreNum;
    incx_ = tiling.incx;

    const uint32_t prefix = blockIdx_ < tiling.remainderGroups ? blockIdx_ : tiling.remainderGroups;
    start_ = (blockIdx_ * tiling.perCoreGroups + prefix) * ICAMAX_GROUP_COMPLEX;
    count_ = tiling.perCoreGroups * ICAMAX_GROUP_COMPLEX;
    if (blockIdx_ < tiling.remainderGroups) {
        count_ += ICAMAX_GROUP_COMPLEX;
    }
    if (blockIdx_ + 1U == tiling.usedCoreNum) {
        count_ += tiling.tailCount;
    }
    mainCount_ = count_ / ICAMAX_GROUP_COMPLEX * ICAMAX_GROUP_COMPLEX;
    strideChunk_ = tiling.strideChunk;
    offsetStart_ = tiling.offsetStart;
    if (strideChunk_ != 0U) {
        tileStep_ = strideChunk_;
    }

    const uint64_t spanComplex =
        incx_ == 1U ? static_cast<uint64_t>(tiling.n) :
                      static_cast<uint64_t>(tiling.n == 0U ? 0U : tiling.n - 1U) * static_cast<uint64_t>(incx_) + 1U;
    xGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(x), spanComplex * FLOATS_PER_COMPLEX);
    const uint64_t summaryFloats = static_cast<uint64_t>(usedCoreNum_) * ICAMAX_WORKSPACE_WORDS_PER_CORE;
    const uint64_t workspaceFloats =
        static_cast<uint64_t>(offsetStart_) + (strideChunk_ == 0U ? 0U : 2U * strideChunk_);
    workspaceGm_.SetGlobalBuffer(
        reinterpret_cast<__gm__ float*>(workspace), workspaceFloats > summaryFloats ? workspaceFloats : summaryFloats);
    resultGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(result), 1);

    pipe_.InitBuffer(inQueue_, BUFFER_NUM, TILE_FLOATS * BYTE_LEN_4);
    const uint32_t summaryBytes = static_cast<uint32_t>(usedCoreNum_) * ICAMAX_WORKSPACE_WORDS_PER_CORE * BYTE_LEN_4;
    pipe_.InitBuffer(summaryQueue_, 1, (summaryBytes + BYTES_PER_BLOCK - 1U) / BYTES_PER_BLOCK * BYTES_PER_BLOCK);
    pipe_.InitBuffer(outQueue_, 1, BYTES_PER_BLOCK);
    pipe_.InitBuffer(resultQueue_, 1, BYTES_PER_BLOCK);
    pipe_.InitBuffer(maxBuf_, BYTES_PER_BLOCK);
    pipe_.InitBuffer(workBuf_, WORK_FLOATS * BYTE_LEN_4);
    pipe_.InitBuffer(maskBuf_, MASK_BYTES);
    if (strideChunk_ != 0U) {
        // Offsets are 0, 1, 2*incx, 2*incx+1, ... relative to the span start, built on the host.
        const uint32_t offsetFloats = 2U * strideChunk_;
        pipe_.InitBuffer(offsetBuf_, offsetFloats * BYTE_LEN_4);
        pipe_.InitBuffer(compactBuf_, offsetFloats * BYTE_LEN_4);
        DataCopy(offsetBuf_.Get<float>(), workspaceGm_[offsetStart_], offsetFloats);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    }
}

__aicore__ inline void IcamaxKernel::SyncVectorToScalar()
{
    const event_t eventId = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
    SetFlag<HardEvent::V_S>(eventId);
    WaitFlag<HardEvent::V_S>(eventId);
}

__aicore__ inline void IcamaxKernel::SyncScalarToVector()
{
    const event_t eventId = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_V));
    SetFlag<HardEvent::S_V>(eventId);
    WaitFlag<HardEvent::S_V>(eventId);
}

__aicore__ inline void IcamaxKernel::Process()
{
    bestValue_ = NEG_MAX;
    bestIndex_ = ICAMAX_INVALID_INDEX;
    bestTileOffset_ = 0U;
    bestFromTile_ = false;

    // Netlib seeds IX = 1: a NaN first score keeps the result at 1.
    bool firstIsNan = false;
    if (blockIdx_ == 0U) {
        const float real = xGm_.GetValue(0U);
        const float imag = xGm_.GetValue(1U);
        firstIsNan = (real != real) || (imag != imag);
    }

    if (!firstIsNan) {
        ScanRange();
        ScanRemainder();
        ResolveIndex();
    }

    WriteCoreResult();

    SyncAll();

    if (blockIdx_ == 0U) {
        Finalize(firstIsNan);
    }
}

__aicore__ inline void IcamaxKernel::ScanRange()
{
    if (mainCount_ == 0U) {
        return;
    }

    const uint32_t tileTotal = (mainCount_ + tileStep_ - 1U) / tileStep_;
    uint32_t nextTile = 0U;
    const uint32_t prefetch = MinU32(BUFFER_NUM - 1U, tileTotal);
    for (; nextTile < prefetch; ++nextTile) {
        CopyInTile(nextTile * tileStep_, TileLen(nextTile));
    }
    for (uint32_t tile = 0U; tile < tileTotal; ++tile) {
        if (nextTile < tileTotal) {
            CopyInTile(nextTile * tileStep_, TileLen(nextTile));
            ++nextTile;
        }
        ComputeTile(tile * tileStep_, TileLen(tile));
    }
}

__aicore__ inline void IcamaxKernel::ScanRemainder()
{
    // Fewer than ICAMAX_GROUP_COMPLEX complex elements are left over on the last core at most.
    // Scalar comparison matches Netlib exactly: NaN never satisfies ">", so it never wins.
    for (uint32_t i = mainCount_; i < count_; ++i) {
        const uint64_t physical = static_cast<uint64_t>(start_ + i) * static_cast<uint64_t>(incx_);
        const float real = xGm_.GetValue(physical * FLOATS_PER_COMPLEX);
        const float imag = xGm_.GetValue(physical * FLOATS_PER_COMPLEX + 1U);
        const float value = AbsScalar(real) + AbsScalar(imag);
        if (value > bestValue_) {
            bestValue_ = value;
            bestIndex_ = start_ + i;
            bestFromTile_ = false;
        }
    }
}

__aicore__ inline uint32_t IcamaxKernel::TileLen(uint32_t tile) const
{
    return MinU32(tileStep_, mainCount_ - tile * tileStep_);
}

// |Re| + |Im| of one tile: Abs over the 2n interleaved floats, then fold adjacent pairs.
__aicore__ inline void IcamaxKernel::ScoreTile(LocalTensor<float>& score, uint32_t floatCount)
{
    Abs(score, score, floatCount);
    PipeBarrier<PIPE_V>();
    // PairReduceSum allows at most 255 repeats per call.
    uint32_t repeats = floatCount / FLOATS_PER_REPEAT;
    uint32_t processed = 0U;
    while (repeats > 0U) {
        const uint32_t batch = MinU32(repeats, MAX_REPEATS);
        PairReduceSum(score[processed / FLOATS_PER_COMPLEX], score[processed], batch, FLOATS_PER_REPEAT, 1U, 1U, 8U);
        processed += batch * FLOATS_PER_REPEAT;
        repeats -= batch;
    }
    PipeBarrier<PIPE_V>();
}

__aicore__ inline void IcamaxKernel::CopyInTile(uint32_t offset, uint32_t count)
{
    LocalTensor<float> local = inQueue_.AllocTensor<float>();
    if (incx_ == 1U) {
        DataCopy(local, xGm_[static_cast<uint64_t>(start_ + offset) * FLOATS_PER_COMPLEX], count * FLOATS_PER_COMPLEX);
    } else if (strideChunk_ != 0U) {
        // One batched copy of the contiguous span covering this tile's strided elements; the
        // consumer Gathers the wanted elements out of it.
        const uint64_t spanOffset =
            static_cast<uint64_t>(start_ + offset) * static_cast<uint64_t>(incx_) * FLOATS_PER_COMPLEX;
        const uint32_t spanFloats = (count - 1U) * incx_ * FLOATS_PER_COMPLEX + FLOATS_PER_COMPLEX;
        DataCopyExtParams copyParams{1U, spanFloats * BYTE_LEN_4, 0U, 0U, 0U};
        DataCopyPadExtParams<float> padParams{true, 0U, 0U, 0.0F};
        DataCopyPad(local, xGm_[spanOffset], copyParams, padParams);
    } else {
        // Stride too large for a span copy: keep the scalar gather (repo precedent: sasum).
        for (uint32_t i = 0U; i < count; ++i) {
            const uint64_t physical = static_cast<uint64_t>(start_ + offset + i) * static_cast<uint64_t>(incx_);
            local.SetValue(i * FLOATS_PER_COMPLEX, xGm_.GetValue(physical * FLOATS_PER_COMPLEX));
            local.SetValue(i * FLOATS_PER_COMPLEX + 1U, xGm_.GetValue(physical * FLOATS_PER_COMPLEX + 1U));
        }
        // Scalar writes to UB are not ordered against the consumer's vector reads by the queue.
        SyncScalarToVector();
    }
    inQueue_.EnQue(local);
}

__aicore__ inline void IcamaxKernel::ComputeTile(uint32_t offset, uint32_t count)
{
    LocalTensor<float> span = inQueue_.DeQue<float>();
    LocalTensor<float> score = span;
    if (strideChunk_ != 0U) {
        score = compactBuf_.Get<float>();
        Gather(score, span, offsetBuf_.Get<float>().ReinterpretCast<uint32_t>(), 0U, count * FLOATS_PER_COMPLEX);
        PipeBarrier<PIPE_V>();
    }
    const uint32_t floatCount = count * FLOATS_PER_COMPLEX;
    // Compare/Reduce work on whole 64-float repeats; pad the tail with the sentinel.
    const uint32_t aligned = (count + FLOATS_PER_REPEAT - 1U) / FLOATS_PER_REPEAT * FLOATS_PER_REPEAT;

    ScoreTile(score, floatCount);
    if (aligned > count) {
        Duplicate(score[count], NEG_MAX, aligned - count);
        PipeBarrier<PIPE_V>();
    }

    LocalTensor<float> tileMax = maxBuf_.Get<float>();
    ReduceMax(tileMax, score, workBuf_.Get<float>(), aligned, false);
    SyncVectorToScalar();
    float value = tileMax.GetValue(0U);
    if (value != value) {
        // NaN in the tile: re-scan on the scalar unit, where NaN never wins a strict ">".
        value = NEG_MAX;
        for (uint32_t i = 0U; i < count; ++i) {
            const float element = score.GetValue(i);
            if (element == element && element > value) {
                value = element;
            }
        }
    }

    if (value > bestValue_) {
        bestValue_ = value;
        if (mainCount_ <= tileStep_) {
            // Single-tile range: resolve the index from the scores still in UB.
            LocateFirstIndex(score, count, offset);
            bestFromTile_ = false;
        } else {
            bestTileOffset_ = offset;
            bestFromTile_ = true;
        }
    }

    SyncScalarToVector();
    inQueue_.FreeTensor(span);
}

// Re-read the winning tile once and resolve the smallest index holding bestValue_.
__aicore__ inline void IcamaxKernel::ResolveIndex()
{
    if (!bestFromTile_ || bestValue_ <= NEG_MAX) {
        return;
    }
    const uint32_t tileCount = TileLen(bestTileOffset_ / tileStep_);
    CopyInTile(bestTileOffset_, tileCount);
    LocalTensor<float> span = inQueue_.DeQue<float>();
    LocalTensor<float> score = span;
    if (strideChunk_ != 0U) {
        score = compactBuf_.Get<float>();
        Gather(score, span, offsetBuf_.Get<float>().ReinterpretCast<uint32_t>(), 0U, tileCount * FLOATS_PER_COMPLEX);
        PipeBarrier<PIPE_V>();
    }
    const uint32_t floatCount = tileCount * FLOATS_PER_COMPLEX;
    const uint32_t aligned = (tileCount + FLOATS_PER_REPEAT - 1U) / FLOATS_PER_REPEAT * FLOATS_PER_REPEAT;

    ScoreTile(score, floatCount);
    if (aligned > tileCount) {
        Duplicate(score[tileCount], NEG_MAX, aligned - tileCount);
        PipeBarrier<PIPE_V>();
    }
    LocateFirstIndex(score, tileCount, bestTileOffset_);
    SyncScalarToVector();
    inQueue_.FreeTensor(span);
}

__aicore__ inline void IcamaxKernel::LocateFirstIndex(LocalTensor<float>& score, uint32_t count, uint32_t offset)
{
    const uint32_t aligned = (count + FLOATS_PER_REPEAT - 1U) / FLOATS_PER_REPEAT * FLOATS_PER_REPEAT;
    LocalTensor<uint8_t> mask = maskBuf_.Get<uint8_t>();
    CompareScalar(mask, score, bestValue_, CMPMODE::EQ, aligned);
    SyncVectorToScalar();

    // One 32-bit word of the bit-packed compare mask covers 32 elements.
    const LocalTensor<uint32_t> words = mask.ReinterpretCast<uint32_t>();
    uint32_t local = 0U;
    for (uint32_t word = 0U; word < aligned / 32U; ++word) {
        uint32_t bits = words.GetValue(word);
        if (bits == 0U) {
            continue;
        }
        uint32_t bit = 0U;
        while ((bits & 1U) == 0U) {
            bits >>= 1U;
            ++bit;
        }
        local = word * 32U + bit;
        break;
    }

    // Padding holds -FLT_MAX, so the first set bit always lies in [0, count) and is the smallest
    // index of the tie group.
    bestIndex_ = start_ + offset + local;
}

__aicore__ inline void IcamaxKernel::WriteCoreResult()
{
    LocalTensor<float> out = outQueue_.AllocTensor<float>();
    out.SetValue(0U, bestValue_);
    out.SetValue(1U, PackIndexBits(bestIndex_));
    const event_t eventId = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_MTE3));
    SetFlag<HardEvent::S_MTE3>(eventId);
    WaitFlag<HardEvent::S_MTE3>(eventId);
    outQueue_.EnQue(out);

    LocalTensor<float> ready = outQueue_.DeQue<float>();
    DataCopyExtParams copyParams{1U, static_cast<uint32_t>(ICAMAX_WORKSPACE_WORDS_PER_CORE * BYTE_LEN_4), 0U, 0U, 0U};
    DataCopyPad(workspaceGm_[static_cast<uint64_t>(blockIdx_) * ICAMAX_WORKSPACE_WORDS_PER_CORE], ready, copyParams);
    outQueue_.FreeTensor(ready);
}

__aicore__ inline void IcamaxKernel::Finalize(bool firstIsNan)
{
    const uint32_t summaryBytes = static_cast<uint32_t>(usedCoreNum_ * ICAMAX_WORKSPACE_WORDS_PER_CORE * BYTE_LEN_4);
    LocalTensor<float> summary = summaryQueue_.AllocTensor<float>();
    DataCopyExtParams copyParams{1U, summaryBytes, 0U, 0U, 0U};
    DataCopyPadExtParams<float> padParams{true, 0U, 0U, 0.0F};
    DataCopyPad(summary, workspaceGm_[0], copyParams, padParams);
    summaryQueue_.EnQue(summary);

    LocalTensor<float> ready = summaryQueue_.DeQue<float>();
    const event_t eventId = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_S));
    SetFlag<HardEvent::MTE2_S>(eventId);
    WaitFlag<HardEvent::MTE2_S>(eventId);

    float bestValue = NEG_MAX;
    uint32_t bestIndex = ICAMAX_INVALID_INDEX;
    for (uint32_t core = 0U; core < usedCoreNum_; ++core) {
        const float value = ready.GetValue(core * ICAMAX_WORKSPACE_WORDS_PER_CORE);
        const float indexBits = ready.GetValue(core * ICAMAX_WORKSPACE_WORDS_PER_CORE + 1U);
        const uint32_t index = UnpackIndexBits(indexBits);
        if (index == ICAMAX_INVALID_INDEX) {
            continue;
        }
        // Core order is index order and each core reports its smallest index, so strict ">"
        // keeps the globally smallest index on ties.
        if (value > bestValue) {
            bestValue = value;
            bestIndex = index;
        }
    }
    summaryQueue_.FreeTensor(ready);

    int32_t out = (firstIsNan || bestIndex == ICAMAX_INVALID_INDEX) ? 1 : static_cast<int32_t>(bestIndex + 1U);
    LocalTensor<int32_t> resultLocal = resultQueue_.AllocTensor<int32_t>();
    resultLocal.SetValue(0, out);
    const event_t eventSToMTE3 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_MTE3));
    SetFlag<HardEvent::S_MTE3>(eventSToMTE3);
    WaitFlag<HardEvent::S_MTE3>(eventSToMTE3);
    resultQueue_.EnQue(resultLocal);

    LocalTensor<int32_t> resultReady = resultQueue_.DeQue<int32_t>();
    DataCopyParams resultParams{1U, static_cast<uint16_t>(BYTE_LEN_4), 0U, 0U};
    DataCopyPad(resultGm_, resultReady, resultParams);
    resultQueue_.FreeTensor(resultReady);
}

} // namespace Icamax

__global__ __aicore__ void icamax_kernel(GM_ADDR x, GM_ADDR result, GM_ADDR workspace, IcamaxTilingData tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    Icamax::IcamaxKernel op;
    op.Init(x, result, workspace, tiling);
    op.Process();
}

aclError icamax_kernel_do(
    GM_ADDR x, GM_ADDR result, GM_ADDR workspace, const IcamaxTilingData& tiling, uint32_t numBlocks, void* stream)
{
    // 发射前清线程级残留错误，保证返回值只上报本次发射自身的失败（issue #1181 先例）
    (void)aclrtGetLastError(ACL_RT_THREAD_LEVEL);
    icamax_kernel<<<numBlocks, nullptr, stream>>>(x, result, workspace, tiling);
    return aclrtGetLastError(ACL_RT_THREAD_LEVEL);
}
