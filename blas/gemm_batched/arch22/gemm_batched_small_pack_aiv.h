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

#include "gemm_batched_small_pack.h"

namespace gemm_batched22 {

template <typename T>
struct SmallPackAivOperand {
    uint32_t packElems;
    uint32_t nVal;
    uint32_t dVal;
    uint32_t ld;
    uint32_t nPad;
    uint32_t dPad;
    bool useGather;
};

template <typename T, bool TA, bool TB>
__aicore__ inline SmallPackAivOperand<T> MakePackAivOperand(
    const GemmBatched22Tiling& t, const SmallPackLayout& l, uint32_t subIdx)
{
    SmallPackAivOperand<T> op{};
    const uint32_t m = static_cast<uint32_t>(t.m);
    const uint32_t n = static_cast<uint32_t>(t.n);
    const uint32_t k = static_cast<uint32_t>(t.k);
    op.packElems = (subIdx == 0U) ? l.aSlotElems : l.bSlotElems;
    op.nVal = (subIdx == 0U) ? (TB ? k : n) : (TA ? m : k);
    op.dVal = (subIdx == 0U) ? (TB ? n : k) : (TA ? k : m);
    op.ld = (subIdx == 0U) ? static_cast<uint32_t>(t.ldb) : static_cast<uint32_t>(t.lda);
    op.nPad = (subIdx == 0U) ? (TB ? l.g.kPad : l.g.mPad) : (TA ? l.g.nPad : l.g.kPad);
    op.dPad = (subIdx == 0U) ? (TB ? l.g.mPad : l.g.kPad) : (TA ? l.g.kPad : l.g.nPad);
    op.useGather = (op.nVal * op.dPad <= 2048U);
    return op;
}

template <typename T>
__aicore__ inline void SmallPackAivIssueIter(
    const LocalTensor<T>& packUb, const LocalTensor<T>& rawUb, const LocalTensor<int32_t>& oneMatIdx,
    const LocalTensor<int32_t>& tmpIdx, const LocalTensor<uint16_t>& maskU16, const SmallPackAivOperand<T>& op,
    const GlobalTensor<uint64_t>& inPtrArr, GM_ADDR wsGm, const SmallPackLayout& l, uint32_t aicIdx, uint32_t subIdx,
    uint32_t begin, uint32_t end, uint32_t iter)
{
    const uint32_t base = begin + iter * l.g.group;
    const uint32_t count = (end - base < l.g.group) ? (end - base) : l.g.group;
    const uint32_t s = iter & 1U;
    if (iter >= 2U) {
        CrossCoreWaitFlag<2>(kPackFlagInputConsumed);
    }
    const uint64_t slotByteOff = static_cast<uint64_t>(aicIdx * l.numSlots + s) * l.slotStrideBytes;
    GlobalTensor<T> wsDst;
    wsDst.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(wsGm + slotByteOff + ((subIdx == 0U) ? 0ULL : l.aSlotBytes)));
    AivPackBatchToL2(
        packUb, rawUb, oneMatIdx, tmpIdx, maskU16, op.useGather, wsDst, inPtrArr, base, count, op.nVal, op.dVal, op.ld,
        op.nPad, op.dPad);
    CrossCoreSetFlag<2, PIPE_MTE3>(kPackFlagInputReady);
}

template <typename T>
struct SmallPackAivPackBufs {
    TBuf<TPosition::VECCALC> packBuf;
    TBuf<TPosition::VECCALC> rawBuf;
    TBuf<TPosition::VECCALC> oneMatIdxBuf;
    TBuf<TPosition::VECCALC> tmpIdxBuf;
    TBuf<TPosition::VECCALC> maskBuf;
    TBuf<TPosition::VECCALC> rowIdxBuf;
    TBuf<TPosition::VECCALC> rowMaskBuf;
    LocalTensor<T> packUb;
    LocalTensor<T> rawUb;
    LocalTensor<int32_t> oneMatIdx;
    LocalTensor<int32_t> tmpIdx;
    LocalTensor<uint16_t> maskU16;
    LocalTensor<int32_t> rowIdx;

    __aicore__ inline void Init(
        TPipe& pipe, const SmallPackAivOperand<T>& op, uint32_t rawBufElems, uint32_t idxElems, uint32_t cIdxElems)
    {
        const uint32_t maxIdx = (idxElems > cIdxElems) ? idxElems : cIdxElems;
        pipe.InitBuffer(packBuf, op.packElems * sizeof(T));
        pipe.InitBuffer(rawBuf, rawBufElems * sizeof(T));
        pipe.InitBuffer(oneMatIdxBuf, maxIdx * sizeof(int32_t));
        pipe.InitBuffer(tmpIdxBuf, maxIdx * sizeof(int32_t));
        pipe.InitBuffer(maskBuf, idxElems * sizeof(T));
        pipe.InitBuffer(rowIdxBuf, 64U * sizeof(int32_t));
        pipe.InitBuffer(rowMaskBuf, 64U * sizeof(T));
        packUb = packBuf.Get<T>();
        rawUb = rawBuf.Get<T>();
        oneMatIdx = oneMatIdxBuf.Get<int32_t>();
        tmpIdx = tmpIdxBuf.Get<int32_t>();
        maskU16 = maskBuf.Get<uint16_t>();
        rowIdx = rowIdxBuf.Get<int32_t>();
        if (op.useGather) {
            BuildSingleMatGatherTables<T>(
                oneMatIdx, maskU16, rowIdx, rowMaskBuf.Get<uint16_t>(), op.nVal, op.dVal, op.dPad);
        }
    }
};

template <typename T, bool TA, bool TB>
__aicore__ inline void RunSmallPackAiv(
    TPipe& pipe, GM_ADDR aarray, GM_ADDR barray, GM_ADDR carray, GM_ADDR wsGm, const GemmBatched22Tiling& t,
    const SmallPackLayout& l)
{
    const uint32_t aicIdx = GetBlockIdx() >> 1;
    const uint32_t subIdx = GetSubBlockIdx();
    uint32_t begin = 0U;
    uint32_t end = 0U;
    ComputeBatchRange(t.batchCount, aicIdx, GetBlockNum(), begin, end);
    if (begin >= end || l.g.group == 0U) {
        return;
    }
    const uint32_t numIters = (end - begin + l.g.group - 1U) / l.g.group;
    const SmallPackAivOperand<T> op = MakePackAivOperand<T, TA, TB>(t, l, subIdx);
    GlobalTensor<uint64_t> inPtrArr;
    inPtrArr.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>((subIdx == 0U) ? barray : aarray));
    for (uint32_t p = begin; p < end; p += 8U) {
        DataCachePreload(inPtrArr[p], static_cast<int16_t>(0));
    }
    const uint32_t idxElems = op.useGather ? (op.nVal * op.dPad) : 16U;
    const uint32_t rawInNeed = l.g.group * op.nVal * op.dVal + 16U;
    const uint32_t rawBufElems = ((rawInNeed + 15U) / 16U) * 16U;

    SmallPackAivPackBufs<T> pb;
    pb.Init(pipe, op, rawBufElems, idxElems, 16U);
    for (uint32_t iter = 0U; iter < numIters; ++iter) {
        SmallPackAivIssueIter(
            pb.packUb, pb.rawUb, pb.oneMatIdx, pb.tmpIdx, pb.maskU16, op, inPtrArr, wsGm, l, aicIdx, subIdx, begin, end,
            iter);
    }
}

template <typename T, bool TA, bool TB>
__aicore__ inline void RunSmallCubeAivPackMix(
    GM_ADDR aarray, GM_ADDR barray, GM_ADDR carray, GM_ADDR wsGm, const GemmBatched22Tiling& t)
{
    const SmallPackLayout l = MakeSmallPackLayout(t, sizeof(T));
    TPipe pipe;
    if ASCEND_IS_AIC {
        RunSmallPackAic<T, TA, TB>(pipe, carray, wsGm, t, l);
    }
    if ASCEND_IS_AIV {
        RunSmallPackAiv<T, TA, TB>(pipe, aarray, barray, carray, wsGm, t, l);
    }
}

} // namespace gemm_batched22
