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
__aicore__ inline void SmallPackAivStoreOutput(
    const LocalTensor<T>& srcUb, const LocalTensor<T>& rawUb, TBuf<TPosition::VECCALC>& cRowPatBuf,
    const uint64_t* myCPtrs, uint32_t myCnt, uint32_t cRingMatElems, uint32_t cPackedSlot, uint32_t m, uint32_t n,
    uint32_t ldc, uint32_t nPad, bool useGatherMaskStore)
{
    if (useGatherMaskStore) {
        const GatherMaskParams gmp{1U, static_cast<uint16_t>(n), static_cast<uint16_t>((nPad * sizeof(T)) / 32U), 0U};
        uint64_t rsvdCnt = 0ULL;
        if constexpr (sizeof(T) == 2) {
            auto pat = cRowPatBuf.Get<uint16_t>();
            for (uint32_t q = 0U; q < myCnt; ++q) {
                GatherMask(rawUb[q * cPackedSlot], srcUb[q * cRingMatElems], pat, true, nPad, gmp, rsvdCnt);
            }
        } else {
            auto pat = cRowPatBuf.Get<uint32_t>();
            for (uint32_t q = 0U; q < myCnt; ++q) {
                GatherMask(rawUb[q * cPackedSlot], srcUb[q * cRingMatElems], pat, true, nPad, gmp, rsvdCnt);
            }
        }
        SyncEv<HardEvent::V_MTE3>();
        const DataCopyExtParams flatSt{1U, static_cast<uint32_t>(m * n * sizeof(T)), 0U, 0U, 0U};
        for (uint32_t q = 0U; q < myCnt; ++q) {
            GlobalTensor<T> cg;
            cg.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(myCPtrs[q]));
            DataCopyPad(cg, rawUb[q * cPackedSlot], flatSt);
        }
        return;
    }
    SyncEv<HardEvent::V_MTE3>();
    for (uint32_t q = 0U; q < myCnt; ++q) {
        GlobalTensor<T> cg;
        cg.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(myCPtrs[q]));
        SmallMixStoreC(cg, srcUb[q * cRingMatElems], m, n, ldc, nPad);
    }
}

template <typename T>
__aicore__ inline bool SmallPackAivLoadOldC(
    const LocalTensor<T>& oldIn, const LocalTensor<T>& rawUb, const uint64_t* myCPtrs, uint32_t myCnt, uint32_t m,
    uint32_t n, uint32_t ldc, uint32_t nPad, uint32_t cElems, bool betaZero, bool useCGatherTable)
{
    if (betaZero) {
        return false;
    }
    uint16_t cStrideElems = 0U;
    const bool cContig = useCGatherTable && (ldc == m) &&
                         CheckUniformPtrStrideElems(myCPtrs, myCnt, sizeof(T), sizeof(T), cStrideElems) &&
                         (myCnt == 1U || static_cast<uint32_t>(cStrideElems) == m * n);
    if (cContig) {
        GlobalTensor<T> cg0;
        cg0.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(myCPtrs[0]));
        DataCopyPad(
            rawUb, cg0, DataCopyExtParams{1U, myCnt * m * n * static_cast<uint32_t>(sizeof(T)), 0U, 0U, 0U},
            DataCopyPadExtParams<T>{false, 0, 0, 0});
        return true;
    }
    for (uint32_t q = 0U; q < myCnt; ++q) {
        GlobalTensor<T> cg;
        cg.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(myCPtrs[q]));
        SmallMixLoadC(oldIn[q * cElems], cg, m, n, ldc, nPad);
    }
    return false;
}

template <typename T>
__aicore__ inline void SmallPackAivUnpackOldC(
    const LocalTensor<T>& oldIn, const LocalTensor<T>& rawUb, const LocalTensor<int32_t>& cMatIdx,
    const LocalTensor<int32_t>& tmpIdx, uint32_t myCnt, uint32_t cElems, uint32_t cOneMat, uint32_t rawCMatBytes)
{
    for (uint32_t q = 0U; q < myCnt; ++q) {
        if (q == 0U) {
            Gather(oldIn, rawUb, cMatIdx.template ReinterpretCast<uint32_t>(), 0U, cOneMat);
        } else {
            Adds(tmpIdx, cMatIdx, static_cast<int32_t>(q * rawCMatBytes), cOneMat);
            PipeBarrier<PIPE_V>();
            Gather(oldIn[q * cElems], rawUb, tmpIdx.template ReinterpretCast<uint32_t>(), 0U, cOneMat);
        }
        PipeBarrier<PIPE_V>();
    }
}

template <typename T>
__aicore__ inline void SmallPackAivEpilogueStep(
    const LocalTensor<float>& prod, const LocalTensor<T>& oldIn, const LocalTensor<float>& oldF32,
    const LocalTensor<T>& rawUb, const LocalTensor<int32_t>& cMatIdx, const LocalTensor<int32_t>& tmpIdx,
    TBuf<TPosition::VECCALC>& cRowPatBuf, const GlobalTensor<uint64_t>& cp, GM_ADDR wsGm, const GemmBatched22Tiling& t,
    const SmallPackLayout& l, uint32_t aicIdx, uint32_t base, uint32_t qBegin, uint32_t myCnt, uint32_t s,
    bool betaZero, bool useCGatherTable, bool useGatherMaskStore, uint32_t cPackedSlot)
{
    const uint32_t m = static_cast<uint32_t>(t.m);
    const uint32_t n = static_cast<uint32_t>(t.n);
    uint64_t myCPtrs[16];
    for (uint32_t q = 0U; q < myCnt; ++q) {
        myCPtrs[q] = cp.GetValue(base + qBegin + q);
    }
    const uint32_t activeElems = myCnt * l.g.cElems;
    const uint64_t slotByteOff = static_cast<uint64_t>(aicIdx * l.numSlots + s) * l.slotStrideBytes;
    GlobalTensor<float> wsC;
    wsC.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(wsGm + slotByteOff + l.aSlotBytes + l.bSlotBytes));
    DataCopyPad(
        prod, wsC[static_cast<uint64_t>(qBegin) * l.g.cElems],
        DataCopyExtParams{1U, static_cast<uint32_t>(activeElems * sizeof(float)), 0U, 0U, 0U},
        DataCopyPadExtParams<float>{false, 0, 0, 0});

    const bool cContig = SmallPackAivLoadOldC<T>(
        oldIn, rawUb, myCPtrs, myCnt, m, n, static_cast<uint32_t>(t.ldc), l.g.nPad, l.g.cElems, betaZero,
        useCGatherTable);
    SyncEv<HardEvent::MTE2_V>();
    if (cContig) {
        SmallPackAivUnpackOldC<T>(oldIn, rawUb, cMatIdx, tmpIdx, myCnt, l.g.cElems, n * l.g.nPad, m * n * sizeof(T));
    }
    SmallMixApplyAlphaBeta(prod, oldIn, oldF32, t, activeElems, betaZero);
    if constexpr (sizeof(T) == 2) {
        Cast(oldIn, prod, RoundMode::CAST_ROUND, activeElems);
        if (useGatherMaskStore) {
            PipeBarrier<PIPE_V>();
        }
        SmallPackAivStoreOutput(
            oldIn, rawUb, cRowPatBuf, myCPtrs, myCnt, l.g.cElems, cPackedSlot, m, n, static_cast<uint32_t>(t.ldc),
            l.g.nPad, useGatherMaskStore);
    } else {
        SmallPackAivStoreOutput(
            prod, rawUb, cRowPatBuf, myCPtrs, myCnt, l.g.cElems, cPackedSlot, m, n, static_cast<uint32_t>(t.ldc),
            l.g.nPad, useGatherMaskStore);
    }
    SyncEv<HardEvent::MTE3_MTE2>();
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
    const uint32_t s = l.singleSlot ? 0U : (iter & 1U);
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
__aicore__ inline void InitPackMixCTables(
    TBuf<TPosition::VECCALC>& cRowPatBuf, const LocalTensor<int32_t>& rowIdx, const LocalTensor<int32_t>& cMatIdx,
    uint32_t m, uint32_t n, uint32_t nPad, bool useGatherMaskStore, bool useCGatherTable)
{
    if (useGatherMaskStore) {
        if constexpr (sizeof(T) == 2) {
            BuildRowBitmask<uint16_t>(cRowPatBuf.Get<uint16_t>(), m, 16U);
        } else {
            BuildRowBitmask<uint32_t>(cRowPatBuf.Get<uint32_t>(), m, 8U);
        }
        if (!useCGatherTable) {
            SyncEv<HardEvent::S_V>();
        }
    }
    if (useCGatherTable) {
        for (uint32_t c = 0U; c < nPad; ++c) {
            rowIdx.SetValue(c, static_cast<int32_t>((c < m) ? (c * sizeof(T)) : 0U));
        }
        SyncEv<HardEvent::S_V>();
        for (uint32_t r = 0U; r < n; ++r) {
            Adds(cMatIdx[r * nPad], rowIdx, static_cast<int32_t>(r * m * sizeof(T)), nPad);
        }
        PipeBarrier<PIPE_V>();
    }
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

template <typename T>
struct SmallPackAivMixBufs {
    TBuf<TPosition::VECIN> prodBuf;
    TBuf<TPosition::VECIN> oldBuf;
    TBuf<TPosition::VECCALC> oldF32Buf;
    TBuf<TPosition::VECCALC> cMatIdxBuf;
    TBuf<TPosition::VECCALC> cRowPatBuf;
    LocalTensor<float> oldF32;

    __aicore__ inline void Init(TPipe& pipe, uint32_t maxMyElems, uint32_t cIdxElems)
    {
        pipe.InitBuffer(prodBuf, maxMyElems * sizeof(float));
        pipe.InitBuffer(oldBuf, maxMyElems * sizeof(T));
        pipe.InitBuffer(cMatIdxBuf, cIdxElems * sizeof(int32_t));
        pipe.InitBuffer(cRowPatBuf, 32U);
        if constexpr (sizeof(T) == 2) {
            pipe.InitBuffer(oldF32Buf, maxMyElems * sizeof(float));
            oldF32 = oldF32Buf.Get<float>();
        }
    }
};

template <typename T>
__aicore__ inline void SmallPackAivRunMixLoop(
    TPipe& pipe, const SmallPackAivPackBufs<T>& pb, const SmallPackAivOperand<T>& op,
    const GlobalTensor<uint64_t>& inPtrArr, GM_ADDR carray, GM_ADDR wsGm, const GemmBatched22Tiling& t,
    const SmallPackLayout& l, uint32_t aicIdx, uint32_t subIdx, uint32_t begin, uint32_t end, uint32_t numIters,
    bool useCGather, uint32_t cIdxElems, uint32_t cPackedSlot)
{
    GlobalTensor<uint64_t> cp;
    cp.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(carray));
    for (uint32_t p = begin; p < end; p += 8U) {
        DataCachePreload(cp[p], static_cast<int16_t>(0));
    }
    SmallPackAivMixBufs<T> mb;
    mb.Init(pipe, ((l.g.group + 1U) / 2U) * l.g.cElems, cIdxElems);
    const uint32_t m = static_cast<uint32_t>(t.m);
    const uint32_t n = static_cast<uint32_t>(t.n);
    const bool useGatherMaskStore = (static_cast<uint32_t>(t.ldc) == m) && (m < l.g.nPad) && (l.g.nPad <= 64U);
    InitPackMixCTables<T>(
        mb.cRowPatBuf, pb.rowIdx, mb.cMatIdxBuf.template Get<int32_t>(), m, n, l.g.nPad, useGatherMaskStore,
        useCGather);

    SmallPackAivIssueIter(
        pb.packUb, pb.rawUb, pb.oneMatIdx, pb.tmpIdx, pb.maskU16, op, inPtrArr, wsGm, l, aicIdx, subIdx, begin, end,
        0U);
    const bool betaZero = (t.flags & GB22_FLAG_BETA_ZERO) != 0U;
    for (uint32_t iter = 0U; iter < numIters; ++iter) {
        if (iter + 1U < numIters) {
            SmallPackAivIssueIter(
                pb.packUb, pb.rawUb, pb.oneMatIdx, pb.tmpIdx, pb.maskU16, op, inPtrArr, wsGm, l, aicIdx, subIdx, begin,
                end, iter + 1U);
        }
        const uint32_t base = begin + iter * l.g.group;
        const uint32_t count = (end - base < l.g.group) ? (end - base) : l.g.group;
        CrossCoreWaitFlag<2>(kPackFlagCubeOutReady);
        const uint32_t sub0Cnt = (l.aSlotElems > l.bSlotElems) ? (count / 2U) : ((count + 1U) / 2U);
        const uint32_t qBegin = (subIdx == 0U) ? 0U : sub0Cnt;
        const uint32_t qEnd = (subIdx == 0U) ? sub0Cnt : count;
        if (qEnd > qBegin) {
            SmallPackAivEpilogueStep<T>(
                mb.prodBuf.template Get<float>(), mb.oldBuf.template Get<T>(), mb.oldF32, pb.rawUb,
                mb.cMatIdxBuf.template Get<int32_t>(), pb.tmpIdx, mb.cRowPatBuf, cp, wsGm, t, l, aicIdx, base, qBegin,
                qEnd - qBegin, l.singleSlot ? 0U : (iter & 1U), betaZero, useCGather, useGatherMaskStore, cPackedSlot);
        }
        if (iter + 2U < numIters) {
            CrossCoreSetFlag<2, PIPE_MTE3>(kPackFlagCubeOutFree);
        }
    }
}

template <typename T, bool TA, bool TB, bool DirectOut>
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
    const uint32_t m = static_cast<uint32_t>(t.m);
    const uint32_t n = static_cast<uint32_t>(t.n);
    const uint32_t idxElems = op.useGather ? (op.nVal * op.dPad) : 16U;
    const bool useCGather = (!DirectOut) && (n * l.g.nPad <= 2048U);
    const uint32_t cIdxElems = useCGather ? (n * l.g.nPad) : 16U;
    constexpr uint32_t kC0 = 32U / sizeof(T);
    const uint32_t cPackedSlot = ((m * n + kC0 - 1U) / kC0) * kC0;
    const uint32_t rawInNeed = l.g.group * op.nVal * op.dVal + 16U;
    const uint32_t rawOutNeed = DirectOut ? 0U : (((l.g.group + 1U) / 2U) * cPackedSlot + 16U);
    const uint32_t rawBufElems = ((((rawInNeed > rawOutNeed) ? rawInNeed : rawOutNeed) + 15U) / 16U) * 16U;

    SmallPackAivPackBufs<T> pb;
    pb.Init(pipe, op, rawBufElems, idxElems, cIdxElems);
    if constexpr (DirectOut) {
        for (uint32_t iter = 0U; iter < numIters; ++iter) {
            SmallPackAivIssueIter(
                pb.packUb, pb.rawUb, pb.oneMatIdx, pb.tmpIdx, pb.maskU16, op, inPtrArr, wsGm, l, aicIdx, subIdx, begin,
                end, iter);
        }
        return;
    }
    SmallPackAivRunMixLoop<T>(
        pipe, pb, op, inPtrArr, carray, wsGm, t, l, aicIdx, subIdx, begin, end, numIters, useCGather, cIdxElems,
        cPackedSlot);
}

template <typename T, bool TA, bool TB, bool DirectOut>
__aicore__ inline void RunSmallCubeAivPackMix(
    GM_ADDR aarray, GM_ADDR barray, GM_ADDR carray, GM_ADDR wsGm, const GemmBatched22Tiling& t)
{
    const SmallPackLayout l = MakeSmallPackLayout(t, sizeof(T), DirectOut);
    TPipe pipe;
    if ASCEND_IS_AIC {
        RunSmallPackAic<T, TA, TB, DirectOut>(pipe, carray, wsGm, t, l);
    }
    if ASCEND_IS_AIV {
        RunSmallPackAiv<T, TA, TB, DirectOut>(pipe, aarray, barray, carray, wsGm, t, l);
    }
}

} // namespace gemm_batched22
