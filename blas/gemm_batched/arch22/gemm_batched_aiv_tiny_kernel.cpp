/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "gemm_batched_device_common.h"

#include "gemm_batched_kernel.h"

namespace {

using namespace gemm_batched22;

__aicore__ inline bool CheckUniformStride(
    const LocalTensor<uint64_t>& ptrs, uint32_t cnt, uint32_t elemBytes, uint64_t& baseAddr, uint32_t& gapBytes)
{
    baseAddr = ptrs.GetValue(0);
    gapBytes = 0U;
    if (cnt <= 1U) {
        return true;
    }
    const uint64_t p1 = ptrs.GetValue(1);
    if (p1 < baseAddr + elemBytes) {
        return false;
    }
    const uint64_t stride = p1 - baseAddr;
    if (stride - elemBytes > 0xFFFFFFFFULL) {
        return false;
    }
    for (uint32_t i = 2U; i < cnt; ++i) {
        if (ptrs.GetValue(i) != baseAddr + static_cast<uint64_t>(i) * stride) {
            return false;
        }
    }
    gapBytes = static_cast<uint32_t>(stride - elemBytes);
    return true;
}

// ============================================================================
// 1. Scale Kernel: C = beta * C (handles k == 0 or alpha == 0).
// ============================================================================
template <typename T>
__aicore__ inline void ScaleColumnChunks(
    const GlobalTensor<T>& cg, const LocalTensor<T>& inUb, const LocalTensor<T>& outUb, const LocalTensor<float>& f32Ub,
    uint64_t colBase, uint32_t m, float beta, bool betaZero)
{
    constexpr uint32_t kChunk = 4096U;
    const DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
    for (uint32_t row = 0U; row < m; row += kChunk) {
        const uint32_t len = (m - row < kChunk) ? (m - row) : kChunk;
        const DataCopyExtParams ext{1U, static_cast<uint32_t>(len * sizeof(T)), 0U, 0U, 0U};
        if (betaZero) {
            DataCopyPad(cg[colBase + row], outUb, ext);
            SyncEv<HardEvent::MTE3_S>();
            continue;
        }
        DataCopyPad(inUb, cg[colBase + row], ext, padParams);
        SyncEv<HardEvent::MTE2_V>();
        if constexpr (sizeof(T) == 2) {
            Cast(f32Ub, inUb, RoundMode::CAST_NONE, len);
            PipeBarrier<PIPE_V>();
            Muls(f32Ub, f32Ub, beta, len);
            PipeBarrier<PIPE_V>();
            Cast(outUb, f32Ub, RoundMode::CAST_ROUND, len);
        } else {
            Muls(outUb, inUb, beta, len);
        }
        SyncEv<HardEvent::V_MTE3>();
        DataCopyPad(cg[colBase + row], outUb, ext);
        SyncEv<HardEvent::MTE3_MTE2>();
    }
}

template <typename T>
__aicore__ inline void RunScaleKernel(GM_ADDR carray, const GemmBatched22Tiling& t)
{
    if (t.n <= 0 || t.m <= 0) {
        return;
    }
    constexpr uint32_t kChunk = 4096U;
    TPipe pipe;
    TBuf<TPosition::VECIN> inBuf;
    TBuf<TPosition::VECOUT> outBuf;
    TBuf<TPosition::VECCALC> fp32Buf;
    pipe.InitBuffer(inBuf, kChunk * sizeof(T));
    pipe.InitBuffer(outBuf, kChunk * sizeof(T));
    LocalTensor<float> f32Ub;
    if constexpr (sizeof(T) == 2) {
        pipe.InitBuffer(fp32Buf, kChunk * sizeof(float));
        f32Ub = fp32Buf.Get<float>();
    }
    auto inUb = inBuf.Get<T>();
    auto outUb = outBuf.Get<T>();
    const bool betaZero = (t.flags & GB22_FLAG_BETA_ZERO) != 0U;
    if (betaZero) {
        Duplicate<T>(outUb, static_cast<T>(0.0f), kChunk);
        SyncEv<HardEvent::V_MTE3>();
    }
    GlobalTensor<uint64_t> cp;
    cp.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(carray));
    const uint64_t n64 = static_cast<uint64_t>(t.n);
    const uint64_t totalCols = static_cast<uint64_t>(t.batchCount) * n64;
    uint32_t prevBatch = 0xFFFFFFFFU;
    GlobalTensor<T> cg;
    for (uint64_t task = GetBlockIdx(); task < totalCols; task += GetBlockNum()) {
        const uint32_t batch = static_cast<uint32_t>(task / n64);
        const uint64_t col = task % n64;
        if (batch != prevBatch) {
            BindPtr(cg, cp, batch);
            prevBatch = batch;
        }
        ScaleColumnChunks<T>(
            cg, inUb, outUb, f32Ub, col * static_cast<uint64_t>(t.ldc), static_cast<uint32_t>(t.m), t.beta, betaZero);
    }
}

// ============================================================================
// 2. Tiny 1x1x1 Ultra-High-Batch Kernel.
// ============================================================================
template <typename T>
struct Tiny1x1Buffers {
    TBuf<TPosition::VECIN> aPtrBuf;
    TBuf<TPosition::VECIN> bPtrBuf;
    TBuf<TPosition::VECIN> cPtrBuf;
    TBuf<TPosition::VECIN> aBuf;
    TBuf<TPosition::VECIN> bBuf;
    TBuf<TPosition::VECIN> cInBuf;
    TBuf<TPosition::VECOUT> cOutBuf;
    TBuf<TPosition::VECCALC> afBuf;
    TBuf<TPosition::VECCALC> bfBuf;
    TBuf<TPosition::VECCALC> cfBuf;
    LocalTensor<float> afUb;
    LocalTensor<float> bfUb;
    LocalTensor<float> cfUb;

    __aicore__ inline void Init(TPipe& pipe)
    {
        constexpr uint32_t kGroup = 256U;
        pipe.InitBuffer(aPtrBuf, kGroup * sizeof(uint64_t));
        pipe.InitBuffer(bPtrBuf, kGroup * sizeof(uint64_t));
        pipe.InitBuffer(cPtrBuf, kGroup * sizeof(uint64_t));
        pipe.InitBuffer(aBuf, kGroup * 32U);
        pipe.InitBuffer(bBuf, kGroup * 32U);
        pipe.InitBuffer(cInBuf, kGroup * 32U);
        pipe.InitBuffer(cOutBuf, kGroup * 32U);
        if constexpr (sizeof(T) == 2) {
            pipe.InitBuffer(afBuf, kGroup * 16U * sizeof(float));
            pipe.InitBuffer(bfBuf, kGroup * 16U * sizeof(float));
            pipe.InitBuffer(cfBuf, kGroup * 16U * sizeof(float));
            afUb = afBuf.Get<float>();
            bfUb = bfBuf.Get<float>();
            cfUb = cfBuf.Get<float>();
        }
    }
};

template <typename T>
__aicore__ inline void Tiny1x1ComputeVec(
    const LocalTensor<T>& aUb, const LocalTensor<T>& bUb, const LocalTensor<T>& cInUb, const LocalTensor<T>& cOutUb,
    const LocalTensor<float>& afUb, const LocalTensor<float>& bfUb, const LocalTensor<float>& cfUb,
    const GemmBatched22Tiling& t, uint32_t vLen, bool betaZero)
{
    if constexpr (sizeof(T) == 2) {
        Cast(afUb, aUb, RoundMode::CAST_NONE, vLen);
        Cast(bfUb, bUb, RoundMode::CAST_NONE, vLen);
        if (!betaZero) {
            Cast(cfUb, cInUb, RoundMode::CAST_NONE, vLen);
        }
        PipeBarrier<PIPE_V>();
        Mul(afUb, afUb, bfUb, vLen);
        if (t.alpha != 1.0f) {
            PipeBarrier<PIPE_V>();
            Muls(afUb, afUb, t.alpha, vLen);
        }
        if (!betaZero) {
            PipeBarrier<PIPE_V>();
            Axpy(afUb, cfUb, t.beta, vLen);
        }
        PipeBarrier<PIPE_V>();
        Cast(cOutUb, afUb, RoundMode::CAST_ROUND, vLen);
    } else {
        Mul(cOutUb, aUb, bUb, vLen);
        if (t.alpha != 1.0f) {
            PipeBarrier<PIPE_V>();
            Muls(cOutUb, cOutUb, t.alpha, vLen);
        }
        if (!betaZero) {
            PipeBarrier<PIPE_V>();
            Axpy(cOutUb, cInUb, t.beta, vLen);
        }
    }
}

template <typename T>
__aicore__ inline void Tiny1x1LoadOperand(
    const LocalTensor<T>& dstUb, const LocalTensor<uint64_t>& ptrUb, bool isUnif, uint64_t baseAddr, uint32_t gapBytes,
    uint32_t cnt)
{
    constexpr uint32_t kElemBytes = sizeof(T);
    constexpr uint32_t kSlotElems = 32U / kElemBytes;
    const DataCopyPadExtParams<T> pad1{false, 0, 0, 0};
    if (isUnif) {
        GlobalTensor<T> gm;
        gm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(baseAddr));
        DataCopyPad(dstUb, gm, DataCopyExtParams{static_cast<uint16_t>(cnt), kElemBytes, gapBytes, 0U, 0U}, pad1);
        return;
    }
    const DataCopyExtParams ext1{1U, kElemBytes, 0U, 0U, 0U};
    for (uint32_t i = 0U; i < cnt; ++i) {
        GlobalTensor<T> gm;
        gm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(ptrUb.GetValue(i)));
        DataCopyPad(dstUb[i * kSlotElems], gm, ext1, pad1);
    }
}

template <typename T>
__aicore__ inline void Tiny1x1StoreResult(
    const LocalTensor<T>& cOutUb, const LocalTensor<uint64_t>& cPtrUb, bool cUnif, uint64_t cBase, uint32_t cGap,
    uint32_t cnt)
{
    constexpr uint32_t kElemBytes = sizeof(T);
    constexpr uint32_t kSlotElems = 32U / kElemBytes;
    if (cUnif) {
        GlobalTensor<T> cg;
        cg.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(cBase));
        DataCopyPad(cg, cOutUb, DataCopyExtParams{static_cast<uint16_t>(cnt), kElemBytes, 0U, cGap, 0U});
        return;
    }
    const DataCopyExtParams ext1{1U, kElemBytes, 0U, 0U, 0U};
    for (uint32_t i = 0U; i < cnt; ++i) {
        GlobalTensor<T> cg;
        cg.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(cPtrUb.GetValue(i)));
        DataCopyPad(cg, cOutUb[i * kSlotElems], ext1);
    }
}

template <typename T>
__aicore__ inline void Tiny1x1ProcessContig(
    Tiny1x1Buffers<T>& buf, uint64_t aBase, uint64_t bBase, uint64_t cBase, const GemmBatched22Tiling& t, uint32_t cnt,
    bool betaZero)
{
    constexpr uint32_t kElemBytes = sizeof(T);
    constexpr uint32_t kSlotElems = 32U / kElemBytes;
    GlobalTensor<T> ag;
    GlobalTensor<T> bg;
    GlobalTensor<T> cg;
    ag.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(aBase));
    bg.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(bBase));
    cg.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(cBase));
    const DataCopyExtParams bulk{1U, static_cast<uint32_t>(cnt * kElemBytes), 0U, 0U, 0U};
    const DataCopyPadExtParams<T> pad1{false, 0, 0, 0};
    auto aUb = buf.aBuf.template Get<T>();
    auto bUb = buf.bBuf.template Get<T>();
    auto cInUb = buf.cInBuf.template Get<T>();
    auto cOutUb = buf.cOutBuf.template Get<T>();
    DataCopyPad(aUb, ag, bulk, pad1);
    DataCopyPad(bUb, bg, bulk, pad1);
    if (!betaZero) {
        DataCopyPad(cInUb, cg, bulk, pad1);
    }
    SyncEv<HardEvent::MTE2_V>();
    const uint32_t vLen = ((cnt + kSlotElems - 1U) / kSlotElems) * kSlotElems;
    Tiny1x1ComputeVec<T>(aUb, bUb, cInUb, cOutUb, buf.afUb, buf.bfUb, buf.cfUb, t, vLen, betaZero);
    SyncEv<HardEvent::V_MTE3>();
    DataCopyPad(cg, cOutUb, bulk);
    SyncEv<HardEvent::MTE3_MTE2>();
}

template <typename T>
__aicore__ inline void Tiny1x1ProcessChunk(
    Tiny1x1Buffers<T>& buf, const GemmBatched22Tiling& t, uint32_t cnt, bool betaZero)
{
    constexpr uint32_t kElemBytes = sizeof(T);
    constexpr uint32_t kSlotElems = 32U / kElemBytes;
    auto aPtrUb = buf.aPtrBuf.template Get<uint64_t>();
    auto bPtrUb = buf.bPtrBuf.template Get<uint64_t>();
    auto cPtrUb = buf.cPtrBuf.template Get<uint64_t>();
    uint64_t aBase = 0ULL;
    uint64_t bBase = 0ULL;
    uint64_t cBase = 0ULL;
    uint32_t aGap = 0U;
    uint32_t bGap = 0U;
    uint32_t cGap = 0U;
    const bool aUnif = CheckUniformStride(aPtrUb, cnt, kElemBytes, aBase, aGap);
    const bool bUnif = CheckUniformStride(bPtrUb, cnt, kElemBytes, bBase, bGap);
    const bool cUnif = CheckUniformStride(cPtrUb, cnt, kElemBytes, cBase, cGap);
    if (aUnif && bUnif && cUnif && aGap == 0U && bGap == 0U && cGap == 0U) {
        Tiny1x1ProcessContig<T>(buf, aBase, bBase, cBase, t, cnt, betaZero);
        return;
    }
    auto aUb = buf.aBuf.template Get<T>();
    auto bUb = buf.bBuf.template Get<T>();
    auto cInUb = buf.cInBuf.template Get<T>();
    auto cOutUb = buf.cOutBuf.template Get<T>();
    Tiny1x1LoadOperand<T>(aUb, aPtrUb, aUnif, aBase, aGap, cnt);
    Tiny1x1LoadOperand<T>(bUb, bPtrUb, bUnif, bBase, bGap, cnt);
    if (!betaZero) {
        Tiny1x1LoadOperand<T>(cInUb, cPtrUb, cUnif, cBase, cGap, cnt);
    }
    SyncEv<HardEvent::MTE2_V>();
    Tiny1x1ComputeVec<T>(aUb, bUb, cInUb, cOutUb, buf.afUb, buf.bfUb, buf.cfUb, t, cnt * kSlotElems, betaZero);
    SyncEv<HardEvent::V_MTE3>();
    Tiny1x1StoreResult<T>(cOutUb, cPtrUb, cUnif, cBase, cGap, cnt);
    SyncEv<HardEvent::MTE3_MTE2>();
}

template <typename T>
__aicore__ inline void RunTiny1x1Kernel(GM_ADDR aarray, GM_ADDR barray, GM_ADDR carray, const GemmBatched22Tiling& t)
{
    constexpr uint32_t kGroup = 256U;
    const uint32_t blockNum = GetBlockNum();
    if (blockNum == 0U) {
        return;
    }
    const uint32_t perCore = (t.batchCount + blockNum - 1U) / blockNum;
    const uint32_t startB = GetBlockIdx() * perCore;
    const uint32_t endB = (startB + perCore < t.batchCount) ? (startB + perCore) : t.batchCount;

    TPipe pipe;
    Tiny1x1Buffers<T> buf;
    buf.Init(pipe);
    GlobalTensor<uint64_t> ap;
    GlobalTensor<uint64_t> bp;
    GlobalTensor<uint64_t> cp;
    ap.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(aarray));
    bp.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(barray));
    cp.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(carray));
    const DataCopyPadExtParams<uint64_t> padPtr{false, 0, 0, 0};
    const bool betaZero = (t.flags & GB22_FLAG_BETA_ZERO) != 0U;

    for (uint32_t base = startB; base < endB; base += kGroup) {
        const uint32_t cnt = (endB - base < kGroup) ? (endB - base) : kGroup;
        const DataCopyExtParams ptrExt{1U, static_cast<uint32_t>(cnt * sizeof(uint64_t)), 0U, 0U, 0U};
        DataCopyPad(buf.aPtrBuf.template Get<uint64_t>(), ap[base], ptrExt, padPtr);
        DataCopyPad(buf.bPtrBuf.template Get<uint64_t>(), bp[base], ptrExt, padPtr);
        DataCopyPad(buf.cPtrBuf.template Get<uint64_t>(), cp[base], ptrExt, padPtr);
        SyncEv<HardEvent::MTE2_S>();
        Tiny1x1ProcessChunk<T>(buf, t, cnt, betaZero);
    }
}

// ============================================================================
// 3. Rank-1 Outer Product Kernel (k == 1).
// ============================================================================
constexpr uint32_t kRank1GatherStep = 64U;

template <typename T>
struct Rank1StridedScratch {
    TBuf<TPosition::VECIN> stridedBuf;
    TBuf<TPosition::VECCALC> gatherIdxBuf;
    TBuf<TPosition::VECCALC> packedBuf;

    __aicore__ inline void InitIf(TPipe& pipe, bool enable)
    {
        if (!enable) {
            return;
        }
        pipe.InitBuffer(stridedBuf, kRank1GatherStep * 32U);
        pipe.InitBuffer(gatherIdxBuf, kRank1GatherStep * sizeof(uint32_t));
        if constexpr (sizeof(T) == 2) {
            pipe.InitBuffer(packedBuf, kRank1GatherStep * sizeof(T));
        }
        auto idx = gatherIdxBuf.template Get<uint32_t>();
        for (uint32_t j = 0U; j < kRank1GatherStep; ++j) {
            idx.SetValue(j, j * 32U);
        }
        SyncEv<HardEvent::S_V>();
    }
};

template <typename T>
__aicore__ inline void Rank1CopyStridedSlice(
    const LocalTensor<T>& dst, const GlobalTensor<T>& ag, uint32_t rowBase, uint32_t subLen, uint64_t lda)
{
    constexpr uint32_t kElemBytes = sizeof(T);
    constexpr uint32_t kSlotElems = 32U / kElemBytes;
    const DataCopyPadExtParams<T> padT{false, 0, 0, 0};
    const uint64_t aGapBytes = (lda - 1ULL) * kElemBytes;
    if (aGapBytes <= 0xFFFFFFFFULL) {
        DataCopyPad(
            dst, ag[static_cast<uint64_t>(rowBase) * lda],
            DataCopyExtParams{static_cast<uint16_t>(subLen), kElemBytes, static_cast<uint32_t>(aGapBytes), 0U, 0U},
            padT);
        return;
    }
    const DataCopyExtParams ext1{1U, kElemBytes, 0U, 0U, 0U};
    for (uint32_t j = 0U; j < subLen; ++j) {
        DataCopyPad(dst[j * kSlotElems], ag[static_cast<uint64_t>(rowBase + j) * lda], ext1, padT);
    }
}

template <typename T>
__aicore__ inline void Rank1LoadAChunk(
    const GlobalTensor<T>& ag, const LocalTensor<T>& aIn, const LocalTensor<float>& aF32,
    Rank1StridedScratch<T>& scratch, uint32_t row0, uint32_t len, uint32_t vLen, uint64_t lda, bool ta)
{
    const DataCopyPadExtParams<T> padT{false, 0, 0, 0};
    if (!ta || lda == 1ULL) {
        DataCopyPad(aIn, ag[row0], DataCopyExtParams{1U, static_cast<uint32_t>(len * sizeof(T)), 0U, 0U, 0U}, padT);
        SyncEv<HardEvent::MTE2_V>();
        if constexpr (sizeof(T) == 2) {
            Cast(aF32, aIn, RoundMode::CAST_NONE, vLen);
        } else {
            Adds(aF32, aIn, 0.0f, vLen);
        }
        PipeBarrier<PIPE_V>();
        return;
    }
    auto stridedUb = scratch.stridedBuf.template Get<T>();
    auto gatherIdx = scratch.gatherIdxBuf.template Get<uint32_t>();
    for (uint32_t off = 0U; off < len; off += kRank1GatherStep) {
        const uint32_t subLen = (len - off < kRank1GatherStep) ? (len - off) : kRank1GatherStep;
        Rank1CopyStridedSlice<T>(stridedUb, ag, row0 + off, subLen, lda);
        SyncEv<HardEvent::MTE2_V>();
        if constexpr (sizeof(T) == 2) {
            auto packedUb = scratch.packedBuf.template Get<T>();
            Gather(packedUb, stridedUb, gatherIdx, 0U, subLen);
            PipeBarrier<PIPE_V>();
            Cast(aF32[off], packedUb, RoundMode::CAST_NONE, subLen);
        } else {
            Gather(aF32[off], stridedUb, gatherIdx, 0U, subLen);
        }
        PipeBarrier<PIPE_V>();
        SyncEv<HardEvent::V_MTE2>();
    }
}

template <typename T>
struct Rank1M1Buffers {
    TBuf<TPosition::VECIN> aScalarBuf;
    TBuf<TPosition::VECIN> bBuf;
    TBuf<TPosition::VECIN> cInBuf;
    TBuf<TPosition::VECCALC> bF32Buf;
    TBuf<TPosition::VECCALC> cF32Buf;
    TBuf<TPosition::VECOUT> cOutBuf;
    LocalTensor<T> aSc;
    LocalTensor<T> bUb;
    LocalTensor<T> cInUb;
    LocalTensor<T> cOutUb;
    LocalTensor<float> bF32;
    LocalTensor<float> cF32;

    __aicore__ inline void Init(TPipe& pipe)
    {
        constexpr uint32_t kChunk = 2048U;
        pipe.InitBuffer(aScalarBuf, 32U);
        pipe.InitBuffer(bBuf, kChunk * sizeof(T));
        pipe.InitBuffer(cInBuf, kChunk * sizeof(T));
        pipe.InitBuffer(cOutBuf, kChunk * sizeof(T));
        aSc = aScalarBuf.Get<T>();
        bUb = bBuf.Get<T>();
        cInUb = cInBuf.Get<T>();
        cOutUb = cOutBuf.Get<T>();
        if constexpr (sizeof(T) == 2) {
            pipe.InitBuffer(bF32Buf, kChunk * sizeof(float));
            pipe.InitBuffer(cF32Buf, kChunk * sizeof(float));
            bF32 = bF32Buf.Get<float>();
            cF32 = cF32Buf.Get<float>();
        }
    }
};

template <typename T>
__aicore__ inline void Rank1M1Step(
    const Rank1M1Buffers<T>& buf, const GlobalTensor<T>& bg, const GlobalTensor<T>& cg, uint32_t col0, uint32_t len,
    float alphaA, float beta, bool betaZero)
{
    const DataCopyPadExtParams<T> padT{false, 0, 0, 0};
    const DataCopyExtParams extN{1U, static_cast<uint32_t>(len * sizeof(T)), 0U, 0U, 0U};
    DataCopyPad(buf.bUb, bg[col0], extN, padT);
    if (!betaZero) {
        DataCopyPad(buf.cInUb, cg[col0], extN, padT);
    }
    SyncEv<HardEvent::MTE2_V>();
    if constexpr (sizeof(T) == 2) {
        Cast(buf.bF32, buf.bUb, RoundMode::CAST_NONE, len);
        if (!betaZero) {
            Cast(buf.cF32, buf.cInUb, RoundMode::CAST_NONE, len);
        }
        PipeBarrier<PIPE_V>();
        Muls(buf.bF32, buf.bF32, alphaA, len);
        if (!betaZero) {
            PipeBarrier<PIPE_V>();
            Axpy(buf.bF32, buf.cF32, beta, len);
        }
        PipeBarrier<PIPE_V>();
        Cast(buf.cOutUb, buf.bF32, RoundMode::CAST_ROUND, len);
    } else {
        Muls(buf.cOutUb, buf.bUb, alphaA, len);
        if (!betaZero) {
            PipeBarrier<PIPE_V>();
            Axpy(buf.cOutUb, buf.cInUb, beta, len);
        }
    }
    SyncEv<HardEvent::V_MTE3>();
    DataCopyPad(cg[col0], buf.cOutUb, extN);
    SyncEv<HardEvent::MTE3_MTE2>();
}

template <typename T>
__aicore__ inline void RunRank1M1Fast(
    TPipe& pipe, const GlobalTensor<uint64_t>& ap, const GlobalTensor<uint64_t>& bp, const GlobalTensor<uint64_t>& cp,
    const GemmBatched22Tiling& t)
{
    constexpr uint32_t kChunk = 2048U;
    const uint32_t n = static_cast<uint32_t>(t.n);
    const uint32_t nChunks = (n + kChunk - 1U) / kChunk;
    if (nChunks == 0U) {
        return;
    }
    Rank1M1Buffers<T> buf;
    buf.Init(pipe);
    const bool betaZero = (t.flags & GB22_FLAG_BETA_ZERO) != 0U;
    const DataCopyPadExtParams<T> padT{false, 0, 0, 0};
    const uint64_t totalTasks = static_cast<uint64_t>(t.batchCount) * nChunks;
    uint32_t prevBatch = 0xFFFFFFFFU;
    GlobalTensor<T> ag;
    GlobalTensor<T> bg;
    GlobalTensor<T> cg;
    float alphaA = 0.0f;

    for (uint64_t task = GetBlockIdx(); task < totalTasks; task += GetBlockNum()) {
        const uint32_t batch = static_cast<uint32_t>(task / nChunks);
        const uint32_t col0 = static_cast<uint32_t>(task % nChunks) * kChunk;
        const uint32_t len = (n - col0 < kChunk) ? (n - col0) : kChunk;
        if (batch != prevBatch) {
            BindPtr(ag, ap, batch);
            BindPtr(bg, bp, batch);
            BindPtr(cg, cp, batch);
            DataCopyPad(buf.aSc, ag, DataCopyExtParams{1U, sizeof(T), 0U, 0U, 0U}, padT);
            SyncEv<HardEvent::MTE2_S>();
            alphaA = t.alpha * static_cast<float>(buf.aSc.GetValue(0));
            prevBatch = batch;
        }
        Rank1M1Step<T>(buf, bg, cg, col0, len, alphaA, t.beta, betaZero);
    }
}

template <typename T>
__aicore__ inline void Rank1LoadBStrip(
    const LocalTensor<T>& bStrip, const GlobalTensor<T>& bg, uint32_t col0, uint32_t cnt, uint64_t ldb, bool bContig)
{
    constexpr uint32_t kElemBytes = sizeof(T);
    constexpr uint32_t kSlotElems = 32U / kElemBytes;
    const DataCopyPadExtParams<T> padT{false, 0, 0, 0};
    if (bContig) {
        DataCopyPad(bStrip, bg[col0], DataCopyExtParams{1U, static_cast<uint32_t>(cnt * kElemBytes), 0U, 0U, 0U}, padT);
        return;
    }
    const uint64_t bGapBytes = (ldb - 1ULL) * kElemBytes;
    if (bGapBytes <= 0xFFFFFFFFULL) {
        DataCopyPad(
            bStrip, bg[static_cast<uint64_t>(col0) * ldb],
            DataCopyExtParams{static_cast<uint16_t>(cnt), kElemBytes, static_cast<uint32_t>(bGapBytes), 0U, 0U}, padT);
        return;
    }
    const DataCopyExtParams ext1{1U, kElemBytes, 0U, 0U, 0U};
    for (uint32_t c = 0U; c < cnt; ++c) {
        DataCopyPad(bStrip[c * kSlotElems], bg[static_cast<uint64_t>(col0 + c) * ldb], ext1, padT);
    }
}

template <typename T>
__aicore__ inline void Rank1SmallMStoreCols(
    const GlobalTensor<T>& cg, const LocalTensor<T>& srcUb, uint32_t col0, uint32_t cnt, uint32_t mPitch, uint64_t ldc,
    uint32_t rowBytes, uint32_t pitchStrideBlocks, uint64_t cGapBytes)
{
    if (cGapBytes <= 0xFFFFFFFFULL && pitchStrideBlocks <= 0xFFFFFFFFU) {
        DataCopyPad(
            cg[static_cast<uint64_t>(col0) * ldc], srcUb,
            DataCopyExtParams{
                static_cast<uint16_t>(cnt), rowBytes, pitchStrideBlocks, static_cast<uint32_t>(cGapBytes), 0U});
        return;
    }
    const DataCopyExtParams extM{1U, rowBytes, 0U, 0U, 0U};
    for (uint32_t c = 0U; c < cnt; ++c) {
        DataCopyPad(cg[static_cast<uint64_t>(col0 + c) * ldc], srcUb[c * mPitch], extM);
    }
}

template <typename T>
__aicore__ inline void Rank1SmallMEpilogueAndStore(
    const GlobalTensor<T>& cg, const LocalTensor<T>& cIn, const LocalTensor<float>& cOldF32,
    const LocalTensor<float>& cResF32, const LocalTensor<T>& cOut, uint32_t col0, uint32_t cnt, uint32_t mPitch,
    uint64_t ldc, uint32_t rowBytes, uint32_t pitchStrideBlocks, uint64_t cGapBytes, float beta, bool betaZero)
{
    const uint32_t totalElems = cnt * mPitch;
    if (!betaZero) {
        PipeBarrier<PIPE_V>();
        if constexpr (sizeof(T) == 2) {
            Cast(cOldF32, cIn, RoundMode::CAST_NONE, totalElems);
            PipeBarrier<PIPE_V>();
            Axpy(cResF32, cOldF32, beta, totalElems);
        } else {
            Axpy(cResF32, cIn, beta, totalElems);
        }
    }
    if constexpr (sizeof(T) == 2) {
        PipeBarrier<PIPE_V>();
        Cast(cOut, cResF32, RoundMode::CAST_ROUND, totalElems);
        SyncEv<HardEvent::V_MTE3>();
        Rank1SmallMStoreCols<T>(cg, cOut, col0, cnt, mPitch, ldc, rowBytes, pitchStrideBlocks, cGapBytes);
    } else {
        SyncEv<HardEvent::V_MTE3>();
        Rank1SmallMStoreCols<T>(cg, cResF32, col0, cnt, mPitch, ldc, rowBytes, pitchStrideBlocks, cGapBytes);
    }
    SyncEv<HardEvent::MTE3_MTE2>();
}

template <typename T>
__aicore__ inline void Rank1SmallMStep(
    const GlobalTensor<T>& bg, const GlobalTensor<T>& cg, const LocalTensor<T>& bStrip, const LocalTensor<T>& cIn,
    const LocalTensor<float>& aF32, const LocalTensor<float>& cOldF32, const LocalTensor<float>& cResF32,
    const LocalTensor<T>& cOut, const GemmBatched22Tiling& t, uint32_t col0, uint32_t cnt, uint32_t mPitch,
    bool bContig, bool betaZero)
{
    constexpr uint32_t kElemBytes = sizeof(T);
    constexpr uint32_t kSlotElems = 32U / kElemBytes;
    const uint32_t m = static_cast<uint32_t>(t.m);
    const uint64_t ldc = static_cast<uint64_t>(t.ldc);
    const uint32_t rowBytes = m * kElemBytes;
    const uint32_t pitchStrideBlocks = (mPitch * kElemBytes - ((rowBytes + 31U) / 32U) * 32U) / 32U;
    const uint64_t cGapBytes = (ldc - m) * kElemBytes;

    Rank1LoadBStrip<T>(bStrip, bg, col0, cnt, static_cast<uint64_t>(t.ldb), bContig);
    if (!betaZero) {
        LoadMatrix2D(cIn, cg[static_cast<uint64_t>(col0) * ldc], m, cnt, static_cast<uint32_t>(ldc), mPitch);
    }
    SyncEv<HardEvent::MTE2_S>();
    float scales[16];
    for (uint32_t c = 0U; c < cnt; ++c) {
        scales[c] = t.alpha * static_cast<float>(bStrip.GetValue(bContig ? c : (c * kSlotElems)));
    }
    SyncEv<HardEvent::S_V>();
    for (uint32_t c = 0U; c < cnt; ++c) {
        Muls(cResF32[c * mPitch], aF32, scales[c], mPitch);
    }
    Rank1SmallMEpilogueAndStore<T>(
        cg, cIn, cOldF32, cResF32, cOut, col0, cnt, mPitch, ldc, rowBytes, pitchStrideBlocks, cGapBytes, t.beta,
        betaZero);
}

template <typename T>
struct Rank1SmallMBuffers {
    TBuf<TPosition::VECIN> aInBuf;
    TBuf<TPosition::VECIN> bStripBuf;
    TBuf<TPosition::VECIN> cInBuf;
    TBuf<TPosition::VECCALC> aF32Buf;
    TBuf<TPosition::VECCALC> cOldF32Buf;
    TBuf<TPosition::VECCALC> cResF32Buf;
    TBuf<TPosition::VECOUT> cOutBuf;
    LocalTensor<float> cOldF32;
    LocalTensor<T> cOut;

    __aicore__ inline void Init(TPipe& pipe, uint32_t mPitch, uint32_t stripElems)
    {
        constexpr uint32_t kColStrip = 16U;
        constexpr uint32_t kLoadAlign = 32U / sizeof(T);
        pipe.InitBuffer(aInBuf, mPitch * sizeof(T));
        pipe.InitBuffer(bStripBuf, kColStrip * kLoadAlign * sizeof(T));
        pipe.InitBuffer(cInBuf, stripElems * sizeof(T));
        pipe.InitBuffer(aF32Buf, mPitch * sizeof(float));
        pipe.InitBuffer(cResF32Buf, stripElems * sizeof(float));
        if constexpr (sizeof(T) == 2) {
            pipe.InitBuffer(cOldF32Buf, stripElems * sizeof(float));
            pipe.InitBuffer(cOutBuf, stripElems * sizeof(T));
            cOldF32 = cOldF32Buf.Get<float>();
            cOut = cOutBuf.Get<T>();
        }
    }
};

template <typename T>
__aicore__ inline void RunRank1SmallM(
    TPipe& pipe, const GlobalTensor<uint64_t>& ap, const GlobalTensor<uint64_t>& bp, const GlobalTensor<uint64_t>& cp,
    const GemmBatched22Tiling& t)
{
    constexpr uint32_t kColStrip = 16U;
    constexpr uint32_t kLoadAlign = 32U / sizeof(T);
    const uint32_t m = static_cast<uint32_t>(t.m);
    const uint32_t n = static_cast<uint32_t>(t.n);
    const uint32_t blockNum = GetBlockNum();
    if (n == 0U || blockNum == 0U) {
        return;
    }
    const uint32_t mPitch = ((m + kLoadAlign - 1U) / kLoadAlign) * kLoadAlign;
    Rank1SmallMBuffers<T> buf;
    buf.Init(pipe, mPitch, kColStrip * mPitch);
    Rank1StridedScratch<T> aScratch;
    aScratch.InitIf(pipe, (t.transA != 0) && (t.lda != 1));
    const uint64_t totalCols = static_cast<uint64_t>(t.batchCount) * n;
    const uint64_t perCore = (totalCols + blockNum - 1ULL) / blockNum;
    const uint64_t cBegin = static_cast<uint64_t>(GetBlockIdx()) * perCore;
    const uint64_t cEnd = (cBegin + perCore < totalCols) ? (cBegin + perCore) : totalCols;
    const bool bContig = (t.transB != 0) || (t.ldb == 1);
    const bool betaZero = (t.flags & GB22_FLAG_BETA_ZERO) != 0U;

    uint32_t cachedBatch = 0xFFFFFFFFU;
    GlobalTensor<T> ag;
    GlobalTensor<T> bg;
    GlobalTensor<T> cg;
    for (uint64_t task = cBegin; task < cEnd;) {
        const uint32_t batch = static_cast<uint32_t>(task / n);
        const uint32_t col0 = static_cast<uint32_t>(task % n);
        const uint32_t remCol = (n - col0 < kColStrip) ? (n - col0) : kColStrip;
        const uint32_t cnt = (cEnd - task < remCol) ? static_cast<uint32_t>(cEnd - task) : remCol;
        if (batch != cachedBatch) {
            BindPtr(ag, ap, batch);
            BindPtr(bg, bp, batch);
            BindPtr(cg, cp, batch);
            Rank1LoadAChunk<T>(
                ag, buf.aInBuf.template Get<T>(), buf.aF32Buf.template Get<float>(), aScratch, 0U, m, mPitch,
                static_cast<uint64_t>(t.lda), t.transA != 0);
            cachedBatch = batch;
        }
        Rank1SmallMStep<T>(
            bg, cg, buf.bStripBuf.template Get<T>(), buf.cInBuf.template Get<T>(), buf.aF32Buf.template Get<float>(),
            buf.cOldF32, buf.cResF32Buf.template Get<float>(), buf.cOut, t, col0, cnt, mPitch, bContig, betaZero);
        task += cnt;
    }
}

template <typename T>
struct Rank1LargeMBuffers {
    TBuf<TPosition::VECIN> aInBuf;
    TBuf<TPosition::VECIN> bInBuf;
    TBuf<TPosition::VECIN> cInBuf;
    TBuf<TPosition::VECCALC> aF32Buf;
    TBuf<TPosition::VECCALC> cOldF32Buf;
    TBuf<TPosition::VECCALC> cResF32Buf;
    TBuf<TPosition::VECOUT> cOutBuf;

    __aicore__ inline void Init(TPipe& pipe)
    {
        constexpr uint32_t kChunk = 2048U;
        pipe.InitBuffer(aInBuf, kChunk * sizeof(T));
        pipe.InitBuffer(bInBuf, 32U);
        pipe.InitBuffer(cInBuf, kChunk * sizeof(T));
        pipe.InitBuffer(aF32Buf, kChunk * sizeof(float));
        pipe.InitBuffer(cOldF32Buf, kChunk * sizeof(float));
        pipe.InitBuffer(cResF32Buf, kChunk * sizeof(float));
        pipe.InitBuffer(cOutBuf, kChunk * sizeof(T));
    }
};

template <typename T>
__aicore__ inline void Rank1LargeMColStep(
    Rank1LargeMBuffers<T>& buf, const GlobalTensor<T>& bg, const GlobalTensor<T>& cg, const GemmBatched22Tiling& t,
    uint64_t col, uint32_t row0, uint32_t len, bool betaZero)
{
    const DataCopyPadExtParams<T> padT{false, 0, 0, 0};
    const DataCopyExtParams ext1{1U, sizeof(T), 0U, 0U, 0U};
    const DataCopyExtParams extM{1U, static_cast<uint32_t>(len * sizeof(T)), 0U, 0U, 0U};
    const uint64_t bOff = (t.transB != 0) ? col : (col * static_cast<uint64_t>(t.ldb));
    const uint64_t cOff = col * static_cast<uint64_t>(t.ldc) + row0;
    DataCopyPad(buf.bInBuf.template Get<T>(), bg[bOff], ext1, padT);
    if (!betaZero) {
        DataCopyPad(buf.cInBuf.template Get<T>(), cg[cOff], extM, padT);
    }
    SyncEv<HardEvent::MTE2_S>();
    const float scale = t.alpha * static_cast<float>(buf.bInBuf.template Get<T>().GetValue(0));
    SyncEv<HardEvent::S_V>();
    auto cResF32 = buf.cResF32Buf.template Get<float>();
    Muls(cResF32, buf.aF32Buf.template Get<float>(), scale, len);
    if (!betaZero) {
        if constexpr (sizeof(T) == 2) {
            Cast(buf.cOldF32Buf.template Get<float>(), buf.cInBuf.template Get<T>(), RoundMode::CAST_NONE, len);
            PipeBarrier<PIPE_V>();
            Axpy(cResF32, buf.cOldF32Buf.template Get<float>(), t.beta, len);
        } else {
            PipeBarrier<PIPE_V>();
            Axpy(cResF32, buf.cInBuf.template Get<T>(), t.beta, len);
        }
    }
    if constexpr (sizeof(T) == 2) {
        PipeBarrier<PIPE_V>();
        Cast(buf.cOutBuf.template Get<T>(), cResF32, RoundMode::CAST_ROUND, len);
        SyncEv<HardEvent::V_MTE3>();
        DataCopyPad(cg[cOff], buf.cOutBuf.template Get<T>(), extM);
    } else {
        SyncEv<HardEvent::V_MTE3>();
        DataCopyPad(cg[cOff], cResF32, extM);
    }
    SyncEv<HardEvent::MTE3_MTE2>();
}

template <typename T>
__aicore__ inline void RunRank1LargeM(
    TPipe& pipe, const GlobalTensor<uint64_t>& ap, const GlobalTensor<uint64_t>& bp, const GlobalTensor<uint64_t>& cp,
    const GemmBatched22Tiling& t)
{
    constexpr uint32_t kChunk = 2048U;
    const uint32_t m = static_cast<uint32_t>(t.m);
    const uint32_t n = static_cast<uint32_t>(t.n);
    const uint32_t blockNum = GetBlockNum();
    if (n == 0U || blockNum == 0U) {
        return;
    }
    Rank1LargeMBuffers<T> buf;
    buf.Init(pipe);
    Rank1StridedScratch<T> aScratch;
    aScratch.InitIf(pipe, (t.transA != 0) && (t.lda != 1));
    const uint32_t mChunks = (m + kChunk - 1U) / kChunk;
    const uint64_t totalCols = static_cast<uint64_t>(t.batchCount) * n;
    const uint64_t perCore = (totalCols + blockNum - 1ULL) / blockNum;
    const uint64_t cBegin = static_cast<uint64_t>(GetBlockIdx()) * perCore;
    const uint64_t cEnd = (cBegin + perCore < totalCols) ? (cBegin + perCore) : totalCols;
    const bool betaZero = (t.flags & GB22_FLAG_BETA_ZERO) != 0U;

    uint32_t cachedBatch = 0xFFFFFFFFU;
    uint32_t cachedMChunk = 0xFFFFFFFFU;
    GlobalTensor<T> ag;
    GlobalTensor<T> bg;
    GlobalTensor<T> cg;
    for (uint32_t mc = 0U; mc < mChunks; ++mc) {
        const uint32_t row0 = mc * kChunk;
        const uint32_t len = (m - row0 < kChunk) ? (m - row0) : kChunk;
        for (uint64_t task = cBegin; task < cEnd; ++task) {
            const uint32_t batch = static_cast<uint32_t>(task / n);
            if (batch != cachedBatch || mc != cachedMChunk) {
                BindPtr(ag, ap, batch);
                BindPtr(bg, bp, batch);
                BindPtr(cg, cp, batch);
                Rank1LoadAChunk<T>(
                    ag, buf.aInBuf.template Get<T>(), buf.aF32Buf.template Get<float>(), aScratch, row0, len, len,
                    static_cast<uint64_t>(t.lda), t.transA != 0);
                cachedBatch = batch;
                cachedMChunk = mc;
            }
            Rank1LargeMColStep<T>(buf, bg, cg, t, task % n, row0, len, betaZero);
        }
    }
}

template <typename T>
__aicore__ inline void RunRank1AivKernel(GM_ADDR aarray, GM_ADDR barray, GM_ADDR carray, const GemmBatched22Tiling& t)
{
    TPipe pipe;
    GlobalTensor<uint64_t> ap;
    GlobalTensor<uint64_t> bp;
    GlobalTensor<uint64_t> cp;
    ap.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(aarray));
    bp.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(barray));
    cp.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(carray));
    if (t.m == 1 && t.ldc == 1 && (t.transB != 0 || t.ldb == 1)) {
        RunRank1M1Fast<T>(pipe, ap, bp, cp, t);
        return;
    }
    if (t.m <= 256) {
        RunRank1SmallM<T>(pipe, ap, bp, cp, t);
        return;
    }
    RunRank1LargeM<T>(pipe, ap, bp, cp, t);
}

// ============================================================================
// 4. Ultra-Tiny Batch-Vectorized AIV Kernel (m <= 4, n <= 4, k <= 4).
// ============================================================================
__aicore__ inline void BuildUltraTinyPackIdx(
    const LocalTensor<int32_t>& packUb, uint32_t maxCnt, uint32_t matStride, uint32_t colPitch, uint32_t m, uint32_t n)
{
    constexpr uint32_t kGroup = 32U;
    Duplicate<int32_t>(packUb, 0, maxCnt * matStride);
    SyncEv<HardEvent::V_S>();
    for (uint32_t b = 0U; b < maxCnt; ++b) {
        for (uint32_t j = 0U; j < n; ++j) {
            for (uint32_t i = 0U; i < m; ++i) {
                const int32_t srcByteOff = static_cast<int32_t>(((j * m + i) * kGroup + b) * sizeof(float));
                packUb.SetValue(b * matStride + j * colPitch + i, srcByteOff);
            }
        }
    }
    SyncEv<HardEvent::S_V>();
}

template <typename T>
__aicore__ inline void UltraTinyLoadMatGroup(
    const LocalTensor<T>& dstUb, const LocalTensor<uint64_t>& ptrUb, bool fast, uint64_t baseAddr, uint32_t gapBytes,
    uint32_t matBytes, uint32_t skipBlks, uint32_t cnt, uint32_t physRows, uint32_t physCols, uint32_t ld)
{
    constexpr uint32_t kLoadAlign = 32U / sizeof(T);
    constexpr uint32_t kGenMatStride = 4U * kLoadAlign;
    const DataCopyPadExtParams<T> padT{false, 0, 0, 0};
    if (fast) {
        GlobalTensor<T> gm;
        gm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(baseAddr));
        DataCopyPad(dstUb, gm, DataCopyExtParams{static_cast<uint16_t>(cnt), matBytes, gapBytes, skipBlks, 0U}, padT);
        return;
    }
    for (uint32_t b = 0U; b < cnt; ++b) {
        GlobalTensor<T> gm;
        gm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(ptrUb.GetValue(b)));
        LoadMatrix2D(dstUb[b * kGenMatStride], gm, physRows, physCols, ld, kLoadAlign);
    }
}

__aicore__ inline void UltraTinyGatherToVec(
    const LocalTensor<float>& dstVec, const LocalTensor<float>& srcF32, const LocalTensor<int32_t>& baseIdx,
    const LocalTensor<int32_t>& tmpIdx, uint32_t outerN, uint32_t innerN, uint32_t colStride, bool trans)
{
    constexpr uint32_t kGroup = 32U;
    for (uint32_t o = 0U; o < outerN; ++o) {
        for (uint32_t in = 0U; in < innerN; ++in) {
            const uint32_t r = trans ? o : in;
            const uint32_t c = trans ? in : o;
            const int32_t elemOff = static_cast<int32_t>((c * colStride + r) * sizeof(float));
            Adds(tmpIdx[(o * innerN + in) * kGroup], baseIdx, elemOff, kGroup);
        }
    }
    PipeBarrier<PIPE_V>();
    Gather(dstVec, srcF32, tmpIdx.ReinterpretCast<uint32_t>(), 0U, outerN * innerN * kGroup);
    PipeBarrier<PIPE_V>();
}

__aicore__ inline void UltraTinyGemmCompute(
    const LocalTensor<float>& aVec, const LocalTensor<float>& bVec, const LocalTensor<float>& cVec,
    const LocalTensor<float>& tmpVec, uint32_t m, uint32_t n, uint32_t k, float alpha)
{
    constexpr uint32_t kGroup = 32U;
    const uint32_t mnVec = m * n * kGroup;
    for (uint32_t j = 0U; j < n; ++j) {
        for (uint32_t i = 0U; i < m; ++i) {
            Mul(cVec[(j * m + i) * kGroup], aVec[i * kGroup], bVec[(j * k) * kGroup], kGroup);
        }
    }
    for (uint32_t p = 1U; p < k; ++p) {
        PipeBarrier<PIPE_V>();
        for (uint32_t j = 0U; j < n; ++j) {
            for (uint32_t i = 0U; i < m; ++i) {
                Mul(tmpVec[(j * m + i) * kGroup], aVec[(p * m + i) * kGroup], bVec[(j * k + p) * kGroup], kGroup);
            }
        }
        PipeBarrier<PIPE_V>();
        Add(cVec, cVec, tmpVec, mnVec);
    }
    PipeBarrier<PIPE_V>();
    if (alpha != 1.0f) {
        Muls(cVec, cVec, alpha, mnVec);
        PipeBarrier<PIPE_V>();
    }
}

template <typename T>
__aicore__ inline void UltraTinyStoreGroup(
    const LocalTensor<float>& cOutF32, const LocalTensor<half>& cOutHalf, const LocalTensor<uint64_t>& cPtrUb,
    bool cFast, uint64_t cBase, uint32_t cGap, uint32_t cMatBytes, uint32_t cFastSkipBlks, uint32_t cnt, uint32_t m,
    uint32_t n, uint32_t ldc)
{
    constexpr uint32_t kLoadAlign = 32U / sizeof(T);
    constexpr uint32_t kGenMatStride = 4U * kLoadAlign;
    const uint32_t outElems = cnt * (cFast ? 16U : kGenMatStride);
    if constexpr (sizeof(T) == 2) {
        PipeBarrier<PIPE_V>();
        Cast(cOutHalf, cOutF32, RoundMode::CAST_ROUND, outElems);
        SyncEv<HardEvent::V_MTE3>();
        if (cFast) {
            GlobalTensor<half> cg;
            cg.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(cBase));
            DataCopyPad(
                cg, cOutHalf, DataCopyExtParams{static_cast<uint16_t>(cnt), cMatBytes, cFastSkipBlks, cGap, 0U});
        } else {
            for (uint32_t b = 0U; b < cnt; ++b) {
                GlobalTensor<half> cg;
                cg.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(cPtrUb.GetValue(b)));
                StoreMatrix2D(cg, cOutHalf[b * kGenMatStride], m, n, ldc, kLoadAlign);
            }
        }
        return;
    }
    SyncEv<HardEvent::V_MTE3>();
    if (cFast) {
        GlobalTensor<float> cg;
        cg.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(cBase));
        DataCopyPad(cg, cOutF32, DataCopyExtParams{static_cast<uint16_t>(cnt), cMatBytes, cFastSkipBlks, cGap, 0U});
        return;
    }
    for (uint32_t b = 0U; b < cnt; ++b) {
        GlobalTensor<float> cg;
        cg.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(cPtrUb.GetValue(b)));
        StoreMatrix2D(cg, cOutF32[b * kGenMatStride], m, n, ldc, kLoadAlign);
    }
}

template <typename T>
struct UltraTinyBuffers {
    TBuf<TPosition::VECIN> aPtrBuf;
    TBuf<TPosition::VECIN> bPtrBuf;
    TBuf<TPosition::VECIN> cPtrBuf;
    TBuf<TPosition::VECIN> aInBuf;
    TBuf<TPosition::VECIN> bInBuf;
    TBuf<TPosition::VECIN> cInBuf;
    TBuf<TPosition::VECCALC> aF32Buf;
    TBuf<TPosition::VECCALC> bF32Buf;
    TBuf<TPosition::VECCALC> cOldF32Buf;
    TBuf<TPosition::VECCALC> aVecBuf;
    TBuf<TPosition::VECCALC> bVecBuf;
    TBuf<TPosition::VECCALC> cVecBuf;
    TBuf<TPosition::VECCALC> tmpVecBuf;
    TBuf<TPosition::VECCALC> cOldVecBuf;
    TBuf<TPosition::VECCALC> baseFastBuf;
    TBuf<TPosition::VECCALC> baseGenBuf;
    TBuf<TPosition::VECCALC> tmpIdxBuf;
    TBuf<TPosition::VECCALC> packFastBuf;
    TBuf<TPosition::VECCALC> packGenBuf;
    TBuf<TPosition::VECOUT> cOutF32Buf;
    TBuf<TPosition::VECOUT> cOutHalfBuf;

    __aicore__ inline void Init(TPipe& pipe)
    {
        constexpr uint32_t kGroup = 32U;
        constexpr uint32_t kMaxBufElems = kGroup * 4U * (32U / sizeof(T));
        pipe.InitBuffer(aPtrBuf, kGroup * sizeof(uint64_t));
        pipe.InitBuffer(bPtrBuf, kGroup * sizeof(uint64_t));
        pipe.InitBuffer(cPtrBuf, kGroup * sizeof(uint64_t));
        pipe.InitBuffer(aInBuf, kMaxBufElems * sizeof(T));
        pipe.InitBuffer(bInBuf, kMaxBufElems * sizeof(T));
        pipe.InitBuffer(cInBuf, kMaxBufElems * sizeof(T));
        if constexpr (sizeof(T) == 2) {
            pipe.InitBuffer(aF32Buf, kMaxBufElems * sizeof(float));
            pipe.InitBuffer(bF32Buf, kMaxBufElems * sizeof(float));
            pipe.InitBuffer(cOldF32Buf, kMaxBufElems * sizeof(float));
            pipe.InitBuffer(cOutHalfBuf, kMaxBufElems * sizeof(half));
        }
        pipe.InitBuffer(aVecBuf, 16U * kGroup * sizeof(float));
        pipe.InitBuffer(bVecBuf, 16U * kGroup * sizeof(float));
        pipe.InitBuffer(cVecBuf, 16U * kGroup * sizeof(float));
        pipe.InitBuffer(tmpVecBuf, 16U * kGroup * sizeof(float));
        pipe.InitBuffer(cOldVecBuf, 16U * kGroup * sizeof(float));
        pipe.InitBuffer(baseFastBuf, kGroup * sizeof(int32_t));
        pipe.InitBuffer(baseGenBuf, kGroup * sizeof(int32_t));
        pipe.InitBuffer(tmpIdxBuf, 16U * kGroup * sizeof(int32_t));
        pipe.InitBuffer(packFastBuf, kGroup * 16U * sizeof(int32_t));
        pipe.InitBuffer(packGenBuf, kMaxBufElems * sizeof(int32_t));
        pipe.InitBuffer(cOutF32Buf, kMaxBufElems * sizeof(float));
    }
};

struct UltraTinyStrideInfo {
    uint64_t aBase;
    uint64_t bBase;
    uint64_t cBase;
    uint32_t aGap;
    uint32_t bGap;
    uint32_t cGap;
    uint32_t pRowsA;
    uint32_t pColsA;
    uint32_t pRowsB;
    uint32_t pColsB;
    uint32_t aMatB;
    uint32_t bMatB;
    uint32_t cMatB;
    uint32_t aSkip;
    uint32_t bSkip;
    uint32_t cSkip;
    bool aFast;
    bool bFast;
    bool cFast;
};

template <typename T>
__aicore__ inline UltraTinyStrideInfo DetectUltraTinyStrides(
    UltraTinyBuffers<T>& buf, const GemmBatched22Tiling& t, uint32_t cnt)
{
    UltraTinyStrideInfo s{};
    const uint32_t m = static_cast<uint32_t>(t.m);
    const uint32_t n = static_cast<uint32_t>(t.n);
    const uint32_t k = static_cast<uint32_t>(t.k);
    s.pRowsA = (t.transA != 0) ? k : m;
    s.pColsA = (t.transA != 0) ? m : k;
    s.pRowsB = (t.transB != 0) ? n : k;
    s.pColsB = (t.transB != 0) ? k : n;
    s.aMatB = s.pRowsA * s.pColsA * sizeof(T);
    s.bMatB = s.pRowsB * s.pColsB * sizeof(T);
    s.cMatB = m * n * sizeof(T);
    s.aSkip = (16U * sizeof(T) - ((s.aMatB + 31U) / 32U) * 32U) / 32U;
    s.bSkip = (16U * sizeof(T) - ((s.bMatB + 31U) / 32U) * 32U) / 32U;
    s.cSkip = (16U * sizeof(T) - ((s.cMatB + 31U) / 32U) * 32U) / 32U;
    s.aFast = (static_cast<uint32_t>(t.lda) == s.pRowsA) &&
              CheckUniformStride(buf.aPtrBuf.template Get<uint64_t>(), cnt, s.aMatB, s.aBase, s.aGap);
    s.bFast = (static_cast<uint32_t>(t.ldb) == s.pRowsB) &&
              CheckUniformStride(buf.bPtrBuf.template Get<uint64_t>(), cnt, s.bMatB, s.bBase, s.bGap);
    s.cFast = (static_cast<uint32_t>(t.ldc) == m) &&
              CheckUniformStride(buf.cPtrBuf.template Get<uint64_t>(), cnt, s.cMatB, s.cBase, s.cGap);
    return s;
}

template <typename T>
__aicore__ inline void UltraTinyCastSources(
    UltraTinyBuffers<T>& buf, const UltraTinyStrideInfo& s, uint32_t cnt, bool betaZero, LocalTensor<float>& aSrc,
    LocalTensor<float>& bSrc, LocalTensor<float>& cSrc)
{
    constexpr uint32_t kGenMatStride = 4U * (32U / sizeof(T));
    if constexpr (sizeof(T) == 2) {
        aSrc = buf.aF32Buf.template Get<float>();
        bSrc = buf.bF32Buf.template Get<float>();
        cSrc = buf.cOldF32Buf.template Get<float>();
        Cast(aSrc, buf.aInBuf.template Get<T>(), RoundMode::CAST_NONE, cnt * (s.aFast ? 16U : kGenMatStride));
        Cast(bSrc, buf.bInBuf.template Get<T>(), RoundMode::CAST_NONE, cnt * (s.bFast ? 16U : kGenMatStride));
        if (!betaZero) {
            Cast(cSrc, buf.cInBuf.template Get<T>(), RoundMode::CAST_NONE, cnt * (s.cFast ? 16U : kGenMatStride));
        }
        PipeBarrier<PIPE_V>();
    } else {
        aSrc = buf.aInBuf.template Get<float>();
        bSrc = buf.bInBuf.template Get<float>();
        cSrc = buf.cInBuf.template Get<float>();
    }
}

template <typename T>
__aicore__ inline void UltraTinyComputeAndStore(
    UltraTinyBuffers<T>& buf, const UltraTinyStrideInfo& s, const GemmBatched22Tiling& t, uint32_t cnt, bool betaZero,
    const LocalTensor<float>& aSrc, const LocalTensor<float>& bSrc, const LocalTensor<float>& cSrc)
{
    constexpr uint32_t kLoadAlign = 32U / sizeof(T);
    constexpr uint32_t kGenMatStride = 4U * kLoadAlign;
    const uint32_t m = static_cast<uint32_t>(t.m);
    const uint32_t n = static_cast<uint32_t>(t.n);
    const uint32_t k = static_cast<uint32_t>(t.k);
    auto baseFast = buf.baseFastBuf.template Get<int32_t>();
    auto baseGen = buf.baseGenBuf.template Get<int32_t>();
    auto tmpIdx = buf.tmpIdxBuf.template Get<int32_t>();
    UltraTinyGatherToVec(
        buf.aVecBuf.template Get<float>(), aSrc, s.aFast ? baseFast : baseGen, tmpIdx, k, m,
        s.aFast ? s.pRowsA : kLoadAlign, t.transA != 0);
    UltraTinyGatherToVec(
        buf.bVecBuf.template Get<float>(), bSrc, s.bFast ? baseFast : baseGen, tmpIdx, n, k,
        s.bFast ? s.pRowsB : kLoadAlign, t.transB != 0);
    UltraTinyGemmCompute(
        buf.aVecBuf.template Get<float>(), buf.bVecBuf.template Get<float>(), buf.cVecBuf.template Get<float>(),
        buf.tmpVecBuf.template Get<float>(), m, n, k, t.alpha);
    if (!betaZero) {
        UltraTinyGatherToVec(
            buf.cOldVecBuf.template Get<float>(), cSrc, s.cFast ? baseFast : baseGen, tmpIdx, n, m,
            s.cFast ? m : kLoadAlign, false);
        Axpy(buf.cVecBuf.template Get<float>(), buf.cOldVecBuf.template Get<float>(), t.beta, m * n * 32U);
        PipeBarrier<PIPE_V>();
    }
    auto packIdx = s.cFast ? buf.packFastBuf.template Get<int32_t>() : buf.packGenBuf.template Get<int32_t>();
    Gather(
        buf.cOutF32Buf.template Get<float>(), buf.cVecBuf.template Get<float>(),
        packIdx.template ReinterpretCast<uint32_t>(), 0U, cnt * (s.cFast ? 16U : kGenMatStride));
    LocalTensor<half> cOutHalf;
    if constexpr (sizeof(T) == 2) {
        cOutHalf = buf.cOutHalfBuf.template Get<half>();
    }
    UltraTinyStoreGroup<T>(
        buf.cOutF32Buf.template Get<float>(), cOutHalf, buf.cPtrBuf.template Get<uint64_t>(), s.cFast, s.cBase, s.cGap,
        s.cMatB, s.cSkip, cnt, m, n, static_cast<uint32_t>(t.ldc));
    SyncEv<HardEvent::MTE3_MTE2>();
}

template <typename T>
__aicore__ inline void UltraTinyProcessGroup(
    UltraTinyBuffers<T>& buf, const GemmBatched22Tiling& t, uint32_t cnt, uint32_t maxCnt, bool& packGenBuilt)
{
    constexpr uint32_t kLoadAlign = 32U / sizeof(T);
    constexpr uint32_t kGenMatStride = 4U * kLoadAlign;
    const uint32_t m = static_cast<uint32_t>(t.m);
    const uint32_t n = static_cast<uint32_t>(t.n);
    const bool betaZero = (t.flags & GB22_FLAG_BETA_ZERO) != 0U;
    const UltraTinyStrideInfo s = DetectUltraTinyStrides<T>(buf, t, cnt);
    if (!s.cFast && !packGenBuilt) {
        BuildUltraTinyPackIdx(buf.packGenBuf.template Get<int32_t>(), maxCnt, kGenMatStride, kLoadAlign, m, n);
        packGenBuilt = true;
    }
    UltraTinyLoadMatGroup<T>(
        buf.aInBuf.template Get<T>(), buf.aPtrBuf.template Get<uint64_t>(), s.aFast, s.aBase, s.aGap, s.aMatB, s.aSkip,
        cnt, s.pRowsA, s.pColsA, static_cast<uint32_t>(t.lda));
    UltraTinyLoadMatGroup<T>(
        buf.bInBuf.template Get<T>(), buf.bPtrBuf.template Get<uint64_t>(), s.bFast, s.bBase, s.bGap, s.bMatB, s.bSkip,
        cnt, s.pRowsB, s.pColsB, static_cast<uint32_t>(t.ldb));
    if (!betaZero) {
        UltraTinyLoadMatGroup<T>(
            buf.cInBuf.template Get<T>(), buf.cPtrBuf.template Get<uint64_t>(), s.cFast, s.cBase, s.cGap, s.cMatB,
            s.cSkip, cnt, m, n, static_cast<uint32_t>(t.ldc));
    }
    SyncEv<HardEvent::MTE2_V>();
    LocalTensor<float> aSrc;
    LocalTensor<float> bSrc;
    LocalTensor<float> cSrc;
    UltraTinyCastSources<T>(buf, s, cnt, betaZero, aSrc, bSrc, cSrc);
    UltraTinyComputeAndStore<T>(buf, s, t, cnt, betaZero, aSrc, bSrc, cSrc);
}

template <typename T>
__aicore__ inline void InitUltraTinyBaseIdx(UltraTinyBuffers<T>& buf, uint32_t maxCnt, const GemmBatched22Tiling& t)
{
    constexpr uint32_t kGroup = 32U;
    constexpr uint32_t kGenMatStride = 4U * (32U / sizeof(T));
    auto baseFast = buf.baseFastBuf.template Get<int32_t>();
    auto baseGen = buf.baseGenBuf.template Get<int32_t>();
    for (uint32_t b = 0U; b < kGroup; ++b) {
        baseFast.SetValue(b, (b < maxCnt) ? static_cast<int32_t>(b * 16U * sizeof(float)) : 0);
        baseGen.SetValue(b, (b < maxCnt) ? static_cast<int32_t>(b * kGenMatStride * sizeof(float)) : 0);
    }
    if (t.ldc == t.m) {
        BuildUltraTinyPackIdx(
            buf.packFastBuf.template Get<int32_t>(), maxCnt, 16U, static_cast<uint32_t>(t.m),
            static_cast<uint32_t>(t.m), static_cast<uint32_t>(t.n));
    } else {
        SyncEv<HardEvent::S_V>();
    }
}

template <typename T>
__aicore__ inline void RunUltraTinyAivKernel(
    GM_ADDR aarray, GM_ADDR barray, GM_ADDR carray, const GemmBatched22Tiling& t)
{
    constexpr uint32_t kGroup = 32U;
    const uint32_t blockNum = GetBlockNum();
    if (blockNum == 0U) {
        return;
    }
    const uint32_t perCore = (t.batchCount + blockNum - 1U) / blockNum;
    const uint32_t startB = GetBlockIdx() * perCore;
    const uint32_t endB = (startB + perCore < t.batchCount) ? (startB + perCore) : t.batchCount;
    if (startB >= endB) {
        return;
    }
    TPipe pipe;
    UltraTinyBuffers<T> buf;
    buf.Init(pipe);
    const uint32_t maxCnt = ((endB - startB) < kGroup) ? (endB - startB) : kGroup;
    InitUltraTinyBaseIdx<T>(buf, maxCnt, t);
    bool packGenBuilt = false;

    GlobalTensor<uint64_t> ap;
    GlobalTensor<uint64_t> bp;
    GlobalTensor<uint64_t> cp;
    ap.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(aarray));
    bp.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(barray));
    cp.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(carray));
    const DataCopyPadExtParams<uint64_t> padPtr{false, 0, 0, 0};
    for (uint32_t base = startB; base < endB; base += kGroup) {
        const uint32_t cnt = (endB - base < kGroup) ? (endB - base) : kGroup;
        const DataCopyExtParams ptrExt{1U, static_cast<uint32_t>(cnt * sizeof(uint64_t)), 0U, 0U, 0U};
        DataCopyPad(buf.aPtrBuf.template Get<uint64_t>(), ap[base], ptrExt, padPtr);
        DataCopyPad(buf.bPtrBuf.template Get<uint64_t>(), bp[base], ptrExt, padPtr);
        DataCopyPad(buf.cPtrBuf.template Get<uint64_t>(), cp[base], ptrExt, padPtr);
        SyncEv<HardEvent::MTE2_S>();
        UltraTinyProcessGroup<T>(buf, t, cnt, maxCnt, packGenBuilt);
    }
}

// ============================================================================
// 5. Batch-8 Vectorized Pure-AIV GEMM Kernel.
// ============================================================================
template <typename T>
__aicore__ inline void Batch8LoadFlatOrScattered(
    const LocalTensor<T>& dstUb, const LocalTensor<uint64_t>& ptrUb, bool isFlat, uint64_t baseAddr, uint32_t matBytes,
    uint32_t slotElems, uint32_t cnt)
{
    const DataCopyPadExtParams<T> padT{false, 0, 0, 0};
    if (isFlat) {
        GlobalTensor<T> gm;
        gm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(baseAddr));
        DataCopyPad(dstUb, gm, DataCopyExtParams{1U, cnt * matBytes, 0U, 0U, 0U}, padT);
        return;
    }
    const DataCopyExtParams mExt{1U, matBytes, 0U, 0U, 0U};
    for (uint32_t q = 0U; q < cnt; ++q) {
        GlobalTensor<T> gm;
        gm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(ptrUb.GetValue(q)));
        DataCopyPad(dstUb[q * slotElems], gm, mExt, padT);
    }
}

template <typename T>
__aicore__ inline void Batch8GatherMatrix(
    const LocalTensor<float>& dstVec, const LocalTensor<T>& rawUb, const LocalTensor<float>& rawF32,
    const LocalTensor<int32_t>& baseIdx, const LocalTensor<int32_t>& colIdx, const LocalTensor<int32_t>& tmpIdx,
    uint32_t cnt, uint32_t stepElems, uint32_t outerN, uint32_t innerN, bool trans)
{
    constexpr uint32_t kG = 8U;
    for (uint32_t g = 0U; g < kG; ++g) {
        baseIdx.SetValue(g, static_cast<int32_t>(((g < cnt) ? g : 0U) * stepElems * sizeof(float)));
    }
    SyncEv<HardEvent::S_V>();
    for (uint32_t in = 0U; in < innerN; ++in) {
        const int32_t off = static_cast<int32_t>((trans ? (in * outerN) : in) * sizeof(float));
        Adds(colIdx[in * kG], baseIdx, off, kG);
    }
    PipeBarrier<PIPE_V>();
    for (uint32_t o = 0U; o < outerN; ++o) {
        const int32_t off = static_cast<int32_t>((trans ? o : (o * innerN)) * sizeof(float));
        Adds(tmpIdx[o * innerN * kG], colIdx, off, innerN * kG);
    }
    const uint32_t totalElems = outerN * innerN * kG;
    if constexpr (sizeof(T) == 2) {
        Cast(rawF32, rawUb, RoundMode::CAST_NONE, cnt * stepElems);
        PipeBarrier<PIPE_V>();
        Gather(dstVec, rawF32, tmpIdx.ReinterpretCast<uint32_t>(), 0U, totalElems);
    } else {
        PipeBarrier<PIPE_V>();
        Gather(dstVec, rawUb, tmpIdx.ReinterpretCast<uint32_t>(), 0U, totalElems);
    }
}

__aicore__ inline void Batch8GemmMatmul(
    const LocalTensor<float>& aVec, const LocalTensor<float>& bVec, const LocalTensor<float>& cVec,
    const LocalTensor<float>& prod, uint32_t m, uint32_t n, uint32_t k, float alpha)
{
    constexpr uint32_t kG = 8U;
    const BinaryRepeatParams mulP{1U, 1U, 0U, static_cast<uint8_t>(m), 0U, static_cast<uint8_t>(k)};
    for (uint32_t i0 = 0U; i0 < m; i0 += 8U) {
        const uint32_t rem = (m - i0 < 8U) ? (m - i0) : 8U;
        Mul(cVec[i0 * kG], aVec[i0 * kG], bVec, static_cast<uint64_t>(rem * kG), static_cast<uint8_t>(n), mulP);
    }
    for (uint32_t p = 1U; p < k; ++p) {
        PipeBarrier<PIPE_V>();
        for (uint32_t i0 = 0U; i0 < m; i0 += 8U) {
            const uint32_t rem = (m - i0 < 8U) ? (m - i0) : 8U;
            Mul(prod[i0 * kG], aVec[(p * m + i0) * kG], bVec[p * kG], static_cast<uint64_t>(rem * kG),
                static_cast<uint8_t>(n), mulP);
        }
        PipeBarrier<PIPE_V>();
        Add(cVec, cVec, prod, m * n * kG);
    }
    PipeBarrier<PIPE_V>();
    if (alpha != 1.0f) {
        Muls(cVec, cVec, alpha, m * n * kG);
        PipeBarrier<PIPE_V>();
    }
}

template <typename T>
__aicore__ inline void Batch8PackAndStore(
    const LocalTensor<float>& cVec, const LocalTensor<float>& rawF32, const LocalTensor<T>& outUb,
    const LocalTensor<int32_t>& eIdx, const LocalTensor<int32_t>& tmpIdx, const LocalTensor<uint64_t>& cPtrUb,
    uint32_t cnt, uint32_t cMatElems, uint32_t cSlot)
{
    for (uint32_t q = 0U; q < cnt; ++q) {
        auto idxUse = eIdx;
        if (q > 0U) {
            Adds(tmpIdx, eIdx, static_cast<int32_t>(q * sizeof(float)), cMatElems);
            PipeBarrier<PIPE_V>();
            idxUse = tmpIdx;
        }
        if constexpr (sizeof(T) == 2) {
            Gather(rawF32[q * cSlot], cVec, idxUse.ReinterpretCast<uint32_t>(), 0U, cMatElems);
            PipeBarrier<PIPE_V>();
        } else {
            Gather(outUb[q * cSlot], cVec, idxUse.ReinterpretCast<uint32_t>(), 0U, cMatElems);
            if (q + 1U < cnt) {
                PipeBarrier<PIPE_V>();
            }
        }
    }
    if constexpr (sizeof(T) == 2) {
        Cast(outUb, rawF32, RoundMode::CAST_ROUND, cnt * cSlot);
    }
    SyncEv<HardEvent::V_MTE3>();
    const DataCopyExtParams flatSt{1U, static_cast<uint32_t>(cMatElems * sizeof(T)), 0U, 0U, 0U};
    for (uint32_t q = 0U; q < cnt; ++q) {
        GlobalTensor<T> cg;
        cg.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(cPtrUb.GetValue(q)));
        DataCopyPad(cg, outUb[q * cSlot], flatSt);
    }
    SyncEv<HardEvent::MTE3_MTE2>();
}

template <typename T>
struct Batch8Buffers {
    TBuf<TPosition::VECIN> aPtrBuf;
    TBuf<TPosition::VECIN> bPtrBuf;
    TBuf<TPosition::VECIN> cPtrBuf;
    TBuf<TPosition::VECIN> rawABuf;
    TBuf<TPosition::VECIN> rawBBuf;
    TBuf<TPosition::VECIN> rawCBuf;
    TBuf<TPosition::VECCALC> aVecBuf;
    TBuf<TPosition::VECCALC> bVecBuf;
    TBuf<TPosition::VECCALC> cVecBuf;
    TBuf<TPosition::VECCALC> prodBuf;
    TBuf<TPosition::VECCALC> tmpIdxBuf;
    TBuf<TPosition::VECCALC> colIdxBuf;
    TBuf<TPosition::VECCALC> baseBuf;
    TBuf<TPosition::VECCALC> eIdxBuf;
    TBuf<TPosition::VECCALC> row64Buf;
    TBuf<TPosition::VECCALC> rawF32Buf;
    TBuf<TPosition::VECOUT> outBuf;

    __aicore__ inline void Init(
        TPipe& pipe, uint32_t m, uint32_t n, uint32_t k, uint32_t aSlot, uint32_t bSlot, uint32_t cSlot)
    {
        constexpr uint32_t kG = 8U;
        const uint32_t mkG = m * k * kG;
        const uint32_t nkG = n * k * kG;
        const uint32_t mnG = m * n * kG;
        const uint32_t maxVecG = (mnG > nkG) ? ((mnG > mkG) ? mnG : mkG) : ((nkG > mkG) ? nkG : mkG);
        const uint32_t mnAlign64 = ((m * n + 63U) / 64U) * 64U;
        const uint32_t maxSlot =
            (cSlot > bSlot) ? ((cSlot > aSlot) ? cSlot : aSlot) : ((bSlot > aSlot) ? bSlot : aSlot);
        pipe.InitBuffer(aPtrBuf, kG * sizeof(uint64_t));
        pipe.InitBuffer(bPtrBuf, kG * sizeof(uint64_t));
        pipe.InitBuffer(cPtrBuf, kG * sizeof(uint64_t));
        pipe.InitBuffer(rawABuf, (kG * aSlot + 16U) * sizeof(T));
        pipe.InitBuffer(rawBBuf, (kG * bSlot + 16U) * sizeof(T));
        pipe.InitBuffer(rawCBuf, (kG * cSlot + 16U) * sizeof(T));
        pipe.InitBuffer(aVecBuf, mkG * sizeof(float));
        pipe.InitBuffer(bVecBuf, nkG * sizeof(float));
        pipe.InitBuffer(cVecBuf, mnG * sizeof(float));
        pipe.InitBuffer(prodBuf, mnG * sizeof(float));
        pipe.InitBuffer(tmpIdxBuf, maxVecG * sizeof(int32_t));
        pipe.InitBuffer(colIdxBuf, ((((m > k) ? m : k) * kG + 15U) / 16U) * 16U * sizeof(int32_t));
        pipe.InitBuffer(baseBuf, kG * sizeof(int32_t));
        pipe.InitBuffer(eIdxBuf, mnAlign64 * sizeof(int32_t));
        pipe.InitBuffer(row64Buf, 64U * sizeof(int32_t));
        if constexpr (sizeof(T) == 2) {
            pipe.InitBuffer(rawF32Buf, (kG * maxSlot + 16U) * sizeof(float));
        }
        pipe.InitBuffer(outBuf, (kG * cSlot + 16U) * sizeof(T));
    }
};

template <typename T>
__aicore__ inline bool Batch8LoadInputs(
    Batch8Buffers<T>& buf, const GemmBatched22Tiling& t, uint32_t cnt, uint32_t aSlot, uint32_t bSlot, uint32_t cSlot,
    bool betaZero, bool& aFlat, bool& bFlat)
{
    const uint32_t m = static_cast<uint32_t>(t.m);
    const uint32_t n = static_cast<uint32_t>(t.n);
    const uint32_t k = static_cast<uint32_t>(t.k);
    uint64_t aBase = 0ULL;
    uint64_t bBase = 0ULL;
    uint64_t cBase = 0ULL;
    uint32_t aGap = 0U;
    uint32_t bGap = 0U;
    uint32_t cGap = 0U;
    aFlat =
        CheckUniformStride(buf.aPtrBuf.template Get<uint64_t>(), cnt, m * k * sizeof(T), aBase, aGap) && (aGap == 0U);
    bFlat =
        CheckUniformStride(buf.bPtrBuf.template Get<uint64_t>(), cnt, k * n * sizeof(T), bBase, bGap) && (bGap == 0U);
    const bool cFlat =
        CheckUniformStride(buf.cPtrBuf.template Get<uint64_t>(), cnt, m * n * sizeof(T), cBase, cGap) && (cGap == 0U);
    Batch8LoadFlatOrScattered<T>(
        buf.rawABuf.template Get<T>(), buf.aPtrBuf.template Get<uint64_t>(), aFlat, aBase, m * k * sizeof(T), aSlot,
        cnt);
    Batch8LoadFlatOrScattered<T>(
        buf.rawBBuf.template Get<T>(), buf.bPtrBuf.template Get<uint64_t>(), bFlat, bBase, k * n * sizeof(T), bSlot,
        cnt);
    if (!betaZero) {
        Batch8LoadFlatOrScattered<T>(
            buf.rawCBuf.template Get<T>(), buf.cPtrBuf.template Get<uint64_t>(), cFlat, cBase, m * n * sizeof(T), cSlot,
            cnt);
    }
    SyncEv<HardEvent::MTE2_V>();
    return cFlat;
}

template <typename T>
__aicore__ inline void Batch8ProcessGroup(
    Batch8Buffers<T>& buf, const GemmBatched22Tiling& t, uint32_t cnt, uint32_t aSlot, uint32_t bSlot, uint32_t cSlot)
{
    constexpr uint32_t kG = 8U;
    const uint32_t m = static_cast<uint32_t>(t.m);
    const uint32_t n = static_cast<uint32_t>(t.n);
    const uint32_t k = static_cast<uint32_t>(t.k);
    const bool betaZero = (t.flags & GB22_FLAG_BETA_ZERO) != 0U;
    bool aFlat = false;
    bool bFlat = false;
    const bool cFlat = Batch8LoadInputs<T>(buf, t, cnt, aSlot, bSlot, cSlot, betaZero, aFlat, bFlat);

    LocalTensor<float> rawF32;
    if constexpr (sizeof(T) == 2) {
        rawF32 = buf.rawF32Buf.template Get<float>();
    }
    Batch8GatherMatrix<T>(
        buf.aVecBuf.template Get<float>(), buf.rawABuf.template Get<T>(), rawF32, buf.baseBuf.template Get<int32_t>(),
        buf.colIdxBuf.template Get<int32_t>(), buf.tmpIdxBuf.template Get<int32_t>(), cnt, aFlat ? (m * k) : aSlot, k,
        m, t.transA != 0);
    SyncEv<HardEvent::V_S>();
    Batch8GatherMatrix<T>(
        buf.bVecBuf.template Get<float>(), buf.rawBBuf.template Get<T>(), rawF32, buf.baseBuf.template Get<int32_t>(),
        buf.colIdxBuf.template Get<int32_t>(), buf.tmpIdxBuf.template Get<int32_t>(), cnt, bFlat ? (k * n) : bSlot, n,
        k, t.transB != 0);
    PipeBarrier<PIPE_V>();

    auto cVec = buf.cVecBuf.template Get<float>();
    auto prod = buf.prodBuf.template Get<float>();
    Batch8GemmMatmul(
        buf.aVecBuf.template Get<float>(), buf.bVecBuf.template Get<float>(), cVec, prod, m, n, k, t.alpha);
    if (!betaZero) {
        SyncEv<HardEvent::V_S>();
        Batch8GatherMatrix<T>(
            prod, buf.rawCBuf.template Get<T>(), rawF32, buf.baseBuf.template Get<int32_t>(),
            buf.colIdxBuf.template Get<int32_t>(), buf.tmpIdxBuf.template Get<int32_t>(), cnt, cFlat ? (m * n) : cSlot,
            n, m, false);
        PipeBarrier<PIPE_V>();
        Axpy(cVec, prod, t.beta, m * n * kG);
        PipeBarrier<PIPE_V>();
    }
    Batch8PackAndStore<T>(
        cVec, rawF32, buf.outBuf.template Get<T>(), buf.eIdxBuf.template Get<int32_t>(),
        buf.tmpIdxBuf.template Get<int32_t>(), buf.cPtrBuf.template Get<uint64_t>(), cnt, m * n, cSlot);
}

__aicore__ inline void InitBatch8EIdx(
    const LocalTensor<int32_t>& row64, const LocalTensor<int32_t>& eIdx, uint32_t mnAlign64)
{
    constexpr uint32_t kG = 8U;
    for (uint32_t i = 0U; i < 64U; ++i) {
        row64.SetValue(i, static_cast<int32_t>(i * kG * sizeof(float)));
    }
    SyncEv<HardEvent::S_V>();
    for (uint32_t off = 0U; off < mnAlign64; off += 64U) {
        Adds(eIdx[off], row64, static_cast<int32_t>(off * kG * sizeof(float)), 64U);
    }
    PipeBarrier<PIPE_V>();
}

template <typename T>
__aicore__ inline void RunBatch8AivKernel(GM_ADDR aarray, GM_ADDR barray, GM_ADDR carray, const GemmBatched22Tiling& t)
{
    constexpr uint32_t kC0 = 32U / sizeof(T);
    constexpr uint32_t kG = 8U;
    uint32_t startB = 0U;
    uint32_t endB = 0U;
    ComputeBatchRange(t.batchCount, GetBlockIdx(), GetBlockNum(), startB, endB);
    if (startB >= endB) {
        return;
    }
    const uint32_t m = static_cast<uint32_t>(t.m);
    const uint32_t n = static_cast<uint32_t>(t.n);
    const uint32_t k = static_cast<uint32_t>(t.k);
    const uint32_t aSlot = ((m * k + kC0 - 1U) / kC0) * kC0;
    const uint32_t bSlot = ((k * n + kC0 - 1U) / kC0) * kC0;
    const uint32_t cSlot = ((m * n + kC0 - 1U) / kC0) * kC0;
    const uint32_t mnAlign64 = ((m * n + 63U) / 64U) * 64U;

    TPipe pipe;
    Batch8Buffers<T> buf;
    buf.Init(pipe, m, n, k, aSlot, bSlot, cSlot);
    InitBatch8EIdx(buf.row64Buf.template Get<int32_t>(), buf.eIdxBuf.template Get<int32_t>(), mnAlign64);
    GlobalTensor<uint64_t> ap;
    GlobalTensor<uint64_t> bp;
    GlobalTensor<uint64_t> cp;
    ap.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(aarray));
    bp.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(barray));
    cp.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(carray));
    const DataCopyPadExtParams<uint64_t> padPtr{false, 0, 0, 0};

    for (uint32_t base = startB; base < endB; base += kG) {
        const uint32_t cnt = (endB - base < kG) ? (endB - base) : kG;
        const DataCopyExtParams ptrExt{1U, static_cast<uint32_t>(cnt * sizeof(uint64_t)), 0U, 0U, 0U};
        DataCopyPad(buf.aPtrBuf.template Get<uint64_t>(), ap[base], ptrExt, padPtr);
        DataCopyPad(buf.bPtrBuf.template Get<uint64_t>(), bp[base], ptrExt, padPtr);
        DataCopyPad(buf.cPtrBuf.template Get<uint64_t>(), cp[base], ptrExt, padPtr);
        SyncEv<HardEvent::MTE2_S>();
        Batch8ProcessGroup<T>(buf, t, cnt, aSlot, bSlot, cSlot);
    }
}

} // namespace

extern "C" __global__ __aicore__ __vector__ void sgemm_batched22_scale_kernel(GM_ADDR carray, GemmBatched22Tiling t)
{
    RunScaleKernel<float>(carray, t);
}
extern "C" __global__ __aicore__ __vector__ void hgemm_batched22_scale_kernel(GM_ADDR carray, GemmBatched22Tiling t)
{
    RunScaleKernel<half>(carray, t);
}
extern "C" __global__ __aicore__ __vector__ void sgemm_batched22_tiny1x1_kernel(
    GM_ADDR aarray, GM_ADDR barray, GM_ADDR carray, GemmBatched22Tiling t)
{
    RunTiny1x1Kernel<float>(aarray, barray, carray, t);
}
extern "C" __global__ __aicore__ __vector__ void hgemm_batched22_tiny1x1_kernel(
    GM_ADDR aarray, GM_ADDR barray, GM_ADDR carray, GemmBatched22Tiling t)
{
    RunTiny1x1Kernel<half>(aarray, barray, carray, t);
}
extern "C" __global__ __aicore__ __vector__ void sgemm_batched22_rank1_kernel(
    GM_ADDR aarray, GM_ADDR barray, GM_ADDR carray, GemmBatched22Tiling t)
{
    RunRank1AivKernel<float>(aarray, barray, carray, t);
}
extern "C" __global__ __aicore__ __vector__ void hgemm_batched22_rank1_kernel(
    GM_ADDR aarray, GM_ADDR barray, GM_ADDR carray, GemmBatched22Tiling t)
{
    RunRank1AivKernel<half>(aarray, barray, carray, t);
}
extern "C" __global__ __aicore__ __vector__ void sgemm_batched22_ultra_tiny_aiv_kernel(
    GM_ADDR aarray, GM_ADDR barray, GM_ADDR carray, GemmBatched22Tiling t)
{
    RunUltraTinyAivKernel<float>(aarray, barray, carray, t);
}
extern "C" __global__ __aicore__ __vector__ void hgemm_batched22_ultra_tiny_aiv_kernel(
    GM_ADDR aarray, GM_ADDR barray, GM_ADDR carray, GemmBatched22Tiling t)
{
    RunUltraTinyAivKernel<half>(aarray, barray, carray, t);
}
extern "C" __global__ __aicore__ __vector__ void sgemm_batched22_batch8_aiv_kernel(
    GM_ADDR aarray, GM_ADDR barray, GM_ADDR carray, GemmBatched22Tiling t)
{
    RunBatch8AivKernel<float>(aarray, barray, carray, t);
}
extern "C" __global__ __aicore__ __vector__ void hgemm_batched22_batch8_aiv_kernel(
    GM_ADDR aarray, GM_ADDR barray, GM_ADDR carray, GemmBatched22Tiling t)
{
    RunBatch8AivKernel<half>(aarray, barray, carray, t);
}

void SgemmBatched22ScaleLaunch(uint32_t blocks, void* stream, GM_ADDR carray, GemmBatched22Tiling t)
{
    sgemm_batched22_scale_kernel<<<blocks, nullptr, stream>>>(carray, t);
}
void HgemmBatched22ScaleLaunch(uint32_t blocks, void* stream, GM_ADDR carray, GemmBatched22Tiling t)
{
    hgemm_batched22_scale_kernel<<<blocks, nullptr, stream>>>(carray, t);
}
void SgemmBatched22Tiny1x1Launch(
    uint32_t blocks, void* stream, GM_ADDR aarray, GM_ADDR barray, GM_ADDR carray, GemmBatched22Tiling t)
{
    sgemm_batched22_tiny1x1_kernel<<<blocks, nullptr, stream>>>(aarray, barray, carray, t);
}
void HgemmBatched22Tiny1x1Launch(
    uint32_t blocks, void* stream, GM_ADDR aarray, GM_ADDR barray, GM_ADDR carray, GemmBatched22Tiling t)
{
    hgemm_batched22_tiny1x1_kernel<<<blocks, nullptr, stream>>>(aarray, barray, carray, t);
}
void SgemmBatched22Rank1Launch(
    uint32_t blocks, void* stream, GM_ADDR aarray, GM_ADDR barray, GM_ADDR carray, GemmBatched22Tiling t)
{
    sgemm_batched22_rank1_kernel<<<blocks, nullptr, stream>>>(aarray, barray, carray, t);
}
void HgemmBatched22Rank1Launch(
    uint32_t blocks, void* stream, GM_ADDR aarray, GM_ADDR barray, GM_ADDR carray, GemmBatched22Tiling t)
{
    hgemm_batched22_rank1_kernel<<<blocks, nullptr, stream>>>(aarray, barray, carray, t);
}
void SgemmBatched22UltraTinyAivLaunch(
    uint32_t blocks, void* stream, GM_ADDR aarray, GM_ADDR barray, GM_ADDR carray, GemmBatched22Tiling t)
{
    sgemm_batched22_ultra_tiny_aiv_kernel<<<blocks, nullptr, stream>>>(aarray, barray, carray, t);
}
void HgemmBatched22UltraTinyAivLaunch(
    uint32_t blocks, void* stream, GM_ADDR aarray, GM_ADDR barray, GM_ADDR carray, GemmBatched22Tiling t)
{
    hgemm_batched22_ultra_tiny_aiv_kernel<<<blocks, nullptr, stream>>>(aarray, barray, carray, t);
}
void SgemmBatched22Batch8AivLaunch(
    uint32_t blocks, void* stream, GM_ADDR aarray, GM_ADDR barray, GM_ADDR carray, GemmBatched22Tiling t)
{
    sgemm_batched22_batch8_aiv_kernel<<<blocks, nullptr, stream>>>(aarray, barray, carray, t);
}
void HgemmBatched22Batch8AivLaunch(
    uint32_t blocks, void* stream, GM_ADDR aarray, GM_ADDR barray, GM_ADDR carray, GemmBatched22Tiling t)
{
    hgemm_batched22_batch8_aiv_kernel<<<blocks, nullptr, stream>>>(aarray, barray, carray, t);
}
