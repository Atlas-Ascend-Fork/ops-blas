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

__aicore__ inline uint64_t Align512(uint64_t bytes) { return ((bytes + 511ULL) / 512ULL) * 512ULL; }

struct PrePackLayout {
    uint32_t aRows;
    uint32_t aCols;
    uint32_t bRows;
    uint32_t bCols;
    uint64_t ptrBytes;
    uint64_t aMatBytes;
    uint64_t bMatBytes;
    uint64_t cMatBytes;
    uint64_t wsABaseAddr;
    uint64_t wsBBaseAddr;
    uint64_t wsCBaseAddr;
    bool hasCPad;
};

__aicore__ inline PrePackLayout MakePrePackLayout(GM_ADDR wsGm, const GemmBatched22Tiling& t, uint32_t elemBytes)
{
    PrePackLayout l{};
    const bool ta = (t.transA != 0);
    const bool tb = (t.transB != 0);
    l.aRows = ta ? static_cast<uint32_t>(t.k) : static_cast<uint32_t>(t.m);
    l.aCols = ta ? static_cast<uint32_t>(t.m) : static_cast<uint32_t>(t.k);
    l.bRows = tb ? static_cast<uint32_t>(t.n) : static_cast<uint32_t>(t.k);
    l.bCols = tb ? static_cast<uint32_t>(t.k) : static_cast<uint32_t>(t.n);
    l.hasCPad = (t.ringTileElems > 0U);
    l.ptrBytes = Align512(static_cast<uint64_t>(t.batchCount) * sizeof(uint64_t));
    l.aMatBytes = Align512(static_cast<uint64_t>(t.splitK) * l.aCols * elemBytes);
    l.bMatBytes = Align512(static_cast<uint64_t>(t.splitParts) * l.bCols * elemBytes);
    l.cMatBytes =
        l.hasCPad ? Align512(static_cast<uint64_t>(t.ringTileElems) * static_cast<uint64_t>(t.n) * elemBytes) : 0ULL;
    l.wsABaseAddr = reinterpret_cast<uint64_t>(wsGm) + (l.hasCPad ? 3ULL : 2ULL) * l.ptrBytes;
    l.wsBBaseAddr = l.wsABaseAddr + static_cast<uint64_t>(t.batchCount) * l.aMatBytes;
    l.wsCBaseAddr = l.wsBBaseAddr + static_cast<uint64_t>(t.batchCount) * l.bMatBytes;
    return l;
}

__aicore__ inline void WritePtrTable(
    const GlobalTensor<uint64_t>& dst, const LocalTensor<uint64_t>& pUb, uint64_t baseAddr, uint64_t matBytes,
    uint32_t b0, uint32_t cnt)
{
    for (uint32_t i = 0U; i < cnt; ++i) {
        pUb.SetValue(i, baseAddr + static_cast<uint64_t>(b0 + i) * matBytes);
    }
    SyncEv<HardEvent::S_MTE3>();
    DataCopyPad(dst[b0], pUb, DataCopyExtParams{1U, static_cast<uint32_t>(cnt * sizeof(uint64_t)), 0U, 0U, 0U});
    SyncEv<HardEvent::MTE3_S>();
}

__aicore__ inline void PrePackInitPtrTables(TPipe& pipe, GM_ADDR wsGm, const PrePackLayout& l, uint32_t batchCount)
{
    constexpr uint32_t kPtrChunk = 512U;
    TBuf<TPosition::VECOUT> ptrBuf;
    pipe.InitBuffer(ptrBuf, kPtrChunk * sizeof(uint64_t));
    auto pUb = ptrBuf.Get<uint64_t>();
    GlobalTensor<uint64_t> outAp;
    GlobalTensor<uint64_t> outBp;
    GlobalTensor<uint64_t> outCp;
    outAp.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(wsGm));
    outBp.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(wsGm + l.ptrBytes));
    outCp.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(wsGm + 2ULL * l.ptrBytes));
    for (uint32_t b0 = 0U; b0 < batchCount; b0 += kPtrChunk) {
        const uint32_t cnt = (batchCount - b0 < kPtrChunk) ? (batchCount - b0) : kPtrChunk;
        WritePtrTable(outAp, pUb, l.wsABaseAddr, l.aMatBytes, b0, cnt);
        WritePtrTable(outBp, pUb, l.wsBBaseAddr, l.bMatBytes, b0, cnt);
        if (l.hasCPad) {
            WritePtrTable(outCp, pUb, l.wsCBaseAddr, l.cMatBytes, b0, cnt);
        }
    }
}

__aicore__ inline uint32_t ComputePrePackMaxCols(uint32_t ldPad, uint32_t elemBytes)
{
    const uint32_t colBytes = ldPad * elemBytes;
    uint32_t maxCols = (colBytes > 0U) ? (65536U / colBytes) : 1U;
    if (maxCols < 1U) {
        maxCols = 1U;
    }
    return (maxCols > 4095U) ? 4095U : maxCols;
}

__aicore__ inline void ComputePrePackChunks(
    const PrePackLayout& l, const GemmBatched22Tiling& t, uint32_t elemBytes, uint32_t blockNum, uint32_t& aChunks,
    uint32_t& bChunks)
{
    if (t.batchCount == 0U) {
        aChunks = 0U;
        bChunks = 0U;
        return;
    }
    const uint32_t aMax = ComputePrePackMaxCols(t.splitK, elemBytes);
    const uint32_t bMax = ComputePrePackMaxCols(t.splitParts, elemBytes);
    if (aMax == 0U || bMax == 0U) {
        aChunks = 0U;
        bChunks = 0U;
        return;
    }
    aChunks = (l.aCols + aMax - 1U) / aMax;
    bChunks = (l.bCols + bMax - 1U) / bMax;
    if (static_cast<uint64_t>(t.batchCount) * (aChunks + bChunks) < blockNum) {
        const uint32_t target = (blockNum / 2U + t.batchCount - 1U) / t.batchCount;
        if (aChunks < target && l.aCols > aChunks) {
            aChunks = (target < l.aCols) ? target : l.aCols;
        }
        if (bChunks < target && l.bCols > bChunks) {
            bChunks = (target < l.bCols) ? target : l.bCols;
        }
    }
}

template <typename T>
__aicore__ inline void PrePackCopyChunk(
    const LocalTensor<T>& ub, const GlobalTensor<uint64_t>& ptrArr, uint64_t dstBaseAddr, uint64_t dstMatBytes,
    uint32_t batch, uint32_t rows, uint32_t ld, uint32_t ldPad, uint32_t cStart, uint32_t cntCols)
{
    const uint32_t rightPad = ldPad - rows;
    const uint64_t gapBytes = static_cast<uint64_t>(ld - rows) * sizeof(T);
    GlobalTensor<T> srcGm;
    GlobalTensor<T> dstGm;
    srcGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(ptrArr.GetValue(batch)));
    dstGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(dstBaseAddr + static_cast<uint64_t>(batch) * dstMatBytes));
    const DataCopyPadExtParams<T> pad{rightPad > 0U, 0U, static_cast<uint8_t>(rightPad), static_cast<T>(0)};
    if (gapBytes <= 0xFFFFFFFFULL) {
        const DataCopyExtParams ext{
            static_cast<uint16_t>(cntCols), static_cast<uint32_t>(rows * sizeof(T)), static_cast<uint32_t>(gapBytes),
            0U, 0U};
        DataCopyPad(ub, srcGm[static_cast<uint64_t>(cStart) * ld], ext, pad);
    } else {
        const DataCopyExtParams ext{1U, static_cast<uint32_t>(rows * sizeof(T)), 0U, 0U, 0U};
        for (uint32_t c = 0U; c < cntCols; ++c) {
            DataCopyPad(ub[c * ldPad], srcGm[static_cast<uint64_t>(cStart + c) * ld], ext, pad);
        }
    }
    SyncEv<HardEvent::MTE2_MTE3>();
    DataCopy(dstGm[static_cast<uint64_t>(cStart) * ldPad], ub, cntCols * ldPad);
    SyncEv<HardEvent::MTE3_MTE2>();
}

template <typename T>
__aicore__ inline void PrePackDispatchTask(
    const LocalTensor<T>& ub, const GlobalTensor<uint64_t>& ap, const GlobalTensor<uint64_t>& bp,
    const PrePackLayout& l, const GemmBatched22Tiling& t, uint64_t task, uint64_t totalATasks, uint32_t aChunks,
    uint32_t bChunks)
{
    const bool isB = (task >= totalATasks);
    const uint64_t sub = isB ? (task - totalATasks) : task;
    const uint32_t chunks = isB ? bChunks : aChunks;
    if (chunks == 0U) {
        return;
    }
    const uint32_t cols = isB ? l.bCols : l.aCols;
    const uint32_t cIdx = static_cast<uint32_t>(sub % chunks);
    const uint32_t cStart = (cols * cIdx) / chunks;
    const uint32_t cEnd = (cols * (cIdx + 1U)) / chunks;
    if (cStart >= cEnd) {
        return;
    }
    PrePackCopyChunk<T>(
        ub, isB ? bp : ap, isB ? l.wsBBaseAddr : l.wsABaseAddr, isB ? l.bMatBytes : l.aMatBytes,
        static_cast<uint32_t>(sub / chunks), isB ? l.bRows : l.aRows, static_cast<uint32_t>(isB ? t.ldb : t.lda),
        isB ? t.splitParts : t.splitK, cStart, cEnd - cStart);
}

template <typename T>
__aicore__ inline void RunPrePackABKernel(GM_ADDR aarray, GM_ADDR barray, GM_ADDR wsGm, const GemmBatched22Tiling& t)
{
    const uint32_t batchCount = t.batchCount;
    const uint32_t blockNum = GetBlockNum();
    if (batchCount == 0U || blockNum == 0U) {
        return;
    }
    const PrePackLayout l = MakePrePackLayout(wsGm, t, sizeof(T));
    TPipe pipe;
    TBuf<TPosition::VECCALC> dataBuf;
    pipe.InitBuffer(dataBuf, 65536U);
    auto ub = dataBuf.Get<T>();
    if (GetBlockIdx() == 0U) {
        PrePackInitPtrTables(pipe, wsGm, l, batchCount);
    }
    uint32_t aChunks = 1U;
    uint32_t bChunks = 1U;
    ComputePrePackChunks(l, t, sizeof(T), blockNum, aChunks, bChunks);
    const uint64_t totalATasks = static_cast<uint64_t>(batchCount) * aChunks;
    const uint64_t totalTasks = totalATasks + static_cast<uint64_t>(batchCount) * bChunks;
    GlobalTensor<uint64_t> ap;
    GlobalTensor<uint64_t> bp;
    ap.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(aarray));
    bp.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(barray));
    for (uint64_t task = GetBlockIdx(); task < totalTasks; task += blockNum) {
        PrePackDispatchTask<T>(ub, ap, bp, l, t, task, totalATasks, aChunks, bChunks);
    }
}

// ============================================================================
// 2. Aligned L2 C_pad -> Contiguous GM C Unpack Kernel.
// ============================================================================
__aicore__ inline void UnpackCEventFlags(bool isWait)
{
    if (!isWait) {
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
        SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
        return;
    }
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
    PipeBarrier<PIPE_ALL>();
}

template <typename T>
__aicore__ inline void UnpackCStep(
    const LocalTensor<T>& inUb, const LocalTensor<T>& outUb, TBuf<TPosition::VECCALC>& patBuf,
    const GlobalTensor<T>& srcGm, const GlobalTensor<T>& dstGm, uint32_t row0, uint32_t cntRows, uint32_t m,
    uint32_t ldcPad, uint8_t src0RepStride, event_t ev)
{
    constexpr uint32_t kC0 = 32U / sizeof(T);
    WaitFlag<HardEvent::V_MTE2>(ev);
    DataCopy(inUb, srcGm[static_cast<uint64_t>(row0) * ldcPad], cntRows * ldcPad);
    SetFlag<HardEvent::MTE2_V>(ev);

    WaitFlag<HardEvent::MTE2_V>(ev);
    WaitFlag<HardEvent::MTE3_V>(ev);
    uint64_t rsvdCnt = 0ULL;
    const GatherMaskParams gmp{1U, static_cast<uint16_t>(cntRows), src0RepStride, 0U};
    if constexpr (sizeof(T) == 2) {
        GatherMask(outUb, inUb, patBuf.Get<uint16_t>(), true, ldcPad, gmp, rsvdCnt);
    } else {
        GatherMask(outUb, inUb, patBuf.Get<uint32_t>(), true, ldcPad, gmp, rsvdCnt);
    }
    SetFlag<HardEvent::V_MTE2>(ev);
    SetFlag<HardEvent::V_MTE3>(ev);

    WaitFlag<HardEvent::V_MTE3>(ev);
    const uint64_t dstOff = static_cast<uint64_t>(row0) * m;
    if (cntRows == kC0) {
        DataCopy(dstGm[dstOff], outUb, kC0 * m);
    } else {
        DataCopyPad(
            dstGm[dstOff], outUb, DataCopyExtParams{1U, static_cast<uint32_t>(cntRows * m * sizeof(T)), 0U, 0U, 0U});
    }
    SetFlag<HardEvent::MTE3_V>(ev);
}

template <typename T>
__aicore__ inline void UnpackCInitMask(
    TPipe& pipe, TBuf<TPosition::VECIN>& inBuf, TBuf<TPosition::VECOUT>& outBuf, TBuf<TPosition::VECCALC>& patBuf,
    uint32_t slotElems, uint32_t m, uint32_t ldcPad)
{
    pipe.InitBuffer(inBuf, 2U * slotElems * sizeof(T));
    pipe.InitBuffer(outBuf, 2U * slotElems * sizeof(T));
    pipe.InitBuffer(patBuf, ((ldcPad / 8U) + 31U) / 32U * 32U);
    if constexpr (sizeof(T) == 2) {
        BuildRowBitmask<uint16_t>(patBuf.Get<uint16_t>(), m, ldcPad / 16U);
    } else {
        BuildRowBitmask<uint32_t>(patBuf.Get<uint32_t>(), m, ldcPad / 32U);
    }
    SyncEv<HardEvent::S_V>();
}

template <typename T>
__aicore__ inline void RunUnpackCKernel(GM_ADDR carray, GM_ADDR wsGm, const GemmBatched22Tiling& t)
{
    constexpr uint32_t kC0 = 32U / sizeof(T);
    const uint32_t m = static_cast<uint32_t>(t.m);
    const uint32_t n = static_cast<uint32_t>(t.n);
    const uint32_t ldcPad = t.ringTileElems;
    const uint32_t rowChunks = (n + kC0 - 1U) / kC0;
    const uint64_t totalTasks = static_cast<uint64_t>(t.batchCount) * rowChunks;
    if (GetBlockIdx() >= totalTasks || rowChunks == 0U || ldcPad == 0U) {
        return;
    }
    const PrePackLayout l = MakePrePackLayout(wsGm, t, sizeof(T));
    const uint32_t slotElems = kC0 * ldcPad;
    TPipe pipe;
    TBuf<TPosition::VECIN> inBuf;
    TBuf<TPosition::VECOUT> outBuf;
    TBuf<TPosition::VECCALC> patBuf;
    UnpackCInitMask<T>(pipe, inBuf, outBuf, patBuf, slotElems, m, ldcPad);

    GlobalTensor<uint64_t> cp;
    cp.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(carray));
    const uint8_t src0RepStride = static_cast<uint8_t>((ldcPad * sizeof(T)) / 32U);
    uint32_t prevBatch = 0xFFFFFFFFU;
    GlobalTensor<T> srcGm;
    GlobalTensor<T> dstGm;
    UnpackCEventFlags(false);
    uint32_t iter = 0U;
    for (uint64_t task = GetBlockIdx(); task < totalTasks; task += GetBlockNum(), ++iter) {
        const uint32_t s = iter & 1U;
        const uint32_t batch = static_cast<uint32_t>(task / rowChunks);
        const uint32_t row0 = static_cast<uint32_t>(task % rowChunks) * kC0;
        const uint32_t cntRows = (n - row0 < kC0) ? (n - row0) : kC0;
        if (batch != prevBatch) {
            srcGm.SetGlobalBuffer(
                reinterpret_cast<__gm__ T*>(l.wsCBaseAddr + static_cast<uint64_t>(batch) * l.cMatBytes));
            BindPtr(dstGm, cp, batch);
            prevBatch = batch;
        }
        UnpackCStep<T>(
            inBuf.Get<T>()[s * slotElems], outBuf.Get<T>()[s * slotElems], patBuf, srcGm, dstGm, row0, cntRows, m,
            ldcPad, src0RepStride, static_cast<event_t>(s));
    }
    UnpackCEventFlags(true);
}

// ============================================================================
// 3. Tiny Matrix Tree-Reduction AIV Kernel (m <= 32, n <= 33, k <= 16).
// ============================================================================
template <typename T>
struct TinyAivBuffers {
    TBuf<TPosition::VECIN> aPtrBuf;
    TBuf<TPosition::VECIN> bPtrBuf;
    TBuf<TPosition::VECIN> cPtrBuf;
    TBuf<TPosition::VECIN> aInBuf;
    TBuf<TPosition::VECIN> bInBuf;
    TBuf<TPosition::VECIN> cInBuf;
    TBuf<TPosition::VECCALC> aF32Buf;
    TBuf<TPosition::VECCALC> bF32Buf;
    TBuf<TPosition::VECCALC> aTmpBuf;
    TBuf<TPosition::VECCALC> bTmpBuf;
    TBuf<TPosition::VECCALC> cOldF32Buf;
    TBuf<TPosition::VECCALC> bcastBuf;
    TBuf<TPosition::VECCALC> prodBuf;
    TBuf<TPosition::VECCALC> treeBuf;
    TBuf<TPosition::VECCALC> cResBuf;
    TBuf<TPosition::VECOUT> cOutBuf;

    __aicore__ inline void Init(TPipe& pipe)
    {
        pipe.InitBuffer(aPtrBuf, 64U * sizeof(uint64_t));
        pipe.InitBuffer(bPtrBuf, 64U * sizeof(uint64_t));
        pipe.InitBuffer(cPtrBuf, 64U * sizeof(uint64_t));
        pipe.InitBuffer(aInBuf, 32U * 32U * sizeof(T));
        pipe.InitBuffer(bInBuf, 48U * 16U * sizeof(T));
        pipe.InitBuffer(cInBuf, 32U * 40U * sizeof(T));
        pipe.InitBuffer(aF32Buf, 32U * 16U * sizeof(float));
        pipe.InitBuffer(bF32Buf, 40U * 16U * sizeof(float));
        if constexpr (sizeof(T) == 2) {
            pipe.InitBuffer(aTmpBuf, 32U * 32U * sizeof(float));
            pipe.InitBuffer(bTmpBuf, 48U * 16U * sizeof(float));
            pipe.InitBuffer(cOldF32Buf, 32U * 40U * sizeof(float));
        }
        pipe.InitBuffer(bcastBuf, 4096U * sizeof(float));
        pipe.InitBuffer(prodBuf, 4096U * sizeof(float));
        pipe.InitBuffer(treeBuf, 4096U * sizeof(float));
        pipe.InitBuffer(cResBuf, 32U * 40U * sizeof(float));
        pipe.InitBuffer(cOutBuf, 32U * 40U * sizeof(T));
    }
};

__aicore__ inline void TransposeUbToMat(
    const LocalTensor<float>& dst, const LocalTensor<float>& src, uint32_t outRows, uint32_t outCols, uint32_t dstPitch,
    uint32_t srcPitch)
{
    for (uint32_t r = 0U; r < outRows; ++r) {
        for (uint32_t c = 0U; c < outCols; ++c) {
            dst.SetValue(r * dstPitch + c, src.GetValue(c * srcPitch + r));
        }
    }
}

__aicore__ inline void TinyAivLoadInputsHalf(
    TinyAivBuffers<half>& buf, const GlobalTensor<half>& ag, const GlobalTensor<half>& bg, const GlobalTensor<half>& cg,
    const GemmBatched22Tiling& t, uint32_t pitch, uint32_t kp, uint32_t aLoadPitch, uint32_t bLoadPitch, bool betaZero)
{
    const uint32_t m = static_cast<uint32_t>(t.m);
    const uint32_t n = static_cast<uint32_t>(t.n);
    const uint32_t k = static_cast<uint32_t>(t.k);
    const bool ta = (t.transA != 0);
    const bool tb = (t.transB != 0);
    auto aF32 = buf.aF32Buf.template Get<float>();
    auto bF32 = buf.bF32Buf.template Get<float>();
    LoadMatrix2D(buf.aInBuf.template Get<half>(), ag, ta ? k : m, ta ? m : k, static_cast<uint32_t>(t.lda), aLoadPitch);
    LoadMatrix2D(buf.bInBuf.template Get<half>(), bg, tb ? n : k, tb ? k : n, static_cast<uint32_t>(t.ldb), bLoadPitch);
    if (!betaZero) {
        LoadMatrix2D(buf.cInBuf.template Get<half>(), cg, m, n, static_cast<uint32_t>(t.ldc), pitch);
    }
    SyncEv<HardEvent::MTE2_V>();
    Cast(
        ta ? buf.aTmpBuf.template Get<float>() : aF32, buf.aInBuf.template Get<half>(), RoundMode::CAST_NONE,
        ta ? (m * aLoadPitch) : (k * pitch));
    Cast(
        tb ? buf.bTmpBuf.template Get<float>() : bF32, buf.bInBuf.template Get<half>(), RoundMode::CAST_NONE,
        tb ? (k * bLoadPitch) : (n * kp));
    if (!betaZero) {
        Cast(buf.cOldF32Buf.template Get<float>(), buf.cInBuf.template Get<half>(), RoundMode::CAST_NONE, n * pitch);
    }
    if (!ta && !tb) {
        PipeBarrier<PIPE_V>();
        return;
    }
    SyncEv<HardEvent::V_S>();
    if (ta) {
        TransposeUbToMat(aF32, buf.aTmpBuf.template Get<float>(), k, m, pitch, aLoadPitch);
    }
    if (tb) {
        TransposeUbToMat(bF32, buf.bTmpBuf.template Get<float>(), n, k, kp, bLoadPitch);
    }
    SyncEv<HardEvent::S_V>();
}

__aicore__ inline void TinyAivLoadInputsFloat(
    TinyAivBuffers<float>& buf, const GlobalTensor<float>& ag, const GlobalTensor<float>& bg,
    const GlobalTensor<float>& cg, const GemmBatched22Tiling& t, uint32_t pitch, uint32_t kp, uint32_t aLoadPitch,
    uint32_t bLoadPitch, bool betaZero)
{
    const uint32_t m = static_cast<uint32_t>(t.m);
    const uint32_t n = static_cast<uint32_t>(t.n);
    const uint32_t k = static_cast<uint32_t>(t.k);
    const bool ta = (t.transA != 0);
    const bool tb = (t.transB != 0);
    auto aF32 = buf.aF32Buf.template Get<float>();
    auto bF32 = buf.bF32Buf.template Get<float>();
    LoadMatrix2D(
        ta ? buf.aInBuf.template Get<float>() : aF32, ag, ta ? k : m, ta ? m : k, static_cast<uint32_t>(t.lda),
        ta ? aLoadPitch : pitch);
    LoadMatrix2D(
        tb ? buf.bInBuf.template Get<float>() : bF32, bg, tb ? n : k, tb ? k : n, static_cast<uint32_t>(t.ldb),
        tb ? bLoadPitch : kp);
    if (!betaZero) {
        LoadMatrix2D(buf.cInBuf.template Get<float>(), cg, m, n, static_cast<uint32_t>(t.ldc), pitch);
    }
    if (!ta && !tb) {
        SyncEv<HardEvent::MTE2_V>();
        return;
    }
    SyncEv<HardEvent::MTE2_S>();
    if (ta) {
        TransposeUbToMat(aF32, buf.aInBuf.template Get<float>(), k, m, pitch, aLoadPitch);
    }
    if (tb) {
        TransposeUbToMat(bF32, buf.bInBuf.template Get<float>(), n, k, kp, bLoadPitch);
    }
    SyncEv<HardEvent::S_V>();
}

template <typename T>
__aicore__ inline void TinyAivLoadInputs(
    TinyAivBuffers<T>& buf, const GlobalTensor<T>& ag, const GlobalTensor<T>& bg, const GlobalTensor<T>& cg,
    const GemmBatched22Tiling& t, uint32_t pitch, uint32_t kp, uint32_t aLoadPitch, uint32_t bLoadPitch, bool betaZero)
{
    const bool ta = (t.transA != 0);
    const bool tb = (t.transB != 0);
    const bool padK = static_cast<uint32_t>(t.k) < kp;
    if (padK || ta) {
        Duplicate<float>(buf.aF32Buf.template Get<float>(), 0.0f, kp * pitch);
    }
    if (padK || tb) {
        Duplicate<float>(buf.bF32Buf.template Get<float>(), 0.0f, static_cast<uint32_t>(t.n) * kp);
    }
    if (padK || ta || tb) {
        SyncEv<HardEvent::V_MTE2>();
    }
    if constexpr (sizeof(T) == 2) {
        TinyAivLoadInputsHalf(buf, ag, bg, cg, t, pitch, kp, aLoadPitch, bLoadPitch, betaZero);
    } else {
        TinyAivLoadInputsFloat(buf, ag, bg, cg, t, pitch, kp, aLoadPitch, bLoadPitch, betaZero);
    }
}

__aicore__ inline LocalTensor<float> TinyAivTreeReduce(
    const LocalTensor<float>& aF32, const LocalTensor<float>& bF32, const LocalTensor<float>& bcast,
    const LocalTensor<float>& prod, const LocalTensor<float>& tree, uint32_t pitch, uint32_t kp, uint32_t plane,
    uint32_t first, uint32_t cols)
{
    const BrcbRepeatParams brcbParams{static_cast<uint16_t>(pitch / 8U), static_cast<uint16_t>(pitch)};
    const BinaryRepeatParams mulParams{1, 1, 1, static_cast<uint8_t>(plane / 8U), 0, static_cast<uint8_t>(plane / 8U)};
    const BinaryRepeatParams foldParams{
        1, 1, 1, static_cast<uint8_t>(plane / 8U), static_cast<uint8_t>(plane / 8U), static_cast<uint8_t>(plane / 8U)};
    for (uint32_t c = 0U; c < cols; ++c) {
        for (uint32_t off = 0U; off < pitch; off += 8U) {
            Brcb(bcast[c * plane + off], bF32[(first + c) * kp], static_cast<uint8_t>(kp / 8U), brcbParams);
        }
    }
    PipeBarrier<PIPE_V>();
    for (uint32_t off = 0U; off < plane; off += 64U) {
        Mul(prod[off], aF32[off], bcast[off], 64ULL, static_cast<uint8_t>(cols), mulParams);
    }
    PipeBarrier<PIPE_V>();
    LocalTensor<float> from = prod;
    LocalTensor<float> to = tree;
    for (uint32_t rem = kp / 2U; rem != 0U; rem /= 2U) {
        const uint32_t words = rem * pitch;
        for (uint32_t off = 0U; off < words; off += 64U) {
            const uint32_t cnt = (words - off < 64U) ? (words - off) : 64U;
            Add(to[off], from[off], from[words + off], static_cast<uint64_t>(cnt), static_cast<uint8_t>(cols),
                foldParams);
        }
        PipeBarrier<PIPE_V>();
        LocalTensor<float> tmp = from;
        from = to;
        to = tmp;
    }
    return from;
}

template <typename T>
__aicore__ inline void TinyAivComputePacket(
    TinyAivBuffers<T>& buf, const GlobalTensor<T>& cg, const GemmBatched22Tiling& t, uint32_t pitch, uint32_t kp,
    uint32_t plane, uint32_t first, uint32_t cols, bool betaZero)
{
    auto from = TinyAivTreeReduce(
        buf.aF32Buf.template Get<float>(), buf.bF32Buf.template Get<float>(), buf.bcastBuf.template Get<float>(),
        buf.prodBuf.template Get<float>(), buf.treeBuf.template Get<float>(), pitch, kp, plane, first, cols);
    auto cRes = buf.cResBuf.template Get<float>();
    const UnaryRepeatParams packParams{1, 1, static_cast<uint8_t>(pitch / 8U), static_cast<uint8_t>(plane / 8U)};
    if (t.alpha != 1.0f) {
        Muls(cRes, from, t.alpha, static_cast<uint64_t>(pitch), static_cast<uint8_t>(cols), packParams);
    } else {
        Adds(cRes, from, 0.0f, static_cast<uint64_t>(pitch), static_cast<uint8_t>(cols), packParams);
    }
    if (!betaZero) {
        PipeBarrier<PIPE_V>();
        if constexpr (sizeof(T) == 2) {
            Axpy(cRes, buf.cOldF32Buf.template Get<float>()[first * pitch], t.beta, cols * pitch);
        } else {
            Axpy(cRes, buf.cInBuf.template Get<float>()[first * pitch], t.beta, cols * pitch);
        }
    }
    if constexpr (sizeof(T) == 2) {
        PipeBarrier<PIPE_V>();
        Cast(buf.cOutBuf.template Get<T>(), cRes, RoundMode::CAST_ROUND, cols * pitch);
        SyncEv<HardEvent::V_MTE3>();
        StoreMatrix2D(
            cg[static_cast<uint64_t>(first) * t.ldc], buf.cOutBuf.template Get<T>(), static_cast<uint32_t>(t.m), cols,
            static_cast<uint32_t>(t.ldc), pitch);
    } else {
        SyncEv<HardEvent::V_MTE3>();
        StoreMatrix2D(
            cg[static_cast<uint64_t>(first) * t.ldc], cRes, static_cast<uint32_t>(t.m), cols,
            static_cast<uint32_t>(t.ldc), pitch);
    }
    SyncEv<HardEvent::MTE3_V>();
}

template <typename T>
__aicore__ inline void TinyAivProcessChunk(
    TinyAivBuffers<T>& buf, const GlobalTensor<uint64_t>& ap, const GlobalTensor<uint64_t>& bp,
    const GlobalTensor<uint64_t>& cp, const GemmBatched22Tiling& t, uint32_t base, uint32_t chunkCnt, uint32_t pitch,
    uint32_t kp, uint32_t plane, uint32_t colsPerPkt, uint32_t aLoadPitch, uint32_t bLoadPitch, bool betaZero)
{
    const DataCopyPadExtParams<uint64_t> padPtr{false, 0, 0, 0};
    const DataCopyExtParams ptrExt{1U, static_cast<uint32_t>(chunkCnt * sizeof(uint64_t)), 0U, 0U, 0U};
    DataCopyPad(buf.aPtrBuf.template Get<uint64_t>(), ap[base], ptrExt, padPtr);
    DataCopyPad(buf.bPtrBuf.template Get<uint64_t>(), bp[base], ptrExt, padPtr);
    DataCopyPad(buf.cPtrBuf.template Get<uint64_t>(), cp[base], ptrExt, padPtr);
    SyncEv<HardEvent::MTE2_S>();
    const uint32_t n = static_cast<uint32_t>(t.n);
    for (uint32_t bi = 0U; bi < chunkCnt; ++bi) {
        GlobalTensor<T> ag;
        GlobalTensor<T> bg;
        GlobalTensor<T> cg;
        ag.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(buf.aPtrBuf.template Get<uint64_t>().GetValue(bi)));
        bg.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(buf.bPtrBuf.template Get<uint64_t>().GetValue(bi)));
        cg.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(buf.cPtrBuf.template Get<uint64_t>().GetValue(bi)));
        TinyAivLoadInputs<T>(buf, ag, bg, cg, t, pitch, kp, aLoadPitch, bLoadPitch, betaZero);
        for (uint32_t first = 0U; first < n; first += colsPerPkt) {
            const uint32_t cols = (n - first < colsPerPkt) ? (n - first) : colsPerPkt;
            TinyAivComputePacket<T>(buf, cg, t, pitch, kp, plane, first, cols, betaZero);
        }
        SyncEv<HardEvent::V_MTE2>();
    }
}

template <typename T>
__aicore__ inline void RunTinyAivKernel(GM_ADDR aarray, GM_ADDR barray, GM_ADDR carray, const GemmBatched22Tiling& t)
{
    constexpr uint32_t kLoadAlign = 32U / sizeof(T);
    constexpr uint32_t kPtrChunk = 64U;
    const uint32_t blockNum = GetBlockNum();
    if (blockNum == 0U) {
        return;
    }
    const uint32_t m = static_cast<uint32_t>(t.m);
    const uint32_t n = static_cast<uint32_t>(t.n);
    const uint32_t k = static_cast<uint32_t>(t.k);
    const uint32_t pitch = ((m + kLoadAlign - 1U) / kLoadAlign) * kLoadAlign;
    const uint32_t kp = (sizeof(T) == 2) ? 16U : ((k <= 8U) ? 8U : 16U);
    const uint32_t plane = pitch * kp;
    const uint32_t colsPerPkt = (plane > 0U && (4096U / plane) < n) ? (4096U / plane) : n;
    if (colsPerPkt == 0U) {
        return;
    }
    const uint32_t aLoadPitch = (((t.transA != 0 ? k : m) + kLoadAlign - 1U) / kLoadAlign) * kLoadAlign;
    const uint32_t bLoadPitch = (((t.transB != 0 ? n : k) + kLoadAlign - 1U) / kLoadAlign) * kLoadAlign;

    TPipe pipe;
    TinyAivBuffers<T> buf;
    buf.Init(pipe);
    GlobalTensor<uint64_t> ap;
    GlobalTensor<uint64_t> bp;
    GlobalTensor<uint64_t> cp;
    ap.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(aarray));
    bp.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(barray));
    cp.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(carray));
    const uint32_t perCore = (t.batchCount + blockNum - 1U) / blockNum;
    const uint32_t startB = GetBlockIdx() * perCore;
    const uint32_t endB = (startB + perCore < t.batchCount) ? (startB + perCore) : t.batchCount;
    const bool betaZero = (t.flags & GB22_FLAG_BETA_ZERO) != 0U;
    for (uint32_t base = startB; base < endB; base += kPtrChunk) {
        const uint32_t cnt = (endB - base < kPtrChunk) ? (endB - base) : kPtrChunk;
        TinyAivProcessChunk<T>(
            buf, ap, bp, cp, t, base, cnt, pitch, kp, plane, colsPerPkt, aLoadPitch, bLoadPitch, betaZero);
    }
}

// ============================================================================
// 4. Split-K Merge Kernel (reduces FP32 partial tiles + alpha/beta epilogue).
// ============================================================================
template <typename OutT>
__aicore__ inline void SplitKMergeStore(
    const GlobalTensor<OutT>& cg, const LocalTensor<OutT>& outUb, const LocalTensor<float>& sumUb, uint64_t row,
    uint64_t col, uint32_t ldc, uint32_t lines, uint32_t width)
{
    constexpr uint32_t kTile = 128U;
    const uint32_t rowBytes = width * sizeof(OutT);
    const uint32_t alignedBytes = ((rowBytes + 31U) / 32U) * 32U;
    const uint32_t srcStrideBlocks = (kTile * sizeof(OutT) - alignedBytes) / 32U;
    const uint64_t gapBytes = (static_cast<uint64_t>(ldc) - width) * sizeof(OutT);
    if constexpr (sizeof(OutT) == 2) {
        Cast(outUb, sumUb, RoundMode::CAST_ROUND, lines * kTile);
        SyncEv<HardEvent::V_MTE3>();
        if (gapBytes <= 0xFFFFFFFFULL) {
            DataCopyPad(
                cg[row * static_cast<uint64_t>(ldc) + col], outUb,
                DataCopyExtParams{
                    static_cast<uint16_t>(lines), rowBytes, srcStrideBlocks, static_cast<uint32_t>(gapBytes), 0});
        } else {
            const DataCopyExtParams stRow{1U, rowBytes, 0U, 0U, 0U};
            for (uint32_t i = 0U; i < lines; ++i) {
                DataCopyPad(cg[(row + i) * static_cast<uint64_t>(ldc) + col], outUb[i * kTile], stRow);
            }
        }
    } else {
        SyncEv<HardEvent::V_MTE3>();
        if (gapBytes <= 0xFFFFFFFFULL) {
            DataCopyPad(
                cg[row * static_cast<uint64_t>(ldc) + col], sumUb,
                DataCopyExtParams{
                    static_cast<uint16_t>(lines), rowBytes, srcStrideBlocks, static_cast<uint32_t>(gapBytes), 0});
        } else {
            const DataCopyExtParams stRow{1U, rowBytes, 0U, 0U, 0U};
            for (uint32_t i = 0U; i < lines; ++i) {
                DataCopyPad(cg[(row + i) * static_cast<uint64_t>(ldc) + col], sumUb[i * kTile], stRow);
            }
        }
    }
}

template <typename OutT>
__aicore__ inline void SplitKMergeApplyBeta(
    const LocalTensor<float>& sum, const LocalTensor<OutT>& oldIn, const LocalTensor<float>& oldF32,
    const GlobalTensor<OutT>& cg, uint64_t row, uint64_t col, uint32_t ldc, uint32_t lines, uint32_t width,
    uint32_t activeCount, float beta)
{
    constexpr uint32_t kTile = 128U;
    SyncEv<HardEvent::V_MTE2>();
    const DataCopyExtParams oldRowExt{1U, static_cast<uint32_t>(width * sizeof(OutT)), 0U, 0U, 0U};
    const DataCopyPadExtParams<OutT> padOut{false, 0, 0, 0};
    for (uint32_t i = 0U; i < lines; ++i) {
        DataCopyPad(oldIn[i * kTile], cg[(row + i) * static_cast<uint64_t>(ldc) + col], oldRowExt, padOut);
    }
    SyncEv<HardEvent::MTE2_V>();
    if constexpr (sizeof(OutT) == 2) {
        Cast(oldF32, oldIn, RoundMode::CAST_NONE, activeCount);
        PipeBarrier<PIPE_V>();
        Axpy(sum, oldF32, beta, activeCount);
    } else {
        Axpy(sum, oldIn, beta, activeCount);
    }
    PipeBarrier<PIPE_V>();
}

template <typename OutT>
__aicore__ inline void SplitKMergeItem(
    const LocalTensor<float>& sum, const LocalTensor<float>& in, const LocalTensor<OutT>& oldIn,
    const LocalTensor<float>& oldF32, const LocalTensor<OutT>& out, const GlobalTensor<uint64_t>& cp,
    const GlobalTensor<float>& partial, const GemmBatched22Tiling& t, uint64_t tileIdx, uint32_t lineOff,
    uint32_t batch, uint64_t row, uint64_t col, bool betaZero)
{
    constexpr uint32_t kTile = 128U;
    constexpr uint32_t kLines = 8U;
    const uint32_t lines = (static_cast<uint64_t>(t.n) - row < kLines) ? static_cast<uint32_t>(t.n - row) : kLines;
    const uint32_t width = (static_cast<uint64_t>(t.m) - col < kTile) ? static_cast<uint32_t>(t.m - col) : kTile;
    const uint32_t activeCount = lines * kTile;
    const uint64_t baseOff = tileIdx * t.splitParts * kTile * kTile + static_cast<uint64_t>(lineOff) * kTile;
    const DataCopyExtParams activeLoad{1U, static_cast<uint32_t>(activeCount * sizeof(float)), 0U, 0U, 0U};
    const DataCopyPadExtParams<float> padF32{false, 0, 0, 0};

    DataCopyPad(sum, partial[baseOff], activeLoad, padF32);
    SyncEv<HardEvent::MTE2_V>();
    for (uint32_t part = 1U; part < t.splitParts; ++part) {
        SyncEv<HardEvent::V_MTE2>();
        DataCopyPad(in, partial[baseOff + static_cast<uint64_t>(part) * kTile * kTile], activeLoad, padF32);
        SyncEv<HardEvent::MTE2_V>();
        Add(sum, sum, in, activeCount);
        PipeBarrier<PIPE_V>();
    }
    if (t.alpha != 1.0f) {
        Muls(sum, sum, t.alpha, activeCount);
        PipeBarrier<PIPE_V>();
    }
    GlobalTensor<OutT> cg;
    BindPtr(cg, cp, batch);
    if (!betaZero) {
        SplitKMergeApplyBeta<OutT>(
            sum, oldIn, oldF32, cg, row, col, static_cast<uint32_t>(t.ldc), lines, width, activeCount, t.beta);
    }
    SplitKMergeStore<OutT>(cg, out, sum, row, col, static_cast<uint32_t>(t.ldc), lines, width);
    SyncEv<HardEvent::MTE3_MTE2>();
}

template <typename OutT>
struct SplitKMergeBufs {
    TBuf<TPosition::VECOUT> sumBuf;
    TBuf<TPosition::VECOUT> outBuf;
    TBuf<TPosition::VECIN> inBuf;
    TBuf<TPosition::VECIN> oldBuf;
    TBuf<TPosition::VECCALC> oldF32Buf;
    LocalTensor<float> oldF32;

    __aicore__ inline void Init(TPipe& pipe, uint32_t count)
    {
        pipe.InitBuffer(sumBuf, count * sizeof(float));
        pipe.InitBuffer(inBuf, count * sizeof(float));
        pipe.InitBuffer(oldBuf, count * sizeof(OutT));
        pipe.InitBuffer(outBuf, count * sizeof(OutT));
        if constexpr (sizeof(OutT) == 2) {
            pipe.InitBuffer(oldF32Buf, count * sizeof(float));
            oldF32 = oldF32Buf.Get<float>();
        }
    }
};

template <typename OutT>
__aicore__ inline void RunSplitKMergeKernel(GM_ADDR carray, GM_ADDR partialGm, const GemmBatched22Tiling& t)
{
    constexpr uint32_t kTile = 128U;
    constexpr uint32_t kLines = 8U;
    const uint64_t rows = (static_cast<uint64_t>(t.n) + kTile - 1U) / kTile;
    const uint64_t cols = (static_cast<uint64_t>(t.m) + kTile - 1U) / kTile;
    if (rows == 0ULL || cols == 0ULL) {
        return;
    }
    TPipe pipe;
    SplitKMergeBufs<OutT> buf;
    buf.Init(pipe, kLines * kTile);
    GlobalTensor<uint64_t> cp;
    GlobalTensor<float> partial;
    cp.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(carray));
    partial.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(partialGm));

    const uint64_t totalItems = rows * cols * static_cast<uint64_t>(t.batchCount) * (kTile / kLines);
    const bool betaZero = (t.flags & GB22_FLAG_BETA_ZERO) != 0U;
    for (uint64_t item = GetBlockIdx(); item < totalItems; item += GetBlockNum()) {
        const uint64_t tileIdx = item / (kTile / kLines);
        const uint32_t lineOff = static_cast<uint32_t>(item % (kTile / kLines)) * kLines;
        uint32_t batch = 0U;
        uint64_t rowIdx = 0ULL;
        uint64_t colIdx = 0ULL;
        MapTaskToTile(tileIdx, rows, cols, false, batch, rowIdx, colIdx);
        const uint64_t row = rowIdx * kTile + lineOff;
        if (row >= static_cast<uint64_t>(t.n)) {
            continue;
        }
        SplitKMergeItem<OutT>(
            buf.sumBuf.template Get<float>(), buf.inBuf.template Get<float>(), buf.oldBuf.template Get<OutT>(),
            buf.oldF32, buf.outBuf.template Get<OutT>(), cp, partial, t, tileIdx, lineOff, batch, row, colIdx * kTile,
            betaZero);
    }
}

} // namespace

extern "C" __global__ __aicore__ __vector__ void sgemm_batched22_prepack_ab_kernel(
    GM_ADDR aarray, GM_ADDR barray, GM_ADDR ws, GemmBatched22Tiling t)
{
    RunPrePackABKernel<float>(aarray, barray, ws, t);
}
extern "C" __global__ __aicore__ __vector__ void hgemm_batched22_prepack_ab_kernel(
    GM_ADDR aarray, GM_ADDR barray, GM_ADDR ws, GemmBatched22Tiling t)
{
    RunPrePackABKernel<half>(aarray, barray, ws, t);
}
extern "C" __global__ __aicore__ __vector__ void sgemm_batched22_unpack_c_kernel(
    GM_ADDR carray, GM_ADDR ws, GemmBatched22Tiling t)
{
    RunUnpackCKernel<float>(carray, ws, t);
}
extern "C" __global__ __aicore__ __vector__ void hgemm_batched22_unpack_c_kernel(
    GM_ADDR carray, GM_ADDR ws, GemmBatched22Tiling t)
{
    RunUnpackCKernel<half>(carray, ws, t);
}
extern "C" __global__ __aicore__ __vector__ void sgemm_batched22_tiny_aiv_kernel(
    GM_ADDR aarray, GM_ADDR barray, GM_ADDR carray, GemmBatched22Tiling t)
{
    RunTinyAivKernel<float>(aarray, barray, carray, t);
}
extern "C" __global__ __aicore__ __vector__ void hgemm_batched22_tiny_aiv_kernel(
    GM_ADDR aarray, GM_ADDR barray, GM_ADDR carray, GemmBatched22Tiling t)
{
    RunTinyAivKernel<half>(aarray, barray, carray, t);
}
extern "C" __global__ __aicore__ __vector__ void sgemm_batched22_splitk_merge_kernel(
    GM_ADDR carray, GM_ADDR partial, GemmBatched22Tiling t)
{
    RunSplitKMergeKernel<float>(carray, partial, t);
}
extern "C" __global__ __aicore__ __vector__ void hgemm_batched22_splitk_merge_kernel(
    GM_ADDR carray, GM_ADDR partial, GemmBatched22Tiling t)
{
    RunSplitKMergeKernel<half>(carray, partial, t);
}

void SgemmBatched22PrePackABLaunch(
    uint32_t blocks, void* stream, GM_ADDR aarray, GM_ADDR barray, GM_ADDR ws, GemmBatched22Tiling t)
{
    sgemm_batched22_prepack_ab_kernel<<<blocks, nullptr, stream>>>(aarray, barray, ws, t);
}
void HgemmBatched22PrePackABLaunch(
    uint32_t blocks, void* stream, GM_ADDR aarray, GM_ADDR barray, GM_ADDR ws, GemmBatched22Tiling t)
{
    hgemm_batched22_prepack_ab_kernel<<<blocks, nullptr, stream>>>(aarray, barray, ws, t);
}
void SgemmBatched22UnpackCLaunch(uint32_t blocks, void* stream, GM_ADDR carray, GM_ADDR ws, GemmBatched22Tiling t)
{
    sgemm_batched22_unpack_c_kernel<<<blocks, nullptr, stream>>>(carray, ws, t);
}
void HgemmBatched22UnpackCLaunch(uint32_t blocks, void* stream, GM_ADDR carray, GM_ADDR ws, GemmBatched22Tiling t)
{
    hgemm_batched22_unpack_c_kernel<<<blocks, nullptr, stream>>>(carray, ws, t);
}
void SgemmBatched22TinyAivLaunch(
    uint32_t blocks, void* stream, GM_ADDR aarray, GM_ADDR barray, GM_ADDR carray, GemmBatched22Tiling t)
{
    sgemm_batched22_tiny_aiv_kernel<<<blocks, nullptr, stream>>>(aarray, barray, carray, t);
}
void HgemmBatched22TinyAivLaunch(
    uint32_t blocks, void* stream, GM_ADDR aarray, GM_ADDR barray, GM_ADDR carray, GemmBatched22Tiling t)
{
    hgemm_batched22_tiny_aiv_kernel<<<blocks, nullptr, stream>>>(aarray, barray, carray, t);
}
void SgemmBatched22SplitKMergeLaunch(
    uint32_t blocks, void* stream, GM_ADDR carray, GM_ADDR partial, GemmBatched22Tiling t)
{
    sgemm_batched22_splitk_merge_kernel<<<blocks, nullptr, stream>>>(carray, partial, t);
}
void HgemmBatched22SplitKMergeLaunch(
    uint32_t blocks, void* stream, GM_ADDR carray, GM_ADDR partial, GemmBatched22Tiling t)
{
    hgemm_batched22_splitk_merge_kernel<<<blocks, nullptr, stream>>>(carray, partial, t);
}
