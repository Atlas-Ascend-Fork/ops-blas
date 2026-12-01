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

#include "gemm_batched_device_common.h"

namespace gemm_batched22 {

template <typename T, bool TA, bool TB, uint32_t H, uint32_t W, typename MmT>
__aicore__ inline void RunMixCubeIter(
    MmT& mm, const GlobalTensor<uint64_t>& ap, const GlobalTensor<uint64_t>& bp, const GlobalTensor<float>& ring,
    const GemmBatched22Tiling& t, uint32_t aicIdx, uint32_t aicNum, uint64_t iter, uint64_t rows, uint64_t cols,
    bool swizzle, uint32_t& prevBatch, GlobalTensor<T>& ag, GlobalTensor<T>& bg, uint32_t& prevM, uint32_t& prevN,
    uint32_t& prevK)
{
    const uint32_t slot = static_cast<uint32_t>(iter & 1ULL);
    if (iter >= 2ULL) {
        CrossCoreWaitFlag<2>(kFlagVecFree);
    }
    uint32_t batch = 0U;
    uint64_t rowIdx = 0ULL;
    uint64_t colIdx = 0ULL;
    MapTaskToTile(static_cast<uint64_t>(aicIdx) + iter * aicNum, rows, cols, swizzle, batch, rowIdx, colIdx);
    if (batch != prevBatch) {
        BindPtr(ag, ap, batch);
        BindPtr(bg, bp, batch);
        prevBatch = batch;
    }
    const uint64_t row = rowIdx * H;
    const uint64_t col = colIdx * W;
    const uint32_t curM = (static_cast<uint64_t>(t.n) - row < H) ? static_cast<uint32_t>(t.n - row) : H;
    const uint32_t curN = (static_cast<uint64_t>(t.m) - col < W) ? static_cast<uint32_t>(t.m - col) : W;
    const uint64_t slotBase = static_cast<uint64_t>(aicIdx * 2U + slot) * t.ringTileElems;
    RunMatmulKLoop<T, TA, TB>(mm, ag, bg, ring[slotBase], t, row, col, curM, curN, 4096LL, prevM, prevN, prevK);
    CrossCoreSetFlag<2, PIPE_FIX>(kFlagCubeDone);
}

template <typename T, bool TA, bool TB, uint32_t H, uint32_t W, const MatmulApiStaticTiling& Tiling>
__aicore__ inline void RunMixCubeProducer(
    TPipe& pipe, GM_ADDR aarray, GM_ADDR barray, GM_ADDR ringGm, const GemmBatched22Tiling& t, uint64_t rows,
    uint64_t cols, uint64_t totalTasks, bool swizzle)
{
    const uint32_t aicIdx = GetBlockIdx();
    const uint32_t aicNum = GetBlockNum();
    const uint64_t myIters = ComputeMyIters(totalTasks, aicIdx, aicNum);
    if (myIters == 0ULL) {
        return;
    }
    MatmulImpl<GmInType<T, TB>, GmInType<T, TA>, GmOutType<float>, GmOutType<float>, Tiling> mm;
    InitMatmulOrgShape<decltype(mm), T>(mm, &pipe, t, TA, TB, static_cast<int32_t>(W));
    GlobalTensor<uint64_t> ap;
    GlobalTensor<uint64_t> bp;
    GlobalTensor<float> ring;
    ap.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(aarray));
    bp.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(barray));
    ring.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(ringGm));

    uint32_t prevBatch = 0xFFFFFFFFU;
    uint32_t prevM = 0U;
    uint32_t prevN = 0U;
    uint32_t prevK = 0U;
    GlobalTensor<T> ag;
    GlobalTensor<T> bg;
    for (uint64_t iter = 0ULL; iter < myIters; ++iter) {
        RunMixCubeIter<T, TA, TB, H, W>(
            mm, ap, bp, ring, t, aicIdx, aicNum, iter, rows, cols, swizzle, prevBatch, ag, bg, prevM, prevN, prevK);
    }
    mm.End();
}

template <typename T>
__aicore__ inline void MixLoadCStrip(
    const LocalTensor<T>& oldUb, const GlobalTensor<T>& cg, uint64_t rowBase, uint64_t col, uint32_t ldc, uint32_t w,
    uint32_t lines, uint32_t rowBytes, uint32_t srcStrideBlocks, uint64_t gapBytes)
{
    const DataCopyPadExtParams<T> pad{false, 0, 0, 0};
    if (gapBytes <= 0xFFFFFFFFULL && srcStrideBlocks == 0U) {
        const DataCopyExtParams cExt{static_cast<uint16_t>(lines), rowBytes, static_cast<uint32_t>(gapBytes), 0, 0};
        DataCopyPad(oldUb, cg[rowBase * static_cast<uint64_t>(ldc) + col], cExt, pad);
        return;
    }
    const DataCopyExtParams cRow{1, rowBytes, 0, 0, 0};
    for (uint32_t i = 0U; i < lines; ++i) {
        DataCopyPad(oldUb[i * w], cg[(rowBase + i) * static_cast<uint64_t>(ldc) + col], cRow, pad);
    }
}

template <typename T>
__aicore__ inline void MixStoreCStrip(
    const GlobalTensor<T>& cg, const LocalTensor<T>& outUb, uint64_t rowBase, uint64_t col, uint32_t ldc, uint32_t w,
    uint32_t lines, uint32_t rowBytes, uint32_t srcStrideBlocks, uint64_t gapBytes)
{
    if (gapBytes <= 0xFFFFFFFFULL) {
        const DataCopyExtParams storeExt{
            static_cast<uint16_t>(lines), rowBytes, srcStrideBlocks, static_cast<uint32_t>(gapBytes), 0};
        DataCopyPad(cg[rowBase * static_cast<uint64_t>(ldc) + col], outUb, storeExt);
        return;
    }
    const DataCopyExtParams storeRow{1, rowBytes, 0, 0, 0};
    for (uint32_t i = 0U; i < lines; ++i) {
        DataCopyPad(cg[(rowBase + i) * static_cast<uint64_t>(ldc) + col], outUb[i * w], storeRow);
    }
}

template <typename T>
__aicore__ inline void MixComputeStrip(
    const LocalTensor<float>& prod, const LocalTensor<T>& oldUb, const LocalTensor<float>& oldF32,
    const LocalTensor<T>& outUb, const GemmBatched22Tiling& t, uint32_t activeCount, bool betaZero)
{
    if constexpr (sizeof(T) == 4) {
        if (t.alpha != 1.0f) {
            Muls(outUb, prod, t.alpha, activeCount);
        } else {
            Adds(outUb, prod, 0.0f, activeCount);
        }
        if (!betaZero) {
            PipeBarrier<PIPE_V>();
            Axpy(outUb, oldUb, t.beta, activeCount);
        }
        return;
    }
    if (t.alpha != 1.0f) {
        Muls(prod, prod, t.alpha, activeCount);
        PipeBarrier<PIPE_V>();
    }
    if (!betaZero) {
        Cast(oldF32, oldUb, RoundMode::CAST_NONE, activeCount);
        PipeBarrier<PIPE_V>();
        Axpy(prod, oldF32, t.beta, activeCount);
        PipeBarrier<PIPE_V>();
    }
    Cast(outUb, prod, RoundMode::CAST_ROUND, activeCount);
}

template <typename T, uint32_t W, uint32_t Strip>
__aicore__ inline void MixProcessTileStrips(
    const LocalTensor<float>& prod, const LocalTensor<T>& oldUb, const LocalTensor<float>& oldF32,
    const LocalTensor<T>& outUb, const GlobalTensor<float>& ring, const GlobalTensor<T>& cg,
    const GemmBatched22Tiling& t, uint64_t slotBase, uint64_t row, uint64_t col, uint32_t rBegin, uint32_t rEnd,
    uint32_t curN, bool betaZero)
{
    const uint32_t rowBytes = curN * sizeof(T);
    const uint32_t alignedBytes = ((rowBytes + 31U) / 32U) * 32U;
    const uint32_t srcStrideBlocks = (W * sizeof(T) - alignedBytes) / 32U;
    const uint64_t gapBytes = (static_cast<uint64_t>(t.ldc) - curN) * sizeof(T);
    const DataCopyPadExtParams<float> padF32{false, 0, 0, 0};

    for (uint32_t r = rBegin; r < rEnd; r += Strip) {
        const uint32_t lines = (rEnd - r < Strip) ? (rEnd - r) : Strip;
        const uint32_t activeCount = lines * W;
        const DataCopyExtParams ringExt{1, static_cast<uint32_t>(activeCount * sizeof(float)), 0, 0, 0};
        DataCopyPad(prod, ring[slotBase + static_cast<uint64_t>(r) * W], ringExt, padF32);
        if (!betaZero) {
            MixLoadCStrip(
                oldUb, cg, row + r, col, static_cast<uint32_t>(t.ldc), W, lines, rowBytes, srcStrideBlocks, gapBytes);
        }
        SyncEv<HardEvent::MTE2_V>();
        MixComputeStrip<T>(prod, oldUb, oldF32, outUb, t, activeCount, betaZero);
        SyncEv<HardEvent::V_MTE3>();
        MixStoreCStrip(
            cg, outUb, row + r, col, static_cast<uint32_t>(t.ldc), W, lines, rowBytes, srcStrideBlocks, gapBytes);
        SyncEv<HardEvent::MTE3_MTE2>();
    }
}

template <typename T>
struct MixAivBuffers {
    TBuf<TPosition::VECIN> prodBuf;
    TBuf<TPosition::VECIN> oldBuf;
    TBuf<TPosition::VECCALC> oldF32Buf;
    TBuf<TPosition::VECOUT> outBuf;
    LocalTensor<float> prod;
    LocalTensor<T> oldUb;
    LocalTensor<T> outUb;
    LocalTensor<float> oldF32;

    __aicore__ inline void Init(TPipe& pipe, uint32_t stripElems)
    {
        pipe.InitBuffer(prodBuf, stripElems * sizeof(float));
        pipe.InitBuffer(oldBuf, stripElems * sizeof(T));
        pipe.InitBuffer(outBuf, stripElems * sizeof(T));
        prod = prodBuf.Get<float>();
        oldUb = oldBuf.Get<T>();
        outUb = outBuf.Get<T>();
        if constexpr (sizeof(T) == 2) {
            pipe.InitBuffer(oldF32Buf, stripElems * sizeof(float));
            oldF32 = oldF32Buf.Get<float>();
        }
    }
};

template <typename T, uint32_t H, uint32_t W, uint32_t Strip>
__aicore__ inline void RunMixAivConsumer(
    TPipe& pipe, GM_ADDR carray, GM_ADDR ringGm, const GemmBatched22Tiling& t, uint64_t rows, uint64_t cols,
    uint64_t totalTasks, bool swizzle)
{
    const uint32_t aicIdx = GetBlockIdx() >> 1;
    const uint32_t subIdx = GetSubBlockIdx();
    const uint32_t aicNum = GetBlockNum();
    const uint64_t myIters = ComputeMyIters(totalTasks, aicIdx, aicNum);
    if (myIters == 0ULL) {
        return;
    }
    MixAivBuffers<T> buf;
    buf.Init(pipe, Strip * W);
    GlobalTensor<uint64_t> cp;
    GlobalTensor<float> ring;
    GlobalTensor<T> cg;
    cp.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(carray));
    ring.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(ringGm));

    const bool betaZero = (t.flags & GB22_FLAG_BETA_ZERO) != 0U;
    uint32_t prevBatch = 0xFFFFFFFFU;
    for (uint64_t iter = 0ULL; iter < myIters; ++iter) {
        const uint32_t slot = static_cast<uint32_t>(iter & 1ULL);
        CrossCoreWaitFlag<2>(kFlagCubeDone);
        uint32_t batch = 0U;
        uint64_t rowIdx = 0ULL;
        uint64_t colIdx = 0ULL;
        MapTaskToTile(static_cast<uint64_t>(aicIdx) + iter * aicNum, rows, cols, swizzle, batch, rowIdx, colIdx);
        if (batch != prevBatch) {
            BindPtr(cg, cp, batch);
            prevBatch = batch;
        }
        const uint64_t row = rowIdx * H;
        const uint64_t col = colIdx * W;
        const uint32_t curM = (static_cast<uint64_t>(t.n) - row < H) ? static_cast<uint32_t>(t.n - row) : H;
        const uint32_t curN = (static_cast<uint64_t>(t.m) - col < W) ? static_cast<uint32_t>(t.m - col) : W;
        const uint32_t halfM = (curM + 1U) / 2U;
        const uint64_t slotBase = static_cast<uint64_t>(aicIdx * 2U + slot) * t.ringTileElems;
        MixProcessTileStrips<T, W, Strip>(
            buf.prod, buf.oldUb, buf.oldF32, buf.outUb, ring, cg, t, slotBase, row, col, (subIdx == 0U) ? 0U : halfM,
            (subIdx == 0U) ? halfM : curM, curN, betaZero);
        if (iter + 2ULL < myIters) {
            CrossCoreSetFlag<2, PIPE_MTE3>(kFlagVecFree);
        }
    }
}

template <typename T, bool TA, bool TB, uint32_t H, uint32_t W, uint32_t Strip, const MatmulApiStaticTiling& Tiling>
__aicore__ inline void RunMatmulMixCore(
    GM_ADDR aarray, GM_ADDR barray, GM_ADDR carray, GM_ADDR ringGm, const GemmBatched22Tiling& t)
{
    const uint64_t rows = (static_cast<uint64_t>(t.n) + H - 1U) / H;
    const uint64_t cols = (static_cast<uint64_t>(t.m) + W - 1U) / W;
    const uint64_t totalTasks = rows * cols * static_cast<uint64_t>(t.batchCount);
    const bool swizzle = (t.flags & GB22_FLAG_SWIZZLE) != 0U;
    TPipe pipe;
    if ASCEND_IS_AIC {
        RunMixCubeProducer<T, TA, TB, H, W, Tiling>(pipe, aarray, barray, ringGm, t, rows, cols, totalTasks, swizzle);
    }
    if ASCEND_IS_AIV {
        RunMixAivConsumer<T, H, W, Strip>(pipe, carray, ringGm, t, rows, cols, totalTasks, swizzle);
    }
}

template <typename T, bool TA, bool TB, typename MmT>
__aicore__ inline void ShortKUnpackCubeIter(
    MmT& mm, const GlobalTensor<uint64_t>& ap, const GlobalTensor<uint64_t>& bp, const GlobalTensor<T>& ring,
    const GemmBatched22Tiling& t, uint32_t aicIdx, uint32_t aicNum, uint64_t iter, uint64_t rows, uint64_t slotElems,
    uint32_t& prevBatch, GlobalTensor<T>& ag, GlobalTensor<T>& bg, uint32_t& prevM, uint32_t& prevN)
{
    constexpr uint32_t H = 64U;
    if (rows == 0ULL) {
        return;
    }
    const uint32_t m = static_cast<uint32_t>(t.m);
    const uint32_t n = static_cast<uint32_t>(t.n);
    const uint32_t slot = static_cast<uint32_t>(iter & 1ULL);
    if (iter >= 2ULL) {
        CrossCoreWaitFlag<2>(kFlagVecFree);
    }
    const uint64_t task = static_cast<uint64_t>(aicIdx) + iter * aicNum;
    const uint32_t batch = static_cast<uint32_t>(task / rows);
    const uint64_t row = (task % rows) * H;
    if (batch != prevBatch) {
        BindPtr(ag, ap, batch);
        BindPtr(bg, bp, batch);
        prevBatch = batch;
    }
    const uint32_t curM = (static_cast<uint64_t>(n) - row < H) ? static_cast<uint32_t>(n - row) : H;
    const uint64_t slotBase = static_cast<uint64_t>(aicIdx * 2U + slot) * slotElems;
    for (uint32_t col = 0U; col < m; col += 1024U) {
        const uint32_t curN = (m - col < 1024U) ? (m - col) : 1024U;
        if (curM != prevM || curN != prevN) {
            mm.SetSingleShape(curM, curN, static_cast<uint32_t>(t.k));
            prevM = curM;
            prevN = curN;
        }
        mm.SetTensorA(bg[TB ? row : row * static_cast<uint64_t>(t.ldb)], TB);
        mm.SetTensorB(ag[TA ? static_cast<uint64_t>(col) * t.lda : col], TA);
        mm.IterateAll(ring[slotBase + col], false);
    }
    CrossCoreSetFlag<2, PIPE_FIX>(kFlagCubeDone);
}

template <typename T, bool TA, bool TB, const MatmulApiStaticTiling& Tiling>
__aicore__ inline void RunShortKUnpackCube(
    TPipe& pipe, GM_ADDR aarray, GM_ADDR barray, GM_ADDR ringGm, const GemmBatched22Tiling& t, uint64_t rows,
    uint64_t totalTasks, uint32_t ldcPad, uint64_t slotElems)
{
    const uint32_t aicIdx = GetBlockIdx();
    const uint32_t aicNum = GetBlockNum();
    const uint64_t myIters = ComputeMyIters(totalTasks, aicIdx, aicNum);
    if (myIters == 0ULL || rows == 0ULL) {
        return;
    }
    MatmulImpl<GmInType<T, TB>, GmInType<T, TA>, GmOutType<T>, GmOutType<T>, Tiling> mm;
    InitMatmulOrgShape<decltype(mm), T>(mm, &pipe, t, TA, TB, static_cast<int32_t>(ldcPad));
    GlobalTensor<uint64_t> ap;
    GlobalTensor<uint64_t> bp;
    GlobalTensor<T> ring;
    GlobalTensor<T> ag;
    GlobalTensor<T> bg;
    ap.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(aarray));
    bp.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(barray));
    ring.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(ringGm));

    uint32_t prevBatch = 0xFFFFFFFFU;
    uint32_t prevM = 0U;
    uint32_t prevN = 0U;
    for (uint64_t iter = 0ULL; iter < myIters; ++iter) {
        ShortKUnpackCubeIter<T, TA, TB>(
            mm, ap, bp, ring, t, aicIdx, aicNum, iter, rows, slotElems, prevBatch, ag, bg, prevM, prevN);
    }
    mm.End();
}

template <typename T>
__aicore__ inline bool ShortKPrepareAivIter(
    const GlobalTensor<uint64_t>& cp, uint32_t aicIdx, uint32_t subIdx, uint32_t aicNum, uint64_t iter, uint64_t rows,
    uint32_t n, uint64_t slotElems, uint32_t& prevBatch, GlobalTensor<T>& cg, uint64_t& row, uint64_t& slotBase,
    uint32_t& subStart, uint32_t& subEnd)
{
    constexpr uint32_t H = 64U;
    CrossCoreWaitFlag<2>(kFlagCubeDone);
    if (rows == 0ULL) {
        return false;
    }
    const uint64_t task = static_cast<uint64_t>(aicIdx) + iter * aicNum;
    const uint32_t batch = static_cast<uint32_t>(task / rows);
    row = (task % rows) * H;
    const uint32_t curM = (static_cast<uint64_t>(n) - row < H) ? static_cast<uint32_t>(n - row) : H;
    subStart = subIdx * 32U;
    subEnd = (curM > subStart) ? ((curM < subStart + 32U) ? curM : (subStart + 32U)) : subStart;
    if (subStart >= subEnd) {
        return false;
    }
    if (batch != prevBatch) {
        BindPtr(cg, cp, batch);
        prevBatch = batch;
    }
    slotBase = static_cast<uint64_t>(aicIdx * 2U + static_cast<uint32_t>(iter & 1ULL)) * slotElems;
    return true;
}

template <typename T>
__aicore__ inline void RunShortKUnpackAivWide(
    TPipe& pipe, const GlobalTensor<uint64_t>& cp, const GlobalTensor<T>& ring, const GemmBatched22Tiling& t,
    uint32_t aicIdx, uint32_t subIdx, uint32_t aicNum, uint64_t rows, uint64_t myIters, uint32_t ldcPad,
    uint64_t slotElems)
{
    const uint32_t m = static_cast<uint32_t>(t.m);
    const uint32_t n = static_cast<uint32_t>(t.n);
    const uint32_t denom = (ldcPad * sizeof(T) > 0U) ? (ldcPad * sizeof(T)) : 32U;
    const uint32_t kWideRows = (65536U / denom > 0U) ? (65536U / denom) : 1U;
    const uint32_t subRows = (kWideRows > 16U) ? 16U : kWideRows;
    TBuf<TPosition::VECCALC> inBuf;
    pipe.InitBuffer(inBuf, subRows * ldcPad * sizeof(T));
    auto inUb = inBuf.Get<T>();
    const uint32_t rowBytes = m * sizeof(T);
    const uint32_t srcStrideBlks = (ldcPad * sizeof(T) - ((rowBytes + 31U) / 32U) * 32U) / 32U;

    uint32_t prevBatch = 0xFFFFFFFFU;
    GlobalTensor<T> cg;
    for (uint64_t iter = 0ULL; iter < myIters; ++iter) {
        uint64_t row = 0ULL;
        uint64_t slotBase = 0ULL;
        uint32_t subStart = 0U;
        uint32_t subEnd = 0U;
        if (ShortKPrepareAivIter(
                cp, aicIdx, subIdx, aicNum, iter, rows, n, slotElems, prevBatch, cg, row, slotBase, subStart, subEnd)) {
            for (uint32_t rOff = subStart; rOff < subEnd; rOff += subRows) {
                const uint32_t cnt = (subEnd - rOff < subRows) ? (subEnd - rOff) : subRows;
                DataCopy(inUb, ring[slotBase + static_cast<uint64_t>(rOff) * ldcPad], cnt * ldcPad);
                SyncEv<HardEvent::MTE2_MTE3>();
                DataCopyPad(
                    cg[(row + rOff) * static_cast<uint64_t>(m)], inUb,
                    DataCopyExtParams{static_cast<uint16_t>(cnt), rowBytes, srcStrideBlks, 0U, 0U});
                SyncEv<HardEvent::MTE3_MTE2>();
            }
        }
        if (iter + 2ULL < myIters) {
            CrossCoreSetFlag<2, PIPE_MTE3>(kFlagVecFree);
        }
    }
}

template <typename T, typename MaskT>
__aicore__ inline void ShortKUnpackGatherSubRange(
    const LocalTensor<T>& inUb, const LocalTensor<T>& outUb, const LocalTensor<MaskT>& pat, const GlobalTensor<T>& ring,
    const GlobalTensor<T>& cg, uint64_t slotBase, uint64_t row, uint32_t m, uint32_t ldcPad, uint8_t src0RepStride,
    uint32_t subStart, uint32_t subEnd)
{
    constexpr uint32_t kSubRows = 16U;
    constexpr uint32_t kC0 = 32U / sizeof(T);
    for (uint32_t rOff = subStart; rOff < subEnd; rOff += kSubRows) {
        const uint32_t cnt = (subEnd - rOff < kSubRows) ? (subEnd - rOff) : kSubRows;
        DataCopy(inUb, ring[slotBase + static_cast<uint64_t>(rOff) * ldcPad], cnt * ldcPad);
        SyncEv<HardEvent::MTE2_V>();
        uint64_t rsvdCnt = 0ULL;
        const GatherMaskParams gmp{1U, static_cast<uint16_t>(cnt), src0RepStride, 0U};
        GatherMask(outUb, inUb, pat, true, ldcPad, gmp, rsvdCnt);
        SyncEv<HardEvent::V_MTE3>();
        const uint64_t dstOff = (row + rOff) * static_cast<uint64_t>(m);
        if ((cnt % kC0) == 0U) {
            DataCopy(cg[dstOff], outUb, cnt * m);
        } else {
            DataCopyPad(
                cg[dstOff], outUb, DataCopyExtParams{1U, static_cast<uint32_t>(cnt * m * sizeof(T)), 0U, 0U, 0U});
        }
        SyncEv<HardEvent::MTE3_MTE2>();
    }
}

template <typename T, typename MaskT>
__aicore__ inline void RunShortKUnpackAivGather(
    TPipe& pipe, const GlobalTensor<uint64_t>& cp, const GlobalTensor<T>& ring, const GemmBatched22Tiling& t,
    uint32_t aicIdx, uint32_t subIdx, uint32_t aicNum, uint64_t rows, uint64_t myIters, uint32_t ldcPad,
    uint64_t slotElems)
{
    constexpr uint32_t kSubRows = 16U;
    const uint32_t m = static_cast<uint32_t>(t.m);
    const uint32_t n = static_cast<uint32_t>(t.n);
    TBuf<TPosition::VECIN> inBuf;
    TBuf<TPosition::VECOUT> outBuf;
    TBuf<TPosition::VECCALC> patBuf;
    pipe.InitBuffer(inBuf, kSubRows * ldcPad * sizeof(T));
    pipe.InitBuffer(outBuf, kSubRows * ldcPad * sizeof(T));
    pipe.InitBuffer(patBuf, ((ldcPad / 8U) + 31U) / 32U * 32U);
    auto inUb = inBuf.Get<T>();
    auto outUb = outBuf.Get<T>();
    auto pat = patBuf.Get<MaskT>();
    BuildRowBitmask<MaskT>(pat, m, ldcPad / (sizeof(MaskT) * 8U));
    SyncEv<HardEvent::S_V>();

    const uint8_t src0RepStride = static_cast<uint8_t>((ldcPad * sizeof(T)) / 32U);
    uint32_t prevBatch = 0xFFFFFFFFU;
    GlobalTensor<T> cg;
    for (uint64_t iter = 0ULL; iter < myIters; ++iter) {
        uint64_t row = 0ULL;
        uint64_t slotBase = 0ULL;
        uint32_t subStart = 0U;
        uint32_t subEnd = 0U;
        if (ShortKPrepareAivIter(
                cp, aicIdx, subIdx, aicNum, iter, rows, n, slotElems, prevBatch, cg, row, slotBase, subStart, subEnd)) {
            ShortKUnpackGatherSubRange<T, MaskT>(
                inUb, outUb, pat, ring, cg, slotBase, row, m, ldcPad, src0RepStride, subStart, subEnd);
        }
        if (iter + 2ULL < myIters) {
            CrossCoreSetFlag<2, PIPE_MTE3>(kFlagVecFree);
        }
    }
}

template <typename T, bool TA, bool TB, const MatmulApiStaticTiling& Tiling>
__aicore__ inline void RunShortKUnpackMixCore(
    GM_ADDR aarray, GM_ADDR barray, GM_ADDR carray, GM_ADDR ringGm, const GemmBatched22Tiling& t)
{
    constexpr uint32_t H = 64U;
    const uint32_t ldcPad = t.ringTileElems;
    const uint64_t rows = (static_cast<uint64_t>(t.n) + H - 1U) / H;
    const uint64_t totalTasks = rows * static_cast<uint64_t>(t.batchCount);
    const uint64_t slotElems = static_cast<uint64_t>(H) * ldcPad;
    TPipe pipe;
    if ASCEND_IS_AIC {
        RunShortKUnpackCube<T, TA, TB, Tiling>(pipe, aarray, barray, ringGm, t, rows, totalTasks, ldcPad, slotElems);
    }
    if ASCEND_IS_AIV {
        const uint32_t aicIdx = GetBlockIdx() >> 1;
        const uint32_t subIdx = GetSubBlockIdx();
        const uint32_t aicNum = GetBlockNum();
        const uint64_t myIters = ComputeMyIters(totalTasks, aicIdx, aicNum);
        if (myIters == 0ULL || rows == 0ULL) {
            return;
        }
        GlobalTensor<uint64_t> cp;
        GlobalTensor<T> ring;
        cp.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(carray));
        ring.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(ringGm));
        if constexpr (sizeof(T) == 2) {
            if (ldcPad > 1024U) {
                RunShortKUnpackAivWide<half>(
                    pipe, cp, ring, t, aicIdx, subIdx, aicNum, rows, myIters, ldcPad, slotElems);
                return;
            }
            RunShortKUnpackAivGather<half, uint16_t>(
                pipe, cp, ring, t, aicIdx, subIdx, aicNum, rows, myIters, ldcPad, slotElems);
        } else {
            RunShortKUnpackAivGather<float, uint32_t>(
                pipe, cp, ring, t, aicIdx, subIdx, aicNum, rows, myIters, ldcPad, slotElems);
        }
    }
}

} // namespace gemm_batched22
