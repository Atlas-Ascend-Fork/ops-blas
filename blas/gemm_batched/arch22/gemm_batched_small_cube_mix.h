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

#include "gemm_batched_small_cube_core.h"

namespace gemm_batched22 {

template <typename T>
__aicore__ inline void SmallMixLoadC(
    const LocalTensor<T>& dst, const GlobalTensor<T>& src, uint32_t m, uint32_t n, uint32_t ldc, uint32_t nPad)
{
    const uint32_t rowBytes = m * sizeof(T);
    const uint32_t alignedBytes = ((rowBytes + 31U) / 32U) * 32U;
    const uint32_t dstStrideBlocks = (nPad * sizeof(T) - alignedBytes) / 32U;
    const uint64_t gapBytes = (static_cast<uint64_t>(ldc) - m) * sizeof(T);
    const DataCopyPadExtParams<T> pad{false, 0, 0, 0};
    if (gapBytes <= 0xFFFFFFFFULL && dstStrideBlocks <= 0xFFFFFFFFU) {
        const DataCopyExtParams ext{
            static_cast<uint16_t>(n), rowBytes, static_cast<uint32_t>(gapBytes), dstStrideBlocks, 0};
        DataCopyPad(dst, src, ext, pad);
        return;
    }
    const DataCopyExtParams ext{1, rowBytes, 0, 0, 0};
    for (uint32_t j = 0U; j < n; ++j) {
        DataCopyPad(dst[j * nPad], src[static_cast<uint64_t>(j) * ldc], ext, pad);
    }
}

template <typename T>
__aicore__ inline void SmallMixStoreC(
    const GlobalTensor<T>& dst, const LocalTensor<T>& src, uint32_t m, uint32_t n, uint32_t ldc, uint32_t nPad)
{
    const uint32_t rowBytes = m * sizeof(T);
    const uint32_t alignedBytes = ((rowBytes + 31U) / 32U) * 32U;
    const uint32_t srcStrideBlocks = (nPad * sizeof(T) - alignedBytes) / 32U;
    const uint64_t gapBytes = (static_cast<uint64_t>(ldc) - m) * sizeof(T);
    if (gapBytes <= 0xFFFFFFFFULL && srcStrideBlocks <= 0xFFFFFFFFU) {
        const DataCopyExtParams ext{
            static_cast<uint16_t>(n), rowBytes, srcStrideBlocks, static_cast<uint32_t>(gapBytes), 0};
        DataCopyPad(dst, src, ext);
        return;
    }
    const DataCopyExtParams ext{1, rowBytes, 0, 0, 0};
    for (uint32_t j = 0U; j < n; ++j) {
        DataCopyPad(dst[static_cast<uint64_t>(j) * ldc], src[j * nPad], ext);
    }
}

template <typename T>
__aicore__ inline void SmallMixApplyAlphaBeta(
    const LocalTensor<float>& prod, const LocalTensor<T>& oldIn, const LocalTensor<float>& oldF32,
    const GemmBatched22Tiling& t, uint32_t activeElems, bool betaZero)
{
    if (t.alpha != 1.0f) {
        Muls(prod, prod, t.alpha, activeElems);
        PipeBarrier<PIPE_V>();
    }
    if (betaZero) {
        return;
    }
    if constexpr (sizeof(T) == 2) {
        Cast(oldF32, oldIn, RoundMode::CAST_NONE, activeElems);
        PipeBarrier<PIPE_V>();
        Axpy(prod, oldF32, t.beta, activeElems);
    } else {
        Axpy(prod, oldIn, t.beta, activeElems);
    }
    PipeBarrier<PIPE_V>();
}

template <typename T>
__aicore__ inline void SmallMixLoadBatchC(
    const LocalTensor<T>& oldIn, const uint64_t* myCPtrs, uint32_t myCnt, uint32_t cElems, bool cDenseUnif,
    uint16_t cStrideElems, uint32_t m, uint32_t n, uint32_t ldc, uint32_t nPad)
{
    if (cDenseUnif) {
        const uint32_t matBytes = cElems * sizeof(T);
        const uint32_t gapBytes = (static_cast<uint32_t>(cStrideElems) - cElems) * sizeof(T);
        const DataCopyExtParams bulkIn{static_cast<uint16_t>(myCnt), matBytes, gapBytes, 0U, 0U};
        const DataCopyPadExtParams<T> padT{false, 0, 0, 0};
        GlobalTensor<T> cg;
        cg.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(myCPtrs[0]));
        DataCopyPad(oldIn, cg, bulkIn, padT);
        return;
    }
    for (uint32_t q = 0U; q < myCnt; ++q) {
        GlobalTensor<T> cg;
        cg.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(myCPtrs[q]));
        SmallMixLoadC(oldIn[q * cElems], cg, m, n, ldc, nPad);
    }
}

template <typename T>
__aicore__ inline void SmallMixStoreBatch(
    const LocalTensor<T>& outUb, const uint64_t* myCPtrs, uint32_t myCnt, uint32_t cElems, bool cDenseUnif,
    uint16_t cStrideElems, uint32_t m, uint32_t n, uint32_t ldc, uint32_t nPad)
{
    if (cDenseUnif) {
        const uint32_t matBytes = cElems * sizeof(T);
        const uint32_t gapBytes = (static_cast<uint32_t>(cStrideElems) - cElems) * sizeof(T);
        const DataCopyExtParams bulkOut{static_cast<uint16_t>(myCnt), matBytes, 0U, gapBytes, 0U};
        GlobalTensor<T> cg;
        cg.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(myCPtrs[0]));
        DataCopyPad(cg, outUb, bulkOut);
        return;
    }
    for (uint32_t q = 0U; q < myCnt; ++q) {
        GlobalTensor<T> cg;
        cg.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(myCPtrs[q]));
        SmallMixStoreC(cg, outUb[q * cElems], m, n, ldc, nPad);
    }
}

template <typename T, bool TA, bool TB>
__aicore__ inline void RunSmallCubeMixAicStep(
    SmallCubeBuffers<T>& buf, const SmallCubeGeom& g, const GlobalTensor<uint64_t>& ap,
    const GlobalTensor<uint64_t>& bp, const GlobalTensor<float>& ring, Nd2NzParams& ca, Nd2NzParams& cb,
    const LoadData3DParamsV2<float>& la3d, const LoadData3DParamsV2<float>& lb3d, const MmadParams& mm,
    FixpipeParamsV220& fp, const GemmBatched22Tiling& t, uint32_t aicIdx, uint32_t base, uint32_t count, uint32_t iter)
{
    uint64_t aPtrs[16];
    uint64_t bPtrs[16];
    for (uint32_t q = 0U; q < count; ++q) {
        aPtrs[q] = ap.GetValue(base + q);
        bPtrs[q] = bp.GetValue(base + q);
    }
    const uint32_t s = iter & 1U;
    auto cLoc = SmallCubeComputeSlot<T, TA, TB>(buf, g, aPtrs, bPtrs, count, s, ca, cb, la3d, lb3d, mm);
    if (iter >= 2U) {
        CrossCoreWaitFlag<2>(kFlagVecFree);
    }
    const uint64_t ringSlotBase = static_cast<uint64_t>(aicIdx * 2U + s) * t.ringTileElems;
    fp.ndNum = static_cast<uint16_t>(count);
    Fixpipe<float, float, CFG_ROW_MAJOR>(ring[ringSlotBase], cLoc, fp);
    CrossCoreSetFlag<2, PIPE_FIX>(kFlagCubeDone);
    SetFlag<HardEvent::FIX_M>(static_cast<event_t>(s));
}

template <typename T, bool TA, bool TB>
__aicore__ inline void RunSmallCubeMixAic(
    TPipe& pipe, GM_ADDR aarray, GM_ADDR barray, GM_ADDR ringGm, const GemmBatched22Tiling& t, const SmallCubeGeom& g)
{
    const uint32_t aicIdx = GetBlockIdx();
    uint32_t begin = 0U;
    uint32_t end = 0U;
    ComputeBatchRange(t.batchCount, aicIdx, GetBlockNum(), begin, end);
    if (begin >= end) {
        return;
    }
    GlobalTensor<uint64_t> ap;
    GlobalTensor<uint64_t> bp;
    GlobalTensor<float> ring;
    ap.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(aarray));
    bp.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(barray));
    ring.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(ringGm));
    for (uint32_t p = begin; p < end; p += 8U) {
        DataCachePreload(ap[p], static_cast<int16_t>(0));
        DataCachePreload(bp[p], static_cast<int16_t>(0));
    }
    InitSmallCubeSoc<T>();
    SmallCubeBuffers<T> buf;
    const bool needZero = ((t.m & 15) != 0 || (t.n & 15) != 0 || (t.k & 15) != 0);
    buf.Init(pipe, 2U, g.group * g.aElems, g.group * g.bElems, g.group * g.cElems, needZero);

    Nd2NzParams ca = MakeSmallNd2Nz(
        TB ? static_cast<uint32_t>(t.k) : static_cast<uint32_t>(t.n),
        TB ? static_cast<uint32_t>(t.n) : static_cast<uint32_t>(t.k), static_cast<uint32_t>(t.ldb),
        TB ? g.kPad : g.mPad, g.aElems);
    Nd2NzParams cb = MakeSmallNd2Nz(
        TA ? static_cast<uint32_t>(t.m) : static_cast<uint32_t>(t.k),
        TA ? static_cast<uint32_t>(t.k) : static_cast<uint32_t>(t.m), static_cast<uint32_t>(t.lda),
        TA ? g.nPad : g.kPad, g.bElems);
    const LoadData3DParamsV2<float> la3d =
        TB ? MakeSmallLoad3D(g.kPad, g.mPad, true) : MakeSmallLoad3D(g.mPad, g.kPad, false);
    const LoadData3DParamsV2<float> lb3d = MakeSmallLoad3D(g.kPad, g.nPad, true);
    const MmadParams mm = MakeMmadParams(g.mPad, g.nPad, g.kPad, true);
    FixpipeParamsV220 fp = MakeSmallCubeFixpipe<T>(
        static_cast<uint32_t>(t.m), static_cast<uint32_t>(t.n), g.mPad, g.nPad, g.cElems, false, true);

    SmallCubeInitFlags();
    uint32_t iter = 0U;
    for (uint32_t base = begin; base < end; base += g.group, ++iter) {
        const uint32_t count = (end - base < g.group) ? (end - base) : g.group;
        RunSmallCubeMixAicStep<T, TA, TB>(
            buf, g, ap, bp, ring, ca, cb, la3d, lb3d, mm, fp, t, aicIdx, base, count, iter);
    }
    SmallCubeDrainFlags();
}

template <typename T>
struct SmallMixAivBufs {
    TBuf<TPosition::VECIN> prodBuf;
    TBuf<TPosition::VECIN> oldBuf;
    TBuf<TPosition::VECCALC> oldF32Buf;
    TBuf<TPosition::VECOUT> outBuf;
    LocalTensor<float> prod;
    LocalTensor<T> oldIn;
    LocalTensor<float> oldF32;
    LocalTensor<T> outUb;

    __aicore__ inline void Init(TPipe& pipe, uint32_t maxMyElems)
    {
        pipe.InitBuffer(prodBuf, maxMyElems * sizeof(float));
        pipe.InitBuffer(oldBuf, maxMyElems * sizeof(T));
        prod = prodBuf.Get<float>();
        oldIn = oldBuf.Get<T>();
        if constexpr (sizeof(T) == 2) {
            pipe.InitBuffer(oldF32Buf, maxMyElems * sizeof(float));
            pipe.InitBuffer(outBuf, maxMyElems * sizeof(half));
            oldF32 = oldF32Buf.Get<float>();
            outUb = outBuf.Get<T>();
        }
    }
};

template <typename T>
__aicore__ inline void RunSmallCubeMixAivStep(
    const SmallMixAivBufs<T>& buf, const GlobalTensor<uint64_t>& cp, const GlobalTensor<float>& ring,
    const GemmBatched22Tiling& t, const SmallCubeGeom& g, uint32_t aicIdx, uint32_t base, uint32_t qBegin,
    uint32_t myCnt, uint32_t s, bool betaZero, bool exactDenseMat)
{
    uint64_t myCPtrs[16];
    for (uint32_t q = 0U; q < myCnt; ++q) {
        myCPtrs[q] = cp.GetValue(base + qBegin + q);
    }
    const uint32_t activeElems = myCnt * g.cElems;
    const uint64_t ringSlotBase = static_cast<uint64_t>(aicIdx * 2U + s) * t.ringTileElems;
    const DataCopyExtParams ringExt{1U, static_cast<uint32_t>(activeElems * sizeof(float)), 0U, 0U, 0U};
    DataCopyPad(
        buf.prod, ring[ringSlotBase + static_cast<uint64_t>(qBegin) * g.cElems], ringExt,
        DataCopyPadExtParams<float>{false, 0, 0, 0});

    uint16_t cStrideElems = 0U;
    const bool cDenseUnif =
        exactDenseMat && CheckUniformPtrStrideElems(myCPtrs, myCnt, sizeof(T), sizeof(T), cStrideElems);
    if (!betaZero) {
        SmallMixLoadBatchC<T>(
            buf.oldIn, myCPtrs, myCnt, g.cElems, cDenseUnif, cStrideElems, static_cast<uint32_t>(t.m),
            static_cast<uint32_t>(t.n), static_cast<uint32_t>(t.ldc), g.nPad);
    }
    SyncEv<HardEvent::MTE2_V>();
    SmallMixApplyAlphaBeta(buf.prod, buf.oldIn, buf.oldF32, t, activeElems, betaZero);
    if constexpr (sizeof(T) == 2) {
        Cast(buf.outUb, buf.prod, RoundMode::CAST_ROUND, activeElems);
        SyncEv<HardEvent::V_MTE3>();
        SmallMixStoreBatch(
            buf.outUb, myCPtrs, myCnt, g.cElems, cDenseUnif, cStrideElems, static_cast<uint32_t>(t.m),
            static_cast<uint32_t>(t.n), static_cast<uint32_t>(t.ldc), g.nPad);
    } else {
        SyncEv<HardEvent::V_MTE3>();
        SmallMixStoreBatch(
            buf.prod, myCPtrs, myCnt, g.cElems, cDenseUnif, cStrideElems, static_cast<uint32_t>(t.m),
            static_cast<uint32_t>(t.n), static_cast<uint32_t>(t.ldc), g.nPad);
    }
    SyncEv<HardEvent::MTE3_MTE2>();
}

template <typename T>
__aicore__ inline void RunSmallCubeMixAiv(
    TPipe& pipe, GM_ADDR carray, GM_ADDR ringGm, const GemmBatched22Tiling& t, const SmallCubeGeom& g)
{
    const uint32_t aicIdx = GetBlockIdx() >> 1;
    const uint32_t subIdx = GetSubBlockIdx();
    uint32_t begin = 0U;
    uint32_t end = 0U;
    ComputeBatchRange(t.batchCount, aicIdx, GetBlockNum(), begin, end);
    if (begin >= end || g.group == 0U) {
        return;
    }
    SmallMixAivBufs<T> buf;
    buf.Init(pipe, ((g.group + 1U) / 2U) * g.cElems);
    GlobalTensor<uint64_t> cp;
    GlobalTensor<float> ring;
    cp.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(carray));
    ring.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(ringGm));
    for (uint32_t p = begin; p < end; p += 8U) {
        DataCachePreload(cp[p], static_cast<int16_t>(0));
    }
    const bool betaZero = (t.flags & GB22_FLAG_BETA_ZERO) != 0U;
    const uint32_t numIters = (end - begin + g.group - 1U) / g.group;
    const bool denseLdc = (static_cast<uint32_t>(t.ldc) == static_cast<uint32_t>(t.m));
    const bool exactDenseMat =
        denseLdc && (static_cast<uint32_t>(t.m) == g.nPad) && (static_cast<uint32_t>(t.n) == g.mPad);

    uint32_t iter = 0U;
    for (uint32_t base = begin; base < end; base += g.group, ++iter) {
        const uint32_t count = (end - base < g.group) ? (end - base) : g.group;
        CrossCoreWaitFlag<2>(kFlagCubeDone);
        const uint32_t halfCnt = (count + 1U) / 2U;
        const uint32_t qBegin = (subIdx == 0U) ? 0U : halfCnt;
        const uint32_t qEnd = (subIdx == 0U) ? halfCnt : count;
        if (qEnd > qBegin) {
            RunSmallCubeMixAivStep<T>(
                buf, cp, ring, t, g, aicIdx, base, qBegin, qEnd - qBegin, iter & 1U, betaZero, exactDenseMat);
        }
        if (iter + 2U < numIters) {
            CrossCoreSetFlag<2, PIPE_MTE3>(kFlagVecFree);
        }
    }
}

template <typename T, bool TA, bool TB>
__aicore__ inline void RunSmallCubeMix(
    GM_ADDR aarray, GM_ADDR barray, GM_ADDR carray, GM_ADDR ringGm, const GemmBatched22Tiling& t)
{
    const SmallCubeGeom g = MakeSmallCubeGeom(
        static_cast<uint32_t>(t.m), static_cast<uint32_t>(t.n), static_cast<uint32_t>(t.k), sizeof(T));
    TPipe pipe;
    if ASCEND_IS_AIC {
        RunSmallCubeMixAic<T, TA, TB>(pipe, aarray, barray, ringGm, t, g);
    }
    if ASCEND_IS_AIV {
        RunSmallCubeMixAiv<T>(pipe, carray, ringGm, t, g);
    }
}

} // namespace gemm_batched22
