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

__aicore__ inline LoadData3DParamsV2<float> MakeSmallLoad3D(uint32_t rows, uint32_t cols, bool transpose)
{
    LoadData3DParamsV2<float> p{};
    p.l1H = 1U;
    p.l1W = static_cast<uint16_t>(rows);
    p.channelSize = static_cast<uint16_t>(cols);
    p.kExtension = static_cast<uint16_t>(cols);
    p.mExtension = static_cast<uint16_t>(rows);
    p.strideW = 1U;
    p.strideH = 1U;
    p.filterW = 1U;
    p.filterH = 1U;
    p.dilationFilterW = 1U;
    p.dilationFilterH = 1U;
    p.filterSizeW = false;
    p.filterSizeH = false;
    p.enTranspose = transpose;
    p.fMatrixCtrl = false;
    return p;
}

template <typename T, bool TB>
__aicore__ inline void LoadSmallL0A(
    const LocalTensor<T>& a2, const LocalTensor<T>& a1, uint32_t mPad, uint32_t kPad,
    const LoadData3DParamsV2<float>& f32Params)
{
    if constexpr (sizeof(T) == 4) {
        LoadData(a2, a1, f32Params);
    } else {
        const uint32_t mBlks = mPad >> 4;
        const uint32_t kBlks = kPad >> 4;
        if constexpr (TB) {
            const LoadData2dParams lp(0U, static_cast<uint8_t>(mBlks * kBlks), 1U, 0U, 0U, true, 0U);
            LoadData(a2, a1, lp);
        } else {
            const LoadData2dParams lp(0U, static_cast<uint8_t>(kBlks), static_cast<uint16_t>(mBlks), 0U, 0U, false, 0U);
            for (uint32_t mb = 0U; mb < mBlks; ++mb) {
                LoadData(a2[mb * 16U * kPad], a1[mb * 256U], lp);
            }
        }
    }
}

template <typename T, bool TA>
__aicore__ inline void LoadSmallL0B(
    const LocalTensor<T>& b2, const LocalTensor<T>& b1, uint32_t kPad, uint32_t nPad,
    const LoadData3DParamsV2<float>& f32Params)
{
    constexpr uint32_t kC0 = 32U / sizeof(T);
    const uint32_t kBlks = kPad / kC0;
    const uint32_t nBlks = nPad >> 4;
    if constexpr (TA) {
        const LoadData2dParams lp(0U, static_cast<uint8_t>(kBlks * nBlks), 1U, 0U, 0U, false, 0U);
        LoadData(b2, b1, lp);
    } else if constexpr (sizeof(T) == 4) {
        LoadData(b2, b1, f32Params);
    } else {
        const LoadData2dParams lp(0U, static_cast<uint8_t>(nBlks), static_cast<uint16_t>(kBlks), 0U, 0U, true, 0U);
        for (uint32_t kb = 0U; kb < kBlks; ++kb) {
            LoadData(b2[kb * 16U * nPad], b1[kb * 256U], lp);
        }
    }
}

template <typename T>
__aicore__ inline bool TryLinearCopyBatchToL1(
    const LocalTensor<T>& l1Dst, const uint64_t* ptrs, uint32_t count, bool unif, uint16_t strideElems,
    const Nd2NzParams& nzParams, uint32_t matPadElems)
{
    constexpr uint32_t kC0 = 32U / sizeof(T);
    const uint32_t nVal = nzParams.nValue;
    if (!unif || nzParams.dValue != kC0 || nzParams.srcDValue != kC0) {
        return false;
    }
    const uint32_t matElems = nVal * kC0;
    if (count > 1U && (strideElems < matElems || (strideElems % kC0) != 0U)) {
        return false;
    }
    const uint32_t srcGap = (count > 1U) ? ((static_cast<uint32_t>(strideElems) - matElems) / kC0) : 0U;
    const uint32_t dstGap = (matPadElems - matElems) / kC0;
    if (srcGap > 65535U || dstGap > 65535U || (ptrs[0] % 32ULL) != 0ULL) {
        return false;
    }
    GlobalTensor<T> gm;
    gm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(ptrs[0]));
    if (srcGap == 0U && dstGap == 0U) {
        DataCopy(l1Dst, gm, count * matElems);
    } else {
        const DataCopyParams dp(
            static_cast<uint16_t>(count), static_cast<uint16_t>(nVal), static_cast<uint16_t>(srcGap),
            static_cast<uint16_t>(dstGap));
        DataCopy(l1Dst, gm, dp);
    }
    return true;
}

template <typename T>
__aicore__ inline void CopyBatchToL1(
    const LocalTensor<T>& l1Dst, const uint64_t* ptrs, uint32_t count, bool unif, uint16_t strideElems,
    Nd2NzParams& nzParams, uint32_t matPadElems)
{
    if (TryLinearCopyBatchToL1(l1Dst, ptrs, count, unif, strideElems, nzParams, matPadElems)) {
        return;
    }
    if (unif) {
        nzParams.ndNum = static_cast<uint16_t>(count);
        nzParams.srcNdMatrixStride = strideElems;
        GlobalTensor<T> gm;
        gm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(ptrs[0]));
        DataCopy(l1Dst, gm, nzParams);
        return;
    }
    nzParams.ndNum = 1U;
    nzParams.srcNdMatrixStride = 0U;
    for (uint32_t q = 0U; q < count; ++q) {
        GlobalTensor<T> gm;
        gm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(ptrs[q]));
        DataCopy(l1Dst[q * matPadElems], gm, nzParams);
    }
}

__aicore__ inline void SmallCubeInitFlags()
{
    SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
    SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
    SetFlag<HardEvent::M_MTE1>(EVENT_ID0);
    SetFlag<HardEvent::M_MTE1>(EVENT_ID1);
    SetFlag<HardEvent::FIX_M>(EVENT_ID0);
    SetFlag<HardEvent::FIX_M>(EVENT_ID1);
}

__aicore__ inline void SmallCubeDrainFlags()
{
    WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
    WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
    WaitFlag<HardEvent::M_MTE1>(EVENT_ID1);
    WaitFlag<HardEvent::FIX_M>(EVENT_ID0);
    WaitFlag<HardEvent::FIX_M>(EVENT_ID1);
    PipeBarrier<PIPE_ALL>();
}

template <typename T>
__aicore__ inline void InitSmallCubeSoc()
{
    InitSocState();
    if constexpr (sizeof(T) == 4) {
        SetHF32Mode(HF32Mode::DISABLE);
    }
}

__aicore__ inline MmadParams MakeMmadParams(uint32_t mPad, uint32_t nPad, uint32_t kPad, bool initVal)
{
    MmadParams mm{};
    mm.m = static_cast<uint16_t>(mPad);
    mm.n = static_cast<uint16_t>(nPad);
    mm.k = static_cast<uint16_t>(kPad);
    mm.cmatrixInitVal = initVal;
    return mm;
}

__aicore__ inline Nd2NzParams MakeSmallNd2Nz(
    uint32_t nVal, uint32_t dVal, uint32_t srcDVal, uint32_t c0Stride, uint32_t matStride)
{
    Nd2NzParams p{};
    p.ndNum = 1U;
    p.nValue = static_cast<uint16_t>(nVal);
    p.dValue = static_cast<uint16_t>(dVal);
    p.srcDValue = static_cast<uint16_t>(srcDVal);
    p.dstNzC0Stride = static_cast<uint16_t>(c0Stride);
    p.dstNzNStride = 1U;
    p.dstNzMatrixStride = static_cast<uint16_t>(matStride);
    return p;
}

template <typename T, bool TA, bool TB>
__aicore__ inline void RunSmallCubeL0AndMmad(
    const LocalTensor<T>& a1, const LocalTensor<T>& b1, const LocalTensor<T>& a2, const LocalTensor<T>& b2,
    const LocalTensor<float>& cLoc, uint32_t count, uint32_t mPad, uint32_t nPad, uint32_t kPad, uint32_t aElems,
    uint32_t bElems, uint32_t cElems, const LoadData3DParamsV2<float>& la3d, const LoadData3DParamsV2<float>& lb3d,
    const MmadParams& mm, event_t ev)
{
    WaitFlag<HardEvent::MTE2_MTE1>(ev);
    WaitFlag<HardEvent::M_MTE1>(ev);
    for (uint32_t q = 0U; q < count; ++q) {
        LoadSmallL0A<T, TB>(a2[q * aElems], a1[q * aElems], mPad, kPad, la3d);
        LoadSmallL0B<T, TA>(b2[q * bElems], b1[q * bElems], kPad, nPad, lb3d);
    }
    SetFlag<HardEvent::MTE1_MTE2>(ev);
    SetFlag<HardEvent::MTE1_M>(ev);

    WaitFlag<HardEvent::MTE1_M>(ev);
    WaitFlag<HardEvent::FIX_M>(ev);
    for (uint32_t q = 0U; q < count; ++q) {
        Mmad(cLoc[q * cElems], a2[q * aElems], b2[q * bElems], mm);
    }
    SetFlag<HardEvent::M_MTE1>(ev);
    SetFlag<HardEvent::M_FIX>(ev);
}

template <typename T>
__aicore__ inline void SmallCubeStoreDirect(
    const LocalTensor<float>& cLoc, const uint64_t* cPtrs, uint32_t count, uint32_t cElems, FixpipeParamsV220& fp)
{
    uint16_t cStride = 0U;
    if (CheckUniformPtrStrideElems(cPtrs, count, sizeof(T), 32U, cStride)) {
        fp.ndNum = static_cast<uint16_t>(count);
        fp.dstNdStride = cStride;
        GlobalTensor<T> cg;
        cg.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(cPtrs[0]));
        Fixpipe<T, float, CFG_ROW_MAJOR>(cg, cLoc, fp);
        return;
    }
    fp.ndNum = 1U;
    fp.dstNdStride = 0U;
    for (uint32_t q = 0U; q < count; ++q) {
        GlobalTensor<T> cg;
        cg.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(cPtrs[q]));
        Fixpipe<T, float, CFG_ROW_MAJOR>(cg, cLoc[q * cElems], fp);
    }
}

template <typename T>
struct SmallCubeBuffers {
    TBuf<TPosition::A1> a1Buf;
    TBuf<TPosition::B1> b1Buf;
    TBuf<TPosition::A2> a2Buf;
    TBuf<TPosition::B2> b2Buf;
    TBuf<TPosition::CO1> cBuf;
    LocalTensor<T> a1All;
    LocalTensor<T> b1All;
    LocalTensor<T> a2All;
    LocalTensor<T> b2All;
    LocalTensor<float> cAll;

    __aicore__ inline void Init(
        TPipe& pipe, uint32_t numSlots, uint32_t aSlotElems, uint32_t bSlotElems, uint32_t cSlotElems, bool zeroL1)
    {
        pipe.InitBuffer(a1Buf, numSlots * aSlotElems * sizeof(T));
        pipe.InitBuffer(b1Buf, numSlots * bSlotElems * sizeof(T));
        pipe.InitBuffer(a2Buf, numSlots * aSlotElems * sizeof(T));
        pipe.InitBuffer(b2Buf, numSlots * bSlotElems * sizeof(T));
        pipe.InitBuffer(cBuf, numSlots * cSlotElems * sizeof(float));
        a1All = a1Buf.Get<T>();
        b1All = b1Buf.Get<T>();
        a2All = a2Buf.Get<T>();
        b2All = b2Buf.Get<T>();
        cAll = cBuf.Get<float>();
        if (zeroL1) {
            ZeroL1Buffer(a1All, numSlots * aSlotElems * sizeof(T));
            ZeroL1Buffer(b1All, numSlots * bSlotElems * sizeof(T));
            PipeBarrier<PIPE_ALL>();
        }
    }
};

struct SmallCubeGeom {
    uint32_t mPad;
    uint32_t nPad;
    uint32_t kPad;
    uint32_t group;
    uint32_t aElems;
    uint32_t bElems;
    uint32_t cElems;
};

__aicore__ inline SmallCubeGeom MakeSmallCubeGeom(uint32_t m, uint32_t n, uint32_t k, uint32_t elemBytes)
{
    SmallCubeGeom g{};
    ComputeSmallCubeLayout(m, n, k, elemBytes, g.mPad, g.nPad, g.kPad, g.group);
    g.aElems = g.mPad * g.kPad;
    g.bElems = g.kPad * g.nPad;
    g.cElems = g.mPad * g.nPad;
    return g;
}

template <typename T, bool TA, bool TB>
__aicore__ inline LocalTensor<float> SmallCubeComputeSlot(
    SmallCubeBuffers<T>& buf, const SmallCubeGeom& g, const uint64_t* aPtrs, const uint64_t* bPtrs, uint32_t count,
    uint32_t s, Nd2NzParams& ca, Nd2NzParams& cb, const LoadData3DParamsV2<float>& la3d,
    const LoadData3DParamsV2<float>& lb3d, const MmadParams& mm)
{
    uint16_t aStride = 0U;
    uint16_t bStride = 0U;
    const bool aUnif = CheckUniformPtrStrideElems(aPtrs, count, sizeof(T), sizeof(T), aStride);
    const bool bUnif = CheckUniformPtrStrideElems(bPtrs, count, sizeof(T), sizeof(T), bStride);
    const event_t ev = static_cast<event_t>(s);
    auto a1 = buf.a1All[s * g.group * g.aElems];
    auto b1 = buf.b1All[s * g.group * g.bElems];
    auto a2 = buf.a2All[s * g.group * g.aElems];
    auto b2 = buf.b2All[s * g.group * g.bElems];
    auto cLoc = buf.cAll[s * g.group * g.cElems];

    WaitFlag<HardEvent::MTE1_MTE2>(ev);
    CopyBatchToL1(a1, bPtrs, count, bUnif, bStride, ca, g.aElems);
    CopyBatchToL1(b1, aPtrs, count, aUnif, aStride, cb, g.bElems);
    SetFlag<HardEvent::MTE2_MTE1>(ev);

    RunSmallCubeL0AndMmad<T, TA, TB>(
        a1, b1, a2, b2, cLoc, count, g.mPad, g.nPad, g.kPad, g.aElems, g.bElems, g.cElems, la3d, lb3d, mm, ev);
    WaitFlag<HardEvent::M_FIX>(ev);
    return cLoc;
}

template <typename T, bool TA, bool TB>
__aicore__ inline void RunSmallCubeDirectStep(
    SmallCubeBuffers<T>& buf, const SmallCubeGeom& g, const GlobalTensor<uint64_t>& ap,
    const GlobalTensor<uint64_t>& bp, const GlobalTensor<uint64_t>& cp, Nd2NzParams& ca, Nd2NzParams& cb,
    const LoadData3DParamsV2<float>& la3d, const LoadData3DParamsV2<float>& lb3d, const MmadParams& mm,
    FixpipeParamsV220& fp, uint32_t base, uint32_t count, uint32_t s)
{
    uint64_t aPtrs[16];
    uint64_t bPtrs[16];
    uint64_t cPtrs[16];
    for (uint32_t q = 0U; q < count; ++q) {
        aPtrs[q] = ap.GetValue(base + q);
        bPtrs[q] = bp.GetValue(base + q);
        cPtrs[q] = cp.GetValue(base + q);
    }
    auto cLoc = SmallCubeComputeSlot<T, TA, TB>(buf, g, aPtrs, bPtrs, count, s, ca, cb, la3d, lb3d, mm);
    SmallCubeStoreDirect<T>(cLoc, cPtrs, count, g.cElems, fp);
    SetFlag<HardEvent::FIX_M>(static_cast<event_t>(s));
}

template <typename T>
__aicore__ inline FixpipeParamsV220 MakeSmallCubeFixpipe(
    uint32_t m, uint32_t n, uint32_t mPad, uint32_t dstStride, uint32_t cElems, bool quantToT, bool setDstNdStride)
{
    FixpipeParamsV220 fp(
        static_cast<uint16_t>(m), static_cast<uint16_t>(n), static_cast<uint16_t>(mPad), dstStride, false);
    fp.quantPre = (quantToT && sizeof(T) == 2) ? QuantMode_t::F322F16 : QuantMode_t::NoQuant;
    fp.srcNdStride = static_cast<uint16_t>(cElems >> 8);
    fp.dstNdStride = setDstNdStride ? static_cast<uint16_t>(cElems) : 0U;
    fp.ndNum = 1U;
    return fp;
}

template <typename T, bool TA, bool TB>
__aicore__ inline void RunSmallCubeDirect(GM_ADDR aarray, GM_ADDR barray, GM_ADDR carray, const GemmBatched22Tiling& t)
{
    const uint32_t m = static_cast<uint32_t>(t.m);
    const uint32_t n = static_cast<uint32_t>(t.n);
    const uint32_t k = static_cast<uint32_t>(t.k);
    const SmallCubeGeom g = MakeSmallCubeGeom(m, n, k, sizeof(T));
    uint32_t begin = 0U;
    uint32_t end = 0U;
    ComputeBatchRange(t.batchCount, GetBlockIdx(), GetBlockNum(), begin, end);
    if (begin >= end) {
        return;
    }
    GlobalTensor<uint64_t> ap;
    GlobalTensor<uint64_t> bp;
    GlobalTensor<uint64_t> cp;
    ap.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(aarray));
    bp.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(barray));
    cp.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(carray));
    DataCachePreload(ap[begin], static_cast<int16_t>(0));
    DataCachePreload(bp[begin], static_cast<int16_t>(0));
    DataCachePreload(cp[begin], static_cast<int16_t>(0));

    InitSmallCubeSoc<T>();
    TPipe pipe;
    SmallCubeBuffers<T> buf;
    buf.Init(
        pipe, 2U, g.group * g.aElems, g.group * g.bElems, g.group * g.cElems,
        ((m & 15U) != 0U || (n & 15U) != 0U || (k & 15U) != 0U));
    Nd2NzParams ca =
        MakeSmallNd2Nz(TB ? k : n, TB ? n : k, static_cast<uint32_t>(t.ldb), TB ? g.kPad : g.mPad, g.aElems);
    Nd2NzParams cb =
        MakeSmallNd2Nz(TA ? m : k, TA ? k : m, static_cast<uint32_t>(t.lda), TA ? g.nPad : g.kPad, g.bElems);
    const LoadData3DParamsV2<float> la3d =
        TB ? MakeSmallLoad3D(g.kPad, g.mPad, true) : MakeSmallLoad3D(g.mPad, g.kPad, false);
    const LoadData3DParamsV2<float> lb3d = MakeSmallLoad3D(g.kPad, g.nPad, true);
    const MmadParams mm = MakeMmadParams(g.mPad, g.nPad, g.kPad, true);
    FixpipeParamsV220 fp = MakeSmallCubeFixpipe<T>(m, n, g.mPad, static_cast<uint32_t>(t.ldc), g.cElems, true, false);

    SmallCubeInitFlags();
    uint32_t iter = 0U;
    for (uint32_t base = begin; base < end; base += g.group, ++iter) {
        const uint32_t count = (end - base < g.group) ? (end - base) : g.group;
        RunSmallCubeDirectStep<T, TA, TB>(buf, g, ap, bp, cp, ca, cb, la3d, lb3d, mm, fp, base, count, iter & 1U);
    }
    SmallCubeDrainFlags();
}

} // namespace gemm_batched22
