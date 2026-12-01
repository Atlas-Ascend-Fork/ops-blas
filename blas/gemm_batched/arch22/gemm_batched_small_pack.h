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

#include "gemm_batched_small_cube_mix.h"

namespace gemm_batched22 {

template <typename T>
__aicore__ inline void BuildSingleMatGatherTables(
    const LocalTensor<int32_t>& oneMatIdx, const LocalTensor<uint16_t>& maskU16, const LocalTensor<int32_t>& rowIdx,
    const LocalTensor<uint16_t>& rowMaskU16, uint32_t nVal, uint32_t dVal, uint32_t dPad)
{
    constexpr uint32_t kElemBytes = sizeof(T);
    constexpr uint32_t kU16PerElem = kElemBytes / 2U;
    for (uint32_t c = 0U; c < dPad; ++c) {
        rowIdx.SetValue(c, static_cast<int32_t>((c < dVal) ? (c * kElemBytes) : 0U));
        const uint16_t mVal = (c < dVal) ? static_cast<uint16_t>(0xFFFFU) : static_cast<uint16_t>(0U);
        for (uint32_t k = 0U; k < kU16PerElem; ++k) {
            rowMaskU16.SetValue(c * kU16PerElem + k, mVal);
        }
    }
    SyncEv<HardEvent::S_V>();
    const uint32_t rowU16 = dPad * kU16PerElem;
    for (uint32_t r = 0U; r < nVal; ++r) {
        Adds(oneMatIdx[r * dPad], rowIdx, static_cast<int32_t>(r * dVal * kElemBytes), dPad);
        Or(maskU16[r * rowU16], rowMaskU16, rowMaskU16, rowU16);
    }
    PipeBarrier<PIPE_V>();
}

template <typename T>
__aicore__ inline void AivPackContigFast(
    const LocalTensor<T>& packUb, const LocalTensor<T>& rawUb, const LocalTensor<int32_t>& oneMatIdx,
    const LocalTensor<int32_t>& tmpIdx, const LocalTensor<uint16_t>& maskU16, const GlobalTensor<T>& wsDst,
    uint64_t ptr0, uint32_t count, uint32_t nVal, uint32_t dVal, uint32_t nPad, uint32_t dPad)
{
    constexpr uint32_t kElemBytes = sizeof(T);
    constexpr uint32_t kU16PerElem = kElemBytes / 2U;
    const uint32_t matPadElems = nPad * dPad;
    const uint32_t rawMatBytes = nVal * dVal * kElemBytes;
    const DataCopyPadExtParams<T> noPad{false, 0U, 0U, static_cast<T>(0)};
    const DataCopyExtParams flatExt{1U, count * rawMatBytes, 0U, 0U, 0U};
    GlobalTensor<T> gm0;
    gm0.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(ptr0));
    DataCopyPad(rawUb, gm0, flatExt, noPad);
    SyncEv<HardEvent::MTE2_V>();

    const uint32_t validPadElems = nVal * dPad;
    const uint32_t tailRowsElems = (nPad - nVal) * dPad;
    for (uint32_t q = 0U; q < count; ++q) {
        if (q == 0U) {
            Gather(packUb, rawUb, oneMatIdx.template ReinterpretCast<uint32_t>(), 0U, validPadElems);
        } else {
            Adds(tmpIdx, oneMatIdx, static_cast<int32_t>(q * rawMatBytes), validPadElems);
            PipeBarrier<PIPE_V>();
            Gather(packUb[q * matPadElems], rawUb, tmpIdx.template ReinterpretCast<uint32_t>(), 0U, validPadElems);
        }
        if (tailRowsElems > 0U) {
            Duplicate<T>(packUb[q * matPadElems + validPadElems], static_cast<T>(0), tailRowsElems);
        }
        if (q + 1U < count || dVal < dPad) {
            PipeBarrier<PIPE_V>();
        }
    }
    if (dVal < dPad) {
        auto packU16 = packUb.template ReinterpretCast<uint16_t>();
        const uint32_t validPadU16 = validPadElems * kU16PerElem;
        const uint32_t matPadU16 = matPadElems * kU16PerElem;
        for (uint32_t q = 0U; q < count; ++q) {
            And(packU16[q * matPadU16], packU16[q * matPadU16], maskU16, validPadU16);
        }
    }
    SyncEv<HardEvent::V_MTE3>();
    DataCopy(wsDst, packUb, count * matPadElems);
    SyncEv<HardEvent::MTE3_V>();
}

template <typename T>
__aicore__ inline void AivPackGeneralFallback(
    const LocalTensor<T>& packUb, const GlobalTensor<T>& wsDst, const uint64_t* ptrs, uint32_t count, uint32_t nVal,
    uint32_t dVal, uint32_t ld, uint32_t nPad, uint32_t dPad)
{
    constexpr uint32_t kElemBytes = sizeof(T);
    constexpr uint32_t kC0 = 32U / kElemBytes;
    const uint32_t matPadElems = nPad * dPad;
    const uint32_t dAlign = ((dVal + kC0 - 1U) / kC0) * kC0;
    const uint32_t rowBytes = dVal * kElemBytes;
    const uint32_t dstStrideBlks = (dPad - dAlign) / kC0;
    const uint64_t gapBytes = (static_cast<uint64_t>(ld) - dVal) * kElemBytes;
    const DataCopyPadExtParams<T> pad{dAlign > dVal, 0U, static_cast<uint8_t>(dAlign - dVal), static_cast<T>(0)};

    if (nVal < nPad || dAlign < dPad) {
        Duplicate<T>(packUb, static_cast<T>(0), count * matPadElems);
        SyncEv<HardEvent::V_MTE2>();
    }
    if (gapBytes <= 0xFFFFFFFFULL && dstStrideBlks <= 0xFFFFFFFFU) {
        const DataCopyExtParams ext{
            static_cast<uint16_t>(nVal), rowBytes, static_cast<uint32_t>(gapBytes), dstStrideBlks, 0U};
        for (uint32_t q = 0U; q < count; ++q) {
            GlobalTensor<T> gm;
            gm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(ptrs[q]));
            DataCopyPad(packUb[q * matPadElems], gm, ext, pad);
        }
    } else {
        const DataCopyExtParams rowExt{1U, rowBytes, 0U, 0U, 0U};
        for (uint32_t q = 0U; q < count; ++q) {
            GlobalTensor<T> gm;
            gm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(ptrs[q]));
            for (uint32_t r = 0U; r < nVal; ++r) {
                DataCopyPad(packUb[q * matPadElems + r * dPad], gm[static_cast<uint64_t>(r) * ld], rowExt, pad);
            }
        }
    }
    SyncEv<HardEvent::MTE2_MTE3>();
    DataCopy(wsDst, packUb, count * matPadElems);
    SyncEv<HardEvent::MTE3_V>();
}

template <typename T>
__aicore__ inline void AivPackBatchToL2(
    const LocalTensor<T>& packUb, const LocalTensor<T>& rawUb, const LocalTensor<int32_t>& oneMatIdx,
    const LocalTensor<int32_t>& tmpIdx, const LocalTensor<uint16_t>& maskU16, bool useGatherTable,
    const GlobalTensor<T>& wsDst, const GlobalTensor<uint64_t>& ptrArr, uint32_t base, uint32_t count, uint32_t nVal,
    uint32_t dVal, uint32_t ld, uint32_t nPad, uint32_t dPad)
{
    uint64_t ptrs[16];
    for (uint32_t q = 0U; q < count; ++q) {
        ptrs[q] = ptrArr.GetValue(base + q);
    }
    uint16_t strideElems = 0U;
    const bool isContig = useGatherTable && (ld == dVal) &&
                          CheckUniformPtrStrideElems(ptrs, count, sizeof(T), sizeof(T), strideElems) &&
                          (count == 1U || static_cast<uint32_t>(strideElems) == nVal * dVal);
    if (isContig) {
        AivPackContigFast(packUb, rawUb, oneMatIdx, tmpIdx, maskU16, wsDst, ptrs[0], count, nVal, dVal, nPad, dPad);
        return;
    }
    AivPackGeneralFallback(packUb, wsDst, ptrs, count, nVal, dVal, ld, nPad, dPad);
}

struct SmallPackLayout {
    SmallCubeGeom g;
    bool singleSlot;
    uint32_t numSlots;
    uint32_t aSlotElems;
    uint32_t bSlotElems;
    uint32_t cSlotElems;
    uint64_t aSlotBytes;
    uint64_t bSlotBytes;
    uint64_t cSlotBytes;
    uint64_t slotStrideBytes;
};

__aicore__ inline SmallPackLayout MakeSmallPackLayout(const GemmBatched22Tiling& t, uint32_t elemBytes, bool directOut)
{
    SmallPackLayout l{};
    l.g = MakeSmallCubeGeom(
        static_cast<uint32_t>(t.m), static_cast<uint32_t>(t.n), static_cast<uint32_t>(t.k), elemBytes);
    l.singleSlot = (t.flags & GB22_FLAG_SINGLE_SLOT) != 0U;
    l.numSlots = l.singleSlot ? 1U : 2U;
    if (t.splitParts >= 1U) {
        l.g.group = t.splitParts;
    } else if (l.singleSlot) {
        const uint32_t aicNumAll = GetBlockNum();
        l.g.group = (aicNumAll > 0U) ? ((t.batchCount + aicNumAll - 1U) / aicNumAll) : 1U;
    }
    l.aSlotElems = l.g.group * l.g.aElems;
    l.bSlotElems = l.g.group * l.g.bElems;
    l.cSlotElems = l.g.group * l.g.cElems;
    l.aSlotBytes = ((static_cast<uint64_t>(l.aSlotElems) * elemBytes + 511ULL) / 512ULL) * 512ULL;
    l.bSlotBytes = ((static_cast<uint64_t>(l.bSlotElems) * elemBytes + 511ULL) / 512ULL) * 512ULL;
    l.cSlotBytes =
        directOut ? 0ULL : (((static_cast<uint64_t>(l.cSlotElems) * sizeof(float) + 511ULL) / 512ULL) * 512ULL);
    l.slotStrideBytes = l.aSlotBytes + l.bSlotBytes + l.cSlotBytes;
    return l;
}

template <typename T, bool DirectOut>
__aicore__ inline void SmallPackAicStore(
    const LocalTensor<float>& cLoc, const GlobalTensor<uint64_t>& cp, GM_ADDR wsGm, const SmallPackLayout& l,
    FixpipeParamsV220& fp, uint64_t slotByteOff, uint32_t base, uint32_t count, uint32_t iter)
{
    if constexpr (DirectOut) {
        uint64_t cPtrs[16];
        for (uint32_t q = 0U; q < count; ++q) {
            cPtrs[q] = cp.GetValue(base + q);
        }
        SmallCubeStoreDirect<T>(cLoc, cPtrs, count, l.g.cElems, fp);
        return;
    }
    if (iter >= 2U) {
        CrossCoreWaitFlag<2>(kPackFlagCubeOutFree);
    }
    GlobalTensor<float> wsC;
    wsC.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(wsGm + slotByteOff + l.aSlotBytes + l.bSlotBytes));
    fp.ndNum = static_cast<uint16_t>(count);
    fp.dstNdStride = static_cast<uint16_t>(l.g.cElems);
    Fixpipe<float, float, CFG_ROW_MAJOR>(wsC, cLoc, fp);
    CrossCoreSetFlag<2, PIPE_FIX>(kPackFlagCubeOutReady);
}

template <typename T, bool TA, bool TB, bool DirectOut>
__aicore__ inline void SmallPackAicStep(
    SmallCubeBuffers<T>& buf, const SmallPackLayout& l, const GlobalTensor<uint64_t>& cp, GM_ADDR wsGm, Nd2NzParams& ca,
    Nd2NzParams& cb, bool aLinear, bool bLinear, const LoadData3DParamsV2<float>& la3d,
    const LoadData3DParamsV2<float>& lb3d, const MmadParams& mm, FixpipeParamsV220& fp, uint32_t aicIdx, uint32_t base,
    uint32_t count, uint32_t iter, uint32_t numIters)
{
    const uint32_t s = l.singleSlot ? 0U : (iter & 1U);
    const event_t ev = static_cast<event_t>(s);
    const uint64_t slotByteOff = static_cast<uint64_t>(aicIdx * l.numSlots + s) * l.slotStrideBytes;
    GlobalTensor<T> wsA;
    GlobalTensor<T> wsB;
    wsA.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(wsGm + slotByteOff));
    wsB.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(wsGm + slotByteOff + l.aSlotBytes));
    auto a1 = buf.a1All[s * l.aSlotElems];
    auto b1 = buf.b1All[s * l.bSlotElems];
    auto cLoc = buf.cAll[s * l.cSlotElems];

    CrossCoreWaitFlag<2>(kPackFlagInputReady);
    WaitFlag<HardEvent::MTE1_MTE2>(ev);
    if (aLinear) {
        DataCopy(a1, wsA, count * l.g.aElems);
    } else {
        ca.ndNum = static_cast<uint16_t>(count);
        DataCopy(a1, wsA, ca);
    }
    if (bLinear) {
        DataCopy(b1, wsB, count * l.g.bElems);
    } else {
        cb.ndNum = static_cast<uint16_t>(count);
        DataCopy(b1, wsB, cb);
    }
    if (iter + 2U < numIters) {
        CrossCoreSetFlag<2, PIPE_MTE2>(kPackFlagInputConsumed);
    }
    SetFlag<HardEvent::MTE2_MTE1>(ev);

    RunSmallCubeL0AndMmad<T, TA, TB>(
        a1, b1, buf.a2All[s * l.aSlotElems], buf.b2All[s * l.bSlotElems], cLoc, count, l.g.mPad, l.g.nPad, l.g.kPad,
        l.g.aElems, l.g.bElems, l.g.cElems, la3d, lb3d, mm, ev);
    WaitFlag<HardEvent::M_FIX>(ev);
    SmallPackAicStore<T, DirectOut>(cLoc, cp, wsGm, l, fp, slotByteOff, base, count, iter);
    SetFlag<HardEvent::FIX_M>(ev);
}

template <typename T, bool TA, bool TB, bool DirectOut>
__aicore__ inline void RunSmallPackAic(
    TPipe& pipe, GM_ADDR carray, GM_ADDR wsGm, const GemmBatched22Tiling& t, const SmallPackLayout& l)
{
    const uint32_t aicIdx = GetBlockIdx();
    uint32_t begin = 0U;
    uint32_t end = 0U;
    ComputeBatchRange(t.batchCount, aicIdx, GetBlockNum(), begin, end);
    if (begin >= end || l.g.group == 0U) {
        return;
    }
    const uint32_t numIters = (end - begin + l.g.group - 1U) / l.g.group;
    GlobalTensor<uint64_t> cp;
    if constexpr (DirectOut) {
        cp.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(carray));
        for (uint32_t p = begin; p < end; p += 8U) {
            DataCachePreload(cp[p], static_cast<int16_t>(0));
        }
    }
    InitSmallCubeSoc<T>();
    SmallCubeBuffers<T> buf;
    buf.Init(pipe, l.numSlots, l.aSlotElems, l.bSlotElems, l.cSlotElems, false);

    constexpr uint32_t kC0 = 32U / sizeof(T);
    const uint32_t aRows = TB ? l.g.kPad : l.g.mPad;
    const uint32_t aCols = TB ? l.g.mPad : l.g.kPad;
    const uint32_t bRows = TA ? l.g.nPad : l.g.kPad;
    const uint32_t bCols = TA ? l.g.kPad : l.g.nPad;
    Nd2NzParams ca = MakeSmallNd2Nz(aRows, aCols, aCols, aRows, l.g.aElems);
    ca.srcNdMatrixStride = static_cast<uint16_t>(l.g.aElems);
    Nd2NzParams cb = MakeSmallNd2Nz(bRows, bCols, bCols, bRows, l.g.bElems);
    cb.srcNdMatrixStride = static_cast<uint16_t>(l.g.bElems);
    const LoadData3DParamsV2<float> la3d =
        TB ? MakeSmallLoad3D(l.g.kPad, l.g.mPad, true) : MakeSmallLoad3D(l.g.mPad, l.g.kPad, false);
    const LoadData3DParamsV2<float> lb3d = MakeSmallLoad3D(l.g.kPad, l.g.nPad, true);
    const MmadParams mm = MakeMmadParams(l.g.mPad, l.g.nPad, l.g.kPad, true);
    FixpipeParamsV220 fp = MakeSmallCubeFixpipe<T>(
        static_cast<uint32_t>(t.m), static_cast<uint32_t>(t.n), l.g.mPad,
        static_cast<uint32_t>(DirectOut ? t.ldc : static_cast<int32_t>(l.g.nPad)), l.g.cElems, DirectOut, true);

    SmallCubeInitFlags();
    for (uint32_t iter = 0U; iter < numIters; ++iter) {
        const uint32_t base = begin + iter * l.g.group;
        const uint32_t count = (end - base < l.g.group) ? (end - base) : l.g.group;
        SmallPackAicStep<T, TA, TB, DirectOut>(
            buf, l, cp, wsGm, ca, cb, aCols == kC0, bCols == kC0, la3d, lb3d, mm, fp, aicIdx, base, count, iter,
            numIters);
    }
    SmallCubeDrainFlags();
}

} // namespace gemm_batched22
