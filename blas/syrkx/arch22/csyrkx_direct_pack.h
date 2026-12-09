/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file csyrkx_direct_pack.h
 * \brief Direct Interleaved-Complex Phase 0 OP_N pack helpers for arch22.
 */

#pragma once

#include "csyrkx_kernel_common.h"

namespace csyrkx_arch22 {
struct DirectPackGm {
    GlobalTensor<float> aGm;
    GlobalTensor<float> bGm;
    GlobalTensor<float> aPackGm;
    GlobalTensor<float> bPackGm;
};

__aicore__ inline void BindDirectPackGm(
    DirectPackGm& gm, GM_ADDR a, GM_ADDR b, GM_ADDR aPacked, GM_ADDR bPacked)
{
    gm.aGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(a));
    gm.bGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(b));
    gm.aPackGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(aPacked));
    gm.bPackGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(bPacked));
    gm.aPackGm.SetL2CacheHint(CacheMode::CACHE_MODE_PERSISTENT);
    gm.bPackGm.SetL2CacheHint(CacheMode::CACHE_MODE_PERSISTENT);
}

__aicore__ inline void ApplyAlphaInPlacePair(
    const LocalTensor<float>& re, const LocalTensor<float>& im, const LocalTensor<float>& t0,
    const LocalTensor<float>& t1, const LocalTensor<float>& t2, const LocalTensor<float>& t3, uint32_t elems,
    float alphaRe, float alphaIm)
{
    if (alphaIm == 0.0F) {
        if (alphaRe != 1.0F) {
            Muls(re, re, alphaRe, elems);
            Muls(im, im, alphaRe, elems);
            PipeBarrier<PIPE_V>();
        }
        return;
    }
    if (alphaRe == 0.0F) {
        Muls(t0, im, -alphaIm, elems);
        Muls(t1, re, alphaIm, elems);
        PipeBarrier<PIPE_V>();
        Adds(re, t0, 0.0F, elems);
        Adds(im, t1, 0.0F, elems);
        PipeBarrier<PIPE_V>();
        return;
    }
    Muls(t0, re, alphaRe, elems);
    Muls(t1, im, alphaIm, elems);
    Muls(t2, im, alphaRe, elems);
    Muls(t3, re, alphaIm, elems);
    PipeBarrier<PIPE_V>();
    Sub(re, t0, t1, elems);
    Add(im, t2, t3, elems);
    PipeBarrier<PIPE_V>();
}

__aicore__ inline void CheckExtremeBuffer(
    const LocalTensor<float>& src, const LocalTensor<float>& extAbs, const LocalTensor<float>& extWork,
    uint32_t count, float thresh, bool& localExtreme)
{
    if (localExtreme || count == 0U) {
        return;
    }
    Abs(extAbs, src, count);
    PipeBarrier<PIPE_V>();
    FastReduceMaxAbsToSlots(extWork, extAbs, extWork[64U], count);
    PipeBarrier<PIPE_V>();
    SetFlag<HardEvent::V_S>(EVENT_ID3);
    WaitFlag<HardEvent::V_S>(EVENT_ID3);
    if (!(ReadFastReduceMaxSlots(extWork, count) <= thresh)) {
        localExtreme = true;
    }
}

__aicore__ inline void ZeroDirectPackExtraRow(
    const DirectPackGm& gm, const CsyrkxDirectFixpipeTilingData& t, const LocalTensor<float>& zBuf, uint32_t rowIdx,
    bool& zBufReady)
{
    constexpr uint32_t Z_CHUNK = 8192U;
    if (!zBufReady) {
        const uint32_t zLen = (t.n2Pad < Z_CHUNK) ? t.n2Pad : Z_CHUNK;
        Duplicate(zBuf, 0.0F, zLen);
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
        zBufReady = true;
    }
    for (uint32_t off = 0U; off < t.n2Pad; off += Z_CHUNK) {
        const uint32_t len = (off + Z_CHUNK > t.n2Pad) ? (t.n2Pad - off) : Z_CHUNK;
        DataCopy(gm.aPackGm[static_cast<uint64_t>(rowIdx) * t.n2Pad + off], zBuf, len);
    }
    for (uint32_t off = 0U; off < t.nPad; off += Z_CHUNK) {
        const uint32_t len = (off + Z_CHUNK > t.nPad) ? (t.nPad - off) : Z_CHUNK;
        DataCopy(gm.bPackGm[static_cast<uint64_t>(rowIdx) * t.nPad + off], zBuf, len);
    }
}

__aicore__ inline uint32_t ClampDirectPackChunk(uint32_t total, uint32_t chunksPerCol)
{
    uint32_t chunk = cblas3::AlignUpU(cblas3::CeilDivU(total, (chunksPerCol > 0U) ? chunksPerCol : 1U), 64U);
    if (chunk < 256U) {
        chunk = 256U;
    }
    if (chunk > 2048U) {
        chunk = 2048U;
    }
    return chunk;
}

__aicore__ inline void LoadDirectPackRaw1D(
    const GlobalTensor<float>& srcGm, const LocalTensor<float>& raw, uint64_t srcOff, uint32_t validF, uint32_t writeF)
{
    const DataCopyPadExtParams<float> noPad{false, 0U, 0U, 0.0F};
    if (validF < writeF) {
        Duplicate(raw, 0.0F, writeF);
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
    }
    if (validF > 0U) {
        DataCopyExtParams inP{1U, validF * static_cast<uint32_t>(sizeof(float)), 0U, 0U, 0U};
        DataCopyPad(raw, srcGm[srcOff], inP, noPad);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    }
}

template <bool CHECK_EXTREME>
__aicore__ inline void DirectPackNTaskA(
    const DirectPackGm& gm, const CsyrkxDirectFixpipeTilingData& t, const LocalTensor<float>& ub, uint32_t p,
    uint32_t off, uint32_t chunkA, bool& localExtreme)
{
    const uint32_t writeC = (off + chunkA > t.n2Pad / 2U) ? (t.n2Pad / 2U - off) : chunkA;
    const uint32_t writeF = writeC * cblas3::COMPLEX_ELENUM;
    const uint32_t validC = (off < t.n) ? ((off + writeC > t.n) ? (t.n - off) : writeC) : 0U;
    const uint32_t validF = validC * cblas3::COMPLEX_ELENUM;
    const uint64_t srcOff = (static_cast<uint64_t>(p) * t.lda + off) * cblas3::COMPLEX_ELENUM;

    LocalTensor<float> raw = ub[0U];
    LocalTensor<float> swapped = ub[4096U];
    LocalTensor<float> re = ub[16384U];
    LocalTensor<float> im = ub[18432U];
    LocalTensor<float> t0 = ub[20480U];
    LoadDirectPackRaw1D(gm.aGm, raw, srcOff, validF, writeF);
    if (t.scaleDown != 1.0F) {
        Muls(raw, raw, t.scaleDown, writeF);
        PipeBarrier<PIPE_V>();
    }
    const uint16_t reps = static_cast<uint16_t>(
        cblas3::CeilDivU(writeF * static_cast<uint32_t>(sizeof(float)), cblas3::BYTENUM_REPEAT));
    uint64_t rsvd = 0U;
    GatherMask(re, raw, 1, false, 0, {1, reps, 8, 8}, rsvd);
    GatherMask(im, raw, 2, false, 0, {1, reps, 8, 8}, rsvd);
    PipeBarrier<PIPE_V>();
    Muls(t0, im, -1.0F, writeC);
    PipeBarrier<PIPE_V>();
    InterleavePlanes5HD(swapped, ub[8192U], t0, re, writeC);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);

    const uint64_t dstEven = static_cast<uint64_t>(2U * p) * t.n2Pad + off * cblas3::COMPLEX_ELENUM;
    DataCopy(gm.aPackGm[dstEven], raw, writeF);
    DataCopy(gm.aPackGm[dstEven + t.n2Pad], swapped, writeF);
    if constexpr (CHECK_EXTREME) {
        CheckExtremeBuffer(raw, ub[36864U], ub[40960U], validF, 1.0e16F * t.scaleDown, localExtreme);
    }
}

template <bool CHECK_EXTREME>
__aicore__ inline void DirectPackNTaskB(
    const DirectPackGm& gm, const CsyrkxDirectFixpipeTilingData& t, const LocalTensor<float>& ub, uint32_t p,
    uint32_t off, uint32_t chunkB, bool& localExtreme)
{
    const uint32_t writeCols = (off + chunkB > t.nPad) ? (t.nPad - off) : chunkB;
    const uint32_t validCols = (off < t.n) ? ((off + writeCols > t.n) ? (t.n - off) : writeCols) : 0U;
    const uint64_t srcOff = (static_cast<uint64_t>(p) * t.ldb + off) * cblas3::COMPLEX_ELENUM;
    LocalTensor<float> raw = ub[0U];
    LocalTensor<float> re = ub[16384U];
    LocalTensor<float> im = ub[18432U];
    LoadDirectPackRaw1D(gm.bGm, raw, srcOff, validCols * cblas3::COMPLEX_ELENUM, writeCols * cblas3::COMPLEX_ELENUM);
    const uint16_t reps = static_cast<uint16_t>(cblas3::CeilDivU(
        writeCols * cblas3::COMPLEX_ELENUM * static_cast<uint32_t>(sizeof(float)), cblas3::BYTENUM_REPEAT));
    uint64_t rsvd = 0U;
    GatherMask(re, raw, 1, false, 0, {1, reps, 8, 8}, rsvd);
    GatherMask(im, raw, 2, false, 0, {1, reps, 8, 8}, rsvd);
    PipeBarrier<PIPE_V>();
    ApplyAlphaInPlacePair(re, im, ub[20480U], ub[22528U], ub[24576U], ub[26624U], writeCols, t.alphaRe, t.alphaIm);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);

    const uint64_t dstEven = static_cast<uint64_t>(2U * p) * t.nPad + off;
    DataCopy(gm.bPackGm[dstEven], re, writeCols);
    DataCopy(gm.bPackGm[dstEven + t.nPad], im, writeCols);
    if constexpr (CHECK_EXTREME) {
        CheckExtremeBuffer(raw, ub[36864U], ub[40960U], validCols * cblas3::COMPLEX_ELENUM, 1.0e16F, localExtreme);
    }
}

template <bool CHECK_EXTREME>
__aicore__ inline bool DirectFixpipePackNBody(
    GM_ADDR a, GM_ADDR b, GM_ADDR aPacked, GM_ADDR bPacked, const CsyrkxDirectFixpipeTilingData& t,
    uint32_t aivIdx, uint32_t aivNum, const LocalTensor<float>& ub)
{
    if (aivNum == 0U || t.k == 0U) {
        return false;
    }
    DirectPackGm gm;
    BindDirectPackGm(gm, a, b, aPacked, bPacked);
    bool localExtreme = false;
    const uint32_t extraRows = (t.kSlice > t.k * 2U) ? (t.kSlice - t.k * 2U) : 0U;
    const uint32_t availPack = (aivNum > extraRows) ? (aivNum - extraRows) : aivNum;
    const uint32_t availA = (availPack * 2U) / 3U;
    const uint32_t availB = (availPack > availA) ? (availPack - availA) : 1U;
    const uint32_t chunkA = ClampDirectPackChunk(t.n2Pad / 2U, (t.k < availA) ? (availA / t.k) : 1U);
    const uint32_t chunkB = ClampDirectPackChunk(t.nPad, (t.k < availB) ? (availB / t.k) : 1U);
    const uint32_t nChunksA = cblas3::CeilDivU(t.n2Pad / 2U, chunkA);
    const uint32_t nChunksB = cblas3::CeilDivU(t.nPad, chunkB);
    if (nChunksA == 0U || nChunksB == 0U) {
        return false;
    }
    const uint32_t aTasks = t.k * nChunksA;
    const uint32_t packTasks = aTasks + t.k * nChunksB;
    const uint32_t totalTasks = packTasks + extraRows;
    bool zBufReady = false;

    for (uint32_t task = aivIdx; task < totalTasks; task += aivNum) {
        if (task < aTasks) {
            DirectPackNTaskA<CHECK_EXTREME>(gm, t, ub, task / nChunksA, (task % nChunksA) * chunkA, chunkA,
                                            localExtreme);
        } else if (task < packTasks) {
            const uint32_t bt = task - aTasks;
            DirectPackNTaskB<CHECK_EXTREME>(gm, t, ub, bt / nChunksB, (bt % nChunksB) * chunkB, chunkB, localExtreme);
        } else {
            ZeroDirectPackExtraRow(gm, t, ub[28672U], t.k * 2U + (task - packTasks), zBufReady);
        }
        if (task < packTasks && task + aivNum < packTasks) {
            SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
            SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        }
    }
    return localExtreme;
}

} // namespace csyrkx_arch22
