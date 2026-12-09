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
 * \file csyrkx_direct_pack_t.h
 * \brief Direct Interleaved-Complex Phase 0 OP_T pack helpers (fast-1D and 5HD) for arch22.
 */

#pragma once

#include "csyrkx_direct_pack.h"

namespace csyrkx_arch22 {
__aicore__ inline void BuildFast1DIdxB(const LocalTensor<float>& ub, uint32_t ld)
{
    constexpr uint32_t STRIP_COLS = 128U;
    LocalTensor<int32_t> baseIdxI = ub[17408U].ReinterpretCast<int32_t>();
    const int32_t step = static_cast<int32_t>(ld * cblas3::COMPLEX_ELENUM * sizeof(float));
    for (uint32_t c = 0U; c < 8U; ++c) {
        baseIdxI.SetValue(c, static_cast<int32_t>(c) * step);
    }
    SetFlag<HardEvent::S_V>(EVENT_ID0);
    WaitFlag<HardEvent::S_V>(EVENT_ID0);
    for (uint32_t span = 8U; span < STRIP_COLS; span <<= 1U) {
        Adds(baseIdxI[span], baseIdxI, static_cast<int32_t>(span) * step, span);
        PipeBarrier<PIPE_V>();
    }
}

__aicore__ inline void BuildFast1DIdxA(const LocalTensor<float>& ub, uint32_t ld, float scaleDown)
{
    constexpr uint32_t STRIP_FLOATS = 256U;
    LocalTensor<int32_t> evenIdxI = ub[17664U].ReinterpretCast<int32_t>();
    LocalTensor<int32_t> oddIdxI = ub[17920U].ReinterpretCast<int32_t>();
    LocalTensor<float> negScale64 = ub[18176U];
    const int32_t step = static_cast<int32_t>(ld * cblas3::COMPLEX_ELENUM * sizeof(float));
    for (uint32_t c = 0U; c < 4U; ++c) {
        const int32_t off = static_cast<int32_t>(c) * step;
        evenIdxI.SetValue(2U * c, off);
        evenIdxI.SetValue(2U * c + 1U, off + 4);
        oddIdxI.SetValue(2U * c, off + 4);
        oddIdxI.SetValue(2U * c + 1U, off);
        negScale64.SetValue(2U * c, -scaleDown);
        negScale64.SetValue(2U * c + 1U, scaleDown);
    }
    SetFlag<HardEvent::S_V>(EVENT_ID0);
    WaitFlag<HardEvent::S_V>(EVENT_ID0);
    for (uint32_t span = 8U; span < STRIP_FLOATS; span <<= 1U) {
        const int32_t delta = static_cast<int32_t>(span >> 1U) * step;
        Adds(evenIdxI[span], evenIdxI, delta, span);
        Adds(oddIdxI[span], oddIdxI, delta, span);
        if (span < 64U) {
            Adds(negScale64[span], negScale64, 0.0F, span);
        }
        PipeBarrier<PIPE_V>();
    }
}

__aicore__ inline void CheckExtremePlanePair(
    const LocalTensor<float>& a, const LocalTensor<float>& b, const LocalTensor<float>& ub, uint32_t chkLen,
    float thresh, bool& localExtreme)
{
    if (localExtreme || chkLen == 0U) {
        return;
    }
    LocalTensor<float> extAbs = ub[36864U];
    LocalTensor<float> extWork = ub[40960U];
    Abs(extAbs, a, chkLen);
    Abs(extAbs[chkLen], b, chkLen);
    PipeBarrier<PIPE_V>();
    Max(extAbs, extAbs, extAbs[chkLen], chkLen);
    PipeBarrier<PIPE_V>();
    FastReduceMaxAbsToSlots(extWork, extAbs, extWork[64U], chkLen);
    PipeBarrier<PIPE_V>();
    SetFlag<HardEvent::V_S>(EVENT_ID3);
    WaitFlag<HardEvent::V_S>(EVENT_ID3);
    if (!(ReadFastReduceMaxSlots(extWork, chkLen) <= thresh)) {
        localExtreme = true;
    }
}

template <bool CHECK_EXTREME>
__aicore__ inline void DirectPackTFast1DStripB(
    const DirectPackGm& gm, const CsyrkxDirectFixpipeTilingData& t, const LocalTensor<float>& ub, uint32_t col0,
    uint32_t padCols, uint32_t validCols, uint32_t& cachedLdB, bool& localExtreme)
{
    constexpr uint32_t STRIP_COLS = 128U;
    if (t.ldb != cachedLdB) {
        BuildFast1DIdxB(ub, t.ldb);
        cachedLdB = t.ldb;
    }
    LocalTensor<float> re = ub[4096U];
    LocalTensor<float> im = ub[5120U];
    LocalTensor<uint32_t> baseIdxU = ub[17408U].ReinterpretCast<uint32_t>();
    if (validCols < STRIP_COLS) {
        Duplicate(re, 0.0F, t.k * STRIP_COLS);
        Duplicate(im, 0.0F, t.k * STRIP_COLS);
        PipeBarrier<PIPE_V>();
    }
    if (validCols > 0U) {
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        for (uint32_t p = 0U; p < t.k; ++p) {
            const uint32_t pBytes = p * cblas3::COMPLEX_ELENUM * static_cast<uint32_t>(sizeof(float));
            Gather(re[p * STRIP_COLS], ub[0U], baseIdxU, pBytes, validCols);
            Gather(im[p * STRIP_COLS], ub[0U], baseIdxU, pBytes + static_cast<uint32_t>(sizeof(float)), validCols);
        }
        PipeBarrier<PIPE_V>();
        ApplyAlphaInPlacePair(re, im, ub[13312U], ub[14336U], ub[15360U], ub[16384U], t.k * STRIP_COLS, t.alphaRe,
                              t.alphaIm);
    }
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    DataCopyParams outP{
        static_cast<uint16_t>(t.k), static_cast<uint16_t>(padCols >> 3U),
        static_cast<uint16_t>((STRIP_COLS - padCols) >> 3U), static_cast<uint16_t>((t.nPad * 2U - padCols) >> 3U)};
    DataCopy(gm.bPackGm[col0], re, outP);
    DataCopy(gm.bPackGm[t.nPad + col0], im, outP);
    if constexpr (CHECK_EXTREME) {
        if (validCols > 0U) {
            CheckExtremePlanePair(re, im, ub, t.k * STRIP_COLS, 1.0e10F, localExtreme);
        }
    }
}

template <bool CHECK_EXTREME>
__aicore__ inline void DirectPackTFast1DStripA(
    const DirectPackGm& gm, const CsyrkxDirectFixpipeTilingData& t, const LocalTensor<float>& ub, uint32_t col0,
    uint32_t padCols, uint32_t validCols, uint32_t& cachedLdA, bool& localExtreme)
{
    constexpr uint32_t STRIP_COLS = 128U;
    constexpr uint32_t STRIP_FLOATS = 256U;
    if (t.lda != cachedLdA) {
        BuildFast1DIdxA(ub, t.lda, t.scaleDown);
        cachedLdA = t.lda;
    }
    LocalTensor<float> rowEven = ub[7168U];
    LocalTensor<float> rowOdd = ub[9216U];
    if (validCols < STRIP_COLS) {
        Duplicate(rowEven, 0.0F, t.k * STRIP_FLOATS);
        Duplicate(rowOdd, 0.0F, t.k * STRIP_FLOATS);
        PipeBarrier<PIPE_V>();
    }
    if (validCols > 0U) {
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        const uint32_t validFloats = validCols * cblas3::COMPLEX_ELENUM;
        for (uint32_t p = 0U; p < t.k; ++p) {
            const uint32_t pBytes = p * cblas3::COMPLEX_ELENUM * static_cast<uint32_t>(sizeof(float));
            Gather(rowEven[p * STRIP_FLOATS], ub[0U], ub[17664U].ReinterpretCast<uint32_t>(), pBytes, validFloats);
            Gather(rowOdd[p * STRIP_FLOATS], ub[0U], ub[17920U].ReinterpretCast<uint32_t>(), pBytes, validFloats);
        }
        PipeBarrier<PIPE_V>();
        if (t.scaleDown != 1.0F) {
            Muls(rowEven, rowEven, t.scaleDown, t.k * STRIP_FLOATS);
        }
        Mul(rowOdd, rowOdd, ub[18176U], 64ULL, static_cast<uint8_t>(t.k * 4U), {1U, 1U, 1U, 8U, 8U, 0U});
        PipeBarrier<PIPE_V>();
    }
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    const uint32_t padF = padCols * cblas3::COMPLEX_ELENUM;
    const uint64_t dstColOff = static_cast<uint64_t>(col0) * cblas3::COMPLEX_ELENUM;
    DataCopyParams outP{
        static_cast<uint16_t>(t.k), static_cast<uint16_t>(padF >> 3U),
        static_cast<uint16_t>((STRIP_FLOATS - padF) >> 3U), static_cast<uint16_t>((t.n2Pad * 2U - padF) >> 3U)};
    DataCopy(gm.aPackGm[dstColOff], rowEven, outP);
    DataCopy(gm.aPackGm[t.n2Pad + dstColOff], rowOdd, outP);
    if constexpr (CHECK_EXTREME) {
        if (validCols > 0U) {
            CheckExtremeBuffer(rowEven, ub[36864U], ub[40960U], t.k * STRIP_FLOATS, 1.0e16F * t.scaleDown,
                               localExtreme);
        }
    }
}

template <bool CHECK_EXTREME>
__aicore__ inline bool DirectFixpipePackTFast1DBody(
    GM_ADDR a, GM_ADDR b, GM_ADDR aPacked, GM_ADDR bPacked, const CsyrkxDirectFixpipeTilingData& t,
    uint32_t aivIdx, uint32_t aivNum, const LocalTensor<float>& ub)
{
    DirectPackGm gm;
    BindDirectPackGm(gm, a, b, aPacked, bPacked);
    constexpr uint32_t STRIP_COLS = 128U;
    const DataCopyPadExtParams<float> noPad{false, 0U, 0U, 0.0F};
    const uint32_t extraRows = (t.kSlice > t.k * 2U) ? (t.kSlice - t.k * 2U) : 0U;
    const uint32_t nStripsA = cblas3::CeilDivU(t.n2Pad / 2U, STRIP_COLS);
    const uint32_t packTasks = nStripsA + cblas3::CeilDivU(t.nPad, STRIP_COLS);
    const uint32_t totalTasks = packTasks + extraRows;
    uint32_t cachedLdA = 0U;
    uint32_t cachedLdB = 0U;
    bool zBufReady = false;
    bool localExtreme = false;

    for (uint32_t task = aivIdx; task < totalTasks; task += aivNum) {
        if (task >= packTasks) {
            ZeroDirectPackExtraRow(gm, t, ub[28672U], t.k * 2U + (task - packTasks), zBufReady);
            continue;
        }
        const bool isB = (task >= nStripsA);
        const uint32_t col0 = (isB ? (task - nStripsA) : task) * STRIP_COLS;
        const uint32_t limitCols = isB ? t.nPad : (t.n2Pad / 2U);
        const uint32_t padCols = (col0 + STRIP_COLS > limitCols) ? (limitCols - col0) : STRIP_COLS;
        const uint32_t validCols = (col0 < t.n) ? ((col0 + padCols > t.n) ? (t.n - col0) : padCols) : 0U;
        const uint32_t ld = isB ? t.ldb : t.lda;
        if (validCols > 0U) {
            const uint32_t rawBytes = validCols * ld * cblas3::COMPLEX_ELENUM * static_cast<uint32_t>(sizeof(float));
            DataCopyExtParams inP{1U, rawBytes, 0U, 0U, 0U};
            DataCopyPad(ub[0U], (isB ? gm.bGm : gm.aGm)[static_cast<uint64_t>(col0) * ld * cblas3::COMPLEX_ELENUM], inP,
                        noPad);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        }
        if (isB) {
            DirectPackTFast1DStripB<CHECK_EXTREME>(gm, t, ub, col0, padCols, validCols, cachedLdB, localExtreme);
        } else {
            DirectPackTFast1DStripA<CHECK_EXTREME>(gm, t, ub, col0, padCols, validCols, cachedLdA, localExtreme);
        }
        if (task + aivNum < packTasks) {
            SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
            SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
        }
    }
    return localExtreme;
}

__aicore__ inline void LoadAndTransposeDirect5HD(
    const GlobalTensor<float>& inGm, const LocalTensor<float>& ub, uint32_t col0, uint32_t validCols, uint32_t padCols,
    uint32_t k, uint32_t kWrite, uint32_t ld, uint32_t rawStride, uint8_t rep, uint16_t dstRepStride,
    uint16_t srcRepStride)
{
    constexpr uint32_t ROW_STRIDE = 64U;
    LocalTensor<float> raw = ub[0U];
    LocalTensor<float> re = ub[2048U];
    LocalTensor<float> im = ub[4096U];
    LoadTransPackRawTile(raw, inGm, col0, validCols, padCols, 0U, k, ld, rawStride);

    const uint64_t rawBase = reinterpret_cast<uint64_t>(raw.GetPhyAddr());
    const uint64_t reBase = reinterpret_cast<uint64_t>(re.GetPhyAddr());
    const uint64_t imBase = reinterpret_cast<uint64_t>(im.GetPhyAddr());
    uint64_t srcList[16];
    uint64_t dstList[16];
    for (uint32_t g = 0U; g < padCols; g += 16U) {
        for (uint32_t c = 0U; c < 16U; ++c) {
            srcList[c] = (g + c < padCols) ? (rawBase + (g + c) * rawStride * sizeof(float)) : rawBase;
        }
        for (uint32_t lane = 0U; lane < 8U; ++lane) {
            const uint32_t r = lane >> 1U;
            const uint64_t planeBase = ((lane & 1U) == 0U) ? reBase : imBase;
            dstList[2U * lane] = planeBase + (r * ROW_STRIDE + g) * sizeof(float);
            dstList[2U * lane + 1U] = planeBase + (r * ROW_STRIDE + g + 8U) * sizeof(float);
        }
        TransDataTo5HDParams p5hd(false, false, rep, dstRepStride, srcRepStride);
        TransDataTo5HD<float>(dstList, srcList, p5hd);
    }
    PipeBarrier<PIPE_V>();
    if (kWrite > k) {
        const uint32_t extraElems = (kWrite - k) * ROW_STRIDE;
        Duplicate(re[k * ROW_STRIDE], 0.0F, extraElems);
        Duplicate(im[k * ROW_STRIDE], 0.0F, extraElems);
        PipeBarrier<PIPE_V>();
    }
}

__aicore__ inline void StoreDirect5HDPairRows(
    const GlobalTensor<float>& dstGm, uint64_t dstColOff, uint32_t rowStride, const LocalTensor<float>& evenBuf,
    const LocalTensor<float>& oddBuf, uint32_t ubRowStride, uint32_t padFloats, uint32_t kWrite)
{
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    const uint64_t dstGapBytes = (static_cast<uint64_t>(rowStride) * 2U - padFloats) * sizeof(float);
    if (kWrite > 1U && dstGapBytes <= MAX_2D_SRC_STRIDE) {
        DataCopyExtParams outP{
            static_cast<uint16_t>(kWrite), padFloats * static_cast<uint32_t>(sizeof(float)),
            (ubRowStride - padFloats) / 8U, static_cast<uint32_t>(dstGapBytes), 0U};
        DataCopyPad(dstGm[dstColOff], evenBuf, outP);
        DataCopyPad(dstGm[rowStride + dstColOff], oddBuf, outP);
        return;
    }
    DataCopyExtParams outP{1U, padFloats * static_cast<uint32_t>(sizeof(float)), 0U, 0U, 0U};
    for (uint32_t p = 0U; p < kWrite; ++p) {
        const uint64_t pLo = static_cast<uint64_t>(2U * p) * rowStride + dstColOff;
        DataCopyPad(dstGm[pLo], evenBuf[p * ubRowStride], outP);
        DataCopyPad(dstGm[pLo + rowStride], oddBuf[p * ubRowStride], outP);
    }
}

__aicore__ inline void StoreDirect5HDStrip(
    const DirectPackGm& gm, const CsyrkxDirectFixpipeTilingData& t, const LocalTensor<float>& ub, uint32_t col0,
    uint32_t padCols, uint32_t kWrite, bool isB)
{
    constexpr uint32_t ROW_STRIDE = 64U;
    LocalTensor<float> re = ub[2048U];
    LocalTensor<float> im = ub[4096U];
    if (isB) {
        ApplyAlphaInPlacePair(re, im, ub[20480U], ub[22528U], ub[24576U], ub[26624U], kWrite * ROW_STRIDE, t.alphaRe,
                              t.alphaIm);
        StoreDirect5HDPairRows(gm.bPackGm, col0, t.nPad, re, im, ROW_STRIDE, padCols, kWrite);
        return;
    }

    LocalTensor<float> negIm = ub[6144U];
    LocalTensor<float> rowEven = ub[8192U];
    LocalTensor<float> rowOdd = ub[12288U];
    if (t.scaleDown != 1.0F) {
        Muls(re, re, t.scaleDown, t.k * ROW_STRIDE);
        Muls(im, im, t.scaleDown, t.k * ROW_STRIDE);
        PipeBarrier<PIPE_V>();
    }
    Muls(negIm, im, -1.0F, kWrite * ROW_STRIDE);
    PipeBarrier<PIPE_V>();
    InterleavePlanes5HD(rowEven, ub[16384U], re, im, kWrite * ROW_STRIDE);
    InterleavePlanes5HD(rowOdd, ub[16384U], negIm, re, kWrite * ROW_STRIDE);
    StoreDirect5HDPairRows(
        gm.aPackGm, static_cast<uint64_t>(col0) * cblas3::COMPLEX_ELENUM, t.n2Pad, rowEven, rowOdd, ROW_STRIDE * 2U,
        padCols * cblas3::COMPLEX_ELENUM, kWrite);
}

template <bool CHECK_EXTREME>
__aicore__ inline bool DirectFixpipePackT5HDBody(
    GM_ADDR a, GM_ADDR b, GM_ADDR aPacked, GM_ADDR bPacked, const CsyrkxDirectFixpipeTilingData& t,
    uint32_t aivIdx, uint32_t aivNum, const LocalTensor<float>& ub)
{
    DirectPackGm gm;
    BindDirectPackGm(gm, a, b, aPacked, bPacked);
    constexpr uint32_t STRIP_COLS = 32U;
    constexpr uint32_t ROW_STRIDE = 64U;
    const uint32_t kWrite = t.kSlice / 2U;
    const uint32_t kBlock = cblas3::AlignUpU(t.k, 4U);
    const uint32_t rawStride = kBlock * cblas3::COMPLEX_ELENUM;
    const uint8_t rep = static_cast<uint8_t>(kBlock / 4U);
    const uint16_t dstRepStride = (rep == 1U) ? 0U : 32U;
    const uint16_t srcRepStride = (rep == 1U) ? 0U : 1U;
    const uint32_t nStripsA = cblas3::CeilDivU(t.n2Pad / 2U, STRIP_COLS);
    const uint32_t totalTasks = nStripsA + cblas3::CeilDivU(t.nPad, STRIP_COLS);
    bool localExtreme = false;

    for (uint32_t task = aivIdx; task < totalTasks; task += aivNum) {
        const bool isB = (task >= nStripsA);
        const uint32_t col0 = (isB ? (task - nStripsA) : task) * STRIP_COLS;
        const uint32_t limitCols = isB ? t.nPad : (t.n2Pad / 2U);
        const uint32_t padCols = (col0 + STRIP_COLS > limitCols) ? (limitCols - col0) : STRIP_COLS;
        const uint32_t validCols = (col0 < t.n) ? ((col0 + padCols > t.n) ? (t.n - col0) : padCols) : 0U;

        LoadAndTransposeDirect5HD(
            isB ? gm.bGm : gm.aGm, ub, col0, validCols, padCols, t.k, kWrite, isB ? t.ldb : t.lda, rawStride, rep,
            dstRepStride, srcRepStride);
        if constexpr (CHECK_EXTREME) {
            if (validCols > 0U) {
                CheckExtremeBuffer(ub[2048U], ub[36864U], ub[40960U], t.k * ROW_STRIDE, 1.0e16F, localExtreme);
                CheckExtremeBuffer(ub[4096U], ub[36864U], ub[40960U], t.k * ROW_STRIDE, 1.0e16F, localExtreme);
            }
        }
        StoreDirect5HDStrip(gm, t, ub, col0, padCols, kWrite, isB);
        if (task + aivNum < totalTasks) {
            SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
            SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        }
    }
    return localExtreme;
}
} // namespace csyrkx_arch22
