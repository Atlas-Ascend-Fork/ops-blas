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
 * \file csyrkx_dd_vec.h
 * \brief Vector double-float accumulation, fast reduce-max, and single-pair DD extreme fallback for arch22.
 */

#pragma once

#include "csyrkx_dd_math.h"

namespace csyrkx_arch22 {
__aicore__ inline void VecKnuthTwoSumAdd(
    const LocalTensor<float>& accHi, const LocalTensor<float>& accLo, const LocalTensor<float>& p,
    const LocalTensor<float>& pe, const LocalTensor<float>& aHi, const LocalTensor<float>& t0,
    const LocalTensor<float>& t1, uint32_t len)
{
    Add(t0, accHi, p, len);
    PipeBarrier<PIPE_V>();
    Sub(t1, t0, accHi, len);
    PipeBarrier<PIPE_V>();
    Sub(aHi, t0, t1, len);
    Sub(t1, p, t1, len);
    PipeBarrier<PIPE_V>();
    Sub(aHi, accHi, aHi, len);
    PipeBarrier<PIPE_V>();
    Add(aHi, aHi, t1, len);
    PipeBarrier<PIPE_V>();
    Add(aHi, aHi, pe, len);
    Adds(accHi, t0, 0.0F, len);
    PipeBarrier<PIPE_V>();
    Add(accLo, accLo, aHi, len);
    PipeBarrier<PIPE_V>();
}

// Vectorized Dekker TwoProd + Knuth TwoSum accumulation into (accHi, accLo) for normal inputs (|a|,|b| <= 1e15).
__aicore__ inline void VecTwoProdAccumulate(
    const LocalTensor<float>& accHi, const LocalTensor<float>& accLo, const LocalTensor<float>& a,
    const LocalTensor<float>& b, const LocalTensor<float>& aHi, const LocalTensor<float>& aLo,
    const LocalTensor<float>& bHi, const LocalTensor<float>& bLo, const LocalTensor<float>& p,
    const LocalTensor<float>& pe, const LocalTensor<float>& t0, const LocalTensor<float>& t1, uint32_t len,
    bool negate)
{
    Muls(t0, a, 4097.0F, len);
    Muls(t1, b, 4097.0F, len);
    PipeBarrier<PIPE_V>();
    Sub(aLo, t0, a, len);
    Sub(bLo, t1, b, len);
    PipeBarrier<PIPE_V>();
    Sub(aHi, t0, aLo, len);
    Sub(bHi, t1, bLo, len);
    PipeBarrier<PIPE_V>();
    Sub(aLo, a, aHi, len);
    Sub(bLo, b, bHi, len);
    PipeBarrier<PIPE_V>();

    Mul(p, a, b, len);
    Mul(t0, aHi, bHi, len);
    PipeBarrier<PIPE_V>();
    Sub(pe, t0, p, len);
    Mul(t0, aHi, bLo, len);
    Mul(t1, aLo, bHi, len);
    PipeBarrier<PIPE_V>();
    Add(pe, pe, t0, len);
    Mul(t0, aLo, bLo, len);
    PipeBarrier<PIPE_V>();
    Add(pe, pe, t1, len);
    PipeBarrier<PIPE_V>();
    Add(pe, pe, t0, len);
    PipeBarrier<PIPE_V>();
    if (negate) {
        Muls(p, p, -1.0F, len);
        Muls(pe, pe, -1.0F, len);
        PipeBarrier<PIPE_V>();
    }
    VecKnuthTwoSumAdd(accHi, accLo, p, pe, aHi, t0, t1, len);
}

// Vectorized pairwise double-float fold: (hi[0..half-1], lo[0..half-1]) += (hi[half..2*half-1], lo[half..2*half-1]).
__aicore__ inline void VecDDAddHalf(
    const LocalTensor<float>& hi, const LocalTensor<float>& lo, const LocalTensor<float>& t0,
    const LocalTensor<float>& t1, const LocalTensor<float>& t2, uint32_t half)
{
    Add(t0, hi, hi[half], half);
    PipeBarrier<PIPE_V>();
    Sub(t1, t0, hi, half);
    PipeBarrier<PIPE_V>();
    Sub(t2, t0, t1, half);
    Sub(t1, hi[half], t1, half);
    PipeBarrier<PIPE_V>();
    Sub(t2, hi, t2, half);
    PipeBarrier<PIPE_V>();
    Add(t2, t2, t1, half);
    Add(t1, lo, lo[half], half);
    PipeBarrier<PIPE_V>();
    Add(lo, t1, t2, half);
    Adds(hi, t0, 0.0F, half);
    PipeBarrier<PIPE_V>();
}

// 2-level WholeReduce{Max,Sum} for non-negative float vector of length count <= 8192.
// work must hold >= 128 floats; dst must hold >= 24 floats (32B-aligned slots 0, 8, 16).
template <bool IS_SUM>
__aicore__ inline void WholeReduceOp(
    const LocalTensor<float>& dst, const LocalTensor<float>& src, uint64_t mask, uint8_t repeatTimes)
{
    if constexpr (IS_SUM) {
        WholeReduceSum(dst, src, mask, repeatTimes, 1U, 1U, 8U);
    } else {
        WholeReduceMax(dst, src, mask, repeatTimes, 1U, 1U, 8U, ReduceOrder::ORDER_ONLY_VALUE);
    }
}

template <bool IS_SUM>
__aicore__ inline void FastReduceAbsToSlots(
    const LocalTensor<float>& dst, const LocalTensor<float>& srcAbs, const LocalTensor<float>& work, uint32_t count)
{
    const uint32_t fullReps = count >> 6U;
    const uint32_t rem = count & 63U;
    if (fullReps == 0U) {
        WholeReduceOp<IS_SUM>(dst, srcAbs, static_cast<uint64_t>(rem), 1U);
        return;
    }
    WholeReduceOp<IS_SUM>(work, srcAbs, 64ULL, static_cast<uint8_t>(fullReps));
    if (rem > 0U) {
        WholeReduceOp<IS_SUM>(dst[16U], srcAbs[fullReps * 64U], static_cast<uint64_t>(rem), 1U);
    }
    PipeBarrier<PIPE_V>();
    if (fullReps <= 64U) {
        WholeReduceOp<IS_SUM>(dst, work, static_cast<uint64_t>(fullReps), 1U);
    } else {
        WholeReduceOp<IS_SUM>(dst, work, 64ULL, 1U);
        WholeReduceOp<IS_SUM>(dst[8U], work[64U], static_cast<uint64_t>(fullReps - 64U), 1U);
    }
}

__aicore__ inline void FastReduceMaxAbsToSlots(
    const LocalTensor<float>& dst, const LocalTensor<float>& srcAbs, const LocalTensor<float>& work, uint32_t count)
{
    FastReduceAbsToSlots<false>(dst, srcAbs, work, count);
}

__aicore__ inline void FastReduceSumAbsToSlots(
    const LocalTensor<float>& dst, const LocalTensor<float>& srcAbs, const LocalTensor<float>& work, uint32_t count)
{
    FastReduceAbsToSlots<true>(dst, srcAbs, work, count);
}

__aicore__ inline float ReadFastReduceMaxSlots(const LocalTensor<float>& dst, uint32_t count)
{
    const uint32_t fullReps = count >> 6U;
    const uint32_t rem = count & 63U;
    float m = dst.GetValue(0U);
    if (fullReps > 64U) {
        const float m1 = dst.GetValue(8U);
        if (!(m1 <= m)) {
            m = m1;
        }
    }
    if (fullReps > 0U && rem > 0U) {
        const float m2 = dst.GetValue(16U);
        if (!(m2 <= m)) {
            m = m2;
        }
    }
    return m;
}

__aicore__ inline float ReadFastReduceSumSlots(const LocalTensor<float>& dst, uint32_t count)
{
    const uint32_t fullReps = count >> 6U;
    const uint32_t rem = count & 63U;
    float s = dst.GetValue(0U);
    if (fullReps > 64U) {
        s += dst.GetValue(8U);
    }
    if (fullReps > 0U && rem > 0U) {
        s += dst.GetValue(16U);
    }
    return s;
}

// High-precision 48-bit 5-bucket double-float single (row, col) dot product returning (outRe, outIm).
// Uses EVENT_ID2 so callers with active EVENT_ID0/EVENT_ID1 ping-pong MTE2 have zero event conflict.
static __attribute__((noinline, unused)) __aicore__ void ComputePairExtremeDDValue(
    const GlobalTensor<float>& aGm, const GlobalTensor<float>& bGm, const LocalTensor<float>& aBuf,
    const LocalTensor<float>& bBuf, uint32_t row, uint32_t col, const CsyrkxDirectTilingData& t, bool applyBeta,
    float cRe, float cIm, float& outRe, float& outIm)
{
    const DataCopyPadExtParams<float> noPad{false, 0U, 0U, 0.0F};
    BucketedComplexDD acc;
    acc.Init();
    constexpr uint32_t K_STEP = 64U;
    const bool isTrans = (t.isTrans != 0U);
    for (uint32_t k0 = 0U; k0 < t.k; k0 += K_STEP) {
        const uint32_t len = (k0 + K_STEP > t.k) ? (t.k - k0) : K_STEP;
        if (isTrans) {
            const uint32_t bytes = len * cblas3::COMPLEX_ELENUM * static_cast<uint32_t>(sizeof(float));
            DataCopyExtParams pP{1U, bytes, 0U, 0U, 0U};
            const uint64_t aOff = (static_cast<uint64_t>(row) * t.lda + k0) * cblas3::COMPLEX_ELENUM;
            const uint64_t bOff = (static_cast<uint64_t>(col) * t.ldb + k0) * cblas3::COMPLEX_ELENUM;
            DataCopyPad(aBuf, aGm[aOff], pP, noPad);
            DataCopyPad(bBuf, bGm[bOff], pP, noPad);
        } else {
            DataCopyExtParams oneP{1U, 2U * static_cast<uint32_t>(sizeof(float)), 0U, 0U, 0U};
            for (uint32_t p = 0U; p < len; ++p) {
                const uint64_t aOff = (static_cast<uint64_t>(k0 + p) * t.lda + row) * cblas3::COMPLEX_ELENUM;
                const uint64_t bOff = (static_cast<uint64_t>(k0 + p) * t.ldb + col) * cblas3::COMPLEX_ELENUM;
                DataCopyPad(aBuf[p * 8U], aGm[aOff], oneP, noPad);
                DataCopyPad(bBuf[p * 8U], bGm[bOff], oneP, noPad);
            }
        }
        SetFlag<HardEvent::MTE2_S>(EVENT_ID2);
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID2);
        for (uint32_t p = 0U; p < len; ++p) {
            const uint32_t idx = isTrans ? (p * 2U) : (p * 8U);
            acc.AddProduct(
                aBuf.GetValue(idx), aBuf.GetValue(idx + 1U), bBuf.GetValue(idx), bBuf.GetValue(idx + 1U));
        }
        SetFlag<HardEvent::S_MTE2>(EVENT_ID2);
        WaitFlag<HardEvent::S_MTE2>(EVENT_ID2);
    }

    float sReHi = 0.0F;
    float sReLo = 0.0F;
    float sImHi = 0.0F;
    float sImLo = 0.0F;
    int32_t expRe = 0;
    int32_t expIm = 0;
    acc.ReduceToDD(sReHi, sReLo, expRe, sImHi, sImLo, expIm);

    FinalizeComplexDD(
        sReHi, sReLo, expRe, sImHi, sImLo, expIm, t.alphaRe, t.alphaIm, applyBeta, t.betaRe, t.betaIm, cRe, cIm, outRe,
        outIm);
}
} // namespace csyrkx_arch22
