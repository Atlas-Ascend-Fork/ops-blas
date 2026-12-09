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
 * \file csyrkx_dd_math.h
 * \brief Shared kernel constants and pure-FP32 48-bit double-float scalar arithmetic for arch22.
 */

#pragma once

#include "kernel_operator.h"
#include "common/helper/complex_blas3_arch22.h"
#include "common/helper/cube_load_params_arch22.h"
#include "csyrkx_kernel.h"
#include "csyrkx_tiling_data.h"

namespace csyrkx_arch22 {
using namespace AscendC;

constexpr uint32_t COMBINE_CHUNK = 2048U;
static_assert(COMBINE_CHUNK % cblas3::ELENUM_REPEAT_FP32 == 0U, "COMBINE_CHUNK must align to fp32 repeat");

constexpr uint32_t PACK_T_BUF = 2048U;
static_assert(PACK_T_BUF % cblas3::ELENUM_REPEAT_FP32 == 0U, "PACK_T_BUF must align to fp32 repeat");

constexpr uint32_t MIX_BATCH_COLS = 16U;
constexpr uint32_t MIX_BATCH_ELEMS = MIX_BATCH_COLS * CBLAS3_TILE_N; // 2048 floats
static_assert(MIX_BATCH_ELEMS == COMBINE_CHUNK, "MIX_BATCH_ELEMS must match COMBINE_CHUNK");
constexpr uint16_t MIX_DATA_FLAG_BASE = 4U;      // flags 4, 5 (AIC -> AIV)
constexpr uint16_t MIX_ACK_FLAG_BASE = 6U;       // flags 6, 7 (AIV -> AIC)
constexpr uint16_t MIX_P0_AIV_BARRIER_FLAG = 10U; // mode 0: all-AIV Phase 0 barrier
constexpr uint16_t MIX_P0_READY_FLAG = 11U;       // mode 2: AIV -> AIC Phase 0 ready
constexpr uint32_t MIX_UB_FLOATS = 42496U;        // 166 KiB shared UB slab (disjoint stage[2] + cOut[2] / wide shift)

constexpr uint32_t TINY_MAX_N = 96U;
constexpr uint32_t TINY_MAX_K = 64U;
constexpr uint32_t TINY_N_PAD = 192U;     // 96 * 2 floats (32B aligned)
constexpr uint32_t TINY_K_PAD = 128U;     // 64 * 2 floats (32B aligned)
constexpr uint32_t TINY_AR_STRIDE = 128U; // AlignUp(96, 64) for level-0 mask=64 Axpy

constexpr uint32_t SKINNY_DOT_CHUNK = 1024U;
constexpr uint32_t SKINNY_N_K_CHUNK = 128U;
constexpr uint32_t SKINNY_N_PAD_FLOATS = 64U; // AlignUp(32 * 2, 8)
constexpr uint32_t MAX_2D_SRC_STRIDE = 65535U;

// ============================================================================
//  Pure-FP32 48-bit Dekker/Knuth Double-Float + Exact Exponent-80 Arithmetic
//  (Matches complex128 golden to ~0 ULP across FLT_MIN..FLT_MAX without double)
// ============================================================================
__aicore__ inline bool IsFiniteF32(float x)
{
    return (x <= 3.4028234663852886e+38F) && (x >= -3.4028234663852886e+38F);
}

__aicore__ inline float FabsF32(float x)
{
    return (x < 0.0F) ? -x : x;
}

__aicore__ inline void FloatTwoSum(float a, float b, float& s, float& e)
{
    s = a + b;
    if (!IsFiniteF32(s)) {
        e = 0.0F;
        return;
    }
    const float v = s - a;
    e = (a - (s - v)) + (b - v);
}

__aicore__ inline void FloatSplit(float a, float& hi, float& lo)
{
    const float c = 4097.0F * a;
    const float big = c - a;
    hi = c - big;
    lo = a - hi;
}

__aicore__ inline void FloatTwoProd(float a, float b, float& p, float& e)
{
    p = a * b;
    if (!IsFiniteF32(p) || p == 0.0F) {
        e = 0.0F;
        return;
    }
    float aHi = 0.0F;
    float aLo = 0.0F;
    float bHi = 0.0F;
    float bLo = 0.0F;
    FloatSplit(a, aHi, aLo);
    FloatSplit(b, bHi, bLo);
    e = ((aHi * bHi - p) + aHi * bLo + aLo * bHi) + aLo * bLo;
}

__aicore__ inline void FloatDDAdd(float& hi, float& lo, float p, float pe)
{
    if (!IsFiniteF32(hi) || !IsFiniteF32(p)) {
        hi = hi + p;
        lo = 0.0F;
        return;
    }
    float s = 0.0F;
    float e = 0.0F;
    FloatTwoSum(hi, p, s, e);
    if (!IsFiniteF32(s)) {
        hi = s;
        lo = 0.0F;
        return;
    }
    const float t = (lo + pe) + e;
    FloatTwoSum(s, t, hi, lo);
}

__aicore__ inline void PickPower2Scale(float mx, float& fwd, float& inv)
{
    constexpr float SCALE_DN = 8.271806125530277e-25F;  // 2^-80
    constexpr float SCALE_UP = 1.2089258196146292e+24F; // 2^+80
    if (IsFiniteF32(mx) && mx > 1.0e14F) {
        fwd = SCALE_DN;
        inv = SCALE_UP;
    } else if (mx > 0.0F && mx < 1.0e-14F) {
        fwd = SCALE_UP;
        inv = SCALE_DN;
    } else {
        fwd = 1.0F;
        inv = 1.0F;
    }
}

__aicore__ inline void PickPower2ScaleExp(float mx, float& fwd, int32_t& expShift)
{
    constexpr float SCALE_DN = 8.271806125530277e-25F;  // 2^-80
    constexpr float SCALE_UP = 1.2089258196146292e+24F; // 2^+80
    if (IsFiniteF32(mx) && mx > 1.0e14F) {
        fwd = SCALE_DN;
        expShift = 80;
    } else if (mx > 0.0F && mx < 1.0e-14F) {
        fwd = SCALE_UP;
        expShift = -80;
    } else {
        fwd = 1.0F;
        expShift = 0;
    }
}

__aicore__ inline float ScalePow80(float x, int32_t expShift)
{
    constexpr float SCALE_DN = 8.271806125530277e-25F;  // 2^-80
    constexpr float SCALE_UP = 1.2089258196146292e+24F; // 2^+80
    float v = x;
    int32_t e = expShift;
    while (e >= 80) {
        v *= SCALE_UP;
        e -= 80;
    }
    while (e <= -80) {
        v *= SCALE_DN;
        e += 80;
    }
    return v;
}

__aicore__ inline void NormalizeDDExp(float& hi, float& lo, int32_t& expShift)
{
    if (!IsFiniteF32(hi) || (hi == 0.0F && lo == 0.0F)) {
        return;
    }
    for (int32_t iter = 0; iter < 3; ++iter) {
        float fwd = 1.0F;
        int32_t de = 0;
        PickPower2ScaleExp(FabsF32(hi), fwd, de);
        if (de == 0) {
            break;
        }
        hi *= fwd;
        lo *= fwd;
        expShift += de;
    }
}

__aicore__ inline void AddDDExp(
    float& aHi, float& aLo, int32_t& expA, float bHi, float bLo, int32_t expB)
{
    if (!IsFiniteF32(aHi) || !IsFiniteF32(bHi)) {
        aHi = ScalePow80(aHi, expA) + ScalePow80(bHi, expB);
        aLo = 0.0F;
        expA = 0;
        return;
    }
    if (bHi == 0.0F && bLo == 0.0F) {
        return;
    }
    if (aHi == 0.0F && aLo == 0.0F) {
        aHi = bHi;
        aLo = bLo;
        expA = expB;
        return;
    }
    NormalizeDDExp(aHi, aLo, expA);
    NormalizeDDExp(bHi, bLo, expB);
    if (expB > expA) {
        const float tH = aHi;
        const float tL = aLo;
        const int32_t tE = expA;
        aHi = bHi;
        aLo = bLo;
        expA = expB;
        bHi = tH;
        bLo = tL;
        expB = tE;
    }
    const int32_t diff = expA - expB;
    if (diff >= 160) {
        return;
    }
    if (diff == 80) {
        constexpr float SCALE_DN = 8.271806125530277e-25F;
        bHi *= SCALE_DN;
        bLo *= SCALE_DN;
    }
    FloatDDAdd(aHi, aLo, bHi, bLo);
    NormalizeDDExp(aHi, aLo, expA);
}

__aicore__ inline void AddRealProdToBuckets(float x, float y, float (&hi)[5], float (&lo)[5])
{
    if (x == 0.0F || y == 0.0F) {
        return;
    }
    float sx = 1.0F;
    float sy = 1.0F;
    int32_t ex = 0;
    int32_t ey = 0;
    PickPower2ScaleExp(FabsF32(x), sx, ex);
    PickPower2ScaleExp(FabsF32(y), sy, ey);
    const int32_t bIdx = 2 + (ex + ey) / 80; // 0..4
    float p = 0.0F;
    float e = 0.0F;
    FloatTwoProd(x * sx, y * sy, p, e);
    FloatDDAdd(hi[bIdx], lo[bIdx], p, e);
}

// 5-bucket exponent-tracked complex double-float accumulator (buckets: -160, -80, 0, +80, +160).
struct BucketedComplexDD {
    float reHi[5];
    float reLo[5];
    float imHi[5];
    float imLo[5];
    bool hasNonFiniteRe;
    bool hasNonFiniteIm;
    float nonFiniteRe;
    float nonFiniteIm;

    __aicore__ inline void Init()
    {
        for (int32_t b = 0; b < 5; ++b) {
            reHi[b] = 0.0F;
            reLo[b] = 0.0F;
            imHi[b] = 0.0F;
            imLo[b] = 0.0F;
        }
        hasNonFiniteRe = false;
        hasNonFiniteIm = false;
        nonFiniteRe = 0.0F;
        nonFiniteIm = 0.0F;
    }

    __aicore__ inline void AddProduct(float ar, float ai, float br, float bi)
    {
        if (!IsFiniteF32(ar) || !IsFiniteF32(ai) || !IsFiniteF32(br) || !IsFiniteF32(bi)) {
            const float pr = ar * br - ai * bi;
            const float pi = ar * bi + ai * br;
            if (!IsFiniteF32(pr)) {
                hasNonFiniteRe = true;
                nonFiniteRe += pr;
            } else {
                FloatDDAdd(reHi[2], reLo[2], pr, 0.0F);
            }
            if (!IsFiniteF32(pi)) {
                hasNonFiniteIm = true;
                nonFiniteIm += pi;
            } else {
                FloatDDAdd(imHi[2], imLo[2], pi, 0.0F);
            }
            return;
        }
        AddRealProdToBuckets(ar, br, reHi, reLo);
        AddRealProdToBuckets(-ai, bi, reHi, reLo);
        AddRealProdToBuckets(ar, bi, imHi, imLo);
        AddRealProdToBuckets(ai, br, imHi, imLo);
    }

    __aicore__ inline void ReduceToDD(
        float& sReHi, float& sReLo, int32_t& expRe, float& sImHi, float& sImLo, int32_t& expIm) const
    {
        sReHi = 0.0F;
        sReLo = 0.0F;
        expRe = 0;
        sImHi = 0.0F;
        sImLo = 0.0F;
        expIm = 0;
        for (int32_t b = 4; b >= 0; --b) {
            const int32_t be = (b - 2) * 80;
            AddDDExp(sReHi, sReLo, expRe, reHi[b], reLo[b], be);
            AddDDExp(sImHi, sImLo, expIm, imHi[b], imLo[b], be);
        }
        if (hasNonFiniteRe) {
            sReHi = ScalePow80(sReHi, expRe) + nonFiniteRe;
            sReLo = 0.0F;
            expRe = 0;
        }
        if (hasNonFiniteIm) {
            sImHi = ScalePow80(sImHi, expIm) + nonFiniteIm;
            sImLo = 0.0F;
            expIm = 0;
        }
    }
};

__aicore__ inline void AddScaledDDProd(
    float scalar, float ddHi, float ddLo, int32_t expDd, float& accHi, float& accLo, int32_t& expAcc)
{
    if (scalar == 0.0F) {
        return;
    }
    if (!IsFiniteF32(scalar) || !IsFiniteF32(ddHi)) {
        AddDDExp(accHi, accLo, expAcc, scalar * ScalePow80(ddHi, expDd), 0.0F, 0);
        return;
    }
    if (ddHi == 0.0F && ddLo == 0.0F) {
        return;
    }
    float s = 1.0F;
    int32_t eS = 0;
    PickPower2ScaleExp(FabsF32(scalar), s, eS);
    const float sc = scalar * s;
    float p = 0.0F;
    float e = 0.0F;
    FloatTwoProd(sc, ddHi, p, e);
    FloatDDAdd(p, e, sc * ddLo, 0.0F);
    AddDDExp(accHi, accLo, expAcc, p, e, expDd + eS);
}

__aicore__ inline void AddScaledRealProd(
    float x, float y, float& accHi, float& accLo, int32_t& expAcc)
{
    if ((x == 0.0F && IsFiniteF32(y)) || (y == 0.0F && IsFiniteF32(x))) {
        return;
    }
    if (!IsFiniteF32(x) || !IsFiniteF32(y)) {
        AddDDExp(accHi, accLo, expAcc, x * y, 0.0F, 0);
        return;
    }
    float sx = 1.0F;
    float sy = 1.0F;
    int32_t ex = 0;
    int32_t ey = 0;
    PickPower2ScaleExp(FabsF32(x), sx, ex);
    PickPower2ScaleExp(FabsF32(y), sy, ey);
    float p = 0.0F;
    float e = 0.0F;
    FloatTwoProd(x * sx, y * sy, p, e);
    AddDDExp(accHi, accLo, expAcc, p, e, ex + ey);
}

__aicore__ inline void AddAlphaTermDD(
    float sumReHi, float sumReLo, int32_t expSumRe, float sumImHi, float sumImLo, int32_t expSumIm,
    float alphaRe, float alphaIm, float& t1ReHi, float& t1ReLo, int32_t& exp1Re,
    float& t1ImHi, float& t1ImLo, int32_t& exp1Im)
{
    if (alphaRe == 0.0F && alphaIm == 0.0F) {
        return;
    }
    NormalizeDDExp(sumReHi, sumReLo, expSumRe);
    NormalizeDDExp(sumImHi, sumImLo, expSumIm);
    AddScaledDDProd(alphaRe, sumReHi, sumReLo, expSumRe, t1ReHi, t1ReLo, exp1Re);
    AddScaledDDProd(-alphaIm, sumImHi, sumImLo, expSumIm, t1ReHi, t1ReLo, exp1Re);
    AddScaledDDProd(alphaRe, sumImHi, sumImLo, expSumIm, t1ImHi, t1ImLo, exp1Im);
    AddScaledDDProd(alphaIm, sumReHi, sumReLo, expSumRe, t1ImHi, t1ImLo, exp1Im);
}

__aicore__ inline void AddBetaTermDD(
    float betaRe, float betaIm, float cRe, float cIm,
    float& t1ReHi, float& t1ReLo, int32_t& exp1Re, float& t1ImHi, float& t1ImLo, int32_t& exp1Im)
{
    if (betaRe == 0.0F && betaIm == 0.0F) {
        return;
    }
    float bReHi = 0.0F;
    float bReLo = 0.0F;
    int32_t expBRe = 0;
    float bImHi = 0.0F;
    float bImLo = 0.0F;
    int32_t expBIm = 0;
    AddScaledRealProd(betaRe, cRe, bReHi, bReLo, expBRe);
    AddScaledRealProd(-betaIm, cIm, bReHi, bReLo, expBRe);
    AddScaledRealProd(betaRe, cIm, bImHi, bImLo, expBIm);
    AddScaledRealProd(betaIm, cRe, bImHi, bImLo, expBIm);
    AddDDExp(t1ReHi, t1ReLo, exp1Re, bReHi, bReLo, expBRe);
    AddDDExp(t1ImHi, t1ImLo, exp1Im, bImHi, bImLo, expBIm);
}

__aicore__ inline void FinalizeComplexDD(
    float sumReHi, float sumReLo, int32_t expSumRe, float sumImHi, float sumImLo, int32_t expSumIm,
    float alphaRe, float alphaIm, bool applyBeta, float betaRe, float betaIm, float cRe, float cIm,
    float& outRe, float& outIm)
{
    float t1ReHi = 0.0F;
    float t1ReLo = 0.0F;
    int32_t exp1Re = 0;
    float t1ImHi = 0.0F;
    float t1ImLo = 0.0F;
    int32_t exp1Im = 0;
    AddAlphaTermDD(
        sumReHi, sumReLo, expSumRe, sumImHi, sumImLo, expSumIm, alphaRe, alphaIm,
        t1ReHi, t1ReLo, exp1Re, t1ImHi, t1ImLo, exp1Im);
    if (applyBeta) {
        AddBetaTermDD(betaRe, betaIm, cRe, cIm, t1ReHi, t1ReLo, exp1Re, t1ImHi, t1ImLo, exp1Im);
    }
    outRe = ScalePow80(t1ReHi + t1ReLo, exp1Re);
    outIm = ScalePow80(t1ImHi + t1ImLo, exp1Im);
}

} // namespace csyrkx_arch22
