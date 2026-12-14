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
 * \file csyrk_ex_kernel.cpp
 * \brief SIMT AIV kernels for aclblasCsyrkEx (arch35):
 *        - complex8i & complex64 deinterleave (and fused HF32 residual pass)
 *        - templated warp-parallel direct SIMT kernel for small n/k
 *        - beta-only triangle scale for k == 0 / alpha == 0
 */

#include <cstdint>
#include "acl/acl.h"
#include "kernel_operator.h"
#include "simt_api/asc_simt.h"
#define KERNEL_UTILS_LITE
#include "common/helper/kernel_utils.h"
#include "common/helper/kernel_constant.h"
#include "csyrk_ex_kernel.h"

using namespace AscendC;

constexpr uint32_t CSYRK_EX_DIRECT_TILE = 16U;
constexpr uint32_t CSYRK_EX_DIRECT_KTILE = 64U;
constexpr uint32_t CSYRK_EX_DIRECT_THREADS = CSYRK_EX_DIRECT_TILE * CSYRK_EX_DIRECT_TILE;
using ShortComplex = float __attribute__((ext_vector_type(2)));

__simt_callee__ __aicore__ inline float CsyrkExHf32Residual(float value)
{
    union {
        float value;
        uint32_t bits;
    } part{value};
    if ((part.bits & 0x7f800000U) == 0x7f800000U) {
        return 0.0f;
    }
    part.bits = (part.bits + 0xfffU + ((part.bits >> 13) & 1U)) & 0xffffe000U;
    return value - part.value;
}

template <typename SrcT, bool WithHf32Res>
__simt_vf__ __aicore__ LAUNCH_BOUND(SIMT_MAX_THREAD_NUM) inline void csyrk_ex_deinterleave_vf_t(
    __gm__ const SrcT* src, __gm__ float* dstRe, __gm__ float* dstIm, __gm__ float* dstReLow, __gm__ float* dstImLow,
    uint32_t nRows, uint32_t lda, uint32_t colLo, uint32_t cols, uint32_t outLdc)
{
    if (outLdc == 0U) {
        return;
    }
    const uint64_t total = static_cast<uint64_t>(cols) * outLdc;
    for (uint64_t t = threadIdx.x; t < total; t += blockDim.x) {
        const uint32_t j = colLo + static_cast<uint32_t>(t / outLdc);
        const uint32_t i = static_cast<uint32_t>(t % outLdc);
        const uint64_t dstOff = static_cast<uint64_t>(j) * outLdc + i;
        float re = 0.0f;
        float im = 0.0f;
        if (i < nRows) {
            const uint64_t srcOff = (static_cast<uint64_t>(j) * lda + i) * 2ULL;
            re = static_cast<float>(src[srcOff]);
            im = static_cast<float>(src[srcOff + 1ULL]);
        }
        dstRe[dstOff] = re;
        dstIm[dstOff] = im;
        if constexpr (WithHf32Res) {
            dstReLow[dstOff] = (i < nRows) ? CsyrkExHf32Residual(re) : 0.0f;
            dstImLow[dstOff] = (i < nRows) ? CsyrkExHf32Residual(im) : 0.0f;
        }
    }
}

__simt_vf__ __aicore__ LAUNCH_BOUND(SIMT_MAX_THREAD_NUM) inline void csyrk_ex_beta_scale_vf(
    __gm__ float* c, uint32_t n, uint32_t ldc, uint32_t isUpper, uint32_t isBetaZero, float betaR, float betaI,
    uint32_t blockIdx, uint32_t blockNum)
{
    const uint64_t totalTri = static_cast<uint64_t>(n) * (n + 1U) / 2ULL;
    const uint64_t stride = static_cast<uint64_t>(blockNum) * blockDim.x;
    for (uint64_t idx = static_cast<uint64_t>(blockIdx) * blockDim.x + threadIdx.x; idx < totalTri; idx += stride) {
        uint32_t lo = 0U;
        uint32_t hi = n;
        while (lo + 1U < hi) {
            uint32_t mid = lo + (hi - lo) / 2U;
            if (static_cast<uint64_t>(mid) * (mid + 1U) / 2ULL <= idx) {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        uint32_t j = lo;
        uint32_t i = static_cast<uint32_t>(idx - static_cast<uint64_t>(j) * (j + 1U) / 2ULL);
        uint32_t row = isUpper ? i : j;
        uint32_t col = isUpper ? j : i;
        uint64_t off = (static_cast<uint64_t>(col) * ldc + row) * 2ULL;
        if (isBetaZero != 0U) {
            c[off] = 0.0f;
            c[off + 1ULL] = 0.0f;
        } else {
            float cr = c[off];
            float ci = c[off + 1ULL];
            c[off] = betaR * cr - betaI * ci;
            c[off + 1ULL] = betaR * ci + betaI * cr;
        }
    }
}

__simt_callee__ __aicore__ __attribute__((always_inline)) void CsyrkExTriBlockRowCol(
    uint32_t blk, uint32_t G, uint32_t isUpper, uint32_t& bgRow, uint32_t& bgCol)
{
    uint32_t lo = 0U;
    uint32_t hi = G;
    while (lo + 1U < hi) {
        uint32_t mid = (lo + hi) >> 1;
        if (mid * (mid + 1U) / 2U <= blk) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    const uint32_t gA = static_cast<uint32_t>(blk - lo * (lo + 1U) / 2U);
    bgRow = (isUpper != 0U) ? gA : lo;
    bgCol = (isUpper != 0U) ? lo : gA;
}

template <bool IsInt8>
__simt_callee__ __aicore__ __attribute__((always_inline)) void CsyrkExReadElem(
    __gm__ const uint8_t* aRaw, uint64_t off, float& re, float& im)
{
    if constexpr (IsInt8) {
        __gm__ const int8_t* aI8 = reinterpret_cast<__gm__ const int8_t*>(aRaw);
        re = static_cast<float>(aI8[off * 2ULL]);
        im = static_cast<float>(aI8[off * 2ULL + 1ULL]);
    } else {
        __gm__ const ShortComplex* aVec = reinterpret_cast<__gm__ const ShortComplex*>(aRaw);
        const ShortComplex z = aVec[off];
        re = z[0];
        im = z[1];
    }
}

template <bool IsInt8>
__simt_callee__ __aicore__ __attribute__((always_inline)) void CsyrkExLoadDirectTile(
    __gm__ const uint8_t* aRaw, __ubuf__ float* dstRe, __ubuf__ float* dstIm, uint32_t rowBase, uint32_t k0,
    uint32_t kLen, uint32_t n, uint32_t lda, uint32_t isTransN)
{
    if (isTransN != 0U) {
        const uint32_t total = kLen * CSYRK_EX_DIRECT_TILE;
        for (uint32_t idx = threadIdx.x; idx < total; idx += CSYRK_EX_DIRECT_THREADS) {
            const uint32_t localRow = idx & (CSYRK_EX_DIRECT_TILE - 1U);
            const uint32_t row = rowBase + localRow;
            float re = 0.0f;
            float im = 0.0f;
            if (row < n) {
                CsyrkExReadElem<IsInt8>(aRaw, static_cast<uint64_t>(k0 + (idx >> 4)) * lda + row, re, im);
            }
            dstRe[idx] = re;
            dstIm[idx] = im;
        }
        return;
    }
    const uint32_t total = CSYRK_EX_DIRECT_TILE * CSYRK_EX_DIRECT_KTILE;
    for (uint32_t idx = threadIdx.x; idx < total; idx += CSYRK_EX_DIRECT_THREADS) {
        const uint32_t lp = idx & (CSYRK_EX_DIRECT_KTILE - 1U);
        const uint32_t localRow = idx >> 6;
        if (lp < kLen) {
            const uint32_t row = rowBase + localRow;
            float re = 0.0f;
            float im = 0.0f;
            if (row < n) {
                CsyrkExReadElem<IsInt8>(aRaw, static_cast<uint64_t>(row) * lda + (k0 + lp), re, im);
            }
            const uint32_t dstOff = lp * CSYRK_EX_DIRECT_TILE + localRow;
            dstRe[dstOff] = re;
            dstIm[dstOff] = im;
        }
    }
}

__simt_callee__ __aicore__ __attribute__((always_inline)) void CsyrkExDirectAccumTile(
    __ubuf__ const float* aRe, __ubuf__ const float* aIm, __ubuf__ const float* bRe, __ubuf__ const float* bIm,
    uint32_t localRow, uint32_t localCol, uint32_t kLen, float& sumR, float& sumI)
{
    uint32_t lp = 0U;
    const uint32_t kLen4 = kLen & ~3U;
    for (; lp < kLen4; lp += 4U) {
#pragma unroll
        for (uint32_t u = 0U; u < 4U; ++u) {
            const uint32_t base = (lp + u) * CSYRK_EX_DIRECT_TILE;
            const float ar = aRe[base + localRow];
            const float ai = aIm[base + localRow];
            const float br = bRe[base + localCol];
            const float bi = bIm[base + localCol];
            sumR += ar * br - ai * bi;
            sumI += ar * bi + ai * br;
        }
    }
    for (; lp < kLen; ++lp) {
        const uint32_t base = lp * CSYRK_EX_DIRECT_TILE;
        const float ar = aRe[base + localRow];
        const float ai = aIm[base + localRow];
        const float br = bRe[base + localCol];
        const float bi = bIm[base + localCol];
        sumR += ar * br - ai * bi;
        sumI += ar * bi + ai * br;
    }
}

__simt_callee__ __aicore__ __attribute__((always_inline)) void CsyrkExDirectWriteC(
    __gm__ ShortComplex* cVec, uint64_t cIdx, float sumR, float sumI, float alphaR, float alphaI, float betaR,
    float betaI, bool betaZero, bool betaOne)
{
    float outR = alphaR * sumR - alphaI * sumI;
    float outI = alphaR * sumI + alphaI * sumR;
    if (!betaZero) {
        const ShortComplex oldC = cVec[cIdx];
        if (betaOne) {
            outR += oldC[0];
            outI += oldC[1];
        } else {
            outR += betaR * oldC[0] - betaI * oldC[1];
            outI += betaR * oldC[1] + betaI * oldC[0];
        }
    }
    cVec[cIdx] = ShortComplex{outR, outI};
}

template <bool IsInt8>
__simt_callee__ __aicore__ __attribute__((always_inline)) void CsyrkExDirectRunTile(
    __gm__ const uint8_t* aRaw, __ubuf__ float* aRe, __ubuf__ float* aIm, __ubuf__ float* bRe, __ubuf__ float* bIm,
    uint32_t rowBase, uint32_t colBase, uint32_t localRow, uint32_t localCol, uint32_t n, uint32_t k, uint32_t lda,
    uint32_t isTransN, bool isDiagTile, bool validOut, float& sumR, float& sumI)
{
    for (uint32_t k0 = 0U; k0 < k; k0 += CSYRK_EX_DIRECT_KTILE) {
        const uint32_t kLen = (k - k0 < CSYRK_EX_DIRECT_KTILE) ? (k - k0) : CSYRK_EX_DIRECT_KTILE;
        CsyrkExLoadDirectTile<IsInt8>(aRaw, aRe, aIm, rowBase, k0, kLen, n, lda, isTransN);
        if (!isDiagTile) {
            CsyrkExLoadDirectTile<IsInt8>(aRaw, bRe, bIm, colBase, k0, kLen, n, lda, isTransN);
        }
        asc_syncthreads();
        if (validOut) {
            CsyrkExDirectAccumTile(
                aRe, aIm, isDiagTile ? aRe : bRe, isDiagTile ? aIm : bIm, localRow, localCol, kLen, sumR, sumI);
        }
        if (k0 + CSYRK_EX_DIRECT_KTILE < k) {
            asc_syncthreads();
        }
    }
}

template <bool IsInt8>
__simt_vf__ __aicore__ LAUNCH_BOUND(CSYRK_EX_DIRECT_THREADS) inline void csyrk_ex_direct_vf_t(
    __gm__ const uint8_t* aRaw, __gm__ float* c, uint32_t n, uint32_t k, uint32_t lda, uint32_t ldc, uint32_t isTransN,
    uint32_t isUpper, float alphaR, float alphaI, float betaR, float betaI, uint32_t blockIdx, uint32_t blockNum)
{
    constexpr uint32_t kTileElems = CSYRK_EX_DIRECT_KTILE * CSYRK_EX_DIRECT_TILE;
    __ubuf__ float aRe[kTileElems];
    __ubuf__ float aIm[kTileElems];
    __ubuf__ float bRe[kTileElems];
    __ubuf__ float bIm[kTileElems];
    const bool betaZero = (betaR == 0.0f && betaI == 0.0f);
    const bool betaOne = (betaR == 1.0f && betaI == 0.0f);
    __gm__ ShortComplex* cVec = reinterpret_cast<__gm__ ShortComplex*>(c);
    const uint32_t localRow = threadIdx.x & (CSYRK_EX_DIRECT_TILE - 1U);
    const uint32_t localCol = threadIdx.x >> 4;
    const uint32_t G = (n + CSYRK_EX_DIRECT_TILE - 1U) / CSYRK_EX_DIRECT_TILE;
    const uint32_t totalTiles = G * (G + 1U) / 2U;

    for (uint32_t tile = blockIdx; tile < totalTiles; tile += blockNum) {
        uint32_t bgRow = 0U;
        uint32_t bgCol = 0U;
        CsyrkExTriBlockRowCol(tile, G, isUpper, bgRow, bgCol);
        const uint32_t rowBase = bgRow * CSYRK_EX_DIRECT_TILE;
        const uint32_t colBase = bgCol * CSYRK_EX_DIRECT_TILE;
        const uint32_t row = rowBase + localRow;
        const uint32_t col = colBase + localCol;
        const bool validOut = (row < n && col < n && (isUpper != 0U ? (row <= col) : (row >= col)));
        float sumR = 0.0f;
        float sumI = 0.0f;
        CsyrkExDirectRunTile<IsInt8>(
            aRaw, aRe, aIm, bRe, bIm, rowBase, colBase, localRow, localCol, n, k, lda, isTransN, (bgRow == bgCol),
            validOut, sumR, sumI);
        if (validOut) {
            CsyrkExDirectWriteC(
                cVec, static_cast<uint64_t>(col) * ldc + row, sumR, sumI, alphaR, alphaI, betaR, betaI, betaZero,
                betaOne);
        }
        if (tile + blockNum < totalTiles) {
            asc_syncthreads();
        }
    }
}

__aicore__ inline bool CsyrkExColSpan(uint32_t nRows, uint32_t nCols, uint32_t& colLo, uint32_t& colHi)
{
    const uint32_t blockNum = GetBlockNum();
    if (nRows == 0U || nCols == 0U || blockNum == 0U) {
        return false;
    }
    const uint32_t colsPer = CeilDiv<uint32_t>(nCols, blockNum);
    colLo = Min<uint32_t>(GetBlockIdx() * colsPer, nCols);
    colHi = Min<uint32_t>(colLo + colsPer, nCols);
    return colLo < colHi;
}

extern "C" __global__ __aicore__ void csyrk_ex_deinterleave_int8_kernel(
    GM_ADDR a, GM_ADDR ar, GM_ADDR ai, const CsyrkDeinterleaveTilingData tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    uint32_t colLo = 0U;
    uint32_t colHi = 0U;
    if (!CsyrkExColSpan(tiling.nRows, tiling.nCols, colLo, colHi)) {
        return;
    }
    asc_vf_call<csyrk_ex_deinterleave_vf_t<int8_t, false>>(
        dim3{SIMT_MAX_THREAD_NUM, 1, 1}, reinterpret_cast<__gm__ const int8_t*>(a), reinterpret_cast<__gm__ float*>(ar),
        reinterpret_cast<__gm__ float*>(ai), nullptr, nullptr, tiling.nRows, tiling.lda, colLo, colHi - colLo,
        tiling.outLdc);
}

extern "C" __global__ __aicore__ void csyrk_ex_deinterleave_fp32_kernel(
    GM_ADDR a, GM_ADDR ar, GM_ADDR ai, const CsyrkDeinterleaveTilingData tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    uint32_t colLo = 0U;
    uint32_t colHi = 0U;
    if (!CsyrkExColSpan(tiling.nRows, tiling.nCols, colLo, colHi)) {
        return;
    }
    asc_vf_call<csyrk_ex_deinterleave_vf_t<float, false>>(
        dim3{SIMT_MAX_THREAD_NUM, 1, 1}, reinterpret_cast<__gm__ const float*>(a), reinterpret_cast<__gm__ float*>(ar),
        reinterpret_cast<__gm__ float*>(ai), nullptr, nullptr, tiling.nRows, tiling.lda, colLo, colHi - colLo,
        tiling.outLdc);
}

extern "C" __global__ __aicore__ void csyrk_ex_deinterleave_hf32_kernel(
    GM_ADDR a, GM_ADDR ar, GM_ADDR ai, GM_ADDR arLow, GM_ADDR aiLow, const CsyrkDeinterleaveTilingData tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    uint32_t colLo = 0U;
    uint32_t colHi = 0U;
    if (!CsyrkExColSpan(tiling.nRows, tiling.nCols, colLo, colHi)) {
        return;
    }
    asc_vf_call<csyrk_ex_deinterleave_vf_t<float, true>>(
        dim3{SIMT_MAX_THREAD_NUM, 1, 1}, reinterpret_cast<__gm__ const float*>(a), reinterpret_cast<__gm__ float*>(ar),
        reinterpret_cast<__gm__ float*>(ai), reinterpret_cast<__gm__ float*>(arLow),
        reinterpret_cast<__gm__ float*>(aiLow), tiling.nRows, tiling.lda, colLo, colHi - colLo, tiling.outLdc);
}

extern "C" __global__ __aicore__ void csyrk_ex_direct_kernel(GM_ADDR a, GM_ADDR c, const CsyrkExDirectTilingData tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const uint32_t blockNum = GetBlockNum();
    if (tiling.n == 0U || blockNum == 0U) {
        return;
    }
    if (tiling.isInt8 != 0U) {
        asc_vf_call<csyrk_ex_direct_vf_t<true>>(
            dim3{CSYRK_EX_DIRECT_THREADS, 1, 1}, reinterpret_cast<__gm__ const uint8_t*>(a),
            reinterpret_cast<__gm__ float*>(c), tiling.n, tiling.k, tiling.lda, tiling.ldc, tiling.isTransN,
            tiling.isUpper, tiling.alphaReal, tiling.alphaImag, tiling.betaReal, tiling.betaImag, GetBlockIdx(),
            blockNum);
    } else {
        asc_vf_call<csyrk_ex_direct_vf_t<false>>(
            dim3{CSYRK_EX_DIRECT_THREADS, 1, 1}, reinterpret_cast<__gm__ const uint8_t*>(a),
            reinterpret_cast<__gm__ float*>(c), tiling.n, tiling.k, tiling.lda, tiling.ldc, tiling.isTransN,
            tiling.isUpper, tiling.alphaReal, tiling.alphaImag, tiling.betaReal, tiling.betaImag, GetBlockIdx(),
            blockNum);
    }
}

extern "C" __global__ __aicore__ void csyrk_ex_beta_scale_kernel(GM_ADDR c, const CsyrkExBetaScaleTilingData tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const uint32_t blockNum = GetBlockNum();
    if (tiling.n == 0U || blockNum == 0U) {
        return;
    }
    asc_vf_call<csyrk_ex_beta_scale_vf>(
        dim3{SIMT_MAX_THREAD_NUM, 1, 1}, reinterpret_cast<__gm__ float*>(c), tiling.n, tiling.ldc, tiling.isUpper,
        tiling.isBetaZero, tiling.betaReal, tiling.betaImag, GetBlockIdx(), blockNum);
}

// issue #1788: kernel_do 发射前预清线程历史残留错误并返回本次发射状态，host 据此判别
aclError csyrk_ex_deinterleave_int8_kernel_do(
    uint8_t* a, uint8_t* ar, uint8_t* ai, const CsyrkDeinterleaveTilingData& tiling, uint32_t numBlocks, void* stream)
{
    (void)aclrtGetLastError(ACL_RT_THREAD_LEVEL);
    csyrk_ex_deinterleave_int8_kernel<<<numBlocks, nullptr, stream>>>(a, ar, ai, tiling);
    return aclrtGetLastError(ACL_RT_THREAD_LEVEL);
}

aclError csyrk_ex_deinterleave_fp32_kernel_do(
    uint8_t* a, uint8_t* ar, uint8_t* ai, const CsyrkDeinterleaveTilingData& tiling, uint32_t numBlocks, void* stream)
{
    (void)aclrtGetLastError(ACL_RT_THREAD_LEVEL);
    csyrk_ex_deinterleave_fp32_kernel<<<numBlocks, nullptr, stream>>>(a, ar, ai, tiling);
    return aclrtGetLastError(ACL_RT_THREAD_LEVEL);
}

aclError csyrk_ex_deinterleave_hf32_kernel_do(
    uint8_t* a, uint8_t* ar, uint8_t* ai, uint8_t* arLow, uint8_t* aiLow, const CsyrkDeinterleaveTilingData& tiling,
    uint32_t numBlocks, void* stream)
{
    (void)aclrtGetLastError(ACL_RT_THREAD_LEVEL);
    csyrk_ex_deinterleave_hf32_kernel<<<numBlocks, nullptr, stream>>>(a, ar, ai, arLow, aiLow, tiling);
    return aclrtGetLastError(ACL_RT_THREAD_LEVEL);
}

aclError csyrk_ex_direct_kernel_do(
    uint8_t* a, uint8_t* c, const CsyrkExDirectTilingData& tiling, uint32_t numBlocks, void* stream)
{
    (void)aclrtGetLastError(ACL_RT_THREAD_LEVEL);
    csyrk_ex_direct_kernel<<<numBlocks, nullptr, stream>>>(a, c, tiling);
    return aclrtGetLastError(ACL_RT_THREAD_LEVEL);
}

aclError csyrk_ex_beta_scale_kernel_do(
    uint8_t* c, const CsyrkExBetaScaleTilingData& tiling, uint32_t numBlocks, void* stream)
{
    (void)aclrtGetLastError(ACL_RT_THREAD_LEVEL);
    csyrk_ex_beta_scale_kernel<<<numBlocks, nullptr, stream>>>(c, tiling);
    return aclrtGetLastError(ACL_RT_THREAD_LEVEL);
}

namespace csyrk_ex_simd {
constexpr uint32_t CHUNK = 4096U;
constexpr uint32_t LANES = 64U;
constexpr uint32_t SMALL_COL_FLOATS = 128U;
constexpr uint32_t SMALL_MAX_K = 128U;
constexpr uint32_t SMALL_A_FLOATS = SMALL_MAX_K * SMALL_COL_FLOATS;

__simd_vf__ inline void CombineQuad(__ubuf__ float* ub, uint32_t count)
{
    namespace V = AscendC::MicroAPI;
    auto all = V::CreateMask<float, V::MaskPattern::ALL>();
    for (uint32_t i = 0U; i < count; i += LANES) {
        V::RegTensor<float> q0, q1, q2, q3, re, im, lo, hi;
        V::LoadAlign(q0, ub + i);
        V::LoadAlign(q1, ub + CHUNK + i);
        V::LoadAlign(q2, ub + 2U * CHUNK + i);
        V::LoadAlign(q3, ub + 3U * CHUNK + i);
        V::Sub(re, q0, q1, all);
        V::Add(im, q2, q3, all);
        V::Interleave(lo, hi, re, im);
        V::StoreAlign(ub + 4U * CHUNK + 2U * i, lo, all);
        V::StoreAlign(ub + 4U * CHUNK + 2U * i + LANES, hi, all);
    }
}

template <typename Reg, typename Mask>
__simd_callee__ inline void SmallSyrkComplexMul(Reg& sr, Reg& si, float kr, float ki, Reg& outR, Reg& outI, Mask& all)
{
    namespace V = AscendC::MicroAPI;
    Reg t0, t1;
    V::Muls(t0, sr, kr, all);
    V::Muls(t1, si, ki, all);
    V::Sub(outR, t0, t1, all);
    V::Muls(t0, si, kr, all);
    V::Muls(t1, sr, ki, all);
    V::Add(outI, t0, t1, all);
}

template <bool AlphaOne, bool HasBeta, bool BetaOne>
__simd_vf__ inline void SmallSyrkColSimd(
    __ubuf__ float* aUb, __ubuf__ float* cInUb, __ubuf__ float* cOutUb, uint32_t k, uint32_t bIdx, float alphaR,
    float alphaI, float betaR, float betaI)
{
    namespace V = AscendC::MicroAPI;
    auto all = V::CreateMask<float, V::MaskPattern::ALL>();
    V::RegTensor<float> accRR, accII, accRI, accIR, outR, outI, lo, hi;
    V::Duplicate<float>(accRR, 0.0f, all);
    V::Duplicate<float>(accII, 0.0f, all);
    V::Duplicate<float>(accRI, 0.0f, all);
    V::Duplicate<float>(accIR, 0.0f, all);
#pragma clang loop unroll(disable)
    for (uint16_t p = 0; p < k; ++p) {
        const uint32_t rowOff = static_cast<uint32_t>(p) * SMALL_COL_FLOATS;
        V::RegTensor<float> ar, ai, br, bi;
        V::LoadAlign<float, V::LoadDist::DIST_DINTLV_B32>(ar, ai, aUb + rowOff);
        V::LoadAlign<float, V::LoadDist::DIST_BRC_B32>(br, aUb + rowOff + 2U * bIdx);
        V::LoadAlign<float, V::LoadDist::DIST_BRC_B32>(bi, aUb + rowOff + 2U * bIdx + 1U);
        V::MulAddDst(accRR, ar, br, all);
        V::MulAddDst(accII, ai, bi, all);
        V::MulAddDst(accRI, ar, bi, all);
        V::MulAddDst(accIR, ai, br, all);
    }
    V::Sub(outR, accRR, accII, all);
    V::Add(outI, accRI, accIR, all);
    if constexpr (!AlphaOne) {
        V::RegTensor<float> sr = outR, si = outI;
        SmallSyrkComplexMul(sr, si, alphaR, alphaI, outR, outI, all);
    }
    if constexpr (HasBeta) {
        V::RegTensor<float> cr, ci;
        V::LoadAlign<float, V::LoadDist::DIST_DINTLV_B32>(cr, ci, cInUb);
        if constexpr (BetaOne) {
            V::Add(outR, outR, cr, all);
            V::Add(outI, outI, ci, all);
        } else {
            V::RegTensor<float> brOut, biOut;
            SmallSyrkComplexMul(cr, ci, betaR, betaI, brOut, biOut, all);
            V::Add(outR, outR, brOut, all);
            V::Add(outI, outI, biOut, all);
        }
    }
    V::Interleave(lo, hi, outR, outI);
    V::StoreAlign(cOutUb, lo, all);
    V::StoreAlign(cOutUb + LANES, hi, all);
}

__aicore__ inline void CallSmallSyrkSimd(
    __ubuf__ float* aPtr, __ubuf__ float* cInPtr, __ubuf__ float* cOutPtr, const CsyrkExDirectTilingData& tiling,
    uint32_t bIdx, bool hasBeta)
{
    const bool aOne = (tiling.alphaReal == 1.0f && tiling.alphaImag == 0.0f);
    const bool bOne = (tiling.betaReal == 1.0f && tiling.betaImag == 0.0f);
    if (aOne && !hasBeta) {
        asc_vf_call<SmallSyrkColSimd<true, false, false>>(
            aPtr, cInPtr, cOutPtr, tiling.k, bIdx, tiling.alphaReal, tiling.alphaImag, tiling.betaReal,
            tiling.betaImag);
    } else if (!hasBeta) {
        asc_vf_call<SmallSyrkColSimd<false, false, false>>(
            aPtr, cInPtr, cOutPtr, tiling.k, bIdx, tiling.alphaReal, tiling.alphaImag, tiling.betaReal,
            tiling.betaImag);
    } else if (aOne && bOne) {
        asc_vf_call<SmallSyrkColSimd<true, true, true>>(
            aPtr, cInPtr, cOutPtr, tiling.k, bIdx, tiling.alphaReal, tiling.alphaImag, tiling.betaReal,
            tiling.betaImag);
    } else if (bOne) {
        asc_vf_call<SmallSyrkColSimd<false, true, true>>(
            aPtr, cInPtr, cOutPtr, tiling.k, bIdx, tiling.alphaReal, tiling.alphaImag, tiling.betaReal,
            tiling.betaImag);
    } else {
        asc_vf_call<SmallSyrkColSimd<false, true, false>>(
            aPtr, cInPtr, cOutPtr, tiling.k, bIdx, tiling.alphaReal, tiling.alphaImag, tiling.betaReal,
            tiling.betaImag);
    }
}

__aicore__ inline void RunSmallSimdUpper(
    GlobalTensor<float>& aGm, GlobalTensor<float>& cGm, LocalTensor<float>& ub, const CsyrkExDirectTilingData& tiling,
    uint32_t blk, uint32_t blockNum, bool hasBeta)
{
    uint32_t lastCol = blk;
    while (lastCol + blockNum < tiling.n) {
        lastCol += blockNum;
    }
    const uint32_t loadRows = lastCol + 1U;
    const uint32_t loadBytes = loadRows * 8U;
    const uint32_t dstStride = (SMALL_COL_FLOATS * 4U - ((loadBytes + 31U) & ~31U)) / 32U;
    DataCopyPad(
        ub, aGm,
        DataCopyExtParams{static_cast<uint16_t>(tiling.k), loadBytes, (tiling.lda - loadRows) * 8U, dstStride, 0},
        DataCopyPadExtParams<float>{false, 0, 0, 0});
    PipeBarrier<PIPE_ALL>();
    auto* aPtr = reinterpret_cast<__ubuf__ float*>(ub.GetPhyAddr());
    auto* cInPtr = aPtr + SMALL_A_FLOATS;
    auto* cOutPtr = cInPtr + SMALL_COL_FLOATS;
    for (uint32_t col = blk; col < tiling.n; col += blockNum) {
        const uint32_t rowBytes = (col + 1U) * 8U;
        const uint64_t cOff = static_cast<uint64_t>(col) * tiling.ldc * 2ULL;
        if (hasBeta) {
            DataCopyPad(
                ub[SMALL_A_FLOATS], cGm[cOff], DataCopyExtParams{1, rowBytes, 0, 0, 0},
                DataCopyPadExtParams<float>{false, 0, 0, 0});
            PipeBarrier<PIPE_ALL>();
        }
        CallSmallSyrkSimd(aPtr, cInPtr, cOutPtr, tiling, col, hasBeta);
        PipeBarrier<PIPE_ALL>();
        DataCopyPad(cGm[cOff], ub[SMALL_A_FLOATS + SMALL_COL_FLOATS], DataCopyExtParams{1, rowBytes, 0, 0, 0});
        if (col + blockNum < tiling.n) {
            PipeBarrier<PIPE_ALL>();
        }
    }
}

__aicore__ inline void RunSmallSimdLower(
    GlobalTensor<float>& aGm, GlobalTensor<float>& cGm, LocalTensor<float>& ub, const CsyrkExDirectTilingData& tiling,
    uint32_t blk, uint32_t blockNum, bool hasBeta)
{
    auto* aPtr = reinterpret_cast<__ubuf__ float*>(ub.GetPhyAddr());
    auto* cInPtr = aPtr + SMALL_A_FLOATS;
    auto* cOutPtr = cInPtr + SMALL_COL_FLOATS;
    for (uint32_t col = blk; col < tiling.n; col += blockNum) {
        const uint32_t count = tiling.n - col;
        const uint32_t rowBytes = count * 8U;
        const uint32_t dstStride = (SMALL_COL_FLOATS * 4U - ((rowBytes + 31U) & ~31U)) / 32U;
        const uint64_t cOff = (static_cast<uint64_t>(col) * tiling.ldc + col) * 2ULL;
        DataCopyPad(
            ub, aGm[static_cast<uint64_t>(col) * 2ULL],
            DataCopyExtParams{static_cast<uint16_t>(tiling.k), rowBytes, (tiling.lda - count) * 8U, dstStride, 0},
            DataCopyPadExtParams<float>{false, 0, 0, 0});
        if (hasBeta) {
            DataCopyPad(
                ub[SMALL_A_FLOATS], cGm[cOff], DataCopyExtParams{1, rowBytes, 0, 0, 0},
                DataCopyPadExtParams<float>{false, 0, 0, 0});
        }
        PipeBarrier<PIPE_ALL>();
        CallSmallSyrkSimd(aPtr, cInPtr, cOutPtr, tiling, 0U, hasBeta);
        PipeBarrier<PIPE_ALL>();
        DataCopyPad(cGm[cOff], ub[SMALL_A_FLOATS + SMALL_COL_FLOATS], DataCopyExtParams{1, rowBytes, 0, 0, 0});
        if (col + blockNum < tiling.n) {
            PipeBarrier<PIPE_ALL>();
        }
    }
}
} // namespace csyrk_ex_simd

extern "C" __global__ __aicore__ void csyrk_ex_small_simd_kernel(
    GM_ADDR a, GM_ADDR c, const CsyrkExDirectTilingData tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const uint32_t blk = GetBlockIdx();
    const uint32_t blockNum = GetBlockNum();
    if (blk >= tiling.n || blockNum == 0U) {
        return;
    }
    GlobalTensor<float> aGm;
    GlobalTensor<float> cGm;
    aGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(a));
    cGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(c));
    LocalTensor<float> ub(TPosition::VECCALC, 0, csyrk_ex_simd::SMALL_A_FLOATS + 2U * csyrk_ex_simd::SMALL_COL_FLOATS);
    const bool hasBeta = (tiling.betaReal != 0.0f || tiling.betaImag != 0.0f);
    if (tiling.isUpper != 0U) {
        csyrk_ex_simd::RunSmallSimdUpper(aGm, cGm, ub, tiling, blk, blockNum, hasBeta);
    } else {
        csyrk_ex_simd::RunSmallSimdLower(aGm, cGm, ub, tiling, blk, blockNum, hasBeta);
    }
}

aclError csyrk_ex_small_simd_kernel_do(
    uint8_t* a, uint8_t* c, const CsyrkExDirectTilingData& tiling, uint32_t numBlocks, void* stream)
{
    (void)aclrtGetLastError(ACL_RT_THREAD_LEVEL);
    csyrk_ex_small_simd_kernel<<<numBlocks, nullptr, stream>>>(a, c, tiling);
    return aclrtGetLastError(ACL_RT_THREAD_LEVEL);
}

extern "C" __global__ __aicore__ void csyrk_ex_combine_simd_kernel(
    GM_ADDR temp, GM_ADDR c, uint32_t n, uint32_t ldc, uint32_t isUpper)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const uint32_t blockNum = GetBlockNum();
    if (n == 0U || blockNum == 0U) {
        return;
    }
    GlobalTensor<float> pGm;
    GlobalTensor<float> cGm;
    pGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(temp));
    cGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(c));
    LocalTensor<float> ub(TPosition::VECCALC, 0, 6U * csyrk_ex_simd::CHUNK);
    auto* ptr = reinterpret_cast<__ubuf__ float*>(ub.GetPhyAddr());
    const uint64_t plane = static_cast<uint64_t>(n) * n;
    for (uint32_t col = GetBlockIdx(); col < n; col += blockNum) {
        const uint32_t begin = (isUpper != 0U) ? 0U : col;
        const uint32_t end = (isUpper != 0U) ? (col + 1U) : n;
        for (uint32_t row = begin; row < end; row += csyrk_ex_simd::CHUNK) {
            const uint32_t count = Min<uint32_t>(csyrk_ex_simd::CHUNK, end - row);
            const uint64_t pos = static_cast<uint64_t>(col) * n + row;
            const DataCopyExtParams load{1, count * 4U, 0, 0, 0};
            for (uint32_t q = 0U; q < 4U; ++q) {
                DataCopyPad(
                    ub[q * csyrk_ex_simd::CHUNK], pGm[q * plane + pos], load,
                    DataCopyPadExtParams<float>{false, 0, 0, 0});
            }
            PipeBarrier<PIPE_ALL>();
            asc_vf_call<csyrk_ex_simd::CombineQuad>(ptr, count);
            PipeBarrier<PIPE_ALL>();
            DataCopyPad(
                cGm[(static_cast<uint64_t>(col) * ldc + row) * 2ULL], ub[4U * csyrk_ex_simd::CHUNK],
                DataCopyExtParams{1, count * 8U, 0, 0, 0});
            PipeBarrier<PIPE_ALL>();
        }
    }
}

aclError csyrk_ex_combine_simd_kernel_do(
    uint8_t* temp, uint8_t* c, uint32_t n, uint32_t ldc, uint32_t isUpper, uint32_t numBlocks, void* stream)
{
    (void)aclrtGetLastError(ACL_RT_THREAD_LEVEL);
    csyrk_ex_combine_simd_kernel<<<numBlocks, nullptr, stream>>>(temp, c, n, ldc, isUpper);
    return aclrtGetLastError(ACL_RT_THREAD_LEVEL);
}

__simt_vf__ __aicore__ LAUNCH_BOUND(256) inline void csyrk_ex_pack_onchip_vf(
    __gm__ const ShortComplex* src, __gm__ float* dst, uint32_t total, uint32_t plane, uint32_t blockIdx,
    uint32_t blockNum)
{
    for (uint32_t idx = blockIdx * 256U + threadIdx.x; idx < total; idx += blockNum * 256U) {
        const ShortComplex z = src[idx];
        dst[idx] = z[0];
        dst[plane + idx] = z[1];
        dst[2U * plane + idx] = z[0] + z[1];
    }
}

extern "C" __global__ __aicore__ void csyrk_ex_pack_onchip_kernel(
    GM_ADDR a, GM_ADDR packed, uint32_t total, uint32_t plane)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const uint32_t blockNum = GetBlockNum();
    if (total == 0U || blockNum == 0U) {
        return;
    }
    asc_vf_call<csyrk_ex_pack_onchip_vf>(
        dim3{256, 1, 1}, reinterpret_cast<__gm__ const ShortComplex*>(a), reinterpret_cast<__gm__ float*>(packed),
        total, plane, GetBlockIdx(), blockNum);
}

aclError csyrk_ex_pack_onchip_kernel_do(
    uint8_t* a, uint8_t* packed, uint32_t total, uint32_t plane, uint32_t numBlocks, void* stream)
{
    (void)aclrtGetLastError(ACL_RT_THREAD_LEVEL);
    csyrk_ex_pack_onchip_kernel<<<numBlocks, nullptr, stream>>>(a, packed, total, plane);
    return aclrtGetLastError(ACL_RT_THREAD_LEVEL);
}
