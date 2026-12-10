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
 * \file epilogue_alpha_beta_kernel.cpp
 * \brief SIMT epilogue: D = alpha * D_raw + beta * C.
 */

#include <cstdint>

#include "epilogue_alpha_beta_tiling_data.h"
#include "epilogue_alpha_beta_kernel.h"
#include "kernel_operator.h"
#include "simt_api/asc_bf16.h"
#include "simt_api/asc_fp16.h"
#include "simt_api/asc_simt.h"

namespace {

constexpr uint32_t SIMT_MAX_THREAD_NUM = 2048;

__simt_vf__ __aicore__ LAUNCH_BOUND(SIMT_MAX_THREAD_NUM) inline void EpilogueFp32BiasSimt(
    uint32_t m, uint32_t n, uint32_t ldc, uint32_t ldd, float alpha, float beta, __gm__ const float* dRaw,
    __gm__ const float* c, __gm__ float* d, __gm__ const float* bias)
{
    const uint64_t total = static_cast<uint64_t>(m) * n;
    for (uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total;
         idx += static_cast<uint64_t>(gridDim.x) * blockDim.x) {
        const uint64_t row = idx / n;
        const uint64_t col = idx % n;
        const float cValue = beta != 0.0f ? c[row * ldc + col] : 0.0f;
        d[row * ldd + col] = alpha * dRaw[idx] + beta * cValue + bias[row];
    }
}

template <typename TDRaw, typename TC, typename TD, bool DEVICE_SCALAR>
__simt_vf__ __aicore__ LAUNCH_BOUND(SIMT_MAX_THREAD_NUM) inline void EpilogueAlphaBetaSimt(
    uint32_t m, uint32_t n, uint32_t ldc, uint32_t ldd, uint32_t lddRaw, float alpha, float beta, bool useC,
    __gm__ const TDRaw* dRawGm, __gm__ const TC* cGm, __gm__ TD* dGm)
{
    constexpr bool RAW_BF16 = AscendC::IsSameType<TDRaw, bfloat16_t>::value;
    constexpr bool C_BF16 = AscendC::IsSameType<TC, bfloat16_t>::value;
    constexpr bool D_BF16 = AscendC::IsSameType<TD, bfloat16_t>::value;

    // alpha/beta 已由调用方按模式解析：DEVICE 模式下为从 GM 读回的标量值。
    // issue #596: total 与行内索引均按 64 位计算——m*n >= 2^32 或大 ld 下 (m-1)*ld+col
    // 用 uint32 会回绕，导致 D 大面积漏写或写错位置。
    const uint64_t total = static_cast<uint64_t>(m) * static_cast<uint64_t>(n);
    for (uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total;
         idx += static_cast<uint64_t>(gridDim.x) * blockDim.x) {
        const uint64_t row = idx / n;
        const uint64_t col = idx % n;
        const uint64_t rawIdx = row * lddRaw + col;
        const uint64_t outIdx = row * ldd + col;

        float rawVal = RAW_BF16 ? __bfloat162float(dRawGm[rawIdx]) : static_cast<float>(dRawGm[rawIdx]);
        float cVal = 0.0f;
        if (useC && (!DEVICE_SCALAR || beta != 0.0f)) {
            const uint64_t cIdx = row * ldc + col;
            if constexpr (AscendC::IsSameType<TC, half>::value) {
                cVal = __half2float(cGm[cIdx]);
            } else {
                cVal = C_BF16 ? __bfloat162float(cGm[cIdx]) : static_cast<float>(cGm[cIdx]);
            }
        }
        const float result = alpha * rawVal + beta * cVal;
        if constexpr (D_BF16) {
            dGm[outIdx] = __float2bfloat16_rn_sat(result);
        } else if constexpr (AscendC::IsSameType<TD, half>::value) {
            dGm[outIdx] = __float2half_rn(result);
        } else {
            dGm[outIdx] = static_cast<TD>(result);
        }
    }
}

template <typename TDRaw, typename TC, typename TD, bool DEVICE_SCALAR>
__aicore__ inline void LaunchEpilogueAlphaBetaTyped(
    const EpilogueAlphaBetaTilingData& tiling, GM_ADDR dRaw, GM_ADDR c, GM_ADDR d, GM_ADDR alpha, GM_ADDR beta)
{
    auto* dRawGm = reinterpret_cast<__gm__ const TDRaw*>(dRaw);
    auto* cGm = reinterpret_cast<__gm__ const TC*>(c);
    auto* dGm = reinterpret_cast<__gm__ TD*>(d);
    const bool useC = tiling.useC != 0U;
    // DEVICE 标量必须在 kernel 主体（非 SIMT vf 形参）从 GM 读取：vf 形参增至 13 个会在
    // Ascend950PR 上发生参数错位（实测 alpha 读回 1.0），保持 master 的 11 形参布局
    float alphaValue = tiling.alpha;
    float betaValue = tiling.beta;
    if constexpr (DEVICE_SCALAR) {
        alphaValue = *reinterpret_cast<__gm__ const float*>(alpha);
        betaValue = *reinterpret_cast<__gm__ const float*>(beta);
    }
    asc_vf_call<EpilogueAlphaBetaSimt<TDRaw, TC, TD, DEVICE_SCALAR>>(
        dim3{tiling.numThreads, 1, 1}, tiling.m, tiling.n, tiling.ldc, tiling.ldd, tiling.lddRaw, alphaValue, betaValue,
        useC, dRawGm, cGm, dGm);
}

template <typename TDRaw, typename TC, typename TD>
__aicore__ inline void LaunchEpilogueAlphaBetaMode(
    const EpilogueAlphaBetaTilingData& tiling, GM_ADDR dRaw, GM_ADDR c, GM_ADDR d, GM_ADDR alpha, GM_ADDR beta)
{
    if (tiling.deviceScalarMode != 0U) {
        LaunchEpilogueAlphaBetaTyped<TDRaw, TC, TD, true>(tiling, dRaw, c, d, alpha, beta);
    } else {
        LaunchEpilogueAlphaBetaTyped<TDRaw, TC, TD, false>(tiling, dRaw, c, d, alpha, beta);
    }
}

__aicore__ inline void DispatchEpilogueAlphaBeta(
    const EpilogueAlphaBetaTilingData& tiling, GM_ADDR dRaw, GM_ADDR c, GM_ADDR d, GM_ADDR alpha, GM_ADDR beta)
{
    if (tiling.dtypeD == EPILOGUE_DTYPE_FP16) {
        LaunchEpilogueAlphaBetaTyped<float, half, half, false>(tiling, dRaw, c, d, alpha, beta);
        return;
    }
    const bool rawBf16 = tiling.dtypeDRaw != 0U;
    const bool cBf16 = tiling.dtypeC != 0U;
    const bool dBf16 = tiling.dtypeD != 0U;

    if (!rawBf16 && !cBf16 && !dBf16) {
        LaunchEpilogueAlphaBetaMode<float, float, float>(tiling, dRaw, c, d, alpha, beta);
    } else if (!rawBf16 && !cBf16 && dBf16) {
        LaunchEpilogueAlphaBetaMode<float, float, bfloat16_t>(tiling, dRaw, c, d, alpha, beta);
    } else if (!rawBf16 && cBf16 && !dBf16) {
        LaunchEpilogueAlphaBetaMode<float, bfloat16_t, float>(tiling, dRaw, c, d, alpha, beta);
    } else if (!rawBf16 && cBf16 && dBf16) {
        LaunchEpilogueAlphaBetaMode<float, bfloat16_t, bfloat16_t>(tiling, dRaw, c, d, alpha, beta);
    } else if (rawBf16 && !cBf16 && !dBf16) {
        LaunchEpilogueAlphaBetaMode<bfloat16_t, float, float>(tiling, dRaw, c, d, alpha, beta);
    } else if (rawBf16 && !cBf16 && dBf16) {
        LaunchEpilogueAlphaBetaMode<bfloat16_t, float, bfloat16_t>(tiling, dRaw, c, d, alpha, beta);
    } else if (rawBf16 && cBf16 && !dBf16) {
        LaunchEpilogueAlphaBetaMode<bfloat16_t, bfloat16_t, float>(tiling, dRaw, c, d, alpha, beta);
    } else {
        LaunchEpilogueAlphaBetaMode<bfloat16_t, bfloat16_t, bfloat16_t>(tiling, dRaw, c, d, alpha, beta);
    }
}

} // namespace

__global__ __aicore__ void EpilogueAlphaBetaKernel(
    GM_ADDR dRaw, GM_ADDR c, GM_ADDR d, GM_ADDR alpha, GM_ADDR beta, EpilogueAlphaBetaTilingData tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    DispatchEpilogueAlphaBeta(tiling, dRaw, c, d, alpha, beta);
}

void epilogue_alpha_beta_kernel_do(
    uint8_t* dRaw, uint8_t* c, uint8_t* d, const EpilogueAlphaBetaTilingData& tiling, void* stream,
    const float* alphaDevice, const float* betaDevice)
{
    EpilogueAlphaBetaTilingData tilingCopy = tiling;
    EpilogueAlphaBetaKernel<<<tilingCopy.usedCoreNum, nullptr, stream>>>(
        dRaw, c, d, reinterpret_cast<uint8_t*>(const_cast<float*>(alphaDevice)),
        reinterpret_cast<uint8_t*>(const_cast<float*>(betaDevice)), tilingCopy);
}

__global__ __aicore__ void EpilogueFp32BiasKernel(
    GM_ADDR dRaw, GM_ADDR c, GM_ADDR d, GM_ADDR bias, EpilogueAlphaBetaTilingData tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const dim3 threadCount(tiling.numThreads, 1, 1);
    asc_vf_call<EpilogueFp32BiasSimt>(
        threadCount, tiling.m, tiling.n, tiling.ldc, tiling.ldd, tiling.alpha, tiling.beta,
        reinterpret_cast<__gm__ const float*>(dRaw), reinterpret_cast<__gm__ const float*>(c),
        reinterpret_cast<__gm__ float*>(d), reinterpret_cast<__gm__ const float*>(bias));
}

void epilogue_fp32_bias_kernel_do(
    const float* dRaw, const float* c, float* d, const float* bias, const EpilogueAlphaBetaTilingData& tiling,
    void* stream)
{
    EpilogueFp32BiasKernel<<<tiling.usedCoreNum, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(const_cast<float*>(dRaw)), reinterpret_cast<uint8_t*>(const_cast<float*>(c)),
        reinterpret_cast<uint8_t*>(d), reinterpret_cast<uint8_t*>(const_cast<float*>(bias)), tiling);
}
