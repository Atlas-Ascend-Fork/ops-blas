/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "gemm_batched_mix_common.h"
#include "gemm_batched_small_pack_aiv.h"

#include "gemm_batched_kernel.h"

namespace {

using namespace gemm_batched22;

template <bool TA, bool TB, uint32_t P>
constexpr MatmulApiStaticTiling kSgemmMixTiling =
    GetMatmulApiTiling<GmInType<float, TB>, GmInType<float, TA>, GmOutType<float>, GmOutType<float>>(
        MakeSgemmConfig<P>());

constexpr MatmulShapeParams kSShortKUnpackShape{64, 1024, 32, 64, 128, 32};

__aicore__ constexpr MatmulConfig MakeSgemmShortKUnpackConfig()
{
    MatmulConfig cfg = GetMMConfig<MatmulConfigMode::CONFIG_MDL>(kSShortKUnpackShape, kInnerFunc, kNoBias);
    cfg.enUnitFlag = true;
    return cfg;
}

template <bool TA, bool TB>
constexpr MatmulApiStaticTiling kSgemmShortKUnpackTiling =
    GetMatmulApiTiling<GmInType<float, TB>, GmInType<float, TA>, GmOutType<float>, GmOutType<float>>(
        MakeSgemmShortKUnpackConfig());

template <bool TA, bool TB, uint32_t P>
__aicore__ inline void RunSgemmMix(
    GM_ADDR aarray, GM_ADDR barray, GM_ADDR carray, GM_ADDR ringGm, const GemmBatched22Tiling& t)
{
    RunMatmulMixCore<float, TA, TB, kSgemmH[P], kSgemmW[P], 16U, kSgemmMixTiling<TA, TB, P>>(
        aarray, barray, carray, ringGm, t);
}

template <bool TA, bool TB>
__aicore__ inline void RunSgemmSmallMix(GM_ADDR a, GM_ADDR b, GM_ADDR c, GM_ADDR ring, const GemmBatched22Tiling& t)
{
    RunSmallCubeMix<float, TA, TB>(a, b, c, ring, t);
}

template <bool TA, bool TB>
__aicore__ inline void RunSgemmPackDir(GM_ADDR a, GM_ADDR b, GM_ADDR c, GM_ADDR ws, const GemmBatched22Tiling& t)
{
    RunSmallCubeAivPackMix<float, TA, TB, true>(a, b, c, ws, t);
}

template <bool TA, bool TB>
__aicore__ inline void RunSgemmPackMix(GM_ADDR a, GM_ADDR b, GM_ADDR c, GM_ADDR ws, const GemmBatched22Tiling& t)
{
    RunSmallCubeAivPackMix<float, TA, TB, false>(a, b, c, ws, t);
}

template <bool TA, bool TB>
__aicore__ inline void RunSgemmShortKUnpack(GM_ADDR a, GM_ADDR b, GM_ADDR c, GM_ADDR ring, const GemmBatched22Tiling& t)
{
    RunShortKUnpackMixCore<float, TA, TB, kSgemmShortKUnpackTiling<TA, TB>>(a, b, c, ring, t);
}

} // namespace

#define DEF_SGEMM_MIX_ENTRY(NAME, TA, TB, P)                                                 \
    extern "C" __schedmode__(1) __global__ __aicore__ __mix__(1, 2) void NAME(               \
        GM_ADDR aarray, GM_ADDR barray, GM_ADDR carray, GM_ADDR ring, GemmBatched22Tiling t) \
    {                                                                                        \
        RunSgemmMix<TA, TB, P>(aarray, barray, carray, ring, t);                             \
    }

#define DEF_SGEMM_MIX_GROUP(P)                                 \
    DEF_SGEMM_MIX_ENTRY(sgemm_b22_mix_ff_##P, false, false, P) \
    DEF_SGEMM_MIX_ENTRY(sgemm_b22_mix_ft_##P, false, true, P)  \
    DEF_SGEMM_MIX_ENTRY(sgemm_b22_mix_tf_##P, true, false, P)  \
    DEF_SGEMM_MIX_ENTRY(sgemm_b22_mix_tt_##P, true, true, P)

DEF_SGEMM_MIX_GROUP(0)
DEF_SGEMM_MIX_GROUP(1)
DEF_SGEMM_MIX_GROUP(2)
DEF_SGEMM_MIX_GROUP(3)
DEF_SGEMM_MIX_GROUP(4)

DEF_GB22_MIX_4OP(sgemm_b22_small_mix, RunSgemmSmallMix)
DEF_GB22_MIX_4OP(sgemm_b22_pack_dir, RunSgemmPackDir)
DEF_GB22_MIX_4OP(sgemm_b22_pack_mix, RunSgemmPackMix)
DEF_GB22_MIX_4OP(sgemm_b22_shortk_unpack, RunSgemmShortKUnpack)

#define LAUNCH_SGEMM_MIX_P(P)                                                    \
    case P:                                                                      \
        if (!t.transA && !t.transB) {                                            \
            sgemm_b22_mix_ff_##P<<<blocks, nullptr, stream>>>(a, b, c, ring, t); \
        } else if (!t.transA && t.transB) {                                      \
            sgemm_b22_mix_ft_##P<<<blocks, nullptr, stream>>>(a, b, c, ring, t); \
        } else if (t.transA && !t.transB) {                                      \
            sgemm_b22_mix_tf_##P<<<blocks, nullptr, stream>>>(a, b, c, ring, t); \
        } else {                                                                 \
            sgemm_b22_mix_tt_##P<<<blocks, nullptr, stream>>>(a, b, c, ring, t); \
        }                                                                        \
        break;

void SgemmBatched22ShortKUnpackMixLaunch(
    uint32_t blocks, void* stream, GM_ADDR a, GM_ADDR b, GM_ADDR c, GM_ADDR ring, GemmBatched22Tiling t)
{
    LAUNCH_GB22_MIX_4OP(sgemm_b22_shortk_unpack, blocks, stream, a, b, c, ring, t);
}

void SgemmBatched22SmallPackDirectLaunch(
    uint32_t blocks, void* stream, GM_ADDR a, GM_ADDR b, GM_ADDR c, GM_ADDR ws, GemmBatched22Tiling t)
{
    LAUNCH_GB22_MIX_4OP(sgemm_b22_pack_dir, blocks, stream, a, b, c, ws, t);
}

void SgemmBatched22SmallPackMixLaunch(
    uint32_t blocks, void* stream, GM_ADDR a, GM_ADDR b, GM_ADDR c, GM_ADDR ws, GemmBatched22Tiling t)
{
    LAUNCH_GB22_MIX_4OP(sgemm_b22_pack_mix, blocks, stream, a, b, c, ws, t);
}

void SgemmBatched22SmallCubeMixLaunch(
    uint32_t blocks, void* stream, GM_ADDR a, GM_ADDR b, GM_ADDR c, GM_ADDR ring, GemmBatched22Tiling t)
{
    LAUNCH_GB22_MIX_4OP(sgemm_b22_small_mix, blocks, stream, a, b, c, ring, t);
}

void SgemmBatched22MixLaunch(
    uint32_t blocks, void* stream, GM_ADDR a, GM_ADDR b, GM_ADDR c, GM_ADDR ring, GemmBatched22Tiling t)
{
    switch (t.profile) {
        LAUNCH_SGEMM_MIX_P(0)
        LAUNCH_SGEMM_MIX_P(1)
        LAUNCH_SGEMM_MIX_P(2)
        LAUNCH_SGEMM_MIX_P(3)
        default:
            if (!t.transA && !t.transB) {
                sgemm_b22_mix_ff_4<<<blocks, nullptr, stream>>>(a, b, c, ring, t);
            } else if (!t.transA && t.transB) {
                sgemm_b22_mix_ft_4<<<blocks, nullptr, stream>>>(a, b, c, ring, t);
            } else if (t.transA && !t.transB) {
                sgemm_b22_mix_tf_4<<<blocks, nullptr, stream>>>(a, b, c, ring, t);
            } else {
                sgemm_b22_mix_tt_4<<<blocks, nullptr, stream>>>(a, b, c, ring, t);
            }
            break;
    }
}
