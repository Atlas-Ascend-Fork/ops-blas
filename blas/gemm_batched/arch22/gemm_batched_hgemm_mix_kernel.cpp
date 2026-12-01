/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "gemm_batched_fast_cube.h"
#include "gemm_batched_mix_common.h"
#include "gemm_batched_small_pack_aiv.h"

#include "gemm_batched_kernel.h"

namespace {

using namespace gemm_batched22;

template <bool TA, bool TB, uint32_t P>
constexpr MatmulApiStaticTiling kHgemmMixTiling =
    GetMatmulApiTiling<GmInType<half, TB>, GmInType<half, TA>, GmOutType<float>, GmOutType<float>>(
        MakeHgemmConfig<P>());

constexpr MatmulShapeParams kHShortKUnpackShape{64, 1024, 64, 64, 256, 32};

__aicore__ constexpr MatmulConfig MakeHgemmShortKUnpackConfig()
{
    MatmulConfig cfg = GetMMConfig<MatmulConfigMode::CONFIG_MDL>(kHShortKUnpackShape, kInnerFunc, kNoBias);
    cfg.enUnitFlag = true;
    return cfg;
}

template <bool TA, bool TB>
constexpr MatmulApiStaticTiling kHgemmShortKUnpackTiling =
    GetMatmulApiTiling<GmInType<half, TB>, GmInType<half, TA>, GmOutType<half>, GmOutType<half>>(
        MakeHgemmShortKUnpackConfig());

template <bool TA, bool TB, uint32_t P>
__aicore__ inline void RunHgemmMix(
    GM_ADDR aarray, GM_ADDR barray, GM_ADDR carray, GM_ADDR ringGm, const GemmBatched22Tiling& t)
{
    constexpr uint32_t kStrip = (kHgemmW[P] >= 256U) ? 16U : 32U;
    RunMatmulMixCore<half, TA, TB, kHgemmH[P], kHgemmW[P], kStrip, kHgemmMixTiling<TA, TB, P>>(
        aarray, barray, carray, ringGm, t);
}

template <bool TA, bool TB>
__aicore__ inline void RunHgemmFastMix(
    GM_ADDR aarray, GM_ADDR barray, GM_ADDR carray, GM_ADDR ringGm, const GemmBatched22Tiling& t)
{
    if ASCEND_IS_AIC {
        RunHgemmFastCubeImpl<TA, TB, true>(aarray, barray, carray, ringGm, t);
    }
    if ASCEND_IS_AIV {
        const uint64_t rows = (static_cast<uint64_t>(t.n) + 127U) / 128U;
        const uint64_t cols = (static_cast<uint64_t>(t.m) + 255U) / 256U;
        const uint64_t totalTasks = rows * cols * static_cast<uint64_t>(t.batchCount);
        TPipe pipe;
        RunMixAivConsumer<half, 128U, 256U, 16U>(
            pipe, carray, ringGm, t, rows, cols, totalTasks, (t.flags & GB22_FLAG_SWIZZLE) != 0U);
    }
}

template <bool TA, bool TB>
__aicore__ inline void RunHgemmSmallMix(GM_ADDR a, GM_ADDR b, GM_ADDR c, GM_ADDR ring, const GemmBatched22Tiling& t)
{
    RunSmallCubeMix<half, TA, TB>(a, b, c, ring, t);
}

template <bool TA, bool TB>
__aicore__ inline void RunHgemmPackDir(GM_ADDR a, GM_ADDR b, GM_ADDR c, GM_ADDR ws, const GemmBatched22Tiling& t)
{
    RunSmallCubeAivPackMix<half, TA, TB, true>(a, b, c, ws, t);
}

template <bool TA, bool TB>
__aicore__ inline void RunHgemmPackMix(GM_ADDR a, GM_ADDR b, GM_ADDR c, GM_ADDR ws, const GemmBatched22Tiling& t)
{
    RunSmallCubeAivPackMix<half, TA, TB, false>(a, b, c, ws, t);
}

template <bool TA, bool TB>
__aicore__ inline void RunHgemmShortKUnpack(GM_ADDR a, GM_ADDR b, GM_ADDR c, GM_ADDR ring, const GemmBatched22Tiling& t)
{
    RunShortKUnpackMixCore<half, TA, TB, kHgemmShortKUnpackTiling<TA, TB>>(a, b, c, ring, t);
}

} // namespace

#define DEF_HGEMM_MIX_ENTRY(NAME, TA, TB, P)                                                 \
    extern "C" __schedmode__(1) __global__ __aicore__ __mix__(1, 2) void NAME(               \
        GM_ADDR aarray, GM_ADDR barray, GM_ADDR carray, GM_ADDR ring, GemmBatched22Tiling t) \
    {                                                                                        \
        RunHgemmMix<TA, TB, P>(aarray, barray, carray, ring, t);                             \
    }

#define DEF_HGEMM_MIX_GROUP(P)                                 \
    DEF_HGEMM_MIX_ENTRY(hgemm_b22_mix_ff_##P, false, false, P) \
    DEF_HGEMM_MIX_ENTRY(hgemm_b22_mix_ft_##P, false, true, P)  \
    DEF_HGEMM_MIX_ENTRY(hgemm_b22_mix_tf_##P, true, false, P)  \
    DEF_HGEMM_MIX_ENTRY(hgemm_b22_mix_tt_##P, true, true, P)

DEF_HGEMM_MIX_GROUP(0)
DEF_HGEMM_MIX_GROUP(1)
DEF_HGEMM_MIX_GROUP(2)
DEF_HGEMM_MIX_GROUP(3)
DEF_HGEMM_MIX_GROUP(4)
DEF_HGEMM_MIX_GROUP(5)
DEF_HGEMM_MIX_GROUP(6)
DEF_HGEMM_MIX_GROUP(7)
DEF_HGEMM_MIX_GROUP(8)

DEF_GB22_MIX_4OP(hgemm_b22_small_mix, RunHgemmSmallMix)
DEF_GB22_MIX_4OP(hgemm_b22_pack_dir, RunHgemmPackDir)
DEF_GB22_MIX_4OP(hgemm_b22_pack_mix, RunHgemmPackMix)
DEF_GB22_MIX_4OP(hgemm_b22_shortk_unpack, RunHgemmShortKUnpack)
DEF_GB22_MIX_4OP(hgemm_b22_fast_mix, RunHgemmFastMix)

#define LAUNCH_HGEMM_MIX_P(P)                                                    \
    case P:                                                                      \
        if (!t.transA && !t.transB) {                                            \
            hgemm_b22_mix_ff_##P<<<blocks, nullptr, stream>>>(a, b, c, ring, t); \
        } else if (!t.transA && t.transB) {                                      \
            hgemm_b22_mix_ft_##P<<<blocks, nullptr, stream>>>(a, b, c, ring, t); \
        } else if (t.transA && !t.transB) {                                      \
            hgemm_b22_mix_tf_##P<<<blocks, nullptr, stream>>>(a, b, c, ring, t); \
        } else {                                                                 \
            hgemm_b22_mix_tt_##P<<<blocks, nullptr, stream>>>(a, b, c, ring, t); \
        }                                                                        \
        break;

void HgemmBatched22ShortKUnpackMixLaunch(
    uint32_t blocks, void* stream, GM_ADDR a, GM_ADDR b, GM_ADDR c, GM_ADDR ring, GemmBatched22Tiling t)
{
    LAUNCH_GB22_MIX_4OP(hgemm_b22_shortk_unpack, blocks, stream, a, b, c, ring, t);
}

void HgemmBatched22SmallPackDirectLaunch(
    uint32_t blocks, void* stream, GM_ADDR a, GM_ADDR b, GM_ADDR c, GM_ADDR ws, GemmBatched22Tiling t)
{
    LAUNCH_GB22_MIX_4OP(hgemm_b22_pack_dir, blocks, stream, a, b, c, ws, t);
}

void HgemmBatched22SmallPackMixLaunch(
    uint32_t blocks, void* stream, GM_ADDR a, GM_ADDR b, GM_ADDR c, GM_ADDR ws, GemmBatched22Tiling t)
{
    LAUNCH_GB22_MIX_4OP(hgemm_b22_pack_mix, blocks, stream, a, b, c, ws, t);
}

void HgemmBatched22SmallCubeMixLaunch(
    uint32_t blocks, void* stream, GM_ADDR a, GM_ADDR b, GM_ADDR c, GM_ADDR ring, GemmBatched22Tiling t)
{
    LAUNCH_GB22_MIX_4OP(hgemm_b22_small_mix, blocks, stream, a, b, c, ring, t);
}

void HgemmBatched22MixLaunch(
    uint32_t blocks, void* stream, GM_ADDR a, GM_ADDR b, GM_ADDR c, GM_ADDR ring, GemmBatched22Tiling t)
{
    switch (t.profile) {
        LAUNCH_HGEMM_MIX_P(0)
        LAUNCH_HGEMM_MIX_P(1)
        LAUNCH_HGEMM_MIX_P(2)
        LAUNCH_HGEMM_MIX_P(3)
        LAUNCH_HGEMM_MIX_P(4)
        LAUNCH_HGEMM_MIX_P(5)
        LAUNCH_HGEMM_MIX_P(7)
        LAUNCH_HGEMM_MIX_P(8)
        default:
            if (!t.transA && !t.transB) {
                hgemm_b22_mix_ff_6<<<blocks, nullptr, stream>>>(a, b, c, ring, t);
            } else if (!t.transA && t.transB) {
                hgemm_b22_mix_ft_6<<<blocks, nullptr, stream>>>(a, b, c, ring, t);
            } else if (t.transA && !t.transB) {
                hgemm_b22_mix_tf_6<<<blocks, nullptr, stream>>>(a, b, c, ring, t);
            } else {
                hgemm_b22_mix_tt_6<<<blocks, nullptr, stream>>>(a, b, c, ring, t);
            }
            break;
    }
}

void HgemmBatched22FastMixLaunch(
    uint32_t blocks, void* stream, GM_ADDR a, GM_ADDR b, GM_ADDR c, GM_ADDR ring, GemmBatched22Tiling t)
{
    LAUNCH_GB22_MIX_4OP(hgemm_b22_fast_mix, blocks, stream, a, b, c, ring, t);
}
