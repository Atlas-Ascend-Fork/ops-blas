/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "gemm_batched_fast_bres.h"
#include "gemm_batched_fast_cube.h"
#include "gemm_batched_shortk_cube.h"

#include "gemm_batched_kernel.h"

namespace {

using namespace gemm_batched22;

template <bool TA, bool TB, uint32_t P>
constexpr MatmulApiStaticTiling kHgemmTiling =
    GetMatmulApiTiling<GmInType<half, TB>, GmInType<half, TA>, GmOutType<half>, GmOutType<half>>(MakeHgemmConfig<P>());

template <bool TA, bool TB>
constexpr MatmulApiStaticTiling kHgemmSplitKTiling =
    GetMatmulApiTiling<GmInType<half, TB>, GmInType<half, TA>, GmOutType<float>, GmOutType<float>>(
        MakeHgemmConfig<2>());

template <bool TA, bool TB, uint32_t P>
__aicore__ inline void RunHgemmCube(GM_ADDR aarray, GM_ADDR barray, GM_ADDR carray, const GemmBatched22Tiling& t)
{
    RunMatmulCubeCore<half, TA, TB, kHgemmH[P], kHgemmW[P], 4096LL, kHgemmTiling<TA, TB, P>>(aarray, barray, carray, t);
}

template <bool TA, bool TB>
__aicore__ inline void RunHgemmSmall(GM_ADDR a, GM_ADDR b, GM_ADDR c, const GemmBatched22Tiling& t)
{
    RunSmallCubeDirect<half, TA, TB>(a, b, c, t);
}

template <bool TA, bool TB>
__aicore__ inline void RunHgemmSplitK(GM_ADDR a, GM_ADDR b, GM_ADDR partial, const GemmBatched22Tiling& t)
{
    RunMatmulSplitKCubeCore<half, TA, TB, kHgemmSplitKTiling<TA, TB>>(a, b, partial, t);
}

template <bool TA, bool TB>
__aicore__ inline void RunHgemmShortK(GM_ADDR a, GM_ADDR b, GM_ADDR c, const GemmBatched22Tiling& t)
{
    RunShortKDirectCube<half, TA, TB>(a, b, c, t);
}

template <bool TA, bool TB>
__aicore__ inline void RunHgemmFastDirect(GM_ADDR a, GM_ADDR b, GM_ADDR c, const GemmBatched22Tiling& t)
{
    RunHgemmFastCubeImpl<TA, TB, false>(a, b, c, nullptr, t);
}

} // namespace

#define DEF_HGEMM_CUBE_ENTRY(NAME, TA, TB, P)                                  \
    extern "C" __global__ __aicore__ __cube__ void NAME(                       \
        GM_ADDR aarray, GM_ADDR barray, GM_ADDR carray, GemmBatched22Tiling t) \
    {                                                                          \
        RunHgemmCube<TA, TB, P>(aarray, barray, carray, t);                    \
    }

#define DEF_HGEMM_CUBE_GROUP(P)                                  \
    DEF_HGEMM_CUBE_ENTRY(hgemm_b22_cube_ff_##P, false, false, P) \
    DEF_HGEMM_CUBE_ENTRY(hgemm_b22_cube_ft_##P, false, true, P)  \
    DEF_HGEMM_CUBE_ENTRY(hgemm_b22_cube_tf_##P, true, false, P)  \
    DEF_HGEMM_CUBE_ENTRY(hgemm_b22_cube_tt_##P, true, true, P)

DEF_HGEMM_CUBE_GROUP(0)
DEF_HGEMM_CUBE_GROUP(1)
DEF_HGEMM_CUBE_GROUP(2)
DEF_HGEMM_CUBE_GROUP(3)
DEF_HGEMM_CUBE_GROUP(4)
DEF_HGEMM_CUBE_GROUP(5)
DEF_HGEMM_CUBE_GROUP(6)
DEF_HGEMM_CUBE_GROUP(7)
DEF_HGEMM_CUBE_GROUP(8)
DEF_HGEMM_CUBE_GROUP(9)

DEF_GB22_CUBE_4OP(hgemm_b22_small, RunHgemmSmall)
DEF_GB22_CUBE_4OP(hgemm_b22_splitk, RunHgemmSplitK)
DEF_GB22_CUBE_4OP(hgemm_b22_shortk, RunHgemmShortK)
DEF_GB22_CUBE_4OP(hgemm_b22_fast, RunHgemmFastDirect)

extern "C" __global__ __aicore__ __cube__ void hgemm_b22_fast_bres_ft(
    GM_ADDR aarray, GM_ADDR barray, GM_ADDR carray, GemmBatched22Tiling t)
{
    RunHgemmFastBResNT(aarray, barray, carray, t);
}

#define LAUNCH_HGEMM_CUBE_P(P)                                              \
    case P:                                                                 \
        if (!t.transA && !t.transB) {                                       \
            hgemm_b22_cube_ff_##P<<<blocks, nullptr, stream>>>(a, b, c, t); \
        } else if (!t.transA && t.transB) {                                 \
            hgemm_b22_cube_ft_##P<<<blocks, nullptr, stream>>>(a, b, c, t); \
        } else if (t.transA && !t.transB) {                                 \
            hgemm_b22_cube_tf_##P<<<blocks, nullptr, stream>>>(a, b, c, t); \
        } else {                                                            \
            hgemm_b22_cube_tt_##P<<<blocks, nullptr, stream>>>(a, b, c, t); \
        }                                                                   \
        break;

void HgemmBatched22CubeLaunch(uint32_t blocks, void* stream, GM_ADDR a, GM_ADDR b, GM_ADDR c, GemmBatched22Tiling t)
{
    switch (t.profile) {
        LAUNCH_HGEMM_CUBE_P(0)
        LAUNCH_HGEMM_CUBE_P(1)
        LAUNCH_HGEMM_CUBE_P(2)
        LAUNCH_HGEMM_CUBE_P(3)
        LAUNCH_HGEMM_CUBE_P(4)
        LAUNCH_HGEMM_CUBE_P(5)
        LAUNCH_HGEMM_CUBE_P(7)
        LAUNCH_HGEMM_CUBE_P(8)
        LAUNCH_HGEMM_CUBE_P(9)
        default:
            if (!t.transA && !t.transB) {
                hgemm_b22_cube_ff_6<<<blocks, nullptr, stream>>>(a, b, c, t);
            } else if (!t.transA && t.transB) {
                hgemm_b22_cube_ft_6<<<blocks, nullptr, stream>>>(a, b, c, t);
            } else if (t.transA && !t.transB) {
                hgemm_b22_cube_tf_6<<<blocks, nullptr, stream>>>(a, b, c, t);
            } else {
                hgemm_b22_cube_tt_6<<<blocks, nullptr, stream>>>(a, b, c, t);
            }
            break;
    }
}

void HgemmBatched22ShortKCubeLaunch(
    uint32_t blocks, void* stream, GM_ADDR a, GM_ADDR b, GM_ADDR c, GemmBatched22Tiling t)
{
    LAUNCH_GB22_CUBE_4OP(hgemm_b22_shortk, blocks, stream, a, b, c, t);
}

void HgemmBatched22SmallCubeLaunch(
    uint32_t blocks, void* stream, GM_ADDR a, GM_ADDR b, GM_ADDR c, GemmBatched22Tiling t)
{
    LAUNCH_GB22_CUBE_4OP(hgemm_b22_small, blocks, stream, a, b, c, t);
}

void HgemmBatched22SplitKCubeLaunch(
    uint32_t blocks, void* stream, GM_ADDR a, GM_ADDR b, GM_ADDR partial, GemmBatched22Tiling t)
{
    LAUNCH_GB22_CUBE_4OP(hgemm_b22_splitk, blocks, stream, a, b, partial, t);
}

void HgemmBatched22FastCubeLaunch(uint32_t blocks, void* stream, GM_ADDR a, GM_ADDR b, GM_ADDR c, GemmBatched22Tiling t)
{
    if (t.profile == 1U && !t.transA && t.transB) {
        hgemm_b22_fast_bres_ft<<<blocks, nullptr, stream>>>(a, b, c, t);
        return;
    }
    LAUNCH_GB22_CUBE_4OP(hgemm_b22_fast, blocks, stream, a, b, c, t);
}
