/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "gemm_batched_shortk_cube.h"

#include "gemm_batched_kernel.h"

namespace {

using namespace gemm_batched22;

template <bool TA, bool TB, uint32_t P>
constexpr MatmulApiStaticTiling kSgemmTiling =
    GetMatmulApiTiling<GmInType<float, TB>, GmInType<float, TA>, GmOutType<float>, GmOutType<float>>(
        MakeSgemmConfig<P>());

template <bool TA, bool TB, uint32_t P>
__aicore__ inline void RunSgemmCube(GM_ADDR aarray, GM_ADDR barray, GM_ADDR carray, const GemmBatched22Tiling& t)
{
    constexpr int64_t kStep = (P == 7U) ? 32LL : ((P >= 5U) ? 64LL : 4096LL);
    RunMatmulCubeCore<float, TA, TB, kSgemmH[P], kSgemmW[P], kStep, kSgemmTiling<TA, TB, P>>(aarray, barray, carray, t);
}

template <bool TA, bool TB>
__aicore__ inline void RunSgemmSmall(GM_ADDR a, GM_ADDR b, GM_ADDR c, const GemmBatched22Tiling& t)
{
    RunSmallCubeDirect<float, TA, TB>(a, b, c, t);
}

template <bool TA, bool TB>
__aicore__ inline void RunSgemmSplitK(GM_ADDR a, GM_ADDR b, GM_ADDR partial, const GemmBatched22Tiling& t)
{
    RunMatmulSplitKCubeCore<float, TA, TB, kSgemmTiling<TA, TB, 0>>(a, b, partial, t);
}

template <bool TA, bool TB>
__aicore__ inline void RunSgemmShortK(GM_ADDR a, GM_ADDR b, GM_ADDR c, const GemmBatched22Tiling& t)
{
    RunShortKDirectCube<float, TA, TB>(a, b, c, t);
}

} // namespace

#define DEF_SGEMM_CUBE_ENTRY(NAME, TA, TB, P)                                  \
    extern "C" __global__ __aicore__ __cube__ void NAME(                       \
        GM_ADDR aarray, GM_ADDR barray, GM_ADDR carray, GemmBatched22Tiling t) \
    {                                                                          \
        RunSgemmCube<TA, TB, P>(aarray, barray, carray, t);                    \
    }

#define DEF_SGEMM_CUBE_GROUP(P)                                  \
    DEF_SGEMM_CUBE_ENTRY(sgemm_b22_cube_ff_##P, false, false, P) \
    DEF_SGEMM_CUBE_ENTRY(sgemm_b22_cube_ft_##P, false, true, P)  \
    DEF_SGEMM_CUBE_ENTRY(sgemm_b22_cube_tf_##P, true, false, P)  \
    DEF_SGEMM_CUBE_ENTRY(sgemm_b22_cube_tt_##P, true, true, P)

DEF_SGEMM_CUBE_GROUP(0)
DEF_SGEMM_CUBE_GROUP(1)
DEF_SGEMM_CUBE_GROUP(2)
DEF_SGEMM_CUBE_GROUP(3)
DEF_SGEMM_CUBE_GROUP(4)
DEF_SGEMM_CUBE_GROUP(5)
DEF_SGEMM_CUBE_GROUP(6)
DEF_SGEMM_CUBE_GROUP(7)

DEF_GB22_CUBE_4OP(sgemm_b22_small, RunSgemmSmall)
DEF_GB22_CUBE_4OP(sgemm_b22_splitk, RunSgemmSplitK)
DEF_GB22_CUBE_4OP(sgemm_b22_shortk, RunSgemmShortK)

#define LAUNCH_SGEMM_CUBE_P(P)                                              \
    case P:                                                                 \
        if (!t.transA && !t.transB) {                                       \
            sgemm_b22_cube_ff_##P<<<blocks, nullptr, stream>>>(a, b, c, t); \
        } else if (!t.transA && t.transB) {                                 \
            sgemm_b22_cube_ft_##P<<<blocks, nullptr, stream>>>(a, b, c, t); \
        } else if (t.transA && !t.transB) {                                 \
            sgemm_b22_cube_tf_##P<<<blocks, nullptr, stream>>>(a, b, c, t); \
        } else {                                                            \
            sgemm_b22_cube_tt_##P<<<blocks, nullptr, stream>>>(a, b, c, t); \
        }                                                                   \
        break;

void SgemmBatched22ShortKCubeLaunch(
    uint32_t blocks, void* stream, GM_ADDR a, GM_ADDR b, GM_ADDR c, GemmBatched22Tiling t)
{
    LAUNCH_GB22_CUBE_4OP(sgemm_b22_shortk, blocks, stream, a, b, c, t);
}

void SgemmBatched22SmallCubeLaunch(
    uint32_t blocks, void* stream, GM_ADDR a, GM_ADDR b, GM_ADDR c, GemmBatched22Tiling t)
{
    LAUNCH_GB22_CUBE_4OP(sgemm_b22_small, blocks, stream, a, b, c, t);
}

void SgemmBatched22CubeLaunch(uint32_t blocks, void* stream, GM_ADDR a, GM_ADDR b, GM_ADDR c, GemmBatched22Tiling t)
{
    switch (t.profile) {
        LAUNCH_SGEMM_CUBE_P(0)
        LAUNCH_SGEMM_CUBE_P(1)
        LAUNCH_SGEMM_CUBE_P(2)
        LAUNCH_SGEMM_CUBE_P(3)
        LAUNCH_SGEMM_CUBE_P(5)
        LAUNCH_SGEMM_CUBE_P(6)
        LAUNCH_SGEMM_CUBE_P(7)
        default:
            if (!t.transA && !t.transB) {
                sgemm_b22_cube_ff_4<<<blocks, nullptr, stream>>>(a, b, c, t);
            } else if (!t.transA && t.transB) {
                sgemm_b22_cube_ft_4<<<blocks, nullptr, stream>>>(a, b, c, t);
            } else if (t.transA && !t.transB) {
                sgemm_b22_cube_tf_4<<<blocks, nullptr, stream>>>(a, b, c, t);
            } else {
                sgemm_b22_cube_tt_4<<<blocks, nullptr, stream>>>(a, b, c, t);
            }
            break;
    }
}

void SgemmBatched22SplitKCubeLaunch(
    uint32_t blocks, void* stream, GM_ADDR a, GM_ADDR b, GM_ADDR partial, GemmBatched22Tiling t)
{
    LAUNCH_GB22_CUBE_4OP(sgemm_b22_splitk, blocks, stream, a, b, partial, t);
}
