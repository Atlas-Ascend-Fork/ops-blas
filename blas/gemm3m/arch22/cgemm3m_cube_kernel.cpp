/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "kernel_operator.h"
#include "lib/matmul_intf.h"
#include "cgemm3m_kernel.h"

using namespace AscendC;
using namespace matmul;

namespace {
constexpr uint32_t STANDARD_TILE = 128;
constexpr uint32_t NARROW_TILE = 32;
constexpr uint32_t SHORT_TILE = 64;
constexpr int64_t MAX_TILE_K = 4096;
constexpr int64_t SPLIT_K_ALIGNMENT = 16;
constexpr MatmulFuncParams FUNC{false, false, false, false, 0, IterateOrder::UNDEF, ScheduleType::INNER_PRODUCT,
                                true,  true};
constexpr MatmulBiasParams BIAS{false};

template <uint32_t Rows, uint32_t Cols>
constexpr MatmulShapeParams SHAPE{Rows, Cols, MAX_TILE_K, Rows, Cols, 64};

template <uint32_t Rows, uint32_t Cols>
constexpr MatmulConfig CONFIG = GetMMConfig<MatmulConfigMode::CONFIG_MDL>(SHAPE<Rows, Cols>, FUNC, BIAS);

template <bool TRANS>
using Input = MatmulType<TPosition::GM, CubeFormat::ND, float, TRANS>;
using Output = MatmulType<TPosition::GM, CubeFormat::ND, float>;

template <bool TA, bool TB, uint32_t Rows, uint32_t Cols>
constexpr MatmulApiStaticTiling TILING = GetMatmulApiTiling<Input<TB>, Input<TA>, Output, Output>(CONFIG<Rows, Cols>);

template <bool TA, bool TB, uint32_t Rows, uint32_t Cols>
__aicore__ inline void ComputeCube(GM_ADDR a, GM_ADDR b, GM_ADDR c, const Cgemm3mCubeTilingData& t, TPipe& pipe)
{
    MatmulImpl<Input<TB>, Input<TA>, Output, Output, TILING<TA, TB, Rows, Cols>> mm;
    mm.SetSubBlockIdx(0);
    mm.Init(static_cast<const TCubeTiling*>(nullptr), &pipe);
    mm.DisableBias();
    mm.SetHF32(false);
    GlobalTensor<float> ag;
    GlobalTensor<float> bg;
    GlobalTensor<float> cg;
    ag.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(a));
    bg.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(b));
    cg.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(c));

    const uint64_t rows = (t.n + Rows - 1U) / Rows;
    const uint64_t cols = (t.m + Cols - 1U) / Cols;
    const uint64_t outputTiles = rows * cols;
    const uint64_t productTiles = outputTiles * t.reductionParts;
    const int64_t align = t.reductionParts * SPLIT_K_ALIGNMENT;
    const int64_t sliceStep = (static_cast<int64_t>(t.k) + align - 1) / align * SPLIT_K_ALIGNMENT;
    const uint64_t outputPlane = static_cast<uint64_t>(t.outputLd) * t.n;

    // Column-major C uses row-major Cube as C^T = op(B)^T * op(A)^T.
    for (uint64_t task = GetBlockIdx(); task < productTiles * t.products; task += GetBlockNum()) {
        const uint64_t productOffset = (task / productTiles) * t.planeStride;
        const uint64_t part = task % productTiles / outputTiles;
        const uint64_t row = (task / cols % rows) * Rows;
        const uint64_t col = (task % cols) * Cols;
        const int64_t firstK = static_cast<int64_t>(part) * sliceStep;
        const int64_t endK = min(firstK + sliceStep, static_cast<int64_t>(t.k));
        mm.SetOrgShape(TB ? t.ldb : t.n, TA ? t.m : t.lda, TB ? t.k : t.ldb, TA ? t.lda : t.k, t.outputLd);
        for (int64_t startK = firstK; startK < endK; startK += MAX_TILE_K) {
            mm.SetSingleShape(
                t.n - row < Rows ? t.n - row : Rows, t.m - col < Cols ? t.m - col : Cols,
                endK - startK < MAX_TILE_K ? endK - startK : MAX_TILE_K);
            mm.SetTensorA(bg[productOffset + (TB ? startK * t.ldb + row : row * t.ldb + startK)], TB);
            mm.SetTensorB(ag[productOffset + (TA ? col * t.lda + startK : startK * t.lda + col)], TA);
            mm.IterateAll(cg[productOffset + part * outputPlane + row * t.outputLd + col], startK != firstK);
            mm.End();
        }
    }
}

template <uint32_t Rows, uint32_t Cols = Rows>
__aicore__ inline void DispatchCube(GM_ADDR a, GM_ADDR b, GM_ADDR c, const Cgemm3mCubeTilingData& t, TPipe& pipe)
{
    if (t.transA) {
        if (t.transB) {
            ComputeCube<true, true, Rows, Cols>(a, b, c, t, pipe);
        } else {
            ComputeCube<true, false, Rows, Cols>(a, b, c, t, pipe);
        }
    } else if (t.transB) {
        ComputeCube<false, true, Rows, Cols>(a, b, c, t, pipe);
    } else {
        ComputeCube<false, false, Rows, Cols>(a, b, c, t, pipe);
    }
}
} // namespace

extern "C" __global__ __aicore__ __cube__ void cgemm3m_reduction_cube(
    GM_ADDR a, GM_ADDR b, GM_ADDR c, Cgemm3mCubeTilingData tiling, bool narrow)
{
    TPipe pipe;
    if (narrow) {
        DispatchCube<NARROW_TILE>(a, b, c, tiling, pipe);
    } else {
        DispatchCube<STANDARD_TILE>(a, b, c, tiling, pipe);
    }
}

extern "C" __global__ __aicore__ __cube__ void cgemm3m_medium_cube(
    GM_ADDR a, GM_ADDR b, GM_ADDR c, Cgemm3mCubeTilingData tiling)
{
    TPipe pipe;
    ComputeCube<false, false, SHORT_TILE, SHORT_TILE>(a, b, c, tiling, pipe);
}

extern "C" __global__ __aicore__ __cube__ void cgemm3m_short_cube(
    GM_ADDR a, GM_ADDR b, GM_ADDR c, Cgemm3mCubeTilingData tiling, bool shortM)
{
    TPipe pipe;
    if (shortM) {
        DispatchCube<STANDARD_TILE, SHORT_TILE>(a, b, c, tiling, pipe);
    } else {
        DispatchCube<SHORT_TILE, STANDARD_TILE>(a, b, c, tiling, pipe);
    }
}

void cgemm3m_cube_kernel_do(
    uint32_t blocks, void* stream, GM_ADDR a, GM_ADDR b, GM_ADDR c, Cgemm3mCubeTilingData tiling, Cgemm3mCubeTile tile)
{
    if (tile == Cgemm3mCubeTile::ShortM || tile == Cgemm3mCubeTile::ShortN) {
        cgemm3m_short_cube<<<blocks, nullptr, stream>>>(a, b, c, tiling, tile == Cgemm3mCubeTile::ShortM);
    } else if (tile == Cgemm3mCubeTile::Medium) {
        cgemm3m_medium_cube<<<blocks, nullptr, stream>>>(a, b, c, tiling);
    } else {
        cgemm3m_reduction_cube<<<blocks, nullptr, stream>>>(a, b, c, tiling, tile == Cgemm3mCubeTile::Narrow);
    }
}
