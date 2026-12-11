/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#pragma once
#include "cherk_ex_element.h"

namespace cherk_direct {
using namespace AscendC;
constexpr uint32_t TILE = 64;
constexpr uint32_t SIDE = TILE / 2;

__simt_vf__ __aicore__ LAUNCH_BOUND(256) inline void Store(
    __gm__ const float* a, __gm__ float* c, __ubuf__ const float* gram, Cherk3mShape t, uint32_t row, uint32_t col)
{
    for (uint32_t i = threadIdx.x; i < SIDE * SIDE / 2; i += 256) {
        const uint32_t r = row + i % SIDE;
        const uint32_t j = col + i / SIDE;
        if (t.upper ? r > j : r < j) {
            continue;
        }
        const uint32_t base = 2 * (i / SIDE * TILE + i % SIDE);
        const float re = gram[base] + gram[base + TILE + 1];
        const float im = gram[base + 1] - gram[base + TILE];
        if (__builtin_isfinite(re) && __builtin_isfinite(im)) {
            const uint64_t out = 2 * (uint64_t(j) * t.ldc + r);
            c[out] = re;
            c[out + 1] = r == j ? 0.f : im;
        } else {
            CherkExElement(a, c, t, r, j);
        }
    }
}

__aicore__ inline void Publish(const LocalTensor<float>& accum)
{
    using namespace cgemm_fused;
    SetFlag<HardEvent::M_FIX>(0);
    WaitFlag<HardEvent::M_FIX>(0);
    CrossCoreWaitFlag<SYNC_MODE, PIPE_FIX>(FREE_FLAG);
    CrossCoreWaitFlag<SYNC_MODE, PIPE_FIX>(FREE_FLAG + PEER_OFFSET);
    FixpipeParamsC310<CO2Layout::ROW_MAJOR> fp{};
    fp.nSize = fp.mSize = fp.srcStride = fp.dstStride = TILE;
    fp.quantPre = QuantMode_t::NoQuant;
    fp.dualDstCtl = 1;
    LocalTensor<float> ub(TPosition::VECCALC, 0, TILE * TILE / 2);
    Fixpipe<float, float, ROW_MAJOR_UB>(ub, accum, fp);
    SetFlag<HardEvent::FIX_M>(0);
    CrossCoreSetFlag<SYNC_MODE, PIPE_FIX>(READY_FLAG);
    CrossCoreSetFlag<SYNC_MODE, PIPE_FIX>(READY_FLAG + PEER_OFFSET);
}

__aicore__ __attribute__((always_inline)) inline void ConsumeTile(
    GM_ADDR a, GM_ADDR c, const Cherk3mShape& shape, uint32_t row, uint32_t col)
{
    using namespace cgemm_fused;
    CrossCoreWaitFlag<SYNC_MODE, PIPE_MTE3>(READY_FLAG);
    PipeBarrier<PIPE_ALL>();
    LocalTensor<float> gram(TPosition::VECCALC, 0, TILE * TILE / 2);
    Simt::VF_CALL<Store>(
        Simt::Dim3(256), (__gm__ const float*)a, (__gm__ float*)c, (__ubuf__ const float*)gram.GetPhyAddr(), shape,
        row, col + GetSubBlockIdx() * (SIDE / 2));
    PipeBarrier<PIPE_ALL>();
    CrossCoreSetFlag<SYNC_MODE, PIPE_MTE3>(FREE_FLAG);
}

// The real Gram matrix of the interleaved input contains all four real dot products.
// Fixpipe divides its rows across the two vector cores paired with the producing Cube.
extern "C" __global__ __aicore__ void cherk_ex_direct_gram(GM_ADDR a, GM_ADDR c, Cherk3mShape shape)
{
    using namespace cgemm_fused;
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    InitSocState();
    uint32_t block = GetBlockIdx();
    uint64_t l1 = 0;
    uint64_t l0 = 0;
    CgemmProductTensors gm;
    GemmTilingData t{};
    if ASCEND_IS_AIC {
        SetHF32Mode(HF32Mode::DISABLE);
        InitFourProductPipeline();
        t.k = shape.k;
        t.lda = t.ldb = 2 * shape.n;
        gm.left.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(a));
        gm.right.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(a));
    }
    if ASCEND_IS_AIV {
        block /= GetTaskRation();
        CrossCoreSetFlag<SYNC_MODE, PIPE_MTE3>(FREE_FLAG);
    }
    const uint32_t side = shape.n / SIDE;
    for (uint32_t task = block; task < side * (side + 1) / 2; task += GetBlockNum()) {
        const uint32_t tile = CgemmTriangularProductTile(task, side, shape.upper ? 2 : 1);
        const uint32_t row = tile % side * SIDE;
        const uint32_t col = tile / side * SIDE;
        if ASCEND_IS_AIC {
            LocalTensor<float> accum(TPosition::CO1, 0, TILE * TILE);
            WaitFlag<HardEvent::FIX_M>(0);
            uint64_t left = 2 * col;
            uint64_t right = 2 * row;
            RunCgemmProductChunk<TILE, true, false>(gm, t, TILE, TILE, 0, left, right, l1, l0, accum);
            Publish(accum);
        }
        if ASCEND_IS_AIV {
            ConsumeTile(a, c, shape, row, col);
        }
    }
    if ASCEND_IS_AIC {
        FinishFourProductPipeline();
        CrossCoreWaitFlag<SYNC_MODE, PIPE_FIX>(FREE_FLAG);
        CrossCoreWaitFlag<SYNC_MODE, PIPE_FIX>(FREE_FLAG + PEER_OFFSET);
    }
}
} // namespace cherk_direct

void CherkExDirectGram(const void* a, void* c, Cherk3mShape t, uint32_t blocks, void* stream)
{
    cherk_direct::cherk_ex_direct_gram<<<blocks, nullptr, stream>>>((GM_ADDR)a, (GM_ADDR)c, t);
}
