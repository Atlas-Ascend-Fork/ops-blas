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
 * \file cherk_kernel.cpp
 * \brief CHERK Phase 0 and Phase 2 AIV kernels (arch35).
 *        Phase 0 (Deinterleave): splits complex A into real/imag float matrices.
 *        Phase 2 (Combine): merges 4 real GEMM results into complex C.
 *          Cr = t1 + t2 (symmetric), Ci = t3 - t4 (anti-symmetric, diagonal = 0)
 *          C = alpha*(Cr + i*Ci) + beta*C_old, only writes uplo triangle.
 *        The tile pipeline scaffolding (GM<->UB tile copies, uplo column
 *        stores, block loops, barrier handshakes and the combine context
 *        plumbing) is shared with cherkx via cherk_kernel_common.h. This file
 *        instantiates it with the cherk policies: full PIPE_ALL barriers
 *        (AllPipeBarrier=true) and real alpha (alphaImag = 0), so the emitted
 *        instruction stream is identical to the previous per-op copy.
 *        LOWER diagonal blocks: build the full column image in UB (computed
 *        uplo part + C_old restored strictly-upper segment) and store once.
 *        Hermitian diagonal imaginary part is forced to zero via SetValue,
 *        because t3[diag] and t4[diag] come from two independent GEMM
 *        computations whose floating-point difference is non-zero (O(0.1-1.0)).
 */

#include "kernel_operator.h"
#include "cann_ops_blas_common.h"
#include "cherk_tiling_data.h"
#include "cherk_kernel.h"
#include "cherk_kernel_common.h"

using namespace AscendC;
using namespace cherk_arch35;

struct CherkCtx {
    CherkCombineTilingData tiling;
    GlobalTensor<float> t1GM, t2GM, t3GM, t4GM, cGM;
    TBuf<TPosition::VECIN> t1Buf, t2Buf, t3Buf, t4Buf, cInBuf;
    TBuf<TPosition::VECOUT> cOutBuf;
    uint32_t rowStart = 0;
    uint32_t rowEnd = 0;
};

extern "C" __global__ __aicore__ void cherk_deinterleave_kernel(
    GM_ADDR a, GM_ADDR ar, GM_ADDR ai, const CherkDeinterleaveTilingData tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    DeintCtx ctx;
    SetupDeintCtx<CHERK_ARCH35_SCALE_BLOCK>(ctx, tiling, pipe, a, ar, ai);
    ProcessDeinterleaveLoop<true, CHERK_ARCH35_SCALE_BLOCK, CHERK_ARCH35_ELEMENTS_PER_BLOCK>(ctx);
}

aclError cherk_deinterleave_kernel_do(
    uint8_t* a, uint8_t* ar, uint8_t* ai, const CherkDeinterleaveTilingData& tiling, uint32_t numBlocks, void* stream)
{
    // 发射前清线程级残留错误，保证返回值只上报本次发射自身的失败（issue #1181 先例）
    (void)aclrtGetLastError(ACL_RT_THREAD_LEVEL);
    cherk_deinterleave_kernel<<<numBlocks, nullptr, stream>>>(a, ar, ai, tiling);
    return aclrtGetLastError(ACL_RT_THREAD_LEVEL);
}

extern "C" __global__ __aicore__ void cherk_combine_kernel(
    GM_ADDR t1, GM_ADDR t2, GM_ADDR t3, GM_ADDR t4, GM_ADDR c, const CherkCombineTilingData tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    CherkCtx ctx;
    ctx.tiling = tiling;
    SetupCombineCtx<CHERK_ARCH35_SCALE_BLOCK>(ctx, tiling, pipe, t1, t2, t3, t4, c);
    ProcessLoop<true, CHERK_ARCH35_SCALE_BLOCK, CHERK_ARCH35_ELEMENTS_PER_BLOCK>(ctx, tiling.alphaVal, 0.0f);
}

aclError cherk_combine_kernel_do(
    uint8_t* t1, uint8_t* t2, uint8_t* t3, uint8_t* t4, uint8_t* c, const CherkCombineTilingData& tiling,
    uint32_t numBlocks, void* stream)
{
    // 发射前清线程级残留错误，保证返回值只上报本次发射自身的失败（issue #1181 先例）
    (void)aclrtGetLastError(ACL_RT_THREAD_LEVEL);
    cherk_combine_kernel<<<numBlocks, nullptr, stream>>>(t1, t2, t3, t4, c, tiling);
    return aclrtGetLastError(ACL_RT_THREAD_LEVEL);
}
