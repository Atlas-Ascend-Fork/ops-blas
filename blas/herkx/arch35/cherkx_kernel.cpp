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
 * \file cherkx_kernel.cpp
 * \brief CHERKX Phase 0 and Phase 2 AIV kernels (arch35).
 *        Phase 0 (Deinterleave): splits complex matrix into real/imag float matrices.
 *          Called twice by host: A -> Ar, Ai and B -> Br, Bi.
 *        Phase 2 (Combine): merges 4 real GEMM results into complex C.
 *          P_r = t1 + t2, P_i = t3 - t4
 *          alpha complex: Cr = αr·P_r − αi·P_i, Ci = αr·P_i + αi·P_r
 *          (αi==0 keeps the real-alpha path: Cr = αr·P_r, Ci = αr·P_i)
 *          C = (Cr + i·Ci) + beta*C_old, only writes uplo triangle.
 *        The tile pipeline scaffolding (GM<->UB tile copies, uplo column
 *        stores, block loops, barrier handshakes and the combine context
 *        plumbing) is shared with cherk via herk/arch35/cherk_kernel_common.h.
 *        This file instantiates it with the cherkx policies: directed
 *        V->MTE3 handshakes instead of full-pipe barriers
 *        (AllPipeBarrier=false, PIPE_V in ApplyBeta) and complex alpha
 *        forwarded from the tiling scalars.
 *
 *        cherkx differs from cherk: the diagonal imaginary part is theoretically
 *        non-zero (A != B), so ZeroDiagonal must always execute to enforce the
 *        Hermitian constraint — regardless of whether GEMM ran (skipTemp) or not.
 *        When skipTemp, the diagonal imag comes from beta*C_old_imag and must
 *        still be zeroed; when !skipTemp, it comes from the GEMM result (A≠B).
 */

#include "kernel_operator.h"
#include "cann_ops_blas_common.h"
#include "cherkx_tiling_data.h"
#include "cherkx_kernel.h"
#include "herk/arch35/cherk_kernel_common.h"

using namespace AscendC;
using namespace cherk_arch35;

struct CherkxCtx {
    CherkxCombineTilingData tiling;
    GlobalTensor<float> t1GM, t2GM, t3GM, t4GM, cGM;
    TBuf<TPosition::VECIN> t1Buf, t2Buf, t3Buf, t4Buf, cInBuf;
    TBuf<TPosition::VECOUT> cOutBuf;
    uint32_t rowStart = 0;
    uint32_t rowEnd = 0;
};

extern "C" __global__ __aicore__ void cherkx_deinterleave_kernel(
    GM_ADDR a, GM_ADDR ar, GM_ADDR ai, const CherkxDeinterleaveTilingData tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    DeintCtx ctx;
    SetupDeintCtx<CHERKX_ARCH35_SCALE_BLOCK>(ctx, tiling, pipe, a, ar, ai);
    ProcessDeinterleaveLoop<false, CHERKX_ARCH35_SCALE_BLOCK, CHERKX_ARCH35_ELEMENTS_PER_BLOCK>(ctx);
}

aclError cherkx_deinterleave_kernel_do(
    uint8_t* a, uint8_t* ar, uint8_t* ai, const CherkxDeinterleaveTilingData& tiling, uint32_t numBlocks, void* stream)
{
    // issue #1257: 发射前清掉线程级陈旧错误，发射后返回运行时状态。
    (void)aclrtGetLastError(ACL_RT_THREAD_LEVEL);
    cherkx_deinterleave_kernel<<<numBlocks, nullptr, stream>>>(a, ar, ai, tiling);
    return aclrtGetLastError(ACL_RT_THREAD_LEVEL);
}

extern "C" __global__ __aicore__ void cherkx_combine_kernel(
    GM_ADDR t1, GM_ADDR t2, GM_ADDR t3, GM_ADDR t4, GM_ADDR c, const CherkxCombineTilingData tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    CherkxCtx ctx;
    ctx.tiling = tiling;
    SetupCombineCtx<CHERKX_ARCH35_SCALE_BLOCK>(ctx, tiling, pipe, t1, t2, t3, t4, c);
    ProcessLoop<false, CHERKX_ARCH35_SCALE_BLOCK, CHERKX_ARCH35_ELEMENTS_PER_BLOCK>(
        ctx, tiling.alphaReal, tiling.alphaImag);
}

aclError cherkx_combine_kernel_do(
    uint8_t* t1, uint8_t* t2, uint8_t* t3, uint8_t* t4, uint8_t* c, const CherkxCombineTilingData& tiling,
    uint32_t numBlocks, void* stream)
{
    (void)aclrtGetLastError(ACL_RT_THREAD_LEVEL);
    cherkx_combine_kernel<<<numBlocks, nullptr, stream>>>(t1, t2, t3, t4, c, tiling);
    return aclrtGetLastError(ACL_RT_THREAD_LEVEL);
}
