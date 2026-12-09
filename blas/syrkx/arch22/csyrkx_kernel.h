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
 * \file csyrkx_kernel.h
 * \brief Kernel launcher declarations for aclblasCsyrkx on arch22.
 */

#pragma once

#include <cstdint>
#include "common/helper/complex_blas3_tiling_data.h"
#include "csyrkx_tiling_data.h"

#ifndef GM_ADDR
#define GM_ADDR uint8_t*
#endif

// Phase 0 (AIV, trans=N): fused 32B-aligned split A -> PA=[Ar|Ai], B -> QB=[Br|-Bi], RB=[Bi|Br].
void csyrkx_split_ab_kernel_do(
    uint32_t blockDim, void* stream, GM_ADDR a, GM_ADDR b, GM_ADDR pa, GM_ADDR qb, GM_ADDR rb,
    CsyrkxSplitABTilingData tiling);

// Phase 0 (AIV, trans=T/C): batched 32B-aligned interleaved-K pack for A, B.
void csyrkx_pack_ab_t_kernel_do(
    uint32_t blockDim, void* stream, GM_ADDR a, GM_ADDR b, GM_ADDR pa, GM_ADDR qb, GM_ADDR rb,
    CsyrkxPackTABTilingData tiling);

// Phase 0+1+2 Fused MIX (1 AIC : 2 AIV): single-kernel pack/split + 128x128 dual-GEMM + combine.
// AIVs pack/split A,B into PA/QB/RB while AICs initialize Matmul, synchronize via hardware FFTS flags,
// then stream 128x128 Pr/Pi tiles through a per-unit L2 ring buffer directly into C.
void csyrkx_mix_fused_n_kernel_do(
    uint32_t blockDim, void* stream, GM_ADDR a, GM_ADDR b, GM_ADDR pa, GM_ADDR qb, GM_ADDR rb, GM_ADDR ringBuf,
    GM_ADDR c, CsyrkxSplitABTilingData splitTiling, CBlas3GemmTilingData gemmTiling,
    CsyrkxCombineTilingData combineTiling);

void csyrkx_mix_fused_t_kernel_do(
    uint32_t blockDim, void* stream, GM_ADDR a, GM_ADDR b, GM_ADDR pa, GM_ADDR qb, GM_ADDR rb, GM_ADDR ringBuf,
    GM_ADDR c, CsyrkxPackTABTilingData packTiling, CBlas3GemmTilingData gemmTiling,
    CsyrkxCombineTilingData combineTiling);

void csyrkx_mix_fused_t_trans_kernel_do(
    uint32_t blockDim, void* stream, GM_ADDR a, GM_ADDR b, GM_ADDR pa, GM_ADDR qb, GM_ADDR rb, GM_ADDR ringBuf,
    GM_ADDR c, CsyrkxTransPackTABTilingData packTiling, CBlas3GemmTilingData gemmTiling,
    CsyrkxCombineTilingData combineTiling);

// Phase 1 (AIC): fused dual-GEMM (Temp_r = QB*PA^T, Temp_i = RB*PA^T) for small-N (64x64) or multi-K-chunk.
void csyrkx_gemm_pair_kernel_do(
    uint32_t blockDim, void* stream, GM_ADDR pa, GM_ADDR qb, GM_ADDR rb, GM_ADDR outR, GM_ADDR outI,
    CBlas3GemmTilingData tiling, bool useSmallTile);

// Phase 2 (AIV): complex alpha/beta combine and uplo writeback (also scale-only path).
void csyrkx_combine_kernel_do(
    uint32_t blockDim, void* stream, GM_ADDR pr, GM_ADDR pi, GM_ADDR c, GM_ADDR a, GM_ADDR b,
    CsyrkxCombineTilingData tiling, CsyrkxDirectTilingData repairTiling);

// Direct AIV tiny path (n <= 96 && k <= 64, single kernel, zero workspace).
void csyrkx_tiny_kernel_do(
    uint32_t blockDim, void* stream, GM_ADDR a, GM_ADDR b, GM_ADDR c, CsyrkxDirectTilingData tiling);

// Direct AIV skinny-N long-K path (n <= 32 && k > 64, single kernel, zero workspace).
void csyrkx_skinny_n_kernel_do(
    uint32_t blockDim, void* stream, GM_ADDR a, GM_ADDR b, GM_ADDR c, CsyrkxDirectTilingData tiling);

// Direct AIV Brcb+Mul+Add low-K path (n > 96 && k <= 8, single kernel, zero workspace, zero ringBuf HBM).
void csyrkx_brcb_low_k_kernel_do(
    uint32_t blockDim, void* stream, GM_ADDR a, GM_ADDR b, GM_ADDR c, CsyrkxDirectTilingData tiling);

// Direct Interleaved-Complex Single-GEMM L2-Ring MIX path (n > 384 && k <= 32 && beta in {(1,0), (0,0)}):
// compact 2.5 MiB L2 ring, single Mmad + full-bandwidth non-atomic Fixpipe, single-Axpy AIV combine.
void csyrkx_direct_fixpipe_mix_kernel_do(
    uint32_t blockDim, void* stream, GM_ADDR a, GM_ADDR b, GM_ADDR aPacked, GM_ADDR bPacked, GM_ADDR ringBuf,
    GM_ADDR c, CsyrkxDirectFixpipeTilingData tiling);

// Compile-time singleK of the Matmul static tiling.
uint32_t csyrkx_gemm_single_k();
