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
 * \file csyrkx_tiling_data.h
 * \brief Tiling structures for aclblasCsyrkx on Atlas A2/A3 (arch22).
 */

#pragma once

#include <cstdint>
#include "common/helper/complex_blas3_tiling_data.h"

// Small Cube tile size for small-to-medium N (n <= 384) to maximize AIC core utilization.
constexpr uint32_t CSYRKX_SMALL_CUBE_TILE = 64U;

// Ring buffer geometry for fused MIX (1 AIC : 2 AIV) GEMM+Combine kernel:
//   2 ping-pong slots per AIC unit (dual-plane Pr+Pi = 5 MiB) for general MIX,
//   4 deep ring slots per AIC unit (single-plane interleaved = 5 MiB) for direct interleaved MIX.
constexpr uint32_t CSYRKX_MIX_RING_SLOTS = 2U;
constexpr uint32_t CSYRKX_DF_RING_SLOTS = 4U;
constexpr uint32_t CSYRKX_MIX_TILE_FLOATS = CBLAS3_TILE_M * CBLAS3_TILE_N; // 16384 floats (64 KiB)

// Exact power-of-two range scaling (2^-24 / 2^24) to prevent intermediate fp32 overflow
// when multiplying FLT_MAX-scale inputs with moderate/large operands while preserving full
// mantissa accuracy for all normal inputs >= 2^-102 (~2e-31).
constexpr float CSYRKX_RANGE_SCALE_DOWN = 1.0F / 16777216.0F; // 2^-24
constexpr float CSYRKX_RANGE_SCALE_UP = 16777216.0F;          // 2^24

// Phase 0 (AIV, trans=N): fused split of A and B into three 32B-aligned K-concatenated real operands:
//   PA = scaleDown * [Ar | Ai]
//   QB = [Br | -Bi]
//   RB = [Bi | Br]
struct CsyrkxSplitABTilingData {
    uint32_t rows;        // logical rows as stored (n)
    uint32_t rowsPad;     // padded rows aligned to 8 floats (32B); tail [rows..rowsPad) zeroed
    uint32_t cols;        // logical cols as stored (k)
    uint32_t lda;         // leading dimension of A, in complex elements
    uint32_t ldb;         // leading dimension of B, in complex elements
    uint32_t packedLd;    // row stride of each packed buffer, in floats
    uint32_t blockStride; // offset from first half to second half, in floats
    uint32_t colStride;   // offset between consecutive input columns, in floats
    uint32_t chunkElems;  // per-task row chunk size (allows 2D parallelism when cols is small)
    float scaleDown;      // exact power-of-two range scale applied to PA (1.0F if disabled)
};

// Phase 0 (AIV, trans=T/C): batched interleaved-K pack into 32B-aligned buffers:
//   PA[j, 2p..2p+1] = [Ar[p,j],  Ai[p,j]]  (skipped when A is already contiguous & 32B-aligned)
//   QB[j, 2p..2p+1] = [Br[p,j], -Bi[p,j]]
//   RB[j, 2p..2p+1] = [Bi[p,j],  Br[p,j]]
//   When skipPA==0, scaleDown is applied to PA; when skipPA==1, scaleDown is applied to QB and RB.
struct CsyrkxPackTABTilingData {
    uint32_t n;       // logical n (columns of A, B)
    uint32_t nPad;    // n rounded up to 8 floats (32B); rows [n..nPad) zeroed
    uint32_t k;       // logical k (rows of A, B)
    uint32_t k2Pad;   // 2*k rounded up to 8 floats (32B); tail [2*k..k2Pad) zeroed
    uint32_t lda;     // leading dimension of A, in complex elements
    uint32_t ldb;     // leading dimension of B, in complex elements
    uint32_t skipPA;  // 1 when PA aliases caller's A directly (zero copy)
    float scaleDown;  // exact power-of-two range scale applied to PA (or QB/RB if skipPA==1)
};

// Phase 0 (AIV, trans=T/C -> MatmulTransLeft layout): 5HD transpose+deinterleave A,B (k x n)
// into PA/QB/RB ((2*k) x nPad, packedLd = nPad), eliminating unaligned K-stride ND2NZ stalls.
struct CsyrkxTransPackTABTilingData {
    uint32_t n;       // logical n (columns of A, B)
    uint32_t nPad;    // n rounded up to 8 floats (32B)
    uint32_t k;       // logical k (rows of A, B)
    uint32_t lda;     // leading dimension of A, in complex elements
    uint32_t ldb;     // leading dimension of B, in complex elements
    float scaleDown;  // exact power-of-two range scale applied to PA
};

// Phase 2 (AIV): apply complex alpha/beta to Temp_r and Temp_i and write back
// only the uplo triangle of C. Also serves as the standalone scale-only kernel
// and carries the combine parameters for the fused MIX GEMM+Combine kernel.
struct CsyrkxCombineTilingData {
    uint32_t n;
    uint32_t ldc;           // leading dimension of C, in complex elements
    uint32_t tempLdc;       // row stride of Temp_r / Temp_i, in floats
    uint32_t uploMode;      // CBLAS3_UPLO_UPPER / CBLAS3_UPLO_LOWER
    uint32_t skipAlphaTerm; // alpha == 0 or k == 0: skip alpha term entirely
    uint32_t isBetaZero;    // beta == 0: do not read C_old
    float alphaRe;
    float alphaIm;
    float betaRe;
    float betaIm;
};

// Single-kernel AIV direct paths (zero workspace):
//   - tiny path: n <= 96 && k <= 64 (one-shot UB preload of A/B)
//   - skinny-N long-K path: n <= 32 && k > 64 (pair-parallel vector dot product)
struct CsyrkxDirectTilingData {
    uint32_t n;
    uint32_t k;
    uint32_t lda;
    uint32_t ldb;
    uint32_t ldc;
    uint32_t uploMode;   // CBLAS3_UPLO_UPPER / CBLAS3_UPLO_LOWER
    uint32_t isTrans;    // 0: OP_N, 1: OP_T or OP_C (no conjugate)
    uint32_t isBetaZero; // beta == 0: do not read C_old
    float alphaRe;
    float alphaIm;
    float betaRe;
    float betaIm;
    float scaleDown;     // exact power-of-two range scale applied to A (1.0F if disabled)
};

// Direct Interleaved-Complex Single-GEMM L2-Ring MIX path (n > 384, k <= 32, beta == (1,0) or (0,0)):
//   AIV Phase 0 packs scaleDown*A -> A_packed (kSlice x n2Pad) and alpha*B -> B_packed (kSlice x nPad);
//   20 AICs stream interleaved-complex 128x64 (and 64x64 diag) tiles through a compact 2.5 MiB L2 ring
//   at full non-atomic Fixpipe bandwidth (65 GB/s/AIC);
//   40 AIVs fuse scaleUp + beta*C in a single 64-col 2D DMA + single Axpy per tile (zero InterleavePlanes5HD).
struct CsyrkxDirectFixpipeTilingData {
    uint32_t n;
    uint32_t k;
    uint32_t kSlice;      // AlignUp(2*k, 16), in {16, 32, 48, 64}
    uint32_t nPad;        // AlignUp(n, 128) + 64 (row stride of B_packed, in floats)
    uint32_t n2Pad;       // AlignUp(2*n, 128) (row stride of A_packed, in floats)
    uint32_t lda;         // in complex elements
    uint32_t ldb;         // in complex elements
    uint32_t ldc;         // in complex elements
    uint32_t uploMode;    // CBLAS3_UPLO_UPPER / CBLAS3_UPLO_LOWER
    uint32_t isTrans;     // 0: OP_N, 1: OP_T or OP_C
    uint32_t isBetaZero;  // 1: beta==(0,0) overwrite; 0: beta==(1,0) Axpy add
    float alphaRe;
    float alphaIm;
    float scaleDown;      // exact power-of-two range scale applied to A_packed (2^-24 or 1.0)
    float scaleUp;        // inverse scale applied in AIV Axpy/Muls (2^+24 or 1.0)
};
