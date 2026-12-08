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
 * \file csyrk_ex_kernel.h
 * \brief Interleaved complex-int8 type and kernel launchers for aclblasCsyrkEx (arch35).
 */

#pragma once

#include <cstdint>
#include "acl/acl.h"
#include "csyrk_tiling_data.h"

#ifndef GM_ADDR
#define GM_ADDR uint8_t*
#endif

/** Interleaved 2-byte complex-int8 element (CUDA_C_8I layout). */
struct aclblasComplex8i {
    int8_t real;
    int8_t imag;
};

struct CsyrkExDirectTilingData {
    uint32_t n;
    uint32_t k;
    uint32_t lda;
    uint32_t ldc;
    uint32_t isTransN;
    uint32_t isUpper;
    uint32_t isInt8;
    float alphaReal;
    float alphaImag;
    float betaReal;
    float betaImag;
};

struct CsyrkExBetaScaleTilingData {
    uint32_t n;
    uint32_t ldc;
    uint32_t isUpper;
    uint32_t isBetaZero;
    float betaReal;
    float betaImag;
};

// Deinterleave complex8i A -> FP32 Ar, Ai with 32B-aligned outLdc (zero-padded tail).
// issue #1788: 返回发射状态（发射前预清线程残留错误），host 据此判别（对齐 7432be7 口径）
aclError csyrk_ex_deinterleave_int8_kernel_do(
    GM_ADDR a, GM_ADDR ar, GM_ADDR ai, const CsyrkDeinterleaveTilingData& tiling, uint32_t numBlocks, void* stream);

// Deinterleave complex64 A -> FP32 Ar, Ai with 32B-aligned outLdc (safe for all nRows, zero-padded tail).
aclError csyrk_ex_deinterleave_fp32_kernel_do(
    GM_ADDR a, GM_ADDR ar, GM_ADDR ai, const CsyrkDeinterleaveTilingData& tiling, uint32_t numBlocks, void* stream);

// Single-kernel SIMT direct path for small shapes (supports both complex64 and complex8i, host or device scalars).
aclError csyrk_ex_direct_kernel_do(
    GM_ADDR a, GM_ADDR c, const CsyrkExDirectTilingData& tiling, uint32_t numBlocks, void* stream);

// Beta-only triangle scale (k == 0 or alpha == (0,0), beta != (1,0)).
aclError csyrk_ex_beta_scale_kernel_do(
    GM_ADDR c, const CsyrkExBetaScaleTilingData& tiling, uint32_t numBlocks, void* stream);

// Fused deinterleave + HF32 residual (reads complex64 A once, writes Ar/Ai/ArLow/AiLow).
aclError csyrk_ex_deinterleave_hf32_kernel_do(
    GM_ADDR a, GM_ADDR ar, GM_ADDR ai, GM_ADDR arLow, GM_ADDR aiLow, const CsyrkDeinterleaveTilingData& tiling,
    uint32_t numBlocks, void* stream);

// MicroAPI SIMD fast combine for alpha=(1,0), beta=(0,0) on uplo triangle.
aclError csyrk_ex_combine_simd_kernel_do(
    GM_ADDR temp, GM_ADDR c, uint32_t n, uint32_t ldc, uint32_t isUpper, uint32_t numBlocks, void* stream);

// Contiguous 3-plane pack (R, I, R+I) for on-chip MIX kernel when k > 16.
aclError csyrk_ex_pack_onchip_kernel_do(
    GM_ADDR a, GM_ADDR packed, uint32_t total, uint32_t plane, uint32_t numBlocks, void* stream);

// MicroAPI 64-lane SIMD direct path for small complex64 OP_N shapes (n <= 64, k <= 128).
aclError csyrk_ex_small_simd_kernel_do(
    GM_ADDR a, GM_ADDR c, const CsyrkExDirectTilingData& tiling, uint32_t numBlocks, void* stream);
