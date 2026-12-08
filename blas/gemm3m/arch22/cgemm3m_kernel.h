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

#include "common/helper/complex_blas3_tiling_data.h"
#include "cgemm3m_tiling_data.h"

#ifndef GM_ADDR
#define GM_ADDR uint8_t*
#endif

void cgemm3m_split_kernel_do(
    uint32_t blockDim, void* stream, GM_ADDR a, GM_ADDR ar, GM_ADDR ai, GM_ADDR aSum, GM_ADDR b, GM_ADDR br, GM_ADDR bi,
    GM_ADDR bSum, CBlas3SplitTilingData splitA, CBlas3SplitTilingData splitB, uint32_t paddedColumnsA,
    uint32_t paddedColumnsB);

void cgemm3m_padded_split_kernel_do(
    uint32_t blockDim, void* stream, GM_ADDR a, GM_ADDR ar, GM_ADDR ai, GM_ADDR aSum, GM_ADDR b, GM_ADDR br, GM_ADDR bi,
    GM_ADDR bSum, CBlas3SplitTilingData splitA, CBlas3SplitTilingData splitB, uint32_t paddedColumnsA,
    uint32_t paddedColumnsB, bool padRowsA, bool padRowsB);

void cgemm3m_direct_kernel_do(
    uint32_t blocks, void* stream, GM_ADDR a, GM_ADDR b, GM_ADDR c, Cgemm3mDirectTilingData tiling);

void cgemm3m_precise_dot_kernel_do(
    uint32_t blocks, void* stream, GM_ADDR a, GM_ADDR b, GM_ADDR c, Cgemm3mDirectTilingData tiling);

void cgemm3m_cube_kernel_do(
    uint32_t blocks, void* stream, GM_ADDR a, GM_ADDR b, GM_ADDR c, Cgemm3mCubeTilingData tiling, Cgemm3mCubeTile tile);

void cgemm3m_skinny_combine_do(
    uint32_t blockDim, void* stream, GM_ADDR p0, GM_ADDR p1, GM_ADDR p2, GM_ADDR c, Cgemm3mCombineTilingData tiling,
    bool wide);

void cgemm3m_aligned_combine_do(
    uint32_t blockDim, void* stream, GM_ADDR p0, GM_ADDR p1, GM_ADDR p2, GM_ADDR c, Cgemm3mCombineTilingData tiling);

void cgemm3m_single_wave_combine_do(
    uint32_t blockDim, void* stream, GM_ADDR p0, GM_ADDR p1, GM_ADDR p2, GM_ADDR c, Cgemm3mCombineTilingData tiling);

void cgemm3m_reduce_combine_do(
    uint32_t blockDim, void* stream, GM_ADDR p0, GM_ADDR p1, GM_ADDR p2, GM_ADDR c, Cgemm3mCombineTilingData tiling);

void cgemm3m_combine_kernel_do(
    uint32_t blockDim, void* stream, GM_ADDR p0, GM_ADDR p1, GM_ADDR p2, GM_ADDR c, Cgemm3mCombineTilingData tiling);

void cgemm3m_accum_kernel_do(uint32_t blocks, void* stream, GM_ADDR dst, GM_ADDR src, Cgemm3mAccumTilingData tiling);
