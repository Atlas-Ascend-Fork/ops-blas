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
 * \file cgemm_kernel.h
 * \brief Kernel launcher signatures for CGEMM on arch22, shared by the host and
 *        the kernel translation unit so that the compiler checks both against one
 *        declaration.
 *
 *        GM_ADDR is guarded: on the host side it falls back to a plain pointer,
 *        while the kernel translation unit includes kernel_operator.h first and
 *        therefore keeps AscendC's __gm__ qualified definition.
 */

#pragma once

#include <cstdint>
#include "common/helper/complex_blas3_tiling_data.h"
#include "cgemm_tiling_data.h"

#ifndef GM_ADDR
#define GM_ADDR uint8_t*
#endif

void cgemm_split_kernel_do(
    uint32_t blocks, void* stream, GM_ADDR a, GM_ADDR b, GM_ADDR planesA, GM_ADDR planesB, CgemmSplitPair tiling);

void cgemm_products_do(
    uint32_t blocks, void* stream, GM_ADDR a, GM_ADDR b, GM_ADDR products, bool transposeA, bool transposeB,
    CgemmProductTiling tiling);

void cgemm_combine_kernel_do(uint32_t blocks, void* stream, GM_ADDR products, GM_ADDR c, CgemmCombineTilingData tiling);

void cgemm_direct_do(uint32_t blocks, void* stream, GM_ADDR a, GM_ADDR b, GM_ADDR c, CgemmDirectTiling t);

void cgemm_expand_do(
    uint32_t blocks, void* stream, GM_ADDR a, GM_ADDR packed, GM_ADDR b, GM_ADDR packedB, CgemmDirectTiling t);
void cgemm_interleaved_do(uint32_t blocks, void* stream, GM_ADDR packed, GM_ADDR b, GM_ADDR c, CgemmDirectTiling t);
void cgemm_unpack_do(uint32_t blocks, void* stream, GM_ADDR packed, GM_ADDR c, CgemmDirectTiling t);
