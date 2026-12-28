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
 * \file csyr2k_kernel.h
 * \brief Kernel launcher declarations for aclblasCsyr2k (arch35).
 */

#pragma once

#include <cstdint>
#include "acl/acl.h"
#include "csyr2k_tiling_data.h"

// Returns the launch status of this phase (ACL_SUCCESS or the launch error).
aclError csyr2k_strict_narrow_kernel_do(
    uint8_t* a, uint8_t* b, uint8_t* alpha, uint8_t* beta, uint8_t* c, const Csyr2kStrictNarrowTilingData& tiling,
    uint32_t numBlocks, void* stream);

// Returns the launch status of this phase (ACL_SUCCESS or the launch error).
aclError csyr2k_half_prepare_kernel_do(
    uint8_t* a, uint8_t* b, uint8_t* alpha, uint8_t* arHalf, uint8_t* arLow, uint8_t* adHalf, uint8_t* adLow,
    uint8_t* asHalf, uint8_t* asLow, uint8_t* brHalf, uint8_t* brLow, uint8_t* biHalf, uint8_t* biLow, uint8_t* bsHalf,
    uint8_t* bsLow, uint8_t* fastFlags, const Csyr2kFastPrepareTilingData& tiling, uint32_t numBlocks, void* stream);

// Returns the launch status of this phase (ACL_SUCCESS or the launch error).
aclError csyr2k_deinterleave_kernel_do(
    uint8_t* a, uint8_t* b, uint8_t* ar, uint8_t* ai, uint8_t* br, uint8_t* bi, uint8_t* fastFlags,
    const Csyr2kDeinterleaveTilingData& tiling, uint32_t numBlocks, void* stream);

// Returns the launch status of this phase (ACL_SUCCESS or the launch error).
aclError csyr2k_gemm_dispatch_kernel_do(
    uint8_t* ar, uint8_t* ai, uint8_t* br, uint8_t* bi, uint8_t* arHalf, uint8_t* arLow, uint8_t* adHalf,
    uint8_t* adLow, uint8_t* asHalf, uint8_t* asLow, uint8_t* brHalf, uint8_t* brLow, uint8_t* biHalf, uint8_t* biLow,
    uint8_t* bsHalf, uint8_t* bsLow, uint8_t* t1, uint8_t* t2, uint8_t* t3, uint8_t* t4, uint8_t* fastFlags,
    const Csyr2kGemmTilingData& tiling, uint32_t numBlocks, void* stream);

// Returns the launch status of this phase (ACL_SUCCESS or the launch error).
aclError csyr2k_partial_accumulate_kernel_do(
    uint8_t* t1, uint8_t* t2, uint8_t* t3, uint8_t* t4, uint8_t* t5, uint8_t* t6, uint8_t* t7, uint8_t* t8,
    const Csyr2kPartialAccumulateTilingData& tiling, uint32_t numBlocks, void* stream);

// Returns the launch status of this phase (ACL_SUCCESS or the launch error).
aclError csyr2k_gemm_mix_epilogue_kernel_do(
    uint8_t* a, uint8_t* b, uint8_t* ar, uint8_t* ai, uint8_t* br, uint8_t* bi, uint8_t* arHalf, uint8_t* arLow,
    uint8_t* adHalf, uint8_t* adLow, uint8_t* asHalf, uint8_t* asLow, uint8_t* brHalf, uint8_t* brLow, uint8_t* biHalf,
    uint8_t* biLow, uint8_t* bsHalf, uint8_t* bsLow, uint8_t* t1, uint8_t* t2, uint8_t* t3, uint8_t* t4,
    uint8_t* fastFlags, uint8_t* alpha, uint8_t* beta, uint8_t* c, const Csyr2kGemmTilingData& gemmTiling,
    const Csyr2kDeinterleaveTilingData& deinterleaveTiling, const Csyr2kCombineTilingData& combineTiling,
    uint32_t numBlocks, void* stream);

// Returns the launch status of this phase (ACL_SUCCESS or the launch error).
aclError csyr2k_combine_kernel_do(
    uint8_t* t1, uint8_t* t2, uint8_t* t3, uint8_t* t4, uint8_t* fastFlags, uint8_t* alpha, uint8_t* beta, uint8_t* c,
    const Csyr2kCombineTilingData& tiling, uint32_t numBlocks, void* stream);
