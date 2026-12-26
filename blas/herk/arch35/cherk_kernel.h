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
 * \file cherk_kernel.h
 * \brief Declaration of kernel launchers for aclblasCherk (arch35).
 *        Shared by host.cpp and kernel.cpp.
 *
 *        Phase 1 (AIC GEMM) reuses gemm_kernel_do from blas/gemm/arch35/gemm_kernel.h.
 *        Phase 0 and Phase 2 kernels are declared here.
 */

#pragma once

#include <cstdint>
#include "acl/acl.h"
#include "cherk_tiling_data.h"

// Phase 0: Deinterleave complex A → Ar, Ai (AIV-only)
// Reads complex A from GM, splits into real/imag float matrices in GM.
// Returns the launch status of this phase (ACL_SUCCESS or the launch error).
aclError cherk_deinterleave_kernel_do(
    uint8_t* a, uint8_t* ar, uint8_t* ai, const CherkDeinterleaveTilingData& tiling, uint32_t numBlocks, void* stream);

// Phase 2: Combine/Scale/Hermitian kernel (AIV-only)
// Merges 4 real GEMM results (t1..t4) into complex C with alpha/beta scaling and Hermitian constraint.
//   Cr = t1 + t2 (symmetric), Ci = t3 - t4 (anti-symmetric, diagonal = 0)
//   C = alpha * (Cr + i*Ci) + beta * C_old
//   Only writes uplo triangle; diagonal imaginary part is forced to zero.
// Returns the launch status of this phase (ACL_SUCCESS or the launch error).
aclError cherk_combine_kernel_do(
    uint8_t* t1, uint8_t* t2, uint8_t* t3, uint8_t* t4, uint8_t* c, const CherkCombineTilingData& tiling,
    uint32_t numBlocks, void* stream);
