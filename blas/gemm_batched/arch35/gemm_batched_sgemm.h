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

#include <cstdint>
#include "cann_ops_blas.h"

// Internal grouped dispatch contract: products use contiguous column-major FP32
// batches with row stride rounded up to GEMM_BATCHED_L0C_C0. A null product asks
// dispatch to reserve the current group's product in the handle workspace.
struct GemmBatchedSgemmWorkspace {
    uint8_t* product = nullptr;
    // Set only after the Cube product launch succeeds, even if epilogue fails.
    bool productSubmitted = false;
};

aclblasStatus_t GemmBatchedSgemmWithWorkspace(
    aclblasHandle_t handle, aclblasOperation_t transa, aclblasOperation_t transb, int m, int n, int k,
    const float* alpha, const float* const Aarray[], int lda, const float* const Barray[], int ldb, const float* beta,
    float* const Carray[], int ldc, int batchCount, GemmBatchedSgemmWorkspace* workspace);
