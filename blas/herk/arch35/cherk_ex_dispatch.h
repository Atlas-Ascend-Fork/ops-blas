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
#include "cann_ops_blas.h"
#include "cherk3m_ex_kernel.h"

struct CgemmOnchipTilingData;

void Cherk3mOnchip(
    uint32_t blocks, void* stream, uint8_t* a, uint8_t* c, uint8_t* packed, const CgemmOnchipTilingData& t, bool upper,
    bool netlibOrder);

using CherkProduct = aclblasStatus_t (*)(const char*, aclblasHandle_t, const void*, aclblasComplex*, Cherk3mShape);
aclblasStatus_t RunCherkProduct(
    const char* opName, aclblasHandle_t handle, const void* a, aclblasComplex* c, Cherk3mShape shape);
aclblasStatus_t DispatchCherk(
    CherkProduct product, const char* opName, aclblasHandle_t handle, aclblasFillMode_t uplo, aclblasOperation_t trans,
    int n, int k, const float* alpha, const void* A, aclDataType Atype, int lda, const float* beta, aclblasComplex* C,
    aclDataType Ctype, int ldc);
