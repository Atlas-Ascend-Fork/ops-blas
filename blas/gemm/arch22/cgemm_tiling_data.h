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
#include "common/helper/complex_blas3_tiling_data.h"

// Product planes store Ar*Br, Ai*Bi, Ar*Bi and Ai*Br in order.
// The split kernel negates the imaginary part of each conjugated operand.
constexpr uint32_t CGEMM_PRODUCTS = 4;
constexpr uint32_t CGEMM_MAX_CUBE_K = 8192;

struct CgemmProductTiling {
    uint32_t m;
    uint32_t n;
    uint32_t ldA;
    uint32_t ldB;
    uint32_t ldC;
    uint32_t kBase;
    uint32_t kCount;
    uint32_t spatialTile;
    uint32_t parts;
    uint64_t planeA;
    uint64_t planeB;
    uint64_t planeC;
};

struct CgemmCombineTilingData {
    uint32_t m;
    uint32_t n;
    uint32_t ldc;
    uint32_t ldProduct;
    uint32_t productCols;
    uint32_t parts;
    uint32_t hasTemp;
    float alphaRe;
    float alphaIm;
    float betaRe;
    float betaIm;
};

struct CgemmDirectTiling {
    uint32_t m, n, k, lda, ldb, ldc;
    bool transA, transB, conjA, conjB;
    float ar, ai, br, bi;
};

struct CgemmSplitPair {
    CBlas3SplitTilingData a;
    CBlas3SplitTilingData b;
    uint32_t extraBCols;
};
