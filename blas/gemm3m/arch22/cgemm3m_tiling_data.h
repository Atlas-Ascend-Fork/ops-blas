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

struct Cgemm3mCombineTilingData {
    uint32_t m;
    uint32_t n;
    uint32_t ldc;     // leading dimension of C, in complex elements
    uint32_t ldRe;    // row stride of the real product plane, in floats
    uint32_t ldIm;    // row stride of the imaginary product plane, in floats
    uint32_t hasTemp; // alpha == 0 or k == 0: the product planes are not valid
    float alphaRe;
    float alphaIm;
    float betaRe;
    float betaIm;
    uint32_t reductionParts = 1U;
    uint32_t reductionStride = 0U;
};

constexpr uint32_t CGEMM3M_UB_BLOCK_BYTES = 32U;
constexpr uint32_t CGEMM3M_DIRECT_REPEAT_BYTES = 256U;
constexpr uint32_t CGEMM3M_VECTOR_ROWS = 32U;
constexpr uint32_t CGEMM3M_DOT_ROWS_PER_TILE = 4U;

struct Cgemm3mDirectTilingData {
    uint32_t m;
    uint32_t n;
    uint32_t k;
    uint32_t lda;
    uint32_t ldb;
    uint32_t ldc;
    uint32_t ta;
    uint32_t tb;
    float alphaRe;
    float alphaIm;
    float betaRe;
    float betaIm;
    uint32_t aBufferBytes = 0U;
    uint32_t bBufferBytes = 0U;
    uint32_t cBufferBytes = 0U;
    uint32_t vectorBufferBytes = 0U;
    uint32_t aCopyBytes = 0U;
    uint32_t bCopyBytes = 0U;
    uint32_t cCopyBytes = 0U;
};

enum class Cgemm3mCubeTile : uint32_t {
    Standard,
    Narrow,
    Medium,
    ShortM,
    ShortN,
};

struct Cgemm3mCubeTilingData {
    int32_t m;
    int32_t n;
    int32_t k;
    int32_t lda;
    int32_t ldb;
    int32_t outputLd;
    bool transA;
    bool transB;
    uint32_t products;
    uint32_t reductionParts;
    uint64_t planeStride;
};

struct Cgemm3mAccumTilingData {
    uint64_t count;
};
