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

constexpr uint32_t SSYRKX_UPLO_UPPER = 121U;
constexpr uint32_t SSYRKX_UPLO_LOWER = 122U;

constexpr uint32_t SSYRKX_TILE_M = 128U;
constexpr uint32_t SSYRKX_TILE_N = 128U;
constexpr uint32_t SSYRKX_MIX_TILE_M = 64U;
constexpr uint32_t SSYRKX_MIX_TILE_N = 256U;
constexpr uint32_t SSYRKX_BASE_K = 64U;
constexpr uint32_t SSYRKX_SINGLE_K = 8192U;
constexpr uint32_t SSYRKX_TEMP_ALIGN = 128U;

struct SsyrkxGemmTilingData {
    uint32_t n;
    uint32_t k;
    uint32_t lda;
    uint32_t ldb;
    uint32_t tempLd;
    uint32_t uploMode;
    uint32_t kBase;
    uint32_t kCount;
    uint32_t enAtomic;
    uint32_t mBlocks;
    uint32_t nBlocks;
};

struct SsyrkxTransposeTilingData {
    uint32_t n;
    uint32_t k;
    uint32_t lda;
    uint32_t ldb;
    uint32_t dstLd;
    uint32_t rowTile;
};

struct SsyrkxCombineTilingData {
    uint32_t n;
    uint32_t k;
    uint32_t lda;
    uint32_t ldb;
    uint32_t ldc;
    uint32_t tempLd;
    uint32_t uploMode;
    uint32_t isTrans;
    uint32_t hasTemp;
    uint32_t flagCount;
    float alpha;
    float beta;
    float safeTempThresh;
};

struct SsyrkxDirectTilingData {
    uint32_t n;
    uint32_t k;
    uint32_t lda;
    uint32_t ldb;
    uint32_t ldc;
    uint32_t uploMode;
    uint32_t rowTile;
    uint32_t colBand;
    float alpha;
    float beta;
    float safeAccThresh;
    float safeCThresh;
};

struct SsyrkxMixTilingData {
    uint32_t n;
    uint32_t k;
    uint32_t lda;
    uint32_t ldb;
    uint32_t ldc;
    uint32_t abLd;
    uint32_t uploMode;
    uint32_t isTrans;
    uint32_t bandW;
    uint32_t slotsPerUnit;
    uint32_t unitNum;
    uint32_t rowTile;
    uint64_t aTOff;
    uint64_t bTOff;
    uint64_t flagOff;
    float alpha;
    float beta;
    float safeAccThresh;
    float safeCThresh;
};
