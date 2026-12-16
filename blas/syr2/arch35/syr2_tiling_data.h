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

constexpr uint32_t SYR2_ARCH35_TILE_M = 4096U;
constexpr uint32_t SYR2_ARCH35_COL_CHUNK = 128U;
constexpr uint32_t SYR2_ARCH35_WIN_MAX_ELEMS = 4096U;

struct Syr2TilingData {
    uint32_t numBlocks;
    uint32_t numPairs;
    uint32_t tileM;
    uint32_t n;
    uint32_t lda;
    uint32_t uplo;
    float alpha;
    int64_t incx;
    int64_t incy;
};
