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

#ifndef GM_ADDR
#define GM_ADDR uint8_t*
#endif

constexpr uint32_t HGEMM_CUBE_TILE = 128;
constexpr uint32_t HGEMM_WIDE_TILE = 256;
constexpr uint32_t HGEMM_VECTOR_TILE = 1024;
constexpr uint32_t HGEMM_MAX_CUBE_K = 8192;
constexpr uint32_t HGEMM_K_PANEL = 256;
constexpr uint32_t HGEMM_COPY_ELEMENTS = 16384;
struct HgemmCopyShape {
    uint32_t rows, cols, srcLd, dstLd, dstCols;
    bool pad;
};
struct HgemmLayout {
    int32_t m, n, k;
    int32_t lda, ldb, ldc;
    int32_t transA, transB;
    float alpha, beta;
    uint32_t parts = 1;
    uint32_t cubeTile = HGEMM_CUBE_TILE;
};

void HgemmCube(
    uint32_t blocks, void* stream, GM_ADDR a, GM_ADDR b, GM_ADDR product, HgemmLayout layout, bool halfOutput);
void HgemmFinish(uint32_t blocks, void* stream, GM_ADDR product, GM_ADDR c, HgemmLayout layout, uint32_t productLd);
void HgemmDirect(uint32_t blocks, void* stream, GM_ADDR a, GM_ADDR b, GM_ADDR c, HgemmLayout layout);
void HgemmCopy(uint32_t blocks, void* stream, GM_ADDR src, GM_ADDR dst, HgemmCopyShape shape);
