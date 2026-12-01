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

constexpr uint32_t CHPMV_ROWS = 64;
constexpr uint32_t CHPMV_COLS = 64;
constexpr uint32_t CHPMV_ALIGNMENT = 32;
constexpr uint32_t CHPMV_SCALAR_MAX_N = 31;
constexpr uint32_t CHPMV_TINY_SCALAR_N = 9;
constexpr uint32_t CHPMV_SCALAR_UPPER_N = 27;
constexpr uint32_t CHPMV_SMALL_MIN_N = 16;
constexpr uint32_t CHPMV_SMALL_N = 32;
constexpr uint32_t CHPMV_PACKED_SMALL_N = 64;
constexpr uint32_t CHPMV_PACKED_SINGLE_N = 15;
constexpr uint32_t CHPMV_PACKED_MULTI_MIN_N = 24;
constexpr uint32_t CHPMV_PACKED_FOUR_ROWS_N = 48;
constexpr uint32_t CHPMV_SCALAR_CACHE = 1;
constexpr uint32_t CHPMV_VECTOR_CACHE = 2;
constexpr uint32_t CHPMV_SCALE_ONLY = 3;
constexpr uint32_t CHPMV_SCALE_TINY = 4;
constexpr uint32_t CHPMV_PAIR_CACHE = 5;
constexpr uint32_t CHPMV_PREPARED_CACHE = 6;
constexpr uint32_t CHPMV_WIDE_X_CACHE = 7;
constexpr uint32_t CHPMV_PAIRED_STRIDED_X_CACHE = 8;
constexpr uint32_t CHPMV_PAIRED_X_MIN_STRIDE = 4;
constexpr uint32_t CHPMV_SHORT_X_MAX_STRIDE = 8;
constexpr uint64_t CHPMV_MAX_DMA_X_STRIDE = UINT32_MAX / (2 * sizeof(float)) + 1;
constexpr uint32_t CHPMV_PREPARED_X_BYTES = (4 * CHPMV_COLS * 9 + CHPMV_COLS) * sizeof(float);
constexpr uint32_t CHPMV_PAIR_PRODUCT_BYTES = 2 * CHPMV_ROWS * CHPMV_COLS * sizeof(float);
constexpr uint32_t CHPMV_SCALE_TINY_ROWS = 4;
constexpr uint32_t CHPMV_SCALE_TINY_MAX_ROWS = 8;
constexpr uint32_t CHPMV_SCALE_STRIDED_GRAIN = 32;
constexpr uint32_t CHPMV_SCALE_GRAIN = 256;
constexpr uint64_t CHPMV_SCALE_MAX_DMA_GAP = UINT32_MAX / (2 * sizeof(float));
constexpr uint32_t CHPMV_PACKED_SMALL_BYTES = CHPMV_PACKED_SMALL_N * (CHPMV_PACKED_SMALL_N + 1) / 2 * 8;
constexpr uint32_t CHPMV_SMALL_MATRIX_BYTES = CHPMV_SMALL_N * (CHPMV_SMALL_N + 1) / 2 * 8;
constexpr uint32_t CHPMV_SMALL_X_BYTES = CHPMV_SMALL_N * 8;
constexpr uint32_t CHPMV_SMALL_Y_BYTES = CHPMV_SMALL_N * 8;
constexpr uint32_t CHPMV_X_PADDING_BYTES = CHPMV_COLS * 2 * sizeof(float);
constexpr uint32_t CHPMV_MATRIX_BYTES = 4 * CHPMV_ROWS * CHPMV_COLS * sizeof(float);
constexpr uint32_t CHPMV_SCRATCH_BYTES = 20 * CHPMV_ROWS * sizeof(float);

constexpr uint32_t CHPMV_WINDOW_ROWS = 128;
constexpr uint32_t CHPMV_WINDOW_X_BYTES = 2 * CHPMV_COLS * 8;
// Dense x plus one padded DMA tile and its two gather-index arrays.
constexpr uint32_t CHPMV_WINDOW_STRIDED_X_BYTES = CHPMV_COLS * (CHPMV_ALIGNMENT + 6 * sizeof(float));
constexpr uint32_t CHPMV_WINDOW_UB_BYTES =
    4 * CHPMV_WINDOW_ROWS * CHPMV_COLS * sizeof(float) + 20 * CHPMV_WINDOW_ROWS * sizeof(float) +
    2 * CHPMV_COLS * (CHPMV_WINDOW_ROWS / 64) * 8 * sizeof(float) + CHPMV_WINDOW_X_BYTES;

constexpr uint32_t CHPMV_BROADCAST_BYTES = 2 * CHPMV_COLS * 8 * sizeof(float);

struct ChpmvTilingData {
    uint32_t n = 0;
    uint32_t upper = 0;
    uint32_t numBlocks = 0;
    uint32_t blockRows = 0;
    uint32_t vectorRows = 0;
    uint32_t xBytes = 0;
    uint32_t windowX = 0;
    uint32_t small = 0;
    uint32_t rowBias = 0;
    int64_t incx = 0;
    int64_t incy = 0;
    int64_t xStart = 0;
    int64_t yStart = 0;
    float alphaReal = 0;
    float alphaImag = 0;
    float betaReal = 0;
    float betaImag = 0;
    uint64_t alphaAddress = 0;
    uint64_t betaAddress = 0;
};
