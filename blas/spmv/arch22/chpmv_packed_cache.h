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
#include "chpmv_compute.h"

// Pair complex products by column; optionally cache the triangle for n <= 64.
// Separate Gather indices and product storage cannot alias the packed input.
class ChpmvPackedCache {
public:
    template <bool Packed = true>
    __aicore__ inline void Init(AscendC::TPipe* pipe)
    {
        if constexpr (Packed) {
            pipe->InitBuffer(apBuffer, CHPMV_PACKED_SMALL_BYTES);
            pipe->InitBuffer(indexBuffer, INDEX_BYTES);
        }
        pipe->InitBuffer(productBuffer, PRODUCT_BYTES);
        products = productBuffer.Get<float>();
        if constexpr (Packed) {
            ap = apBuffer.Get<float>();
            index = indexBuffer.Get<uint32_t>();
            auto signedIndex = indexBuffer.Get<int32_t>();
            AscendC::CreateVecIndex(signedIndex, int32_t(0), INDEX_COUNT);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Muls(signedIndex, signedIndex, int32_t(sizeof(float)), INDEX_COUNT);
            AscendC::PipeBarrier<PIPE_V>();
        }
    }
    __aicore__ inline void Load(const AscendC::GlobalTensor<float>& gm, uint32_t n)
    {
        AscendC::DataCopyPad(
            ap, gm, AscendC::DataCopyExtParams{1, n * (n + 1) / 2 * COMPLEX_BYTES, 0, 0, 0},
            AscendC::DataCopyPadExtParams<float>{false, 0, 0, 0});
    }
    __aicore__ inline void Tile(
        AscendC::LocalTensor<float> matrix, const ChpmvTilingData& t, uint32_t start, uint32_t rows, uint32_t base,
        uint32_t count, bool mirror)
    {
        const uint32_t columns = mirror ? rows : count;
        const uint32_t length = mirror ? count : rows;
        for (uint32_t i = 0; i < columns; ++i) {
            const uint32_t col = (mirror ? start : base) + i;
            const uint32_t row = mirror ? base : start;
            const uint64_t offset = chpmv::Column(col, t) + row - (t.upper ? 0 : col);
            AscendC::Gather(matrix[i * CHPMV_ROWS * 2], ap, index, offset * COMPLEX_BYTES, length * 2);
        }
        AscendC::PipeBarrier<PIPE_V>();
    }

    // Store each column's real and imaginary products in adjacent vector repeats.
    // The accumulator's two components are adjacent too; each repeat retains
    // exactly the original scalar column order and FP32 addition sequence.
    __aicore__ inline void Combine(AscendC::LocalTensor<float> matrix, uint8_t count)
    {
        constexpr uint32_t component = CHPMV_ROWS * CHPMV_COLS;
        AscendC::Sub(
            products, matrix, matrix[component], uint64_t(64), count,
            {1, 1, 1, COLUMN_BLOCKS, VECTOR_BLOCKS, VECTOR_BLOCKS});
        AscendC::Add(
            products[CHPMV_ROWS], matrix[2 * component], matrix[3 * component], uint64_t(64), count,
            {1, 1, 1, COLUMN_BLOCKS, VECTOR_BLOCKS, VECTOR_BLOCKS});
    }
    __aicore__ inline void Accumulate(AscendC::LocalTensor<float> output, uint32_t column)
    {
        AscendC::Add<float, false>(
            output, output, products[2 * CHPMV_ROWS * column], uint64_t(0), uint8_t(2),
            {1, 1, 1, VECTOR_BLOCKS, VECTOR_BLOCKS, VECTOR_BLOCKS});
    }

private:
    static constexpr uint8_t VECTOR_BLOCKS = CHPMV_ROWS * sizeof(float) / CHPMV_ALIGNMENT;
    static constexpr uint8_t COLUMN_BLOCKS = 2 * VECTOR_BLOCKS;
    static constexpr uint32_t PRODUCT_BYTES = CHPMV_PAIR_PRODUCT_BYTES;
    static_assert(CHPMV_ROWS == 64);
    static constexpr uint32_t COMPLEX_BYTES = 2 * sizeof(float);
    static constexpr uint32_t INDEX_COUNT = 2 * CHPMV_ROWS;
    static constexpr uint32_t INDEX_BYTES = INDEX_COUNT * sizeof(uint32_t);
    static_assert(CHPMV_ROWS == CHPMV_COLS && CHPMV_PACKED_SMALL_N <= CHPMV_ROWS);
    static_assert(CHPMV_PACKED_SMALL_BYTES % CHPMV_ALIGNMENT == 0);
    AscendC::TBuf<AscendC::TPosition::VECCALC> apBuffer, indexBuffer, productBuffer;
    AscendC::LocalTensor<float> ap, products;
    AscendC::LocalTensor<uint32_t> index;
};
