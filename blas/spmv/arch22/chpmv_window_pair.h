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

// Products 1/3 are dead after complex Sub/Add. Reuse these planes to
// interleave the two live sums, without touching products 0/2 or adding UB.
class ChpmvWindowPair {
    static constexpr uint32_t ROWS = CHPMV_WINDOW_ROWS;
    static constexpr uint32_t HALF_COLS = CHPMV_COLS / 2;
    static constexpr uint32_t COMPONENT = ROWS * CHPMV_COLS;
    static constexpr uint16_t ROW_BLOCKS = ROWS * sizeof(float) / CHPMV_ALIGNMENT;
    static_assert(ROWS == 128 && CHPMV_COLS == 64);
    static_assert(2 * HALF_COLS * ROWS == COMPONENT);

public:
    __aicore__ static inline void Rearrange(AscendC::LocalTensor<float> matrix, uint32_t count)
    {
        AscendC::PipeBarrier<PIPE_V>();
        for (uint32_t first = 0; first < count; first += HALF_COLS) {
            const uint16_t cols = static_cast<uint16_t>(chpmv::Min(HALF_COLS, count - first));
            const uint32_t destination = (first == 0 ? 1 : 3) * COMPONENT;
            const AscendC::DataCopyParams copy{cols, ROW_BLOCKS, 0, ROW_BLOCKS};
            AscendC::DataCopy(matrix[destination], matrix[first * ROWS], copy);
            AscendC::DataCopy(matrix[destination + ROWS], matrix[2 * COMPONENT + first * ROWS], copy);
        }
    }
    __aicore__ static inline void Accumulate(
        AscendC::LocalTensor<float> output, AscendC::LocalTensor<float> matrix, uint32_t column, uint8_t repeats)
    {
        const uint32_t plane = column < HALF_COLS ? COMPONENT : 3 * COMPONENT;
        const uint32_t offset = plane + 2 * ROWS * (column % HALF_COLS);
        // A diagonal slice has <=64 rows and must skip the other slice in
        // each 128-row output plane; ordinary tiles can use all four repeats.
        const uint8_t stride = repeats == 1 ? ROW_BLOCKS : ROW_BLOCKS / 2;
        AscendC::Add<float, false>(
            output, output, matrix[offset], uint64_t(0), static_cast<uint8_t>(2 * repeats),
            {1, 1, 1, stride, stride, stride});
    }
};
