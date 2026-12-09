/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file gemv_strided_batched_tiling_data.h
 * \brief Tiling data definition for aclblasGemvStridedBatched (arch22 / dav-2201).
 */

#pragma once

#include <cstdint>

constexpr uint32_t GEMV_SB_ARCH22_TILE = 2048U;
constexpr uint32_t GEMV_SB_ARCH22_WIN_MAX = 4096U;

// A panel stays resident in UB while one vector repeat reduces each column.
// One FP16 input row occupies a 32-byte DMA block. BF16 panels use a full
// 64-lane FP32 vector and process fewer columns per block for sparse stores.
constexpr uint32_t GEMV_SB_HALF_ROWS = 16;
constexpr uint32_t GEMV_SB_HALF_COLUMNS = 128;
constexpr uint32_t GEMV_SB_BFLOAT_ROWS = 64;
constexpr uint32_t GEMV_SB_BFLOAT_COLUMNS = 16;
constexpr uint32_t GEMV_SB_REVERSE_ROWS = 32;
constexpr uint32_t GEMV_SB_REVERSE_COLUMNS = 3;
// Four 8-column groups, each padding eight 511-row columns to 4096 FP32 lanes.
constexpr uint32_t GEMV_SB_RESIDENT_ROWS = 8 * 64 - 1;
constexpr uint32_t GEMV_SB_RESIDENT_COLUMNS = 32;
constexpr uint32_t GEMV_SB_SPARSE_PAIR_BATCHES = 2;
constexpr uint32_t GEMV_SB_SCALE_ROWS = 1024;
constexpr uint32_t GEMV_SB_SCALE_BATCH_TILE = 4;

namespace gemv_sb {
// Host tiling: zero work or capacity yields no tiles. Subtracting before
// division also avoids overflow of (extent + capacity - 1).
inline uint32_t TileCount(uint32_t extent, uint32_t capacity)
{
    if (extent == 0 || capacity == 0) {
        return 0;
    }
    return 1U + (extent - 1U) / capacity;
}
} // namespace gemv_sb

enum class GemvPanelMode : uint32_t {
    Default = 0,
    FusedSquare = 1,
    CyclicColumn = 2,
    Window = 5,
    LongStripe = 6,
    PhaseWindow = 9,
    ResidualPhase = 10,
    FullBatch = 12,
    ManualNarrowColumn = 16,
    PhaseStripe = 18,
    DeinterleavedSquare = 19,
    MixedCube = 22,
    NarrowPacked = 23,
    TallStaged = 25,
    GatheredShortColumns,
    SingleBfloatColumn,
    ReverseBfloatColumns,
    LongBfloatDot,
    SparseHalfDot,
    StridedRowDot,
    PositiveStrideDot,
    GatheredFloatDot,
    PairedTailDot,
    ContiguousTailInput,
    ShortTail,
    LongTail,
};

struct GemvStridedBatchedTilingData {
    uint32_t dtype;
    uint32_t trans;
    float alpha;
    float beta;
    uint32_t m;
    uint32_t n;
    uint32_t usedCoreNum;
    uint32_t batchCount;
    uint32_t outputsPerSlice;
    uint32_t slices;
    uint32_t groupedBatchWidth;
    GemvPanelMode panelMode;
    uint32_t vecK;
    uint32_t cubeWidth;
    uint32_t prefetchLongPanels;
    uint32_t cubeSplits;
    uint32_t cubeK;
    uint32_t tempPitch;
    uint32_t vectorPitch;
    uint64_t packOffset;
    int32_t lda;
    int32_t incx;
    int32_t incy;
    int64_t strideA;
    int64_t stridex;
    int64_t stridey;
};
