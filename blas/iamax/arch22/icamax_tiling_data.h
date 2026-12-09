/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file icamax_tiling_data.h
 * \brief Tiling data shared by the host and the device kernel of aclblasIcamax (arch22, Atlas A2/A3).
 *
 * The logical vector is split into groups of ICAMAX_GROUP_COMPLEX complex elements (32 complex = 256 B),
 * so every core start is 32 B aligned and the contiguous path can use plain DataCopy.  Each core keeps
 * a (value, index) summary in the handle workspace; core 0 merges the summaries after SyncAll().
 */

#pragma once

#include <cstdint>

// Complex elements per splitting group: 32 * 8 B = 256 B.
constexpr uint32_t ICAMAX_GROUP_COMPLEX = 32U;
// Complex elements per UB tile: 4096 * 8 B = 32 KB per buffer (two buffers = 64 KB of UB).
// 2 * 4096 floats / 64 = 128 repeats, below the 255-repeat per-call limit.
constexpr uint32_t ICAMAX_TILE_COMPLEX = 4096U;
// Workspace words per core: one float value + one uint32 index bit pattern.
constexpr uint32_t ICAMAX_WORKSPACE_WORDS_PER_CORE = 2U;
// The strided path copies one contiguous stride span into UB and Gathers it back to a compact
// tile; this bounds the span at the input buffer size (32 KB of floats).
constexpr uint32_t ICAMAX_SPAN_FLOATS = 4095U;
// Sentinel index stored when a core found no candidate (all-NaN range).
constexpr uint32_t ICAMAX_INVALID_INDEX = 0xFFFFFFFFU;

struct IcamaxTilingData {
    uint32_t n;               // logical complex element count
    uint32_t incx;            // stride of x, >= 1 on the computing path
    uint32_t usedCoreNum;     // AIV cores taking part
    uint32_t perCoreGroups;   // base number of 32-complex groups per core
    uint32_t remainderGroups; // the first remainderGroups cores take one extra group
    uint32_t tailCount;       // complex elements left over, appended to the last core (< 32)
    uint32_t strideChunk;     // complex elements per tile on the strided path (0 when incx == 1)
    uint32_t offsetStart;     // workspace float index of the gather offsets (strided path)
};
