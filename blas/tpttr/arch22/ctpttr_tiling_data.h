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

#include <algorithm>
#include <cstdint>

namespace ctpttr_tiling {
// One slot may load while the preceding slot writes its data back.
constexpr uint32_t PING_PONG_BANKS = 2U;
// Splitting both slots once more lets four independent, short columns overlap.
constexpr uint32_t COLUMN_BANKS = PING_PONG_BANKS * PING_PONG_BANKS;
constexpr uint32_t COMPLEX_BYTES = 2U * sizeof(uint32_t);
// One packed read stream and one expanded write stream share L2.
constexpr uint32_t CACHE_STREAMS = 2U;

// Ascend C local addresses for DataCopyPad must be 32-byte aligned.
constexpr uint32_t LOCAL_TRANSFER_ALIGNMENT = 32U;
constexpr uint32_t LOCAL_TRANSFER_WORDS = LOCAL_TRANSFER_ALIGNMENT / sizeof(uint32_t);
constexpr uint32_t PANEL_BUFFER_REGIONS = 2U * PING_PONG_BANKS;
constexpr uint32_t MIN_COLUMNS_PER_PANEL = 2U;
// Two read banks, two write banks, and a shared offset list for one column.
constexpr uint32_t PANEL_CAPACITY_SHARES = MIN_COLUMNS_PER_PANEL * PANEL_BUFFER_REGIONS + 1U;
constexpr uint32_t MIN_PIPELINE_WORDS = PANEL_CAPACITY_SHARES * LOCAL_TRANSFER_WORDS;

inline uint64_t PowerOfTwoFloor(uint64_t value)
{
    if (value == 0U) {
        return 0U;
    }
    uint64_t result = 1U;
    while (result <= value / 2U)
        result *= 2U;
    return result;
}
// Count the shortest columns excluded from a contiguous window of long columns.
inline uint32_t CacheExcludedColumns(uint32_t n, uint64_t elements, uint64_t budget)
{
    if (budget >= elements)
        return 0U;
    const uint64_t exclude = elements - budget;
    uint32_t first = 0U;
    uint32_t end = n;
    while (first < end) {
        const uint32_t mid = first + (end - first) / 2U;
        const uint64_t shorter = uint64_t(mid) * (uint64_t(mid) + 1U) / 2U;
        if (shorter < exclude)
            first = mid + 1U;
        else
            end = mid;
    }
    return first;
}
} // namespace ctpttr_tiling

struct CtpttrTilingData {
    uint32_t n;
    uint32_t lda;
    uint32_t upper;
    uint32_t useCoreNum;
    uint32_t bankWords;
    uint32_t bankCount;
    uint32_t cacheBoundary;
    uint32_t inputCacheBoundary;
    uint32_t pipelineWords;
};

inline CtpttrTilingData MakeCtpttrTiling(
    uint32_t n, uint32_t lda, bool upper, uint32_t cores, uint64_t ubBytes, uint64_t l2Bytes)
{
    using namespace ctpttr_tiling;
    const uint32_t blocks = std::min(n, cores);
    const uint64_t longBankBytes = PowerOfTwoFloor(ubBytes / PING_PONG_BANKS);
    // Short columns fit entirely in one subdivision of a long transfer slot.
    // Start the deeper queue only if every core has enough independent columns.
    const uint64_t shortBankBytes = longBankBytes / COLUMN_BANKS;
    const bool shortColumns = blocks != 0U && shortBankBytes >= LOCAL_TRANSFER_ALIGNMENT &&
                              uint64_t(n) * COMPLEX_BYTES <= shortBankBytes && n / blocks >= COLUMN_BANKS;
    const uint64_t columnBankBytes = shortColumns ? shortBankBytes : longBankBytes;
    const uint64_t elements = uint64_t(n) * (uint64_t(n) + 1U) / 2U;
    const uint64_t cacheElements = l2Bytes / COMPLEX_BYTES;
    const uint64_t usableUb = ubBytes - ubBytes % LOCAL_TRANSFER_ALIGNMENT;
    // Leave room for one in-flight tile per active core. The remaining bytes
    // budget the read and write payloads; actual line occupancy is device-dependent.
    const uint64_t tileElements = usableUb / COMPLEX_BYTES;
    const bool hasHeadroom = blocks != 0U && cacheElements != 0U && tileElements <= (cacheElements - 1U) / blocks;
    const uint64_t headroom = hasHeadroom ? tileElements * blocks : 0U;
    // Use separate hints when the input and output together exceed L2.
    const bool useWindow =
        usableUb / sizeof(uint32_t) >= MIN_PIPELINE_WORDS && hasHeadroom && elements > cacheElements / CACHE_STREAMS;
    uint64_t cachedInput = 0U;
    uint64_t cachedOutput = 0U;
    if (useWindow) {
        const uint64_t shared = cacheElements - headroom;
        if (elements < shared) {
            cachedInput = elements;
            cachedOutput = shared - elements;
        } else {
            cachedInput = shared / CACHE_STREAMS;
            cachedOutput = shared - cachedInput;
        }
    }
    const uint32_t outputBoundary = useWindow ? CacheExcludedColumns(n, elements, cachedOutput) : 0U;
    const uint32_t inputBoundary = useWindow ? CacheExcludedColumns(n, elements, cachedInput) : n;
    const uint32_t pipelineWords = useWindow ? static_cast<uint32_t>(usableUb / sizeof(uint32_t)) : 0U;
    return {
        n,
        lda,
        upper ? 1U : 0U,
        blocks,
        static_cast<uint32_t>(columnBankBytes / sizeof(uint32_t)),
        shortColumns ? COLUMN_BANKS : PING_PONG_BANKS,
        outputBoundary,
        inputBoundary,
        pipelineWords};
}
