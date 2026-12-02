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

#include <cstddef>
#include <cstdint>

#if defined(__CCE_AICORE__)
#define GB22_HOST_DEV __host__ __aicore__ inline
#else
#define GB22_HOST_DEV inline
#endif

// Bitflags for GemmBatched22Tiling::flags.
constexpr uint32_t GB22_FLAG_BETA_ZERO = 1U << 0;
constexpr uint32_t GB22_FLAG_SWIZZLE = 1U << 1;

struct alignas(8) GemmBatched22Tiling {
    int32_t m;
    int32_t n;
    int32_t k;
    int32_t lda;
    int32_t ldb;
    int32_t ldc;
    int32_t transA;
    int32_t transB;
    uint32_t batchCount;
    uint32_t profile;
    uint32_t splitK;
    uint32_t splitParts;
    uint32_t ringTileElems;
    uint32_t flags;
    float alpha;
    float beta;
};

static_assert(sizeof(GemmBatched22Tiling) == 64, "GemmBatched22Tiling size check");

GB22_HOST_DEV void ComputeSmallCubeLayout(
    uint32_t m, uint32_t n, uint32_t k, uint32_t elemBytes, uint32_t& mPad, uint32_t& nPad, uint32_t& kPad,
    uint32_t& group)
{
    mPad = ((n + 15U) / 16U) * 16U;
    nPad = ((m + 15U) / 16U) * 16U;
    kPad = ((k + 15U) / 16U) * 16U;
    const uint32_t aElems = mPad * kPad;
    const uint32_t bElems = kPad * nPad;
    const uint32_t cElems = mPad * nPad;
    if (elemBytes == 0U || aElems == 0U || bElems == 0U || cElems == 0U) {
        group = 1U;
        return;
    }
    const uint32_t gA = 32768U / (aElems * elemBytes);
    const uint32_t gB = 32768U / (bElems * elemBytes);
    const uint32_t gC = 16384U / cElems;
    const uint32_t gL1 = 262144U / ((aElems + bElems) * elemBytes);
    uint32_t g = 16U;
    if (gA < g) {
        g = gA;
    }
    if (gB < g) {
        g = gB;
    }
    if (gC < g) {
        g = gC;
    }
    if (gL1 < g) {
        g = gL1;
    }
    if (elemBytes == 4U && (aElems * elemBytes >= 16384U || bElems * elemBytes >= 16384U)) {
        g = 1U;
    }
    group = (g < 1U) ? 1U : g;
}
