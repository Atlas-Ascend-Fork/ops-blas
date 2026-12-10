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
 * \file gemv_batched_tiling_data.h
 * \brief Tiling data definition for aclblasGemvBatched (arch22 / dav-2201).
 */

#pragma once

#include <cstdint>

constexpr uint32_t GEMV_BATCHED_DTYPE_HSH = 0U;
constexpr uint32_t GEMV_BATCHED_DTYPE_S = 1U;
constexpr uint32_t GEMV_BATCHED_DTYPE_HSS = 2U;
constexpr uint32_t GEMV_BATCHED_DTYPE_TST = 3U;
constexpr uint32_t GEMV_BATCHED_DTYPE_TSS = 4U;

constexpr uint32_t GEMV_BATCHED_TRANS_N = 0U;
constexpr uint32_t GEMV_BATCHED_TRANS_T = 1U;

constexpr uint32_t GEMV_BATCHED_FLAG_BETA_ZERO = 1U << 0;
constexpr uint32_t GEMV_BATCHED_FLAG_UNIT_X = 1U << 1;
constexpr uint32_t GEMV_BATCHED_FLAG_UNIT_Y = 1U << 2;

struct GemvBatchedTilingData {
    uint32_t dtype;
    uint32_t trans;
    float alpha;
    float beta;
    uint32_t m;
    uint32_t n;
    uint32_t batchCount;
    uint32_t usedCoreNum;
    uint32_t tilesPerBatch;
    uint32_t flags;
    int32_t lda;
    int32_t incx;
    int32_t incy;
};

// Arch22 tiling policy: 40 corresponds to the full AIV count of Atlas 800T A2 (Ascend 910B3,
// 20 AIC / 40 AIV). On 48-AIV devices (Ascend 910B2 / A3), batched GEMV is HBM-bandwidth-bound
// and 40 AIV cores already saturate HBM bandwidth while keeping wave counts aligned for common
// batch sizes (16/20/40/80). Set maxAivCores to 0 to use all available AIV cores without capping.
constexpr uint32_t GEMV_BATCHED_ARCH22_TUNED_CORE_CAP = 40U;

struct GemvBatchedTilingPolicy {
    uint32_t maxAivCores = GEMV_BATCHED_ARCH22_TUNED_CORE_CAP;
};
