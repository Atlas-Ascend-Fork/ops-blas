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
 * \file ctrttp_tiling_data.h
 * \brief Tiling data definition for aclblasCtrttp (arch22 / dav-2201).
 */

#pragma once

#include <cstdint>

// uplo encoding shared by host and kernel: 0 = ACLBLAS_LOWER, 1 = ACLBLAS_UPPER.
constexpr uint32_t CTRTTP_UPLO_LOWER = 0U;
constexpr uint32_t CTRTTP_UPLO_UPPER = 1U;

struct CtrttpTilingData {
    uint32_t n;          // triangular matrix order
    uint32_t lda;        // leading dimension of A (>= max(1, n))
    uint32_t uplo;       // CTRTTP_UPLO_LOWER / CTRTTP_UPLO_UPPER
    uint32_t useCoreNum; // number of AIV cores taking part
};
