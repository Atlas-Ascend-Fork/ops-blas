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
 * \file stpsv_kernel_utils.h
 * \brief Shared helpers for tpsv kernel files. Included only from kernel compilation units.
 */

#pragma once

#include <cstdint>

// issue #1809: packed indexes are computed in uint64 (uint32 intermediates of
// j*(j+1)/2 wrap for n >= 65537). The host rejects n > 65535 up front, so the
// uint32 domain would be sufficient today; the 64-bit helpers keep the kernel
// safe on their own, matching the arch35 stpmv packed-index convention.
__aicore__ inline uint64_t TpsvPackedUpperIdx(uint32_t i, uint32_t j)
{
    const uint64_t j64 = static_cast<uint64_t>(j);
    return static_cast<uint64_t>(i) + j64 * (j64 + 1ULL) / 2ULL;
}

__aicore__ inline uint64_t TpsvPackedLowerIdx(uint32_t i, uint32_t j, uint32_t n)
{
    const uint64_t n64 = static_cast<uint64_t>(n);
    const uint64_t j64 = static_cast<uint64_t>(j);
    return static_cast<uint64_t>(i) + (2ULL * n64 - j64 - 1ULL) * j64 / 2ULL;
}

__simt_callee__ inline uint64_t TpsvPackedUpperIdxSimt(uint32_t i, uint32_t j)
{
    const uint64_t j64 = static_cast<uint64_t>(j);
    return static_cast<uint64_t>(i) + j64 * (j64 + 1ULL) / 2ULL;
}

__simt_callee__ inline uint64_t TpsvPackedLowerIdxSimt(uint32_t i, uint32_t j, uint32_t n)
{
    const uint64_t n64 = static_cast<uint64_t>(n);
    const uint64_t j64 = static_cast<uint64_t>(j);
    return static_cast<uint64_t>(i) + (2ULL * n64 - j64 - 1ULL) * j64 / 2ULL;
}
