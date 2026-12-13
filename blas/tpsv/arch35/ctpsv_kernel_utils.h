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
 * \file ctpsv_kernel_utils.h
 * \brief Shared helpers for ctpsv kernel files. Included only from kernel compilation units.
 */

#pragma once

#include <cstdint>

// issue #1809: packed indexes are computed in uint64 (uint32 intermediates of
// j*(j+1)/2 wrap for n >= 65537). The host rejects n > 65535 up front, so the
// uint32 domain would be sufficient today; the 64-bit helpers keep the kernel
// safe on their own, matching the arch35 stpmv packed-index convention.
__aicore__ inline uint64_t CtpsvPackedUpperIdx(uint32_t i, uint32_t j)
{
    const uint64_t j64 = static_cast<uint64_t>(j);
    return static_cast<uint64_t>(i) + j64 * (j64 + 1ULL) / 2ULL;
}

__aicore__ inline uint64_t CtpsvPackedLowerIdx(uint32_t i, uint32_t j, uint32_t n)
{
    const uint64_t n64 = static_cast<uint64_t>(n);
    const uint64_t j64 = static_cast<uint64_t>(j);
    return static_cast<uint64_t>(i) + (2ULL * n64 - j64 - 1ULL) * j64 / 2ULL;
}

__simt_callee__ inline uint64_t CtpsvPackedUpperIdxSimt(uint32_t i, uint32_t j)
{
    const uint64_t j64 = static_cast<uint64_t>(j);
    return static_cast<uint64_t>(i) + j64 * (j64 + 1ULL) / 2ULL;
}

__simt_callee__ inline uint64_t CtpsvPackedLowerIdxSimt(uint32_t i, uint32_t j, uint32_t n)
{
    const uint64_t n64 = static_cast<uint64_t>(n);
    const uint64_t j64 = static_cast<uint64_t>(j);
    return static_cast<uint64_t>(i) + (2ULL * n64 - j64 - 1ULL) * j64 / 2ULL;
}

// Shared complex-division implementation for the scalar (CtpsvCdiv) and SIMT (CtpsvSimtCdiv)
// paths. ABSF is the abs helper available in the calling context (CtpsvAbsf on the scalar path,
// CtpsvSimtAbsf on the SIMT path). The Smith ratio is bounded by one,
// but either two-term sum can overflow. Halve large operands independently
// before summation, then compensate the quotient by the inverse scale ratio.
#define CTPSV_DEFINE_CDIV(MODIFIER, NAME, ABSF)                                             \
    MODIFIER inline void NAME(float ar, float ai, float br, float bi, float& cr, float& ci) \
    {                                                                                       \
        if (bi == 0.0f) {                                                                   \
            if (br == 0.0f) {                                                               \
                cr = 0.0f;                                                                  \
                ci = 0.0f;                                                                  \
                return;                                                                     \
            }                                                                               \
            cr = ar / br;                                                                   \
            ci = ai / br;                                                                   \
            return;                                                                         \
        }                                                                                   \
        if (br == 0.0f) {                                                                   \
            cr = ai / bi;                                                                   \
            ci = -ar / bi;                                                                  \
            return;                                                                         \
        }                                                                                   \
        constexpr float halfMax = 0x1.fffffep126f;                                          \
        const bool largeRhs = ABSF(ar) > halfMax || ABSF(ai) > halfMax;                     \
        const bool largeDiag = ABSF(br) > halfMax || ABSF(bi) > halfMax;                    \
        if (largeRhs) {                                                                     \
            ar *= 0.5f;                                                                     \
            ai *= 0.5f;                                                                     \
        }                                                                                   \
        if (largeDiag) {                                                                    \
            br *= 0.5f;                                                                     \
            bi *= 0.5f;                                                                     \
        }                                                                                   \
        float ratio;                                                                        \
        float den;                                                                          \
        if (ABSF(br) < ABSF(bi)) {                                                          \
            ratio = br / bi;                                                                \
            den = br * ratio + bi;                                                          \
            cr = (ar * ratio + ai) / den;                                                   \
            ci = (ai * ratio - ar) / den;                                                   \
        } else {                                                                            \
            ratio = bi / br;                                                                \
            den = bi * ratio + br;                                                          \
            cr = (ai * ratio + ar) / den;                                                   \
            ci = (ai - ar * ratio) / den;                                                   \
        }                                                                                   \
        if (largeRhs != largeDiag) {                                                        \
            const float factor = largeRhs ? 2.0f : 0.5f;                                    \
            cr *= factor;                                                                   \
            ci *= factor;                                                                   \
        }                                                                                   \
    }
