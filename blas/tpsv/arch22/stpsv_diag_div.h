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

#include <cstdint>

#ifndef STPSV_DIAG_DIV_ATTR
#define STPSV_DIAG_DIV_ATTR inline
#endif

namespace StpsvArch22Detail {

constexpr uint32_t FP32_SIGN_MASK = 0x80000000U;
constexpr uint32_t FP32_ABS_MASK = 0x7FFFFFFFU;
constexpr uint32_t FP32_INF_BITS = 0x7F800000U;
constexpr uint32_t FP32_QNAN_BITS = 0x7FC00000U;

STPSV_DIAG_DIV_ATTR uint32_t FloatToBits(float v)
{
    union {
        float f;
        uint32_t u;
    } cvt;
    cvt.f = v;
    return cvt.u;
}

STPSV_DIAG_DIV_ATTR float BitsToFloat(uint32_t u)
{
    union {
        float f;
        uint32_t u;
    } cvt;
    cvt.u = u;
    return cvt.f;
}

STPSV_DIAG_DIV_ATTR float SafeDiagDiv(float num, float diag)
{
    if (diag == 0.0f) {
        const uint32_t numBits = FloatToBits(num);
        const uint32_t numAbs = numBits & FP32_ABS_MASK;
        if (numAbs == 0U || numAbs > FP32_INF_BITS) {
            return BitsToFloat(FP32_QNAN_BITS);
        }
        const uint32_t sign = (numBits ^ FloatToBits(diag)) & FP32_SIGN_MASK;
        return BitsToFloat(sign | FP32_INF_BITS);
    }
    return num / diag;
}

} // namespace StpsvArch22Detail
