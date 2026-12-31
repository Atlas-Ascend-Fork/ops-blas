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

#ifndef CTRSM_DIAG_SCALE_ATTR
#define CTRSM_DIAG_SCALE_ATTR inline
#endif

struct CtrsmDiagReciprocalPlan {
    float preScale;
    float invRe;
    float invIm;
    float postScale1;
    float postScale2;
    bool needPostScale;
};

CTRSM_DIAG_SCALE_ATTR float CtrsmDiagAbsFloat(float x) { return x < 0.0f ? -x : x; }

CTRSM_DIAG_SCALE_ATTR float CtrsmDiagQuietNaN()
{
    union {
        uint32_t bits;
        float value;
    } qnan{0x7fc00000U};
    return qnan.value;
}

CTRSM_DIAG_SCALE_ATTR CtrsmDiagReciprocalPlan CtrsmBuildDiagReciprocalPlan(float aRe, float aIm)
{
    const float absRe = CtrsmDiagAbsFloat(aRe);
    const float absIm = CtrsmDiagAbsFloat(aIm);
    const float scale = absRe >= absIm ? absRe : absIm;
    if (!(scale > 0.0f)) {
        const float qnan = CtrsmDiagQuietNaN();
        return {1.0f, qnan, qnan, 1.0f, 1.0f, false};
    }
    if (!(scale - scale == 0.0f)) {
        const bool bothInf = !(absRe - absRe == 0.0f) && !(absIm - absIm == 0.0f);
        if (bothInf) {
            const float qnan = CtrsmDiagQuietNaN();
            return {1.0f, qnan, qnan, 1.0f, 1.0f, false};
        }
        return {1.0f, 0.0f, 0.0f, 1.0f, 1.0f, false};
    }
    const float nr = aRe / scale;
    const float ni = aIm / scale;
    const float norm2 = nr * nr + ni * ni;
    const float unitInvRe = (norm2 != 0.0f) ? (nr / norm2) : 0.0f;
    const float unitInvIm = (norm2 != 0.0f) ? (-ni / norm2) : 0.0f;
    if (scale >= 0x1p-62f && scale <= 0x1p62f) {
        return {1.0f, unitInvRe / scale, unitInvIm / scale, 1.0f, 1.0f, false};
    }
    if (scale > 0x1p125f) {
        const float scaled = scale * 0.25f;
        const float invScaled = (scaled != 0.0f) ? (1.0f / scaled) : 0.0f;
        return {1.0f, 0.5f * unitInvRe, 0.5f * unitInvIm, 0.5f, invScaled, true};
    }
    if (scale > 0x1p62f) {
        return {1.0f, 0.5f * unitInvRe, 0.5f * unitInvIm, 2.0f / scale, 1.0f, true};
    }
    if (scale < 0x1p-125f) {
        const float lifted = scale * 0x1p24f;
        const float invLifted = (lifted != 0.0f) ? (1.0f / lifted) : 0.0f;
        return {0x1p24f, unitInvRe, unitInvIm, invLifted, 1.0f, true};
    }
    return {1.0f, unitInvRe, unitInvIm, 1.0f / scale, 1.0f, true};
}
