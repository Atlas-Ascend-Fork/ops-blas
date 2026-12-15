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
#include "cherk3m_ex_kernel.h"

namespace cherk_ex_detail {
__simt_callee__ inline void ScaleOldElement(
    __gm__ const float* c, uint64_t out, const Cherk3mShape& t, bool diag, float& oldRe, float& oldIm)
{
#pragma clang fp contract(off)
    oldRe = 0;
    oldIm = 0;
    if (t.beta == 0) {
        return;
    }
    oldRe = t.beta * c[out];
    if (!diag) {
        const float ci = c[out + 1];
        oldIm = t.beta * ci;
        if (t.beta != 1 || (t.conjugate && t.alpha != 0 && t.k)) {
            oldRe -= 0.0f * ci;
            oldIm += 0.0f * c[out];
        }
    }
}

template <class T>
__simt_callee__ inline void AccumulateConjugateElement(
    __gm__ const T* a, const Cherk3mShape& t, uint32_t row, uint32_t col, bool diag, float oldRe, float oldIm,
    float& re, float& im)
{
#pragma clang fp contract(off)
    re = 0;
    im = 0;
    for (uint32_t l = 0; l < t.k; ++l) {
        const uint64_t x = 2 * (uint64_t(row) * t.lda + l);
        const uint64_t y = 2 * (uint64_t(col) * t.lda + l);
        const float xr = a[x];
        const float xi = a[x + 1];
        const float yr = a[y];
        const float yi = a[y + 1];
        const volatile float rr = xr * yr;
        const volatile float ii = xi * yi;
        re += rr + ii;
        if (!diag) {
            const volatile float ri = xr * yi;
            const volatile float ir = xi * yr;
            im += ri - ir;
        }
    }
    // Netlib promotes real scalars to complex in off-diagonal expressions.
    // The zero cross-products propagate infinities between components.
    const float scaledRe = diag ? t.alpha * re : t.alpha * re - 0.0f * im;
    im = t.alpha * im + 0.0f * re + oldIm;
    re = scaledRe + oldRe;
}

template <class T>
__simt_callee__ inline void AccumulateNormalElement(
    __gm__ const T* a, const Cherk3mShape& t, uint32_t row, uint32_t col, bool diag, float& re, float& im)
{
#pragma clang fp contract(off)
    for (uint32_t l = 0; l < t.k; ++l) {
        const uint64_t base = 2 * uint64_t(l) * t.lda;
        const uint64_t y = base + 2ULL * col;
        const float yr = a[y];
        const float yi = a[y + 1];
        const uint64_t x = base + 2ULL * row;
        const float xr = a[x];
        const float xi = a[x + 1];
        // Accumulate every depth term like the OP_C path and Netlib zherk, so a
        // zero A(col,l) against a non-finite A(row,l) still yields 0 * Inf = NaN.
        const float tr = t.alpha * yr + 0.0f * yi;
        const float ti = -t.alpha * yi + 0.0f * yr;
        // Materialize each FP32 product before cancellation, including overflow.
        const volatile float rr = xr * tr;
        const volatile float ii = xi * ti;
        re += rr - ii;
        if (!diag) {
            const volatile float ri = xr * ti;
            const volatile float ir = xi * tr;
            im += ri + ir;
        }
    }
}
} // namespace cherk_ex_detail

template <class T>
__simt_callee__ inline void CherkExElement(
    __gm__ const T* a, __gm__ float* c, const Cherk3mShape& t, uint32_t row, uint32_t col)
{
#pragma clang fp contract(off)
    const uint64_t out = 2 * (uint64_t(col) * t.ldc + row);
    const bool diag = row == col;
    float oldRe = 0;
    float oldIm = 0;
    cherk_ex_detail::ScaleOldElement(c, out, t, diag, oldRe, oldIm);
    float re = oldRe;
    float im = oldIm;
    if (t.k && t.alpha != 0) {
        if (t.conjugate) {
            cherk_ex_detail::AccumulateConjugateElement(a, t, row, col, diag, oldRe, oldIm, re, im);
        } else {
            cherk_ex_detail::AccumulateNormalElement(a, t, row, col, diag, re, im);
        }
    }
    c[out] = re;
    c[out + 1] = diag ? 0 : im;
}
