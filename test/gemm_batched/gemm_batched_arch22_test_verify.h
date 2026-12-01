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

// Family-shared arch22 verification helpers (mixed-tolerance comparison and
// leading-dimension padding sentinel checks). Interface-level CSV parameters
// and CPU reference goldens live in each operator's <op>_param.h / <op>_golden.h.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <iostream>
#include <string>

#include <gtest/gtest.h>

namespace gemm_batched_arch22_test {

struct MixedVerifyConfig {
    double atol;
    double rtol;
    double maxAbsFixed;
    double reqRatio;
};

struct MixedVerifyState {
    size_t finiteTotal = 0;
    size_t finiteMatched = 0;
    size_t nonFiniteTotal = 0;
    size_t nonFiniteFail = 0;
    double maxAbsErr = 0.0;
    double maxAbsLimitAtWorst = 0.0;
    bool maxAbsExceeded = false;
    int worstB = -1;
    int worstR = -1;
    int worstC = -1;
    float worstAct = 0.0f;
    float worstGold = 0.0f;
};

inline void RecordWorst(MixedVerifyState& st, int b, int row, int col, float a, float g)
{
    st.worstB = b;
    st.worstR = row;
    st.worstC = col;
    st.worstAct = a;
    st.worstGold = g;
}

inline void VerifyNonFiniteElem(MixedVerifyState& st, int b, int row, int col, float a, float g)
{
    ++st.nonFiniteTotal;
    const bool bothNonFinite = !std::isfinite(a) && !std::isfinite(g);
    const bool ok = bothNonFinite && (std::isnan(a) || std::isnan(g) || (std::signbit(a) == std::signbit(g)));
    if (!ok) {
        ++st.nonFiniteFail;
        if (st.worstB < 0) {
            RecordWorst(st, b, row, col, a, g);
        }
    }
}

template <typename UlpFn>
inline void VerifyFiniteElem(
    MixedVerifyState& st, const MixedVerifyConfig& cfg, UlpFn ulpFn, int b, int row, int col, float a, float g)
{
    ++st.finiteTotal;
    const double err = std::fabs(static_cast<double>(a) - static_cast<double>(g));
    const double tol = cfg.atol + cfg.rtol * std::fabs(static_cast<double>(g));
    if (err <= tol) {
        ++st.finiteMatched;
    }
    const double elemCap = std::max(cfg.maxAbsFixed, 32.0 * static_cast<double>(ulpFn(g)));
    if (err > elemCap) {
        st.maxAbsExceeded = true;
    }
    if (err > st.maxAbsErr) {
        st.maxAbsErr = err;
        st.maxAbsLimitAtWorst = elemCap;
        RecordWorst(st, b, row, col, a, g);
    }
}

template <typename ElemT, typename ToFloatFn, typename UlpFn>
inline void VerifyBatchMatrix(
    MixedVerifyState& st, const MixedVerifyConfig& cfg, ToFloatFn toFloat, UlpFn ulpFn, const ElemT* actB,
    const ElemT* goldB, int b, int m, int n, int ldc)
{
    for (int col = 0; col < n; ++col) {
        const size_t colOff = static_cast<size_t>(col) * static_cast<size_t>(ldc);
        for (int row = 0; row < m; ++row) {
            const float a = toFloat(actB[colOff + static_cast<size_t>(row)]);
            const float g = toFloat(goldB[colOff + static_cast<size_t>(row)]);
            if (!std::isfinite(a) || !std::isfinite(g)) {
                VerifyNonFiniteElem(st, b, row, col, a, g);
            } else {
                VerifyFiniteElem(st, cfg, ulpFn, b, row, col, a, g);
            }
        }
    }
}

template <typename ElemT, typename ToFloatFn, typename UlpFn>
inline bool VerifyMixedTolerance(
    const ElemT* actual, const ElemT* golden, int m, int n, int ldc, int batchCount, const MixedVerifyConfig& cfg,
    ToFloatFn toFloat, UlpFn ulpFn, const std::string& caseName)
{
    MixedVerifyState st;
    st.maxAbsLimitAtWorst = cfg.maxAbsFixed;
    const size_t strideC = static_cast<size_t>(ldc) * static_cast<size_t>(n);
    for (int b = 0; b < batchCount; ++b) {
        const size_t offset = static_cast<size_t>(b) * strideC;
        VerifyBatchMatrix(st, cfg, toFloat, ulpFn, actual + offset, golden + offset, b, m, n, ldc);
    }
    const double ratio = (st.finiteTotal > 0) ? (static_cast<double>(st.finiteMatched) / st.finiteTotal) : 1.0;
    const bool ok = (st.nonFiniteFail == 0) && (ratio >= cfg.reqRatio) && (!st.maxAbsExceeded);
    if (!ok) {
        std::cerr << "[FAIL] " << caseName << " ratio=" << ratio << " (" << st.finiteMatched << "/" << st.finiteTotal
                  << ") maxAbsErr=" << st.maxAbsErr << " cap=" << st.maxAbsLimitAtWorst
                  << " nonFiniteFail=" << st.nonFiniteFail << "/" << st.nonFiniteTotal << " worst=(b=" << st.worstB
                  << ",r=" << st.worstR << ",c=" << st.worstC << ",act=" << st.worstAct << ",gold=" << st.worstGold
                  << ")" << std::endl;
    }
    return ok;
}

template <typename ElemT>
inline void FillPaddingSentinel(ElemT* mat, int m, int n, int ldc, ElemT sentinel)
{
    if (ldc <= m) {
        return;
    }
    for (int col = 0; col < n; ++col) {
        const size_t colOff = static_cast<size_t>(col) * static_cast<size_t>(ldc);
        for (int row = m; row < ldc; ++row) {
            mat[colOff + static_cast<size_t>(row)] = sentinel;
        }
    }
}

template <typename ElemT>
inline void CheckPaddingSentinel(
    const ElemT* hostC, int m, int n, int ldc, int batchCount, size_t cElems, ElemT sentinel,
    const std::string& caseName)
{
    if (ldc <= m) {
        return;
    }
    for (int b = 0; b < batchCount; ++b) {
        const ElemT* outB = hostC + static_cast<size_t>(b) * cElems;
        for (int col = 0; col < n; ++col) {
            const size_t colOff = static_cast<size_t>(col) * static_cast<size_t>(ldc);
            for (int row = m; row < ldc; ++row) {
                ASSERT_EQ(outB[colOff + static_cast<size_t>(row)], sentinel)
                    << caseName << " padding overwritten at b=" << b << " col=" << col << " row=" << row;
            }
        }
    }
}

} // namespace gemm_batched_arch22_test
