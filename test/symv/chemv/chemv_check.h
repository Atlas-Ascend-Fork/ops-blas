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
#include <cmath>
#include <cstddef>
#include <limits>

struct ChemvComponentStats {
    size_t finite = 0;
    size_t matched = 0;
    size_t nonfinite = 0;
    size_t nonfiniteMatched = 0;
    double maxAbs = 0.0;
    double relativeSum = 0.0;
    double maxRelative = 0.0;
    bool withinMaxAbsLimit = true;
    size_t overLimit = 0;
    double maxOverRatio = 0.0;

    // truth: high-precision reference for this element (double, noise-free);
    // rowScale: sum of |term| magnitudes feeding this element, for the
    // reduction accumulation tolerance. Callers pass the fp32 cblas golden as
    // `truth` for elements outside the double-reference regime (fp32 overflow
    // saturation), which restores the original comparison semantics there.
    void Observe(float actual, double truth, double rowScale = 0.0)
    {
        const float golden = static_cast<float>(truth);
        if (!std::isfinite(actual) || !std::isfinite(golden)) {
            ++nonfinite;
            const bool bothNonfinite = !std::isfinite(actual) && !std::isfinite(golden);
            const bool equivalent = bothNonfinite && (std::isnan(actual) || std::isnan(golden) || actual == golden);
            if (equivalent) {
                ++nonfiniteMatched;
            }
            return;
        }
        ++finite;
        const double error = std::abs(static_cast<double>(actual) - truth);
        constexpr double kTol = 1.0 / 8192.0; // 2^-13
        // Reduction accumulation bound: a correct fp32 reduction deviates from
        // the high-precision truth by O(eps * sum(|terms|)); near-cancellation
        // rows make both the 2^-13 relative-to-result criterion and the fixed
        // 0.01 absolute floor unreachable for any fp32 implementation.
        const double scaleTol = 32.0 * static_cast<double>(std::numeric_limits<float>::epsilon()) * rowScale;
        if (error <= std::max(kTol + kTol * std::abs(truth), scaleTol)) {
            ++matched;
        }
        maxAbs = std::max(maxAbs, error);
        const float mag = static_cast<float>(std::abs(truth));
        const float nextMag = std::nextafter(mag, std::numeric_limits<float>::infinity());
        const double limit = std::max(1.0e-2, std::max(32.0 * static_cast<double>(nextMag - mag), scaleTol));
        if (error > limit) {
            withinMaxAbsLimit = false;
            ++overLimit;
            const double overDenom = limit > 0.0 ? limit : 1.0e-2;
            maxOverRatio = std::max(maxOverRatio, error / overDenom);
        }
        const double truthMag = std::abs(truth);
        const double relativeDenom = truthMag > 0.0 ? truthMag : 1.0e-30;
        const double relative = error / relativeDenom;
        relativeSum += relative;
        maxRelative = std::max(maxRelative, relative);
    }

    double MatchedRatio() const
    {
        if (finite == 0U) {
            return 1.0;
        }
        return static_cast<double>(matched) / static_cast<double>(finite);
    }

    bool Passed() const { return MatchedRatio() >= 0.99 && withinMaxAbsLimit && (nonfinite == nonfiniteMatched); }
};
