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
#include <cstdint>
#include <limits>
#include <iterator>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
#include "cann_ops_blas.h"

namespace ctpttr_test {
// Leave room beyond both buffers to detect stray writes past the last element.
constexpr size_t GUARD_ELEMENTS = 64;
// Distinct NaN payloads identify overwritten real or imaginary components.
constexpr uint64_t GUARD_BITS = 0xffc012347fa09876ULL;

inline uint64_t Bits(float real, float imag)
{
    const float pair[] = {real, imag};
    static_assert(sizeof(pair) == sizeof(uint64_t));
    uint64_t bits = 0;
    const auto* source = reinterpret_cast<const unsigned char*>(pair);
    auto* destination = reinterpret_cast<unsigned char*>(&bits);
    std::copy_n(source, sizeof(bits), destination);
    return bits;
}

inline std::vector<uint64_t> Fill(size_t count, const std::string& name, uint32_t seed)
{
    std::vector<uint64_t> result(count + GUARD_ELEMENTS, GUARD_BITS);
    std::mt19937 random(seed);
    if (name == "VALUE_NORM_0") {
        std::fill_n(result.begin(), count, uint64_t{0});
    } else if (name == "RANDOM_EXTREME" || name == "RANDOM_ALTER") {
        const float extremes[] = {
            0.F,
            -0.F,
            1.F,
            -1.F,
            std::numeric_limits<float>::max(),
            std::numeric_limits<float>::min(),
            std::numeric_limits<float>::denorm_min()};
        constexpr size_t patternCount = std::size(extremes);
        constexpr size_t imagShift = patternCount / 2;
        size_t realIndex = 0;
        for (size_t i = 0; i < count; ++i) {
            const float alternate = (i % 2 ? -1.F : 1.F) * float(i + 1);
            const size_t shiftedIndex = realIndex + imagShift;
            const size_t imagIndex = shiftedIndex < patternCount ? shiftedIndex : shiftedIndex - patternCount;
            result[i] =
                name == "RANDOM_ALTER" ? Bits(alternate, -alternate) : Bits(extremes[realIndex], extremes[imagIndex]);
            realIndex = realIndex + 1 == patternCount ? 0 : realIndex + 1;
        }
    } else {
        const bool gaussian = name == "RANDOM_GAUSS_0_1" || name == "RANDOM_GAUSS_1E3";
        // The distribution names and magnitudes come from the training-camp CSV.
        const float scale = name == "RANDOM_NORM_5"    ? 5.F :
                            name == "RANDOM_NORM_1E4"  ? 10000.F :
                            name == "RANDOM_GAUSS_0_1" ? 1.F :
                                                         1000.F;
        if (!gaussian && name != "RANDOM_NORM_5" && name != "RANDOM_NORM_1E3" && name != "RANDOM_NORM_1E4")
            throw std::runtime_error("unknown Ctpttr fill: " + name);
        std::uniform_real_distribution<float> uniform(-scale, scale);
        std::normal_distribution<float> normal(0.F, scale);
        for (size_t i = 0; i < count; ++i) {
            float re = gaussian ? normal(random) : uniform(random);
            float im = gaussian ? normal(random) : uniform(random);
            result[i] = Bits(re, im);
        }
    }
    return result;
}

inline void Expand(
    std::vector<uint64_t>& expected, const std::vector<uint64_t>& packed, int n, int lda, aclblasFillMode_t uplo)
{
    for (int64_t j = 0; j < n; ++j) {
        const bool upper = uplo == ACLBLAS_UPPER;
        for (int64_t i = upper ? 0 : j; i < (upper ? j + 1 : n); ++i) {
            const int64_t k = upper ? j * (j + 1) / 2 + i : j * (2LL * n - j - 1) / 2 + i;
            expected[j * lda + i] = packed[k];
        }
    }
}
} // namespace ctpttr_test
