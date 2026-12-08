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
#include <cstdint>
#include <limits>
#include <string>
#include <vector>
#include "../chpr2_param.h"

namespace chpr2_arch22_test {

struct CublasReference {
    std::string name;
    int n;
    Complex diagonal;
    Complex offDiagonal;

    explicit CublasReference(const csv_map& row)
        : name(row.at("case_name")),
          n(std::stoi(row.at("n"))),
          diagonal{std::stof(row.at("diagonal_real")), std::stof(row.at("diagonal_imag"))},
          offDiagonal{std::stof(row.at("off_diagonal_real")), std::stof(row.at("off_diagonal_imag"))}
    {}
};

inline const CublasReference* FindCublasReference(const std::string& name)
{
    static const auto cases = GetCasesFromCsv<CublasReference>(ReplaceFileExtension2Csv(__FILE__));
    const auto found = std::find_if(cases.begin(), cases.end(), [&](const auto& ref) { return ref.name == name; });
    return found == cases.end() ? nullptr : &*found;
}

inline double Chpr2Uniform(uint32_t& seed)
{
    seed ^= seed << 13;
    seed ^= seed >> 17;
    seed ^= seed << 5;
    return (seed + 0.5) / 4294967296.0;
}

// Match the xorshift32 and Box-Muller inputs used for the six recorded cuBLAS results.
inline std::vector<Complex> CublasInput(size_t size, const std::string& fill, uint32_t seed)
{
    if (fill == "VALUE_NORM_INF" || fill == "VALUE_NORM_NAN") {
        const auto v =
            fill == "VALUE_NORM_INF" ? std::numeric_limits<float>::infinity() : std::numeric_limits<float>::quiet_NaN();
        return std::vector<Complex>(size, Complex{v, v});
    }
    if (fill != "RANDOM_GAUSS_0_1" && fill != "RANDOM_NORM_5_5") {
        throw std::invalid_argument("Unsupported CHPR2 cuBLAS input distribution: " + fill);
    }
    std::vector<Complex> result(size);
    constexpr double twoPi = 6.28318530717958647692;
    for (auto& value : result) {
        const double u = Chpr2Uniform(seed);
        const double v = Chpr2Uniform(seed);
        if (fill == "RANDOM_GAUSS_0_1") {
            const double radius = std::sqrt(-2.0 * std::log(u));
            value = {
                static_cast<float>(radius * std::cos(twoPi * v)), static_cast<float>(radius * std::sin(twoPi * v))};
        } else {
            value = {static_cast<float>(10.0 * u - 5.0), static_cast<float>(10.0 * v - 5.0)};
        }
    }
    return result;
}

inline bool MatchesCublas(float actual, float golden)
{
    if (std::isnan(golden)) {
        return std::isnan(actual);
    }
    if (std::isinf(golden)) {
        return actual == golden;
    }
    constexpr double atol = 1.0 / 8192.0;
    return std::isfinite(actual) &&
           std::abs(static_cast<double>(actual) - golden) <= atol + 10 * atol * std::abs(golden);
}

inline void CheckCublas(const std::vector<Complex>& actual, const Case& p, const CublasReference& ref)
{
    ASSERT_EQ(p.n, ref.n);
    ASSERT_EQ(actual.size(), static_cast<size_t>(p.n) * (p.n + 1) / 2);
    size_t idx = 0;
    for (int j = 0; j < p.n; ++j) {
        const int first = p.uplo == ACLBLAS_UPPER ? 0 : j;
        const int end = p.uplo == ACLBLAS_UPPER ? j + 1 : p.n;
        for (int i = first; i < end; ++i, ++idx) {
            const auto& expected = i == j ? ref.diagonal : ref.offDiagonal;
            ASSERT_TRUE(
                MatchesCublas(actual[idx].real, expected.real) && MatchesCublas(actual[idx].imag, expected.imag))
                << p.name << " idx=" << idx << " actual=(" << actual[idx].real << "," << actual[idx].imag
                << ") expected=(" << expected.real << "," << expected.imag << ")";
        }
    }
}
} // namespace chpr2_arch22_test
