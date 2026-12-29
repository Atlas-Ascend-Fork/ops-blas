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
 * \file ctrttp_fill_token.h
 * \brief Strict fill-token parser and complex64 data generator for the arch22 aclblasCtrttp tests.
 *
 * The arch22 task package uses its own fill-token dialect (the repo-wide fill.h
 * grammar has no GAUSS form). Token vocabulary:
 *   VALUE_<number>, VALUE_NORM_<number>,
 *   RANDOM_NORM_<bound>,
 *   RANDOM_GAUSS_<sigma>, RANDOM_GAUSS_<mu>_<sigma>,
 *   RANDOM_ALTER, RANDOM_EXTREME, INDEX, NULLPTR.
 *
 * Unknown or malformed tokens throw std::invalid_argument. They must never be
 * silently reinterpreted as INDEX-style or uniform random data: a CSV typo has
 * to be visible instead of shrinking the intended data-distribution coverage.
 */

#pragma once

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace ctrttp_test {

constexpr uint32_t kWordsPerComplex = 2U;

enum class ComplexFillKind {
    NullPtr,
    Index,
    Value,
    Uniform,
    Gaussian,
    Alternating,
    Extreme,
};

struct ComplexFillSpec {
    ComplexFillKind kind = ComplexFillKind::NullPtr;
    float first = 0.0F;  // VALUE value, uniform bound, or Gaussian mean.
    float second = 1.0F; // Gaussian standard deviation.
};

inline uint32_t FloatBits(float value)
{
    static_assert(sizeof(float) == sizeof(uint32_t), "FloatBits requires 32-bit floats");
    uint32_t bits = 0U;
    const auto* src = reinterpret_cast<const unsigned char*>(&value);
    auto* dst = reinterpret_cast<unsigned char*>(&bits);
    std::copy_n(src, sizeof(bits), dst);
    return bits;
}

[[noreturn]] inline void ThrowInvalidFillToken(const std::string& token, const std::string& reason)
{
    throw std::invalid_argument("invalid aclblasCtrttp arch22 fill token '" + token + "': " + reason);
}

// Parses a plain float literal (optional sign, digits with at most one dot).
// The whole string must be consumed: trailing garbage is an error.
inline float ParseFillDecimal(const std::string& text, const std::string& token)
{
    bool digitSeen = false;
    bool dotSeen = false;
    for (size_t i = 0U; i < text.size(); ++i) {
        const char ch = text[i];
        if (ch >= '0' && ch <= '9') {
            digitSeen = true;
        } else if (ch == '.' && !dotSeen) {
            dotSeen = true;
        } else if ((ch == '+' || ch == '-') && i == 0U) {
            continue;
        } else {
            ThrowInvalidFillToken(token, "malformed number '" + text + "'");
        }
    }
    if (!digitSeen) {
        ThrowInvalidFillToken(token, "malformed number '" + text + "'");
    }
    try {
        return std::stof(text);
    } catch (const std::exception&) {
        ThrowInvalidFillToken(token, "number out of range '" + text + "'");
    }
}

inline float ParseFillExponent(const std::string& text, const std::string& token)
{
    if (text.empty()) {
        ThrowInvalidFillToken(token, "missing exponent");
    }
    bool negative = false;
    size_t pos = 0U;
    if (text[pos] == 'N') {
        negative = true;
        ++pos;
    } else if (text[pos] == 'P') {
        ++pos;
    }
    const std::string digits = text.substr(pos);
    if (digits.empty()) {
        ThrowInvalidFillToken(token, "missing exponent");
    }
    for (const char ch : digits) {
        if (ch < '0' || ch > '9') {
            ThrowInvalidFillToken(token, "malformed exponent");
        }
    }
    float exponent = 0.0F;
    try {
        exponent = std::stof(digits);
    } catch (const std::exception&) {
        ThrowInvalidFillToken(token, "exponent out of range");
    }
    return negative ? -exponent : exponent;
}

inline float ParseUnsignedFillNumber(const std::string& body, const std::string& token)
{
    const size_t epos = body.find('E');
    if (epos == std::string::npos) {
        return ParseFillDecimal(body, token);
    }
    if (body.find('E', epos + 1U) != std::string::npos) {
        ThrowInvalidFillToken(token, "multiple exponents");
    }
    const std::string mantissaText = body.substr(0U, epos);
    const float mantissa = mantissaText.empty() ? 1.0F : ParseFillDecimal(mantissaText, token);
    const float exponent = ParseFillExponent(body.substr(epos + 1U), token);
    return mantissa * std::pow(10.0F, exponent);
}

// Parses the task-package number grammar: optional N/P sign prefix, decimal
// mantissa, optional E exponent with optional N/P sign (RANDOM_NORM_1E4,
// VALUE_NORM_N5, VALUE_NORM_1EN3, INF/NAN special values).
inline float ParseComplexFillNumber(const std::string& text, const std::string& token)
{
    if (text.empty()) {
        ThrowInvalidFillToken(token, "missing numeric field");
    }
    if (text == "INF") {
        return INFINITY;
    }
    if (text == "NAN") {
        return NAN;
    }
    bool negative = false;
    size_t pos = 0U;
    if (text[pos] == 'N') {
        negative = true;
        ++pos;
    } else if (text[pos] == 'P') {
        ++pos;
    }
    const std::string body = text.substr(pos);
    if (body.empty()) {
        ThrowInvalidFillToken(token, "missing numeric field");
    }
    if (body == "INF") {
        return negative ? -INFINITY : INFINITY;
    }
    if (body == "NAN") {
        return NAN;
    }
    const float magnitude = ParseUnsignedFillNumber(body, token);
    return negative ? -magnitude : magnitude;
}

// Parses the RANDOM_* part of the dialect; kind excludes the RANDOM_ prefix.
inline ComplexFillSpec ParseRandomComplexFill(const std::string& kind, const std::string& token)
{
    const std::string normPrefix = "NORM_";
    if (kind.compare(0U, normPrefix.size(), normPrefix) == 0) {
        const float bound = ParseComplexFillNumber(kind.substr(normPrefix.size()), token);
        if (!std::isfinite(bound) || bound < 0.0F) {
            ThrowInvalidFillToken(token, "RANDOM_NORM bound must be finite and non-negative");
        }
        return {ComplexFillKind::Uniform, bound, 0.0F};
    }
    const std::string gaussPrefix = "GAUSS_";
    if (kind.compare(0U, gaussPrefix.size(), gaussPrefix) == 0) {
        const std::string params = kind.substr(gaussPrefix.size());
        const size_t sep = params.find('_');
        float mu = 0.0F;
        float sigma = 1.0F;
        if (sep == std::string::npos) {
            sigma = ParseComplexFillNumber(params, token);
        } else {
            if (params.find('_', sep + 1U) != std::string::npos) {
                ThrowInvalidFillToken(token, "too many RANDOM_GAUSS fields");
            }
            mu = ParseComplexFillNumber(params.substr(0U, sep), token);
            sigma = ParseComplexFillNumber(params.substr(sep + 1U), token);
        }
        if (!std::isfinite(mu)) {
            ThrowInvalidFillToken(token, "RANDOM_GAUSS mean must be finite");
        }
        if (!std::isfinite(sigma) || sigma <= 0.0F) {
            ThrowInvalidFillToken(token, "RANDOM_GAUSS sigma must be finite and positive");
        }
        return {ComplexFillKind::Gaussian, mu, sigma};
    }
    ThrowInvalidFillToken(token, "unknown RANDOM_ kind");
}

inline ComplexFillSpec ParseComplexFillToken(const std::string& token)
{
    if (token == "NULLPTR") {
        return {ComplexFillKind::NullPtr, 0.0F, 0.0F};
    }
    if (token == "INDEX") {
        return {ComplexFillKind::Index, 0.0F, 0.0F};
    }
    if (token == "RANDOM_ALTER") {
        return {ComplexFillKind::Alternating, 0.0F, 0.0F};
    }
    if (token == "RANDOM_EXTREME") {
        return {ComplexFillKind::Extreme, 0.0F, 0.0F};
    }

    const std::string valuePrefix = "VALUE_";
    if (token.compare(0U, valuePrefix.size(), valuePrefix) == 0) {
        std::string rest = token.substr(valuePrefix.size());
        const std::string normPrefix = "NORM_";
        if (rest.compare(0U, normPrefix.size(), normPrefix) == 0) {
            rest = rest.substr(normPrefix.size());
        }
        return {ComplexFillKind::Value, ParseComplexFillNumber(rest, token), 0.0F};
    }

    const std::string randomPrefix = "RANDOM_";
    if (token.compare(0U, randomPrefix.size(), randomPrefix) == 0) {
        return ParseRandomComplexFill(token.substr(randomPrefix.size()), token);
    }

    ThrowInvalidFillToken(token, "unknown token");
}

inline void ValidateComplexFillToken(const std::string& token) { (void)ParseComplexFillToken(token); }

inline bool FillStaticComplexWords(const ComplexFillSpec& fill, std::vector<uint32_t>& words)
{
    const size_t complexCount = words.size() / kWordsPerComplex;
    if (fill.kind == ComplexFillKind::Index) {
        for (size_t i = 0U; i < complexCount; ++i) {
            words[i * 2U] = FloatBits(static_cast<float>(i + 1U));
            words[i * 2U + 1U] = FloatBits(static_cast<float>(i + 1U));
        }
        return true;
    }
    if (fill.kind == ComplexFillKind::Value) {
        for (size_t i = 0U; i < complexCount; ++i) {
            words[i * 2U] = FloatBits(fill.first);
            words[i * 2U + 1U] = FloatBits(fill.first);
        }
        return true;
    }
    if (fill.kind == ComplexFillKind::Alternating) {
        for (size_t i = 0U; i < complexCount; ++i) {
            const float value = (i % 2U == 0U) ? static_cast<float>(i + 1U) : -static_cast<float>(i + 1U);
            words[i * 2U] = FloatBits(value);
            words[i * 2U + 1U] = FloatBits(-value);
        }
        return true;
    }
    if (fill.kind == ComplexFillKind::Extreme) {
        static const float kExtremes[] = {1.0F, 0.0F, -1.0F, FLT_MAX, FLT_MIN, -FLT_MAX, 1.401298464e-45F};
        for (size_t i = 0U; i < complexCount; ++i) {
            words[i * 2U] = FloatBits(kExtremes[i % 7U]);
            words[i * 2U + 1U] = FloatBits(kExtremes[(i + 3U) % 7U]);
        }
        return true;
    }
    return false;
}

// Generates interleaved complex64 words for one task-package fill token.
// The token is always validated, even when complexCount is zero.
inline std::vector<uint32_t> MakeComplexWords(const std::string& token, uint32_t seed, size_t complexCount)
{
    const ComplexFillSpec fill = ParseComplexFillToken(token);
    std::vector<uint32_t> words(complexCount * kWordsPerComplex, 0U);
    if (fill.kind == ComplexFillKind::NullPtr) {
        return words;
    }
    if (FillStaticComplexWords(fill, words)) {
        return words;
    }
    std::mt19937 rng(seed == 0U ? 20260000U : seed);
    if (fill.kind == ComplexFillKind::Uniform) {
        std::uniform_real_distribution<float> uniform(-fill.first, fill.first);
        for (size_t i = 0U; i < complexCount; ++i) {
            words[i * 2U] = FloatBits(uniform(rng));
            words[i * 2U + 1U] = FloatBits(uniform(rng));
        }
        return words;
    }
    std::normal_distribution<float> normal(fill.first, fill.second);
    for (size_t i = 0U; i < complexCount; ++i) {
        words[i * 2U] = FloatBits(normal(rng));
        words[i * 2U + 1U] = FloatBits(normal(rng));
    }
    return words;
}

} // namespace ctrttp_test
