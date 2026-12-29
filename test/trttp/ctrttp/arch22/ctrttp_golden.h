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
 * \file ctrttp_golden.h
 * \brief Independent CPU reference for aclblasCtrttp arch22 tests.
 *
 * The reference implements the task-book packed-index mapping directly: it never
 * calls the production kernel helpers, never converts through floating point
 * arithmetic and compares the real and imaginary halves as raw uint32 words, so
 * NaN payloads, Inf signs and +0/-0 are judged bit-exactly.
 *
 * The shared test/trttp/ctrttp/ctrttp_golden.h routes its golden through LAPACK
 * ctrttp_(); the A2/A3 container used for this task ships a symbol-less LAPACK
 * stub (/usr/local/lib/liblapack.so has no ctrttp_ export), so the arch22 tests
 * keep an equivalent standalone reference here.
 */

#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "acl/acl.h"
#include "cann_ops_blas.h"
#include "ctrttp_fill_token.h"

namespace ctrttp_test {

constexpr uint32_t kTailGuardComplex = 64U;
// Recognizable NaN payload words: they prefill AP and every region of A the
// operator must not touch, so a stray read or write becomes a bit mismatch.
constexpr uint32_t kSentinelWord0 = 0x7F7F7F7FU;
constexpr uint32_t kSentinelWord1 = 0x3F3F3F3FU;

inline bool IsInTriangle(aclblasFillMode_t uplo, int row, int col)
{
    return (uplo == ACLBLAS_UPPER) ? (row <= col) : (row >= col);
}

inline uint64_t PackedStart(int n, bool upper, int col)
{
    const uint64_t c = static_cast<uint64_t>(col);
    const uint64_t order = static_cast<uint64_t>(n);
    return upper ? (c * (c + 1ULL) / 2ULL) : (c * (2ULL * order - c + 1ULL) / 2ULL);
}

inline int ColumnLength(int n, bool upper, int col) { return upper ? (col + 1) : (n - col); }

// Number of packed complex64 elements.
inline size_t PackedCount(int n) { return (n > 0) ? static_cast<size_t>(n) * static_cast<size_t>(n + 1) / 2U : 0U; }

// Compares AP[0, n(n+1)/2) with the task-book mapping applied to aWords.
// aWords holds lda * n complex64 values as interleaved (real, imag) uint32 words.
inline bool VerifyCtrttpAp(
    aclblasFillMode_t uplo, int n, int lda, const std::vector<uint32_t>& aWords, const std::vector<uint32_t>& apWords,
    std::string& detail)
{
    const bool upper = (uplo == ACLBLAS_UPPER);
    for (int col = 0; col < n; ++col) {
        const int len = ColumnLength(n, upper, col);
        const uint64_t dst = PackedStart(n, upper, col);
        const int firstRow = upper ? 0 : col;
        for (int k = 0; k < len; ++k) {
            const uint64_t src =
                (static_cast<uint64_t>(col) * static_cast<uint64_t>(lda) + static_cast<uint64_t>(firstRow + k)) *
                kWordsPerComplex;
            const uint64_t dstWord = (dst + static_cast<uint64_t>(k)) * kWordsPerComplex;
            if (apWords[dstWord] != aWords[src] || apWords[dstWord + 1U] != aWords[src + 1U]) {
                detail = "AP mismatch at col=" + std::to_string(col) + " k=" + std::to_string(k) + " (packed index " +
                         std::to_string(dst + static_cast<uint64_t>(k)) + "): expected (" +
                         std::to_string(aWords[src]) + "," + std::to_string(aWords[src + 1U]) + ") got (" +
                         std::to_string(apWords[dstWord]) + "," + std::to_string(apWords[dstWord + 1U]) + ")";
                return false;
            }
        }
    }
    return true;
}

// Elements after AP[n(n+1)/2] must keep the sentinel they were prefilled with.
inline bool VerifyCtrttpApTail(int n, const std::vector<uint32_t>& apWords, std::string& detail)
{
    const size_t firstWord = PackedCount(n) * kWordsPerComplex;
    for (size_t i = firstWord; i + 1U < apWords.size(); i += kWordsPerComplex) {
        if (apWords[i] != kSentinelWord0 || apWords[i + 1U] != kSentinelWord1) {
            detail = "AP tail modified at complex " + std::to_string((i - firstWord) / kWordsPerComplex) +
                     " beyond the packed length";
            return false;
        }
    }
    return true;
}

} // namespace ctrttp_test
