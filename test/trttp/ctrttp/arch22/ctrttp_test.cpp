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
 * \file ctrttp_test.cpp
 * \brief CSV driven GTest for aclblasCtrttp (arch22 / dav-2201).
 */

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "blas_test.h"
#include "csv_case_contract.h"
#include "csv_loader.h"
#include "ctrttp_golden.h"
#include "ctrttp_npu_wrapper.h"
#include "ctrttp_param.h"

namespace {

using namespace ctrttp_test;

bool IsPerfCase(const std::string& name) { return name.rfind("TC_PF_", 0U) == 0U; }

const char* UploText(aclblasFillMode_t uplo) { return (uplo == ACLBLAS_UPPER) ? "UPPER" : "LOWER"; }

const char* const kInvalidFillTokens[] = {
    "",
    "RANDOM",
    "RANDOM_",
    "RANDOM_UNIFORM_5",
    "RANDOM_NORM",
    "RANDOM_NORM_",
    "RANDOM_GAUSS",
    "RANDOM_GAUSS_",
    "RANDOM_NORM_5_5",
    "RANDOM_GAUSS_0_1_2",
    "RANDOM_NORM_1E",
    "RANDOM_NORM_abc",
    "VALUE_",
    "VALUE_NORM_",
    "VALUE_BOGUS",
    "NOT_A_TOKEN",
    "INDEX_NORM_1",
    "random_norm_5",
    "NULLPTR_X"};

const char* const kValidFillTokens[] = {"NULLPTR",          "INDEX",           "RANDOM_ALTER",  "RANDOM_EXTREME",
                                        "VALUE_NORM_0",     "VALUE_5",         "VALUE_NORM_N5", "VALUE_NORM_INF",
                                        "VALUE_NORM_NAN",   "VALUE_NORM_1EN3", "RANDOM_NORM_5", "RANDOM_NORM_1E4",
                                        "RANDOM_GAUSS_1E3", "RANDOM_GAUSS_0_1"};

// Builds the A storage as interleaved complex64 words from a task-package fill
// token. When overlayTriangle is set the other triangle and the lda padding rows
// are overwritten with a recognizable sentinel so an accidental read shows up as
// an AP bit mismatch.
std::vector<uint32_t> MakeAWords(
    aclblasFillMode_t uplo, int n, int lda, const std::string& token, uint32_t seed, bool overlayTriangle)
{
    const int ld = std::max(1, lda);
    std::vector<uint32_t> words = MakeComplexWords(token, seed, static_cast<size_t>(ld) * n);
    if (!overlayTriangle) {
        return words;
    }
    for (int col = 0; col < n; ++col) {
        for (int row = 0; row < ld; ++row) {
            if (row < n && IsInTriangle(uplo, row, col)) {
                continue;
            }
            const size_t offset = (static_cast<size_t>(col) * static_cast<size_t>(ld) + row) * kWordsPerComplex;
            words[offset] = kSentinelWord0;
            words[offset + 1U] = kSentinelWord1;
        }
    }
    return words;
}

// AP buffer prefilled with the sentinel; capacity is the packed length plus the
// trailing guard region used for out-of-bounds write detection.
std::vector<uint32_t> MakeApBuffer(int n)
{
    const size_t count = PackedCount(n) + kTailGuardComplex;
    std::vector<uint32_t> ap(count * kWordsPerComplex, kSentinelWord0);
    for (size_t i = 0; i + 1U < ap.size(); i += kWordsPerComplex) {
        ap[i + 1U] = kSentinelWord1;
    }
    return ap;
}

// Owns the two device allocations of one CSV row. The CSV nullA/nullAP columns
// decide which of these valid pointers is passed as nullptr; the other side
// stays a real device buffer initialized from host data.
class DeviceCaseBuffers {
public:
    DeviceCaseBuffers() = default;
    DeviceCaseBuffers(const DeviceCaseBuffers&) = delete;
    DeviceCaseBuffers& operator=(const DeviceCaseBuffers&) = delete;

    ~DeviceCaseBuffers()
    {
        if (dAP != nullptr) {
            aclrtFree(dAP);
        }
        if (dA != nullptr) {
            aclrtFree(dA);
        }
    }

    bool Upload(const std::vector<uint32_t>& aWords, const std::vector<uint32_t>& apWords, std::string& error)
    {
        const size_t aBytes = aWords.size() * sizeof(uint32_t);
        const size_t apBytes = apWords.size() * sizeof(uint32_t);
        if (aclrtMalloc(&dA, aBytes, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS) {
            error = "aclrtMalloc(A) failed";
            return false;
        }
        if (aclrtMalloc(&dAP, apBytes, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS) {
            error = "aclrtMalloc(AP) failed";
            return false;
        }
        if (aclrtMemcpy(dA, aBytes, aWords.data(), aBytes, ACL_MEMCPY_HOST_TO_DEVICE) != ACL_SUCCESS) {
            error = "host-to-device copy of A failed";
            return false;
        }
        if (aclrtMemcpy(dAP, apBytes, apWords.data(), apBytes, ACL_MEMCPY_HOST_TO_DEVICE) != ACL_SUCCESS) {
            error = "host-to-device copy of AP failed";
            return false;
        }
        return true;
    }

    void* dA = nullptr;
    void* dAP = nullptr;
};

} // namespace

// G.NAM.02: the fixture name must match the file name (ctrttp_test), so no arch suffix here.
class CtrttpTest : public BlasTest<CtrttpParam> {};

INSTANTIATE_TEST_SUITE_P(
    Ctrttp, CtrttpTest, ::testing::ValuesIn(GetCasesFromCsv<CtrttpParam>(ReplaceFileExtension2Csv(__FILE__))),
    PrintCaseInfoString<CtrttpParam>);

TEST_P(CtrttpTest, CsvDriven)
{
    const auto& p = GetParam();

    // Build real device storage for every row and let nullA/nullAP decide which
    // pointer is replaced by nullptr. An illegal-lda row therefore calls the API
    // with two valid pointers, so its INVALID_VALUE can only come from lda; the
    // null-A/null-AP rows keep the opposite pointer valid instead of hiding both
    // sides behind one unconditional nullptr pair.
    const int order = std::max(p.n, 1);
    const int leading = std::max(p.lda, 1);
    const std::vector<uint32_t> aWords = MakeAWords(p.uplo, order, leading, p.aFill, p.randomSeed, true);
    std::vector<uint32_t> apBuffer = MakeApBuffer(order);

    DeviceCaseBuffers buffers;
    std::string detail;
    ASSERT_TRUE(buffers.Upload(aWords, apBuffer, detail)) << "case " << p.caseName << ": " << detail;

    const aclblasComplex* aPtr = p.nullA ? nullptr : static_cast<const aclblasComplex*>(buffers.dA);
    aclblasComplex* apPtr = p.nullAP ? nullptr : static_cast<aclblasComplex*>(buffers.dAP);
    const aclblasStatus_t ret = aclblasCtrttp(handle_, p.uplo, p.n, aPtr, p.lda, apPtr);
    ASSERT_EQ(static_cast<int>(ret), static_cast<int>(p.expectResult)) << "case " << p.caseName;

    // A rejected call must not launch work or modify caller memory either.
    ASSERT_EQ(aclrtSynchronizeStream(stream_), ACL_SUCCESS) << "case " << p.caseName;
    ASSERT_TRUE(VerifyDeviceAUnchanged(buffers.dA, aWords, detail)) << "case " << p.caseName << ": " << detail;
    const size_t apBytes = apBuffer.size() * sizeof(uint32_t);
    ASSERT_EQ(aclrtMemcpy(apBuffer.data(), apBytes, buffers.dAP, apBytes, ACL_MEMCPY_DEVICE_TO_HOST), ACL_SUCCESS)
        << "case " << p.caseName;
    const int expectedPacked = (ret == ACLBLAS_STATUS_SUCCESS) ? p.n : 0;
    ASSERT_TRUE(VerifyCtrttpApTail(expectedPacked, apBuffer, detail)) << "case " << p.caseName << ": " << detail;
    if (ret == ACLBLAS_STATUS_SUCCESS) {
        ASSERT_TRUE(VerifyCtrttpAp(p.uplo, p.n, p.lda, aWords, apBuffer, detail))
            << "case " << p.caseName << ": " << detail;
    }
    if (!IsPerfCase(p.caseName)) {
        return;
    }
    double avgUs = 0.0;
    std::string error;
    ASSERT_TRUE(MeasureCtrttpUs(handle_, stream_, p.uplo, p.n, p.lda, aWords, avgUs, error))
        << "case " << p.caseName << ": " << error;
    std::cout << "[PERF] case=" << p.caseName << " uplo=" << UploText(p.uplo) << " n=" << p.n << " lda=" << p.lda
              << " avg_us=" << avgUs << std::endl;
}

TEST_F(CtrttpTest, NullHandlePriority)
{
    EXPECT_EQ(
        aclblasCtrttp(nullptr, static_cast<aclblasFillMode_t>(255), -1, nullptr, 0, nullptr),
        ACLBLAS_STATUS_HANDLE_IS_NULLPTR);
}

TEST_F(CtrttpTest, ValidationOrder)
{
    // Unified public contract (include/cann_ops_blas.h): handle -> n -> uplo -> lda
    // -> n == 0 quick return -> A -> AP. Illegal uplo is INVALID_VALUE on every
    // architecture (same as arch35/cuBLAS), and lda is checked even when n == 0.
    EXPECT_EQ(
        aclblasCtrttp(handle_, static_cast<aclblasFillMode_t>(255), -1, nullptr, 0, nullptr),
        ACLBLAS_STATUS_INVALID_VALUE);
    EXPECT_EQ(aclblasCtrttp(handle_, ACLBLAS_UPPER, -1, nullptr, 0, nullptr), ACLBLAS_STATUS_INVALID_VALUE);
    EXPECT_EQ(
        aclblasCtrttp(handle_, static_cast<aclblasFillMode_t>(255), 0, nullptr, 1, nullptr),
        ACLBLAS_STATUS_INVALID_VALUE);
    EXPECT_EQ(
        aclblasCtrttp(handle_, static_cast<aclblasFillMode_t>(255), 4, nullptr, 4, nullptr),
        ACLBLAS_STATUS_INVALID_VALUE);
    // n == 0 still requires lda >= 1; only after that is it a quick return that
    // exempts the A/AP pointers.
    EXPECT_EQ(aclblasCtrttp(handle_, ACLBLAS_LOWER, 0, nullptr, 0, nullptr), ACLBLAS_STATUS_INVALID_VALUE);
    EXPECT_EQ(aclblasCtrttp(handle_, ACLBLAS_UPPER, 0, nullptr, -3, nullptr), ACLBLAS_STATUS_INVALID_VALUE);
    EXPECT_EQ(aclblasCtrttp(handle_, ACLBLAS_LOWER, 0, nullptr, 1, nullptr), ACLBLAS_STATUS_SUCCESS);
    EXPECT_EQ(aclblasCtrttp(handle_, ACLBLAS_UPPER, 0, nullptr, 1, nullptr), ACLBLAS_STATUS_SUCCESS);
    // lda is validated before the pointers. The CSV-driven cases pass valid device
    // buffers for the lda-only failures to isolate that rejection.
    EXPECT_EQ(aclblasCtrttp(handle_, ACLBLAS_UPPER, 4, nullptr, 3, nullptr), ACLBLAS_STATUS_INVALID_VALUE);
    EXPECT_EQ(aclblasCtrttp(handle_, ACLBLAS_UPPER, 4, nullptr, 4, nullptr), ACLBLAS_STATUS_INVALID_VALUE);
}

TEST_F(CtrttpTest, CsvComposition)
{
    const std::string csvPath = ReplaceFileExtension2Csv(__FILE__);
    const std::vector<CtrttpParam> cases = GetCasesFromCsv<CtrttpParam>(csvPath);
    EXPECT_NO_THROW(VerifyCsvComposition(cases, 1205, 200, csvPath));
}

TEST_F(CtrttpTest, ReadOnlyAAndPadding)
{
    constexpr int order = 33;
    constexpr int lda = 40;
    const std::vector<uint32_t> aWords = MakeAWords(ACLBLAS_UPPER, order, lda, "RANDOM_NORM_5", 4242U, true);
    std::vector<uint32_t> apBuffer = MakeApBuffer(order);
    const CtrttpCaseOutcome outcome = RunCtrttpCase(handle_, stream_, ACLBLAS_UPPER, order, lda, aWords, apBuffer);
    EXPECT_EQ(static_cast<int>(outcome.status), static_cast<int>(ACLBLAS_STATUS_SUCCESS)) << outcome.detail;
    EXPECT_TRUE(outcome.Ok()) << outcome.detail;
}

TEST_F(CtrttpTest, PayloadsAndPackedOffsets)
{
    // Bit patterns that must survive the pure copy unchanged: NaN payloads, both
    // Inf signs, both zero signs, a subnormal and the largest finite value.
    const uint32_t payload[][2] = {
        {0x7FC00001U, 0x7FA00000U}, // NaN with payload / signaling NaN payload
        {0xFFC00001U, 0x7F800000U}, // negative NaN payload / +Inf
        {0xFF800000U, 0x80000000U}, // -Inf / -0
        {0x00000000U, 0x00000001U}, // +0 / smallest subnormal
        {0x007FFFFFU, 0x7F7FFFFFU}, // largest subnormal / largest finite
    };
    constexpr size_t patternCount = sizeof(payload) / sizeof(payload[0]);
    for (const aclblasFillMode_t uplo : {ACLBLAS_UPPER, ACLBLAS_LOWER}) {
        for (const int order : {1, 2, 3, 5}) {
            const int lda = order + 1;
            std::vector<uint32_t> aWords(static_cast<size_t>(lda) * order * kWordsPerComplex, 0U);
            size_t patternIndex = 0U;
            for (int col = 0; col < order; ++col) {
                for (int row = 0; row < lda; ++row) {
                    const size_t offset =
                        (static_cast<size_t>(col) * static_cast<size_t>(lda) + row) * kWordsPerComplex;
                    if (row < order && IsInTriangle(uplo, row, col)) {
                        aWords[offset] = payload[patternIndex % patternCount][0];
                        aWords[offset + 1U] = payload[patternIndex % patternCount][1];
                        ++patternIndex;
                    } else {
                        aWords[offset] = kSentinelWord0;
                        aWords[offset + 1U] = kSentinelWord1;
                    }
                }
            }
            std::vector<uint32_t> apBuffer = MakeApBuffer(order);
            const CtrttpCaseOutcome outcome = RunCtrttpCase(handle_, stream_, uplo, order, lda, aWords, apBuffer);
            EXPECT_TRUE(outcome.Ok()) << "uplo=" << UploText(uplo) << " n=" << order << ": " << outcome.detail;
        }
    }
}

TEST_F(CtrttpTest, EmptyNoOp)
{
    // n == 0 with the required lda >= 1 must not touch either buffer.
    constexpr size_t words = 8U;
    std::vector<uint32_t> aHost(words, kSentinelWord0);
    std::vector<uint32_t> apHost(words, kSentinelWord1);
    void* dA = nullptr;
    void* dAP = nullptr;
    ASSERT_EQ(aclrtMalloc(&dA, words * sizeof(uint32_t), ACL_MEM_MALLOC_HUGE_FIRST), ACL_SUCCESS);
    ASSERT_EQ(aclrtMalloc(&dAP, words * sizeof(uint32_t), ACL_MEM_MALLOC_HUGE_FIRST), ACL_SUCCESS);
    ASSERT_EQ(
        aclrtMemcpy(dA, words * sizeof(uint32_t), aHost.data(), words * sizeof(uint32_t), ACL_MEMCPY_HOST_TO_DEVICE),
        ACL_SUCCESS);
    ASSERT_EQ(
        aclrtMemcpy(dAP, words * sizeof(uint32_t), apHost.data(), words * sizeof(uint32_t), ACL_MEMCPY_HOST_TO_DEVICE),
        ACL_SUCCESS);

    const aclblasStatus_t ret = aclblasCtrttp(
        handle_, ACLBLAS_UPPER, 0, static_cast<const aclblasComplex*>(dA), 1, static_cast<aclblasComplex*>(dAP));
    EXPECT_EQ(ret, ACLBLAS_STATUS_SUCCESS);
    EXPECT_EQ(aclrtSynchronizeStream(stream_), ACL_SUCCESS);

    std::vector<uint32_t> aBack(words, 0U);
    std::vector<uint32_t> apBack(words, 0U);
    EXPECT_EQ(
        aclrtMemcpy(aBack.data(), words * sizeof(uint32_t), dA, words * sizeof(uint32_t), ACL_MEMCPY_DEVICE_TO_HOST),
        ACL_SUCCESS);
    EXPECT_EQ(
        aclrtMemcpy(apBack.data(), words * sizeof(uint32_t), dAP, words * sizeof(uint32_t), ACL_MEMCPY_DEVICE_TO_HOST),
        ACL_SUCCESS);
    EXPECT_EQ(std::memcmp(aBack.data(), aHost.data(), words * sizeof(uint32_t)), 0);
    EXPECT_EQ(std::memcmp(apBack.data(), apHost.data(), words * sizeof(uint32_t)), 0);

    aclrtFree(dA);
    aclrtFree(dAP);
}

TEST_F(CtrttpTest, BothUploDistinct)
{
    constexpr int order = 5;
    constexpr int lda = 7;
    const std::vector<uint32_t> aWords = MakeAWords(ACLBLAS_UPPER, order, lda, "RANDOM_NORM_5", 777U, false);

    std::vector<uint32_t> apUpper = MakeApBuffer(order);
    const CtrttpCaseOutcome upperOutcome = RunCtrttpCase(handle_, stream_, ACLBLAS_UPPER, order, lda, aWords, apUpper);
    std::vector<uint32_t> apLower = MakeApBuffer(order);
    const CtrttpCaseOutcome lowerOutcome = RunCtrttpCase(handle_, stream_, ACLBLAS_LOWER, order, lda, aWords, apLower);

    EXPECT_TRUE(upperOutcome.Ok()) << upperOutcome.detail;
    EXPECT_TRUE(lowerOutcome.Ok()) << lowerOutcome.detail;
    const size_t packedWords = PackedCount(order) * kWordsPerComplex;
    EXPECT_NE(std::memcmp(apUpper.data(), apLower.data(), packedWords * sizeof(uint32_t)), 0);
}

TEST_F(CtrttpTest, DeterministicRepeat)
{
    constexpr int order = 65;
    constexpr int lda = 67;
    const std::vector<uint32_t> aWords = MakeAWords(ACLBLAS_LOWER, order, lda, "RANDOM_NORM_1E3", 99U, false);
    std::vector<uint32_t> first = MakeApBuffer(order);
    std::vector<uint32_t> second = MakeApBuffer(order);
    const CtrttpCaseOutcome firstOutcome = RunCtrttpCase(handle_, stream_, ACLBLAS_LOWER, order, lda, aWords, first);
    const CtrttpCaseOutcome secondOutcome = RunCtrttpCase(handle_, stream_, ACLBLAS_LOWER, order, lda, aWords, second);
    ASSERT_TRUE(firstOutcome.Ok()) << firstOutcome.detail;
    ASSERT_TRUE(secondOutcome.Ok()) << secondOutcome.detail;
    EXPECT_EQ(std::memcmp(first.data(), second.data(), first.size() * sizeof(uint32_t)), 0);
}

TEST_F(CtrttpTest, ComparatorRejectsCorruption)
{
    constexpr int order = 17;
    constexpr int lda = 19;
    const std::vector<uint32_t> aWords = MakeAWords(ACLBLAS_UPPER, order, lda, "RANDOM_GAUSS_0_1", 31U, false);
    std::vector<uint32_t> apBuffer = MakeApBuffer(order);
    const CtrttpCaseOutcome outcome = RunCtrttpCase(handle_, stream_, ACLBLAS_UPPER, order, lda, aWords, apBuffer);
    ASSERT_TRUE(outcome.Ok()) << outcome.detail;

    std::string detail;
    EXPECT_TRUE(VerifyCtrttpAp(ACLBLAS_UPPER, order, lda, aWords, apBuffer, detail));
    apBuffer[0] ^= 0x1U;
    EXPECT_FALSE(VerifyCtrttpAp(ACLBLAS_UPPER, order, lda, aWords, apBuffer, detail));
    apBuffer[0] ^= 0x1U;

    const size_t tailWord = PackedCount(order) * kWordsPerComplex;
    apBuffer[tailWord] ^= 0x1U;
    EXPECT_FALSE(VerifyCtrttpApTail(order, apBuffer, detail));
}

TEST_F(CtrttpTest, MissingCsvColumnsRejected)
{
    csv_map row = {
        {"case_name", "TC_X"}, {"description", "missing a_fill"},           {"uplo", "UPPER"}, {"n", "4"},
        {"lda", "4"},          {"expect_result", "ACLBLAS_STATUS_SUCCESS"}, {"nullA", "0"},    {"nullAP", "0"},
        {"random_seed", "1"},
    };
    EXPECT_THROW(
        {
            const CtrttpParam parsed(row);
            (void)parsed;
        },
        std::runtime_error);
}

TEST_F(CtrttpTest, UnknownFillTokenRejected)
{
    // A typo or an unsupported token must fail loudly; it must never be
    // reinterpreted as INDEX-style or uniform random data.
    for (const char* token : kInvalidFillTokens) {
        EXPECT_THROW((void)MakeComplexWords(token, 7U, 4U), std::invalid_argument) << "token=" << token;
        EXPECT_THROW((void)MakeComplexWords(token, 7U, 0U), std::invalid_argument) << "token=" << token;
    }

    // The documented arch22 dialect is still accepted unchanged.
    for (const char* token : kValidFillTokens) {
        EXPECT_NO_THROW((void)MakeComplexWords(token, 7U, 4U)) << "token=" << token;
    }

    // A CSV row carrying an unknown a_fill token is rejected by the parameter
    // constructor, so GetCasesFromCsv reports the bad row instead of running it
    // against silently degraded data.
    csv_map row = {
        {"case_name", "TC_BAD_TOKEN"},
        {"description", "unknown a_fill"},
        {"uplo", "UPPER"},
        {"n", "4"},
        {"a_fill", "RANDOM_UNIFORM_5"},
        {"lda", "4"},
        {"expect_result", "ACLBLAS_STATUS_SUCCESS"},
        {"nullA", "0"},
        {"nullAP", "0"},
        {"random_seed", "1"},
    };
    EXPECT_THROW(
        {
            const CtrttpParam parsed(row);
            (void)parsed;
        },
        std::invalid_argument);
}

TEST_F(CtrttpTest, OverlapCallerError)
{
    // A and AP must not alias; the contract leaves AP unconstrained. The call site
    // must neither reject the call nor crash, and correctness is not claimed.
    constexpr int order = 8;
    constexpr int lda = 8;
    const size_t bytes = std::max(static_cast<size_t>(lda) * order, PackedCount(order)) * sizeof(aclblasComplex);
    void* buffer = nullptr;
    ASSERT_EQ(aclrtMalloc(&buffer, bytes, ACL_MEM_MALLOC_HUGE_FIRST), ACL_SUCCESS);
    ASSERT_EQ(aclrtMemset(buffer, bytes, 0, bytes), ACL_SUCCESS);

    const aclblasStatus_t ret = aclblasCtrttp(
        handle_, ACLBLAS_LOWER, order, static_cast<const aclblasComplex*>(buffer), lda,
        static_cast<aclblasComplex*>(buffer));
    EXPECT_EQ(ret, ACLBLAS_STATUS_SUCCESS);
    EXPECT_EQ(aclrtSynchronizeStream(stream_), ACL_SUCCESS);
    aclrtFree(buffer);
}

TEST_F(CtrttpTest, PerfContract)
{
    constexpr int order = 1024;
    constexpr int lda = 1024;
    const std::vector<uint32_t> aWords = MakeAWords(ACLBLAS_UPPER, order, lda, "RANDOM_NORM_5", 20260003U, false);
    double avgUs = 0.0;
    std::string error;
    ASSERT_TRUE(MeasureCtrttpUs(handle_, stream_, ACLBLAS_UPPER, order, lda, aWords, avgUs, error)) << error;
    EXPECT_GT(avgUs, 0.0);
    std::cout << "[PERF] case=TC_PF_CONTRACT uplo=UPPER n=" << order << " lda=" << lda << " avg_us=" << avgUs
              << std::endl;
}
