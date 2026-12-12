/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include "blas_test.h"
#include "ctpttr_golden.h"
#include "ctpttr_netlib.h"
#include "ctpttr_npu_wrapper.h"
#include "ctpttr_param.h"
#include "device.h"

namespace ctpttr_test {
// The training-camp timing protocol specifies both repetition counts.
constexpr int WARMUP_RUNS = 5;
constexpr int MEASURED_RUNS = 10;
constexpr float MICROSECONDS_PER_MILLISECOND = 1000.F;
constexpr size_t ELEMENT_BYTES = sizeof(uint64_t);
static_assert(ELEMENT_BYTES == sizeof(aclblasComplex));
class CtpttrTest : public BlasTest<CtpttrParam> {
    class TimingEvent {
    public:
        TimingEvent()
        {
            if (aclrtCreateEvent(&event) != ACL_SUCCESS) {
                throw std::runtime_error("aclrtCreateEvent failed");
            }
        }
        ~TimingEvent() { aclrtDestroyEvent(event); }
        TimingEvent(const TimingEvent&) = delete;
        TimingEvent& operator=(const TimingEvent&) = delete;
        aclrtEvent event{};
    };

protected:
    void Run(const CtpttrParam& p, std::vector<uint64_t> ap, std::vector<uint64_t> initial)
    {
        DeviceBuffer input(ap.size() * ELEMENT_BYTES);
        DeviceBuffer output(initial.size() * ELEMENT_BYTES);
        input.copyFromHost(ap.data(), input.size());
        output.copyFromHost(initial.data(), output.size());
        const auto launch = [&]() {
            return Launch(
                handle_, p.uplo, p.n, p.nullAP ? nullptr : input.ptr(), p.nullA ? nullptr : output.ptr(), p.lda);
        };
        const bool performance = p.caseName.rfind("TC_PF_", 0) == 0;
        if (performance) {
            for (int i = 0; i < WARMUP_RUNS; ++i)
                ASSERT_EQ(launch(), ACLBLAS_STATUS_SUCCESS);
            ASSERT_EQ(aclrtSynchronizeStream(stream_), ACL_SUCCESS);
            TimingEvent begin;
            TimingEvent end;
            ASSERT_EQ(aclrtRecordEvent(begin.event, stream_), ACL_SUCCESS);
            for (int i = 0; i < MEASURED_RUNS; ++i)
                ASSERT_EQ(launch(), ACLBLAS_STATUS_SUCCESS);
            ASSERT_EQ(aclrtRecordEvent(end.event, stream_), ACL_SUCCESS);
            ASSERT_EQ(aclrtSynchronizeStream(stream_), ACL_SUCCESS);
            float ms = 0;
            ASSERT_EQ(aclrtEventElapsedTime(&ms, begin.event, end.event), ACL_SUCCESS);
            std::cout << "[PERF] case=" << p.caseName << " n=" << p.n
                      << " avg_us=" << ms * MICROSECONDS_PER_MILLISECOND / MEASURED_RUNS << '\n';
        } else {
            ASSERT_EQ(launch(), p.expectResult);
            ASSERT_EQ(aclrtSynchronizeStream(stream_), ACL_SUCCESS);
        }
        const bool hasMatrix = p.expectResult == ACLBLAS_STATUS_SUCCESS && p.n > 0;
        const char* library = !performance && hasMatrix ? std::getenv("CTPTTR_NETLIB_LIBRARY") : nullptr;
        const bool crossCheck = library && *library;
        // Both references start from the same original A. The formula drives
        // the device comparison even when the independent cross-check is enabled.
        std::vector<uint64_t> netlibExpected;
        if (crossCheck) {
            netlibExpected = initial;
        }
        if (hasMatrix) {
            Expand(initial, ap, p.n, p.lda, p.uplo);
        }
        ASSERT_NO_FATAL_FAILURE(Check(output, initial));
        ASSERT_NO_FATAL_FAILURE(Check(input, ap));
        if (!performance) {
            std::cout << "[CTPTTR] case=" << p.caseName << " primary=PASS\n";
        }
        if (crossCheck) {
            ASSERT_NO_FATAL_FAILURE(CheckNetlib(library, p, ap, initial, netlibExpected));
        }
    }

    static void CheckNetlib(
        const char* library, const CtpttrParam& p, const std::vector<uint64_t>& ap,
        const std::vector<uint64_t>& expected, std::vector<uint64_t>& netlibExpected)
    {
        static const CtpttrNetlib reference(library);
        reference(p.uplo == ACLBLAS_UPPER ? 'U' : 'L', p.n, ap.data(), netlibExpected.data(), p.lda);
        const auto mismatch = std::mismatch(expected.begin(), expected.end(), netlibExpected.begin());
        const bool matches = mismatch.first == expected.end();
        std::cout << "[CTPTTR] case=" << p.caseName << " netlib=" << (matches ? "PASS" : "FAIL") << '\n';
        ASSERT_TRUE(matches) << "Netlib differs from the formula at element " << mismatch.first - expected.begin();
    }

    static void Check(DeviceBuffer& device, const std::vector<uint64_t>& expected)
    {
        // Compare in bounded host memory even for the largest matrix.
        constexpr size_t READBACK_BYTES = 1024U * 1024U;
        constexpr size_t CHUNK = READBACK_BYTES / ELEMENT_BYTES;
        std::vector<uint64_t> data(std::min(CHUNK, expected.size()));
        for (size_t base = 0; base < expected.size(); base += CHUNK) {
            const size_t count = std::min(CHUNK, expected.size() - base);
            ASSERT_EQ(
                aclrtMemcpy(
                    data.data(), count * ELEMENT_BYTES, device.bytePtr() + base * ELEMENT_BYTES, count * ELEMENT_BYTES,
                    ACL_MEMCPY_DEVICE_TO_HOST),
                ACL_SUCCESS);
            const auto mismatch = std::mismatch(data.begin(), data.begin() + count, expected.begin() + base);
            ASSERT_EQ(mismatch.first, data.begin() + count) << "element " << base + (mismatch.first - data.begin());
        }
    }
};

INSTANTIATE_TEST_SUITE_P(
    Ctpttr, CtpttrTest, ::testing::ValuesIn(GetCasesFromCsv<CtpttrParam>(ReplaceFileExtension2Csv(__FILE__))),
    [](const ::testing::TestParamInfo<CtpttrParam>& info) { return info.param.caseName; });

TEST_P(CtpttrTest, CsvDriven)
{
    const auto& p = GetParam();
    const size_t n = std::max(0, p.n);
    Run(p, Fill(n * (n + 1) / 2, p.inputFill, p.randomSeed),
        Fill(n * std::max(0, p.lda), p.outputFill, p.randomSeed + 1));
}

TEST_F(CtpttrTest, ValidationOrder)
{
    // Zero is representable by aclblasFillMode_t, but is not an accepted direction.
    constexpr auto invalidDirection = static_cast<aclblasFillMode_t>(0);
    constexpr int matrixOrder = 1;
    DeviceBuffer input(ELEMENT_BYTES);
    DeviceBuffer output(ELEMENT_BYTES);
    EXPECT_EQ(
        Launch(handle_, invalidDirection, matrixOrder, input.ptr(), output.ptr(), matrixOrder),
        ACLBLAS_STATUS_INVALID_ENUM);
    EXPECT_EQ(Launch(handle_, ACLBLAS_LOWER, -1, input.ptr(), output.ptr(), matrixOrder), ACLBLAS_STATUS_INVALID_VALUE);
    EXPECT_EQ(Launch(handle_, ACLBLAS_LOWER, 0, nullptr, nullptr, matrixOrder), ACLBLAS_STATUS_SUCCESS);
    EXPECT_EQ(Launch(handle_, ACLBLAS_LOWER, 0, nullptr, nullptr, 0), ACLBLAS_STATUS_SUCCESS);

    // The task specifies the return codes when several arguments are invalid.
    EXPECT_EQ(Launch(nullptr, invalidDirection, -1, nullptr, nullptr, 0), ACLBLAS_STATUS_HANDLE_IS_NULLPTR);
    EXPECT_EQ(Launch(handle_, invalidDirection, -1, nullptr, nullptr, 0), ACLBLAS_STATUS_INVALID_ENUM);
}

TEST_F(CtpttrTest, OverlapDoesNotCrash)
{
    // The task asks only for a smoke check for this caller error.
    constexpr int n = 2;
    constexpr int lda = n;
    const std::vector<uint64_t> data(n * lda, 0U);
    DeviceBuffer buffer(data.size() * ELEMENT_BYTES);
    for (auto uplo : {ACLBLAS_UPPER, ACLBLAS_LOWER}) {
        buffer.copyFromHost(data.data(), buffer.size());
        ASSERT_EQ(
            Launch(handle_, uplo, n, buffer.bytePtr() + ELEMENT_BYTES, buffer.ptr(), lda), ACLBLAS_STATUS_SUCCESS);
        ASSERT_EQ(aclrtSynchronizeStream(stream_), ACL_SUCCESS);
    }
}

TEST_F(CtpttrTest, SpecialValues)
{
    // Exercise different NaN payloads, infinities, signed zero and subnormals.
    const uint64_t bits[] = {0x7fc12345ffc54321ULL, 0x7f800000ff800000ULL, 0x0000000080000000ULL,
                             0x0000000180000001ULL, 0x7f812345ff812347ULL, 0x7f7fffffffc00001ULL};
    constexpr uint32_t seed = 11; // Fixed only for this reproducible fixture.
    for (const char* uplo : {"UPPER", "LOWER"}) {
        const csv_map row = {
            {"case_name", "Payloads"},
            {"description", "special bits and padding"},
            {"uplo", uplo},
            {"n", "7"},
            {"lda", "9"},
            {"ap_fill", "VALUE_NORM_0"},
            {"a_fill", "RANDOM_EXTREME"},
            {"expect_result", "ACLBLAS_STATUS_SUCCESS"},
            {"nullAP", "0"},
            {"nullA", "0"},
            {"random_seed", std::to_string(seed)}};
        CtpttrParam p(row);
        const size_t n = p.n;
        const size_t packed = n * (n + 1) / 2;
        auto ap = Fill(packed, p.inputFill, p.randomSeed);
        for (size_t i = 0; i < packed; ++i)
            ap[i] = bits[i % std::size(bits)];
        Run(p, std::move(ap), Fill(n * p.lda, p.outputFill, p.randomSeed + 1));
    }
}
} // namespace ctpttr_test
