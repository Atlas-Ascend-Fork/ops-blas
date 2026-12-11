/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file icamax_test.cpp
 * \brief CSV driven GTest of aclblasIcamax (arch22, Atlas A2/A3).
 *
 * TC_PF cases also print one "[PERF] case=<name> ... avg_us=<value>" line for the performance
 * harness: 5 warmup launches, then aclrtEvent around 20 back-to-back launches.
 */

#include <cstdint>
#include <iostream>
#include <limits>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "acl/acl.h"
#include "blas_test.h"
#include "csv_loader.h"
#include "device.h"
#include "fill.h"
#include "icamax_golden.h"
#include "icamax_param.h"

namespace {

constexpr uint32_t FIRST_NORMAL_DISTRIBUTION_SEED = 20260619U;
constexpr uint32_t PERF_WARMUP_TIMES = 5U;
constexpr uint32_t PERF_SAMPLE_TIMES = 20U;

std::string GetIcamaxCsvPath() { return ReplaceFileExtension2Csv(__FILE__); }

bool IsPerfCase(const std::string& caseName) { return caseName.rfind("TC_PF", 0) == 0; }

std::vector<aclblasComplex> MakeNormalComplexVector(int64_t length, uint32_t seed)
{
    std::mt19937 parameterRng(seed);
    std::uniform_real_distribution<float> meanDistribution(-5.0F, 5.0F);
    std::uniform_real_distribution<float> sigmaDistribution(0.1F, 2.0F);
    const float realMean = meanDistribution(parameterRng);
    const float realSigma = sigmaDistribution(parameterRng);
    const float imagMean = meanDistribution(parameterRng);
    const float imagSigma = sigmaDistribution(parameterRng);

    std::mt19937 realRng(seed);
    std::mt19937 imagRng(seed + 1000U);
    std::normal_distribution<float> realDistribution(realMean, realSigma);
    std::normal_distribution<float> imagDistribution(imagMean, imagSigma);

    std::vector<aclblasComplex> input(static_cast<size_t>(length));
    for (aclblasComplex& value : input) {
        value = aclblasComplex{realDistribution(realRng), imagDistribution(imagRng)};
    }
    return input;
}

std::vector<aclblasComplex> MakeIcamaxInput(int64_t length, const IcamaxParam& param)
{
    if (length <= 0 || length > std::numeric_limits<int>::max()) {
        return {};
    }
    if (param.x.method == BlasFillMode::M_RANDOM && param.x.pattern == BlasFillMode::P_NORM &&
        param.randomSeed >= FIRST_NORMAL_DISTRIBUTION_SEED) {
        return MakeNormalComplexVector(length, param.randomSeed);
    }
    return makeBlasComplexMatrix(static_cast<int>(length), 1, static_cast<int>(length), param.x, param.randomSeed);
}

// Upload x, run one aclblasIcamax call and read the index back.  Buffers are allocated only
// when the call is expected to read x; negative and quick-return cases use null placeholders.
aclblasStatus_t CallIcamaxNpu(
    aclblasHandle_t handle, aclrtStream stream, int n, const std::vector<aclblasComplex>& hostX, int incx, int* hostOut,
    bool resultIsNull)
{
    std::unique_ptr<DeviceBuffer> deviceX;
    const bool needX = n > 0 && incx > 0 && !hostX.empty();
    if (needX) {
        const size_t xLength = static_cast<size_t>(n - 1) * static_cast<size_t>(incx) + 1U;
        const size_t xBytes = xLength * sizeof(aclblasComplex);
        deviceX = std::make_unique<DeviceBuffer>(xBytes);
        deviceX->copyFromHost(hostX.data(), xBytes);
    }
    const aclblasComplex* xPtr = deviceX == nullptr ? nullptr : static_cast<const aclblasComplex*>(deviceX->ptr());

    if (resultIsNull) {
        return aclblasIcamax(handle, n, xPtr, incx, nullptr);
    }

    auto deviceResult = std::make_unique<DeviceBuffer>(sizeof(int32_t));
    const aclblasStatus_t status = aclblasIcamax(handle, n, xPtr, incx, static_cast<int32_t*>(deviceResult->ptr()));
    if (status != ACLBLAS_STATUS_SUCCESS) {
        return status;
    }
    if (aclrtSynchronizeStream(stream) != ACL_SUCCESS) {
        return ACLBLAS_STATUS_INTERNAL_ERROR;
    }
    deviceResult->copyToHost(hostOut, sizeof(int32_t));
    return status;
}

// Time back-to-back launches on resident device buffers and emit the [PERF] line.
void MeasureIcamaxPerf(
    aclblasHandle_t handle, aclrtStream stream, const IcamaxParam& param, const std::vector<aclblasComplex>& hostX)
{
    if (hostX.empty()) {
        return;
    }
    const size_t xBytes =
        (static_cast<size_t>(param.n - 1) * static_cast<size_t>(param.incx) + 1U) * sizeof(aclblasComplex);
    DeviceBuffer deviceX(xBytes);
    deviceX.copyFromHost(hostX.data(), xBytes);
    DeviceBuffer deviceResult(sizeof(int32_t));

    const aclblasComplex* xPtr = static_cast<const aclblasComplex*>(deviceX.ptr());
    int32_t* resultPtr = static_cast<int32_t*>(deviceResult.ptr());
    for (uint32_t i = 0U; i < PERF_WARMUP_TIMES; ++i) {
        (void)aclblasIcamax(handle, param.n, xPtr, param.incx, resultPtr);
    }
    if (aclrtSynchronizeStream(stream) != ACL_SUCCESS) {
        // Best effort drain: the caller owns deviceX/deviceResult and destroys them on return.
        (void)aclrtSynchronizeDevice();
        return;
    }

    aclrtEvent start = nullptr;
    aclrtEvent stop = nullptr;
    if (aclrtCreateEvent(&start) != ACL_SUCCESS || aclrtCreateEvent(&stop) != ACL_SUCCESS) {
        aclrtDestroyEvent(start);
        aclrtDestroyEvent(stop);
        return;
    }
    float elapsedMs = 0.0F;
    bool ok = aclrtRecordEvent(start, stream) == ACL_SUCCESS;
    for (uint32_t i = 0U; i < PERF_SAMPLE_TIMES && ok; ++i) {
        ok = aclblasIcamax(handle, param.n, xPtr, param.incx, resultPtr) == ACLBLAS_STATUS_SUCCESS;
    }
    if (ok) {
        ok = aclrtRecordEvent(stop, stream) == ACL_SUCCESS;
    }
    // Drain whatever was queued before the device buffers are released; elapsed time is only
    // reported when every launch and the drain succeeded.
    const bool drained = aclrtSynchronizeStream(stream) == ACL_SUCCESS;
    if (!drained) {
        (void)aclrtSynchronizeDevice();
    }
    ok = ok && drained;
    if (ok) {
        ok = aclrtEventElapsedTime(&elapsedMs, start, stop) == ACL_SUCCESS;
    }
    if (ok) {
        std::cout << "[PERF] case=" << param.caseName << " n=" << param.n << " incx=" << param.incx
                  << " avg_us=" << (static_cast<double>(elapsedMs) * 1000.0 / PERF_SAMPLE_TIMES) << std::endl;
    } else {
        std::cout << "[PERF] case=" << param.caseName << " measurement failed" << std::endl;
    }
    aclrtDestroyEvent(start);
    aclrtDestroyEvent(stop);
}

// Lay the logical values out with the given stride (padding slots = 0).
std::vector<aclblasComplex> MakeStridedVector(const std::vector<aclblasComplex>& logical, int incx)
{
    const size_t n = logical.size();
    const size_t physical = (n == 0U) ? 0U : (n - 1U) * static_cast<size_t>(incx) + 1U;
    std::vector<aclblasComplex> padded(physical, aclblasComplex{0.0F, 0.0F});
    for (size_t i = 0U; i < n; ++i) {
        padded[i * static_cast<size_t>(incx)] = logical[i];
    }
    return padded;
}

} // namespace

class IcamaxTest : public BlasTest<IcamaxParam> {};

TEST_F(IcamaxTest, NullHandle)
{
    int result = -1;
    EXPECT_EQ(aclblasIcamax(nullptr, 1, nullptr, 1, &result), ACLBLAS_STATUS_HANDLE_IS_NULLPTR);
}

TEST_F(IcamaxTest, NullResult)
{
    const aclblasComplex input{1.0F, -2.0F};
    EXPECT_EQ(aclblasIcamax(IcamaxTest::handle_, 1, &input, 1, nullptr), ACLBLAS_STATUS_INVALID_VALUE);
}

TEST_F(IcamaxTest, NullResultOnQuickReturn)
{
    // A null result outranks the quick return: the error must be reported for n == 0 as well.
    EXPECT_EQ(aclblasIcamax(IcamaxTest::handle_, 0, nullptr, 1, nullptr), ACLBLAS_STATUS_INVALID_VALUE);
    EXPECT_EQ(aclblasIcamax(IcamaxTest::handle_, 4, nullptr, 0, nullptr), ACLBLAS_STATUS_INVALID_VALUE);
}

INSTANTIATE_TEST_SUITE_P(
    Icamax, IcamaxTest, ::testing::ValuesIn(GetCasesFromCsv<IcamaxParam>(GetIcamaxCsvPath())),
    PrintCaseInfoString<IcamaxParam>);

TEST_P(IcamaxTest, CsvDriven)
{
    const auto& param = GetParam();
    const bool xIsNull = param.x.method == BlasFillMode::M_NULLPTR;
    const int64_t xLength =
        param.n > 0 && param.incx > 0 && !xIsNull ? static_cast<int64_t>(param.n - 1) * param.incx + 1 : 0;

    std::vector<aclblasComplex> input;
    if (xLength > 0) {
        input = MakeIcamaxInput(xLength, param);
    }

    int actual = -1;
    const aclblasStatus_t status = CallIcamaxNpu(
        IcamaxTest::handle_, IcamaxTest::stream_, param.n, input, param.incx, &actual, param.resultIsNull);
    EXPECT_EQ(static_cast<int>(status), static_cast<int>(param.expectResult))
        << "[" << param.caseName << "] unexpected status";
    if (status != ACLBLAS_STATUS_SUCCESS || param.resultIsNull) {
        return;
    }

    int expected = -1;
    const aclblasStatus_t goldenStatus =
        aclblasIcamax_cpu(IcamaxTest::handle_, param.n, input.data(), param.incx, &expected);
    ASSERT_EQ(goldenStatus, ACLBLAS_STATUS_SUCCESS);
    EXPECT_EQ(actual, expected) << "[" << param.caseName << "] NPU=" << actual << " golden=" << expected;

    if (IsPerfCase(param.caseName)) {
        MeasureIcamaxPerf(IcamaxTest::handle_, IcamaxTest::stream_, param, input);
    }
}

// Hand written boundary cases: the CSV fill modes cannot express mixed NaN / Inf / FLT_MAX
// layouts.  Expected indices follow the Netlib scan (seed index 1, strict ">").

namespace {

struct BoundaryCase {
    const char* name;
    std::vector<aclblasComplex> logical;
    int incx;
    int expected;
};

int RunBoundaryCase(const BoundaryCase& testCase, aclblasHandle_t handle, aclrtStream stream)
{
    const std::vector<aclblasComplex> physical = MakeStridedVector(testCase.logical, testCase.incx);
    int actual = -1;
    const aclblasStatus_t status = CallIcamaxNpu(
        handle, stream, static_cast<int>(testCase.logical.size()), physical, testCase.incx, &actual, false);
    EXPECT_EQ(status, ACLBLAS_STATUS_SUCCESS) << "[" << testCase.name << "] status";
    return actual;
}

} // namespace

TEST_F(IcamaxTest, BoundaryNanAndInfSemantics)
{
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();
    const float maxFloat = std::numeric_limits<float>::max();
    const BoundaryCase cases[] = {
        // Netlib seeds index 1, so a leading NaN pins the answer to 1.
        {"first_nan_wins", {{nan, 0.0F}, {100.0F, 0.0F}, {1.0F, 0.0F}}, 1, 1},
        {"first_component_nan", {{0.0F, nan}, {5.0F, 5.0F}}, 1, 1},
        // A NaN after the first element never satisfies ">", so it is skipped.
        {"later_nan_ignored", {{3.0F, 0.0F}, {nan, nan}, {5.0F, 0.0F}, {2.0F, 0.0F}}, 1, 3},
        {"all_nan", {{nan, 0.0F}, {0.0F, nan}, {nan, nan}}, 1, 1},
        // The first Inf wins: a later Inf cannot be strictly greater.
        {"first_inf_wins", {{1.0F, 0.0F}, {inf, 0.0F}, {0.0F, inf}, {2.0F, 0.0F}}, 1, 2},
        {"inf_via_imag", {{-inf, -3.0F}, {1.0F, 1.0F}}, 1, 1},
        // FLT_MAX is a legal score, so the sentinel must not shadow it.
        {"flt_max_wins", {{1.0F, 1.0F}, {maxFloat, 0.0F}}, 1, 2},
        {"flt_max_first", {{maxFloat, 0.0F}, {1.0F, 1.0F}}, 1, 1},
        {"near_flt_max_pair", {{7.0F, 1.0F}, {2.0F, maxFloat / 2.0F}}, 1, 2},
    };
    for (const BoundaryCase& testCase : cases) {
        SCOPED_TRACE(testCase.name);
        EXPECT_EQ(RunBoundaryCase(testCase, IcamaxTest::handle_, IcamaxTest::stream_), testCase.expected);
    }
}

TEST_F(IcamaxTest, BoundaryTieAndSignSemantics)
{
    const BoundaryCase cases[] = {
        {"all_zero_first", {{0.0F, 0.0F}, {0.0F, 0.0F}, {0.0F, 0.0F}}, 1, 1},
        {"constant_first", {{2.0F, -3.0F}, {3.0F, 2.0F}, {-2.0F, -3.0F}}, 1, 1},
        {"tie_after_update", {{1.0F, 0.0F}, {2.0F, 0.0F}, {0.0F, 2.0F}}, 1, 2},
        {"negative_scores_only", {{-1.0F, -2.0F}, {-3.0F, -0.5F}, {-2.0F, -2.0F}}, 1, 3},
        {"strided_tie_first", {{1.0F, 2.0F}, {0.0F, 0.0F}, {3.0F, 0.0F}}, 2, 1},
        {"strided_inc3", {{1.0F, 1.0F}, {0.0F, 0.0F}, {-4.0F, 1.0F}}, 3, 3},
    };
    for (const BoundaryCase& testCase : cases) {
        SCOPED_TRACE(testCase.name);
        EXPECT_EQ(RunBoundaryCase(testCase, IcamaxTest::handle_, IcamaxTest::stream_), testCase.expected);
    }
}

TEST_F(IcamaxTest, BoundaryBlockAndTileEdges)
{
    // 32-complex group edge, 4096-complex tile edge and the sub-group scalar remainder.
    for (uint32_t n : {31U, 32U, 33U, 4095U, 4096U, 4097U, 8191U, 8192U}) {
        SCOPED_TRACE(n);
        std::vector<aclblasComplex> logical(n, aclblasComplex{0.0F, 0.0F});
        logical[n - 1U] = aclblasComplex{6.0F, 1.0F}; // score 7 at the very last element
        const int actual = RunBoundaryCase(
            {"last_element_wins", logical, 1, static_cast<int>(n)}, IcamaxTest::handle_, IcamaxTest::stream_);
        EXPECT_EQ(actual, static_cast<int>(n));
    }
    // Largest index in the first group beats everything after it.
    {
        std::vector<aclblasComplex> logical(4097U, aclblasComplex{0.0F, 0.5F});
        logical[31] = aclblasComplex{4.0F, 4.0F};
        EXPECT_EQ(
            RunBoundaryCase({"group_edge_first_max", logical, 1, 32}, IcamaxTest::handle_, IcamaxTest::stream_), 32);
    }
}

TEST_F(IcamaxTest, UndersizedWorkspaceRejectedBeforeUpload)
{
    // Issue #1831: on the strided path the gather offset table must not be uploaded into a
    // workspace smaller than the tiling requirement; the call fails before any device write
    // enters the stream instead of failing only at kernel launch.  A sentinel region right
    // behind the declared workspace locks that in: the pre-fix implementation queued the
    // offset upload first and its out-of-bounds tail would overwrite the sentinel bytes.
    constexpr uint32_t N = 64U;
    constexpr int INCX = 2;
    // Mirror of the host tiling for n=64 / incx=2 (CalcIcamaxTiling + IcamaxRequiredWorkspace
    // in icamax_host.cpp): offsetStart = 8 floats and strideChunk = 2048 floats, so the
    // requirement is Align32((8 + 2*2048) * 4) = 16416 bytes.  Update this constant together
    // with the host formula if it ever changes.
    constexpr size_t REQUIRED_WORKSPACE_BYTES = 16416U;
    constexpr size_t WORKSPACE_ALIGN_BYTES = 32U;
    constexpr size_t SENTINEL_BYTES = 128U;
    constexpr uint8_t SENTINEL_VALUE = 0xA5U;
    static_assert(REQUIRED_WORKSPACE_BYTES % WORKSPACE_ALIGN_BYTES == 0U, "requirement must be 32B aligned");
    // One alignment step below the requirement keeps the pre-check failing while the sentinel
    // sits immediately behind the declared workspace.
    const size_t smallWorkspaceBytes = REQUIRED_WORKSPACE_BYTES - WORKSPACE_ALIGN_BYTES;

    aclblasHandle_t limited = nullptr;
    ASSERT_EQ(aclblasCreate(&limited), ACLBLAS_STATUS_SUCCESS);
    std::vector<aclblasComplex> logical(N, aclblasComplex{1.0F, 0.0F});
    const std::vector<aclblasComplex> physical = MakeStridedVector(logical, INCX);
    const size_t xBytes = physical.size() * sizeof(aclblasComplex);
    DeviceBuffer deviceX(xBytes);
    deviceX.copyFromHost(physical.data(), xBytes);
    DeviceBuffer deviceResult(sizeof(int32_t));

    // Workspace and sentinel share one device allocation: [0, smallWorkspaceBytes) is the
    // declared user workspace (never freed by the library), the bytes behind it are the
    // sentinel.  RAII buffers keep the device memory freed on every early exit below.
    DeviceBuffer workspaceAndSentinel(smallWorkspaceBytes + SENTINEL_BYTES);
    ASSERT_EQ(aclblasSetStream(limited, IcamaxTest::stream_), ACLBLAS_STATUS_SUCCESS);
    ASSERT_EQ(
        aclblasSetWorkspace(limited, workspaceAndSentinel.bytePtr(), smallWorkspaceBytes), ACLBLAS_STATUS_SUCCESS);
    ASSERT_EQ(
        aclrtMemsetAsync(
            workspaceAndSentinel.bytePtr() + smallWorkspaceBytes, SENTINEL_BYTES, SENTINEL_VALUE, SENTINEL_BYTES,
            IcamaxTest::stream_),
        ACL_SUCCESS);
    ASSERT_EQ(aclrtSynchronizeStream(IcamaxTest::stream_), ACL_SUCCESS);

    // n=64 with incx=2 keeps strideChunk != 0 (gather offsets needed) while the declared
    // workspace is one alignment step below the required offsetStart + 2*strideChunk footprint.
    EXPECT_EQ(
        aclblasIcamax(
            limited, static_cast<int>(N), static_cast<const aclblasComplex*>(deviceX.ptr()), INCX,
            static_cast<int32_t*>(deviceResult.ptr())),
        ACLBLAS_STATUS_EXECUTION_FAILED);
    ASSERT_EQ(aclrtSynchronizeStream(IcamaxTest::stream_), ACL_SUCCESS);

    std::vector<uint8_t> observed(SENTINEL_BYTES, 0U);
    ASSERT_EQ(
        aclrtMemcpy(
            observed.data(), observed.size(), workspaceAndSentinel.bytePtr() + smallWorkspaceBytes, SENTINEL_BYTES,
            ACL_MEMCPY_DEVICE_TO_HOST),
        ACL_SUCCESS);
    for (size_t i = 0U; i < SENTINEL_BYTES; ++i) {
        ASSERT_EQ(observed[i], SENTINEL_VALUE) << "sentinel byte " << i << " written before the rejection";
    }

    EXPECT_EQ(aclblasDestroy(limited), ACLBLAS_STATUS_SUCCESS);
}
