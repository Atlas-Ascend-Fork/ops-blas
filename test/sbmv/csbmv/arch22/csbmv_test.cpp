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
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <random>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "acl/acl.h"
#include "blas_test.h"
#include "cann_ops_blas.h"
#include "csv_loader.h"
#include "csbmv_golden.h"
#include "csbmv_npu_wrapper.h"
#include "csbmv_param.h"
#include "fill.h"
#include "verify.h"

namespace {

struct CsbmvSmokeParam {};

class CsbmvArch22Test : public BlasTest<CsbmvSmokeParam> {};

class DeviceBuffer {
public:
    explicit DeviceBuffer(size_t bytes) : bytes_(bytes) { (void)aclrtMalloc(&ptr_, bytes_, ACL_MEM_MALLOC_HUGE_FIRST); }
    ~DeviceBuffer()
    {
        if (ptr_ != nullptr) {
            aclrtFree(ptr_);
        }
    }
    void* get() const { return ptr_; }
    size_t bytes() const { return bytes_; }

private:
    void* ptr_ = nullptr;
    size_t bytes_ = 0;
};

static aclblasComplex Mul(const aclblasComplex& a, const aclblasComplex& b)
{
    return {a.real * b.real - a.imag * b.imag, a.real * b.imag + a.imag * b.real};
}

static aclblasComplex Add(const aclblasComplex& a, const aclblasComplex& b)
{
    return {a.real + b.real, a.imag + b.imag};
}

static void ExpectMereMare(
    const std::vector<aclblasComplex>& actual, const std::vector<aclblasComplex>& expected, const std::string& caseName)
{
    ASSERT_EQ(actual.size(), expected.size());
    VerifyConfig config;
    config.mode = PrecisionMode::MERE_MARE;
    config.mereThreshold = 1.0 / 8192.0;
    config.mareMultiplier = 10.0;
    EXPECT_TRUE(Verifier::verifyMereMareComplexFloat(
        actual.data(), expected.data(), actual.size(), config.mereThreshold, config.mareMultiplier, 1.0 / 16384.0,
        caseName));
}

static size_t LogicalIndex(int logical, int n, int inc)
{
    const size_t stride = static_cast<size_t>(inc < 0 ? -static_cast<int64_t>(inc) : inc);
    const size_t index = static_cast<size_t>(inc < 0 ? n - 1 - logical : logical);
    return index * stride;
}

// Netlib CSBMV stores one triangle by columns.  This oracle addresses
// the stored column directly and mirrors it into a dense symmetric matrix;
// it deliberately does not share the kernel's row/column BandedIndex helper.
static size_t NetlibStoredIndex(int storedRow, int column, int k, int lda, aclblasFillMode_t uplo)
{
    if (uplo == ACLBLAS_LOWER) {
        return static_cast<size_t>(storedRow - column) + static_cast<size_t>(lda) * static_cast<size_t>(column);
    }
    return static_cast<size_t>(k - (column - storedRow)) + static_cast<size_t>(lda) * static_cast<size_t>(column);
}

static std::vector<aclblasComplex> CsbmvReference(
    aclblasFillMode_t uplo, int n, int k, int lda, int incx, int incy, const aclblasComplex& alpha,
    const std::vector<aclblasComplex>& hostA, const std::vector<aclblasComplex>& hostX, const aclblasComplex& beta,
    const std::vector<aclblasComplex>& hostY)
{
    std::vector<aclblasComplex> expected = hostY;
    std::vector<aclblasComplex> dense(static_cast<size_t>(n) * static_cast<size_t>(n), {0.0f, 0.0f});
    const int kEff = std::min(k, std::max(n - 1, 0));
    for (int column = 0; column < n; ++column) {
        const int firstStoredRow = uplo == ACLBLAS_LOWER ? column : std::max(0, column - kEff);
        const int lastStoredRow = uplo == ACLBLAS_LOWER ? std::min(n - 1, column + kEff) : column;
        for (int storedRow = firstStoredRow; storedRow <= lastStoredRow; ++storedRow) {
            const size_t aIndex = NetlibStoredIndex(storedRow, column, k, lda, uplo);
            const auto value = hostA[aIndex];
            const int row = storedRow;
            const int col = column;
            dense[static_cast<size_t>(row) * static_cast<size_t>(n) + static_cast<size_t>(col)] = value;
            dense[static_cast<size_t>(col) * static_cast<size_t>(n) + static_cast<size_t>(row)] = value;
        }
    }
    for (int row = 0; row < n; ++row) {
        aclblasComplex sum{0.0f, 0.0f};
        if (alpha.real != 0.0f || alpha.imag != 0.0f) {
            const int colBegin = std::max(0, row - k);
            const int colEnd = std::min(n, row + k + 1);
            for (int col = colBegin; col < colEnd; ++col) {
                const size_t denseIndex = static_cast<size_t>(row) * static_cast<size_t>(n) + static_cast<size_t>(col);
                const size_t xIndex = LogicalIndex(col, n, incx);
                sum = Add(sum, Mul(dense[denseIndex], hostX[xIndex]));
            }
        }
        const size_t yIndex = LogicalIndex(row, n, incy);
        const aclblasComplex by =
            (beta.real == 0.0f && beta.imag == 0.0f) ? aclblasComplex{0.0f, 0.0f} : Mul(beta, hostY[yIndex]);
        expected[yIndex] = Add(Mul(alpha, sum), by);
    }
    return expected;
}

static std::vector<aclblasComplex> MakeLower()
{
    const float nan = std::numeric_limits<float>::quiet_NaN();
    return {
        {2.0f, 1.0f}, {1.0f, 2.0f},  {nan, nan}, {3.0f, -2.0f}, {-2.0f, 1.0f}, {nan, nan},
        {4.0f, 3.0f}, {3.0f, -4.0f}, {nan, nan}, {5.0f, -1.0f}, {nan, nan},    {nan, nan},
    };
}

static std::vector<aclblasComplex> MakeUpper()
{
    const float nan = std::numeric_limits<float>::quiet_NaN();
    return {
        {nan, nan},    {2.0f, 1.0f}, {nan, nan}, {1.0f, 2.0f},  {3.0f, -2.0f}, {nan, nan},
        {-2.0f, 1.0f}, {4.0f, 3.0f}, {nan, nan}, {3.0f, -4.0f}, {5.0f, -1.0f}, {nan, nan},
    };
}

static void RunDeviceCsbmv(
    aclblasHandle_t handle, aclrtStream stream, aclblasFillMode_t uplo, int n, int k, int lda, int incx, int incy,
    const aclblasComplex* alpha, const aclblasComplex* beta, const std::vector<aclblasComplex>& hostA,
    const std::vector<aclblasComplex>& hostX, std::vector<aclblasComplex>& hostY)
{
    DeviceBuffer dA(hostA.size() * sizeof(aclblasComplex));
    DeviceBuffer dX(hostX.size() * sizeof(aclblasComplex));
    DeviceBuffer dY(hostY.size() * sizeof(aclblasComplex));
    ASSERT_NE(dA.get(), nullptr);
    ASSERT_NE(dX.get(), nullptr);
    ASSERT_NE(dY.get(), nullptr);
    ASSERT_EQ(aclrtMemcpy(dA.get(), dA.bytes(), hostA.data(), dA.bytes(), ACL_MEMCPY_HOST_TO_DEVICE), ACL_SUCCESS);
    ASSERT_EQ(aclrtMemcpy(dX.get(), dX.bytes(), hostX.data(), dX.bytes(), ACL_MEMCPY_HOST_TO_DEVICE), ACL_SUCCESS);
    ASSERT_EQ(aclrtMemcpy(dY.get(), dY.bytes(), hostY.data(), dY.bytes(), ACL_MEMCPY_HOST_TO_DEVICE), ACL_SUCCESS);
    ASSERT_EQ(
        aclblasCsbmv(
            handle, uplo, n, k, alpha, static_cast<const aclblasComplex*>(dA.get()), lda,
            static_cast<const aclblasComplex*>(dX.get()), incx, beta, static_cast<aclblasComplex*>(dY.get()), incy),
        ACLBLAS_STATUS_SUCCESS);
    ASSERT_EQ(aclrtSynchronizeStream(stream), ACL_SUCCESS);
    ASSERT_EQ(aclrtMemcpy(hostY.data(), dY.bytes(), dY.get(), dY.bytes(), ACL_MEMCPY_DEVICE_TO_HOST), ACL_SUCCESS);
}

static void RunSmoke(
    aclblasHandle_t handle, aclrtStream stream, aclblasFillMode_t uplo, const std::vector<aclblasComplex>& hostA)
{
    constexpr int n = 4;
    constexpr int k = 1;
    constexpr int lda = 3;
    constexpr int incx = 1;
    constexpr int incy = 1;
    const aclblasComplex alpha{1.0f, 0.5f};
    const aclblasComplex beta{-0.25f, 0.75f};
    const std::vector<aclblasComplex> hostX{{1.0f, 1.0f}, {2.0f, -1.0f}, {-1.0f, 2.0f}, {3.0f, 0.5f}};
    std::vector<aclblasComplex> hostY{{1.0f, -2.0f}, {-3.0f, 1.0f}, {0.5f, 0.25f}, {-2.0f, -2.0f}};
    std::vector<aclblasComplex> expected = hostY;
    const aclblasComplex taskSmokeExpected[] = {{3.25f, 9.75f}, {7.5f, -10.0f}, {-1.5625f, -2.1875f}, {17.75f, 18.75f}};
    expected = CsbmvReference(uplo, n, k, lda, incx, incy, alpha, hostA, hostX, beta, hostY);
    for (int i = 0; i < n; ++i) {
        EXPECT_NEAR(expected[static_cast<size_t>(i)].real, taskSmokeExpected[i].real, 1e-4f);
        EXPECT_NEAR(expected[static_cast<size_t>(i)].imag, taskSmokeExpected[i].imag, 1e-4f);
    }

    RunDeviceCsbmv(handle, stream, uplo, n, k, lda, incx, incy, &alpha, &beta, hostA, hostX, hostY);

    std::vector<aclblasComplex> result(n);
    result = hostY;
    ExpectMereMare(result, expected, "nonhermitian_smoke");
}

struct CsbmvCase {
    const char* name;
    aclblasFillMode_t uplo;
    int n;
    int k;
    int lda;
    int incx;
    int incy;
    aclblasComplex alpha;
    aclblasComplex beta;
    bool pureImaginary = false;
    bool cancellation = false;
    bool dynamicRange = false;
    bool subnormal = false;
    bool overflow = false;
};

struct CsbmvHostData {
    std::vector<aclblasComplex> a;
    std::vector<aclblasComplex> x;
    std::vector<aclblasComplex> y;
    aclblasComplex alpha{0.0f, 0.0f};
    aclblasComplex beta{0.0f, 0.0f};
    aclblasComplex guard{12345.25f, -54321.5f};
};

struct CsbmvPointers {
    const aclblasComplex* alpha = nullptr;
    const aclblasComplex* a = nullptr;
    const aclblasComplex* x = nullptr;
    const aclblasComplex* beta = nullptr;
    aclblasComplex* y = nullptr;
};

static aclblasComplex MakeXValue(const CsbmvCase& testCase, int row)
{
    if (testCase.dynamicRange) {
        return {1.0e-10f, -1.0e-10f};
    }
    if (testCase.subnormal) {
        return {1.0e-20f, -1.0e-20f};
    }
    if (testCase.overflow) {
        return {2.0f, 0.0f};
    }
    if (testCase.cancellation) {
        // Keep x's sign fixed so the alternating matrix terms exercise
        // cancellation across the Kahan reduction.
        (void)row;
        return {1.0f, 0.125f};
    }
    return testCase.pureImaginary ?
               aclblasComplex{0.0f, -0.5f * static_cast<float>(row + 2)} :
               aclblasComplex{0.25f * static_cast<float>(row + 1), -0.5f * static_cast<float>(row + 2)};
}

static aclblasComplex MakeYValue(const CsbmvCase& testCase, int row)
{
    if (testCase.dynamicRange) {
        return {1.0e10f, -1.0e10f};
    }
    if (testCase.subnormal) {
        return {1.0e-20f, -1.0e-20f};
    }
    if (testCase.overflow) {
        return {0.0f, 0.0f};
    }
    if (testCase.cancellation) {
        return {0.5f * static_cast<float>(row + 1), -0.25f * static_cast<float>(row + 2)};
    }
    return testCase.pureImaginary ?
               aclblasComplex{0.0f, 0.125f * static_cast<float>(row + 3)} :
               aclblasComplex{-0.75f * static_cast<float>(row + 1), 0.125f * static_cast<float>(row + 3)};
}

static aclblasComplex MakeAValue(const CsbmvCase& testCase, int lo, int hi)
{
    if (testCase.dynamicRange) {
        return ((lo + hi) & 1) == 0 ? aclblasComplex{1.0e10f, -1.0e10f} : aclblasComplex{1.0e-10f, 1.0e-10f};
    }
    if (testCase.subnormal) {
        return {1.0e-20f, -1.0e-20f};
    }
    if (testCase.overflow) {
        return {std::numeric_limits<float>::max(), 0.0f};
    }
    if (testCase.cancellation) {
        const float sign = ((hi + lo) & 1) == 0 ? 1.0f : -1.0f;
        return {
            1000.0f * sign + 0.125f * static_cast<float>(lo + 1), 125.0f * sign + 0.0625f * static_cast<float>(hi + 1)};
    }
    return testCase.pureImaginary ?
               aclblasComplex{0.0f, -0.25f * static_cast<float>(hi + 2) + 0.03125f * static_cast<float>(lo)} :
               aclblasComplex{
                   0.375f * static_cast<float>(lo + 1) + 0.0625f * static_cast<float>(hi),
                   -0.25f * static_cast<float>(hi + 2) + 0.03125f * static_cast<float>(lo)};
}

static void FillVectorData(const CsbmvCase& testCase, CsbmvHostData& data)
{
    for (int row = 0; row < testCase.n; ++row) {
        data.x[LogicalIndex(row, testCase.n, testCase.incx)] = MakeXValue(testCase, row);
        data.y[LogicalIndex(row, testCase.n, testCase.incy)] = MakeYValue(testCase, row);
    }
}

static void FillMatrixData(const CsbmvCase& testCase, CsbmvHostData& data)
{
    const int bandwidth = std::min(testCase.k, testCase.n - 1);
    for (int column = 0; column < testCase.n; ++column) {
        const int firstStoredRow = testCase.uplo == ACLBLAS_LOWER ? column : std::max(0, column - bandwidth);
        const int lastStoredRow =
            testCase.uplo == ACLBLAS_LOWER ? std::min(testCase.n - 1, column + bandwidth) : column;
        for (int storedRow = firstStoredRow; storedRow <= lastStoredRow; ++storedRow) {
            const int lo = std::min(storedRow, column);
            const int hi = std::max(storedRow, column);
            const size_t aIndex = NetlibStoredIndex(storedRow, column, testCase.k, testCase.lda, testCase.uplo);
            data.a[aIndex] = MakeAValue(testCase, lo, hi);
        }
    }
}

static CsbmvHostData CsbmvBuildHostData(const CsbmvCase& testCase)
{
    const int n = testCase.n;
    const int k = testCase.k;
    const int lda = testCase.lda;
    const size_t xStride =
        static_cast<size_t>(testCase.incx < 0 ? -static_cast<int64_t>(testCase.incx) : testCase.incx);
    const size_t yStride =
        static_cast<size_t>(testCase.incy < 0 ? -static_cast<int64_t>(testCase.incy) : testCase.incy);
    const size_t xSize = 1U + static_cast<size_t>(n - 1) * xStride;
    const size_t ySize = 1U + static_cast<size_t>(n - 1) * yStride;
    CsbmvHostData data;
    const aclblasComplex guard = data.guard;
    data.alpha = testCase.alpha;
    data.beta = testCase.beta;
    data.a.assign(static_cast<size_t>(lda) * static_cast<size_t>(n), guard);
    data.x.assign(xSize, guard);
    data.y.assign(ySize, guard);

    FillVectorData(testCase, data);
    FillMatrixData(testCase, data);

    return data;
}

static CsbmvPointers CsbmvBuildPointers(const CsbmvCase& testCase, CsbmvHostData& data)
{
    (void)testCase;
    return {
        &data.alpha, data.a.empty() ? nullptr : data.a.data(), data.x.empty() ? nullptr : data.x.data(), &data.beta,
        data.y.empty() ? nullptr : data.y.data()};
}

static std::vector<aclblasComplex> CsbmvReference(const CsbmvCase& testCase, const CsbmvHostData& data)
{
    return CsbmvReference(
        testCase.uplo, testCase.n, testCase.k, testCase.lda, testCase.incx, testCase.incy, data.alpha, data.a, data.x,
        data.beta, data.y);
}

static void CsbmvVerify(
    const CsbmvCase& testCase, const CsbmvHostData& data, const std::vector<aclblasComplex>& expected)
{
    std::vector<aclblasComplex> actualLogical;
    std::vector<aclblasComplex> expectedLogical;
    actualLogical.reserve(static_cast<size_t>(testCase.n));
    expectedLogical.reserve(static_cast<size_t>(testCase.n));
    const size_t absIncy =
        static_cast<size_t>(testCase.incy < 0 ? -static_cast<int64_t>(testCase.incy) : testCase.incy);
    for (size_t index = 0; index < data.y.size(); ++index) {
        const bool logical = (index % absIncy) == 0U && index / absIncy < static_cast<size_t>(testCase.n);
        if (!logical) {
            EXPECT_FLOAT_EQ(data.y[index].real, data.guard.real);
            EXPECT_FLOAT_EQ(data.y[index].imag, data.guard.imag);
            continue;
        }
        actualLogical.push_back(data.y[index]);
        expectedLogical.push_back(expected[index]);
    }
    ExpectMereMare(actualLogical, expectedLogical, testCase.name);
}

static void RunGeneratedCase(aclblasHandle_t handle, aclrtStream stream, const CsbmvCase& testCase)
{
    CsbmvHostData host = CsbmvBuildHostData(testCase);
    const CsbmvPointers pointers = CsbmvBuildPointers(testCase, host);

    const std::vector<aclblasComplex> expected = CsbmvReference(testCase, host);
    SCOPED_TRACE(testCase.name);
    RunDeviceCsbmv(
        handle, stream, testCase.uplo, testCase.n, testCase.k, testCase.lda, testCase.incx, testCase.incy,
        pointers.alpha, pointers.beta, host.a, host.x, host.y);
    CsbmvVerify(testCase, host, expected);
}

} // namespace

TEST_F(CsbmvArch22Test, ComplexSymmetricLowerAndUpper)
{
    RunSmoke(handle_, stream_, ACLBLAS_LOWER, MakeLower());
    RunSmoke(handle_, stream_, ACLBLAS_UPPER, MakeUpper());
}

TEST_F(CsbmvArch22Test, NullHandle)
{
    aclblasComplex alpha{1.0f, 0.0f};
    aclblasComplex beta{0.0f, 0.0f};
    aclblasComplex a{1.0f, 0.0f};
    aclblasComplex x{1.0f, 0.0f};
    aclblasComplex y{0.0f, 0.0f};
    EXPECT_EQ(
        aclblasCsbmv(nullptr, ACLBLAS_LOWER, 1, 0, &alpha, &a, 1, &x, 1, &beta, &y, 1),
        ACLBLAS_STATUS_HANDLE_IS_NULLPTR);
}

TEST_F(CsbmvArch22Test, ParameterChecksAndZeroSizeQuickReturn)
{
    aclblasComplex alpha{1.0f, 0.0f};
    aclblasComplex beta{0.0f, 0.0f};
    aclblasComplex value{1.0f, 0.0f};
    EXPECT_EQ(
        aclblasCsbmv(handle_, ACLBLAS_LOWER, -1, 0, &alpha, &value, 1, &value, 1, &beta, &value, 1),
        ACLBLAS_STATUS_INVALID_VALUE);
    EXPECT_EQ(
        aclblasCsbmv(handle_, ACLBLAS_LOWER, 1, -1, &alpha, &value, 1, &value, 1, &beta, &value, 1),
        ACLBLAS_STATUS_INVALID_VALUE);
    EXPECT_EQ(
        aclblasCsbmv(handle_, ACLBLAS_LOWER, 1, 1, &alpha, &value, 1, &value, 0, &beta, &value, 1),
        ACLBLAS_STATUS_INVALID_VALUE);
    EXPECT_EQ(
        aclblasCsbmv(handle_, static_cast<aclblasFillMode_t>(99), 1, 0, &alpha, &value, 1, &value, 1, &beta, &value, 1),
        ACLBLAS_STATUS_INVALID_VALUE);
    EXPECT_EQ(
        aclblasCsbmv(handle_, ACLBLAS_LOWER, 1, 2, &alpha, &value, 1, &value, 1, &beta, &value, 1),
        ACLBLAS_STATUS_INVALID_VALUE);
    EXPECT_EQ(
        aclblasCsbmv(handle_, ACLBLAS_LOWER, 1, INT_MAX, &alpha, &value, INT_MAX, &value, 1, &beta, &value, 1),
        ACLBLAS_STATUS_INVALID_VALUE);
    EXPECT_EQ(
        aclblasCsbmv(handle_, ACLBLAS_LOWER, INT_MAX, 0, &alpha, &value, INT_MAX, &value, 1, &beta, &value, 1),
        ACLBLAS_STATUS_INVALID_VALUE);
    EXPECT_EQ(
        aclblasCsbmv(handle_, ACLBLAS_LOWER, INT_MAX, 0, &alpha, &value, 1, &value, INT_MAX, &beta, &value, 1),
        ACLBLAS_STATUS_INVALID_VALUE);
    EXPECT_EQ(
        aclblasCsbmv(handle_, ACLBLAS_LOWER, 1, 0, &alpha, &value, 1, &value, INT_MIN, &beta, &value, 1),
        ACLBLAS_STATUS_INVALID_VALUE);
    EXPECT_EQ(
        aclblasCsbmv(handle_, ACLBLAS_LOWER, 1, 0, nullptr, &value, 1, &value, 1, &beta, &value, 1),
        ACLBLAS_STATUS_INVALID_VALUE);
    // A zero-size operation still validates its structural arguments and
    // pointers before taking the quick return.
    EXPECT_EQ(
        aclblasCsbmv(handle_, ACLBLAS_LOWER, 0, 0, nullptr, nullptr, 0, nullptr, 0, nullptr, nullptr, 0),
        ACLBLAS_STATUS_INVALID_VALUE);
    EXPECT_EQ(
        aclblasCsbmv(handle_, static_cast<aclblasFillMode_t>(99), 0, 0, &alpha, &value, 1, &value, 1, &beta, &value, 1),
        ACLBLAS_STATUS_INVALID_VALUE);
    EXPECT_EQ(
        aclblasCsbmv(handle_, ACLBLAS_LOWER, 0, 0, &alpha, &value, 1, &value, 0, &beta, &value, 1),
        ACLBLAS_STATUS_INVALID_VALUE);
    EXPECT_EQ(
        aclblasCsbmv(handle_, ACLBLAS_LOWER, 0, 0, &alpha, &value, 0, &value, 1, &beta, &value, 1),
        ACLBLAS_STATUS_INVALID_VALUE);
    EXPECT_EQ(
        aclblasCsbmv(handle_, ACLBLAS_LOWER, 0, 0, &alpha, &value, 1, &value, 1, &beta, &value, 1),
        ACLBLAS_STATUS_SUCCESS);
}

TEST_F(CsbmvArch22Test, RejectsUnsupportedOverlappingStorage)
{
    // A and x are read-only inputs, so they may alias.  Aliases involving y
    // are rejected because the kernel writes y while reading A/x.
    constexpr int n = 3;
    constexpr int k = 1;
    constexpr int lda = 2;
    const aclblasComplex alpha{1.0f, 0.0f};
    const aclblasComplex beta{0.0f, 0.0f};
    DeviceBuffer shared(128U * sizeof(aclblasComplex));
    DeviceBuffer separate(128U * sizeof(aclblasComplex));
    ASSERT_NE(shared.get(), nullptr);
    ASSERT_NE(separate.get(), nullptr);
    auto* base = static_cast<aclblasComplex*>(shared.get());
    auto* shifted = reinterpret_cast<aclblasComplex*>(static_cast<uint8_t*>(shared.get()) + sizeof(aclblasComplex));
    auto* independent = static_cast<aclblasComplex*>(separate.get());
    ASSERT_EQ(aclrtMemset(shared.get(), shared.bytes(), 0, shared.bytes()), ACL_SUCCESS);
    ASSERT_EQ(aclrtMemset(separate.get(), separate.bytes(), 0, separate.bytes()), ACL_SUCCESS);
    const aclblasComplex noOpAlpha{0.0f, 0.0f};
    const aclblasComplex noOpBeta{1.0f, 0.0f};
    EXPECT_EQ(
        aclblasCsbmv(handle_, ACLBLAS_LOWER, n, k, &noOpAlpha, base, lda, base, 1, &noOpBeta, independent, 1),
        ACLBLAS_STATUS_SUCCESS);
    EXPECT_EQ(
        aclblasCsbmv(handle_, ACLBLAS_LOWER, n, k, &alpha, base, lda, shifted, 1, &beta, base, 1),
        ACLBLAS_STATUS_INVALID_VALUE);
    EXPECT_EQ(
        aclblasCsbmv(handle_, ACLBLAS_LOWER, n, k, &alpha, independent, lda, base, 1, &beta, base, 1),
        ACLBLAS_STATUS_INVALID_VALUE);
    ASSERT_EQ(aclrtSynchronizeStream(stream_), ACL_SUCCESS);
}

static void CheckNegativeStrideQuickPath(aclblasHandle_t handle, aclrtStream stream)
{
    // alpha=0 must not read NaN A/x; the negative strides still map logical
    // entries to physical positions 6,3,0 and 4,2,0 respectively.
    constexpr int n = 3;
    constexpr int k = 1;
    constexpr int lda = 2;
    constexpr int incx = -2;
    constexpr int incy = -3;
    const aclblasComplex alpha{0.0f, 0.0f};
    const aclblasComplex beta{0.5f, -1.0f};
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const std::vector<aclblasComplex> hostA(lda * n, {nan, nan});
    const std::vector<aclblasComplex> hostX(1 + (n - 1) * 2, {nan, nan});
    std::vector<aclblasComplex> hostY(1 + (n - 1) * 3, {nan, nan});
    hostY[0] = {2.0f, 3.0f};
    hostY[3] = {-1.0f, 4.0f};
    hostY[6] = {5.0f, -2.0f};
    RunDeviceCsbmv(handle, stream, ACLBLAS_LOWER, n, k, lda, incx, incy, &alpha, &beta, hostA, hostX, hostY);
    const aclblasComplex expected[] = {
        {0.5f * 5.0f - (-1.0f) * (-2.0f), 0.5f * (-2.0f) + (-1.0f) * 5.0f},
        {0.5f * (-1.0f) - (-1.0f) * 4.0f, 0.5f * 4.0f + (-1.0f) * (-1.0f)},
        {0.5f * 2.0f - (-1.0f) * 3.0f, 0.5f * 3.0f + (-1.0f) * 2.0f},
    };
    EXPECT_NEAR(hostY[6].real, expected[0].real, 1e-4f);
    EXPECT_NEAR(hostY[6].imag, expected[0].imag, 1e-4f);
    EXPECT_NEAR(hostY[3].real, expected[1].real, 1e-4f);
    EXPECT_NEAR(hostY[3].imag, expected[1].imag, 1e-4f);
    EXPECT_NEAR(hostY[0].real, expected[2].real, 1e-4f);
    EXPECT_NEAR(hostY[0].imag, expected[2].imag, 1e-4f);
}

static void CheckUpperPhysicalK(aclblasHandle_t handle, aclrtStream stream)
{
    constexpr int n = 1;
    constexpr int k = 3;
    constexpr int lda = 4;
    const aclblasComplex alpha{1.0f, 0.0f};
    const aclblasComplex beta{0.0f, 0.0f};
    const std::vector<aclblasComplex> hostA{{99.0f, 99.0f}, {98.0f, 98.0f}, {97.0f, 97.0f}, {2.0f, -1.0f}};
    const std::vector<aclblasComplex> hostX{{3.0f, 2.0f}};
    const float nan = std::numeric_limits<float>::quiet_NaN();
    std::vector<aclblasComplex> hostY{{nan, nan}};
    RunDeviceCsbmv(handle, stream, ACLBLAS_UPPER, n, k, lda, 1, 1, &alpha, &beta, hostA, hostX, hostY);
    EXPECT_NEAR(hostY[0].real, 8.0f, 1e-4f);
    EXPECT_NEAR(hostY[0].imag, 1.0f, 1e-4f);
}

TEST_F(CsbmvArch22Test, QuickPathsNegativeStrideAndPhysicalK)
{
    CheckNegativeStrideQuickPath(handle_, stream_);
    CheckUpperPhysicalK(handle_, stream_);
}

TEST_F(CsbmvArch22Test, DeterministicGoldenMatrixWithPaddingAndMixedStrides)
{
    const std::vector<CsbmvCase> cases = {
        {"n1_diag", ACLBLAS_LOWER, 1, 0, 1, 1, 1, {1.0f, 0.5f}, {-0.25f, 0.75f}},
        {"upper_full", ACLBLAS_UPPER, 2, 1, 3, 1, 1, {-0.5f, 1.25f}, {0.0f, 0.0f}},
        {"lower_stride", ACLBLAS_LOWER, 3, 1, 4, 2, -1, {0.75f, -0.25f}, {0.5f, 0.25f}},
        {"upper_diag_stride", ACLBLAS_UPPER, 5, 0, 2, -2, 3, {-1.0f, 0.0f}, {0.0f, -1.0f}},
        {"lower_midband", ACLBLAS_LOWER, 7, 2, 5, -3, 2, {0.125f, 0.875f}, {-0.75f, 0.5f}},
        {"upper_full_band", ACLBLAS_UPPER, 6, 5, 7, 3, -2, {1.0f, -1.0f}, {0.25f, 0.0f}},
        {"lower_k_ge_n", ACLBLAS_LOWER, 4, 8, 10, 1, -3, {-0.5f, -0.5f}, {1.0f, 0.0f}},
        {"upper_k_ge_n", ACLBLAS_UPPER, 3, 5, 7, -1, 1, {0.0f, 1.0f}, {-0.25f, -0.75f}},
        {"lower_long", ACLBLAS_LOWER, 9, 3, 6, 2, 2, {0.625f, -0.375f}, {0.0f, 0.0f}},
        {"upper_tail", ACLBLAS_UPPER, 11, 1, 4, -2, -3, {-0.125f, 0.25f}, {0.875f, -0.125f}},
        {"pure_imag_lower", ACLBLAS_LOWER, 5, 2, 4, -1, 2, {0.0f, 1.0f}, {0.0f, -1.0f}, true},
        {"pure_imag_upper", ACLBLAS_UPPER, 5, 2, 4, 2, -1, {0.0f, -0.75f}, {0.0f, 0.5f}, true},
    };
    for (const auto& testCase : cases) {
        RunGeneratedCase(handle_, stream_, testCase);
    }
}

TEST_F(CsbmvArch22Test, SeededGoldenExpansion128Cases)
{
    constexpr uint32_t seed = 0xC5B0A11U;
    std::mt19937 generator(seed);
    const int strideChoices[] = {-3, -2, -1, 1, 2, 3};
    std::uniform_int_distribution<int> nDistribution(1, 37);
    std::uniform_int_distribution<int> paddingDistribution(0, 4);
    std::uniform_int_distribution<int> strideDistribution(0, 5);
    std::uniform_int_distribution<int> scalarDistribution(-4, 4);
    std::uniform_int_distribution<int> uploDistribution(0, 1);

    for (int caseIndex = 0; caseIndex < 128; ++caseIndex) {
        CsbmvCase testCase{
            "seeded-golden-128",
            uploDistribution(generator) == 0 ? ACLBLAS_LOWER : ACLBLAS_UPPER,
            nDistribution(generator),
            0,
            0,
            strideChoices[strideDistribution(generator)],
            strideChoices[strideDistribution(generator)],
            {0.25f * static_cast<float>(scalarDistribution(generator)),
             0.25f * static_cast<float>(scalarDistribution(generator))},
            {0.25f * static_cast<float>(scalarDistribution(generator)),
             0.25f * static_cast<float>(scalarDistribution(generator))}};
        std::uniform_int_distribution<int> kDistribution(0, testCase.n + 3);
        testCase.k = kDistribution(generator);
        testCase.lda = testCase.k + 1 + paddingDistribution(generator);
        RunGeneratedCase(handle_, stream_, testCase);
        (void)caseIndex;
    }
}

TEST_F(CsbmvArch22Test, PrecisionDynamicRangeSubnormalAndOverflow)
{
    const std::vector<CsbmvCase> cases = {
        {"dynamic-range", ACLBLAS_LOWER, 65, 32, 34, 1, 1, {0.5f, 0.25f}, {0.25f, -0.125f}, false, false, true},
        {"kahan-cancellation", ACLBLAS_LOWER, 513, 512, 513, 1, 1, {1.0f, 0.0f}, {0.0f, 0.0f}, false, true},
        {"kahan-nonfinite-fallback",
         ACLBLAS_LOWER,
         513,
         512,
         513,
         1,
         1,
         {1.0f, 0.0f},
         {0.0f, 0.0f},
         false,
         false,
         false,
         false,
         true},
        {"subnormal-underflow", ACLBLAS_UPPER, 17, 8, 10, -1, 1, {1.0f, 0.0f}, {0.0f, 0.0f}, false, false, false, true},
        {"finite-overflow-to-inf",
         ACLBLAS_LOWER,
         1,
         0,
         1,
         1,
         1,
         {1.0f, 0.0f},
         {0.0f, 0.0f},
         false,
         false,
         false,
         false,
         true},
    };
    for (const auto& testCase : cases) {
        RunGeneratedCase(handle_, stream_, testCase);
    }
}

TEST_F(CsbmvArch22Test, BetaZeroSkipsNaNY)
{
    constexpr int n = 3;
    constexpr int k = 1;
    constexpr int lda = 2;
    const aclblasComplex alpha{1.0f, -0.5f};
    const aclblasComplex beta{0.0f, 0.0f};
    const float nan = std::numeric_limits<float>::quiet_NaN();
    std::vector<aclblasComplex> hostA{{1.0f, 2.0f},   {0.5f, -1.0f}, {2.0f, 0.25f},
                                      {-0.75f, 1.5f}, {3.0f, -2.0f}, {nan, nan}};
    std::vector<aclblasComplex> hostX{{1.0f, -1.0f}, {2.0f, 0.5f}, {-0.5f, 3.0f}};
    std::vector<aclblasComplex> hostY(n, {nan, nan});
    const auto expected = CsbmvReference(ACLBLAS_LOWER, n, k, lda, 1, 1, alpha, hostA, hostX, beta, hostY);
    RunDeviceCsbmv(handle_, stream_, ACLBLAS_LOWER, n, k, lda, 1, 1, &alpha, &beta, hostA, hostX, hostY);
    std::vector<aclblasComplex> actualLogical(hostY.begin(), hostY.end());
    std::vector<aclblasComplex> expectedLogical(expected.begin(), expected.end());
    ExpectMereMare(actualLogical, expectedLogical, "beta_zero_nan_y");
    for (const auto& value : actualLogical) {
        EXPECT_FALSE(std::isnan(value.real));
        EXPECT_FALSE(std::isnan(value.imag));
    }
}

TEST_F(CsbmvArch22Test, InfinityArithmeticMatchesReference)
{
    constexpr int n = 1;
    constexpr int k = 0;
    constexpr int lda = 1;
    const aclblasComplex alpha{1.0f, 0.0f};
    const aclblasComplex beta{0.0f, 0.0f};
    const float inf = std::numeric_limits<float>::infinity();
    const float nan = std::numeric_limits<float>::quiet_NaN();
    std::vector<aclblasComplex> hostA{{inf, 0.0f}};
    std::vector<aclblasComplex> hostX{{1.0f, 0.0f}};
    std::vector<aclblasComplex> hostY{{nan, nan}};
    const auto expected = CsbmvReference(ACLBLAS_LOWER, n, k, lda, 1, 1, alpha, hostA, hostX, beta, hostY);
    RunDeviceCsbmv(handle_, stream_, ACLBLAS_LOWER, n, k, lda, 1, 1, &alpha, &beta, hostA, hostX, hostY);
    EXPECT_EQ(std::isnan(hostY[0].real), std::isnan(expected[0].real));
    EXPECT_EQ(std::isnan(hostY[0].imag), std::isnan(expected[0].imag));
}

TEST_F(CsbmvArch22Test, AlphaZeroBetaOneIsNoOp)
{
    constexpr int n = 3;
    constexpr int k = 1;
    constexpr int lda = 2;
    const aclblasComplex alpha{0.0f, 0.0f};
    const aclblasComplex beta{1.0f, 0.0f};
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const std::vector<aclblasComplex> hostA(lda * n, {nan, nan});
    const std::vector<aclblasComplex> hostX(n, {nan, nan});
    const std::vector<aclblasComplex> originalY{{1.0f, -2.0f}, {-3.0f, 4.0f}, {5.0f, -6.0f}};
    std::vector<aclblasComplex> hostY = originalY;
    RunDeviceCsbmv(handle_, stream_, ACLBLAS_LOWER, n, k, lda, 1, 1, &alpha, &beta, hostA, hostX, hostY);
    for (int i = 0; i < n; ++i) {
        EXPECT_FLOAT_EQ(hostY[static_cast<size_t>(i)].real, originalY[static_cast<size_t>(i)].real);
        EXPECT_FLOAT_EQ(hostY[static_cast<size_t>(i)].imag, originalY[static_cast<size_t>(i)].imag);
    }
}

TEST_F(CsbmvArch22Test, RepeatedHandleStreamCallsAndCancellation)
{
    const CsbmvCase cancellation{"cancellation", ACLBLAS_LOWER,    17,    8,   10, 1, 1,
                                 {0.75f, -0.5f}, {-0.25f, 0.125f}, false, true};
    const CsbmvCase repeated{"repeated", ACLBLAS_UPPER, 13, 3, 5, -2, 3, {-0.5f, 0.25f}, {0.75f, -0.125f}};

    // Two calls on one handle/stream exercise scalar lifetime and queue reuse.
    RunGeneratedCase(handle_, stream_, cancellation);
    RunGeneratedCase(handle_, stream_, repeated);

    // A newly bound stream must observe the same host/device ABI and complete
    // before it is destroyed; restore the fixture stream afterward.
    aclrtStream secondStream = nullptr;
    ASSERT_EQ(aclrtCreateStream(&secondStream), ACL_SUCCESS);
    ASSERT_EQ(aclblasSetStream(handle_, secondStream), ACLBLAS_STATUS_SUCCESS);
    RunGeneratedCase(handle_, secondStream, repeated);
    ASSERT_EQ(aclrtSynchronizeStream(secondStream), ACL_SUCCESS);
    ASSERT_EQ(aclblasSetStream(handle_, stream_), ACLBLAS_STATUS_SUCCESS);
    ASSERT_EQ(aclrtDestroyStream(secondStream), ACL_SUCCESS);
}

namespace csbmv_csv_test {

std::vector<aclblasComplex> MakeComplexStrided(int count, int inc, const BlasFillMode& fill, uint32_t seed)
{
    if (fill.method == BlasFillMode::M_NULLPTR || inc == 0 || inc == INT_MIN) {
        return {};
    }
    const std::vector<float> real = makeBlasStrided(count, inc, fill, seed);
    const std::vector<float> imag = makeBlasStrided(count, inc, fill, seed + 1000U);
    const size_t size = std::max(real.size(), imag.size());
    std::vector<aclblasComplex> result(size, {0.0f, 0.0f});
    for (size_t i = 0; i < size; ++i) {
        result[i] = {i < real.size() ? real[i] : 0.0f, i < imag.size() ? imag[i] : 0.0f};
    }
    return result;
}

CsbmvHostData CsbmvBuildHostData(const CsbmvParam& p)
{
    CsbmvHostData data;
    data.alpha = {p.alphaFill.val1, p.alphaFill.val2};
    data.beta = {p.betaFill.val1, p.betaFill.val2};

    const int safeN = std::max(0, p.n);
    const int safeLda = std::max(1, p.lda);
    data.a = makeBlasComplexMatrix(safeN, safeN, safeLda, p.aFill, p.randomSeed);
    data.x = MakeComplexStrided(safeN, p.incx, p.xFill, p.randomSeed + 1U);
    data.y = MakeComplexStrided(safeN, p.incy, p.yFill, p.randomSeed + 2U);
    // Keep valid zero-size calls fully populated so the host API can validate
    // non-null pointers before taking its quick return.
    if (p.n == 0) {
        if (p.aFill.method != BlasFillMode::M_NULLPTR) {
            data.a.resize(1U, {0.0f, 0.0f});
        }
        if (p.xFill.method != BlasFillMode::M_NULLPTR) {
            data.x.resize(1U, {0.0f, 0.0f});
        }
        if (p.yFill.method != BlasFillMode::M_NULLPTR) {
            data.y.resize(1U, {0.0f, 0.0f});
        }
    }
    return data;
}

CsbmvPointers CsbmvBuildPointers(const CsbmvParam& p, CsbmvHostData& data)
{
    return {
        p.alphaFill.method == BlasFillMode::M_NULLPTR ? nullptr : &data.alpha, data.a.empty() ? nullptr : data.a.data(),
        data.x.empty() ? nullptr : data.x.data(), p.betaFill.method == BlasFillMode::M_NULLPTR ? nullptr : &data.beta,
        data.y.empty() ? nullptr : data.y.data()};
}

std::vector<aclblasComplex> CsbmvReference(const CsbmvParam& p, const CsbmvHostData& data)
{
    const std::string goldenFile = csbmv_golden_cache::goldenDirectory(std::string(__FILE__)) + p.caseName + ".golden";
    const uint64_t paramHash = csbmv_golden_cache::computeParamHash(p);
    std::vector<aclblasComplex> golden;
    if (csbmv_golden_cache::loadGolden(goldenFile, golden, paramHash) && golden.size() == data.y.size()) {
        return golden;
    }

    golden =
        csbmv_native::Reference(p.uplo, p.n, p.k, p.lda, p.incx, p.incy, data.alpha, data.a, data.x, data.beta, data.y);
    csbmv_golden_cache::saveGolden(goldenFile, golden, paramHash);
    return golden;
}

void CsbmvVerify(const CsbmvParam& p, const CsbmvHostData& data, const std::vector<aclblasComplex>& golden)
{
    if (p.n <= 0) {
        return;
    }
    std::vector<aclblasComplex> actualLogical(static_cast<size_t>(p.n));
    std::vector<aclblasComplex> goldenLogical(static_cast<size_t>(p.n));
    const int64_t absIncy = p.incy < 0 ? -static_cast<int64_t>(p.incy) : p.incy;
    for (int i = 0; i < p.n; ++i) {
        const size_t offset = p.incy > 0 ? static_cast<size_t>(static_cast<int64_t>(i) * p.incy) :
                                           static_cast<size_t>(static_cast<int64_t>(p.n - 1 - i) * absIncy);
        ASSERT_LT(offset, data.y.size());
        ASSERT_LT(offset, golden.size());
        actualLogical[static_cast<size_t>(i)] = data.y[offset];
        goldenLogical[static_cast<size_t>(i)] = golden[offset];
    }

    // This is the repository's established COMPLEX64 precision contract used
    // by the earlier CSBMV validation: component-wise FP32 MERE/MARE.
    EXPECT_TRUE(Verifier::verifyMereMareComplexFloat(
        actualLogical.data(), goldenLogical.data(), actualLogical.size(), 1.0 / 8192.0, 10.0, 1.0 / 16384.0,
        p.caseName));
}

} // namespace csbmv_csv_test

class CsbmvCsvArch22Test : public BlasTest<CsbmvParam> {};

INSTANTIATE_TEST_SUITE_P(
    Csbmv, CsbmvCsvArch22Test, ::testing::ValuesIn(GetCasesFromCsv<CsbmvParam>(ReplaceFileExtension2Csv(__FILE__))),
    PrintCaseInfoString<CsbmvParam>);

TEST_P(CsbmvCsvArch22Test, CsvDriven)
{
    const CsbmvParam& p = GetParam();
    CsbmvHostData data = csbmv_csv_test::CsbmvBuildHostData(p);
    const CsbmvPointers pointers = csbmv_csv_test::CsbmvBuildPointers(p, data);
    std::vector<aclblasComplex> golden;
    if (p.expectResult == ACLBLAS_STATUS_SUCCESS && p.n > 0) {
        golden = csbmv_csv_test::CsbmvReference(p, data);
    }

    const aclblasStatus_t status = csbmv_native::CsbmvNpu(
        CsbmvCsvArch22Test::handle_, p.uplo, p.n, p.k, pointers.alpha, pointers.a, p.lda, pointers.x, p.incx,
        pointers.beta, pointers.y, p.incy);
    ASSERT_EQ(status, p.expectResult) << p.caseName << ": " << p.description;
    if (status != ACLBLAS_STATUS_SUCCESS || p.n <= 0) {
        return;
    }

    csbmv_csv_test::CsbmvVerify(p, data, golden);
}
