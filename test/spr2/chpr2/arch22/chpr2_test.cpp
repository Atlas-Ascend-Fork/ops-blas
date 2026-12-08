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
#include <cstdint>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
#include <cblas.h>
#include "blas_test.h"
#include "csv_loader.h"
#include "verify.h"
#include "../chpr2_param.h"
#include "chpr2_npu_wrapper.h"
#include "chpr2_cublas_reference.h"
#include "../chpr2_golden.h"

namespace {

size_t Chpr2VectorSize(int n, int inc)
{
    if (n <= 0 || inc == 0 || inc == INT_MIN) {
        return 1U;
    }
    return 1U + static_cast<size_t>(n - 1) * static_cast<size_t>(std::abs(static_cast<int64_t>(inc)));
}

std::vector<Complex> Chpr2Fill(size_t size, const std::string& pattern, uint32_t seed)
{
    std::vector<Complex> out(size);
    if (pattern == "RANDOM_NORM_5_5" || pattern == "RANDOM_DIAG_IMAG" || pattern == "NULLPTR") {
        const auto values = makeBlasArray(static_cast<int64_t>(size * 2U), "RANDOM_NORM_5_5", seed);
        for (size_t i = 0; i < size; ++i) {
            out[i] = {values[2U * i], values[2U * i + 1U]};
        }
    } else if (pattern == "RANDOM_GAUSS_0_1") {
        std::mt19937 rng(seed);
        std::normal_distribution<float> normal(0.0f, 1.0f);
        for (auto& value : out) {
            value = {normal(rng), normal(rng)};
        }
    } else if (pattern == "RANDOM_ALTER") {
        for (size_t i = 0; i < size; ++i) {
            out[i] = {(i % 2U != 0U) ? -1.0f : 1.0f, (i % 2U != 0U) ? 1.0f : -1.0f};
        }
    } else if (pattern == "RANDOM_EXTREME") {
        for (size_t i = 0; i < size; ++i) {
            out[i] = {(i % 2U != 0U) ? 1e10f : -1e10f, (i % 2U != 0U) ? 1e-10f : -1e-10f};
        }
    } else {
        auto values = makeBlasArray(static_cast<int64_t>(size * 2U), pattern, seed);
        for (size_t i = 0; i < size; ++i) {
            out[i] = {values[2U * i], values[2U * i + 1U]};
        }
    }
    return out;
}

size_t Chpr2Diagonal(int j, int n, aclblasFillMode_t uplo)
{
    return (uplo == ACLBLAS_UPPER) ? (static_cast<size_t>(j) * (static_cast<size_t>(j) + 1U) / 2U + j) :
                                     (static_cast<size_t>(j) * (2ULL * n - j + 1ULL) / 2ULL);
}

bool Chpr2VerifyComponent(
    const std::vector<Complex>& actual, const std::vector<Complex>& golden, bool imaginary, const Case& p)
{
    auto visit = [&](auto consume) {
        for (size_t i = 0; i < actual.size(); ++i) {
            const float a = imaginary ? actual[i].imag : actual[i].real;
            const float g = imaginary ? golden[i].imag : golden[i].real;
            if ((std::isnan(a) && std::isnan(g)) || (std::isinf(a) && std::isinf(g) && a == g)) {
                continue;
            }
            consume(a, g);
        }
    };
    size_t compared = 0;
    visit([&](float, float) { ++compared; });
    VerifyConfig mixed;
    mixed.mode = PrecisionMode::MIXED_TOLERANCE;
    mixed.mixedAtol = 1.0 / 8192.0;
    mixed.mixedRtol = 1.0 / 8192.0;
    mixed.mixedRequiredMatchedRatio = 0.99;
    mixed.mixedMaxAbsErrorLimit = 1e-2;
    return Verifier::verifyEach(visit, compared, mixed, p.name + (imaginary ? "_imag" : "_real"));
}

} // namespace

class Chpr2Test : public BlasTest<Case> {};

TEST_F(Chpr2Test, NullHandlePrecedesAll)
{
    EXPECT_EQ(
        aclblasChpr2(nullptr, static_cast<aclblasFillMode_t>(999), 0, nullptr, nullptr, INT_MIN, nullptr, 0, nullptr),
        ACLBLAS_STATUS_HANDLE_IS_NULLPTR);
}

TEST_F(Chpr2Test, RejectsOverflowBeforeDeviceScalar)
{
    chpr2_arch22_test::Chpr2NpuWrapper scalar({{0.0f, 0.0f}});
    auto* ptr = scalar.Data();
    EXPECT_EQ(
        aclblasChpr2(handle_, ACLBLAS_UPPER, INT_MAX, ptr, ptr, INT_MAX, ptr, 1, ptr), ACLBLAS_STATUS_INVALID_VALUE);
}

TEST_F(Chpr2Test, MixedInfinityMatchesCublas)
{
    using chpr2_arch22_test::Chpr2NpuWrapper;
    const float inf = std::numeric_limits<float>::infinity();
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const Complex alpha{1.0f, 0.0f};
    for (auto uplo : {ACLBLAS_UPPER, ACLBLAS_LOWER}) {
        // Principal submatrices from the recorded cuBLAS outputs: MST_31 rows 1,11 and MST_32 rows 7,10.
        const bool upper = uplo == ACLBLAS_UPPER;
        std::vector<Complex> x = upper ?
                                     std::vector<Complex>{{-0.127599299f, 2.13559079f}, {3.14224601f, -inf}} :
                                     std::vector<Complex>{{1.82934809f, 0.541633189f}, {-0.15186727f, -4.98324823f}};
        const std::vector<Complex> y = upper ?
                                           std::vector<Complex>{{-3.11953473f, -3.35139275f}, {-inf, -3.29172778f}} :
                                           std::vector<Complex>{{-4.31722355f, 1.68734407f}, {-inf, -inf}};
        const Complex golden[] = {
            {upper ? -13.5183058f : -13.9675665f, 0.0f}, {upper ? inf : nan, upper ? -inf : nan}, {nan, 0.0f}};
        for (int incx : {1, -1}) {
            SCOPED_TRACE(::testing::Message() << "uplo=" << uplo << ", incx=" << incx);
            if (incx < 0) {
                std::reverse(x.begin(), x.end());
            }
            Chpr2NpuWrapper dx(x);
            Chpr2NpuWrapper dy(y);
            Chpr2NpuWrapper dap(std::vector<Complex>(3, {0.0f, 0.0f}));
            ASSERT_EQ(
                aclblasChpr2(handle_, uplo, 2, &alpha, dx.Data(), incx, dy.Data(), 1, dap.Data()),
                ACLBLAS_STATUS_SUCCESS);
            ASSERT_EQ(aclrtSynchronizeStream(stream_), ACL_SUCCESS);
            const auto actual = dap.Read();
            for (size_t k = 0; k < actual.size(); ++k) {
                EXPECT_TRUE(chpr2_arch22_test::MatchesCublas(actual[k].real, golden[k].real)) << k;
                EXPECT_TRUE(chpr2_arch22_test::MatchesCublas(actual[k].imag, golden[k].imag)) << k;
            }
        }
    }
}

TEST_F(Chpr2Test, DeviceScalarFollowsStreamWrites)
{
    using chpr2_arch22_test::Chpr2NpuWrapper;
    const Complex alpha{0.5f, -1.0f};
    Chpr2NpuWrapper nextAlpha({alpha});
    for (int n : {5, 513, 1200}) {
        for (auto uplo : {ACLBLAS_UPPER, ACLBLAS_LOWER}) {
            SCOPED_TRACE(::testing::Message() << "n=" << n << ", uplo=" << uplo);
            const size_t packed = static_cast<size_t>(n) * (n + 1) / 2;
            std::vector<Complex> x(n, {1.0f, 2.0f});
            std::vector<Complex> y(n, {-3.0f, 0.5f});
            x[0].imag = -1.0f;
            std::vector<Complex> ap(packed, {0.5f, 7.0f});
            Chpr2NpuWrapper dx(x);
            Chpr2NpuWrapper dy(y);
            Chpr2NpuWrapper noop(ap);
            Chpr2NpuWrapper updated(ap);
            Chpr2NpuWrapper scalar({{0.0f, 0.0f}});
            ASSERT_EQ(
                aclblasChpr2(handle_, uplo, n, scalar.Data(), dx.Data(), 1, dy.Data(), 1, noop.Data()),
                ACLBLAS_STATUS_SUCCESS);
            ASSERT_EQ(
                aclrtMemcpyAsync(
                    scalar.Data(), sizeof(Complex), nextAlpha.Data(), sizeof(Complex), ACL_MEMCPY_DEVICE_TO_DEVICE,
                    stream_),
                ACL_SUCCESS);
            ASSERT_EQ(
                aclblasChpr2(handle_, uplo, n, scalar.Data(), dx.Data(), 1, dy.Data(), 1, updated.Data()),
                ACLBLAS_STATUS_SUCCESS);
            ASSERT_EQ(aclrtSynchronizeStream(stream_), ACL_SUCCESS);
            (void)noop.Read(true);
            Chpr2Golden(uplo, n, alpha, x, 1, y, 1, ap);
            const auto actual = updated.Read();
            for (size_t i = 0; i < packed; ++i) {
                ASSERT_EQ(actual[i].real, ap[i].real) << i;
                ASSERT_EQ(actual[i].imag, ap[i].imag) << i;
            }
        }
    }
}

INSTANTIATE_TEST_SUITE_P(
    Chpr2, Chpr2Test, ::testing::ValuesIn(GetCasesFromCsv<Case>(ReplaceFileExtension2Csv(__FILE__))),
    [](const ::testing::TestParamInfo<Case>& info) { return info.param.name; });

TEST_P(Chpr2Test, CsvDriven)
{
    const auto& p = GetParam();
    const size_t xSize = Chpr2VectorSize(p.n, p.incx);
    const size_t ySize = Chpr2VectorSize(p.n, p.incy);
    const size_t apSize = (p.n > 0) ? (static_cast<size_t>(p.n) * (static_cast<size_t>(p.n) + 1U) / 2U) : 1U;
    const bool special = p.name.compare(0, 6, "TC_SP_") == 0;
    const auto* gpu = chpr2_arch22_test::FindCublasReference(p.name);
    ASSERT_EQ(special, gpu != nullptr) << p.name;
    const auto fill = special ? chpr2_arch22_test::CublasInput : Chpr2Fill;
    std::vector<Complex> x = fill(xSize, p.xFill, p.seed);
    std::vector<Complex> y = fill(ySize, p.yFill, p.seed + 1U);
    std::vector<Complex> ap = fill(apSize, p.apFill, p.seed + 2U);
    for (int j = 0; j < p.n; ++j) {
        ap[Chpr2Diagonal(j, p.n, p.uplo)].imag =
            special ? 0.0f : ((j % 2 == 0) ? std::numeric_limits<float>::quiet_NaN() : 12.5f);
    }

    chpr2_arch22_test::Chpr2NpuWrapper dx(x);
    chpr2_arch22_test::Chpr2NpuWrapper dy(y);
    chpr2_arch22_test::Chpr2NpuWrapper dap(ap);
    const Complex* alphaPtr = p.alphaNull ? nullptr : &p.alpha;
    Complex* xPtr = (p.xFill == "NULLPTR") ? nullptr : dx.Data();
    Complex* yPtr = (p.yFill == "NULLPTR") ? nullptr : dy.Data();
    Complex* apPtr = (p.apFill == "NULLPTR") ? nullptr : dap.Data();

    const aclblasStatus_t st =
        aclblasChpr2(Chpr2Test::handle_, p.uplo, p.n, alphaPtr, xPtr, p.incx, yPtr, p.incy, apPtr);
    EXPECT_EQ(static_cast<int>(st), static_cast<int>(p.expected)) << p.name;
    if (st != ACLBLAS_STATUS_SUCCESS) {
        return;
    }
    ASSERT_EQ(aclrtSynchronizeStream(Chpr2Test::stream_), ACL_SUCCESS);
    (void)dx.Read(true);
    (void)dy.Read(true);
    const bool noop = (p.n == 0) || (p.alpha.real == 0.0f && p.alpha.imag == 0.0f);
    const std::vector<Complex> actual = dap.Read(noop);
    if (noop) {
        return;
    }
    if (gpu != nullptr) {
        chpr2_arch22_test::CheckCublas(actual, p, *gpu);
        return;
    }
    std::vector<Complex> golden = ap;
    Chpr2Golden(p.uplo, p.n, p.alpha, x, p.incx, y, p.incy, golden);
    EXPECT_TRUE(Chpr2VerifyComponent(actual, golden, false, p)) << p.name;
    EXPECT_TRUE(Chpr2VerifyComponent(actual, golden, true, p)) << p.name;
    for (int j = 0; j < p.n; ++j) {
        EXPECT_FLOAT_EQ(actual[Chpr2Diagonal(j, p.n, p.uplo)].imag, 0.0f) << p.name;
    }
}
