/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "blas_test.h"
#include <cblas.h>
#include "../chpmv_param.h"
#include "../chpmv_test_utils.h"
#include "chpmv_npu_wrapper.h"

using namespace chpmv_test;
using chpmv_arch22_test::ChpmvNpuWrapper;
using chpmv_arch22_test::RunChpmvNpu;
class ChpmvTest : public BlasTest<Param> {};

INSTANTIATE_TEST_SUITE_P(
    Chpmv, ChpmvTest, ::testing::ValuesIn(GetCasesFromCsv<Param>(ReplaceFileExtension2Csv(__FILE__))),
    PrintCaseInfoString<Param>);

TEST_P(ChpmvTest, CsvDriven)
{
    const auto& p = GetParam();
    auto ap = Generate(PackedCount(p.n), p.apFill, p.randomSeed);
    auto x = Generate(Count(p.n, p.incx), p.xFill, p.randomSeed + 1);
    auto initial = Generate(Count(p.n, p.incy), p.yFill, p.randomSeed + 2);
    if (!ap.empty() && (p.uplo == ACLBLAS_UPPER || p.uplo == ACLBLAS_LOWER))
        for (int i = 0; i < p.n; ++i)
            ap[Diagonal(i, p.n, p.uplo)].imag = p.poisonDiagonal ?
                                                    (i % 2 ? NAN : INFINITY) :
                                                    (p.apFill == "RANDOM_DIAG_IMAG" ? float(i % 7 + 1) : 0.0f);
    ChpmvNpuWrapper da(ap, p.prefix);
    ChpmvNpuWrapper dx(x, p.prefix);
    ChpmvNpuWrapper dy(initial, p.prefix);
    aclblasStatus_t status = ACLBLAS_STATUS_INTERNAL_ERROR;
    ASSERT_NO_FATAL_FAILURE(RunChpmvNpu(p, handle_, stream_, da, dx, dy, status));
    ASSERT_EQ(status, p.expectResult);
    ASSERT_TRUE(da.GuardsIntact() && dx.GuardsIntact() && dy.GuardsIntact());
    ASSERT_TRUE(da.Equals(ap) && dx.Equals(x));
    if (status != ACLBLAS_STATUS_SUCCESS || p.n == 0) {
        EXPECT_TRUE(dy.Equals(initial));
        return;
    }
    auto actual = initial;
    auto golden = initial;
    dy.Read(actual);
    cblas_chpmv(
        CblasColMajor, static_cast<CBLAS_UPLO>(p.uplo), p.n, &p.alpha, ap.data(), x.data(), p.incx, &p.beta,
        golden.data(), p.incy);
    EXPECT_TRUE(VerifyComponent(actual, golden, p.n, p.incy, false, p.caseName + "_real").passed);
    EXPECT_TRUE(VerifyComponent(actual, golden, p.n, p.incy, true, p.caseName + "_imag").passed);
    const uint64_t stride = p.incy < 0 ? -int64_t(p.incy) : p.incy;
    for (size_t i = 0; i < actual.size(); ++i)
        if (i % stride != 0)
            EXPECT_EQ(std::memcmp(&actual[i], &initial[i], sizeof(Complex)), 0);
}

TEST_F(ChpmvTest, PackedBoundaryAndNegativeStride)
{
    const Complex alpha{0.7f, -0.4f};
    const Complex beta{-0.2f, 0.3f};
    for (int n : {1, 17, 31, 32, 33, 101, 128, 129, 257}) {
        for (auto uplo : {ACLBLAS_UPPER, ACLBLAS_LOWER}) {
            auto ap = Generate(PackedCount(n), "RANDOM_NORM_5_5", n);
            auto x = Generate(Count(n, -2), "RANDOM_NORM_5_5", n + 1);
            auto y = Generate(Count(n, -1), "RANDOM_NORM_5_5", n + 2);
            for (int i = 0; i < n; ++i)
                ap[Diagonal(i, n, uplo)].imag = i % 2 ? NAN : INFINITY;
            ChpmvNpuWrapper da(ap, 17);
            ChpmvNpuWrapper dx(x, 17);
            ChpmvNpuWrapper dy(y, 17);
            ASSERT_EQ(
                aclblasChpmv(handle_, uplo, n, &alpha, da.ptr, dx.ptr, -2, &beta, dy.ptr, -1), ACLBLAS_STATUS_SUCCESS);
            ASSERT_EQ(aclrtSynchronizeStream(stream_), ACL_SUCCESS);
            auto actual = y;
            dy.Read(actual);
            cblas_chpmv(
                CblasColMajor, static_cast<CBLAS_UPLO>(uplo), n, &alpha, ap.data(), x.data(), -2, &beta, y.data(), -1);
            EXPECT_TRUE(VerifyComponent(actual, y, n, -1, false).passed);
            EXPECT_TRUE(VerifyComponent(actual, y, n, -1, true).passed);
            EXPECT_TRUE(da.GuardsIntact() && dx.GuardsIntact() && dy.GuardsIntact());
            EXPECT_TRUE(da.Equals(ap) && dx.Equals(x));
        }
    }
}

TEST_F(ChpmvTest, ValidationOrder)
{
    const auto invalid = static_cast<aclblasFillMode_t>(999);
    EXPECT_EQ(
        aclblasChpmv(nullptr, invalid, -1, nullptr, nullptr, nullptr, 0, nullptr, nullptr, 0),
        ACLBLAS_STATUS_HANDLE_IS_NULLPTR);
    EXPECT_EQ(
        aclblasChpmv(handle_, invalid, -1, nullptr, nullptr, nullptr, 0, nullptr, nullptr, 0),
        ACLBLAS_STATUS_INVALID_VALUE);
    EXPECT_EQ(
        aclblasChpmv(handle_, invalid, 0, nullptr, nullptr, nullptr, 0, nullptr, nullptr, 0),
        ACLBLAS_STATUS_INVALID_ENUM);
    EXPECT_EQ(
        aclblasChpmv(handle_, invalid, 1, nullptr, nullptr, nullptr, 0, nullptr, nullptr, 0),
        ACLBLAS_STATUS_INVALID_ENUM);
}

TEST_F(ChpmvTest, OverflowIsRejected)
{
    const Complex alpha{1, 0};
    const Complex beta{0, 0};
    const std::vector<Complex> initial{{2, -3}};
    ChpmvNpuWrapper da(initial, 16);
    ChpmvNpuWrapper dx(initial, 16);
    ChpmvNpuWrapper dy(initial, 16);
    EXPECT_EQ(
        aclblasChpmv(handle_, ACLBLAS_UPPER, INT_MAX, &alpha, da.ptr, dx.ptr, INT_MAX, &beta, dy.ptr, 1),
        ACLBLAS_STATUS_INVALID_VALUE);
    ASSERT_EQ(aclrtSynchronizeStream(stream_), ACL_SUCCESS);
    EXPECT_TRUE(da.Equals(initial) && dx.Equals(initial) && dy.Equals(initial));
    EXPECT_TRUE(da.GuardsIntact() && dx.GuardsIntact() && dy.GuardsIntact());
}

TEST_F(ChpmvTest, DeviceScalarsFollowStream)
{
    for (int n : {4, 24, 31, 32, 33, 48, 129, 2561}) {
        for (int mode : {1, 2, 3}) {
            const auto uplo = mode == 2 ? ACLBLAS_LOWER : ACLBLAS_UPPER;
            const int inc = mode == 2 ? -2 : 1;
            auto ap = Generate(PackedCount(n), "RANDOM_GAUSS_0_1", n);
            auto x = Generate(Count(n, inc), "RANDOM_GAUSS_0_1", n + 1);
            auto y = Generate(Count(n, inc), "RANDOM_GAUSS_0_1", n + 2);
            for (int row = 0; row < n; ++row)
                ap[Diagonal(row, n, uplo)].imag = 3.0f;
            ChpmvNpuWrapper da(ap, 16);
            ChpmvNpuWrapper dx(x, 16);
            ChpmvNpuWrapper dy(y, 16);
            const std::array<Complex, 2> scalarCases[] = {
                {{{0.7f, -0.4f}, {-0.2f, 0.3f}}}, {{{0, 0}, {1, 0}}}, {{{0, 0}, {0.5f, -0.25f}}}, {{{1, 0}, {0, 0}}}};
            for (const auto& scalars : scalarCases) {
                SCOPED_TRACE(::testing::Message() << "n=" << n << " scalar_mode=" << mode);
                ChpmvNpuWrapper sourceAlpha({scalars[0]}, 16);
                ChpmvNpuWrapper sourceBeta({scalars[1]}, 16);
                ChpmvNpuWrapper deviceAlpha({{0, 0}}, 16);
                ChpmvNpuWrapper deviceBeta({{0, 0}}, 16);
                dy.Write(y);
                ASSERT_EQ(
                    aclrtMemcpyAsync(
                        deviceAlpha.ptr, sizeof(Complex), sourceAlpha.ptr, sizeof(Complex), ACL_MEMCPY_DEVICE_TO_DEVICE,
                        stream_),
                    ACL_SUCCESS);
                ASSERT_EQ(
                    aclrtMemcpyAsync(
                        deviceBeta.ptr, sizeof(Complex), sourceBeta.ptr, sizeof(Complex), ACL_MEMCPY_DEVICE_TO_DEVICE,
                        stream_),
                    ACL_SUCCESS);
                const auto* alpha = mode & 1 ? deviceAlpha.ptr : &scalars[0];
                const auto* beta = mode & 2 ? deviceBeta.ptr : &scalars[1];
                ASSERT_EQ(
                    aclblasChpmv(handle_, uplo, n, alpha, da.ptr, dx.ptr, inc, beta, dy.ptr, inc),
                    ACLBLAS_STATUS_SUCCESS);
                ASSERT_EQ(aclrtSynchronizeStream(stream_), ACL_SUCCESS);
                auto actual = y;
                auto golden = y;
                dy.Read(actual);
                cblas_chpmv(
                    CblasColMajor, static_cast<CBLAS_UPLO>(uplo), n, &scalars[0], ap.data(), x.data(), inc, &scalars[1],
                    golden.data(), inc);
                EXPECT_TRUE(VerifyComponent(actual, golden, n, inc, false).passed);
                EXPECT_TRUE(VerifyComponent(actual, golden, n, inc, true).passed);
            }
        }
    }
}

TEST_F(ChpmvTest, ZeroAlphaAndBetaIgnoreUnusedValues)
{
    for (int n : {1, 24, 65, 2561}) {
        const std::vector<Complex> poisonMatrix(PackedCount(n), {NAN, INFINITY});
        const std::vector<Complex> poisonVector(n, {INFINITY, NAN});
        const std::vector<Complex> initial(n, {2, -3});
        const Complex zero{0, 0};
        const Complex one{1, 0};
        const Complex scale{2, 0};
        ChpmvNpuWrapper da(poisonMatrix, 16);
        ChpmvNpuWrapper dx(poisonVector, 16);
        ChpmvNpuWrapper dy(initial, 16);
        ASSERT_EQ(
            aclblasChpmv(handle_, ACLBLAS_LOWER, n, &zero, da.ptr, dx.ptr, 1, &scale, dy.ptr, 1),
            ACLBLAS_STATUS_SUCCESS);
        ASSERT_EQ(aclrtSynchronizeStream(stream_), ACL_SUCCESS);
        EXPECT_TRUE(dy.Equals(std::vector<Complex>(n, {4, -6})));
        // All stored imaginary entries must be zero except the ignored diagonal.
        auto matrix = std::vector<Complex>(PackedCount(n), {0, 0});
        for (int i = 0; i < n; ++i)
            matrix[Diagonal(i, n, ACLBLAS_LOWER)] = {2, NAN};
        da.Write(matrix);
        dx.Write(initial);
        dy.Write(poisonVector);
        ASSERT_EQ(
            aclblasChpmv(handle_, ACLBLAS_LOWER, n, &one, da.ptr, dx.ptr, 1, &zero, dy.ptr, 1), ACLBLAS_STATUS_SUCCESS);
        ASSERT_EQ(aclrtSynchronizeStream(stream_), ACL_SUCCESS);
        EXPECT_TRUE(dy.Equals(std::vector<Complex>(n, {4, -6})));
        EXPECT_TRUE(da.Equals(matrix) && dx.Equals(initial));
        EXPECT_TRUE(da.GuardsIntact() && dx.GuardsIntact() && dy.GuardsIntact());
    }
}

TEST_F(ChpmvTest, StridedOutputAcrossMultipleRowTiles)
{
    constexpr int n = 4096;
    const Complex alpha{0.7f, -0.4f};
    const Complex beta{-0.2f, 0.3f};
    for (int incx : {1, -2, 9}) {
        for (auto uplo : {ACLBLAS_UPPER, ACLBLAS_LOWER}) {
            const int incy = uplo == ACLBLAS_UPPER ? 2 : -3;
            const uint32_t prefix = uplo == ACLBLAS_UPPER ? 18 : 19;
            auto ap = Generate(PackedCount(n), "RANDOM_NORM_5_5", n);
            auto x = Generate(Count(n, incx), "RANDOM_NORM_5_5", n + 1);
            auto y = Generate(Count(n, incy), "RANDOM_NORM_5_5", n + 2);
            for (int i = 0; i < n; ++i)
                ap[Diagonal(i, n, uplo)].imag = NAN;
            ChpmvNpuWrapper da(ap, prefix);
            ChpmvNpuWrapper dx(x, prefix);
            ChpmvNpuWrapper dy(y, prefix);
            ASSERT_EQ(
                aclblasChpmv(handle_, uplo, n, &alpha, da.ptr, dx.ptr, incx, &beta, dy.ptr, incy),
                ACLBLAS_STATUS_SUCCESS);
            ASSERT_EQ(aclrtSynchronizeStream(stream_), ACL_SUCCESS);
            auto actual = y;
            dy.Read(actual);
            cblas_chpmv(
                CblasColMajor, static_cast<CBLAS_UPLO>(uplo), n, &alpha, ap.data(), x.data(), incx, &beta, y.data(),
                incy);
            EXPECT_TRUE(VerifyComponent(actual, y, n, incy, false).passed);
            EXPECT_TRUE(VerifyComponent(actual, y, n, incy, true).passed);
            for (size_t i = 0; i < actual.size(); ++i)
                if (i % std::abs(incy) != 0)
                    EXPECT_EQ(std::memcmp(&actual[i], &y[i], sizeof(Complex)), 0);
            EXPECT_TRUE(da.GuardsIntact() && dx.GuardsIntact() && dy.GuardsIntact());
            EXPECT_TRUE(da.Equals(ap) && dx.Equals(x));
        }
    }
}

TEST_F(ChpmvTest, WindowRowsAcrossMultipleWaves)
{
    const Complex one{1, 0};
    for (int n : {5121, 10241}) {
        for (auto uplo : {ACLBLAS_UPPER, ACLBLAS_LOWER}) {
            SCOPED_TRACE(::testing::Message() << "n=" << n << " uplo=" << int(uplo));
            std::vector<Complex> ap(PackedCount(n), {0, 0});
            std::vector<Complex> x(n);
            std::vector<Complex> initial(n);
            std::vector<Complex> expected(n);
            for (int i = 0; i < n; ++i) {
                ap[Diagonal(i, n, uplo)] = {2, NAN};
                x[i] = {float(i % 17 - 8), float(i % 23 - 11)};
                initial[i] = {float(i % 11), float(i % 7)};
                expected[i] = {4 * x[i].real + initial[i].real, 4 * x[i].imag + initial[i].imag};
            }
            const uint32_t prefix = uplo == ACLBLAS_UPPER ? 17 : 19;
            ChpmvNpuWrapper da(ap, prefix);
            ChpmvNpuWrapper dx(x, prefix);
            ChpmvNpuWrapper dy(initial, prefix);
            // Two ordered updates expose skipped rows and stale state between calls.
            for (int repeat = 0; repeat < 2; ++repeat)
                ASSERT_EQ(
                    aclblasChpmv(handle_, uplo, n, &one, da.ptr, dx.ptr, 1, &one, dy.ptr, 1), ACLBLAS_STATUS_SUCCESS);
            ASSERT_EQ(aclrtSynchronizeStream(stream_), ACL_SUCCESS);
            EXPECT_TRUE(dy.Equals(expected));
            EXPECT_TRUE(da.Equals(ap) && dx.Equals(x));
            EXPECT_TRUE(da.GuardsIntact() && dx.GuardsIntact() && dy.GuardsIntact());
        }
    }
}

TEST_F(ChpmvTest, DiagonalProductsRoundBeforeCancellation)
{
    const Complex alpha{0.5f, 0};
    const Complex beta{0, 0};
    for (int n : {2, 3, 4}) {
        for (auto uplo : {ACLBLAS_UPPER, ACLBLAS_LOWER}) {
            for (int stride : {1, -2}) {
                SCOPED_TRACE(::testing::Message() << "n=" << n << " uplo=" << int(uplo) << " stride=" << stride);
                std::vector<Complex> ap(PackedCount(n), {0, 0});
                std::vector<Complex> x(Count(n, stride), {7, -11});
                std::vector<Complex> initial(Count(n, stride), {7, -11});
                for (int row = 0; row < n; ++row) {
                    ap[Diagonal(row, n, uplo)] = {2e19f, NAN};
                    const int logical = stride < 0 ? n - 1 - row : row;
                    x[logical * std::abs(stride)] = {row + 1 == n && n % 2 ? 0.0f : (row % 2 ? -1e19f : 1e19f), 0};
                    if (row % 2 == 0 && row + 1 < n) {
                        const size_t offDiagonal = uplo == ACLBLAS_UPPER ? size_t(row + 1) * (row + 2) / 2 + row :
                                                                           size_t(row) * (2 * n - row + 1) / 2 + 1;
                        ap[offDiagonal] = {2e19f, 0};
                    }
                }
                ChpmvNpuWrapper da(ap, 17);
                ChpmvNpuWrapper dx(x, 17);
                ChpmvNpuWrapper dy(initial, 17);
                ASSERT_EQ(
                    aclblasChpmv(handle_, uplo, n, &alpha, da.ptr, dx.ptr, stride, &beta, dy.ptr, stride),
                    ACLBLAS_STATUS_SUCCESS);
                ASSERT_EQ(aclrtSynchronizeStream(stream_), ACL_SUCCESS);
                auto actual = initial;
                dy.Read(actual);
                for (size_t i = 0; i < actual.size(); ++i) {
                    if (i % std::abs(stride) == 0) {
                        EXPECT_EQ(actual[i].real, 0.0f);
                        EXPECT_EQ(actual[i].imag, 0.0f);
                    } else {
                        EXPECT_EQ(std::memcmp(&actual[i], &initial[i], sizeof(Complex)), 0);
                    }
                }
                EXPECT_TRUE(da.Equals(ap) && dx.Equals(x));
                EXPECT_TRUE(da.GuardsIntact() && dx.GuardsIntact() && dy.GuardsIntact());
            }
        }
    }
}
