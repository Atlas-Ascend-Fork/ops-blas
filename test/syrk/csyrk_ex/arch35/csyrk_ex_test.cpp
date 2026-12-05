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
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
#include <cblas.h>
#include "blas_test.h"
#include "csv_loader.h"
#include "device.h"
#include "fill.h"

namespace {

struct Case : BlasTestParamBase {
    int n, k, lda, ldc;
    aclblasFillMode_t uplo;
    aclblasOperation_t trans;
    std::string af, cf, alphaRealText, alphaImagText, betaRealText, betaImagText;
    aclDataType at, ct;

    static aclDataType ParseDataType(const std::string& token)
    {
        if (token == "ACL_INT8") {
            return ACL_INT8;
        }
        if (token == "ACL_COMPLEX64") {
            return ACL_COMPLEX64;
        }
        if (token == "ACL_FLOAT") {
            return ACL_FLOAT;
        }
        throw std::invalid_argument(token);
    }

    explicit Case(const csv_map& r)
        : BlasTestParamBase(r),
          n(std::stoi(r.at("n"))),
          k(std::stoi(r.at("k"))),
          lda(std::stoi(r.at("lda"))),
          ldc(std::stoi(r.at("ldc"))),
          uplo(parseFillMode(r.at("uplo"))),
          trans(parseOpTrans(r.at("trans"))),
          af(r.at("a_fill")),
          cf(r.at("c_fill")),
          alphaRealText(r.at("alpha_real")),
          alphaImagText(r.at("alpha_imag")),
          betaRealText(r.at("beta_real")),
          betaImagText(r.at("beta_imag")),
          at(ParseDataType(r.at("Atype"))),
          ct(ParseDataType(r.at("Ctype")))
    {}
};

std::vector<aclblasComplex> MakeFloatMatrix(int ld, int cols, const std::string& token, uint32_t seed)
{
    if (token != "RANDOM_GAUSS_0_1" && token != "RANDOM_DIAG_IMAG") {
        return makeBlasComplexMatrix(ld, cols, ld, BlasFillMode(token), seed);
    }
    std::vector<aclblasComplex> values(static_cast<size_t>(ld) * cols);
    std::mt19937 engine(seed);
    std::normal_distribution<float> gaussian(0.0f, 1.0f);
    for (auto& z : values) {
        z = {gaussian(engine), gaussian(engine)};
    }
    return values;
}

struct Accuracy {
    uint64_t count = 0;
    uint64_t matched = 0;
    uint64_t outsideCap = 0;
    double maxError = 0.0;

    void Add(float actual, float expected)
    {
        ++count;
        if (actual == expected || (std::isnan(actual) && std::isnan(expected))) {
            ++matched;
            return;
        }
        if (!std::isfinite(actual) || !std::isfinite(expected)) {
            ++outsideCap;
            return;
        }
        double err = std::abs(static_cast<double>(actual) - static_cast<double>(expected));
        maxError = std::max(maxError, err);
        if (err <= (1.0 + std::abs(static_cast<double>(expected))) / 8192.0) {
            ++matched;
        }
        double ulp = std::ldexp(
            1.0, std::max(-126, std::ilogb(std::max(std::abs(expected), std::numeric_limits<float>::min()))) - 23);
        if (err > std::max(0.01, 32.0 * ulp)) {
            ++outsideCap;
        }
    }
};

struct Events {
    aclrtEvent start = nullptr;
    aclrtEvent end = nullptr;
    ~Events()
    {
        if (end != nullptr) {
            aclrtDestroyEvent(end);
        }
        if (start != nullptr) {
            aclrtDestroyEvent(start);
        }
    }
};

void LoadInt8(const Case& p, size_t ac, DeviceBuffer& da, std::vector<aclblasComplex>& a, bool perf)
{
    std::vector<int8_t> packed(2U * ac, 0);
    std::mt19937 engine(p.randomSeed);
    std::uniform_int_distribution<int> dist(-128, 127);
    if (!perf) {
        a.resize(ac);
    }
    for (size_t i = 0; i < ac; ++i) {
        int8_t re = 0;
        int8_t im = 0;
        if (p.af == "VALUE_NORM_0") {
            re = 0;
            im = 0;
        } else if (p.af == "VALUE_INT8_EXTREME" || p.af == "RANDOM_EXTREME") {
            re = (engine() % 2U == 0U) ? static_cast<int8_t>(-128) : static_cast<int8_t>(127);
            im = (engine() % 2U == 0U) ? static_cast<int8_t>(-128) : static_cast<int8_t>(127);
        } else if (p.af == "RANDOM_ALTER") {
            re = (i % 2U == 0U) ? static_cast<int8_t>(5) : static_cast<int8_t>(-5);
            im = (i % 2U == 0U) ? static_cast<int8_t>(-5) : static_cast<int8_t>(5);
        } else {
            re = static_cast<int8_t>(dist(engine));
            im = static_cast<int8_t>(dist(engine));
        }
        packed[2U * i] = re;
        packed[2U * i + 1U] = im;
        if (!perf) {
            a[i] = {static_cast<float>(re), static_cast<float>(im)};
        }
    }
    da.copyFromHost(packed.data(), packed.size());
}

void LoadInputs(
    const Case& p, bool perf, size_t ac, size_t cc, DeviceBuffer& da, DeviceBuffer& dc, std::vector<aclblasComplex>& a,
    std::vector<aclblasComplex>& c)
{
    const bool valid = (p.expectResult == ACLBLAS_STATUS_SUCCESS);
    const int cols = (p.trans == ACLBLAS_OP_N) ? p.k : p.n;
    const size_t cb = cc * sizeof(aclblasComplex);
    if (valid && ac > 0U && p.af != "NULLPTR") {
        if (p.at == ACL_INT8) {
            LoadInt8(p, ac, da, a, perf);
        } else {
            a = MakeFloatMatrix(p.lda, cols, p.af, p.randomSeed);
            da.copyFromHost(a.data(), ac * sizeof(aclblasComplex));
        }
    }
    if (valid && cc > 0U && p.cf != "NULLPTR") {
        c = MakeFloatMatrix(p.ldc, p.n, p.cf, p.randomSeed + 1U);
        if (p.cf == "RANDOM_DIAG_IMAG") {
            for (int i = 0; i < p.n; ++i) {
                c[static_cast<size_t>(i) * p.ldc + i].imag = 3.25f;
            }
        }
        dc.copyFromHost(c.data(), cb);
    }
}

template <class Invoke>
void MeasurePerformance(const std::string& name, aclrtStream stream, Invoke invoke)
{
    for (int i = 0; i < 5; ++i) {
        ASSERT_EQ(invoke(), ACLBLAS_STATUS_SUCCESS);
    }
    ASSERT_EQ(aclrtSynchronizeStream(stream), ACL_SUCCESS);
    Events events;
    ASSERT_EQ(aclrtCreateEvent(&events.start), ACL_SUCCESS);
    ASSERT_EQ(aclrtCreateEvent(&events.end), ACL_SUCCESS);
    ASSERT_EQ(aclrtRecordEvent(events.start, stream), ACL_SUCCESS);
    for (int i = 0; i < 10; ++i) {
        ASSERT_EQ(invoke(), ACLBLAS_STATUS_SUCCESS);
    }
    ASSERT_EQ(aclrtRecordEvent(events.end, stream), ACL_SUCCESS);
    ASSERT_EQ(aclrtSynchronizeStream(stream), ACL_SUCCESS);
    float ms = 0.0f;
    ASSERT_EQ(aclrtEventElapsedTime(&ms, events.start, events.end), ACL_SUCCESS);
    std::cout << "[PERF] case=" << name << " avg_us=" << (ms * 1000.0f / 10.0f) << std::endl;
}

void ComputeDoubleReference(
    CBLAS_UPLO uplo, CBLAS_TRANSPOSE trans, int n, int k, int lda, int ldc, aclblasComplex alpha, aclblasComplex beta,
    const std::vector<aclblasComplex>& a, std::vector<aclblasComplex>& c)
{
    std::vector<std::complex<double>> za(a.size());
    std::vector<std::complex<double>> zc(c.size());
    for (size_t i = 0; i < a.size(); ++i) {
        za[i] = {static_cast<double>(a[i].real), static_cast<double>(a[i].imag)};
    }
    for (size_t i = 0; i < c.size(); ++i) {
        zc[i] = {static_cast<double>(c[i].real), static_cast<double>(c[i].imag)};
    }
    const std::complex<double> zAlpha{static_cast<double>(alpha.real), static_cast<double>(alpha.imag)};
    const std::complex<double> zBeta{static_cast<double>(beta.real), static_cast<double>(beta.imag)};
    cblas_zsyrk(CblasColMajor, uplo, trans, n, k, &zAlpha, za.data(), lda, &zBeta, zc.data(), ldc);
    for (size_t i = 0; i < c.size(); ++i) {
        c[i] = {static_cast<float>(zc[i].real()), static_cast<float>(zc[i].imag())};
    }
}

void ComputeReference(
    const Case& p, aclblasComplex alpha, aclblasComplex beta, const std::vector<aclblasComplex>& a,
    std::vector<aclblasComplex>& c)
{
    const CBLAS_UPLO uplo = (p.uplo == ACLBLAS_UPPER) ? CblasUpper : CblasLower;
    // Symmetric semantic: OP_C is equivalent to OP_T (no conjugation).
    const CBLAS_TRANSPOSE trans = (p.trans == ACLBLAS_OP_N) ? CblasNoTrans : CblasTrans;
    const bool useDouble =
        (p.at == ACL_INT8) || (p.af != "RANDOM_EXTREME" && p.cf != "RANDOM_EXTREME" && p.af != "VALUE_NORM_INF" &&
                               p.cf != "VALUE_NORM_INF" && p.af != "VALUE_NORM_NAN" && p.cf != "VALUE_NORM_NAN");
    if (useDouble) {
        ComputeDoubleReference(uplo, trans, p.n, p.k, p.lda, p.ldc, alpha, beta, a, c);
    } else if (beta.real == 1.0f && beta.imag == 0.0f) {
        // Avoid Netlib BLAS 3.10.0 computing (1+0i)*(Inf+Infi) = NaN when beta == (1, 0).
        std::vector<aclblasComplex> prod(c.size(), {0.0f, 0.0f});
        const aclblasComplex zeroBeta{0.0f, 0.0f};
        cblas_csyrk(CblasColMajor, uplo, trans, p.n, p.k, &alpha, a.data(), p.lda, &zeroBeta, prod.data(), p.ldc);
        for (int j = 0; j < p.n; ++j) {
            const int iBegin = (p.uplo == ACLBLAS_UPPER) ? 0 : j;
            const int iEnd = (p.uplo == ACLBLAS_UPPER) ? (j + 1) : p.n;
            for (int i = iBegin; i < iEnd; ++i) {
                const size_t idx = static_cast<size_t>(j) * p.ldc + i;
                c[idx].real = prod[idx].real + c[idx].real;
                c[idx].imag = prod[idx].imag + c[idx].imag;
            }
        }
    } else {
        cblas_csyrk(CblasColMajor, uplo, trans, p.n, p.k, &alpha, a.data(), p.lda, &beta, c.data(), p.ldc);
    }
}

void CheckOutput(const Case& p, const std::vector<aclblasComplex>& actual, const std::vector<aclblasComplex>& golden)
{
    Accuracy realAcc;
    Accuracy imagAcc;
    for (int j = 0; j < p.n; ++j) {
        for (int i = 0; i < p.ldc; ++i) {
            const size_t idx = static_cast<size_t>(j) * p.ldc + i;
            if (i >= p.n || (p.uplo == ACLBLAS_UPPER ? (i > j) : (i < j))) {
                ASSERT_EQ(std::memcmp(&actual[idx], &golden[idx], sizeof(aclblasComplex)), 0)
                    << "untouched region modified at (" << i << "," << j << ")";
            } else {
                realAcc.Add(actual[idx].real, golden[idx].real);
                imagAcc.Add(actual[idx].imag, golden[idx].imag);
            }
        }
    }
    for (const Accuracy* s : {&realAcc, &imagAcc}) {
        const double ratio = (s->count > 0U) ? (static_cast<double>(s->matched) / s->count) : 1.0;
        std::cout << "[ACC] " << p.caseName << (s == &realAcc ? " real" : " imag") << " matched_ratio=" << ratio
                  << " max_abs_error=" << s->maxError << " outside_cap=" << s->outsideCap << std::endl;
        EXPECT_GE(ratio, 0.99);
        EXPECT_EQ(s->outsideCap, 0U);
    }
}

} // namespace

using CsyrkExTest = BlasTest<Case>;

TEST_F(CsyrkExTest, NullHandle)
{
    aclblasComplex alpha{1.0f, 0.0f};
    aclblasComplex beta{0.0f, 0.0f};
    EXPECT_EQ(
        aclblasCsyrkEx(
            nullptr, ACLBLAS_UPPER, ACLBLAS_OP_N, 0, 0, &alpha, nullptr, ACL_COMPLEX64, 1, &beta, nullptr,
            ACL_COMPLEX64, 1),
        ACLBLAS_STATUS_HANDLE_IS_NULLPTR);
}

TEST_F(CsyrkExTest, DeviceScalarsAndZeroOrderChecks)
{
    aclblasComplex alpha{0.0f, 0.0f};
    aclblasComplex beta{2.0f, 0.5f};
    DeviceBuffer dAlpha(sizeof(aclblasComplex));
    DeviceBuffer dBeta(sizeof(aclblasComplex));
    DeviceBuffer dC(sizeof(aclblasComplex));
    dAlpha.copyFromHost(&alpha, sizeof(alpha));
    dBeta.copyFromHost(&beta, sizeof(beta));

    aclblasComplex cVal{3.0f, -4.0f};
    dC.copyFromHost(&cVal, sizeof(cVal));
    ASSERT_EQ(
        aclblasCsyrkEx(
            handle_, ACLBLAS_UPPER, ACLBLAS_OP_N, 1, 0, static_cast<const aclblasComplex*>(dAlpha.ptr()), nullptr,
            ACL_INT8, 1, static_cast<const aclblasComplex*>(dBeta.ptr()), static_cast<aclblasComplex*>(dC.ptr()),
            ACL_COMPLEX64, 1),
        ACLBLAS_STATUS_SUCCESS);
    ASSERT_EQ(aclrtSynchronizeStream(stream_), ACL_SUCCESS);
    dC.copyToHost(&cVal, sizeof(cVal));
    EXPECT_NEAR(cVal.real, 8.0f, 1e-4f);
    EXPECT_NEAR(cVal.imag, -6.5f, 1e-4f);

    // n=0 must still validate structural arguments (uplo/Atype/lda/ldc).
    EXPECT_EQ(
        aclblasCsyrkEx(
            handle_, static_cast<aclblasFillMode_t>(999), ACLBLAS_OP_N, 0, 4, &alpha, nullptr, ACL_COMPLEX64, 1, &beta,
            nullptr, ACL_COMPLEX64, 1),
        ACLBLAS_STATUS_INVALID_ENUM);
    EXPECT_EQ(
        aclblasCsyrkEx(
            handle_, ACLBLAS_UPPER, ACLBLAS_OP_N, 0, 4, &alpha, nullptr, ACL_FLOAT, 1, &beta, nullptr, ACL_COMPLEX64,
            1),
        ACLBLAS_STATUS_NOT_SUPPORTED);
}

TEST_F(CsyrkExTest, ZeroAlphaBetaSpecialValues)
{
    // 1. alpha=(0,0) with A=NaN must not read A; beta=(2,0) scales C cleanly.
    const float nanVal = std::numeric_limits<float>::quiet_NaN();
    std::vector<aclblasComplex> hA(16, {nanVal, nanVal});
    std::vector<aclblasComplex> hC(16, {1.5f, -2.5f});
    DeviceBuffer dA(hA.size() * sizeof(aclblasComplex));
    DeviceBuffer dC(hC.size() * sizeof(aclblasComplex));
    dA.copyFromHost(hA.data(), hA.size() * sizeof(aclblasComplex));
    dC.copyFromHost(hC.data(), hC.size() * sizeof(aclblasComplex));
    aclblasComplex alpha0{0.0f, 0.0f};
    aclblasComplex beta2{2.0f, 0.0f};
    ASSERT_EQ(
        aclblasCsyrkEx(
            handle_, ACLBLAS_UPPER, ACLBLAS_OP_N, 4, 4, &alpha0, dA.ptr(), ACL_COMPLEX64, 4, &beta2,
            static_cast<aclblasComplex*>(dC.ptr()), ACL_COMPLEX64, 4),
        ACLBLAS_STATUS_SUCCESS);
    ASSERT_EQ(aclrtSynchronizeStream(stream_), ACL_SUCCESS);
    std::vector<aclblasComplex> out(16);
    dC.copyToHost(out.data(), out.size() * sizeof(aclblasComplex));
    for (int j = 0; j < 4; ++j) {
        for (int i = 0; i <= j; ++i) {
            EXPECT_FLOAT_EQ(out[j * 4 + i].real, 3.0f);
            EXPECT_FLOAT_EQ(out[j * 4 + i].imag, -5.0f);
        }
    }

    // 2. beta=(0,0) with C=NaN must overwrite C cleanly without NaN propagation.
    std::fill(hC.begin(), hC.end(), aclblasComplex{nanVal, nanVal});
    dC.copyFromHost(hC.data(), hC.size() * sizeof(aclblasComplex));
    std::vector<int8_t> hAInt8(32, 2);
    DeviceBuffer dAInt8(hAInt8.size());
    dAInt8.copyFromHost(hAInt8.data(), hAInt8.size());
    aclblasComplex alpha1{1.0f, 0.0f};
    aclblasComplex beta0{0.0f, 0.0f};
    ASSERT_EQ(
        aclblasCsyrkEx(
            handle_, ACLBLAS_LOWER, ACLBLAS_OP_N, 4, 4, &alpha1, dAInt8.ptr(), ACL_INT8, 4, &beta0,
            static_cast<aclblasComplex*>(dC.ptr()), ACL_COMPLEX64, 4),
        ACLBLAS_STATUS_SUCCESS);
    ASSERT_EQ(aclrtSynchronizeStream(stream_), ACL_SUCCESS);
    dC.copyToHost(out.data(), out.size() * sizeof(aclblasComplex));
    for (int j = 0; j < 4; ++j) {
        for (int i = j; i < 4; ++i) {
            EXPECT_FLOAT_EQ(out[j * 4 + i].real, 0.0f);
            EXPECT_FLOAT_EQ(out[j * 4 + i].imag, 32.0f);
        }
    }
}

TEST_F(CsyrkExTest, ExtremeScaleValues)
{
    // 910B TC_PW_376-style extreme scaling: n=24, k=3, alpha=(1e4, 0), beta=(-1, 0), RANDOM_EXTREME
    constexpr int n = 24;
    constexpr int k = 3;
    std::vector<aclblasComplex> hAExt(static_cast<size_t>(n) * k);
    std::vector<aclblasComplex> hCExt(static_cast<size_t>(n) * n);
    std::mt19937 rngA(20261112U);
    std::mt19937 rngC(20261113U);
    std::uniform_real_distribution<float> dist(1.0f, 10.0f);
    for (auto& v : hAExt) {
        v = {dist(rngA) * 1e6f, dist(rngA) * 1e5f};
    }
    for (auto& v : hCExt) {
        v = {dist(rngC) * 1e12f, dist(rngC) * 1e12f};
    }
    DeviceBuffer dAExt(hAExt.size() * sizeof(aclblasComplex));
    DeviceBuffer dCExt(hCExt.size() * sizeof(aclblasComplex));
    dAExt.copyFromHost(hAExt.data(), hAExt.size() * sizeof(aclblasComplex));
    dCExt.copyFromHost(hCExt.data(), hCExt.size() * sizeof(aclblasComplex));
    aclblasComplex alphaExt{10000.0f, 0.0f};
    aclblasComplex betaExt{-1.0f, 0.0f};
    ASSERT_EQ(
        aclblasCsyrkEx(
            handle_, ACLBLAS_UPPER, ACLBLAS_OP_N, n, k, &alphaExt, dAExt.ptr(), ACL_COMPLEX64, n, &betaExt,
            static_cast<aclblasComplex*>(dCExt.ptr()), ACL_COMPLEX64, n),
        ACLBLAS_STATUS_SUCCESS);
    ASSERT_EQ(aclrtSynchronizeStream(stream_), ACL_SUCCESS);
    std::vector<aclblasComplex> actualExt(hCExt.size());
    dCExt.copyToHost(actualExt.data(), actualExt.size() * sizeof(aclblasComplex));
    std::vector<aclblasComplex> goldenExt = hCExt;
    ComputeDoubleReference(CblasUpper, CblasNoTrans, n, k, n, n, alphaExt, betaExt, hAExt, goldenExt);
    Accuracy rAcc;
    Accuracy iAcc;
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i <= j; ++i) {
            rAcc.Add(actualExt[j * n + i].real, goldenExt[j * n + i].real);
            iAcc.Add(actualExt[j * n + i].imag, goldenExt[j * n + i].imag);
        }
    }
    EXPECT_GE(static_cast<double>(rAcc.matched) / rAcc.count, 0.99);
    EXPECT_GE(static_cast<double>(iAcc.matched) / iAcc.count, 0.99);
    EXPECT_EQ(rAcc.outsideCap, 0U);
    EXPECT_EQ(iAcc.outsideCap, 0U);
}

TEST_P(CsyrkExTest, Csv)
{
    const auto& p = GetParam();
    const bool valid = (p.expectResult == ACLBLAS_STATUS_SUCCESS);
    const int cols = (p.trans == ACLBLAS_OP_N) ? p.k : p.n;
    const size_t ac = (valid && p.n > 0 && p.k > 0) ? (static_cast<size_t>(p.lda) * cols) : 0U;
    const size_t cc = (valid && p.n > 0) ? (static_cast<size_t>(p.ldc) * p.n) : 0U;
    const size_t ab = ac * ((p.at == ACL_INT8) ? 2U : sizeof(aclblasComplex));
    const size_t cb = cc * sizeof(aclblasComplex);
    DeviceBuffer da(std::max<size_t>(ab, 1U));
    DeviceBuffer dc(std::max<size_t>(cb, 1U));
    std::vector<aclblasComplex> a;
    std::vector<aclblasComplex> c;

    const bool nullAlpha = (p.alphaRealText == "null" || p.alphaImagText == "null");
    const bool nullBeta = (p.betaRealText == "null" || p.betaImagText == "null");
    aclblasComplex alpha{nullAlpha ? 0.0f : std::stof(p.alphaRealText), nullAlpha ? 0.0f : std::stof(p.alphaImagText)};
    aclblasComplex beta{nullBeta ? 0.0f : std::stof(p.betaRealText), nullBeta ? 0.0f : std::stof(p.betaImagText)};
    const bool perf = (p.caseName.find("TC_PF_") == 0U);
    LoadInputs(p, perf, ac, cc, da, dc, a, c);

    const aclblasComplex* ap = nullAlpha ? nullptr : &alpha;
    const aclblasComplex* bp = nullBeta ? nullptr : &beta;
    const void* aPtr = (p.af == "NULLPTR") ? nullptr : da.ptr();
    aclblasComplex* cPtr = (p.cf == "NULLPTR") ? nullptr : static_cast<aclblasComplex*>(dc.ptr());

    auto invoke = [&] {
        return aclblasCsyrkEx(handle_, p.uplo, p.trans, p.n, p.k, ap, aPtr, p.at, p.lda, bp, cPtr, p.ct, p.ldc);
    };
    if (perf) {
        MeasurePerformance(p.caseName, stream_, invoke);
        return;
    }
    ASSERT_EQ(invoke(), p.expectResult);
    if (valid) {
        ASSERT_EQ(aclrtSynchronizeStream(stream_), ACL_SUCCESS);
    }
    if (!valid || cc == 0U) {
        return;
    }
    std::vector<aclblasComplex> actual(cc);
    dc.copyToHost(actual.data(), cb);
    ComputeReference(p, alpha, beta, a, c);
    CheckOutput(p, actual, c);
}

INSTANTIATE_TEST_SUITE_P(
    CsyrkEx, CsyrkExTest, ::testing::ValuesIn(GetCasesFromCsv<Case>(ReplaceFileExtension2Csv(__BASE_FILE__))),
    PrintCaseInfoString<Case>);
