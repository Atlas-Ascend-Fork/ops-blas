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
#include <filesystem>
#include <fstream>
#include <complex>
#include <cmath>
#include <cstring>
#include <random>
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
    std::string af, cf, alphaText, betaText;
    aclDataType at, ct;
    static aclDataType Type(const std::string& token)
    {
        if (token == "ACL_INT8")
            return ACL_INT8;
        if (token == "ACL_COMPLEX64")
            return ACL_COMPLEX64;
        if (token == "ACL_FLOAT")
            return ACL_FLOAT;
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
          alphaText(r.at("alpha")),
          betaText(r.at("beta")),
          at(Type(r.at("Atype"))),
          ct(Type(r.at("Ctype")))
    {}
};

std::vector<aclblasComplex> MakeFloat(int ld, int cols, const std::string& token, uint32_t seed)
{
    if (token != "RANDOM_GAUSS_0_1" && token != "RANDOM_DIAG_IMAG") {
        return makeBlasComplexMatrix(ld, cols, ld, BlasFillMode(token), seed);
    }
    std::vector<aclblasComplex> values(size_t(ld) * cols);
    std::mt19937 engine(seed);
    std::normal_distribution<float> gaussian(0, 1);
    for (auto& z : values)
        z = {gaussian(engine), gaussian(engine)};
    return values;
}

struct Accuracy {
    uint64_t count = 0, matched = 0, outsideCap = 0;
    double maxError = 0;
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
        double err = std::abs(double(actual) - expected);
        maxError = std::max(maxError, err);
        if (err <= (1.0 + std::abs(double(expected))) / 8192.0)
            ++matched;
        double ulp = std::ldexp(
            1.0, std::max(-126, std::ilogb(std::max(std::abs(expected), std::numeric_limits<float>::min()))) - 23);
        if (err > std::max(0.01, 32 * ulp))
            ++outsideCap;
    }
};
// Optional export freezes exactly the byte layouts submitted by this fixture.
void Freeze(const char* group, const std::string& name, const char* tensor, const void* data, size_t bytes)
{
    const char* root = std::getenv("CHERK3M_FREEZE_DIR");
    if (!root || !bytes)
        return;
    std::filesystem::path path(root);
    path.append(group).append(name);
    std::filesystem::create_directories(path);
    path.append(tensor);
    std::ofstream file(path.string() + ".tmp", std::ios::binary);
    file.exceptions(std::ios::failbit | std::ios::badbit);
    file.write(static_cast<const char*>(data), bytes);
    file.close();
    std::filesystem::rename(path.string() + ".tmp", path);
}

struct Events {
    aclrtEvent start = nullptr, end = nullptr;
    ~Events()
    {
        if (end)
            aclrtDestroyEvent(end);
        if (start)
            aclrtDestroyEvent(start);
    }
};

using Cherk3mExTest = BlasTest<Case>;
TEST_F(Cherk3mExTest, NullHandle)
{
    EXPECT_EQ(
        aclblasCherk3mEx(
            nullptr, ACLBLAS_UPPER, ACLBLAS_OP_N, 0, 0, nullptr, nullptr, ACL_COMPLEX64, 1, nullptr, nullptr,
            ACL_COMPLEX64, 1),
        ACLBLAS_STATUS_HANDLE_IS_NULLPTR);
}
TEST_F(Cherk3mExTest, DeviceScalarsAndUnusedPointers)
{
    float zero = 0;
    float two = 2;
    DeviceBuffer da(sizeof(float));
    DeviceBuffer db(sizeof(float));
    DeviceBuffer dc(sizeof(aclblasComplex));
    da.copyFromHost(&zero, sizeof(zero));
    db.copyFromHost(&two, sizeof(two));
    for (bool deviceScalars : {false, true}) {
        aclblasComplex c{3, -8};
        dc.copyFromHost(&c, sizeof(c));
        ASSERT_EQ(
            aclblasCherk3mEx(
                handle_, ACLBLAS_UPPER, ACLBLAS_OP_N, 1, 4, deviceScalars ? da.floatPtr() : &zero, nullptr, ACL_INT8, 1,
                deviceScalars ? db.floatPtr() : &two, static_cast<aclblasComplex*>(dc.ptr()), ACL_COMPLEX64, 1),
            ACLBLAS_STATUS_SUCCESS);
        ASSERT_EQ(aclrtSynchronizeStream(stream_), ACL_SUCCESS);
        dc.copyToHost(&c, sizeof(c));
        EXPECT_EQ(c.real, 6);
        EXPECT_EQ(c.imag, 0);
    }
    EXPECT_EQ(
        aclblasCherk3mEx(
            handle_, ACLBLAS_UPPER, ACLBLAS_OP_N, 0, 2, &zero, nullptr, ACL_COMPLEX64, 1, &two, nullptr, ACL_COMPLEX64,
            1),
        ACLBLAS_STATUS_SUCCESS);
}
// The 3M real product overflows while the direct imaginary product is finite.
TEST_F(Cherk3mExTest, OnchipRepairUsesColumnMajorCoordinates)
{
    constexpr int n = 257;
    constexpr int k = 8;
    constexpr int ldc = n + 1;
    constexpr float large = 0x1p100f;
    const float one = 1;
    const float zero = 0;
    std::vector<aclblasComplex> a(n * k);
    a[1] = {large, 0};
    a[2] = {0x1p35f, 1};
    a[n - 1] = a[2];
    DeviceBuffer da(a.size() * sizeof(aclblasComplex));
    da.copyFromHost(a.data(), a.size() * sizeof(aclblasComplex));
    std::vector<aclblasComplex> c(ldc * n);
    DeviceBuffer dc(c.size() * sizeof(aclblasComplex));
    for (const auto uplo : {ACLBLAS_UPPER, ACLBLAS_LOWER}) {
        std::fill(c.begin(), c.end(), aclblasComplex{7, 11});
        dc.copyFromHost(c.data(), c.size() * sizeof(aclblasComplex));
        ASSERT_EQ(
            aclblasCherk3mEx(
                handle_, uplo, ACLBLAS_OP_N, n, k, &one, da.ptr(), ACL_COMPLEX64, n, &zero,
                static_cast<aclblasComplex*>(dc.ptr()), ACL_COMPLEX64, ldc),
            ACLBLAS_STATUS_SUCCESS);
        ASSERT_EQ(aclrtSynchronizeStream(stream_), ACL_SUCCESS);
        dc.copyToHost(c.data(), c.size() * sizeof(aclblasComplex));
        for (const int col : {2, n - 1}) {
            EXPECT_EQ(c[col * ldc + 1].imag, uplo == ACLBLAS_UPPER ? -large : 11);
            EXPECT_EQ(c[ldc + col].imag, uplo == ACLBLAS_LOWER ? large : 11);
            EXPECT_EQ(c[col * ldc + col].imag, 0);
            EXPECT_EQ(c[col * ldc + n].imag, 11);
        }
    }
}

void LoadInt8(const Case& p, size_t ac, DeviceBuffer& da, std::vector<aclblasComplex>& a, bool perf)
{
    std::vector<int8_t> packed(2 * ac);
    std::mt19937 engine(p.randomSeed);
    std::uniform_int_distribution<int> integer(-128, 127);
    if (!perf)
        a.resize(ac);
    for (size_t i = 0; i < ac; ++i) {
        auto sample = [&] { return p.af == "VALUE_INT8_EXTREME" ? (engine() % 2 ? -128 : 127) : integer(engine); };
        packed[2 * i] = sample();
        packed[2 * i + 1] = sample();
        if (!perf)
            a[i] = {float(packed[2 * i]), float(packed[2 * i + 1])};
    }
    Freeze("inputs", p.caseName, "A.bin", packed.data(), packed.size());
    da.copyFromHost(packed.data(), packed.size());
}

void LoadInputs(
    const Case& p, bool perf, size_t ac, size_t cc, DeviceBuffer& da, DeviceBuffer& dc, std::vector<aclblasComplex>& a,
    std::vector<aclblasComplex>& c)
{
    const bool valid = p.expectResult == ACLBLAS_STATUS_SUCCESS;
    const int cols = p.trans == ACLBLAS_OP_N ? p.k : p.n;
    const size_t cb = cc * sizeof(aclblasComplex);
    if (valid && ac && p.af != "NULLPTR") {
        if (p.at == ACL_INT8) {
            LoadInt8(p, ac, da, a, perf);
        } else {
            a = MakeFloat(p.lda, cols, p.af, p.randomSeed);
            Freeze("inputs", p.caseName, "A.bin", a.data(), ac * sizeof(aclblasComplex));
            da.copyFromHost(a.data(), ac * sizeof(aclblasComplex));
        }
    }
    if (valid && cc) {
        c = MakeFloat(p.ldc, p.n, p.cf, p.randomSeed + 1);
        for (int i = 0; i < p.n; ++i)
            c[size_t(i) * p.ldc + i].imag = p.cf == "RANDOM_DIAG_IMAG" ? 3.0f : 0.0f;
        Freeze("inputs", p.caseName, "C.bin", c.data(), cb);
        dc.copyFromHost(c.data(), cb);
    }
}

template <class Invoke>
void MeasurePerformance(const std::string& name, aclrtStream stream, Invoke invoke)
{
    for (int i = 0; i < 5; ++i)
        ASSERT_EQ(invoke(), ACLBLAS_STATUS_SUCCESS);
    ASSERT_EQ(aclrtSynchronizeStream(stream), ACL_SUCCESS);
    Events events;
    ASSERT_EQ(aclrtCreateEvent(&events.start), ACL_SUCCESS);
    ASSERT_EQ(aclrtCreateEvent(&events.end), ACL_SUCCESS);
    ASSERT_EQ(aclrtRecordEvent(events.start, stream), ACL_SUCCESS);
    for (int i = 0; i < 10; ++i)
        ASSERT_EQ(invoke(), ACLBLAS_STATUS_SUCCESS);
    ASSERT_EQ(aclrtRecordEvent(events.end, stream), ACL_SUCCESS);
    ASSERT_EQ(aclrtSynchronizeStream(stream), ACL_SUCCESS);
    float ms = 0;
    ASSERT_EQ(aclrtEventElapsedTime(&ms, events.start, events.end), ACL_SUCCESS);
    std::cout << "[PERF] case=" << name << " avg_us=" << ms * 1000 / 10 << std::endl;
}

void Reference(
    const Case& p, float alpha, float beta, const std::vector<aclblasComplex>& a, std::vector<aclblasComplex>& c)
{
    const bool normal = p.trans == ACLBLAS_OP_N;
    // Use the task's double-precision reference for finite inputs, narrowing
    // the result once. Netlib CHERK defines the single-precision overflow path.
    if (p.af != "RANDOM_EXTREME" && p.cf != "RANDOM_EXTREME" && p.af != "VALUE_NORM_INF") {
        std::vector<std::complex<double>> za(a.size());
        std::vector<std::complex<double>> zc(c.size());
        for (size_t i = 0; i < a.size(); ++i)
            za[i] = {a[i].real, a[i].imag};
        for (size_t i = 0; i < c.size(); ++i)
            zc[i] = {c[i].real, c[i].imag};
        cblas_zherk(
            CblasColMajor, p.uplo == ACLBLAS_UPPER ? CblasUpper : CblasLower, normal ? CblasNoTrans : CblasConjTrans,
            p.n, p.k, alpha, za.data(), p.lda, beta, zc.data(), p.ldc);
        for (size_t i = 0; i < c.size(); ++i)
            c[i] = {float(zc[i].real()), float(zc[i].imag())};
    } else
        cblas_cherk(
            CblasColMajor, p.uplo == ACLBLAS_UPPER ? CblasUpper : CblasLower, normal ? CblasNoTrans : CblasConjTrans,
            p.n, p.k, alpha, a.data(), p.lda, beta, c.data(), p.ldc);
    Freeze("golden", p.caseName, "C.bin", c.data(), c.size() * sizeof(aclblasComplex));
}

void CheckOutput(const Case& p, const std::vector<aclblasComplex>& actual, const std::vector<aclblasComplex>& c)
{
    Accuracy real;
    Accuracy imag;
    for (int j = 0; j < p.n; ++j)
        for (int i = 0; i < p.ldc; ++i) {
            size_t q = size_t(j) * p.ldc + i;
            if (i >= p.n || (p.uplo == ACLBLAS_UPPER ? i > j : i < j)) {
                ASSERT_EQ(std::memcmp(&actual[q], &c[q], sizeof(actual[q])), 0) << i << "," << j;
            } else {
                real.Add(actual[q].real, c[q].real);
                imag.Add(actual[q].imag, c[q].imag);
                if (i == j)
                    ASSERT_EQ(actual[q].imag, c[q].imag);
            }
        }
    for (const Accuracy* s : {&real, &imag}) {
        double ratio = double(s->matched) / s->count;
        std::cout << "[ACC] " << p.caseName << (s == &real ? " real" : " imag") << " matched_ratio=" << ratio
                  << " max_abs_error=" << s->maxError << " outside_cap=" << s->outsideCap << std::endl;
        EXPECT_GE(ratio, 0.99);
        EXPECT_EQ(s->outsideCap, 0u);
    }
}
TEST_P(Cherk3mExTest, Csv)
{
    const auto& p = GetParam();
    const bool valid = p.expectResult == ACLBLAS_STATUS_SUCCESS;
    const int cols = p.trans == ACLBLAS_OP_N ? p.k : p.n;
    const size_t ac = valid ? size_t(p.lda) * cols : 1;
    const size_t cc = valid ? size_t(p.ldc) * p.n : 1;
    const size_t ab = ac * (p.at == ACL_INT8 ? 2 : sizeof(aclblasComplex));
    const size_t cb = cc * sizeof(aclblasComplex);
    DeviceBuffer da(std::max<size_t>(ab, 32));
    DeviceBuffer dc(std::max<size_t>(cb, 1));
    std::vector<aclblasComplex> a, c;
    float alpha = p.alphaText == "null" ? 0 : std::stof(p.alphaText);
    float beta = p.betaText == "null" ? 0 : std::stof(p.betaText);
    bool perf = p.caseName.find("TC_PF_") == 0;
    LoadInputs(p, perf, ac, cc, da, dc, a, c);
    const float* ap = p.alphaText == "null" ? nullptr : &alpha;
    const float* bp = p.betaText == "null" ? nullptr : &beta;
    auto invoke = [&] {
        return aclblasCherk3mEx(
            handle_, p.uplo, p.trans, p.n, p.k, ap, p.af == "NULLPTR" ? nullptr : da.ptr(), p.at, p.lda, bp,
            p.cf == "NULLPTR" ? nullptr : static_cast<aclblasComplex*>(dc.ptr()), p.ct, p.ldc);
    };
    if (perf) {
        MeasurePerformance(p.caseName, stream_, invoke);
        return;
    }
    ASSERT_EQ(invoke(), p.expectResult);
    if (valid)
        ASSERT_EQ(aclrtSynchronizeStream(stream_), ACL_SUCCESS);
    if (!valid || !cc)
        return;
    std::vector<aclblasComplex> actual(cc);
    dc.copyToHost(actual.data(), cb);
    Reference(p, alpha, beta, a, c);
    CheckOutput(p, actual, c);
}
std::vector<Case> LoadCases()
{
    auto cases = GetCasesFromCsv<Case>(ReplaceFileExtension2Csv(__BASE_FILE__));
    // The distributed 200-row performance subset contains only complex64.
    // Exercise the identical layout and scalar parameters with complex-int8 A.
    std::vector<Case> additional;
    for (const auto& c : cases) {
        if (c.caseName == "TC_PF_1001" || c.caseName == "TC_PF_1003") {
            additional.push_back(c);
            additional.back().caseName += "_INT8";
            additional.back().at = ACL_INT8;
            additional.back().af = "RANDOM_INT8";
        }
    }
    cases.insert(cases.end(), additional.begin(), additional.end());
    return cases;
}
INSTANTIATE_TEST_SUITE_P(Cherk3mEx, Cherk3mExTest, ::testing::ValuesIn(LoadCases()), PrintCaseInfoString<Case>);
} // namespace
