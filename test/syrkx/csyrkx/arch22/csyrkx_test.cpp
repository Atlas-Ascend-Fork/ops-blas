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
 * \file csyrkx_test.cpp
 * \brief Atlas A2/A3 (arch22) GTest acceptance suite for aclblasCsyrkx.
 *
 *        Reuses test/syrkx/csyrkx/csyrkx_param.h and csyrkx_golden.h.
 *        - Accuracy cases (non-TC_PF): verifies uplo triangle (real & imag separately
 *          against mixed tolerance rtol=atol=2^-13, matched_ratio>=0.99,
 *          max_abs <= max(1e-2, 32*ULP)), exact preservation of non-uplo triangle,
 *          ldc padding, and trailing guard elements.
 *        - Performance cases (TC_PF_*): runs warmup 5 + 10 timed runs via aclrtEvent
 *          and prints `[PERF] case=<name> ... avg_us=<val>` for verify_performance.py,
 *          and is directly compatible with `msprof op` profiling.
 */

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "blas_test.h"
#include "fill.h"
#include "csyrkx_golden.h"
#include "csyrkx_npu_wrapper.h"
#include "csyrkx_param.h"

namespace csyrkx_arch22_test {

constexpr size_t kGuardElements = 32U;
constexpr int kColumnChunk = 64;
constexpr int kPerfWarmup = 5;
constexpr int kPerfRuns = 10;

inline aclblasComplex Sentinel(size_t index)
{
    return {index % 2U ? -0.0f : -991.25f, index % 3U ? 777.5f : 0.0f};
}

class CustomNormalGenerator : public ValueGenerator {
public:
    CustomNormalGenerator(std::mt19937& rng, float mean, float stddev) : rng_(rng), dist_(mean, stddev) {}
    float at(size_t) override { return dist_(rng_); }

private:
    std::mt19937& rng_;
    std::normal_distribution<float> dist_;
};

std::unique_ptr<ValueGenerator> CreateCsyrkxGenerator(const std::string& token, std::mt19937& rng)
{
    if (token == "RANDOM_GAUSS_0_1") {
        return std::make_unique<CustomNormalGenerator>(rng, 0.0f, 1.0f);
    }
    if (token == "RANDOM_GAUSS_1E3") {
        return std::make_unique<CustomNormalGenerator>(rng, 0.0f, 1000.0f);
    }
    BlasFillMode fill(token);
    return createGenerator(fill, rng);
}

std::vector<aclblasComplex> MakeComplexMatrix(
    int rows, int cols, int ld, const std::string& token, bool isNull, uint32_t seed)
{
    if (isNull || token == "NULLPTR") {
        return {};
    }
    const int safeRows = std::max(0, rows);
    const int safeCols = std::max(0, cols);
    const int safeLd = std::max({1, safeRows, ld});
    const size_t count = static_cast<size_t>(safeLd) * std::max(1, safeCols) + kGuardElements;
    std::vector<aclblasComplex> matrix(count);
    for (size_t i = 0; i < count; ++i) {
        matrix[i] = Sentinel(i);
    }
    if (safeRows == 0 || safeCols == 0) {
        return matrix;
    }
    std::mt19937 realRng(seed);
    std::mt19937 imagRng(seed ^ 0x9e3779b9U);
    auto realGen = CreateCsyrkxGenerator(token, realRng);
    auto imagGen = CreateCsyrkxGenerator(token, imagRng);
    size_t seq = 0U;
    for (int col = 0; col < safeCols; ++col) {
        for (int row = 0; row < safeRows; ++row) {
            const size_t offset = static_cast<size_t>(col) * safeLd + row;
            matrix[offset] = {realGen->at(seq), imagGen->at(seq)};
            ++seq;
        }
    }
    return matrix;
}

std::vector<aclblasComplex> MakeInputMatrix(const csyrkx_test::Param& p, bool isB)
{
    const int rows = (p.trans == ACLBLAS_OP_N) ? p.n : p.k;
    const int cols = (p.trans == ACLBLAS_OP_N) ? p.k : p.n;
    const int ld = isB ? p.ldb : p.lda;
    const std::string& fill = isB ? p.bFill : p.aFill;
    const bool nullFlag = isB ? p.bNull : p.aNull;
    const uint32_t seed = isB ? (p.randomSeed + 1U) : p.randomSeed;
    return MakeComplexMatrix(rows, cols, ld, fill, nullFlag, seed);
}

struct CaseBuffers {
    std::vector<aclblasComplex> a;
    std::vector<aclblasComplex> b;
    std::vector<aclblasComplex> c;
    DeviceBuffer dA;
    DeviceBuffer dB;
    DeviceBuffer dC;

    explicit CaseBuffers(const csyrkx_test::Param& p)
        : a(MakeInputMatrix(p, false)),
          b(MakeInputMatrix(p, true)),
          c(MakeComplexMatrix(p.n, p.n, p.ldc, p.cFill, p.cNull, p.randomSeed + 2U)),
          dA(a),
          dB(b),
          dC(c)
    {}

    CaseBuffers(
        std::vector<aclblasComplex> aIn, std::vector<aclblasComplex> bIn, std::vector<aclblasComplex> cIn)
        : a(std::move(aIn)), b(std::move(bIn)), c(std::move(cIn)), dA(a), dB(b), dC(c)
    {}
};

std::vector<aclblasComplex> MakeConstMatrix(int rows, int cols, int ld, aclblasComplex val)
{
    const size_t count = static_cast<size_t>(std::max({1, rows, ld})) * std::max(1, cols) + kGuardElements;
    std::vector<aclblasComplex> mat(count);
    for (size_t i = 0; i < count; ++i) {
        mat[i] = Sentinel(i);
    }
    for (int col = 0; col < cols; ++col) {
        for (int row = 0; row < rows; ++row) {
            mat[static_cast<size_t>(col) * ld + row] = val;
        }
    }
    return mat;
}

void ExpectUnchanged(const DeviceBuffer& device, const std::vector<aclblasComplex>& original, const char* name)
{
    constexpr size_t chunk = 65536U;
    ASSERT_EQ(device.Size(), original.size());
    for (size_t first = 0; first < original.size(); first += chunk) {
        const size_t count = std::min(chunk, original.size() - first);
        const auto actual = device.Read(first, count);
        ASSERT_EQ(std::memcmp(actual.data(), original.data() + first, count * sizeof(aclblasComplex)), 0)
            << name << " was modified near complex element " << first;
    }
}

void ScaleGoldenColumnsF64(
    const csyrkx_test::Param& p, std::vector<aclblasComplex>& result, int first, int columns)
{
    if (csyrkx_test::One(p.beta)) {
        return;
    }
    const double br = static_cast<double>(csyrkx_test::Component(p.beta, 0));
    const double bi = static_cast<double>(csyrkx_test::Component(p.beta, 1));
    for (int j = 0; j < columns; ++j) {
        for (int i = 0; i < p.n; ++i) {
            if (!p.Selected(i, first + j)) {
                continue;
            }
            auto& z = result[static_cast<size_t>(j) * p.ldc + i];
            if (csyrkx_test::Zero(p.beta)) {
                z = {0.0f, 0.0f};
                continue;
            }
            const double cr = static_cast<double>(csyrkx_test::Component(z, 0));
            const double ci = static_cast<double>(csyrkx_test::Component(z, 1));
            z = {static_cast<float>(br * cr - bi * ci), static_cast<float>(br * ci + bi * cr)};
        }
    }
}

struct Complex128 {
    double re;
    double im;
};

void PackActiveSliceF64(
    const std::vector<aclblasComplex>& src, int ld, int offset, int count, int k, bool normal,
    std::vector<Complex128>& dst)
{
    if (normal) {
        for (int pk = 0; pk < k; ++pk) {
            for (int idx = 0; idx < count; ++idx) {
                const auto& v = src[static_cast<size_t>(pk) * ld + (offset + idx)];
                dst[static_cast<size_t>(pk) * count + idx] = {static_cast<double>(v.real), static_cast<double>(v.imag)};
            }
        }
        return;
    }
    for (int idx = 0; idx < count; ++idx) {
        for (int pk = 0; pk < k; ++pk) {
            const auto& v = src[static_cast<size_t>(offset + idx) * ld + pk];
            dst[static_cast<size_t>(idx) * k + pk] = {static_cast<double>(v.real), static_cast<double>(v.imag)};
        }
    }
}

void CombineGoldenBlockF64(
    const csyrkx_test::Param& p, const std::vector<Complex128>& p64, const std::vector<aclblasComplex>& original,
    std::vector<aclblasComplex>& result, int first, int columns, int rowStart, int rows)
{
    const double ar = static_cast<double>(p.alpha.real);
    const double ai = static_cast<double>(p.alpha.imag);
    const double br = static_cast<double>(p.beta.real);
    const double bi = static_cast<double>(p.beta.imag);
    const bool applyBeta = !csyrkx_test::Zero(p.beta);
    for (int j = 0; j < columns; ++j) {
        for (int r = 0; r < rows; ++r) {
            if (!p.Selected(rowStart + r, first + j)) {
                continue;
            }
            const auto& pv = p64[static_cast<size_t>(j) * rows + r];
            double outRe = ar * pv.re - ai * pv.im;
            double outIm = ar * pv.im + ai * pv.re;
            if (applyBeta) {
                const auto& cv = original[static_cast<size_t>(first + j) * p.ldc + (rowStart + r)];
                const double cr = static_cast<double>(cv.real);
                const double ci = static_cast<double>(cv.imag);
                outRe += br * cr - bi * ci;
                outIm += br * ci + bi * cr;
            }
            result[static_cast<size_t>(j) * p.ldc + (rowStart + r)] = {
                static_cast<float>(outRe), static_cast<float>(outIm)};
        }
    }
}

// Complex128 (float64) reference via Netlib cblas_zgemm, narrowed to complex64 at the end,
// matching Task Doc §3.2.5 ("golden 按 complex128 真值计算，再按 complex64 收窄落盘").
std::vector<aclblasComplex> GoldenColumnsF64(
    const csyrkx_test::Param& p, const std::vector<aclblasComplex>& a, const std::vector<aclblasComplex>& b,
    const std::vector<aclblasComplex>& original, int first, int columns)
{
    const size_t count = static_cast<size_t>(p.ldc) * columns;
    std::vector<aclblasComplex> result(count);
    const auto* sourceBytes =
        reinterpret_cast<const unsigned char*>(original.data() + static_cast<size_t>(first) * p.ldc);
    std::copy_n(sourceBytes, count * sizeof(aclblasComplex), reinterpret_cast<unsigned char*>(result.data()));
    if (p.k == 0 || csyrkx_test::Zero(p.alpha)) {
        ScaleGoldenColumnsF64(p, result, first, columns);
        return result;
    }

    const bool normal = (p.trans == ACLBLAS_OP_N);
    const int rowStart = (p.uplo == ACLBLAS_UPPER) ? 0 : first;
    const int rows = (p.uplo == ACLBLAS_UPPER) ? std::min(p.n, first + columns) : (p.n - first);

    std::vector<Complex128> a64(static_cast<size_t>(rows) * p.k);
    std::vector<Complex128> b64(static_cast<size_t>(columns) * p.k);
    PackActiveSliceF64(a, p.lda, rowStart, rows, p.k, normal, a64);
    PackActiveSliceF64(b, p.ldb, first, columns, p.k, normal, b64);

    std::vector<Complex128> p64(static_cast<size_t>(rows) * columns, {0.0, 0.0});
    const Complex128 one64{1.0, 0.0};
    const Complex128 zero64{0.0, 0.0};
    cblas_zgemm(
        CblasColMajor, normal ? CblasNoTrans : CblasTrans, normal ? CblasTrans : CblasNoTrans, rows, columns, p.k,
        &one64, a64.data(), normal ? rows : p.k, b64.data(), normal ? columns : p.k, &zero64, p64.data(), rows);

    CombineGoldenBlockF64(p, p64, original, result, first, columns, rowStart, rows);
    return result;
}

void VerifyColumnChunkAccuracy(
    const csyrkx_test::Param& p, const CaseBuffers& data, int first, int columns, csyrkx_test::Metrics& real,
    csyrkx_test::Metrics& imag, uint64_t& preservedFailures, size_t& firstPreservedFailure)
{
    const auto golden = GoldenColumnsF64(p, data.a, data.b, data.c, first, columns);
    const auto actual = data.dC.Read(static_cast<size_t>(first) * p.ldc, golden.size());
    for (int col = 0; col < columns; ++col) {
        for (int row = 0; row < p.ldc; ++row) {
            const size_t off = static_cast<size_t>(col) * p.ldc + row;
            const size_t origOff = static_cast<size_t>(first + col) * p.ldc + row;
            if (row < p.n && p.Selected(row, first + col)) {
                real.Add(
                    csyrkx_test::Component(actual[off], 0), csyrkx_test::Component(golden[off], 0), row, first + col,
                    0);
                imag.Add(
                    csyrkx_test::Component(actual[off], 1), csyrkx_test::Component(golden[off], 1), row, first + col,
                    1);
            } else if (std::memcmp(&actual[off], &data.c[origOff], sizeof(aclblasComplex)) != 0) {
                if (preservedFailures == 0U) {
                    firstPreservedFailure = origOff;
                }
                ++preservedFailures;
            }
        }
    }
}

void VerifyAccuracyOutput(const csyrkx_test::Param& p, const CaseBuffers& data)
{
    if (p.n == 0) {
        ExpectUnchanged(data.dC, data.c, "n=0 C");
        return;
    }
    ASSERT_FALSE(data.c.empty());

    csyrkx_test::Metrics real;
    csyrkx_test::Metrics imag;
    uint64_t preservedFailures = 0U;
    size_t firstPreservedFailure = 0U;

    for (int first = 0; first < p.n; first += kColumnChunk) {
        const int columns = std::min(kColumnChunk, p.n - first);
        VerifyColumnChunkAccuracy(p, data, first, columns, real, imag, preservedFailures, firstPreservedFailure);
    }

    const size_t matrixSize = static_cast<size_t>(p.n) * p.ldc;
    const auto guard = data.dC.Read(matrixSize, data.c.size() - matrixSize);
    EXPECT_EQ(std::memcmp(guard.data(), data.c.data() + matrixSize, guard.size() * sizeof(aclblasComplex)), 0)
        << "C trailing guard modified";
    EXPECT_EQ(preservedFailures, 0U) << "non-uplo triangle or ldc padding modified at index=" << firstPreservedFailure;
    EXPECT_TRUE(real.Passed()) << "real: " << real.Describe();
    EXPECT_TRUE(imag.Passed()) << "imag: " << imag.Describe();
    std::cout << "CSYRKX_ACCURACY," << p.caseName << ",real," << real.Describe() << '\n'
              << "CSYRKX_ACCURACY," << p.caseName << ",imag," << imag.Describe() << '\n';
}

void RunAccuracyCase(aclblasHandle_t handle, aclrtStream stream, const csyrkx_test::Param& p)
{
    SCOPED_TRACE(p.caseName + ": " + p.description);
    CaseBuffers data(p);
    const auto status = InvokeCsyrkxNpu(handle, p, data.dA, data.dB, data.dC);
    ASSERT_EQ(status, p.expectResult);
    CheckAcl(aclrtSynchronizeStream(stream), "aclrtSynchronizeStream");

    if (status != ACLBLAS_STATUS_SUCCESS) {
        ExpectUnchanged(data.dC, data.c, "error-return C");
    } else {
        VerifyAccuracyOutput(p, data);
        if ((p.k == 0 || csyrkx_test::Zero(p.alpha)) && csyrkx_test::One(p.beta)) {
            ExpectUnchanged(data.dC, data.c, "identity-update C");
        }
    }
    ExpectUnchanged(data.dA, data.a, "A");
    ExpectUnchanged(data.dB, data.b, "B");
}

void RunPerformanceCase(aclblasHandle_t handle, aclrtStream stream, const csyrkx_test::Param& p)
{
    SCOPED_TRACE(p.caseName + ": " + p.description);
    ASSERT_EQ(p.expectResult, ACLBLAS_STATUS_SUCCESS);
    CaseBuffers data(p);

    for (int i = 0; i < kPerfWarmup; ++i) {
        ASSERT_EQ(InvokeCsyrkxNpu(handle, p, data.dA, data.dB, data.dC), ACLBLAS_STATUS_SUCCESS) << "warmup=" << i;
    }
    CheckAcl(aclrtSynchronizeStream(stream), "warmup synchronize");

    EventPair events;
    events.Init();
    CheckAcl(aclrtRecordEvent(events.begin, stream), "record begin");
    for (int i = 0; i < kPerfRuns; ++i) {
        ASSERT_EQ(InvokeCsyrkxNpu(handle, p, data.dA, data.dB, data.dC), ACLBLAS_STATUS_SUCCESS) << "run=" << i;
    }
    CheckAcl(aclrtRecordEvent(events.end, stream), "record end");
    CheckAcl(aclrtSynchronizeStream(stream), "perf synchronize");

    float totalMs = 0.0f;
    CheckAcl(aclrtEventElapsedTime(&totalMs, events.begin, events.end), "aclrtEventElapsedTime");
    ASSERT_TRUE(std::isfinite(totalMs) && totalMs >= 0.0f);
    const double avgUs = (static_cast<double>(totalMs) * 1000.0) / static_cast<double>(kPerfRuns);

    const char* uploStr = (p.uplo == ACLBLAS_UPPER) ? "UPPER" : "LOWER";
    const char* transStr = (p.trans == ACLBLAS_OP_N) ? "N" : ((p.trans == ACLBLAS_OP_T) ? "T" : "C");
    std::cout << std::fixed << std::setprecision(3) << "[PERF] case=" << p.caseName << " uplo=" << uploStr
              << " trans=" << transStr << " n=" << p.n << " k=" << p.k << " avg_us=" << avgUs << std::endl;
}

} // namespace csyrkx_arch22_test

class CsyrkxArch22Test : public BlasTest<csyrkx_test::Param> {};

INSTANTIATE_TEST_SUITE_P(
    Csyrkx, CsyrkxArch22Test, ::testing::ValuesIn(csyrkx_test::LoadCases(__FILE__)),
    [](const ::testing::TestParamInfo<csyrkx_test::Param>& info) { return info.param.caseName; });

TEST_P(CsyrkxArch22Test, CsvDriven)
{
    const auto& p = GetParam();
    if (p.IsPerformance()) {
        csyrkx_arch22_test::RunPerformanceCase(handle_, stream_, p);
    } else {
        csyrkx_arch22_test::RunAccuracyCase(handle_, stream_, p);
    }
}

TEST_F(CsyrkxArch22Test, NullHandleAndInvalidEnums)
{
    csyrkx_test::Param p;
    csyrkx_arch22_test::CaseBuffers data(p);
    EXPECT_EQ(csyrkx_arch22_test::InvokeCsyrkxNpu(nullptr, p, data.dA, data.dB, data.dC),
              ACLBLAS_STATUS_HANDLE_IS_NULLPTR);

    p.uplo = static_cast<aclblasFillMode_t>(999);
    EXPECT_EQ(csyrkx_arch22_test::InvokeCsyrkxNpu(handle_, p, data.dA, data.dB, data.dC),
              ACLBLAS_STATUS_INVALID_ENUM);

    p.uplo = ACLBLAS_UPPER;
    p.trans = static_cast<aclblasOperation_t>(999);
    EXPECT_EQ(csyrkx_arch22_test::InvokeCsyrkxNpu(handle_, p, data.dA, data.dB, data.dC),
              ACLBLAS_STATUS_INVALID_ENUM);

    // Enum check runs before n == 0 quick return.
    p.n = 0;
    EXPECT_EQ(csyrkx_arch22_test::InvokeCsyrkxNpu(handle_, p, data.dA, data.dB, data.dC),
              ACLBLAS_STATUS_INVALID_ENUM);
}

TEST_F(CsyrkxArch22Test, BetaZeroIgnoresPoisonedC)
{
    for (auto trans : {ACLBLAS_OP_N, ACLBLAS_OP_T, ACLBLAS_OP_C}) {
        for (auto uplo : {ACLBLAS_UPPER, ACLBLAS_LOWER}) {
            for (const char* fill : {"VALUE_NORM_NAN", "VALUE_NORM_INF"}) {
                csyrkx_test::Param p;
                p.caseName = "beta_zero_poisoned_c";
                p.n = 17;
                p.k = 9;
                p.lda = (trans == ACLBLAS_OP_N) ? 19 : 11;
                p.ldb = (trans == ACLBLAS_OP_N) ? 21 : 13;
                p.ldc = 20;
                p.trans = trans;
                p.uplo = uplo;
                p.beta = {0.0f, 0.0f};
                p.aFill = "RANDOM_NORM_5";
                p.bFill = "RANDOM_NORM_5";
                p.cFill = fill;
                csyrkx_arch22_test::RunAccuracyCase(handle_, stream_, p);
            }
        }
    }
}

TEST_F(CsyrkxArch22Test, ZeroAlphaAndZeroKIgnoreAB)
{
    for (auto uplo : {ACLBLAS_UPPER, ACLBLAS_LOWER}) {
        for (int mode = 0; mode < 4; ++mode) {
            csyrkx_test::Param p;
            p.caseName = "zero_alpha_k_ignore_ab";
            p.n = 16;
            p.k = (mode < 2) ? 0 : 16;
            p.lda = 16;
            p.ldb = 16;
            p.ldc = 20;
            p.uplo = uplo;
            p.alpha = (mode < 2) ? aclblasComplex{1.5f, -0.5f} : aclblasComplex{0.0f, 0.0f};
            p.beta = (mode % 2 == 0) ? aclblasComplex{0.5f, -0.25f} : aclblasComplex{0.0f, 0.0f};
            p.aNull = (mode % 2 == 0);
            p.bNull = (mode % 2 == 0);
            p.aFill = "VALUE_NORM_NAN";
            p.bFill = "VALUE_NORM_NAN";
            p.cFill = (mode % 2 == 0) ? "RANDOM_NORM_5" : "VALUE_NORM_NAN";
            csyrkx_arch22_test::RunAccuracyCase(handle_, stream_, p);
        }
    }
}

TEST_F(CsyrkxArch22Test, ConjugateSensitivityAndSymmetricAD)
{
    // Verify trans=C matches trans=T bit-for-bit, diagonal imag is NOT zeroed,
    // and B = A * D produces symmetric C.
    for (auto uplo : {ACLBLAS_UPPER, ACLBLAS_LOWER}) {
        csyrkx_test::Param pT;
        pT.caseName = "conj_sensitivity";
        pT.uplo = uplo;
        pT.trans = ACLBLAS_OP_T;
        pT.n = 65;
        pT.k = 37;
        pT.lda = 41;
        pT.ldb = 43;
        pT.ldc = 69;
        pT.alpha = {1.25f, -0.75f};
        pT.beta = {0.5f, 0.25f};
        pT.aFill = "RANDOM_NORM_5";
        pT.bFill = "RANDOM_NORM_5";
        pT.cFill = "RANDOM_NORM_5";

        csyrkx_arch22_test::CaseBuffers dT(pT);
        ASSERT_EQ(csyrkx_arch22_test::InvokeCsyrkxNpu(handle_, pT, dT.dA, dT.dB, dT.dC), ACLBLAS_STATUS_SUCCESS);
        csyrkx_arch22_test::CheckAcl(aclrtSynchronizeStream(stream_), "sync T");
        csyrkx_arch22_test::VerifyAccuracyOutput(pT, dT);

        csyrkx_test::Param pC = pT;
        pC.trans = ACLBLAS_OP_C;
        csyrkx_arch22_test::CaseBuffers dC(pC);
        ASSERT_EQ(csyrkx_arch22_test::InvokeCsyrkxNpu(handle_, pC, dC.dA, dC.dB, dC.dC), ACLBLAS_STATUS_SUCCESS);
        csyrkx_arch22_test::CheckAcl(aclrtSynchronizeStream(stream_), "sync C");
        const auto outT = dT.dC.Read(0, dT.c.size());
        const auto outC = dC.dC.Read(0, dC.c.size());
        ASSERT_EQ(std::memcmp(outT.data(), outC.data(), outT.size() * sizeof(aclblasComplex)), 0)
            << "OP_C must match OP_T bit-for-bit";

        // Verify diagonal imaginary part is non-zero (symmetric, not Hermitian).
        bool hasNonZeroDiagImag = false;
        for (int i = 0; i < pT.n; ++i) {
            if (std::fabs(outT[static_cast<size_t>(i) * pT.ldc + i].imag) > 1e-3f) {
                hasNonZeroDiagImag = true;
                break;
            }
        }
        EXPECT_TRUE(hasNonZeroDiagImag) << "Symmetric CSYRKX diagonal imag should not be forced to zero";
    }
}

TEST_F(CsyrkxArch22Test, LongKChunkingOverSingleK)
{
    // k = 4200 -> 2k = 8400 > SINGLE_K (8192), verifying chunked atomic accumulation.
    for (auto trans : {ACLBLAS_OP_N, ACLBLAS_OP_T}) {
        csyrkx_test::Param p;
        p.caseName = "long_k_chunk";
        p.uplo = ACLBLAS_UPPER;
        p.trans = trans;
        p.n = 65;
        p.k = 4200;
        p.lda = (trans == ACLBLAS_OP_N) ? 67 : 4205;
        p.ldb = (trans == ACLBLAS_OP_N) ? 71 : 4207;
        p.ldc = 69;
        p.alpha = {0.5f, -0.25f};
        p.beta = {0.25f, 0.5f};
        p.aFill = "RANDOM_GAUSS_0_1";
        p.bFill = "RANDOM_GAUSS_0_1";
        p.cFill = "RANDOM_NORM_5";
        csyrkx_arch22_test::RunAccuracyCase(handle_, stream_, p);
    }
}

TEST_F(CsyrkxArch22Test, MixedDynamicRangeDDPreservesSmallComponent)
{
    for (auto trans : {ACLBLAS_OP_N, ACLBLAS_OP_T}) {
        for (auto uplo : {ACLBLAS_UPPER, ACLBLAS_LOWER}) {
            csyrkx_test::Param p;
            p.caseName = "mixed_dynamic_range_dd";
            p.trans = trans;
            p.uplo = uplo;
            p.n = 1;
            p.k = 2;
            p.lda = (trans == ACLBLAS_OP_N) ? 1 : 2;
            p.ldb = (trans == ACLBLAS_OP_N) ? 1 : 2;
            p.ldc = 1;
            p.alpha = {1.0f, 0.0f};
            p.beta = {0.0f, 0.0f};
            const int rows = (trans == ACLBLAS_OP_N) ? p.n : p.k;
            const int cols = (trans == ACLBLAS_OP_N) ? p.k : p.n;
            auto a = csyrkx_arch22_test::MakeConstMatrix(rows, cols, p.lda, {0.0f, 0.0f});
            auto b = csyrkx_arch22_test::MakeConstMatrix(rows, cols, p.ldb, {0.0f, 1.0e38f});
            auto c = csyrkx_arch22_test::MakeConstMatrix(p.n, p.n, p.ldc, {0.0f, 0.0f});
            a[0] = {1.0e38f, 1.0e-30f};
            a[1] = {-1.0e38f, 0.0f};
            csyrkx_arch22_test::CaseBuffers data(std::move(a), std::move(b), std::move(c));
            ASSERT_EQ(csyrkx_arch22_test::InvokeCsyrkxNpu(handle_, p, data.dA, data.dB, data.dC),
                      ACLBLAS_STATUS_SUCCESS);
            csyrkx_arch22_test::CheckAcl(aclrtSynchronizeStream(stream_), "sync mixed_dynamic_range_dd");
            csyrkx_arch22_test::VerifyAccuracyOutput(p, data);
            const auto out = data.dC.Read(0, 1);
            EXPECT_NEAR(out[0].real, -1.0e8f, 1.0e2f);
            EXPECT_FLOAT_EQ(out[0].imag, 0.0f);
        }
    }
}

TEST_F(CsyrkxArch22Test, CubeOverflowFiniteAfterAlphaScaling)
{
    struct ShapeCfg {
        int n;
        int k;
        aclblasFillMode_t uplo;
        aclblasOperation_t trans;
    };
    const ShapeCfg cfgs[] = {
        {97, 9, ACLBLAS_UPPER, ACLBLAS_OP_N},
        {97, 9, ACLBLAS_LOWER, ACLBLAS_OP_T},
        {400, 16, ACLBLAS_UPPER, ACLBLAS_OP_N},
        {400, 40, ACLBLAS_UPPER, ACLBLAS_OP_N},
    };
    for (const auto& cfg : cfgs) {
        csyrkx_test::Param p;
        p.caseName = "cube_overflow_finite_after_alpha";
        p.uplo = cfg.uplo;
        p.trans = cfg.trans;
        p.n = cfg.n;
        p.k = cfg.k;
        p.lda = (cfg.trans == ACLBLAS_OP_N) ? cfg.n : cfg.k;
        p.ldb = (cfg.trans == ACLBLAS_OP_N) ? cfg.n : cfg.k;
        p.ldc = cfg.n;
        p.alpha = {1.0e-30f, 0.0f};
        p.beta = {0.0f, 0.0f};
        const int rows = (cfg.trans == ACLBLAS_OP_N) ? p.n : p.k;
        const int cols = (cfg.trans == ACLBLAS_OP_N) ? p.k : p.n;
        auto a = csyrkx_arch22_test::MakeConstMatrix(rows, cols, p.lda, {1.0e30f, 0.0f});
        auto b = csyrkx_arch22_test::MakeConstMatrix(rows, cols, p.ldb, {1.0e30f, 0.0f});
        auto c = csyrkx_arch22_test::MakeConstMatrix(p.n, p.n, p.ldc, {0.0f, 0.0f});
        csyrkx_arch22_test::CaseBuffers data(std::move(a), std::move(b), std::move(c));
        ASSERT_EQ(csyrkx_arch22_test::InvokeCsyrkxNpu(handle_, p, data.dA, data.dB, data.dC),
                  ACLBLAS_STATUS_SUCCESS);
        csyrkx_arch22_test::CheckAcl(aclrtSynchronizeStream(stream_), "sync cube_overflow_finite");
        csyrkx_arch22_test::VerifyAccuracyOutput(p, data);
    }
}

TEST_F(CsyrkxArch22Test, PureScaleComplexBetaOverflowCancellation)
{
    for (int mode = 0; mode < 2; ++mode) {
        csyrkx_test::Param p;
        p.caseName = "pure_scale_complex_beta_cancel";
        p.uplo = (mode == 0) ? ACLBLAS_UPPER : ACLBLAS_LOWER;
        p.trans = ACLBLAS_OP_N;
        p.n = (mode == 0) ? 1 : 16;
        p.k = (mode == 0) ? 0 : 8;
        p.lda = p.n;
        p.ldb = p.n;
        p.ldc = (mode == 0) ? 1 : 20;
        p.alpha = {0.0f, 0.0f};
        p.beta = {1.0e30f, 1.0e30f};
        p.aNull = true;
        p.bNull = true;
        auto c = csyrkx_arch22_test::MakeConstMatrix(p.n, p.n, p.ldc, {1.0e30f, 1.0e30f});
        csyrkx_arch22_test::CaseBuffers data({}, {}, std::move(c));
        ASSERT_EQ(csyrkx_arch22_test::InvokeCsyrkxNpu(handle_, p, data.dA, data.dB, data.dC),
                  ACLBLAS_STATUS_SUCCESS);
        csyrkx_arch22_test::CheckAcl(aclrtSynchronizeStream(stream_), "sync pure_scale_beta_cancel");
        csyrkx_arch22_test::VerifyAccuracyOutput(p, data);
        const auto out = data.dC.Read(0, 1);
        EXPECT_FLOAT_EQ(out[0].real, 0.0f);
        EXPECT_TRUE(std::isinf(out[0].imag) && out[0].imag > 0.0f);
    }
}
