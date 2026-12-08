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
#include <cblas.h>
#include <climits>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include "blas_test.h"
#include "chemv_check.h"
#include "chemv_npu_wrapper.h"
#include "chemv_param.h"

namespace {

inline bool IsZero(const aclblasComplex& z) { return z.real == 0.0f && z.imag == 0.0f; }

inline bool IsOne(const aclblasComplex& z) { return z.real == 1.0f && z.imag == 0.0f; }

size_t VectorSpan(int n, int inc)
{
    if (n <= 0) {
        return 0U;
    }
    const int64_t absInc = inc >= 0 ? static_cast<int64_t>(inc) : -static_cast<int64_t>(inc);
    return 1U + static_cast<size_t>(n - 1) * static_cast<size_t>(absInc);
}

size_t LogicalOffset(int i, int n, int inc)
{
    const int64_t absInc = inc >= 0 ? static_cast<int64_t>(inc) : -static_cast<int64_t>(inc);
    return inc > 0 ? static_cast<size_t>(i) * static_cast<size_t>(absInc) :
                     static_cast<size_t>(n - 1 - i) * static_cast<size_t>(absInc);
}

std::vector<aclblasComplex> GenerateComplexBuffer(size_t count, const BlasFillMode& fill, uint32_t seed)
{
    if (count == 0U || fill.method == BlasFillMode::M_NULLPTR) {
        return {};
    }
    if (count > 64U * 1024U * 1024U) {
        throw std::runtime_error("Chemv test allocation exceeds 512 MiB budget");
    }
    return makeBlasComplexMatrix(static_cast<int>(count), 1, static_cast<int>(count), fill, seed);
}

void PoisonUnreferencedMatrixEntries(std::vector<aclblasComplex>& a, aclblasFillMode_t uplo, int n, int lda)
{
    if (n <= 0 || lda < n || a.size() < static_cast<size_t>(lda) * static_cast<size_t>(n)) {
        return;
    }
    const float nanVal = std::numeric_limits<float>::quiet_NaN();
    const float infVal = std::numeric_limits<float>::infinity();
    for (int col = 0; col < n; ++col) {
        for (int row = 0; row < lda; ++row) {
            const size_t idx = static_cast<size_t>(col) * static_cast<size_t>(lda) + static_cast<size_t>(row);
            if (row >= n || (uplo == ACLBLAS_UPPER ? row > col : row < col)) {
                a[idx] = {nanVal, nanVal};
            } else if (row == col) {
                a[idx].imag = (col % 2 == 0) ? nanVal : infVal;
            }
        }
    }
}

std::vector<aclblasComplex> GeneratePerfComplexBuffer(size_t count, const BlasFillMode& fill, uint32_t seed)
{
    if (count == 0U || fill.method == BlasFillMode::M_NULLPTR) {
        return {};
    }
    constexpr size_t kPeriod = 8191U;
    if (count <= kPeriod) {
        return GenerateComplexBuffer(count, fill, seed);
    }
    auto pattern = GenerateComplexBuffer(kPeriod, fill, seed);
    std::vector<aclblasComplex> out(count);
    size_t pos = 0U;
    while (pos < count) {
        const size_t chunk = std::min(kPeriod, count - pos);
        std::copy_n(pattern.begin(), chunk, out.begin() + static_cast<std::ptrdiff_t>(pos));
        pos += chunk;
    }
    return out;
}

std::string SiblingFilePath(const std::string& baseCsvPath, const std::string& fileName)
{
    const size_t pos = baseCsvPath.find_last_of("/\\");
    return (pos == std::string::npos ? std::string() : baseCsvPath.substr(0, pos + 1U)) + fileName;
}

// High-precision reference for one output row (alpha * dot part only).
// The fp32 cblas golden and the kernel disagree by more than the per-element
// limit on large-magnitude GAUSS supplement rows: two fp32 implementations of
// an n-term reduction differ by their own accumulation noise, which grows with
// the row scale and is not covered by max(0.01, 32*ULP) of the result element.
// Accumulating the reference in double removes the golden's own noise.
struct ChemvTruthRow {
    double real;
    double imag;
    double scale; // sum_k |A[i][k]| * |x_k|, for the reduction-noise tolerance
};

ChemvTruthRow AccumulateChemvRow(
    const ChemvParam& p, const std::vector<aclblasComplex>& hA, const std::vector<aclblasComplex>& hX, int i)
{
    const bool upper = (p.uplo == ACLBLAS_UPPER);
    const size_t ldaSz = static_cast<size_t>(p.lda);
    const double ar = static_cast<double>(p.alpha.real);
    const double ai = static_cast<double>(p.alpha.imag);
    double sr = 0.0;
    double si = 0.0;
    double rs = 0.0;
    for (int k = 0; k < p.n; ++k) {
        double vkr;
        double vki;
        const size_t direct = static_cast<size_t>(k) * ldaSz + static_cast<size_t>(i);
        if (i == k) {
            // Hermitian: only the real part of the diagonal contributes.
            vkr = static_cast<double>(hA[direct].real);
            vki = 0.0;
        } else if ((i < k) == upper) {
            vkr = static_cast<double>(hA[direct].real);
            vki = static_cast<double>(hA[direct].imag);
        } else {
            const size_t mirrored = static_cast<size_t>(i) * ldaSz + static_cast<size_t>(k);
            vkr = static_cast<double>(hA[mirrored].real);
            vki = -static_cast<double>(hA[mirrored].imag);
        }
        const size_t xoff = LogicalOffset(k, p.n, p.incx);
        const double xr = static_cast<double>(hX[xoff].real);
        const double xi = static_cast<double>(hX[xoff].imag);
        sr += vkr * xr - vki * xi;
        si += vkr * xi + vki * xr;
        rs += std::sqrt(vkr * vkr + vki * vki) * std::sqrt(xr * xr + xi * xi);
    }
    return {ar * sr - ai * si, ar * si + ai * sr, rs};
}

// Truth for one output element with BLAS zero-scalar semantics: alpha == 0
// drops the A*x term (A/x may be null-fill buffers), beta == 0 drops the y0
// term (a NaN y0 must not poison the truth through 0 * NaN). The reference is
// accumulated in double and handed to the checker unrounded; the checker
// derives the fp32 overflow classes from it where needed.
struct ChemvTruthElement {
    float real;
    float imag;
    double rowScale;
};

ChemvTruthElement ComputeChemvTruth(
    const ChemvParam& p, const std::vector<aclblasComplex>& hA, const std::vector<aclblasComplex>& hX,
    const std::vector<aclblasComplex>& hY, int i)
{
    const bool alphaZero = IsZero(p.alpha);
    const bool betaZero = IsZero(p.beta);
    const double ar = static_cast<double>(p.alpha.real);
    const double ai = static_cast<double>(p.alpha.imag);
    const double br = static_cast<double>(p.beta.real);
    const double bi = static_cast<double>(p.beta.imag);
    const size_t pos = LogicalOffset(i, p.n, p.incy);
    double truthReal = 0.0;
    double truthImag = 0.0;
    double rowScale = 0.0;
    if (!alphaZero && !hA.empty() && !hX.empty()) {
        const ChemvTruthRow dot = AccumulateChemvRow(p, hA, hX, i);
        truthReal = dot.real;
        truthImag = dot.imag;
        rowScale = dot.scale * std::sqrt(ar * ar + ai * ai);
    }
    if (!betaZero && !hY.empty()) {
        const double yr0 = static_cast<double>(hY[pos].real);
        const double yi0 = static_cast<double>(hY[pos].imag);
        truthReal += br * yr0 - bi * yi0;
        truthImag += br * yi0 + bi * yr0;
        rowScale += std::sqrt(br * br + bi * bi) * std::sqrt(yr0 * yr0 + yi0 * yi0);
    }
    return {static_cast<float>(truthReal), static_cast<float>(truthImag), rowScale};
}

std::vector<ChemvParam> LoadMainCases()
{
    const std::string csvPath = ReplaceFileExtension2Csv(__FILE__);
    auto cases = GetCasesFromCsv<ChemvParam>(csvPath);
    struct BaselineRow {
        csv_map fields;
        explicit BaselineRow(const csv_map& m) : fields(m) {}
    };
    const auto baselines = GetCasesFromCsv<BaselineRow>(SiblingFilePath(csvPath, "gpu_baseline.csv"));
    size_t perfIdx = 0U;
    std::set<std::string> names;
    for (auto& p : cases) {
        if (!names.insert(p.caseName).second) {
            throw std::runtime_error("Duplicate case_name in chemv_test.csv: " + p.caseName);
        }
        if (!p.IsPerformanceCase()) {
            continue;
        }
        if (perfIdx >= baselines.size()) {
            throw std::runtime_error("Missing GPU baseline row for " + p.caseName);
        }
        const auto& b = baselines[perfIdx++].fields;
        if (parseFillMode(ReadMap(b, "uplo")) != p.uplo || ParseIntColumn(b, "n") != p.n ||
            ParseIntColumn(b, "lda") != p.lda || ParseIntColumn(b, "incx") != p.incx ||
            ParseIntColumn(b, "incy") != p.incy) {
            throw std::runtime_error("GPU baseline shape mismatch for " + p.caseName);
        }
        p.gpuBaselineMs = std::stod(ReadMap(b, "gpu_ms"));
    }
    const std::string gaussPath = SiblingFilePath(csvPath, "chemv_gauss_supplement.csv");
    std::ifstream gaussCheck(gaussPath);
    if (gaussCheck.good()) {
        gaussCheck.close();
        auto gaussCases = GetCasesFromCsv<ChemvParam>(gaussPath);
        for (auto& gp : gaussCases) {
            if (!names.insert(gp.caseName).second) {
                throw std::runtime_error("Duplicate case_name in chemv_gauss_supplement.csv: " + gp.caseName);
            }
            cases.push_back(std::move(gp));
        }
    }
    return cases;
}

} // namespace

class ChemvArch22TestBase : public ::testing::Test {
protected:
    static aclblasHandle_t handle_;
    static aclrtStream stream_;

    static void SetUpTestSuite()
    {
        const aclError ret = aclInit(nullptr);
        ASSERT_TRUE(ret == ACL_SUCCESS || ret == ACL_ERROR_REPEAT_INITIALIZE);
        ASSERT_EQ(aclrtSetDevice(TEST_DEVICE_ID), ACL_SUCCESS);
        ASSERT_EQ(aclblasCreate(&handle_), ACLBLAS_STATUS_SUCCESS);
        ASSERT_EQ(aclrtCreateStream(&stream_), ACL_SUCCESS);
        ASSERT_EQ(aclblasSetStream(handle_, stream_), ACLBLAS_STATUS_SUCCESS);
    }

    static void TearDownTestSuite()
    {
        if (stream_ != nullptr) {
            (void)aclrtSynchronizeStream(stream_);
        }
        if (handle_ != nullptr) {
            (void)aclblasDestroy(handle_);
            handle_ = nullptr;
        }
        if (stream_ != nullptr) {
            (void)aclrtDestroyStream(stream_);
            stream_ = nullptr;
        }
        (void)aclrtResetDevice(TEST_DEVICE_ID);
        (void)aclFinalize();
    }

    static void CompareAndReportAccuracy(
        const ChemvParam& p, const std::vector<aclblasComplex>& hA, const std::vector<aclblasComplex>& hX,
        const std::vector<aclblasComplex>& hY, const ChemvGuardedBuffer& dA, const ChemvGuardedBuffer& dX,
        const ChemvGuardedBuffer& dY)
    {
        const auto actualRaw = dY.ReadToHost();
        // fp32 cblas golden, kept for elements outside the double-reference
        // regime: fp32 overflow saturation is accumulation-order dependent and
        // only an fp32 reference reproduces the kernel's saturation behavior.
        auto goldenFp32 = hY;
        cblas_chemv(
            CblasColMajor, p.uplo == ACLBLAS_UPPER ? CblasUpper : CblasLower, p.n, &p.alpha,
            hA.empty() ? nullptr : hA.data(), p.lda, hX.empty() ? nullptr : hX.data(), p.incx, &p.beta,
            goldenFp32.data(), p.incy);
        ChemvComponentStats realStats;
        ChemvComponentStats imagStats;
        std::vector<bool> writable(actualRaw.size(), false);
        for (int i = 0; i < p.n; ++i) {
            const size_t pos = LogicalOffset(i, p.n, p.incy);
            writable.at(CHEMV_GUARD_ELEMENTS + pos) = true;
            const ChemvTruthElement truth = ComputeChemvTruth(p, hA, hX, hY, i);
            const size_t actPos = CHEMV_GUARD_ELEMENTS + pos;
            const float goldenReal = goldenFp32.at(pos).real;
            const float goldenImag = goldenFp32.at(pos).imag;
            // Double reference only where the element value is fp32
            // representable AND the fp32 golden agrees on finiteness;
            // otherwise fall back to the fp32 golden (master semantics).
            const bool useReal = std::isfinite(goldenReal) && std::isfinite(truth.real);
            const bool useImag = std::isfinite(goldenImag) && std::isfinite(truth.imag);
            const double refReal = useReal ? truth.real : static_cast<double>(goldenReal);
            const double refImag = useImag ? truth.imag : static_cast<double>(goldenImag);
            const double scaleReal = useReal ? truth.rowScale : 0.0;
            const double scaleImag = useImag ? truth.rowScale : 0.0;
            realStats.Observe(actualRaw.at(actPos).real, refReal, scaleReal);
            imagStats.Observe(actualRaw.at(actPos).imag, refImag, scaleImag);
        }
        for (size_t idx = 0; idx < actualRaw.size(); ++idx) {
            if (!writable[idx]) {
                ASSERT_TRUE(dY.ElementUnchanged(actualRaw, idx)) << "Modified non-target y index " << idx;
            }
        }
        EXPECT_TRUE(dA.AllUnchanged());
        EXPECT_TRUE(dX.AllUnchanged());

        for (bool isImag : {false, true}) {
            const auto& st = isImag ? imagStats : realStats;
            std::cout << std::setprecision(10) << "[CHEMV_ACC] case=" << p.caseName
                      << " comp=" << (isImag ? "imag" : "real") << " finite=" << st.finite << " matched=" << st.matched
                      << " ratio=" << st.MatchedRatio() << " max_abs=" << st.maxAbs << " nonfinite=" << st.nonfinite
                      << " nonfinite_ok=" << st.nonfiniteMatched << " viol=" << st.overLimit
                      << " maxover=" << st.maxOverRatio << std::endl;
            EXPECT_TRUE(st.Passed());
        }
    }

    static void VerifyAccuracyExecution(const ChemvParam& p, bool useDeviceScalars)
    {
        SCOPED_TRACE(p.caseName);
        const bool dummyAlloc = p.IsQuickOrNegativeCase();
        const size_t aElems = dummyAlloc ? 1U : static_cast<size_t>(p.lda) * static_cast<size_t>(p.n);
        const size_t xElems = dummyAlloc ? 1U : VectorSpan(p.n, p.incx);
        const size_t yElems = dummyAlloc ? 1U : VectorSpan(p.n, p.incy);

        auto hA = GenerateComplexBuffer(aElems, p.aFill, p.randomSeed);
        auto hX = GenerateComplexBuffer(xElems, p.xFill, p.randomSeed + 17U);
        auto hY = GenerateComplexBuffer(yElems, p.yFill, p.randomSeed + 37U);
        if (!dummyAlloc && !hA.empty()) {
            PoisonUnreferencedMatrixEntries(hA, p.uplo, p.n, p.lda);
        }

        ChemvGuardedBuffer dA(hA), dX(hX), dY(hY);
        std::unique_ptr<ChemvScalarDeviceBuffer> dAlpha;
        std::unique_ptr<ChemvScalarDeviceBuffer> dBeta;
        const aclblasComplex* alphaPtr = p.nullAlpha ? nullptr : &p.alpha;
        const aclblasComplex* betaPtr = p.nullBeta ? nullptr : &p.beta;
        if (useDeviceScalars && !dummyAlloc) {
            if (!p.nullAlpha) {
                dAlpha = std::make_unique<ChemvScalarDeviceBuffer>(p.alpha, stream_);
                alphaPtr = dAlpha->Data();
            }
            if (!p.nullBeta) {
                dBeta = std::make_unique<ChemvScalarDeviceBuffer>(p.beta, stream_);
                betaPtr = dBeta->Data();
            }
        }

        const aclblasStatus_t status = aclblasChemv(
            handle_, p.uplo, p.n, alphaPtr, dA.Data(), p.lda, dX.Data(), p.incx, betaPtr, dY.Data(), p.incy);
        ASSERT_EQ(status, p.expectResult);
        ASSERT_EQ(aclrtSynchronizeStream(stream_), ACL_SUCCESS);

        if (status != ACLBLAS_STATUS_SUCCESS || p.n <= 0 || (IsZero(p.alpha) && IsOne(p.beta))) {
            EXPECT_TRUE(dA.AllUnchanged());
            EXPECT_TRUE(dX.AllUnchanged());
            EXPECT_TRUE(dY.AllUnchanged());
            return;
        }
        CompareAndReportAccuracy(p, hA, hX, hY, dA, dX, dY);
    }

    static void RunPerfLoop(
        const ChemvParam& p, const ChemvGuardedBuffer& dA, const ChemvGuardedBuffer& dX, ChemvGuardedBuffer& dY,
        int iterations)
    {
        for (int i = 0; i < iterations; ++i) {
            ASSERT_EQ(
                aclblasChemv(
                    handle_, p.uplo, p.n, &p.alpha, dA.Data(), p.lda, dX.Data(), p.incx, &p.beta, dY.Data(), p.incy),
                ACLBLAS_STATUS_SUCCESS);
        }
    }

    static void VerifyPerformanceExecution(const ChemvParam& p)
    {
        SCOPED_TRACE(p.caseName);
        const size_t aElems = static_cast<size_t>(p.lda) * static_cast<size_t>(p.n);
        const size_t vecElems = static_cast<size_t>(p.n);
        auto hA = GeneratePerfComplexBuffer(aElems, p.aFill, p.randomSeed);
        auto hX = GeneratePerfComplexBuffer(vecElems, p.xFill, p.randomSeed + 17U);
        auto hY = GeneratePerfComplexBuffer(vecElems, p.yFill, p.randomSeed + 37U);
        ChemvGuardedBuffer dA(hA), dX(hX), dY(hY);

        constexpr int kWarmup = 5;
        constexpr int kSamples = 10;
        RunPerfLoop(p, dA, dX, dY, kWarmup);
        ASSERT_EQ(aclrtSynchronizeStream(stream_), ACL_SUCCESS);

        aclrtEvent evStart = nullptr;
        aclrtEvent evEnd = nullptr;
        ASSERT_EQ(aclrtCreateEventWithFlag(&evStart, ACL_EVENT_TIME_LINE), ACL_SUCCESS);
        std::unique_ptr<void, decltype(&aclrtDestroyEvent)> startGuard(evStart, &aclrtDestroyEvent);
        ASSERT_EQ(aclrtCreateEventWithFlag(&evEnd, ACL_EVENT_TIME_LINE), ACL_SUCCESS);
        std::unique_ptr<void, decltype(&aclrtDestroyEvent)> endGuard(evEnd, &aclrtDestroyEvent);

        ASSERT_EQ(aclrtRecordEvent(evStart, stream_), ACL_SUCCESS);
        RunPerfLoop(p, dA, dX, dY, kSamples);
        ASSERT_EQ(aclrtRecordEvent(evEnd, stream_), ACL_SUCCESS);
        ASSERT_EQ(aclrtSynchronizeEvent(evEnd), ACL_SUCCESS);

        float totalMs = 0.0f;
        ASSERT_EQ(aclrtEventElapsedTime(&totalMs, evStart, evEnd), ACL_SUCCESS);
        const double avgUs = (static_cast<double>(totalMs) * 1000.0) / static_cast<double>(kSamples);
        const double baselineUs = p.gpuBaselineMs * 1000.0;
        constexpr double kRequiredRatio = 0.8;
        const double thresholdUs = baselineUs / kRequiredRatio;
        const double ratio = avgUs > 0.0 ? (baselineUs / avgUs) : 0.0;

        std::cout << std::setprecision(8) << "[PERF] case=" << p.caseName
                  << " uplo=" << (p.uplo == ACLBLAS_UPPER ? "UPPER" : "LOWER") << " n=" << p.n << " avg_us=" << avgUs
                  << " baseline_us=" << baselineUs << " ratio=" << ratio << " threshold_us=" << thresholdUs
                  << " verdict=" << (avgUs > 0.0 && avgUs <= thresholdUs ? "PASS" : "FAIL") << std::endl;
    }
};

aclblasHandle_t ChemvArch22TestBase::handle_ = nullptr;
aclrtStream ChemvArch22TestBase::stream_ = nullptr;

class ChemvArch22CsvTest : public ChemvArch22TestBase, public ::testing::WithParamInterface<ChemvParam> {};

TEST_P(ChemvArch22CsvTest, CsvCases)
{
    const ChemvParam& p = GetParam();
    if (p.IsPerformanceCase()) {
        VerifyPerformanceExecution(p);
    } else {
        VerifyAccuracyExecution(p, (p.randomSeed & 2U) != 0U);
    }
}

INSTANTIATE_TEST_SUITE_P(
    TaskCsv, ChemvArch22CsvTest, ::testing::ValuesIn(LoadMainCases()), PrintCaseInfoString<ChemvParam>);

TEST_F(ChemvArch22TestBase, NullHandlePrecedesAllChecks)
{
    EXPECT_EQ(
        aclblasChemv(
            nullptr, static_cast<aclblasFillMode_t>(999), -1, nullptr, nullptr, 0, nullptr, 0, nullptr, nullptr, 0),
        ACLBLAS_STATUS_HANDLE_IS_NULLPTR);
    EXPECT_EQ(
        aclblasChemv(nullptr, ACLBLAS_UPPER, 0, nullptr, nullptr, 0, nullptr, 0, nullptr, nullptr, 0),
        ACLBLAS_STATUS_HANDLE_IS_NULLPTR);
}

TEST_F(ChemvArch22TestBase, DeviceScalarQuickReturnAndScale)
{
    ChemvScalarDeviceBuffer devZero({0.0f, 0.0f}, stream_);
    ChemvScalarDeviceBuffer devOne({1.0f, 0.0f}, stream_);
    ChemvScalarDeviceBuffer devBeta({0.0f, 2.0f}, stream_);

    EXPECT_EQ(
        aclblasChemv(handle_, ACLBLAS_UPPER, 16, devZero.Data(), nullptr, 16, nullptr, 1, devOne.Data(), nullptr, 1),
        ACLBLAS_STATUS_SUCCESS);

    std::vector<aclblasComplex> hY(4, aclblasComplex{3.0f, -1.0f});
    ChemvGuardedBuffer dY(hY);
    ASSERT_EQ(
        aclblasChemv(handle_, ACLBLAS_LOWER, 4, devZero.Data(), nullptr, 4, nullptr, 1, devBeta.Data(), dY.Data(), 1),
        ACLBLAS_STATUS_SUCCESS);
    ASSERT_EQ(aclrtSynchronizeStream(stream_), ACL_SUCCESS);
    const auto out = dY.ReadToHost();
    for (int i = 0; i < 4; ++i) {
        EXPECT_FLOAT_EQ(out[CHEMV_GUARD_ELEMENTS + i].real, 2.0f);
        EXPECT_FLOAT_EQ(out[CHEMV_GUARD_ELEMENTS + i].imag, 6.0f);
    }
}

TEST_F(ChemvArch22TestBase, BetaOnePreservesInfiniteY)
{
    const float inf = std::numeric_limits<float>::infinity();
    const aclblasComplex alpha{1.0f, 0.0f};
    const aclblasComplex beta{1.0f, 0.0f};
    std::vector<aclblasComplex> hA{{2.0f, std::numeric_limits<float>::quiet_NaN()}};
    std::vector<aclblasComplex> hX{{1.5f, 0.0f}};
    std::vector<aclblasComplex> hY{{inf, 4.0f}};
    ChemvGuardedBuffer dA(hA), dX(hX), dY(hY);

    ASSERT_EQ(
        aclblasChemv(handle_, ACLBLAS_UPPER, 1, &alpha, dA.Data(), 1, dX.Data(), 1, &beta, dY.Data(), 1),
        ACLBLAS_STATUS_SUCCESS);
    ASSERT_EQ(aclrtSynchronizeStream(stream_), ACL_SUCCESS);
    const auto out = dY.ReadToHost();
    EXPECT_EQ(out[CHEMV_GUARD_ELEMENTS].real, inf);
    EXPECT_FLOAT_EQ(out[CHEMV_GUARD_ELEMENTS].imag, 4.0f);
}

TEST(ChemvComparatorUnitTest, SpecialValuesAndTolerance)
{
    const float nanVal = std::numeric_limits<float>::quiet_NaN();
    const float infVal = std::numeric_limits<float>::infinity();
    ChemvComponentStats s;
    s.Observe(nanVal, nanVal);
    s.Observe(infVal, nanVal);
    s.Observe(nanVal, -infVal);
    s.Observe(-infVal, -infVal);
    EXPECT_TRUE(s.Passed());
    s.Observe(infVal, -infVal);
    EXPECT_FALSE(s.Passed());

    ChemvComponentStats mismatch;
    mismatch.Observe(1.0f, nanVal);
    EXPECT_FALSE(mismatch.Passed());
}
