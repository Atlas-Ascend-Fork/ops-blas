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
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "blas_test.h"
#include "cblas_compat.h"
#include "csv_loader.h"
#include "fill.h"
#include "host_scalar_utils.h"
#include "mixed_tolerance.h"
#include "ssyrkx_golden.h"
#include "ssyrkx_npu_wrapper.h"
#include "ssyrkx_param.h"
#include "verify.h"

class SsyrkxTest : public BlasTest<SsyrkxParam> {};

namespace {

bool IsPerfCase(const std::string& caseName)
{
    return caseName.rfind("TC_PF_", 0) == 0;
}

int GoldenThreadCount()
{
    static const int cached = [] {
        unsigned int hw = std::thread::hardware_concurrency();
        if (hw == 0U) {
            return 1;
        }
        return static_cast<int>(std::min<unsigned int>(hw, 32U));
    }();
    return cached;
}

void FillPerfColumnsRange(
    float* buf, int rows, int ld, int cBegin, int cEnd,
    bool isGauss, float v1, float v2, uint32_t seed)
{
    std::mt19937 rng(seed);
    std::normal_distribution<float> gaussDist(0.0f, (v2 > 0.0f) ? v2 : v1);
    std::uniform_real_distribution<float> unifDist(-v1, v1);
    for (int j = cBegin; j < cEnd; ++j) {
        float* colPtr = buf + static_cast<size_t>(j) * static_cast<size_t>(ld);
        for (int i = 0; i < rows; ++i) {
            colPtr[i] = isGauss ? gaussDist(rng) : unifDist(rng);
        }
    }
}

// Multi-threaded host buffer fill for large TC_PF_* performance cases so CPU RNG
// does not stall for >1s between NPU cases while preserving the exact fill distribution.
std::vector<float> MakePerfMatrixParallel(int rows, int cols, int ld, const BlasFillMode& mode, uint32_t seed)
{
    const size_t total = static_cast<size_t>(ld) * static_cast<size_t>(cols);
    if (total < 65536U || (mode.method != BlasFillMode::M_RANDOM && mode.method != BlasFillMode::M_GAUSS)) {
        return makeBlasMatrix(rows, cols, ld, mode, seed);
    }
    std::vector<float> buf(total, 0.0f);
    const bool isGauss = (mode.method == BlasFillMode::M_GAUSS);
    constexpr int kMaxFillThreads = 16;
    const int chunk = std::max(1, (cols + kMaxFillThreads - 1) / kMaxFillThreads);
    std::vector<std::thread> threads;
    threads.reserve(static_cast<size_t>(kMaxFillThreads));
    int t = 0;
    for (int cBegin = 0; cBegin < cols; cBegin += chunk) {
        const int cEnd = std::min(cols, cBegin + chunk);
        const uint32_t tSeed = seed + static_cast<uint32_t>(t) * 2654435761U;
        ++t;
        threads.emplace_back(
            FillPerfColumnsRange, buf.data(), rows, ld, cBegin, cEnd, isGauss, mode.val1, mode.val2, tSeed);
    }
    for (auto& th : threads) {
        th.join();
    }
    return buf;
}

void ScaleGoldenTriangle(
    aclblasFillMode_t uplo, int n, float beta, int ldc,
    const std::vector<float>& originalC, std::vector<float>& goldenC)
{
    if (beta == 1.0f) {
        return;
    }
    const double betaD = static_cast<double>(beta);
    for (int j = 0; j < n; ++j) {
        const int rBegin = (uplo == ACLBLAS_UPPER) ? 0 : j;
        const int rEnd = (uplo == ACLBLAS_UPPER) ? (j + 1) : n;
        for (int i = rBegin; i < rEnd; ++i) {
            const size_t idx = static_cast<size_t>(j) * static_cast<size_t>(ldc) + static_cast<size_t>(i);
            goldenC[idx] = (beta == 0.0f) ? 0.0f : static_cast<float>(betaD * static_cast<double>(originalC[idx]));
        }
    }
}

struct GoldenFp64Ctx {
    aclblasFillMode_t uplo;
    bool isTrans;
    int n;
    int k;
    int lda;
    int ldb;
    int ldc;
    float beta;
    double alphaD;
    double betaD;
    CBLAS_TRANSPOSE opA;
    CBLAS_TRANSPOSE opB;
    const double* aD;
    const double* bD;
    const std::vector<float>* originalC;
    std::vector<float>* goldenC;
};

void WritePanelToGolden(
    const GoldenFp64Ctx& ctx, int c0, int cols, int rowStart, int rows, const std::vector<double>& cPanel)
{
    for (int c = 0; c < cols; ++c) {
        const int col = c0 + c;
        const int rLo = (ctx.uplo == ACLBLAS_UPPER) ? 0 : col;
        const int rHi = (ctx.uplo == ACLBLAS_UPPER) ? (col + 1) : ctx.n;
        const size_t colBase = static_cast<size_t>(col) * static_cast<size_t>(ctx.ldc);
        const size_t srcBase = static_cast<size_t>(c) * static_cast<size_t>(rows);
        for (int row = rLo; row < rHi; ++row) {
            const double prod = ctx.alphaD * cPanel[srcBase + static_cast<size_t>(row - rowStart)];
            const double val = (ctx.beta != 0.0f)
                ? (prod + ctx.betaD * static_cast<double>((*ctx.originalC)[colBase + static_cast<size_t>(row)]))
                : prod;
            (*ctx.goldenC)[colBase + static_cast<size_t>(row)] = static_cast<float>(val);
        }
    }
}

void ComputeGoldenColumnRange(const GoldenFp64Ctx& ctx, int colBegin, int colEnd)
{
    constexpr int kPanel = 64;
    for (int c0 = colBegin; c0 < colEnd; c0 += kPanel) {
        const int cols = std::min(kPanel, colEnd - c0);
        const int rowStart = (ctx.uplo == ACLBLAS_UPPER) ? 0 : c0;
        const int rows = (ctx.uplo == ACLBLAS_UPPER) ? std::min(ctx.n, c0 + cols) : (ctx.n - c0);
        std::vector<double> cPanel(static_cast<size_t>(rows) * static_cast<size_t>(cols), 0.0);
        const size_t aOff = ctx.isTrans ? static_cast<size_t>(rowStart) * static_cast<size_t>(ctx.lda)
                                        : static_cast<size_t>(rowStart);
        const size_t bOff = ctx.isTrans ? static_cast<size_t>(c0) * static_cast<size_t>(ctx.ldb)
                                        : static_cast<size_t>(c0);
        cblas_dgemm(
            CblasColMajor, ctx.opA, ctx.opB, rows, cols, ctx.k,
            1.0, ctx.aD + aOff, ctx.lda, ctx.bD + bOff, ctx.ldb,
            0.0, cPanel.data(), rows);
        WritePanelToGolden(ctx, c0, cols, rowStart, rows, cPanel);
    }
}

// Compute FP64 golden per task spec §3.2 item 5 (widen inputs & scalars to float64,
// accumulate in float64 via multi-threaded column-paneled cblas_dgemm, narrow to float32).
void ComputeSsyrkxGoldenFp64(
    aclblasFillMode_t uplo, aclblasOperation_t trans, int n, int k,
    float alpha, const float* A, int lda, const float* B, int ldb,
    float beta, const std::vector<float>& originalC, int ldc,
    std::vector<float>& goldenC)
{
    goldenC = originalC;
    if (n <= 0) {
        return;
    }
    if (k == 0 || alpha == 0.0f) {
        ScaleGoldenTriangle(uplo, n, beta, ldc, originalC, goldenC);
        return;
    }

    const bool isTrans = (trans == ACLBLAS_OP_T || trans == ACLBLAS_OP_C);
    const size_t abCols = static_cast<size_t>(isTrans ? n : k);
    std::vector<double> aD(static_cast<size_t>(lda) * abCols);
    std::vector<double> bD(static_cast<size_t>(ldb) * abCols);
    for (size_t idx = 0; idx < aD.size(); ++idx) {
        aD[idx] = static_cast<double>(A[idx]);
    }
    for (size_t idx = 0; idx < bD.size(); ++idx) {
        bD[idx] = static_cast<double>(B[idx]);
    }

    GoldenFp64Ctx ctx{
        uplo, isTrans, n, k, lda, ldb, ldc, beta,
        static_cast<double>(alpha), static_cast<double>(beta),
        isTrans ? CblasTrans : CblasNoTrans, isTrans ? CblasNoTrans : CblasTrans,
        aD.data(), bD.data(), &originalC, &goldenC};

    const bool useMt = (static_cast<uint64_t>(n) * static_cast<uint64_t>(n) * static_cast<uint64_t>(k) >= 2000000ULL);
    const int numThreads = useMt ? std::max(1, std::min(GoldenThreadCount(), n)) : 1;
    if (numThreads <= 1) {
        ComputeGoldenColumnRange(ctx, 0, n);
        return;
    }
    std::vector<std::thread> threads;
    threads.reserve(static_cast<size_t>(numThreads));
    for (int t = 0; t < numThreads; ++t) {
        const int colBegin = (n * t) / numThreads;
        const int colEnd = (n * (t + 1)) / numThreads;
        threads.emplace_back(ComputeGoldenColumnRange, std::cref(ctx), colBegin, colEnd);
    }
    for (auto& th : threads) {
        th.join();
    }
}

bool NonFiniteMatch(float actual, float golden)
{
    if (std::isfinite(actual) || std::isfinite(golden)) {
        return false;
    }
    if (std::isnan(actual) || std::isnan(golden)) {
        return true;
    }
    return std::signbit(actual) == std::signbit(golden);
}

struct VerifyStats {
    uint64_t finiteCount = 0;
    uint64_t matchedCount = 0;
    uint64_t nonFiniteCount = 0;
    uint64_t nonFiniteMatched = 0;
    double maxAbsErr = 0.0;
    double maxPointUlp = 0.0;
    float maxPointActual = 0.0f;
    float maxPointGolden = 0.0f;
    uint64_t preservedViolations = 0;
    int firstPreservedRow = -1;
    int firstPreservedCol = -1;
};

void CheckPreservedPoint(
    float actualVal, float origVal, int row, int col, VerifyStats& st)
{
    if (std::memcmp(&actualVal, &origVal, sizeof(float)) == 0) {
        return;
    }
    if (st.preservedViolations == 0) {
        st.firstPreservedRow = row;
        st.firstPreservedCol = col;
    }
    ++st.preservedViolations;
}

void AccumulateUploPoint(
    const SsyrkxParam& p, const MixedToleranceDefaults& d,
    int row, int col, float outVal, float goldVal, VerifyStats& st)
{
    if (!std::isfinite(outVal) || !std::isfinite(goldVal)) {
        ++st.nonFiniteCount;
        if (NonFiniteMatch(outVal, goldVal)) {
            ++st.nonFiniteMatched;
        } else if (st.nonFiniteCount - st.nonFiniteMatched <= 3) {
            std::cout << "  [nonFiniteDiff] " << p.caseName << " (" << row << "," << col
                      << ") actual=" << outVal << " golden=" << goldVal << std::endl;
        }
        return;
    }
    ++st.finiteCount;
    const double diff = std::abs(static_cast<double>(outVal) - static_cast<double>(goldVal));
    const double goldAbs = std::abs(static_cast<double>(goldVal));
    const double ulp = getUlpsAt(goldAbs, d.mantissaBits, d.emin);
    if (st.finiteCount == 1 || diff > st.maxAbsErr || (diff == st.maxAbsErr && ulp < st.maxPointUlp)) {
        st.maxAbsErr = diff;
        st.maxPointUlp = ulp;
        st.maxPointActual = outVal;
        st.maxPointGolden = goldVal;
    }
    if (diff <= d.atol + d.rtol * goldAbs) {
        ++st.matchedCount;
    }
}

void VerifySsyrkxResult(
    const SsyrkxParam& p, const std::vector<float>& actual,
    const std::vector<float>& golden, const std::vector<float>& original)
{
    const auto d = getMixedToleranceDefaults(ACL_FLOAT);
    VerifyStats st;
    for (int j = 0; j < p.n; ++j) {
        const size_t colBase = static_cast<size_t>(j) * static_cast<size_t>(p.ldc);
        for (int i = 0; i < p.ldc; ++i) {
            const size_t idx = colBase + static_cast<size_t>(i);
            const bool isUplo = (i < p.n) && ((p.uplo == ACLBLAS_UPPER) ? (i <= j) : (i >= j));
            if (!isUplo) {
                CheckPreservedPoint(actual[idx], original[idx], i, j, st);
            } else {
                AccumulateUploPoint(p, d, i, j, actual[idx], golden[idx], st);
            }
        }
    }

    const double matchedRatio =
        (st.finiteCount == 0) ? 1.0 : static_cast<double>(st.matchedCount) / static_cast<double>(st.finiteCount);
    const double maxAbsLimit = std::max(d.maxAbsErrorLimitFixed, 32.0 * st.maxPointUlp);
    const bool uploPassed =
        (matchedRatio >= 0.99) && (st.maxAbsErr <= maxAbsLimit) && (st.nonFiniteCount == st.nonFiniteMatched);

    std::cout << "[" << p.caseName << "] " << (uploPassed ? "PASSED" : "FAILED")
              << " (matchedRatio=" << std::scientific << std::setprecision(4) << matchedRatio
              << " maxAbsErr=" << st.maxAbsErr << " limit=" << maxAbsLimit
              << " at actual=" << st.maxPointActual << " golden=" << st.maxPointGolden
              << " nonFinite=" << st.nonFiniteMatched << "/" << st.nonFiniteCount
              << " preservedViolations=" << st.preservedViolations << ")" << std::endl;

    EXPECT_EQ(st.preservedViolations, 0U)
        << "case=" << p.caseName << " non-uplo/padding modified at row=" << st.firstPreservedRow
        << " col=" << st.firstPreservedCol;
    EXPECT_TRUE(uploPassed)
        << "case=" << p.caseName << " matchedRatio=" << matchedRatio
        << " maxAbsErr=" << st.maxAbsErr << " limit=" << maxAbsLimit
        << " nonFinite=" << st.nonFiniteMatched << "/" << st.nonFiniteCount;
}

void BuildSsyrkxHostGolden(
    int n, int k, int lda, int ldb, int ldc, float alpha, float beta,
    const std::vector<float>& aHost, const std::vector<float>& bHost,
    const std::vector<float>& cInit, std::vector<float>& golden)
{
    golden = cInit;
    for (int i = 0; i < n; ++i) {
        for (int j = i; j < n; ++j) {
            double acc = 0.0;
            for (int t = 0; t < k; ++t) {
                acc += static_cast<double>(aHost[static_cast<size_t>(t) * lda + i]) *
                       static_cast<double>(bHost[static_cast<size_t>(t) * ldb + j]);
            }
            const size_t idx = static_cast<size_t>(j) * ldc + i;
            golden[idx] = static_cast<float>(static_cast<double>(alpha) * acc +
                                             static_cast<double>(beta) * static_cast<double>(cInit[idx]));
        }
    }
}

bool RunSsyrkxHostScalarShape(aclblasHandle_t handle, aclrtStream stream, int n, int k, int ld)
{
    const float alpha = 2.0f;
    const float beta = 1.5f;
    std::vector<float> aHost(static_cast<size_t>(ld) * k);
    std::vector<float> bHost(static_cast<size_t>(ld) * k);
    std::vector<float> cInit(static_cast<size_t>(ld) * n);
    host_scalar::FillHostScalarPattern(aHost, bHost, cInit);

    std::vector<float> golden;
    BuildSsyrkxHostGolden(n, k, ld, ld, ld, alpha, beta, aHost, bHost, cInit, golden);

    return host_scalar::RunOnDevice<float>(
        stream, aHost.size() * sizeof(float), bHost.size() * sizeof(float), cInit.size() * sizeof(float),
        aHost.data(), bHost.data(), cInit.data(),
        [&](const void* dA, const void* dB, void* dC) {
            return aclblasSsyrkx(
                handle, ACLBLAS_UPPER, ACLBLAS_OP_N, n, k, &alpha,
                static_cast<const float*>(dA), ld, static_cast<const float*>(dB), ld,
                &beta, static_cast<float*>(dC), ld);
        },
        [&](const std::vector<float>& cOut) { host_scalar::VerifyUploNear(n, ld, cOut, golden); });
}

} // namespace

TEST_F(SsyrkxTest, NullHandle)
{
    float alpha = 1.0f;
    float beta = 0.0f;
    float dummy = 0.0f;
    aclblasStatus_t ret = aclblasSsyrkx_npu(
        nullptr, ACLBLAS_UPPER, ACLBLAS_OP_N, 4, 4, &alpha, &dummy, 4, &dummy, 4, &beta, &dummy, 4);
    EXPECT_EQ(ret, ACLBLAS_STATUS_HANDLE_IS_NULLPTR);
}

TEST_F(SsyrkxTest, InvalidEnums)
{
    float alpha = 1.0f;
    float beta = 0.0f;
    float dummy = 0.0f;
    EXPECT_EQ(
        aclblasSsyrkx(
            handle_, static_cast<aclblasFillMode_t>(999), ACLBLAS_OP_N, 4, 4, &alpha,
            &dummy, 4, &dummy, 4, &beta, &dummy, 4),
        ACLBLAS_STATUS_INVALID_ENUM);
    EXPECT_EQ(
        aclblasSsyrkx(
            handle_, ACLBLAS_UPPER, static_cast<aclblasOperation_t>(999), 4, 4, &alpha,
            &dummy, 4, &dummy, 4, &beta, &dummy, 4),
        ACLBLAS_STATUS_INVALID_ENUM);
}

TEST_F(SsyrkxTest, HostScalarAlphaBeta)
{
    ASSERT_TRUE(RunSsyrkxHostScalarShape(handle_, stream_, 4, 3, 4));
    ASSERT_TRUE(RunSsyrkxHostScalarShape(handle_, stream_, 72, 4, 72));
}

TEST_F(SsyrkxTest, BetaZeroIgnoresNanInUploAndPreservesNonUplo)
{
    const int n = 16;
    const int k = 8;
    const int ld = 20;
    const float alpha = 1.0f;
    const float beta = 0.0f;
    std::vector<float> aHost(static_cast<size_t>(ld) * k, 1.0f);
    std::vector<float> bHost(static_cast<size_t>(ld) * k, 2.0f);
    std::vector<float> cHost(static_cast<size_t>(ld) * n, std::numeric_limits<float>::quiet_NaN());
    for (int j = 0; j < n; ++j) {
        for (int i = j + 1; i < ld; ++i) {
            cHost[static_cast<size_t>(j) * ld + i] = -777.25f;
        }
    }
    const std::vector<float> cOrig = cHost;

    ASSERT_EQ(
        aclblasSsyrkx_npu(
            handle_, ACLBLAS_UPPER, ACLBLAS_OP_N, n, k, &alpha,
            aHost.data(), ld, bHost.data(), ld, &beta, cHost.data(), ld),
        ACLBLAS_STATUS_SUCCESS);

    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < ld; ++i) {
            const size_t idx = static_cast<size_t>(j) * ld + i;
            if (i <= j) {
                EXPECT_NEAR(cHost[idx], 16.0f, 1e-4f);
            } else {
                EXPECT_EQ(std::memcmp(&cHost[idx], &cOrig[idx], sizeof(float)), 0);
            }
        }
    }
}

TEST_F(SsyrkxTest, AlphaZeroIgnoresNanInAB)
{
    const int n = 8;
    const int k = 8;
    const float alpha = 0.0f;
    const float beta = 2.0f;
    std::vector<float> aHost(static_cast<size_t>(n) * k, std::numeric_limits<float>::quiet_NaN());
    std::vector<float> bHost(static_cast<size_t>(n) * k, std::numeric_limits<float>::infinity());
    std::vector<float> cHost(static_cast<size_t>(n) * n, 3.0f);
    const std::vector<float> cOrig = cHost;

    ASSERT_EQ(
        aclblasSsyrkx_npu(
            handle_, ACLBLAS_LOWER, ACLBLAS_OP_N, n, k, &alpha,
            aHost.data(), n, bHost.data(), n, &beta, cHost.data(), n),
        ACLBLAS_STATUS_SUCCESS);

    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < n; ++i) {
            const size_t idx = static_cast<size_t>(j) * n + i;
            if (i >= j) {
                EXPECT_FLOAT_EQ(cHost[idx], 6.0f);
            } else {
                EXPECT_EQ(std::memcmp(&cHost[idx], &cOrig[idx], sizeof(float)), 0);
            }
        }
    }
}

TEST_F(SsyrkxTest, CrossCheckCblasSgemm)
{
    const int n = 33;
    const int k = 29;
    const int ld = 37;
    const float alpha = 1.25f;
    const float beta = -0.5f;
    auto aHost = makeBlasMatrix(n, k, ld, BlasFillMode("RANDOM_NORM_5"), 77U);
    auto bHost = makeBlasMatrix(n, k, ld, BlasFillMode("RANDOM_NORM_5"), 78U);
    auto cHost = makeBlasMatrix(n, n, ld, BlasFillMode("RANDOM_NORM_5"), 79U);
    const std::vector<float> cOrig = cHost;
    std::vector<float> cRef = cOrig;

    ASSERT_EQ(
        aclblasSsyrkx_cpu(
            handle_, ACLBLAS_LOWER, ACLBLAS_OP_N, n, k, &alpha,
            aHost.data(), ld, bHost.data(), ld, &beta, cRef.data(), ld, cOrig.data()),
        ACLBLAS_STATUS_SUCCESS);
    ASSERT_EQ(
        aclblasSsyrkx_npu(
            handle_, ACLBLAS_LOWER, ACLBLAS_OP_N, n, k, &alpha,
            aHost.data(), ld, bHost.data(), ld, &beta, cHost.data(), ld),
        ACLBLAS_STATUS_SUCCESS);

    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < ld; ++i) {
            const size_t idx = static_cast<size_t>(j) * ld + i;
            if (i < n && i >= j) {
                EXPECT_NEAR(cHost[idx], cRef[idx], 1e-3f + 1e-4f * std::abs(cRef[idx]));
            } else {
                EXPECT_EQ(std::memcmp(&cHost[idx], &cOrig[idx], sizeof(float)), 0);
            }
        }
    }
}

TEST_F(SsyrkxTest, TransCEqualsTransTAndNonSymAneqB)
{
    const int n = 19;
    const int k = 11;
    const int lda = 15;
    const int ldb = 17;
    const int ldc = 23;
    const float alpha = 1.5f;
    const float beta = -0.25f;
    auto aHost = makeBlasMatrix(k, n, lda, BlasFillMode("RANDOM_NORM_5"), 101U);
    auto bHost = makeBlasMatrix(k, n, ldb, BlasFillMode("RANDOM_NORM_5"), 202U);
    auto cOrig = makeBlasMatrix(n, n, ldc, BlasFillMode("RANDOM_NORM_5"), 303U);
    for (int j = 0; j < n; ++j) {
        for (int i = n; i < ldc; ++i) {
            cOrig[static_cast<size_t>(j) * ldc + i] = -999.125f;
        }
    }
    std::vector<float> cTransT = cOrig;
    std::vector<float> cTransC = cOrig;

    ASSERT_EQ(
        aclblasSsyrkx_npu(
            handle_, ACLBLAS_UPPER, ACLBLAS_OP_T, n, k, &alpha,
            aHost.data(), lda, bHost.data(), ldb, &beta, cTransT.data(), ldc),
        ACLBLAS_STATUS_SUCCESS);
    ASSERT_EQ(
        aclblasSsyrkx_npu(
            handle_, ACLBLAS_UPPER, ACLBLAS_OP_C, n, k, &alpha,
            aHost.data(), lda, bHost.data(), ldb, &beta, cTransC.data(), ldc),
        ACLBLAS_STATUS_SUCCESS);

    for (size_t idx = 0; idx < cOrig.size(); ++idx) {
        EXPECT_EQ(std::memcmp(&cTransT[idx], &cTransC[idx], sizeof(float)), 0);
    }
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < ldc; ++i) {
            const size_t idx = static_cast<size_t>(j) * ldc + i;
            if (i >= n || i > j) {
                EXPECT_EQ(std::memcmp(&cTransT[idx], &cOrig[idx], sizeof(float)), 0);
            }
        }
    }
}

struct TransNonCompactCase {
    const char* name;
    aclblasFillMode_t uplo;
    aclblasOperation_t trans;
    int n;
    int k;
    int lda;
    int ldb;
    int ldc;
    float alpha;
    float beta;
    const char* fillMode;
    uint32_t seed;
};

void VerifyTransNonCompactGolden(aclblasHandle_t handle, const TransNonCompactCase& tc)
{
    auto aHost = makeBlasMatrix(tc.k, tc.n, tc.lda, BlasFillMode(tc.fillMode), tc.seed);
    auto bHost = makeBlasMatrix(tc.k, tc.n, tc.ldb, BlasFillMode(tc.fillMode), tc.seed + 1U);
    auto cHost = makeBlasMatrix(tc.n, tc.n, tc.ldc, BlasFillMode(tc.fillMode), tc.seed + 2U);
    const std::vector<float> cOrig = cHost;

    ASSERT_EQ(
        aclblasSsyrkx_npu(
            handle, tc.uplo, tc.trans, tc.n, tc.k, &tc.alpha,
            aHost.data(), tc.lda, bHost.data(), tc.ldb, &tc.beta, cHost.data(), tc.ldc),
        ACLBLAS_STATUS_SUCCESS)
        << "case=" << tc.name;

    std::vector<float> goldenC;
    ComputeSsyrkxGoldenFp64(
        tc.uplo, tc.trans, tc.n, tc.k, tc.alpha, aHost.data(), tc.lda, bHost.data(), tc.ldb,
        tc.beta, cOrig, tc.ldc, goldenC);
    SsyrkxParam p(csv_map{});
    p.caseName = tc.name;
    p.uplo = tc.uplo;
    p.trans = tc.trans;
    p.n = tc.n;
    p.k = tc.k;
    p.lda = tc.lda;
    p.ldb = tc.ldb;
    p.ldc = tc.ldc;
    VerifySsyrkxResult(p, cHost, goldenC, cOrig);
}

TEST_F(SsyrkxTest, TransNonCompactUnalignedKGolden)
{
    const TransNonCompactCase cases[] = {
        // Direct AIV path (n <= 128, k <= 64, lda/ldb > k, k % 8 != 0)
        {"TransNonCompact_Direct_T", ACLBLAS_UPPER, ACLBLAS_OP_T, 19, 11, 15, 17, 23, 1.5f, -0.25f,
         "RANDOM_NORM_5", 401U},
        {"TransNonCompact_Direct_C", ACLBLAS_LOWER, ACLBLAS_OP_C, 63, 19, 25, 29, 69, -0.75f, 0.5f,
         "RANDOM_NORM_5", 402U},
        // Thin-K AIV and MIX fused paths (128 < n <= 2304, lda/ldb > k, k % 8 != 0)
        {"TransNonCompact_ThinK_T", ACLBLAS_UPPER, ACLBLAS_OP_T, 160, 5, 11, 13, 165, 1.0f, 1.0f,
         "RANDOM_NORM_5", 403U},
        {"TransNonCompact_Mix_C", ACLBLAS_LOWER, ACLBLAS_OP_C, 160, 11, 15, 17, 165, 1.25f, -0.5f,
         "RANDOM_NORM_5", 404U},
        // Large-N transpose_ab path (n > 2304, k <= 64, k % 8 != 0, lda/ldb > k)
        {"TransNonCompact_TransposeAB_T", ACLBLAS_UPPER, ACLBLAS_OP_T, 2305, 11, 15, 17, 2311, 0.75f, -0.5f,
         "RANDOM_NORM_5", 405U},
        // Combine safe recompute path (k > 128 skips direct/mix/transpose_ab; |alpha| > 1e5 forces safe K-tile
        // recompute on all 561 finite triangle elements with lda/ldb > k and tail kLen % 8 != 0)
        {"TransNonCompact_CombineSafe_T", ACLBLAS_LOWER, ACLBLAS_OP_T, 33, 131, 137, 141, 37, 2.0e5f, -0.5f,
         "RANDOM_NORM_5", 406U},
        {"TransNonCompact_CombineSafe_C", ACLBLAS_UPPER, ACLBLAS_OP_C, 33, 131, 137, 141, 37, -2.0e5f, 0.5f,
         "RANDOM_NORM_5", 407U},
    };
    for (const auto& tc : cases) {
        VerifyTransNonCompactGolden(handle_, tc);
    }
}

TEST_F(SsyrkxTest, ZeroDimsAndNullABWhenAlphaOrKZero)
{
    const float alphaZero = 0.0f;
    const float alphaOne = 1.0f;
    const float betaTwo = 2.0f;
    const float betaOne = 1.0f;

    // n == 0 with nullptr A/B/C succeeds after parameter validation
    EXPECT_EQ(
        aclblasSsyrkx(
            handle_, ACLBLAS_UPPER, ACLBLAS_OP_N, 0, 4, &alphaOne,
            nullptr, 1, nullptr, 1, &betaOne, nullptr, 1),
        ACLBLAS_STATUS_SUCCESS);

    // n > 0, k == 0, beta == 1, C == nullptr must still reject nullptr C
    EXPECT_EQ(
        aclblasSsyrkx(
            handle_, ACLBLAS_UPPER, ACLBLAS_OP_N, 4, 0, &alphaOne,
            nullptr, 4, nullptr, 4, &betaOne, nullptr, 4),
        ACLBLAS_STATUS_INVALID_VALUE);

    // n > 0, k == 0, A/B == nullptr scales uplo triangle of C
    std::vector<float> cHost(16, 3.0f);
    const std::vector<float> cOrig = cHost;
    ASSERT_EQ(
        aclblasSsyrkx_npu(
            handle_, ACLBLAS_UPPER, ACLBLAS_OP_N, 4, 0, &alphaOne,
            nullptr, 4, nullptr, 4, &betaTwo, cHost.data(), 4),
        ACLBLAS_STATUS_SUCCESS);
    for (int j = 0; j < 4; ++j) {
        for (int i = 0; i < 4; ++i) {
            const size_t idx = static_cast<size_t>(j) * 4 + i;
            if (i <= j) {
                EXPECT_FLOAT_EQ(cHost[idx], 6.0f);
            } else {
                EXPECT_EQ(std::memcmp(&cHost[idx], &cOrig[idx], sizeof(float)), 0);
            }
        }
    }

    // n > 0, k > 0, alpha == 0, A/B == nullptr scales uplo triangle of C
    std::vector<float> cHost2(16, 2.5f);
    const std::vector<float> cOrig2 = cHost2;
    ASSERT_EQ(
        aclblasSsyrkx_npu(
            handle_, ACLBLAS_LOWER, ACLBLAS_OP_T, 4, 5, &alphaZero,
            nullptr, 5, nullptr, 5, &betaTwo, cHost2.data(), 4),
        ACLBLAS_STATUS_SUCCESS);
    for (int j = 0; j < 4; ++j) {
        for (int i = 0; i < 4; ++i) {
            const size_t idx = static_cast<size_t>(j) * 4 + i;
            if (i >= j) {
                EXPECT_FLOAT_EQ(cHost2[idx], 5.0f);
            } else {
                EXPECT_EQ(std::memcmp(&cHost2[idx], &cOrig2[idx], sizeof(float)), 0);
            }
        }
    }
}

INSTANTIATE_TEST_SUITE_P(
    Ssyrkx, SsyrkxTest, ::testing::ValuesIn(GetCasesFromCsv<SsyrkxParam>(ReplaceFileExtension2Csv(__FILE__))),
    PrintCaseInfoString<SsyrkxParam>);

struct CsvHostBuffers {
    std::vector<float> aHost;
    std::vector<float> bHost;
    std::vector<float> cHost;
    float dummy = 0.0f;
    const float* aPtr = nullptr;
    const float* bPtr = nullptr;
    float* cPtr = nullptr;
    const float* alphaPtr = nullptr;
    const float* betaPtr = nullptr;
};

std::vector<float> FillCsvMatrixIfNeeded(
    bool skip, bool perf, int rows, int cols, int ld, const BlasFillMode& mode, uint32_t seed)
{
    if (skip) {
        return {};
    }
    return perf ? MakePerfMatrixParallel(rows, cols, ld, mode, seed)
                : makeBlasMatrix(rows, cols, ld, mode, seed);
}

const float* ResolveConstInputPtr(bool isNull, const std::vector<float>& host, bool needDummy, const float* dummy)
{
    if (isNull) {
        return nullptr;
    }
    if (!host.empty()) {
        return host.data();
    }
    return needDummy ? dummy : nullptr;
}

void PrepareCsvHostBuffers(const SsyrkxParam& p, CsvHostBuffers& buf)
{
    const int aRows = (p.trans == ACLBLAS_OP_N) ? p.n : p.k;
    const int aCols = (p.trans == ACLBLAS_OP_N) ? p.k : p.n;
    const bool validLd = (p.k == 0) || (p.lda >= std::max(1, aRows) && p.ldb >= std::max(1, aRows));
    if (p.n > 0 && p.k >= 0 && p.ldc >= p.n && validLd) {
        const bool perf = IsPerfCase(p.caseName);
        buf.aHost = FillCsvMatrixIfNeeded(p.nullA || p.k <= 0, perf, aRows, aCols, p.lda, p.a, p.randomSeed);
        buf.bHost = FillCsvMatrixIfNeeded(p.nullB || p.k <= 0, perf, aRows, aCols, p.ldb, p.b, p.randomSeed + 1U);
        buf.cHost = FillCsvMatrixIfNeeded(p.nullC, perf, p.n, p.n, p.ldc, p.c, p.randomSeed + 2U);
    }
    buf.aPtr = ResolveConstInputPtr(p.nullA, buf.aHost, p.k > 0, &buf.dummy);
    buf.bPtr = ResolveConstInputPtr(p.nullB, buf.bHost, p.k > 0, &buf.dummy);
    buf.cPtr = p.nullC ? nullptr : (buf.cHost.empty() ? (p.n > 0 ? &buf.dummy : nullptr) : buf.cHost.data());
    buf.alphaPtr = p.nullAlpha ? nullptr : &p.alpha;
    buf.betaPtr = p.nullBeta ? nullptr : &p.beta;
}

TEST_P(SsyrkxTest, CsvDriven)
{
    const auto& p = GetParam();
    CsvHostBuffers buf;
    PrepareCsvHostBuffers(p, buf);

    if (IsPerfCase(p.caseName)) {
        double avgUs = 0.0;
        aclblasStatus_t ret = aclblasSsyrkx_npu_perf(
            SsyrkxTest::handle_, SsyrkxTest::stream_, p.uplo, p.trans, p.n, p.k,
            buf.alphaPtr, buf.aPtr, p.lda, buf.bPtr, p.ldb, buf.betaPtr, buf.cPtr, p.ldc, 5, 10, avgUs);
        ASSERT_EQ(ret, ACLBLAS_STATUS_SUCCESS) << "case=" << p.caseName;
        std::cout << std::fixed << std::setprecision(3)
                  << "[PERF] case=" << p.caseName << " n=" << p.n << " k=" << p.k
                  << " avg_us=" << avgUs << std::endl;
        return;
    }

    std::vector<float> originalC = buf.cHost;
    aclblasStatus_t ret = aclblasSsyrkx_npu(
        SsyrkxTest::handle_, p.uplo, p.trans, p.n, p.k,
        buf.alphaPtr, buf.aPtr, p.lda, buf.bPtr, p.ldb, buf.betaPtr, buf.cPtr, p.ldc);
    if (p.expectResult != ACLBLAS_STATUS_SUCCESS) {
        EXPECT_EQ(static_cast<int>(ret), static_cast<int>(p.expectResult))
            << "case=" << p.caseName << " expected=" << static_cast<int>(p.expectResult)
            << " got=" << static_cast<int>(ret);
        return;
    }
    ASSERT_EQ(ret, ACLBLAS_STATUS_SUCCESS) << "case=" << p.caseName;
    if (p.n == 0) {
        return;
    }

    std::vector<float> goldenC;
    ComputeSsyrkxGoldenFp64(
        p.uplo, p.trans, p.n, p.k, p.alpha, buf.aPtr, p.lda, buf.bPtr, p.ldb,
        p.beta, originalC, p.ldc, goldenC);
    VerifySsyrkxResult(p, buf.cHost, goldenC, originalC);
}
