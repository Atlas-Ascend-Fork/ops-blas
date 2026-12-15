/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "../../herk_ex_test_common.h"

namespace {
using namespace herk_ex_test;
using CherkExTest = BlasTest<Case>;
TEST_F(CherkExTest, NullHandle) { ExpectNullHandle(aclblasCherkEx); }
TEST_F(CherkExTest, DeviceScalarsAndUnusedPointers)
{
    VerifyDeviceScalarsAndUnusedPointers(handle_, stream_, aclblasCherkEx);
}
TEST_F(CherkExTest, DeviceScalarQuickReturnPreservesDiagonal)
{
    const float zero = 0;
    const float one = 1;
    aclblasComplex initial{2, -7};
    aclblasComplex actual{};
    DeviceBuffer alpha(sizeof(zero));
    DeviceBuffer beta(sizeof(one));
    DeviceBuffer c(sizeof(initial));
    alpha.copyFromHost(&zero, sizeof(zero));
    beta.copyFromHost(&one, sizeof(one));
    c.copyFromHost(&initial, sizeof(initial));
    ASSERT_EQ(
        aclblasCherkEx(
            handle_, ACLBLAS_LOWER, ACLBLAS_OP_C, 1, 3, alpha.floatPtr(), nullptr, ACL_COMPLEX64, 3, beta.floatPtr(),
            static_cast<aclblasComplex*>(c.ptr()), ACL_COMPLEX64, 1),
        ACLBLAS_STATUS_SUCCESS);
    ASSERT_EQ(aclrtSynchronizeStream(stream_), ACL_SUCCESS);
    c.copyToHost(&actual, sizeof(actual));
    EXPECT_EQ(actual.real, initial.real);
    EXPECT_EQ(actual.imag, initial.imag);
}

TEST_F(CherkExTest, NegativeSizePrecedesInvalidOperation)
{
    EXPECT_EQ(
        aclblasCherkEx(
            handle_, ACLBLAS_UPPER, ACLBLAS_OP_T, -1, 0, nullptr, nullptr, ACL_COMPLEX64, 1, nullptr, nullptr,
            ACL_COMPLEX64, 1),
        ACLBLAS_STATUS_INVALID_VALUE);
}

void Reference(
    const Case& p, float alpha, float beta, const std::vector<aclblasComplex>& a, std::vector<aclblasComplex>& c)
{
    cblas_cherk(
        CblasColMajor, p.uplo == ACLBLAS_UPPER ? CblasUpper : CblasLower,
        p.trans == ACLBLAS_OP_N ? CblasNoTrans : CblasConjTrans, p.n, p.k, alpha, a.data(), p.lda, beta, c.data(),
        p.ldc);
}

TEST_F(CherkExTest, CompactSquareTriangles)
{
    for (int n : {2, 4, 8, 16, 32, 64}) {
        const auto side = std::to_string(n);
        for (const char* triangle : {"ACLBLAS_UPPER", "ACLBLAS_LOWER"}) {
            const std::string name = "Compact_" + side + "_" + triangle;
            SCOPED_TRACE(name);
            Case p(
                {{"case_name", name},
                 {"uplo", triangle},
                 {"trans", "ACLBLAS_OP_N"},
                 {"n", side},
                 {"k", side},
                 {"lda", side},
                 {"ldc", side},
                 {"alpha", "1"},
                 {"beta", "0"},
                 {"Atype", "ACL_COMPLEX64"},
                 {"Ctype", "ACL_COMPLEX64"},
                 {"a_fill", "RANDOM_GAUSS_0_1"},
                 {"c_fill", "RANDOM_NORM_5_5"},
                 {"random_seed", "437"}});
            RunCsv(p, handle_, stream_, aclblasCherkEx, Reference, "CHERK_EX_FREEZE_DIR");
        }
    }
}

TEST_F(CherkExTest, ShallowConjugateTriangles)
{
    for (const char* triangle : {"ACLBLAS_UPPER", "ACLBLAS_LOWER"}) {
        for (const char* fill : {"RANDOM_GAUSS_0_1", "VALUE_NORM_INF", "VALUE_NORM_NAN", "RANDOM_EXTREME"}) {
            const std::string name = std::string("Rank8_") + triangle + "_" + fill;
            SCOPED_TRACE(name);
            Case p(
                {{"case_name", name},
                 {"uplo", triangle},
                 {"trans", "ACLBLAS_OP_C"},
                 {"n", "257"},
                 {"k", "8"},
                 {"lda", "8"},
                 {"ldc", "263"},
                 {"alpha", "1"},
                 {"beta", "0"},
                 {"Atype", "ACL_COMPLEX64"},
                 {"Ctype", "ACL_COMPLEX64"},
                 {"a_fill", fill},
                 {"c_fill", "RANDOM_NORM_5_5"},
                 {"random_seed", "437"}});
            RunCsv(p, handle_, stream_, aclblasCherkEx, Reference, "CHERK_EX_FREEZE_DIR");
        }
    }
}

TEST_F(CherkExTest, DirectGramTriangles)
{
    for (const char* triangle : {"ACLBLAS_UPPER", "ACLBLAS_LOWER"}) {
        for (const char* fill : {"RANDOM_GAUSS_0_1", "VALUE_NORM_INF", "RANDOM_EXTREME"}) {
            const std::string name = std::string("DirectGram_") + triangle + "_" + fill;
            SCOPED_TRACE(name);
            Case p(
                {{"case_name", name},
                 {"uplo", triangle},
                 {"trans", "ACLBLAS_OP_N"},
                 {"n", "128"},
                 {"k", "113"},
                 {"lda", "128"},
                 {"ldc", "131"},
                 {"alpha", "1"},
                 {"beta", "0"},
                 {"Atype", "ACL_COMPLEX64"},
                 {"Ctype", "ACL_COMPLEX64"},
                 {"a_fill", fill},
                 {"c_fill", "RANDOM_NORM_5_5"},
                 {"random_seed", "691"}});
            RunCsv(p, handle_, stream_, aclblasCherkEx, Reference, "CHERK_EX_FREEZE_DIR");
        }
    }
}

Case MakeSupplementalCase(
    const std::string& name, aclblasFillMode_t uplo, aclblasOperation_t trans, int n, int k, float beta = 0.0f,
    const char* aType = "ACL_COMPLEX64", const char* aFill = "RANDOM_GAUSS_0_1", const char* cFill = "RANDOM_NORM_5_5")
{
    const int lda = trans == ACLBLAS_OP_N ? n : k;
    return Case(
        {{"case_name", name},
         {"uplo", uplo == ACLBLAS_UPPER ? "ACLBLAS_UPPER" : "ACLBLAS_LOWER"},
         {"trans", trans == ACLBLAS_OP_N ? "ACLBLAS_OP_N" : "ACLBLAS_OP_C"},
         {"n", std::to_string(n)},
         {"k", std::to_string(k)},
         {"lda", std::to_string(lda)},
         {"ldc", std::to_string(n)},
         {"alpha", "1"},
         {"beta", std::to_string(beta)},
         {"Atype", aType},
         {"Ctype", "ACL_COMPLEX64"},
         {"a_fill", aFill},
         {"c_fill", cFill},
         {"random_seed", "20261405"}});
}

// Shared tail of the special-value fixtures: upload the prepared host buffers,
// invoke aclblasCherkEx, synchronize, fetch the device output and compute the
// cblas_cherk golden over the same input. Callers add their targeted assertions
// and the whole-triangle CheckOutput on top.
void RunCherkExGoldenCase(
    aclblasHandle_t handle, aclrtStream stream, aclblasFillMode_t uplo, aclblasOperation_t trans, int n, int k,
    float alpha, float beta, const std::vector<aclblasComplex>& a, const std::vector<aclblasComplex>& c,
    std::vector<aclblasComplex>* actual, std::vector<aclblasComplex>* golden)
{
    const int lda = trans == ACLBLAS_OP_N ? n : k;
    DeviceBuffer da(a.size() * sizeof(aclblasComplex));
    DeviceBuffer dc(c.size() * sizeof(aclblasComplex));
    da.copyFromHost(a.data(), a.size() * sizeof(aclblasComplex));
    dc.copyFromHost(c.data(), c.size() * sizeof(aclblasComplex));
    ASSERT_EQ(
        aclblasCherkEx(
            handle, uplo, trans, n, k, &alpha, da.ptr(), ACL_COMPLEX64, lda, &beta,
            static_cast<aclblasComplex*>(dc.ptr()), ACL_COMPLEX64, n),
        ACLBLAS_STATUS_SUCCESS);
    ASSERT_EQ(aclrtSynchronizeStream(stream), ACL_SUCCESS);
    actual->resize(c.size());
    dc.copyToHost(actual->data(), actual->size() * sizeof(aclblasComplex));
    *golden = c;
    cblas_cherk(
        CblasColMajor, uplo == ACLBLAS_UPPER ? CblasUpper : CblasLower,
        trans == ACLBLAS_OP_N ? CblasNoTrans : CblasConjTrans, n, k, alpha, a.data(), lda, beta, golden->data(), n);
}

void RunInfCrossTermCase(
    aclblasHandle_t handle, aclrtStream stream, aclblasFillMode_t uplo, aclblasOperation_t trans, float beta,
    bool expectCrossNan)
{
    constexpr int n = 96;
    constexpr int k = 16;
    const int cols = trans == ACLBLAS_OP_N ? k : n;
    const float alpha = 1.0f;
    auto a = MakeFloat(trans == ACLBLAS_OP_N ? n : k, cols, "RANDOM_GAUSS_0_1", 101);
    auto c = MakeFloat(n, n, "RANDOM_NORM_5_5", 102);
    for (int i = 0; i < n; ++i) {
        c[size_t(i) * n + i].imag = 0.0f;
    }
    const size_t idx0 = uplo == ACLBLAS_UPPER ? size_t(5) * n + 1 : size_t(1) * n + 5;
    const size_t idx1 = uplo == ACLBLAS_UPPER ? size_t(7) * n + 2 : size_t(2) * n + 7;
    c[idx0] = {INFINITY, 0.0f};
    c[idx1] = {0.0f, INFINITY};
    std::vector<aclblasComplex> actual;
    std::vector<aclblasComplex> golden;
    RunCherkExGoldenCase(handle, stream, uplo, trans, n, k, alpha, beta, a, c, &actual, &golden);
    EXPECT_TRUE(std::isinf(actual[idx0].real));
    EXPECT_EQ(std::isnan(actual[idx0].imag), expectCrossNan);
    EXPECT_EQ(std::isnan(actual[idx1].real), expectCrossNan);
    EXPECT_TRUE(std::isinf(actual[idx1].imag));
    CheckOutput(MakeSupplementalCase("InfCrossTerm", uplo, trans, n, k, beta), actual, golden);
}

void RunZeroTimesNonFiniteCase(
    aclblasHandle_t handle, aclrtStream stream, aclblasFillMode_t uplo, aclblasOperation_t trans, int n, int k,
    float alpha)
{
    const int lda = trans == ACLBLAS_OP_N ? n : k;
    const int cols = trans == ACLBLAS_OP_N ? k : n;
    auto a = MakeFloat(lda, cols, "RANDOM_GAUSS_0_1", 103);
    auto c = MakeFloat(n, n, "RANDOM_NORM_5_5", 104);
    for (int i = 0; i < n; ++i) {
        c[size_t(i) * n + i].imag = 0.0f;
    }
    // Target an off-diagonal cell inside the referenced triangle whose depth-l0
    // product pairs a non-finite A(row0,l0) with an exact zero A(col0,l0). Both
    // components of A(row0,l0) are non-finite so the device four-product
    // semantics and the cblas_cherk reference agree on NaN for real and imag;
    // skipping the zero term would leave the cell finite instead.
    const uint32_t row0 = uplo == ACLBLAS_UPPER ? 1 : uint32_t(n) - 2;
    const uint32_t col0 = uplo == ACLBLAS_UPPER ? uint32_t(n) - 2 : 1;
    const uint32_t l0 = uint32_t(k) / 2;
    const size_t aRow = trans == ACLBLAS_OP_N ? size_t(l0) * lda + row0 : size_t(row0) * lda + l0;
    const size_t aCol = trans == ACLBLAS_OP_N ? size_t(l0) * lda + col0 : size_t(col0) * lda + l0;
    a[aRow] = {INFINITY, INFINITY};
    a[aCol] = {0.0f, 0.0f};
    std::vector<aclblasComplex> actual;
    std::vector<aclblasComplex> golden;
    RunCherkExGoldenCase(handle, stream, uplo, trans, n, k, alpha, 0.0f, a, c, &actual, &golden);
    const size_t outIdx = size_t(col0) * n + row0;
    EXPECT_TRUE(std::isnan(actual[outIdx].real));
    EXPECT_TRUE(std::isnan(actual[outIdx].imag));
    CheckOutput(
        MakeSupplementalCase("ZeroTimesNonFinite", uplo, trans, n, k, 0.0f, "ACL_COMPLEX64", "RANDOM_GAUSS_0_1"),
        actual, golden);
}

void RunUnalignedSubmatrixCase(aclblasHandle_t handle, aclrtStream stream, aclblasFillMode_t uplo, int n, int k)
{
    const float alpha = 1.0f;
    const float beta = 0.0f;
    auto a = MakeFloat(n, k, "RANDOM_GAUSS_0_1", 211);
    auto c = MakeFloat(n, n, "RANDOM_NORM_5_5", 212);
    for (int i = 0; i < n; ++i) {
        c[size_t(i) * n + i].imag = 0.0f;
    }
    std::vector<aclblasComplex> aPadded(a.size() + 1);
    aPadded[0] = {999.0f, -999.0f};
    std::copy(a.begin(), a.end(), aPadded.begin() + 1);
    DeviceBuffer da(aPadded.size() * sizeof(aclblasComplex));
    DeviceBuffer dc(c.size() * sizeof(aclblasComplex));
    da.copyFromHost(aPadded.data(), aPadded.size() * sizeof(aclblasComplex));
    dc.copyFromHost(c.data(), c.size() * sizeof(aclblasComplex));
    const auto* aUnaligned = static_cast<const aclblasComplex*>(da.ptr()) + 1;
    ASSERT_NE(reinterpret_cast<uintptr_t>(aUnaligned) & 31U, 0U);
    ASSERT_EQ(reinterpret_cast<uintptr_t>(aUnaligned) & 7U, 0U);
    ASSERT_EQ(
        aclblasCherkEx(
            handle, uplo, ACLBLAS_OP_N, n, k, &alpha, aUnaligned, ACL_COMPLEX64, n, &beta,
            static_cast<aclblasComplex*>(dc.ptr()), ACL_COMPLEX64, n),
        ACLBLAS_STATUS_SUCCESS);
    ASSERT_EQ(aclrtSynchronizeStream(stream), ACL_SUCCESS);
    std::vector<aclblasComplex> actual(c.size());
    dc.copyToHost(actual.data(), actual.size() * sizeof(aclblasComplex));
    cblas_cherk(
        CblasColMajor, uplo == ACLBLAS_UPPER ? CblasUpper : CblasLower, CblasNoTrans, n, k, alpha, a.data(), n, beta,
        c.data(), n);
    CheckOutput(MakeSupplementalCase("UnalignedSubmatrix", uplo, ACLBLAS_OP_N, n, k), actual, c);
}

TEST_F(CherkExTest, LargeBetaNonFiniteCrossTermParity)
{
    for (const auto uplo : {ACLBLAS_UPPER, ACLBLAS_LOWER}) {
        RunInfCrossTermCase(handle_, stream_, uplo, ACLBLAS_OP_C, 1.0f, true);
        RunInfCrossTermCase(handle_, stream_, uplo, ACLBLAS_OP_N, 2.0f, true);
        RunInfCrossTermCase(handle_, stream_, uplo, ACLBLAS_OP_N, 1.0f, false);
    }
}

TEST_F(CherkExTest, OpNZeroTimesNonFiniteParity)
{
    for (const auto uplo : {ACLBLAS_UPPER, ACLBLAS_LOWER}) {
        // alpha != 1 keeps the ordered element path itself.
        RunZeroTimesNonFiniteCase(handle_, stream_, uplo, ACLBLAS_OP_N, 40, 12, 2.0f);
        // SmallUnit fast path falls back to the element kernel on non-finite sums.
        RunZeroTimesNonFiniteCase(handle_, stream_, uplo, ACLBLAS_OP_N, 40, 12, 1.0f);
        // Compact square below the vector width falls back to the element kernel.
        RunZeroTimesNonFiniteCase(handle_, stream_, uplo, ACLBLAS_OP_N, 8, 8, 1.0f);
        // Compact square on the vector path stores directly, no fallback.
        RunZeroTimesNonFiniteCase(handle_, stream_, uplo, ACLBLAS_OP_N, 32, 32, 1.0f);
        // Direct Gram fast path falls back to the element kernel on non-finite tiles.
        RunZeroTimesNonFiniteCase(handle_, stream_, uplo, ACLBLAS_OP_N, 96, 48, 1.0f);
        // The conjugate path already accumulates every term; parity must hold.
        RunZeroTimesNonFiniteCase(handle_, stream_, uplo, ACLBLAS_OP_C, 40, 12, 1.0f);
    }
}

TEST_F(CherkExTest, UnalignedSubmatrixPointerFallback)
{
    for (const auto uplo : {ACLBLAS_UPPER, ACLBLAS_LOWER}) {
        RunUnalignedSubmatrixCase(handle_, stream_, uplo, 16, 16);
        RunUnalignedSubmatrixCase(handle_, stream_, uplo, 96, 16);
    }
}

TEST_F(CherkExTest, Int8ZeroFillProducesAllZeroMatrix)
{
    const Case p = MakeSupplementalCase(
        "TC_ED_293_VERIFY", ACLBLAS_UPPER, ACLBLAS_OP_N, 32, 32, 0.0f, "ACL_INT8", "VALUE_NORM_0", "RANDOM_GAUSS_0_1");
    const size_t ac = size_t(p.lda) * p.k;
    const size_t cc = size_t(p.ldc) * p.n;
    DeviceBuffer da(ac * sizeof(aclblasComplex8I));
    DeviceBuffer dc(cc * sizeof(aclblasComplex));
    std::vector<aclblasComplex> aHost;
    LoadInt8(p, ac, da, aHost, false, "");
    ASSERT_EQ(aHost.size(), ac);
    std::vector<aclblasComplex8I> packed(ac);
    da.copyToHost(packed.data(), packed.size() * sizeof(aclblasComplex8I));
    for (size_t i = 0; i < ac; ++i) {
        EXPECT_EQ(packed[i].real, 0);
        EXPECT_EQ(packed[i].imag, 0);
        EXPECT_EQ(aHost[i].real, 0.0f);
        EXPECT_EQ(aHost[i].imag, 0.0f);
    }
    auto c = MakeFloat(p.ldc, p.n, p.cf, p.randomSeed + 1);
    dc.copyFromHost(c.data(), cc * sizeof(aclblasComplex));
    const float alpha = 1.0f;
    const float beta = 0.0f;
    ASSERT_EQ(
        aclblasCherkEx(
            handle_, p.uplo, p.trans, p.n, p.k, &alpha, da.ptr(), ACL_INT8, p.lda, &beta,
            static_cast<aclblasComplex*>(dc.ptr()), ACL_COMPLEX64, p.ldc),
        ACLBLAS_STATUS_SUCCESS);
    ASSERT_EQ(aclrtSynchronizeStream(stream_), ACL_SUCCESS);
    std::vector<aclblasComplex> actual(cc);
    dc.copyToHost(actual.data(), cc * sizeof(aclblasComplex));
    Reference(p, alpha, beta, aHost, c);
    CheckOutput(p, actual, c);
}

TEST_P(CherkExTest, Csv) { RunCsv(GetParam(), handle_, stream_, aclblasCherkEx, Reference, "CHERK_EX_FREEZE_DIR"); }
INSTANTIATE_TEST_SUITE_P(
    CherkEx, CherkExTest, ::testing::ValuesIn(GetCasesFromCsv<Case>(ReplaceFileExtension2Csv(__BASE_FILE__))),
    PrintCaseInfoString<Case>);
} // namespace
