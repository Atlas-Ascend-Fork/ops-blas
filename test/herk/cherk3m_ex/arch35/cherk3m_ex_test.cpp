/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <complex>
#include "../../herk_ex_test_common.h"

namespace {
using namespace herk_ex_test;
using Cherk3mExTest = BlasTest<Case>;
TEST_F(Cherk3mExTest, NullHandle) { ExpectNullHandle(aclblasCherk3mEx); }
TEST_F(Cherk3mExTest, DeviceScalarsAndUnusedPointers)
{
    VerifyDeviceScalarsAndUnusedPointers(handle_, stream_, aclblasCherk3mEx);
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

void Reference(
    const Case& p, float alpha, float beta, const std::vector<aclblasComplex>& a, std::vector<aclblasComplex>& c)
{
    const bool normal = p.trans == ACLBLAS_OP_N;
    // Use the task's double-precision reference for finite inputs, narrowing
    // the result once. Netlib CHERK defines the single-precision overflow path.
    if (p.af != "RANDOM_EXTREME" && p.cf != "RANDOM_EXTREME" && p.af != "VALUE_NORM_INF") {
        std::vector<std::complex<double>> za(a.size());
        std::vector<std::complex<double>> zc(c.size());
        for (size_t i = 0; i < a.size(); ++i) {
            za[i] = {a[i].real, a[i].imag};
        }
        for (size_t i = 0; i < c.size(); ++i) {
            zc[i] = {c[i].real, c[i].imag};
        }
        cblas_zherk(
            CblasColMajor, p.uplo == ACLBLAS_UPPER ? CblasUpper : CblasLower, normal ? CblasNoTrans : CblasConjTrans,
            p.n, p.k, alpha, za.data(), p.lda, beta, zc.data(), p.ldc);
        for (size_t i = 0; i < c.size(); ++i) {
            c[i] = {float(zc[i].real()), float(zc[i].imag())};
        }
    } else {
        cblas_cherk(
            CblasColMajor, p.uplo == ACLBLAS_UPPER ? CblasUpper : CblasLower, normal ? CblasNoTrans : CblasConjTrans,
            p.n, p.k, alpha, a.data(), p.lda, beta, c.data(), p.ldc);
    }
}

TEST_P(Cherk3mExTest, Csv) { RunCsv(GetParam(), handle_, stream_, aclblasCherk3mEx, Reference, "CHERK3M_FREEZE_DIR"); }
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
