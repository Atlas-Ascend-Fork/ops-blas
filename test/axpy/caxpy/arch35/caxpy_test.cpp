/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cmath>
#include <cstdint>
#include <vector>

#include "blas_test.h"
#include "caxpy_golden.h"
#include "caxpy_npu_wrapper.h"
#include "caxpy_param.h"
#include "csv_loader.h"
#include "fill.h"
#include "verify.h"

class CaxpyArch35Test : public BlasTest<CaxpyParam> {};

TEST_F(CaxpyArch35Test, NullHandle)
{
    aclblasComplex alpha{1.0f, 0.0f};
    EXPECT_EQ(aclblasCaxpy_npu(nullptr, 1, &alpha, nullptr, 1, nullptr, 1), ACLBLAS_STATUS_HANDLE_IS_NULLPTR);
}

TEST_F(CaxpyArch35Test, ZeroLengthDoesNotAccessVectors)
{
    EXPECT_EQ(aclblasCaxpy_npu(CaxpyArch35Test::handle_, 0, nullptr, nullptr, 0, nullptr, 0), ACLBLAS_STATUS_SUCCESS);
}

// issue #1405: INT32_MIN 步长必须在 host 校验被拒绝。哑设备缓冲直调公开接口，绕过按
// (n-1)*|inc|+1 计算跨度生成 host 数据的路径；期望值写死 INVALID_VALUE，保证该校验被
// 移除时用例失败。
TEST_F(CaxpyArch35Test, IncxIncyInt32MinRejected)
{
    void* dX = nullptr;
    void* dY = nullptr;
    ASSERT_EQ(aclrtMalloc(&dX, 8 * sizeof(aclblasComplex), ACL_MEM_MALLOC_HUGE_FIRST), ACL_SUCCESS);
    ASSERT_EQ(aclrtMalloc(&dY, 8 * sizeof(aclblasComplex), ACL_MEM_MALLOC_HUGE_FIRST), ACL_SUCCESS);
    aclblasComplex alpha{1.0f, 0.0f};
    aclblasStatus_t incxRet = aclblasCaxpy(
        CaxpyArch35Test::handle_, 8, &alpha, static_cast<const aclblasComplex*>(dX), INT32_MIN,
        static_cast<aclblasComplex*>(dY), 1);
    EXPECT_EQ(static_cast<int>(incxRet), static_cast<int>(ACLBLAS_STATUS_INVALID_VALUE));
    aclblasStatus_t incyRet = aclblasCaxpy(
        CaxpyArch35Test::handle_, 8, &alpha, static_cast<const aclblasComplex*>(dX), 1,
        static_cast<aclblasComplex*>(dY), INT32_MIN);
    EXPECT_EQ(static_cast<int>(incyRet), static_cast<int>(ACLBLAS_STATUS_INVALID_VALUE));
    aclrtFree(dX);
    aclrtFree(dY);
}

INSTANTIATE_TEST_SUITE_P(
    Caxpy, CaxpyArch35Test, ::testing::ValuesIn(GetCasesFromCsv<CaxpyParam>(ReplaceFileExtension2Csv(__FILE__))),
    PrintCaseInfoString<CaxpyParam>);

// Verify the logical positions of y against the CPU golden with mixed tolerance.
static void VerifyLogicalPositions(
    const CaxpyParam& p, const std::vector<aclblasComplex>& y, const std::vector<aclblasComplex>& goldenY,
    const std::vector<int64_t>& logicalOffsets)
{
    std::vector<float> outputReal(logicalOffsets.size());
    std::vector<float> outputImag(logicalOffsets.size());
    std::vector<float> goldenReal(logicalOffsets.size());
    std::vector<float> goldenImag(logicalOffsets.size());
    for (size_t i = 0; i < logicalOffsets.size(); ++i) {
        size_t offset = static_cast<size_t>(logicalOffsets[i]);
        outputReal[i] = y[offset].real;
        outputImag[i] = y[offset].imag;
        goldenReal[i] = goldenY[offset].real;
        goldenImag[i] = goldenY[offset].imag;
    }
    VerifyConfig config;
    applyMixedTolerance(config, ACL_FLOAT, goldenReal.data(), goldenReal.size());
    EXPECT_TRUE(Verifier::verifyVector(
        outputReal.data(), goldenReal.data(), goldenReal.size(), 1, config, p.caseName + "_real"));
    EXPECT_TRUE(Verifier::verifyVector(
        outputImag.data(), goldenImag.data(), goldenImag.size(), 1, config, p.caseName + "_imag"));
}

// Full-span gap guard (mirrors scopy_test.cpp): with incy > 1 the elements between logical
// positions must keep their pre-call content, so an out-of-footprint write of the kernel is
// caught by an EXACT comparison instead of being silently skipped by the n-element loop.
static void VerifyGapUnwritten(
    const CaxpyParam& p, const std::vector<aclblasComplex>& y, const std::vector<aclblasComplex>& yPreCall,
    int64_t ySpan, const std::vector<int64_t>& logicalOffsets)
{
    std::vector<bool> isLogical(static_cast<size_t>(ySpan), false);
    for (int64_t offset : logicalOffsets) {
        isLogical[static_cast<size_t>(offset)] = true;
    }
    std::vector<float> gapYReal;
    std::vector<float> gapYImag;
    std::vector<float> gapGoldenReal;
    std::vector<float> gapGoldenImag;
    for (int64_t offset = 0; offset < ySpan; ++offset) {
        if (isLogical[static_cast<size_t>(offset)]) {
            continue;
        }
        gapYReal.push_back(y[static_cast<size_t>(offset)].real);
        gapYImag.push_back(y[static_cast<size_t>(offset)].imag);
        gapGoldenReal.push_back(yPreCall[static_cast<size_t>(offset)].real);
        gapGoldenImag.push_back(yPreCall[static_cast<size_t>(offset)].imag);
    }
    VerifyConfig gapConfig;
    gapConfig.mode = PrecisionMode::EXACT;
    EXPECT_TRUE(Verifier::verifyVector(
        gapYReal.data(), gapGoldenReal.data(), gapYReal.size(), 1, gapConfig, p.caseName + "_gap_real"));
    EXPECT_TRUE(Verifier::verifyVector(
        gapYImag.data(), gapGoldenImag.data(), gapYImag.size(), 1, gapConfig, p.caseName + "_gap_imag"));
}

TEST_P(CaxpyArch35Test, CsvDriven)
{
    const auto& p = GetParam();
    int64_t xSpan = p.n > 0 ? std::abs(static_cast<int64_t>(p.incx)) * (p.n - 1) + 1 : 1;
    int64_t ySpan = p.n > 0 ? std::abs(static_cast<int64_t>(p.incy)) * (p.n - 1) + 1 : 1;
    std::vector<aclblasComplex> x =
        makeBlasComplexMatrix(static_cast<int>(xSpan), 1, static_cast<int>(xSpan), p.x, p.randomSeed);
    std::vector<aclblasComplex> y =
        makeBlasComplexMatrix(static_cast<int>(ySpan), 1, static_cast<int>(ySpan), p.y, p.randomSeed + 1U);
    aclblasComplex alpha{p.alphaReal, p.alphaImag};

    const aclblasComplex* xPointer = x.empty() ? nullptr : x.data();
    aclblasComplex* yPointer = y.empty() ? nullptr : y.data();
    aclblasStatus_t status =
        aclblasCaxpy_npu(CaxpyArch35Test::handle_, p.n, &alpha, xPointer, p.incx, yPointer, p.incy);
    EXPECT_EQ(status, p.expectResult);
    if (status != ACLBLAS_STATUS_SUCCESS || p.n <= 0) {
        return;
    }

    std::vector<aclblasComplex> goldenX =
        makeBlasComplexMatrix(static_cast<int>(xSpan), 1, static_cast<int>(xSpan), p.x, p.randomSeed);
    std::vector<aclblasComplex> goldenY =
        makeBlasComplexMatrix(static_cast<int>(ySpan), 1, static_cast<int>(ySpan), p.y, p.randomSeed + 1U);
    // Pre-call snapshot of y: the CPU golden mutates the logical positions of goldenY, while
    // the gap check below must compare against the untouched pre-call content.
    const std::vector<aclblasComplex> yPreCall = goldenY;
    ASSERT_EQ(
        aclblasCaxpy_cpu(CaxpyArch35Test::handle_, p.n, &alpha, goldenX.data(), p.incx, goldenY.data(), p.incy),
        ACLBLAS_STATUS_SUCCESS);

    std::vector<int64_t> logicalOffsets;
    logicalOffsets.reserve(static_cast<size_t>(p.n));
    for (int i = 0; i < p.n; ++i) {
        logicalOffsets.push_back(CaxpyStorageIndex(i, p.n, p.incy));
    }
    VerifyLogicalPositions(p, y, goldenY, logicalOffsets);
    VerifyGapUnwritten(p, y, yPreCall, ySpan, logicalOffsets);
}
