/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <vector>

#include "verify.h"
#include "blas_test.h"
#include "csv_loader.h"
#include "gemv_batched_param.h"
#include "gemv_batched_golden.h"
#include "gemv_batched_npu_wrapper.h"
#include "../../../blas/common/helper/dtype_cast.h"

// ============================================================
// Quantize helpers (fp16/bf16 bit conversions come from blas_common
// shared dtype_cast helpers)
// ============================================================
static void QuantizeRoundTripWithHalf(const std::vector<float>& src, std::vector<float>& dst)
{
    dst.resize(src.size());
    for (size_t i = 0; i < src.size(); i++)
        dst[i] = blas_common::HalfToFloat(blas_common::FloatToHalf(src[i]));
}

static void QuantizeRoundTripWithBf16(const std::vector<float>& src, std::vector<float>& dst)
{
    dst.resize(src.size());
    for (size_t i = 0; i < src.size(); i++)
        dst[i] = blas_common::Bf16ToFloat(blas_common::FloatToBf16(src[i]));
}

static void QuantizeToHalf(const std::vector<float>& src, std::vector<uint16_t>& dst)
{
    dst.resize(src.size());
    for (size_t i = 0; i < src.size(); i++)
        dst[i] = blas_common::FloatToHalf(src[i]);
}

static void QuantizeToBf16(const std::vector<float>& src, std::vector<uint16_t>& dst)
{
    dst.resize(src.size());
    for (size_t i = 0; i < src.size(); i++)
        dst[i] = blas_common::FloatToBf16(src[i]);
}

static void ConvertHalfToFloat(const std::vector<uint16_t>& src, std::vector<float>& dst)
{
    dst.resize(src.size());
    for (size_t i = 0; i < src.size(); i++)
        dst[i] = blas_common::HalfToFloat(src[i]);
}

static void ConvertBf16ToFloat(const std::vector<uint16_t>& src, std::vector<float>& dst)
{
    dst.resize(src.size());
    for (size_t i = 0; i < src.size(); i++)
        dst[i] = blas_common::Bf16ToFloat(src[i]);
}

// ============================================================
// Test fixture
// ============================================================
class GemvBatchedArch35Test : public BlasTest<GemvBatchedParam> {};

TEST_F(GemvBatchedArch35Test, NullHandle)
{
    float alpha = 1.0f;
    float beta = 0.0f;
    std::vector<float> af(64, 1.0f);
    std::vector<float> xf(8, 1.0f);
    std::vector<float> yf(8, 0.0f);
    aclblasStatus_t ret = aclblasGemvBatchedS_npu(
        nullptr, ACLBLAS_OP_N, 8, 8, &alpha, af.data(), 8, xf.data(), 1, &beta, yf.data(), 1, 1);
    EXPECT_EQ(static_cast<int>(ret), static_cast<int>(ACLBLAS_STATUS_HANDLE_IS_NULLPTR));
}

// issue #1800: alpha/beta 位于 Device 时与 Host 标量调用结果一致
TEST_F(GemvBatchedArch35Test, DeviceScalarsMatchHostCall)
{
    const int m = 8;
    const int n = 4;
    const int lda = 8;
    const int batchCount = 2;
    const float alpha = 1.5f;
    const float beta = 2.0f;
    std::vector<float> a(static_cast<size_t>(batchCount) * lda * n);
    std::vector<float> x(static_cast<size_t>(batchCount) * n);
    std::vector<float> yHost(static_cast<size_t>(batchCount) * m, 0.0f);
    std::vector<float> yDevice(static_cast<size_t>(batchCount) * m, 0.0f);
    for (size_t i = 0; i < a.size(); ++i) {
        a[i] = static_cast<float>((i * 7 + 3) % 11) * 0.25f;
    }
    for (size_t i = 0; i < x.size(); ++i) {
        x[i] = static_cast<float>((i * 5 + 1) % 9) * 0.5f;
    }

    DeviceBuffer dAlpha(sizeof(float));
    DeviceBuffer dBeta(sizeof(float));
    dAlpha.copyFromHost(&alpha, sizeof(float));
    dBeta.copyFromHost(&beta, sizeof(float));

    ASSERT_EQ(
        aclblasGemvBatchedS_npu(
            handle_, ACLBLAS_OP_N, m, n, &alpha, a.data(), lda, x.data(), 1, &beta, yHost.data(), 1, batchCount),
        ACLBLAS_STATUS_SUCCESS);
    ASSERT_EQ(
        aclblasGemvBatchedS_npu(
            handle_, ACLBLAS_OP_N, m, n, static_cast<const float*>(dAlpha.ptr()), a.data(), lda, x.data(), 1,
            static_cast<const float*>(dBeta.ptr()), yDevice.data(), 1, batchCount),
        ACLBLAS_STATUS_SUCCESS);
    EXPECT_EQ(yHost, yDevice);
}

INSTANTIATE_TEST_SUITE_P(
    GemvBatched, GemvBatchedArch35Test,
    ::testing::ValuesIn(GetCasesFromCsv<GemvBatchedParam>(ReplaceFileExtension2Csv(__FILE__))),
    PrintCaseInfoString<GemvBatchedParam>);

static void PrepareGemvBatchedHostInputs(
    const GemvBatchedParam& p, std::vector<float>& aFloat, std::vector<float>& xFloat, std::vector<float>& yFloat,
    int& yCount, size_t& yStride)
{
    // For error cases, use safe dimensions for data generation
    // (m<0 or n<0 would overflow makeBlasArray's size_t parameter)
    const int safeM = std::max(1, std::abs(p.m));
    const int safeN = std::max(1, std::abs(p.n));
    const int safeBatchCount = std::max(1, p.batchCount);
    const int safeLda = std::max(safeM, p.lda);
    const bool isTransN = (p.trans == ACLBLAS_OP_N);
    const int xCount = isTransN ? safeN : safeM;
    yCount = isTransN ? safeM : safeN;
    const size_t xStride = static_cast<size_t>((xCount - 1) * std::abs(p.incx) + 1);
    yStride = static_cast<size_t>((yCount - 1) * std::abs(p.incy) + 1);

    // Generate float data using safe dimensions
    aFloat = makeBlasArray(static_cast<int64_t>(safeBatchCount) * safeLda * safeN, p.a, p.randomSeed);
    xFloat.resize(safeBatchCount * xStride);
    yFloat.resize(safeBatchCount * yStride);
    for (int b = 0; b < safeBatchCount; b++) {
        if (p.x.method != BlasFillMode::M_NULLPTR) {
            auto xBatch = makeBlasStrided(xCount, p.incx, p.x, p.randomSeed + 1 + b);
            for (size_t i = 0; i < xStride; i++)
                xFloat[b * xStride + i] = xBatch[i];
        }
        if (p.y.method != BlasFillMode::M_NULLPTR) {
            auto yBatch = makeBlasStrided(yCount, p.incy, p.y, p.randomSeed + 2 + b);
            for (size_t i = 0; i < yStride; i++)
                yFloat[b * yStride + i] = yBatch[i];
        }
    }
}

// Early-return / error cases — always tested via dtype 1 (S: float in/out)
static void RunGemvBatchedErrorCase(
    aclblasHandle_t handle, const GemvBatchedParam& p, const float* alphaPtr, const float* betaPtr,
    const std::vector<float>& aFloat, const std::vector<float>& xFloat, std::vector<float>& yFloat)
{
    const float* aPtr = (p.a.method == BlasFillMode::M_NULLPTR) ? nullptr : aFloat.data();
    const float* xPtr = (p.x.method == BlasFillMode::M_NULLPTR) ? nullptr : xFloat.data();
    float* yPtr = (p.y.method == BlasFillMode::M_NULLPTR) ? nullptr : yFloat.data();
    const aclblasStatus_t ret = aclblasGemvBatchedS_npu(
        handle, p.trans, p.m, p.n, alphaPtr, aPtr, p.lda, xPtr, p.incx, betaPtr, yPtr, p.incy, p.batchCount);
    EXPECT_EQ(static_cast<int>(ret), static_cast<int>(p.expectResult));
}

static aclblasStatus_t RunGemvBatchedHalfCase(
    aclblasHandle_t handle, const GemvBatchedParam& p, const float* alphaPtr, const float* betaPtr,
    const std::vector<float>& aFloat, const std::vector<float>& xFloat, const std::vector<float>& yFloat,
    std::vector<float>& aGolden, std::vector<float>& xGolden, std::vector<float>& goldenFloat,
    std::vector<float>& npuFloat)
{
    std::vector<uint16_t> aHalf;
    std::vector<uint16_t> xHalf;
    QuantizeToHalf(aFloat, aHalf);
    QuantizeToHalf(xFloat, xHalf);
    QuantizeRoundTripWithHalf(aFloat, aGolden);
    QuantizeRoundTripWithHalf(xFloat, xGolden);
    if (p.dtype == 2) { // HSS: FP16 in, float out
        goldenFloat = yFloat;
        npuFloat = yFloat;
        return aclblasGemvBatchedHSS_npu(
            handle, p.trans, p.m, p.n, alphaPtr, aHalf.data(), p.lda, xHalf.data(), p.incx, betaPtr, npuFloat.data(),
            p.incy, p.batchCount);
    }
    // HSH: FP16 in, FP16 out
    std::vector<uint16_t> yHalf;
    QuantizeToHalf(yFloat, yHalf);
    std::vector<float> yGoldenTmp;
    QuantizeRoundTripWithHalf(yFloat, yGoldenTmp);
    std::vector<uint16_t> yNpu = yHalf;
    const aclblasStatus_t ret = aclblasGemvBatchedHSH_npu(
        handle, p.trans, p.m, p.n, alphaPtr, aHalf.data(), p.lda, xHalf.data(), p.incx, betaPtr, yNpu.data(), p.incy,
        p.batchCount);
    ConvertHalfToFloat(yNpu, npuFloat);
    goldenFloat = yGoldenTmp;
    return ret;
}

static aclblasStatus_t RunGemvBatchedBf16Case(
    aclblasHandle_t handle, const GemvBatchedParam& p, const float* alphaPtr, const float* betaPtr,
    const std::vector<float>& aFloat, const std::vector<float>& xFloat, const std::vector<float>& yFloat,
    std::vector<float>& aGolden, std::vector<float>& xGolden, std::vector<float>& goldenFloat,
    std::vector<float>& npuFloat)
{
    std::vector<uint16_t> aBf16;
    std::vector<uint16_t> xBf16;
    QuantizeToBf16(aFloat, aBf16);
    QuantizeToBf16(xFloat, xBf16);
    QuantizeRoundTripWithBf16(aFloat, aGolden);
    QuantizeRoundTripWithBf16(xFloat, xGolden);
    if (p.dtype == 4) { // TSS: bf16 in, float out
        goldenFloat = yFloat;
        npuFloat = yFloat;
        return aclblasGemvBatchedTSS_npu(
            handle, p.trans, p.m, p.n, alphaPtr, aBf16.data(), p.lda, xBf16.data(), p.incx, betaPtr, npuFloat.data(),
            p.incy, p.batchCount);
    }
    // TST: bf16 in, bf16 out
    std::vector<uint16_t> yBf16;
    QuantizeToBf16(yFloat, yBf16);
    std::vector<float> yGoldenTmp;
    QuantizeRoundTripWithBf16(yFloat, yGoldenTmp);
    std::vector<uint16_t> yNpu = yBf16;
    const aclblasStatus_t ret = aclblasGemvBatchedTST_npu(
        handle, p.trans, p.m, p.n, alphaPtr, aBf16.data(), p.lda, xBf16.data(), p.incx, betaPtr, yNpu.data(), p.incy,
        p.batchCount);
    ConvertBf16ToFloat(yNpu, npuFloat);
    goldenFloat = yGoldenTmp;
    return ret;
}

static void VerifyGemvBatchedOutput(
    int yCount, size_t yStride, const std::vector<float>& npuFloat, const std::vector<float>& goldenFloat,
    const GemvBatchedParam& p)
{
    if (yCount == 0 || p.batchCount == 0 || p.mereThreshold <= 0.0) {
        return;
    }

    // De-stride for verification
    const int absIncy = std::abs(p.incy);
    std::vector<float> npuLogical(p.batchCount * yCount);
    std::vector<float> cpuLogical(p.batchCount * yCount);
    for (int b = 0; b < p.batchCount; b++) {
        for (int i = 0; i < yCount; i++) {
            int yIdx = (p.incy > 0) ? (i * p.incy) : ((yCount - 1 - i) * absIncy);
            npuLogical[b * yCount + i] = npuFloat[b * yStride + yIdx];
            cpuLogical[b * yCount + i] = goldenFloat[b * yStride + yIdx];
        }
    }

    aclDataType outDtype = ACL_FLOAT;
    if (p.dtype == 0 || p.dtype == 2)
        outDtype = ACL_FLOAT16;
    else if (p.dtype == 3 || p.dtype == 4)
        outDtype = ACL_BF16;

    VerifyConfig cfg;
    applyMixedTolerance(cfg, outDtype, cpuLogical.data(), cpuLogical.size());
    EXPECT_TRUE(Verifier::verifyVector(
        npuLogical.data(), cpuLogical.data(), static_cast<size_t>(p.batchCount) * yCount, 1, cfg, p.caseName));
}

TEST_P(GemvBatchedArch35Test, CsvDriven)
{
    const auto& p = GetParam();
    int yCount = 0;
    size_t yStride = 0;
    std::vector<float> aFloat;
    std::vector<float> xFloat;
    std::vector<float> yFloat;
    PrepareGemvBatchedHostInputs(p, aFloat, xFloat, yFloat, yCount, yStride);
    const float* alphaPtr = (p.alphaFill.method == BlasFillMode::M_NULLPTR) ? nullptr : &p.alpha;
    const float* betaPtr = (p.betaFill.method == BlasFillMode::M_NULLPTR) ? nullptr : &p.beta;
    if (p.expectResult != ACLBLAS_STATUS_SUCCESS) {
        RunGemvBatchedErrorCase(handle_, p, alphaPtr, betaPtr, aFloat, xFloat, yFloat);
        return;
    }

    // === Normal case: dispatch by dtype ===
    aclblasStatus_t ret = ACLBLAS_STATUS_SUCCESS;
    std::vector<float> npuFloat(p.batchCount * yStride);
    std::vector<float> goldenFloat(p.batchCount * yStride);
    std::vector<float> aGolden;
    std::vector<float> xGolden;
    if (p.dtype == 0 || p.dtype == 2) {
        ret = RunGemvBatchedHalfCase(
            handle_, p, alphaPtr, betaPtr, aFloat, xFloat, yFloat, aGolden, xGolden, goldenFloat, npuFloat);
    } else if (p.dtype == 3 || p.dtype == 4) {
        ret = RunGemvBatchedBf16Case(
            handle_, p, alphaPtr, betaPtr, aFloat, xFloat, yFloat, aGolden, xGolden, goldenFloat, npuFloat);
    } else if (p.dtype == 1) {
        // S: float in, float out
        aGolden = aFloat;
        xGolden = xFloat;
        npuFloat = yFloat;
        goldenFloat = yFloat;
        ret = aclblasGemvBatchedS_npu(
            handle_, p.trans, p.m, p.n, alphaPtr, aFloat.data(), p.lda, xFloat.data(), p.incx, betaPtr, npuFloat.data(),
            p.incy, p.batchCount);
    } else {
        ASSERT_TRUE(false) << "Unknown dtype: " << p.dtype;
        return;
    }
    ASSERT_EQ(ret, ACLBLAS_STATUS_SUCCESS);

    // Run CPU golden
    aclblasGemvBatched_cpu(
        handle_, p.trans, p.m, p.n, alphaPtr, aGolden.data(), p.lda, xGolden.data(), p.incx, betaPtr,
        goldenFloat.data(), p.incy, p.batchCount);
    VerifyGemvBatchedOutput(yCount, yStride, npuFloat, goldenFloat, p);
}
