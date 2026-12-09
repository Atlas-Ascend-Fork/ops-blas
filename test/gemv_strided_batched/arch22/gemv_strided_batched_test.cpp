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
#include <climits>
#include <cstring>
#include <random>
#include <stdexcept>
#include <vector>

#include "verify.h"
#include "blas_test.h"
#include "csv_loader.h"
#include "gemv_strided_batched_param.h"
#include "gemv_strided_batched_golden.h"
#include "gemv_strided_batched_npu_wrapper.h"

static uint16_t FloatToHalf(float val) { return aclFloatToFloat16(val); }

static float HalfToFloat(uint16_t bits) { return aclFloat16ToFloat(bits); }

static uint16_t FloatToBf16(float val)
{
    uint32_t bits = 0;
    if (memcpy_s(&bits, sizeof(bits), &val, sizeof(val)) != 0) {
        ADD_FAILURE() << "Failed to read BF16 input bits";
        return 0;
    }
    if ((bits & 0x7fffffffU) > 0x7f800000U) {
        return static_cast<uint16_t>((bits >> 16) | 0x40U);
    }
    return static_cast<uint16_t>((bits + 0x7fffU + ((bits >> 16) & 1U)) >> 16);
}

static float Bf16ToFloat(uint16_t b)
{
    const uint32_t f = static_cast<uint32_t>(b) << 16;
    float r = 0.0F;
    if (memcpy_s(&r, sizeof(r), &f, sizeof(f)) != 0) {
        ADD_FAILURE() << "Failed to expand BF16 input bits";
        return 0.0F;
    }
    return r;
}

static void QuantizeSbVec(const std::vector<float>& src, std::vector<uint16_t>& dst, bool isBf16)
{
    dst.resize(src.size());
    for (size_t i = 0U; i < src.size(); ++i) {
        dst[i] = isBf16 ? FloatToBf16(src[i]) : FloatToHalf(src[i]);
    }
}

static void DequantizeSbVec(const std::vector<uint16_t>& src, std::vector<float>& dst, bool isBf16)
{
    dst.resize(src.size());
    for (size_t i = 0U; i < src.size(); ++i) {
        dst[i] = isBf16 ? Bf16ToFloat(src[i]) : HalfToFloat(src[i]);
    }
}

static void QuantizeSbRoundTrip(const std::vector<float>& src, std::vector<float>& dst, bool isBf16)
{
    dst.resize(src.size());
    for (size_t i = 0U; i < src.size(); ++i) {
        dst[i] = isBf16 ? Bf16ToFloat(FloatToBf16(src[i])) : HalfToFloat(FloatToHalf(src[i]));
    }
}

static aclblasStatus_t RunGemvSbNpuCase(
    aclblasHandle_t handle, const GemvStridedBatchedParam& p, const std::vector<float>& aFloat,
    const std::vector<float>& xFloat, const std::vector<float>& yFloat, std::vector<float>& aGolden,
    std::vector<float>& xGolden, std::vector<float>& goldenFloat, std::vector<float>& npuFloat)
{
    if (p.dtype == 1) {
        aGolden = aFloat;
        xGolden = xFloat;
        goldenFloat = yFloat;
        npuFloat = yFloat;
        return GemvStridedBatchedNpuImpl(handle, p, aFloat, xFloat, npuFloat, aclblasSgemvStridedBatched);
    }
    const bool isBf16 = (p.dtype == 3 || p.dtype == 4);
    const bool outIsFloat = (p.dtype == 2 || p.dtype == 4);
    std::vector<uint16_t> aQ;
    std::vector<uint16_t> xQ;
    QuantizeSbVec(aFloat, aQ, isBf16);
    QuantizeSbVec(xFloat, xQ, isBf16);
    QuantizeSbRoundTrip(aFloat, aGolden, isBf16);
    QuantizeSbRoundTrip(xFloat, xGolden, isBf16);
    if (outIsFloat) {
        goldenFloat = yFloat;
        npuFloat = yFloat;
        return GemvStridedBatchedNpuImpl(
            handle, p, aQ, xQ, npuFloat, isBf16 ? aclblasTSSgemvStridedBatched : aclblasHSSgemvStridedBatched);
    }
    std::vector<uint16_t> yNpu;
    QuantizeSbVec(yFloat, yNpu, isBf16);
    QuantizeSbRoundTrip(yFloat, goldenFloat, isBf16);
    const auto ret = GemvStridedBatchedNpuImpl(
        handle, p, aQ, xQ, yNpu, isBf16 ? aclblasTSTgemvStridedBatched : aclblasHSHgemvStridedBatched);
    DequantizeSbVec(yNpu, npuFloat, isBf16);
    return ret;
}

// Both signs of incy select the same physical offsets. Padding and gaps
// must retain their input value, including the sign bit of a stored zero.
static void VerifyUntouchedOutput(
    const GemvStridedBatchedParam& p, size_t count, const std::vector<float>& actual,
    const std::vector<float>& expected)
{
    ASSERT_EQ(actual.size(), expected.size());
    const auto step = static_cast<size_t>(std::abs(static_cast<int64_t>(p.incy)));
    const auto stride = static_cast<size_t>(p.stridey);
    ASSERT_GT(step, 0U);
    ASSERT_GT(stride, 0U);
    if (step == 1U && count == stride) {
        return;
    }
    for (size_t i = 0; i < actual.size(); ++i) {
        const size_t offset = p.batchCount == 1 ? i : i % stride;
        if ((offset % step != 0U || offset / step >= count) &&
            std::memcmp(&actual[i], &expected[i], sizeof(float)) != 0) {
            ADD_FAILURE() << p.caseName << " overwrote output padding at element " << i;
            return;
        }
    }
}

static void VerifyGemvSbOutput(
    const GemvStridedBatchedParam& p, int yCount, const std::vector<float>& npuFloat,
    const std::vector<float>& goldenFloat)
{
    if (p.m == 0 || p.n == 0 || p.batchCount == 0) {
        ASSERT_EQ(npuFloat.size(), goldenFloat.size());
        if (!npuFloat.empty()) {
            EXPECT_EQ(std::memcmp(npuFloat.data(), goldenFloat.data(), npuFloat.size() * sizeof(float)), 0);
        }
        return;
    }
    if (p.mereThreshold <= 0.0) {
        return;
    }
    VerifyUntouchedOutput(p, static_cast<size_t>(yCount), npuFloat, goldenFloat);
    const auto step = std::abs(static_cast<int64_t>(p.incy));
    std::vector<float> npuLogical(static_cast<size_t>(p.batchCount) * static_cast<size_t>(yCount));
    std::vector<float> cpuLogical(static_cast<size_t>(p.batchCount) * static_cast<size_t>(yCount));
    for (int b = 0; b < p.batchCount; ++b) {
        for (int i = 0; i < yCount; ++i) {
            const auto yIdx = (p.incy > 0 ? i : yCount - 1 - i) * step;
            npuLogical[static_cast<size_t>(b) * yCount + i] = npuFloat[static_cast<size_t>(b) * p.stridey + yIdx];
            cpuLogical[static_cast<size_t>(b) * yCount + i] = goldenFloat[static_cast<size_t>(b) * p.stridey + yIdx];
        }
    }
    // tolerance tier follows the OUTPUT dtype: HSS/TSS accumulate in FP32,
    // so they must use the FP32 tier (aligned with the arch35 implementation)
    aclDataType outDtype = ACL_FLOAT;
    if (p.dtype == 0) {
        outDtype = ACL_FLOAT16;
    } else if (p.dtype == 3) {
        outDtype = ACL_BF16;
    }
    VerifyConfig cfg;
    applyMixedTolerance(cfg, outDtype, cpuLogical.data(), cpuLogical.size());
    EXPECT_TRUE(Verifier::verifyVector(
        npuLogical.data(), cpuLogical.data(), static_cast<size_t>(p.batchCount) * yCount, 1, cfg, p.caseName));
}

class GemvStridedBatchedTest : public BlasTest<GemvStridedBatchedParam> {};

TEST_F(GemvStridedBatchedTest, NullHandle)
{
    float alpha = 1.0F;
    float beta = 0.0F;
    std::vector<float> af(64, 1.0F);
    std::vector<float> xf(8, 1.0F);
    std::vector<float> yf(8, 0.0F);
    const aclblasStatus_t ret = aclblasSgemvStridedBatched(
        nullptr, ACLBLAS_OP_N, 8, 8, &alpha, af.data(), 8, 64, xf.data(), 1, 8, &beta, yf.data(), 1, 8, 1);
    EXPECT_EQ(static_cast<int>(ret), static_cast<int>(ACLBLAS_STATUS_HANDLE_IS_NULLPTR));
}

TEST_F(GemvStridedBatchedTest, BatchOffsetOverflow)
{
    float alpha = 1.0F;
    float beta = 0.0F;
    float value = 0.0F;
    EXPECT_EQ(
        aclblasSgemvStridedBatched(
            handle_, ACLBLAS_OP_N, 1, 1, &alpha, &value, 1, INT64_MAX, &value, 1, 1, &beta, &value, 1, 1, 2),
        ACLBLAS_STATUS_INVALID_VALUE);
    EXPECT_EQ(
        aclblasSgemvStridedBatched(
            handle_, ACLBLAS_OP_N, 0, 1, &alpha, nullptr, 1, INT64_MAX, nullptr, 1, INT64_MAX, &beta, nullptr, 1,
            INT64_MAX, 2),
        ACLBLAS_STATUS_SUCCESS);
}

INSTANTIATE_TEST_SUITE_P(
    GemvStridedBatched, GemvStridedBatchedTest,
    ::testing::ValuesIn(GetCasesFromCsv<GemvStridedBatchedParam>(ReplaceFileExtension2Csv(__FILE__))),
    PrintCaseInfoString<GemvStridedBatchedParam>);

// A batch stride locates the next batch. A single batch needs only its physical span.
static int64_t StorageElements(int batches, int64_t stride, int64_t span)
{
    if (batches == 1) {
        return span;
    }
    const int64_t tail = std::max(stride, span);
    if (stride <= 0 || stride > (INT64_MAX - tail) / (batches - 1)) {
        throw std::length_error("GemvStridedBatched fixture batch extent exceeds int64");
    }
    return (batches - 1) * stride + tail;
}

static std::vector<float> MakeBatchVector(
    int batches, int count, int inc, int64_t stride, const BlasFillMode& fill, uint32_t seed)
{
    const int64_t step = std::abs(static_cast<int64_t>(inc));
    const int64_t span = 1 + (count - 1) * step;
    std::vector<float> data(StorageElements(batches, stride, span), 0.0F);
    for (int b = 0; b < batches; ++b) {
        const uint32_t batchSeed = seed + b;
        std::mt19937 rng(batchSeed == 0 ? 42 : batchSeed);
        auto gen = createGenerator(fill, rng);
        for (int i = 0; i < count; ++i) {
            const int64_t offset = (inc > 0 ? i : count - 1 - i) * step;
            data[b * stride + offset] = gen->at(i);
        }
    }
    return data;
}

TEST_P(GemvStridedBatchedTest, CsvDriven)
{
    const auto& p = GetParam();
    const int xCount = p.trans == ACLBLAS_OP_N ? p.n : p.m;
    const int yCount = p.trans == ACLBLAS_OP_N ? p.m : p.n;
    std::vector<float> aFloat, xFloat, yFloat;
    if (p.expectResult == ACLBLAS_STATUS_SUCCESS && p.batchCount > 0 && p.m > 0 && p.n > 0) {
        const int64_t aSpan = static_cast<int64_t>(p.lda) * p.n;
        aFloat = makeBlasArray(StorageElements(p.batchCount, p.strideA, aSpan), p.a, p.randomSeed);
        xFloat = MakeBatchVector(p.batchCount, xCount, p.incx, p.stridex, p.x, p.randomSeed + 1);
        yFloat = MakeBatchVector(p.batchCount, yCount, p.incy, p.stridey, p.y, p.randomSeed + 2);
    } else {
        // Negative and quick-return cases exercise the public API without allocating the rejected dimensions.
        aFloat.resize(p.a.method != BlasFillMode::M_NULLPTR);
        xFloat.resize(p.x.method != BlasFillMode::M_NULLPTR);
        yFloat.resize(p.y.method != BlasFillMode::M_NULLPTR, -3.25F);
    }

    std::vector<float> aGolden;
    std::vector<float> xGolden;
    std::vector<float> goldenFloat;
    std::vector<float> npuFloat;
    const aclblasStatus_t ret = RunGemvSbNpuCase(
        GemvStridedBatchedTest::handle_, p, aFloat, xFloat, yFloat, aGolden, xGolden, goldenFloat, npuFloat);
    ASSERT_EQ(ret, p.expectResult);
    if (ret != ACLBLAS_STATUS_SUCCESS) {
        return;
    }
    aclblasGemvStridedBatched_cpu(
        p.trans, p.m, p.n, p.alpha, aGolden.data(), p.lda, p.strideA, xGolden.data(), p.incx, p.stridex, p.beta,
        goldenFloat.data(), p.incy, p.stridey, p.batchCount);
    VerifyGemvSbOutput(p, yCount, npuFloat, goldenFloat);
}
