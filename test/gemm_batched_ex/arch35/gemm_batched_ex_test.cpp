/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#include "GemmBatchedExArch35Test.h"
#include "verify.h"
#include "blas_test.h"
#include "csv_loader.h"
#include "dtype_utils.h"
#include "device.h"
#include "fill.h"
#include "gemm_batched_ex_param.h"
#include "gemm_batched_ex_golden.h"
#include "gemm_batched_ex_npu_wrapper.h"

// ═══════════════════════════════════════════════════════════════════════════════
// Helper: prepare all batched test data
// ═══════════════════════════════════════════════════════════════════════════════

struct BatchedTestData {
    std::vector<std::vector<uint8_t>> aBatchBytes;
    std::vector<std::vector<uint8_t>> bBatchBytes;
    std::vector<std::vector<uint8_t>> cBatchBytes;
    std::vector<std::vector<float>> aGoldenBatch;
    std::vector<std::vector<float>> bGoldenBatch;
    std::vector<std::vector<float>> cGoldenBatch;
};

inline BatchedTestData GenerateBatchedTestData(const GemmBatchedExParam& p)
{
    BatchedTestData data;
    int safeBatch = std::max(0, p.batchCount);
    int physRowsA = physRows(p.m, p.k, p.transA);
    int physColsA = physCols(p.m, p.k, p.transA);
    int physRowsB = physRows(p.k, p.n, p.transB);
    int physColsB = physCols(p.k, p.n, p.transB);

    data.aBatchBytes.resize(safeBatch);
    data.bBatchBytes.resize(safeBatch);
    data.cBatchBytes.resize(safeBatch);
    data.aGoldenBatch.resize(safeBatch);
    data.bGoldenBatch.resize(safeBatch);
    data.cGoldenBatch.resize(safeBatch);

    for (int b = 0; b < safeBatch; b++) {
        uint32_t batchSeed = p.randomSeed + static_cast<uint32_t>(b * 3);

        auto aFloat = makeBlasMatrix(physRowsA, physColsA, p.lda, p.aFill, batchSeed);
        auto bFloat = makeBlasMatrix(physRowsB, physColsB, p.ldb, p.bFill, batchSeed + 1);
        auto cFloat = makeBlasMatrix(p.m, p.n, p.ldc, p.cFill, batchSeed + 2);

        data.aBatchBytes[b] = QuantizeMatrix(aFloat, p.aFill, p.Atype, p.aarrayNull);
        data.bBatchBytes[b] = QuantizeMatrix(bFloat, p.bFill, p.Btype, p.barrayNull);
        data.cBatchBytes[b] = QuantizeMatrix(cFloat, p.cFill, p.Ctype, p.carrayNull);

        data.aGoldenBatch[b] = PrepareGoldenData(aFloat, p.Atype, p.aarrayNull);
        data.bGoldenBatch[b] = PrepareGoldenData(bFloat, p.Btype, p.barrayNull);
        data.cGoldenBatch[b] = PrepareGoldenData(cFloat, p.Ctype, p.carrayNull);
    }
    return data;
}

// ═══════════════════════════════════════════════════════════════════════════════
// Helper: build pointer arrays for batched GEMM
// ═══════════════════════════════════════════════════════════════════════════════

struct BatchedPtrArrays {
    std::vector<const void*> aPtrArray;
    std::vector<const void*> bPtrArray;
    std::vector<void*> cPtrArray;
};

inline BatchedPtrArrays BuildBatchPtrArrays(BatchedTestData& data, const GemmBatchedExParam& p, int safeBatch)
{
    BatchedPtrArrays ptrs;
    ptrs.aPtrArray.resize(safeBatch, nullptr);
    ptrs.bPtrArray.resize(safeBatch, nullptr);
    ptrs.cPtrArray.resize(safeBatch, nullptr);

    for (int b = 0; b < safeBatch; b++) {
        if (!data.aBatchBytes[b].empty() && !p.aarrayNull)
            ptrs.aPtrArray[b] = data.aBatchBytes[b].data();
        if (!data.bBatchBytes[b].empty() && !p.barrayNull)
            ptrs.bPtrArray[b] = data.bBatchBytes[b].data();
        if (!data.cBatchBytes[b].empty() && !p.carrayNull)
            ptrs.cPtrArray[b] = data.cBatchBytes[b].data();
    }
    return ptrs;
}

// ═══════════════════════════════════════════════════════════════════════════════
// Helper: run NPU, CPU golden, and verify precision per batch
// ═══════════════════════════════════════════════════════════════════════════════

inline void RunAndVerifyBatched(
    const GemmBatchedExParam& p, aclblasHandle_t testHandle, BatchedTestData& data, BatchedPtrArrays& ptrs,
    int safeBatch, const void* alphaPtr, const void* betaPtr, const void* const* aPtrArrPtr,
    const void* const* bPtrArrPtr, void* const* cPtrArrPtr)
{
    aclblasStatus_t ret = aclblasGemmBatchedEx_npu(
        testHandle, p.transA, p.transB, p.m, p.n, p.k, alphaPtr, aPtrArrPtr, p.Atype, p.lda, bPtrArrPtr, p.Btype, p.ldb,
        betaPtr, cPtrArrPtr, p.Ctype, p.ldc, p.batchCount, p.computeType, p.algo);
    ASSERT_EQ(static_cast<int>(ret), static_cast<int>(ACLBLAS_STATUS_SUCCESS));

    if (p.m <= 0 || p.n <= 0 || safeBatch == 0 || cPtrArrPtr == nullptr)
        return;

    VerifyConfig cfg;
    // Precision standard: docs/zh/ops_precision_standard/experimental_standard.md
    // (mixed tolerance: |actual - golden| <= atol + rtol * |golden|, matched_ratio >= 0.99,
    //  max_abs_error <= max(fixed_limit, 32 * ULP)).
    // FP8 input quantization noise dominates precision: use the FP8 input's thresholds.
    auto isFp8Input =
        (p.Atype == ACL_FLOAT8_E4M3FN || p.Atype == ACL_FLOAT8_E5M2 || p.Btype == ACL_FLOAT8_E4M3FN ||
         p.Btype == ACL_FLOAT8_E5M2);
    auto applyStdThreshold = [&cfg](aclDataType dtype) {
        auto d = getMixedToleranceDefaults(dtype);
        applyMixedToleranceInternal(cfg, d);
        cfg.mixedMaxAbsErrorLimit = d.maxAbsErrorLimitFixed;
    };
    if (isFp8Input) {
        // Use the looser of the two FP8 input types (E5M2 rtol 0.5 > E4M3 rtol 0.25).
        auto aTol = getMixedToleranceDefaults(p.Atype);
        auto bTol = getMixedToleranceDefaults(p.Btype);
        applyStdThreshold((bTol.rtol > aTol.rtol) ? p.Btype : p.Atype);
    } else {
        applyStdThreshold(p.Ctype);
    }

    int safeLdc = std::max(1, p.ldc);
    size_t cCount = static_cast<size_t>(safeLdc) * p.n;

    for (int b = 0; b < safeBatch; b++) {
        if (ptrs.cPtrArray[b] == nullptr)
            continue;

        std::vector<float> cNpuFloat = dequantizeFromBytes(data.cBatchBytes[b], p.Ctype, cCount);

        const float* aGoldenPtr = data.aGoldenBatch[b].empty() ? nullptr : data.aGoldenBatch[b].data();
        const float* bGoldenPtr = data.bGoldenBatch[b].empty() ? nullptr : data.bGoldenBatch[b].data();
        float* cGoldenPtr = data.cGoldenBatch[b].empty() ? nullptr : data.cGoldenBatch[b].data();

        const void* goldenAPtr = aGoldenPtr;
        const void* goldenBPtr = bGoldenPtr;
        void* goldenCPtr = cGoldenPtr;
        const void* const goldenAArray[] = {goldenAPtr};
        const void* const goldenBArray[] = {goldenBPtr};
        void* const goldenCArray[] = {goldenCPtr};

        aclblasGemmBatchedEx_cpu(
            testHandle, p.transA, p.transB, p.m, p.n, p.k, alphaPtr, goldenAArray, ACL_FLOAT, p.lda, goldenBArray,
            ACL_FLOAT, p.ldb, betaPtr, goldenCArray, p.Ctype, p.ldc, 1, p.computeType);

        std::string batchCaseName = p.caseName + "_batch" + std::to_string(b);
        EXPECT_TRUE(Verifier::verifyVector(cNpuFloat.data(), cGoldenPtr, cCount, 1, cfg, batchCaseName));
    }
}

// ═══════════════════════════════════════════════════════════════════════════════
// Test fixture
// ═══════════════════════════════════════════════════════════════════════════════

// ── TEST_F: null handle ──
TEST_F(GemmBatchedExArch35Test, Fp32FixturePreservesPrecision)
{
    const std::vector<float> values = {1.0001f, -0.33333334f};
    ASSERT_NE(values[0], blas_common::HalfToFloat(blas_common::FloatToHalf(values[0])));
    for (const auto& token : {"FP32", "ACL_FLOAT"}) {
        const GemmBatchedExParam p(csv_map{{"Atype", token}, {"Btype", token}, {"Ctype", token}});
        ASSERT_EQ(p.Atype, ACL_FLOAT);
        ASSERT_EQ(p.Btype, ACL_FLOAT);
        ASSERT_EQ(p.Ctype, ACL_FLOAT);
        const auto raw = QuantizeMatrix(values, p.aFill, p.Atype, false);
        ASSERT_EQ(raw.size(), values.size() * sizeof(float));
        EXPECT_EQ(dequantizeFromBytes(raw, p.Ctype, values.size()), values);
        EXPECT_EQ(PrepareGoldenData(values, p.Atype, false), values);
        const auto sizes =
            ComputeBatchedBufferSizes(ACLBLAS_OP_N, ACLBLAS_OP_N, 2, 1, 1, 2, 1, 2, p.Atype, p.Btype, p.Ctype);
        EXPECT_EQ(sizes.aBytes, values.size() * sizeof(float));
        EXPECT_EQ(sizes.bBytes, sizeof(float));
        EXPECT_EQ(sizes.cBytes, values.size() * sizeof(float));
        const float one = 1.0f;
        for (int i = 0; i < 2; ++i) {
            const double sum = ComputeBatchedDotProduct(values.data(), &one, i, 0, 1, 2, 1, ACLBLAS_OP_N, ACLBLAS_OP_N);
            EXPECT_EQ(ApplyBatchedAlphaBetaAndQuantize(sum, 0.0f, one, 0.0f, p.Atype, p.Btype, p.Ctype), values[i]);
        }
    }
}

TEST_F(GemmBatchedExArch35Test, NullHandle)
{
    float alpha = 1.0f;
    float beta = 0.0f;
    aclblasStatus_t ret = aclblasGemmBatchedEx_npu(
        nullptr, ACLBLAS_OP_N, ACLBLAS_OP_N, 8, 8, 8, &alpha, nullptr, ACL_FLOAT16, 8, nullptr, ACL_FLOAT16, 8, &beta,
        nullptr, ACL_FLOAT16, 8, 4, ACLBLAS_COMPUTE_32F);
    EXPECT_EQ(static_cast<int>(ret), static_cast<int>(ACLBLAS_STATUS_HANDLE_IS_NULLPTR));
}

// ── TEST_F: Device 标量指针被位置校验拒绝（issue #1976）──
TEST_F(GemmBatchedExArch35Test, DeviceScalarsRejected)
{
    // alpha/beta 按 API 契约为 Host 内存指针；校验统一前移至 FP32 委托分支之前，所有
    // dtype 组合（含 FP32）在解引用前以指针位置校验拒绝 Device 指针并返回 INVALID_VALUE
    // （与 aclblasGemmEx / gemm_strided_batched_ex DeviceScalarsRejected 口径一致）。
    // 数组与矩阵指针均有效（batchCount=1、m=n=k=4），确保校验是唯一拒绝来源：
    // 旧实现会走到 ReadAlphaBeta 的 Host 解引用，无法返回干净的 INVALID_VALUE。
    constexpr int kBatchDim = 4;
    constexpr int kBatchCount = 1;
    // 标量与矩阵统一走表驱动分配，释放顺序与分配相反
    void* bufs[5] = {nullptr, nullptr, nullptr, nullptr, nullptr};
    const size_t scalarBytes = sizeof(float);
    const size_t matrixBytes = static_cast<size_t>(kBatchDim) * kBatchDim * sizeof(float);
    for (int i = 0; i < 2; ++i) {
        ASSERT_EQ(aclrtMalloc(&bufs[i], scalarBytes, ACL_MEM_MALLOC_HUGE_FIRST), ACL_SUCCESS);
    }
    for (int i = 2; i < 5; ++i) {
        ASSERT_EQ(aclrtMalloc(&bufs[i], matrixBytes, ACL_MEM_MALLOC_HUGE_FIRST), ACL_SUCCESS);
    }
    void* dAlpha = bufs[0];
    void* dBeta = bufs[1];
    const void* aTable[kBatchCount] = {bufs[2]};
    const void* bTable[kBatchCount] = {bufs[3]};
    void* cTable[kBatchCount] = {bufs[4]};
    // FP32 dtype combination，双侧 Device 标量（FP32 委托分支前统一拦截，检视意见口径）
    EXPECT_EQ(
        static_cast<int>(aclblasGemmBatchedEx_npu(
            handle_, ACLBLAS_OP_N, ACLBLAS_OP_N, kBatchDim, kBatchDim, kBatchDim, dAlpha, aTable, ACL_FLOAT, kBatchDim,
            bTable, ACL_FLOAT, kBatchDim, dBeta, cTable, ACL_FLOAT, kBatchDim, kBatchCount, ACLBLAS_COMPUTE_32F)),
        static_cast<int>(ACLBLAS_STATUS_INVALID_VALUE));
    // FP16 dtype combination，双侧 Device 标量
    EXPECT_EQ(
        static_cast<int>(aclblasGemmBatchedEx_npu(
            handle_, ACLBLAS_OP_N, ACLBLAS_OP_N, kBatchDim, kBatchDim, kBatchDim, dAlpha, aTable, ACL_FLOAT16,
            kBatchDim, bTable, ACL_FLOAT16, kBatchDim, dBeta, cTable, ACL_FLOAT16, kBatchDim, kBatchCount,
            ACLBLAS_COMPUTE_32F)),
        static_cast<int>(ACLBLAS_STATUS_INVALID_VALUE));
    // BF16 dtype combination，双侧 Device 标量
    EXPECT_EQ(
        static_cast<int>(aclblasGemmBatchedEx_npu(
            handle_, ACLBLAS_OP_N, ACLBLAS_OP_N, kBatchDim, kBatchDim, kBatchDim, dAlpha, aTable, ACL_BF16, kBatchDim,
            bTable, ACL_BF16, kBatchDim, dBeta, cTable, ACL_BF16, kBatchDim, kBatchCount, ACLBLAS_COMPUTE_32F)),
        static_cast<int>(ACLBLAS_STATUS_INVALID_VALUE));
    // FP8 dtype combination（FP8 配 COMPUTE_32F），双侧 Device 标量
    EXPECT_EQ(
        static_cast<int>(aclblasGemmBatchedEx_npu(
            handle_, ACLBLAS_OP_N, ACLBLAS_OP_N, kBatchDim, kBatchDim, kBatchDim, dAlpha, aTable, ACL_FLOAT8_E4M3FN,
            kBatchDim, bTable, ACL_FLOAT8_E5M2, kBatchDim, dBeta, cTable, ACL_FLOAT16, kBatchDim, kBatchCount,
            ACLBLAS_COMPUTE_32F)),
        static_cast<int>(ACLBLAS_STATUS_INVALID_VALUE));
    // beta 单侧 Device 标量（FP16）
    float alphaHost = 1.0f;
    EXPECT_EQ(
        static_cast<int>(aclblasGemmBatchedEx_npu(
            handle_, ACLBLAS_OP_N, ACLBLAS_OP_N, kBatchDim, kBatchDim, kBatchDim, &alphaHost, aTable, ACL_FLOAT16,
            kBatchDim, bTable, ACL_FLOAT16, kBatchDim, dBeta, cTable, ACL_FLOAT16, kBatchDim, kBatchCount,
            ACLBLAS_COMPUTE_32F)),
        static_cast<int>(ACLBLAS_STATUS_INVALID_VALUE));
    for (int i = 4; i >= 0; --i) {
        ASSERT_EQ(aclrtFree(bufs[i]), ACL_SUCCESS);
    }
}

namespace {
constexpr int BETA_ZERO_M = 16;
constexpr int BETA_ZERO_N = 2;
constexpr int BETA_ZERO_K = 16;
constexpr int BETA_ZERO_LDC = 32;
constexpr int BETA_ZERO_BATCH_COUNT = 2;
constexpr size_t BETA_ZERO_GUARD = 16;
constexpr size_t BETA_ZERO_C_COUNT = BETA_ZERO_LDC * BETA_ZERO_N + 2 * BETA_ZERO_GUARD;
constexpr uint16_t BETA_ZERO_SENTINEL = 0x3555;
constexpr uint16_t BETA_ZERO_FP16_NAN = 0x7e00;

void InitBetaZeroC(std::vector<uint16_t>& actual, std::vector<float>& golden)
{
    actual.assign(BETA_ZERO_C_COUNT, BETA_ZERO_SENTINEL);
    golden.assign(BETA_ZERO_C_COUNT, blas_common::HalfToFloat(BETA_ZERO_SENTINEL));
    for (int col = 0; col < BETA_ZERO_N; ++col) {
        for (int row = 0; row < BETA_ZERO_M; ++row) {
            const size_t index = BETA_ZERO_GUARD + col * BETA_ZERO_LDC + row;
            actual[index] = 0x8000; // FP16 -0.0
            golden[index] = -0.0f;
        }
    }
    const size_t nanIndex = BETA_ZERO_GUARD + BETA_ZERO_LDC + BETA_ZERO_M - 1;
    actual[nanIndex] = BETA_ZERO_FP16_NAN;
    golden[nanIndex] = blas_common::HalfToFloat(BETA_ZERO_FP16_NAN);
}

void ExpectBetaZeroC(const std::vector<uint16_t>& actual, const std::vector<float>& golden)
{
    for (size_t index = 0; index < BETA_ZERO_C_COUNT; ++index) {
        SCOPED_TRACE(::testing::Message() << "index=" << index);
        const bool logical = index >= BETA_ZERO_GUARD && index < BETA_ZERO_GUARD + BETA_ZERO_LDC * BETA_ZERO_N &&
                             (index - BETA_ZERO_GUARD) % BETA_ZERO_LDC < BETA_ZERO_M;
        if (logical) {
            EXPECT_EQ(blas_common::BitCast<uint32_t>(golden[index]), 0U);
            EXPECT_EQ(actual[index], 0U); // FP16 +0.0, not merely numerically equal
        } else {
            EXPECT_EQ(actual[index], BETA_ZERO_SENTINEL) << "C guard or padding changed";
        }
    }
}
aclblasStatus_t RunBetaZeroGolden(aclblasHandle_t handle, float alpha, int reduction, void* const* goldenC)
{
    const float beta = 0.0f;
    const std::vector<float> goldenAB(BETA_ZERO_M * BETA_ZERO_K, 0.0f);
    const void* goldenA[] = {goldenAB.data(), goldenAB.data()};
    const void* goldenB[] = {goldenAB.data(), goldenAB.data()};
    return aclblasGemmBatchedEx_cpu(
        handle, ACLBLAS_OP_N, ACLBLAS_OP_N, BETA_ZERO_M, BETA_ZERO_N, reduction, &alpha, goldenA, ACL_FLOAT16,
        BETA_ZERO_M, goldenB, ACL_FLOAT16, BETA_ZERO_K, &beta, goldenC, ACL_FLOAT16, BETA_ZERO_LDC,
        BETA_ZERO_BATCH_COUNT, ACLBLAS_COMPUTE_32F);
}

} // namespace

TEST_F(GemmBatchedExArch35Test, BetaZeroClearsNegativeZero)
{
    const std::vector<uint16_t> ab(BETA_ZERO_M * BETA_ZERO_K, 0);
    DeviceBuffer aDevice(ab.size() * sizeof(uint16_t));
    DeviceBuffer bDevice(ab.size() * sizeof(uint16_t));
    aDevice.copyFromHost(ab.data(), aDevice.size());
    bDevice.copyFromHost(ab.data(), bDevice.size());
    const void* aPtrs[] = {aDevice.ptr(), aDevice.ptr()};
    const void* bPtrs[] = {bDevice.ptr(), bDevice.ptr()};
    DeviceBuffer aArray(sizeof(aPtrs));
    DeviceBuffer bArray(sizeof(bPtrs));
    aArray.copyFromHost(aPtrs, sizeof(aPtrs));
    bArray.copyFromHost(bPtrs, sizeof(bPtrs));
    std::array<DeviceBuffer, BETA_ZERO_BATCH_COUNT> cDevice = {
        DeviceBuffer(BETA_ZERO_C_COUNT * sizeof(uint16_t)), DeviceBuffer(BETA_ZERO_C_COUNT * sizeof(uint16_t))};
    void* cPtrs[] = {
        cDevice[0].bytePtr() + BETA_ZERO_GUARD * sizeof(uint16_t),
        cDevice[1].bytePtr() + BETA_ZERO_GUARD * sizeof(uint16_t)};
    DeviceBuffer cArray(sizeof(cPtrs));
    cArray.copyFromHost(cPtrs, sizeof(cPtrs));

    // Both beta-only entry paths must clear -0.0 and NaN without reading C.
    for (bool zeroK : {false, true}) {
        SCOPED_TRACE(zeroK ? "k=0" : "alpha=0");
        const float alpha = zeroK ? 1.0f : 0.0f;
        const float beta = 0.0f;
        const int reduction = zeroK ? 0 : BETA_ZERO_K;
        std::array<std::vector<uint16_t>, BETA_ZERO_BATCH_COUNT> actual;
        std::array<std::vector<float>, BETA_ZERO_BATCH_COUNT> golden;
        void* goldenC[BETA_ZERO_BATCH_COUNT];
        for (int batch = 0; batch < BETA_ZERO_BATCH_COUNT; ++batch) {
            InitBetaZeroC(actual[batch], golden[batch]);
            cDevice[batch].copyFromHost(actual[batch].data(), cDevice[batch].size());
            goldenC[batch] = golden[batch].data() + BETA_ZERO_GUARD;
        }
        ASSERT_EQ(RunBetaZeroGolden(handle_, alpha, reduction, goldenC), ACLBLAS_STATUS_SUCCESS);
        ASSERT_EQ(
            aclblasGemmBatchedEx(
                handle_, ACLBLAS_OP_N, ACLBLAS_OP_N, BETA_ZERO_M, BETA_ZERO_N, reduction, &alpha,
                static_cast<const void* const*>(aArray.ptr()), ACL_FLOAT16, BETA_ZERO_M,
                static_cast<const void* const*>(bArray.ptr()), ACL_FLOAT16, BETA_ZERO_K, &beta,
                static_cast<void* const*>(cArray.ptr()), ACL_FLOAT16, BETA_ZERO_LDC, BETA_ZERO_BATCH_COUNT,
                ACLBLAS_COMPUTE_32F, ACLBLAS_GEMM_DEFAULT),
            ACLBLAS_STATUS_SUCCESS);
        ASSERT_EQ(aclrtSynchronizeStream(stream_), ACL_SUCCESS);
        for (int batch = 0; batch < BETA_ZERO_BATCH_COUNT; ++batch) {
            cDevice[batch].copyToHost(actual[batch].data(), cDevice[batch].size());
            SCOPED_TRACE(::testing::Message() << "batch=" << batch);
            ExpectBetaZeroC(actual[batch], golden[batch]);
        }
    }
}

INSTANTIATE_TEST_SUITE_P(
    GemmBatchedEx, GemmBatchedExArch35Test,
    ::testing::ValuesIn(GetCasesFromCsv<GemmBatchedExParam>(ReplaceFileExtension2Csv(__FILE__))),
    PrintCaseInfoString<GemmBatchedExParam>);

TEST_P(GemmBatchedExArch35Test, CsvDriven)
{
    const auto& p = GetParam();

    aclblasHandle_t testHandle = GemmBatchedExArch35Test::handle_;
    if (p.description.find("handle_null") != std::string::npos) {
        testHandle = nullptr;
    }

    int safeBatch = std::max(0, p.batchCount);
    auto data = GenerateBatchedTestData(p);
    auto ptrs = BuildBatchPtrArrays(data, p, safeBatch);

    // Scalar pointers
    const void* alphaPtr = (p.alphaNull) ? nullptr : &p.alpha;
    const void* betaPtr = (p.betaNull) ? nullptr : &p.beta;
    const void* const* aPtrArrPtr = (p.aarrayNull || safeBatch == 0) ? nullptr : ptrs.aPtrArray.data();
    const void* const* bPtrArrPtr = (p.barrayNull || safeBatch == 0) ? nullptr : ptrs.bPtrArray.data();
    void* const* cPtrArrPtr = (p.carrayNull || safeBatch == 0) ? nullptr : ptrs.cPtrArray.data();

    // Early return for error cases
    if (p.expectResult != ACLBLAS_STATUS_SUCCESS) {
        aclblasStatus_t ret = aclblasGemmBatchedEx_npu(
            testHandle, p.transA, p.transB, p.m, p.n, p.k, alphaPtr, aPtrArrPtr, p.Atype, p.lda, bPtrArrPtr, p.Btype,
            p.ldb, betaPtr, cPtrArrPtr, p.Ctype, p.ldc, p.batchCount, p.computeType, p.algo);
        EXPECT_EQ(static_cast<int>(ret), static_cast<int>(p.expectResult));
        return;
    }

    RunAndVerifyBatched(p, testHandle, data, ptrs, safeBatch, alphaPtr, betaPtr, aPtrArrPtr, bPtrArrPtr, cPtrArrPtr);
}
