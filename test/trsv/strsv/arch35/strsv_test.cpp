/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cstdint>
#include <vector>

#include "verify.h"
#include "blas_test.h"
#include "csv_loader.h"
#include "device.h"
#include "trsv_param.h"
#include "trsv_golden.h"
#include "strsv_npu_wrapper.h"

class TrsvArch35Test : public BlasTest<TrsvParam> {};

// issue #1252: UNIT 三角求解忽略存储对角线，原"对角线增强"对 UNIT 用例不生效，
// 大维度随机单位三角阵求解数值爆炸（golden 与 NPU 均出现大量 NaN）。据此分流：
// NON_UNIT 沿用对角线增强；UNIT 改为按同一 boost 缩放全部非对角元，使矩阵成为
// 对角占优的单位三角阵（I + 小扰动），求解数值稳定且 golden 与 NPU 侧数据一致。
inline void StabilizeTrsvTestMatrix(std::vector<float>& aHost, int64_t allocN, int64_t allocLda, aclblasDiagType_t diag)
{
    if (aHost.empty()) {
        return;
    }
    const float boost = std::max(5.0f, static_cast<float>(allocN));
    if (diag != ACLBLAS_UNIT) {
        for (int64_t i = 0; i < allocN; i++) {
            float& diagVal = aHost[i + i * allocLda];
            diagVal += (diagVal >= 0.0f ? boost : -boost);
        }
        return;
    }
    for (int64_t col = 0; col < allocN; col++) {
        for (int64_t row = 0; row < allocN; row++) {
            if (row != col) {
                aHost[col * allocLda + row] /= boost;
            }
        }
    }
}

TEST_F(TrsvArch35Test, NullHandle)
{
    // aclblasStrsv host checks handle first: null handle returns
    // ACLBLAS_STATUS_HANDLE_IS_NULLPTR.
    aclblasStatus_t ret =
        aclblasStrsv_npu(nullptr, ACLBLAS_LOWER, ACLBLAS_OP_N, ACLBLAS_NON_UNIT, 5, nullptr, 5, nullptr, 1);
    EXPECT_EQ(ret, ACLBLAS_STATUS_HANDLE_IS_NULLPTR);
}

// issue #1406: INT32_MIN 步长必须在 host 校验被拒绝（n=2 时 int64 跨度守卫放行 2^31
// 而 kernel 按 uint32 寻址回绕，仅新分支拦截）。哑设备缓冲直调公开接口，期望值写死
// INVALID_VALUE，保证该校验被移除时用例失败。
TEST_F(TrsvArch35Test, IncxInt32MinRejected)
{
    void* dA = nullptr;
    void* dX = nullptr;
    ASSERT_EQ(aclrtMalloc(&dA, 4 * sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST), ACL_SUCCESS);
    ASSERT_EQ(aclrtMalloc(&dX, 4 * sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST), ACL_SUCCESS);
    aclblasStatus_t minRet = aclblasStrsv(
        TrsvArch35Test::handle_, ACLBLAS_LOWER, ACLBLAS_OP_N, ACLBLAS_NON_UNIT, 2, static_cast<const float*>(dA), 2,
        static_cast<float*>(dX), INT32_MIN);
    EXPECT_EQ(static_cast<int>(minRet), static_cast<int>(ACLBLAS_STATUS_INVALID_VALUE));
    aclrtFree(dA);
    aclrtFree(dX);
}

INSTANTIATE_TEST_SUITE_P(
    Trsv, TrsvArch35Test, ::testing::ValuesIn(GetCasesFromCsv<TrsvParam>(ReplaceFileExtension2Csv(__FILE__))),
    PrintCaseInfoString<TrsvParam>);

TEST_P(TrsvArch35Test, CsvDriven)
{
    const auto& p = GetParam();

    const int64_t allocN = std::max(int64_t(1), std::abs(p.n));
    const int64_t allocLda = std::max(allocN, p.lda);

    // ── Generate A matrix ──
    auto aHost = makeBlasArray(allocLda * allocN, p.A, p.randomSeed);
    StabilizeTrsvTestMatrix(aHost, allocN, allocLda, p.diag);

    // ── Generate x vector (RHS) with stride ──
    const int ni = static_cast<int>(p.n);
    auto xHost = makeBlasStrided(std::abs(ni), static_cast<int>(p.incx), p.x, p.randomSeed);

    // ── Save golden copy before NPU modifies xHost in-place ──
    std::vector<float> golden = xHost;

    const bool validEmpty = p.n == 0 && p.expectResult == ACLBLAS_STATUS_SUCCESS;
    constexpr size_t emptyBufferBytes = sizeof(float);

    // Allocate device buffers unconditionally; empty payloads reserve one float.
    const bool needDevA = !aHost.empty() && p.n > 0;
    const bool needDevX = !xHost.empty() && p.n > 0;

    size_t aBytes =
        needDevA ? (static_cast<size_t>(allocLda) * static_cast<size_t>(allocN) * sizeof(float)) : emptyBufferBytes;
    DeviceBuffer aDev(aBytes);
    if (needDevA) {
        aDev.copyFromHost(aHost.data(), aBytes);
    }

    size_t xBytes =
        needDevX ? ((static_cast<size_t>(std::abs(p.incx)) * static_cast<size_t>(std::max(int64_t(1), p.n) - 1) + 1) *
                    sizeof(float)) :
                   emptyBufferBytes;
    DeviceBuffer xDev(xBytes);
    if (needDevX) {
        xDev.copyFromHost(xHost.data(), xBytes);
    }

    if (validEmpty) {
        const float emptyValue = 0.0f;
        aDev.copyFromHost(&emptyValue, sizeof(emptyValue));
        xDev.copyFromHost(&emptyValue, sizeof(emptyValue));
    }

    // Successful empty operations still require non-null device pointers.
    const float* aDevPtr = (needDevA || validEmpty) ? static_cast<const float*>(aDev.ptr()) : nullptr;
    float* xDevPtr = (needDevX || validEmpty) ? static_cast<float*>(xDev.ptr()) : nullptr;

    if (validEmpty) {
        ASSERT_NE(aDevPtr, nullptr);
        ASSERT_NE(xDevPtr, nullptr);
    }

    // ── Execute NPU ──
    aclblasStatus_t ret =
        aclblasStrsv_npu(TrsvArch35Test::handle_, p.uplo, p.trans, p.diag, p.n, aDevPtr, p.lda, xDevPtr, p.incx);

    // ── Verify ──
    if (p.expectResult != ACLBLAS_STATUS_SUCCESS) {
        EXPECT_EQ(static_cast<int>(ret), static_cast<int>(p.expectResult));
        return;
    }
    ASSERT_EQ(static_cast<int>(ret), static_cast<int>(ACLBLAS_STATUS_SUCCESS))
        << "Unexpected NPU error code: " << static_cast<int>(ret);

    if (validEmpty) {
        EXPECT_EQ(aclblasStrsv_npu(TrsvArch35Test::handle_, p.uplo, p.trans, p.diag, p.n,
                                  nullptr, p.lda, xDevPtr, p.incx), ACLBLAS_STATUS_INVALID_VALUE);
        EXPECT_EQ(aclblasStrsv_npu(TrsvArch35Test::handle_, p.uplo, p.trans, p.diag, p.n,
                                  aDevPtr, p.lda, nullptr, p.incx), ACLBLAS_STATUS_INVALID_VALUE);
        return;
    }

    // Copy x result back from device to host
    if (needDevX) {
        xDev.copyToHost(xHost.data(), xBytes);
    }

    aclblasStrsv_cpu(TrsvArch35Test::handle_, p.uplo, p.trans, p.diag, p.n, aHost.data(), p.lda, golden.data(), p.incx);

    const int absIncx = std::abs(static_cast<int>(p.incx));
    const int absNi = std::abs(ni);
    const float* outPtr = (p.incx < 0 && absNi > 0) ? xHost.data() + (absNi - 1) * absIncx : xHost.data();
    const float* goldPtr = (p.incx < 0 && absNi > 0) ? golden.data() + (absNi - 1) * absIncx : golden.data();

    VerifyConfig cfg;
    applyMixedTolerance(cfg, ACL_FLOAT, goldPtr, static_cast<size_t>(absNi));
    EXPECT_TRUE(Verifier::verifyVector(outPtr, goldPtr, static_cast<size_t>(absNi), p.incx, cfg, p.caseName));
}
