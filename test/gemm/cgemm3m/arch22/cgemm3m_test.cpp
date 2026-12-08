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

#include "blas_test.h"
#include "cblas_compat.h"
#include "device.h"

namespace cgemm3m_scalar {
class Cgemm3mTest : public BlasTest<int> {};

void FillCaseInputs(std::vector<aclblasComplex>& a, std::vector<aclblasComplex>& b)
{
    for (size_t i = 0; i < a.size(); ++i) {
        a[i] = {static_cast<float>((i * 7 + 3) % 11) * 0.25f - 1.0f, static_cast<float>((i * 3 + 1) % 7) * 0.125f};
    }
    for (size_t i = 0; i < b.size(); ++i) {
        b[i] = {static_cast<float>((i * 5 + 1) % 9) * 0.5f - 1.5f, static_cast<float>((i * 2 + 2) % 5) * 0.25f};
    }
}

// issue #1798: alpha/beta 支持 Host/Device 两种位置，Device 标量与 Host 标量调用结果一致，
// 且 Host 标量调用与 CPU 参考一致
// 比较 helper 独立于 TEST_F：函数级 nbnc ≤ 50 约束（CodeCheck 超大函数规则，触碰文件全文件校验）
void VerifyScalarCallResults(
    const std::vector<aclblasComplex>& hostOut, const std::vector<aclblasComplex>& deviceOut,
    const std::vector<aclblasComplex>& golden)
{
    for (size_t i = 0; i < golden.size(); ++i) {
        EXPECT_NEAR(hostOut[i].real, golden[i].real, 1.0e-3f) << "i=" << i;
        EXPECT_NEAR(hostOut[i].imag, golden[i].imag, 1.0e-3f) << "i=" << i;
        EXPECT_EQ(deviceOut[i].real, hostOut[i].real) << "i=" << i;
        EXPECT_EQ(deviceOut[i].imag, hostOut[i].imag) << "i=" << i;
    }
}

TEST_F(Cgemm3mTest, DeviceScalarsMatchHostCall)
{
    const int m = 16;
    const int n = 8;
    const int k = 12;
    const int lda = 16;
    const int ldb = 12;
    const int ldc = 16;
    const aclblasComplex alpha{1.5f, 0.5f};
    const aclblasComplex beta{2.0f, -0.5f};
    std::vector<aclblasComplex> a(static_cast<size_t>(lda) * k);
    std::vector<aclblasComplex> b(static_cast<size_t>(ldb) * n);
    FillCaseInputs(a, b);

    std::vector<aclblasComplex> golden(static_cast<size_t>(ldc) * n, {0.5f, -0.25f});
    std::vector<aclblasComplex> cInit(static_cast<size_t>(ldc) * n, {0.5f, -0.25f});
    cblas_cgemm(
        CblasColMajor, CblasNoTrans, CblasNoTrans, m, n, k, &alpha, a.data(), lda, b.data(), ldb, &beta, golden.data(),
        ldc);

    DeviceBuffer da(a.size() * sizeof(aclblasComplex));
    DeviceBuffer db(b.size() * sizeof(aclblasComplex));
    DeviceBuffer cHost(golden.size() * sizeof(aclblasComplex));
    DeviceBuffer cDevice(golden.size() * sizeof(aclblasComplex));
    DeviceBuffer dAlpha(sizeof(aclblasComplex));
    DeviceBuffer dBeta(sizeof(aclblasComplex));
    da.copyFromHost(a.data(), a.size() * sizeof(aclblasComplex));
    db.copyFromHost(b.data(), b.size() * sizeof(aclblasComplex));
    // C 输入必须是 cblas 参考计算前的初值：golden 在 cblas 调用后已被覆写为期望输出，
    // 若用它预填 NPU 的 C 会把 beta*C 计入两次，host/device 两条调用同时偏离参考
    cHost.copyFromHost(cInit.data(), cInit.size() * sizeof(aclblasComplex));
    cDevice.copyFromHost(cInit.data(), cInit.size() * sizeof(aclblasComplex));
    dAlpha.copyFromHost(&alpha, sizeof(alpha));
    dBeta.copyFromHost(&beta, sizeof(beta));

    ASSERT_EQ(
        aclblasCgemm3m(
            handle_, ACLBLAS_OP_N, ACLBLAS_OP_N, m, n, k, &alpha, static_cast<const aclblasComplex*>(da.ptr()), lda,
            static_cast<const aclblasComplex*>(db.ptr()), ldb, &beta, static_cast<aclblasComplex*>(cHost.ptr()), ldc),
        ACLBLAS_STATUS_SUCCESS);
    ASSERT_EQ(
        aclblasCgemm3m(
            handle_, ACLBLAS_OP_N, ACLBLAS_OP_N, m, n, k, static_cast<const aclblasComplex*>(dAlpha.ptr()),
            static_cast<const aclblasComplex*>(da.ptr()), lda, static_cast<const aclblasComplex*>(db.ptr()), ldb,
            static_cast<const aclblasComplex*>(dBeta.ptr()), static_cast<aclblasComplex*>(cDevice.ptr()), ldc),
        ACLBLAS_STATUS_SUCCESS);
    ASSERT_EQ(aclrtSynchronizeStream(stream_), ACL_SUCCESS);

    std::vector<aclblasComplex> hostOut(golden.size());
    std::vector<aclblasComplex> deviceOut(golden.size());
    cHost.copyToHost(hostOut.data(), hostOut.size() * sizeof(aclblasComplex));
    cDevice.copyToHost(deviceOut.data(), deviceOut.size() * sizeof(aclblasComplex));
    VerifyScalarCallResults(hostOut, deviceOut, golden);
}
} // namespace cgemm3m_scalar
