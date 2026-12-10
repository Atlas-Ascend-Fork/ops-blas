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

#include "device.h"
#include "../../../../blas/common/helper/dtype_cast.h"
#include "../../arch22/gemm_test_acceptance.h"
#include "HgemmDeviceScalarTest.h"

namespace arch22_gemm {
INSTANTIATE_TEST_SUITE_P(
    hgemm, Arch22Gemm, ::testing::ValuesIn(Cases("hgemm", aclblasHgemm, "../hgemm/arch22/hgemm_test.csv")),
    PrintCaseInfoString<GemmCase>);
} // namespace arch22_gemm

namespace hgemm_scalar {
// issue #1799: alpha/beta 位于 Device 时与 Host 标量调用结果一致（fp16 位型完全相同）
TEST_F(HgemmDeviceScalarTest, DeviceScalarsMatchHostCall)
{
    const int m = 9;
    const int n = 5;
    const int k = 11;
    const int lda = 11;
    const int ldb = 11;
    const int ldc = 9;
    const aclblasHalf alpha = blas_common::FloatToHalf(1.25f);
    const aclblasHalf beta = blas_common::FloatToHalf(-0.5f);
    std::vector<aclblasHalf> a(static_cast<size_t>(lda) * k);
    std::vector<aclblasHalf> b(static_cast<size_t>(ldb) * n);
    for (size_t i = 0; i < a.size(); ++i) {
        a[i] = blas_common::FloatToHalf(0.25f * static_cast<float>(i % 7) - 0.75f);
    }
    for (size_t i = 0; i < b.size(); ++i) {
        b[i] = blas_common::FloatToHalf(0.125f * static_cast<float>(i % 5) - 0.25f);
    }

    DeviceBuffer da(a.size() * sizeof(aclblasHalf));
    DeviceBuffer db(b.size() * sizeof(aclblasHalf));
    DeviceBuffer cHost(ldc * n * sizeof(aclblasHalf));
    DeviceBuffer cDevice(ldc * n * sizeof(aclblasHalf));
    DeviceBuffer dAlpha(sizeof(aclblasHalf));
    DeviceBuffer dBeta(sizeof(aclblasHalf));
    da.copyFromHost(a.data(), a.size() * sizeof(aclblasHalf));
    db.copyFromHost(b.data(), b.size() * sizeof(aclblasHalf));
    dAlpha.copyFromHost(&alpha, sizeof(alpha));
    dBeta.copyFromHost(&beta, sizeof(beta));

    const aclblasOperation_t trans = ACLBLAS_OP_N;
    ASSERT_EQ(
        aclblasHgemm(
            handle_, trans, trans, m, n, k, &alpha, static_cast<const aclblasHalf*>(da.ptr()), lda,
            static_cast<const aclblasHalf*>(db.ptr()), ldb, &beta, static_cast<aclblasHalf*>(cHost.ptr()), ldc),
        ACLBLAS_STATUS_SUCCESS);
    ASSERT_EQ(
        aclblasHgemm(
            handle_, trans, trans, m, n, k, static_cast<const aclblasHalf*>(dAlpha.ptr()),
            static_cast<const aclblasHalf*>(da.ptr()), lda, static_cast<const aclblasHalf*>(db.ptr()), ldb,
            static_cast<const aclblasHalf*>(dBeta.ptr()), static_cast<aclblasHalf*>(cDevice.ptr()), ldc),
        ACLBLAS_STATUS_SUCCESS);
    ASSERT_EQ(aclrtSynchronizeStream(stream_), ACL_SUCCESS);

    std::vector<aclblasHalf> hostOut(static_cast<size_t>(ldc) * n);
    std::vector<aclblasHalf> deviceOut(static_cast<size_t>(ldc) * n);
    cHost.copyToHost(hostOut.data(), hostOut.size() * sizeof(aclblasHalf));
    cDevice.copyToHost(deviceOut.data(), deviceOut.size() * sizeof(aclblasHalf));
    EXPECT_EQ(hostOut, deviceOut);
}
} // namespace hgemm_scalar
