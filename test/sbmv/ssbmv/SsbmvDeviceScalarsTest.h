/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "acl/acl.h"
#include "cann_ops_blas.h"
#include "device.h"
#include "fill.h"
#include "ssbmv_golden.h"
#include "verify.h"

// issue #1896：alpha/beta 位于 Device 内存时经 handle stream 读回解析，计算结果与
// Host 标量路径一致（与 csbmv/chbmv 的 #1810 口径对齐）。arch22 与 arch35 测试二进制
// 共用本用例逻辑：标量缓冲按 Device 分配并上传，A/x/y 常规下发，同步后与 cblas 参考比对。
struct SsbmvDeviceScalarsTest {
    static void Run(aclblasHandle_t handle)
    {
        const int n = 64;
        const int k = 4;
        const int lda = k + 1;
        const float alphaVal = 1.5f;
        const float betaVal = -0.5f;
        auto aHost = makeBlasArray(static_cast<int64_t>(lda) * n, "RANDOM_NORM_5_5", 20260501);
        auto xHost = makeBlasStrided(n, 1, "RANDOM_NORM_5_5", 20260502);
        auto yHost = makeBlasStrided(n, 1, "RANDOM_NORM_5_5", 20260503);
        std::vector<float> expected = yHost;
        ASSERT_EQ(
            aclblasSsbmv_cpu(
                handle, ACLBLAS_LOWER, n, k, &alphaVal, aHost.data(), lda, xHost.data(), 1, &betaVal, expected.data(),
                1),
            ACLBLAS_STATUS_SUCCESS);

        const size_t aBytes = static_cast<size_t>(lda) * n * sizeof(float);
        DeviceBuffer aDev(aBytes);
        aDev.copyFromHost(aHost.data(), aBytes);
        DeviceBuffer xDev(static_cast<size_t>(n) * sizeof(float));
        xDev.copyFromHost(xHost.data(), static_cast<size_t>(n) * sizeof(float));
        DeviceBuffer yDev(static_cast<size_t>(n) * sizeof(float));
        yDev.copyFromHost(yHost.data(), static_cast<size_t>(n) * sizeof(float));
        DeviceBuffer alphaDev(sizeof(float));
        alphaDev.copyFromHost(&alphaVal, sizeof(float));
        DeviceBuffer betaDev(sizeof(float));
        betaDev.copyFromHost(&betaVal, sizeof(float));

        const aclblasStatus_t ret = aclblasSsbmv(
            handle, ACLBLAS_LOWER, n, k, static_cast<const float*>(alphaDev.ptr()), aDev.floatPtr(), lda,
            xDev.floatPtr(), 1, static_cast<const float*>(betaDev.ptr()), yDev.floatPtr(), 1);
        ASSERT_EQ(ret, ACLBLAS_STATUS_SUCCESS);

        aclrtStream stream = nullptr;
        ASSERT_EQ(aclblasGetStream(handle, &stream), ACLBLAS_STATUS_SUCCESS);
        ASSERT_NE(stream, nullptr);
        ASSERT_EQ(aclrtSynchronizeStream(stream), ACL_SUCCESS);

        std::vector<float> result(n);
        yDev.copyToHost(result.data(), static_cast<size_t>(n) * sizeof(float));

        VerifyConfig cfg;
        applyMixedTolerance(cfg, ACL_FLOAT, expected.data(), static_cast<size_t>(n));
        EXPECT_TRUE(
            Verifier::verifyVector(result.data(), expected.data(), static_cast<size_t>(n), 1, cfg, "DeviceScalars"));
    }
};
