/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef TEST_TBSV_STBSV_VERIFY_H
#define TEST_TBSV_STBSV_VERIFY_H

#include <cstddef>
#include <iostream>
#include <optional>
#include <vector>

#include "acl/acl.h"
#include "device.h"
#include "verify.h"
#include "stbsv_param.h"
#include "stbsv_golden.h"

// Shared Verify() body for the arch22/arch35 stbsv tests; extract to keep the
// duplicate-code check happy. customizeCfg lets an arch tune the mixed
// tolerance after the default mixed tolerance has been applied.
template <typename CfgCustomizer>
void VerifyStbsvResult(aclblasHandle_t handle, aclblasStatus_t ret, const StbsvParam& p,
                       std::optional<DeviceBuffer>& xDev, std::vector<float>& xHost, std::vector<float>& aHost,
                       std::vector<float>& golden, size_t xSize, int effK, int allocLda, int absIncx,
                       CfgCustomizer customizeCfg)
{
    if (p.expectResult != ACLBLAS_STATUS_SUCCESS) {
        EXPECT_EQ(static_cast<int>(ret), static_cast<int>(p.expectResult));
        return;
    }
    ASSERT_EQ(static_cast<int>(ret), static_cast<int>(ACLBLAS_STATUS_SUCCESS))
        << "Unexpected NPU error code: " << static_cast<int>(ret);
    if (p.n <= 0) {
        return;
    }
    if (xDev.has_value()) {
        if (aclrtSynchronizeDevice() != ACL_SUCCESS) {
            std::cerr << "[ERROR] aclrtSynchronizeDevice failed before copyToHost" << std::endl;
            return;
        }
        xDev->copyToHost(xHost.data(), xSize * sizeof(float));
    }
    aclblasStbsv_cpu(handle, p.uplo, p.trans, p.diag, p.n, effK, aHost.data(), allocLda, golden.data(), p.incx);
    const float* outPtr = (p.incx < 0) ? xHost.data() + (p.n - 1) * absIncx : xHost.data();
    const float* goldPtr = (p.incx < 0) ? golden.data() + (p.n - 1) * absIncx : golden.data();
    VerifyConfig cfg;
    applyMixedTolerance(cfg, ACL_FLOAT, goldPtr, static_cast<size_t>(p.n));
    customizeCfg(cfg);
    EXPECT_TRUE(Verifier::verifyVector(
        outPtr, goldPtr, static_cast<size_t>(p.n), (p.incx < 0) ? -absIncx : absIncx, cfg, p.caseName));
}

#endif  // TEST_TBSV_STBSV_VERIFY_H
