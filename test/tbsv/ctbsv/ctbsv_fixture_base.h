// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#ifndef OPS_BLAS_TEST_TBSV_CTBSV_CTBSV_FIXTURE_BASE_H
#define OPS_BLAS_TEST_TBSV_CTBSV_CTBSV_FIXTURE_BASE_H

#include <algorithm>
#include <optional>
#include <vector>

#include "ctbsv_param.h"
#include "device.h"

// arch22/arch35 共用的 ctbsv 测试 fixture 基类：
// 抽取两个 arch 完全一致的数据成员与初始化/设备搬运逻辑，避免跨 arch 重复代码。
// arch 相关的调用（aclblasCtbsv_npu）与校验逻辑仍由各 arch 的派生 fixture 自己实现。
struct CtbsvFixtureBase {
    const CtbsvParam& p;
    int effK = 0;
    int allocLda = 1;
    int allocN = 1;
    int absIncx = 0;
    size_t xSize = 0;
    bool isUpper = false;
    bool needDevA = false;
    bool needDevX = false;
    std::vector<aclblasComplex> aHost;
    std::vector<aclblasComplex> xHost;
    std::vector<aclblasComplex> golden;
    std::optional<DeviceBuffer> aDev;
    std::optional<DeviceBuffer> xDev;

    explicit CtbsvFixtureBase(const CtbsvParam& param) : p(param) {}

    void InitDims()
    {
        effK = (p.n > 0 && p.k >= 0) ? std::min(p.k, p.n - 1) : 0;
        allocLda = std::max(1, std::max(p.lda, effK + 1));
        allocN = std::max(1, p.n);
        isUpper = (p.uplo == ACLBLAS_UPPER);
        absIncx = (p.incx == INT_MIN) ? 0 : std::abs(p.incx);
        xSize = (p.n > 0 && absIncx > 0) ? static_cast<size_t>((p.n - 1) * absIncx + 1) : 0;
        needDevA = (p.n > 0);
        needDevX = (xSize > 0);
    }

    void PrepareDevice()
    {
        if (needDevA && !aHost.empty()) {
            size_t aBytes = static_cast<size_t>(allocLda) * static_cast<size_t>(allocN) * sizeof(aclblasComplex);
            aDev.emplace(aBytes);
            aDev->copyFromHost(aHost.data(), aBytes);
        }
        if (needDevX && !xHost.empty()) {
            size_t xBytes = xSize * sizeof(aclblasComplex);
            xDev.emplace(xBytes);
            xDev->copyFromHost(xHost.data(), xBytes);
        }
    }
};

#endif  // OPS_BLAS_TEST_TBSV_CTBSV_CTBSV_FIXTURE_BASE_H
