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

#include "verify.h"
#include "blas_test.h"
#include "csv_loader.h"
#include "snrm2_test_common.h"

class Snrm2Arch35Test : public BlasTest<Snrm2Param> {};

TEST_F(Snrm2Arch35Test, NullHandle)
{
    float result = 0.0f;
    aclblasStatus_t ret = aclblasSnrm2_npu(nullptr, 5, nullptr, 1, &result);
    EXPECT_EQ(ret, ACLBLAS_STATUS_HANDLE_IS_NULLPTR);
}

TEST_F(Snrm2Arch35Test, TinyScale)
{
    constexpr int n = 4096;
    for (int incx : {1, 3}) {
        for (float magnitude : {0x1p-149f, 0x1p-128f, 0x1p-126f}) {
            std::vector<float> input((n - 1) * incx + 1, 1.0f);
            double sum = 0.0;
            for (int i = 0; i < n; ++i) {
                float value = (i % 2 == 0) ? magnitude : -0.5f * magnitude;
                input[i * incx] = value;
                sum += static_cast<double>(value) * value;
            }
            float result = 0.0f;
            auto status = aclblasSnrm2_npu(Snrm2Arch35Test::handle_, n, input.data(), incx, &result);
            ASSERT_EQ(status, ACLBLAS_STATUS_SUCCESS);
            EXPECT_FLOAT_EQ(result, static_cast<float>(std::sqrt(sum))) << "incx=" << incx << ", scale=" << magnitude;
        }
    }
}

INSTANTIATE_TEST_SUITE_P(
    Snrm2, Snrm2Arch35Test, ::testing::ValuesIn(GetCasesFromCsv<Snrm2Param>(ReplaceFileExtension2Csv(__FILE__))),
    PrintCaseInfoString<Snrm2Param>);

// ---------------------------------------------------------------------------
// Main parameterized test
// ---------------------------------------------------------------------------
TEST_P(Snrm2Arch35Test, CsvDriven)
{
    const auto& p = GetParam();

    if (p.expectResult != ACLBLAS_STATUS_SUCCESS) {
        TestSnrm2ErrorPath(p, Snrm2Arch35Test::handle_);
    } else if (p.n <= 0 || p.incx <= 0) {
        TestSnrm2NoOpPath(p, Snrm2Arch35Test::handle_);
    } else {
        TestSnrm2NormalPath(p, Snrm2Arch35Test::handle_);
    }
}
