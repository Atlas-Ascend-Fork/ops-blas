/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <utility>

#include "blasLtMatmul_bias_test.h"

TEST_F(LtMatmulArch35Test, Fp32RowBiasUnitScalarsAndPaddedOutput)
{
    for (int trans = 0; trans < 4; ++trans) {
        lt_bias_test::RunBiasCase(ltHandle_, stream_, trans & 1, trans & 2, false);
    }
}

TEST_F(LtMatmulArch35Test, Fp32RowBiasAlphaBetaAndInPlacePaddedOutput)
{
    for (int trans = 0; trans < 4; ++trans) {
        lt_bias_test::RunBiasCase(ltHandle_, stream_, trans & 1, trans & 2, true);
    }
}

TEST_F(LtMatmulArch35Test, Fp32RowBiasAlphaBetaAndSeparatePaddedOutput)
{
    for (int trans = 0; trans < 4; ++trans) {
        lt_bias_test::BiasCase data(trans & 1, trans & 2, false, 1.25f, -0.5f);
        for (size_t i = 0; i < data.c.size(); ++i) {
            data.c[i] = static_cast<float>(i) * 0.125f - 0.75f;
        }
        lt_bias_test::RunBiasCase(ltHandle_, stream_, std::move(data));
    }
}

TEST_F(LtMatmulArch35Test, Fp32RowBiasZeroAlpha)
{
    lt_bias_test::RunBiasCase(ltHandle_, stream_, {false, false, false, 0.0f, 0.0f});
    lt_bias_test::RunBiasCase(ltHandle_, stream_, {false, false, true, 0.0f, -0.5f});
}

TEST_F(LtMatmulArch35Test, Fp32RowBiasRejectsUnsupportedParameters)
{
    lt_bias_test::RunRejections(ltHandle_, stream_);
}
