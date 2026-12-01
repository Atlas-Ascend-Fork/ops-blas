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
#include <cmath>
#include <limits>
#include <vector>

#include "sgemm_batched_golden.h"
#include "sgemm_batched_param.h"
#include "../../gemm_batched_arch22_test_common.h"

namespace {

using gemm_batched_arch22_test::MixedVerifyConfig;
using gemm_batched_arch22_test::RunGemmBatchedCsvCase;

inline float Float32Ulp(float x)
{
    if (!std::isfinite(x)) {
        return std::numeric_limits<float>::infinity();
    }
    const float ax = std::fabs(x);
    if (ax == 0.0f) {
        return std::ldexp(1.0f, -149);
    }
    int exp = 0;
    std::frexp(ax, &exp);
    const int ulpExp = std::max(exp - 24, -149);
    return std::ldexp(1.0f, ulpExp);
}

struct SgemmBatchedTraits {
    using Elem = float;
    using Param = SgemmBatchedParam;

    static int PhysCols(int rows, int cols, aclblasOperation_t op) { return sgemmBatchedPhysCols(rows, cols, op); }
    static Elem FromFloat(float v) { return v; }
    static float ToFloat(Elem v) { return v; }
    static float Ulp(float v) { return Float32Ulp(v); }
    static Elem PadSentinel() { return 12345.625f; }
    static MixedVerifyConfig VerifyCfg() { return {0.0001220703125, 0.0001220703125, 1e-2, 0.99}; }

    static void ConvertFromF32(const std::vector<float>& src, Elem* dst, size_t count)
    {
        std::copy_n(src.data(), count, dst);
    }

    static aclblasStatus_t Invoke(
        aclblasHandle_t handle, aclblasOperation_t transa, aclblasOperation_t transb, int m, int n, int k,
        const Elem* alpha, const Elem* const Aarray[], int lda, const Elem* const Barray[], int ldb, const Elem* beta,
        Elem* const Carray[], int ldc, int batchCount)
    {
        return aclblasSgemmBatched(
            handle, transa, transb, m, n, k, alpha, Aarray, lda, Barray, ldb, beta, Carray, ldc, batchCount);
    }

    static aclblasStatus_t InvokeGolden(
        aclblasHandle_t handle, aclblasOperation_t transa, aclblasOperation_t transb, int m, int n, int k,
        const Elem* alpha, const Elem* const Aarray[], int lda, const Elem* const Barray[], int ldb, const Elem* beta,
        Elem* const Carray[], int ldc, int batchCount)
    {
        return aclblasSgemmBatched_cpu_f64(
            handle, transa, transb, m, n, k, alpha, Aarray, lda, Barray, ldb, beta, Carray, ldc, batchCount);
    }
};

class SgemmBatchedTest : public BlasTest<SgemmBatchedParam> {};

INSTANTIATE_TEST_SUITE_P(
    SgemmBatched, SgemmBatchedTest,
    ::testing::ValuesIn(GetCasesFromCsv<SgemmBatchedParam>(ReplaceFileExtension2Csv(__FILE__))),
    PrintCaseInfoString<SgemmBatchedParam>);

TEST_P(SgemmBatchedTest, CsvDriven) { RunGemmBatchedCsvCase<SgemmBatchedTraits>(GetParam(), handle_, stream_); }

} // namespace
