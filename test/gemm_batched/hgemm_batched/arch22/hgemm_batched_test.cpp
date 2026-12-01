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

#include "dtype_cast.h"
#include "hgemm_batched_golden.h"
#include "hgemm_batched_param.h"
#include "../../gemm_batched_arch22_test_common.h"

namespace {

using blas_common::FloatToHalf;
using blas_common::HalfToFloat;
using gemm_batched_arch22_test::MixedVerifyConfig;
using gemm_batched_arch22_test::RunGemmBatchedCsvCase;

inline float Float16Ulp(float x)
{
    if (!std::isfinite(x)) {
        return std::numeric_limits<float>::infinity();
    }
    const float ax = std::fabs(x);
    if (ax == 0.0f) {
        return std::ldexp(1.0f, -24);
    }
    int exp = 0;
    std::frexp(ax, &exp);
    const int ulpExp = std::max(exp - 11, -24);
    return std::ldexp(1.0f, ulpExp);
}

struct HgemmBatchedTraits {
    using Elem = aclblasHalf;
    using Param = HgemmBatchedParam;

    static int PhysCols(int rows, int cols, aclblasOperation_t op) { return hgemmBatchedPhysCols(rows, cols, op); }
    static Elem FromFloat(float v) { return FloatToHalf(v); }
    static float ToFloat(Elem v) { return HalfToFloat(v); }
    static float Ulp(float v) { return Float16Ulp(v); }
    static Elem PadSentinel() { return FloatToHalf(1234.0f); }
    static MixedVerifyConfig VerifyCfg() { return {0.0009765625, 0.0009765625, 1e-1, 0.99}; }

    static void ConvertFromF32(const std::vector<float>& src, Elem* dst, size_t count)
    {
        for (size_t i = 0; i < count; ++i) {
            dst[i] = FloatToHalf(src[i]);
        }
    }

    static aclblasStatus_t Invoke(
        aclblasHandle_t handle, aclblasOperation_t transa, aclblasOperation_t transb, int m, int n, int k,
        const Elem* alpha, const Elem* const Aarray[], int lda, const Elem* const Barray[], int ldb, const Elem* beta,
        Elem* const Carray[], int ldc, int batchCount)
    {
        return aclblasHgemmBatched(
            handle, transa, transb, m, n, k, alpha, Aarray, lda, Barray, ldb, beta, Carray, ldc, batchCount);
    }

    static aclblasStatus_t InvokeGolden(
        aclblasHandle_t handle, aclblasOperation_t transa, aclblasOperation_t transb, int m, int n, int k,
        const Elem* alpha, const Elem* const Aarray[], int lda, const Elem* const Barray[], int ldb, const Elem* beta,
        Elem* const Carray[], int ldc, int batchCount)
    {
        return aclblasHgemmBatched_cpu(
            handle, transa, transb, m, n, k, alpha, Aarray, lda, Barray, ldb, beta, Carray, ldc, batchCount);
    }
};

class HgemmBatchedTest : public BlasTest<HgemmBatchedParam> {};

INSTANTIATE_TEST_SUITE_P(
    HgemmBatched, HgemmBatchedTest,
    ::testing::ValuesIn(GetCasesFromCsv<HgemmBatchedParam>(ReplaceFileExtension2Csv(__FILE__))),
    PrintCaseInfoString<HgemmBatchedParam>);

TEST_P(HgemmBatchedTest, CsvDriven) { RunGemmBatchedCsvCase<HgemmBatchedTraits>(GetParam(), handle_, stream_); }

} // namespace
