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

#include <algorithm>
#include <string>

#include "acl/acl.h"
#include "cann_ops_blas.h"
#include "csv_loader.h"
#include "fill.h"

inline int hgemmBatchedPhysRows(int logicalRows, int logicalCols, aclblasOperation_t trans)
{
    return (trans == ACLBLAS_OP_N) ? logicalRows : logicalCols;
}

inline int hgemmBatchedPhysCols(int logicalRows, int logicalCols, aclblasOperation_t trans)
{
    return (trans == ACLBLAS_OP_N) ? logicalCols : logicalRows;
}

#define HGEMM_BATCHED_SIGNATURE(name)                                                                            \
    aclblasStatus_t name(                                                                                        \
        aclblasHandle_t handle, aclblasOperation_t transA, aclblasOperation_t transB, int m, int n, int k,       \
        const aclblasHalf* alpha, const aclblasHalf* const Aarray[], int lda, const aclblasHalf* const Barray[], \
        int ldb, const aclblasHalf* beta, aclblasHalf* const Carray[], int ldc, int batchCount)

struct HgemmBatchedParam : public BlasTestParamBase {
    aclblasOperation_t transA = ACLBLAS_OP_N;
    aclblasOperation_t transB = ACLBLAS_OP_N;
    int m = 0;
    int n = 0;
    int k = 0;
    float alpha = 1.0f;
    float beta = 0.0f;
    int lda = 1;
    int ldb = 1;
    int ldc = 1;
    int batchCount = 1;
    BlasFillMode aFill = parseFill("RANDOM_NORM_5_5");
    BlasFillMode bFill = parseFill("RANDOM_NORM_5_5");
    BlasFillMode cFill = parseFill("VALUE_NORM_0");
    bool alphaNull = false;
    bool betaNull = false;
    bool aarrayNull = false;
    bool barrayNull = false;
    bool carrayNull = false;

    static bool IsNullStr(const std::string& raw) { return raw == "null" || raw == "NULL" || raw == "nullptr"; }

    static int ParseLd(const csv_map& map, const char* key, int minLd)
    {
        const std::string raw = ReadMap(map, key, "");
        return raw.empty() ? minLd : parseInt(raw);
    }

    static BlasFillMode ParseMatrixFill(const csv_map& map, const char* keyA, const char* keyB, const char* defFill)
    {
        const std::string first = ReadMap(map, keyA, "");
        if (!first.empty()) {
            return parseFill(first);
        }
        const std::string second = ReadMap(map, keyB, "");
        return parseFill(second.empty() ? defFill : second);
    }

    explicit HgemmBatchedParam(const csv_map& map) : BlasTestParamBase(map)
    {
        transA = parseOpTrans(ReadMap(map, "transA", "ACLBLAS_OP_N"));
        transB = parseOpTrans(ReadMap(map, "transB", "ACLBLAS_OP_N"));
        m = parseInt(ReadMap(map, "m", "0"));
        n = parseInt(ReadMap(map, "n", "0"));
        k = parseInt(ReadMap(map, "k", "0"));
        batchCount = parseInt(ReadMap(map, "batchCount", "1"));

        const std::string alphaRaw = ReadMap(map, "alpha", "1");
        const std::string betaRaw = ReadMap(map, "beta", "0");
        alphaNull = IsNullStr(alphaRaw) || (ReadMap(map, "alpha_null", "false") == "true");
        betaNull = IsNullStr(betaRaw) || (ReadMap(map, "beta_null", "false") == "true");
        alpha = IsNullStr(alphaRaw) ? 0.0f : parseFloat(alphaRaw, 1.0f);
        beta = IsNullStr(betaRaw) ? 0.0f : parseFloat(betaRaw, 0.0f);

        lda = ParseLd(map, "lda", std::max(1, hgemmBatchedPhysRows(m, k, transA)));
        ldb = ParseLd(map, "ldb", std::max(1, hgemmBatchedPhysRows(k, n, transB)));
        ldc = ParseLd(map, "ldc", std::max(1, m));

        aFill = ParseMatrixFill(map, "aarray_fill", "a_fill", "RANDOM_NORM_5_5");
        bFill = ParseMatrixFill(map, "barray_fill", "b_fill", "RANDOM_NORM_5_5");
        cFill = ParseMatrixFill(map, "carray_fill", "c_fill", "VALUE_NORM_0");
        aarrayNull = (aFill.method == BlasFillMode::M_NULLPTR) || (ReadMap(map, "aarray_null", "false") == "true");
        barrayNull = (bFill.method == BlasFillMode::M_NULLPTR) || (ReadMap(map, "barray_null", "false") == "true");
        carrayNull = (cFill.method == BlasFillMode::M_NULLPTR) || (ReadMap(map, "carray_null", "false") == "true");
    }
};
