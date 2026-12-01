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

inline int sgemmBatchedPhysRows(int logicalRows, int logicalCols, aclblasOperation_t trans)
{
    return (trans == ACLBLAS_OP_N) ? logicalRows : logicalCols;
}

inline int sgemmBatchedPhysCols(int logicalRows, int logicalCols, aclblasOperation_t trans)
{
    return (trans == ACLBLAS_OP_N) ? logicalCols : logicalRows;
}

inline bool sgemmBatchedIsNullToken(const std::string& token)
{
    return token == "null" || token == "NULL" || token == "nullptr";
}

inline std::string sgemmBatchedReadCol(
    const csv_map& map, const char* primary, const char* fallback, const std::string& defVal)
{
    const std::string v = ReadMap(map, primary, "");
    if (!v.empty()) {
        return v;
    }
    const std::string f = ReadMap(map, fallback, "");
    return f.empty() ? defVal : f;
}

#define SGEMM_BATCHED_SIGNATURE(name)                                                                      \
    aclblasStatus_t name(                                                                                  \
        aclblasHandle_t handle, aclblasOperation_t transA, aclblasOperation_t transB, int m, int n, int k, \
        const float* alpha, const float* const Aarray[], int lda, const float* const Barray[], int ldb,    \
        const float* beta, float* const Carray[], int ldc, int batchCount)

struct SgemmBatchedParam : public BlasTestParamBase {
    aclblasOperation_t transA = ACLBLAS_OP_N;
    aclblasOperation_t transB = ACLBLAS_OP_N;
    int m = 0;
    int n = 0;
    int k = 0;
    float alpha = 1.0f;
    float beta = 0.0f;
    int lda = 0;
    int ldb = 0;
    int ldc = 0;
    int batchCount = 1;
    BlasFillMode aFill = parseFill("RANDOM");
    BlasFillMode bFill = parseFill("RANDOM");
    BlasFillMode cFill = parseFill("VALUE_NORM_0");
    bool alphaNull = false;
    bool betaNull = false;
    bool aarrayNull = false;
    bool barrayNull = false;
    bool carrayNull = false;

    explicit SgemmBatchedParam(const csv_map& map) : BlasTestParamBase(map)
    {
        transA = parseOpTrans(ReadMap(map, "transA", "N"));
        transB = parseOpTrans(ReadMap(map, "transB", "N"));
        m = parseInt(ReadMap(map, "m", "0"));
        n = parseInt(ReadMap(map, "n", "0"));
        k = parseInt(ReadMap(map, "k", "0"));
        InitScalarsAndLds(map);
        InitFillAndNullFlags(map);
    }

    void InitScalarsAndLds(const csv_map& map)
    {
        const std::string aStr = ReadMap(map, "alpha", "1.0");
        const std::string bStr = ReadMap(map, "beta", "0.0");
        alphaNull = sgemmBatchedIsNullToken(aStr) || (ReadMap(map, "alpha_null", "false") == "true");
        betaNull = sgemmBatchedIsNullToken(bStr) || (ReadMap(map, "beta_null", "false") == "true");
        alpha = sgemmBatchedIsNullToken(aStr) ? 0.0f : parseFloat(aStr, 1.0f);
        beta = sgemmBatchedIsNullToken(bStr) ? 0.0f : parseFloat(bStr, 0.0f);

        const int defLda = std::max(1, sgemmBatchedPhysRows(m, k, transA));
        const int defLdb = std::max(1, sgemmBatchedPhysRows(k, n, transB));
        const int defLdc = std::max(1, m);
        const std::string ldaStr = ReadMap(map, "lda", "");
        const std::string ldbStr = ReadMap(map, "ldb", "");
        const std::string ldcStr = ReadMap(map, "ldc", "");
        lda = ldaStr.empty() ? defLda : parseInt(ldaStr);
        ldb = ldbStr.empty() ? defLdb : parseInt(ldbStr);
        ldc = ldcStr.empty() ? defLdc : parseInt(ldcStr);
        batchCount = parseInt(ReadMap(map, "batchCount", "1"));
    }

    void InitFillAndNullFlags(const csv_map& map)
    {
        aFill = parseFill(sgemmBatchedReadCol(map, "a_fill", "aarray_fill", "RANDOM"));
        bFill = parseFill(sgemmBatchedReadCol(map, "b_fill", "barray_fill", "RANDOM"));
        cFill = parseFill(sgemmBatchedReadCol(map, "c_fill", "carray_fill", "VALUE_NORM_0"));
        aarrayNull = (ReadMap(map, "aarray_null", "false") == "true") || (aFill.method == BlasFillMode::M_NULLPTR);
        barrayNull = (ReadMap(map, "barray_null", "false") == "true") || (bFill.method == BlasFillMode::M_NULLPTR);
        carrayNull = (ReadMap(map, "carray_null", "false") == "true") || (cFill.method == BlasFillMode::M_NULLPTR);
    }
};
