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
#include <cstddef>
#include <vector>

#include "acl/acl.h"
#include "cann_ops_blas.h"
#include "cblas_compat.h"
#include "dtype_cast.h"
#include "hgemm_batched_param.h"

inline void HgemmGoldenUnpackHalfToDouble(const aclblasHalf* src, int rows, int cols, int ld, std::vector<double>& dst)
{
    dst.resize(static_cast<size_t>(rows) * static_cast<size_t>(cols));
    for (int col = 0; col < cols; ++col) {
        const size_t srcCol = static_cast<size_t>(col) * static_cast<size_t>(ld);
        const size_t dstCol = static_cast<size_t>(col) * static_cast<size_t>(rows);
        for (int row = 0; row < rows; ++row) {
            const float val = blas_common::HalfToFloat(src[srcCol + static_cast<size_t>(row)]);
            dst[dstCol + static_cast<size_t>(row)] = static_cast<double>(val);
        }
    }
}

inline void HgemmGoldenScaleHalfC(aclblasHalf* c, int m, int n, int ldc, double beta)
{
    if (beta == 1.0) {
        return;
    }
    for (int col = 0; col < n; ++col) {
        const size_t colOff = static_cast<size_t>(col) * static_cast<size_t>(ldc);
        for (int row = 0; row < m; ++row) {
            aclblasHalf& elem = c[colOff + static_cast<size_t>(row)];
            const double scaled = (beta == 0.0) ? 0.0 : (static_cast<double>(blas_common::HalfToFloat(elem)) * beta);
            elem = blas_common::FloatToHalf(static_cast<float>(scaled));
        }
    }
}

inline void HgemmGoldenComputeBatch(
    aclblasOperation_t transA, aclblasOperation_t transB, int m, int n, int k, double alpha, const aclblasHalf* A,
    int lda, const aclblasHalf* B, int ldb, double beta, aclblasHalf* C, int ldc)
{
    if (k == 0 || alpha == 0.0) {
        HgemmGoldenScaleHalfC(C, m, n, ldc, beta);
        return;
    }
    const int pRowsA = hgemmBatchedPhysRows(m, k, transA);
    const int pColsA = hgemmBatchedPhysCols(m, k, transA);
    const int pRowsB = hgemmBatchedPhysRows(k, n, transB);
    const int pColsB = hgemmBatchedPhysCols(k, n, transB);
    std::vector<double> aD;
    std::vector<double> bD;
    std::vector<double> cD(static_cast<size_t>(m) * static_cast<size_t>(n), 0.0);
    HgemmGoldenUnpackHalfToDouble(A, pRowsA, pColsA, lda, aD);
    HgemmGoldenUnpackHalfToDouble(B, pRowsB, pColsB, ldb, bD);
    if (beta != 0.0) {
        HgemmGoldenUnpackHalfToDouble(C, m, n, ldc, cD);
    }
    cblas_dgemm(
        CblasColMajor, ToCblasOp(transA), ToCblasOp(transB), m, n, k, alpha, aD.data(), std::max(1, pRowsA), bD.data(),
        std::max(1, pRowsB), beta, cD.data(), std::max(1, m));
    for (int col = 0; col < n; ++col) {
        const size_t dstCol = static_cast<size_t>(col) * static_cast<size_t>(ldc);
        const size_t srcCol = static_cast<size_t>(col) * static_cast<size_t>(m);
        for (int row = 0; row < m; ++row) {
            C[dstCol + static_cast<size_t>(row)] =
                blas_common::FloatToHalf(static_cast<float>(cD[srcCol + static_cast<size_t>(row)]));
        }
    }
}

inline HGEMM_BATCHED_SIGNATURE(aclblasHgemmBatched_cpu)
{
    if (handle == nullptr) {
        return ACLBLAS_STATUS_HANDLE_IS_NULLPTR;
    }
    if (alpha == nullptr || beta == nullptr || m < 0 || n < 0 || k < 0 || batchCount < 0) {
        return ACLBLAS_STATUS_INVALID_VALUE;
    }
    if (batchCount == 0 || m == 0 || n == 0) {
        return ACLBLAS_STATUS_SUCCESS;
    }
    const double alphaVal = static_cast<double>(blas_common::HalfToFloat(*alpha));
    const double betaVal = static_cast<double>(blas_common::HalfToFloat(*beta));
    for (int batch = 0; batch < batchCount; ++batch) {
        const aclblasHalf* aData = (Aarray != nullptr) ? Aarray[batch] : nullptr;
        const aclblasHalf* bData = (Barray != nullptr) ? Barray[batch] : nullptr;
        aclblasHalf* cData = (Carray != nullptr) ? Carray[batch] : nullptr;
        if (cData == nullptr) {
            continue;
        }
        HgemmGoldenComputeBatch(transA, transB, m, n, k, alphaVal, aData, lda, bData, ldb, betaVal, cData, ldc);
    }
    return ACLBLAS_STATUS_SUCCESS;
}
