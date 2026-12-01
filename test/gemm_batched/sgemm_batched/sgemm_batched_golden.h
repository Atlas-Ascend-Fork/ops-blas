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
#include <cmath>
#include <cstddef>
#include <vector>

#include "acl/acl.h"
#include "cann_ops_blas.h"
#include "cblas_compat.h"
#include "sgemm_batched_param.h"

inline void ApplyAlphaZeroGolden(float* c, int m, int n, int ldc, float beta)
{
    if (beta == 1.0f) {
        return;
    }
    for (int col = 0; col < n; ++col) {
        const size_t colOff = static_cast<size_t>(col) * static_cast<size_t>(ldc);
        for (int row = 0; row < m; ++row) {
            float& v = c[colOff + static_cast<size_t>(row)];
            v = (beta == 0.0f) ? 0.0f : static_cast<float>(static_cast<double>(beta) * static_cast<double>(v));
        }
    }
}

inline bool SgemmGoldenHasExtremeMatrix(const float* mat, int rows, int cols, int ld)
{
    for (int col = 0; col < cols; ++col) {
        const size_t colOff = static_cast<size_t>(col) * static_cast<size_t>(ld);
        for (int row = 0; row < rows; ++row) {
            const float v = mat[colOff + static_cast<size_t>(row)];
            if (!std::isfinite(v) || std::fabs(v) > 1e18f) {
                return true;
            }
        }
    }
    return false;
}

inline bool SgemmGoldenHasExtremeInputs(
    aclblasOperation_t transA, aclblasOperation_t transB, int m, int n, int k, float alpha, const float* A, int lda,
    const float* B, int ldb, float beta, const float* C, int ldc)
{
    if (std::fabs(alpha) > 1e18f || (beta != 0.0f && std::fabs(beta) > 1e18f)) {
        return true;
    }
    if (SgemmGoldenHasExtremeMatrix(A, sgemmBatchedPhysRows(m, k, transA), sgemmBatchedPhysCols(m, k, transA), lda)) {
        return true;
    }
    if (SgemmGoldenHasExtremeMatrix(B, sgemmBatchedPhysRows(k, n, transB), sgemmBatchedPhysCols(k, n, transB), ldb)) {
        return true;
    }
    return beta != 0.0f && SgemmGoldenHasExtremeMatrix(C, m, n, ldc);
}

inline void SgemmGoldenCopyToDouble(const float* src, int rows, int cols, int ld, std::vector<double>& dst)
{
    dst.resize(static_cast<size_t>(rows) * static_cast<size_t>(cols));
    for (int col = 0; col < cols; ++col) {
        const size_t srcCol = static_cast<size_t>(col) * static_cast<size_t>(ld);
        const size_t dstCol = static_cast<size_t>(col) * static_cast<size_t>(rows);
        for (int row = 0; row < rows; ++row) {
            dst[dstCol + static_cast<size_t>(row)] = static_cast<double>(src[srcCol + static_cast<size_t>(row)]);
        }
    }
}

inline void SgemmGoldenDgemmBatch(
    aclblasOperation_t transA, aclblasOperation_t transB, int m, int n, int k, float alpha, const float* A, int lda,
    const float* B, int ldb, float beta, float* C, int ldc)
{
    const int pRowsA = sgemmBatchedPhysRows(m, k, transA);
    const int pColsA = sgemmBatchedPhysCols(m, k, transA);
    const int pRowsB = sgemmBatchedPhysRows(k, n, transB);
    const int pColsB = sgemmBatchedPhysCols(k, n, transB);
    std::vector<double> aD;
    std::vector<double> bD;
    std::vector<double> cD(static_cast<size_t>(m) * static_cast<size_t>(n), 0.0);
    SgemmGoldenCopyToDouble(A, pRowsA, pColsA, lda, aD);
    SgemmGoldenCopyToDouble(B, pRowsB, pColsB, ldb, bD);
    if (beta != 0.0f) {
        SgemmGoldenCopyToDouble(C, m, n, ldc, cD);
    }
    cblas_dgemm(
        CblasColMajor, ToCblasOp(transA), ToCblasOp(transB), m, n, k, static_cast<double>(alpha), aD.data(),
        std::max(1, pRowsA), bD.data(), std::max(1, pRowsB), static_cast<double>(beta), cD.data(), std::max(1, m));
    for (int col = 0; col < n; ++col) {
        const size_t dstCol = static_cast<size_t>(col) * static_cast<size_t>(ldc);
        const size_t srcCol = static_cast<size_t>(col) * static_cast<size_t>(m);
        for (int row = 0; row < m; ++row) {
            C[dstCol + static_cast<size_t>(row)] = static_cast<float>(cD[srcCol + static_cast<size_t>(row)]);
        }
    }
}

inline aclblasStatus_t ValidateSgemmGoldenArgs(
    aclblasHandle_t handle, const float* alpha, const float* beta, int m, int n, int k, int batchCount)
{
    if (handle == nullptr) {
        return ACLBLAS_STATUS_HANDLE_IS_NULLPTR;
    }
    if (alpha == nullptr || beta == nullptr || m < 0 || n < 0 || k < 0 || batchCount < 0) {
        return ACLBLAS_STATUS_INVALID_VALUE;
    }
    return ACLBLAS_STATUS_SUCCESS;
}

template <bool UseF64Accum>
inline void ComputeSgemmGoldenBatch(
    aclblasOperation_t transA, aclblasOperation_t transB, int m, int n, int k, float alphaVal, const float* aData,
    int lda, const float* bData, int ldb, float betaVal, float* cData, int ldc)
{
    if (alphaVal == 0.0f || k == 0) {
        ApplyAlphaZeroGolden(cData, m, n, ldc, betaVal);
        return;
    }
    if constexpr (UseF64Accum) {
        const bool extreme =
            SgemmGoldenHasExtremeInputs(transA, transB, m, n, k, alphaVal, aData, lda, bData, ldb, betaVal, cData, ldc);
        if (!extreme) {
            SgemmGoldenDgemmBatch(transA, transB, m, n, k, alphaVal, aData, lda, bData, ldb, betaVal, cData, ldc);
            return;
        }
        if (betaVal == 0.0f) {
            ApplyAlphaZeroGolden(cData, m, n, ldc, 0.0f);
        }
    }
    cblas_sgemm(
        CblasColMajor, ToCblasOp(transA), ToCblasOp(transB), m, n, k, alphaVal, aData, lda, bData, ldb, betaVal, cData,
        ldc);
}

template <bool UseF64Accum>
inline aclblasStatus_t RunSgemmBatchedGolden(
    aclblasHandle_t handle, aclblasOperation_t transA, aclblasOperation_t transB, int m, int n, int k,
    const float* alpha, const float* const Aarray[], int lda, const float* const Barray[], int ldb, const float* beta,
    float* const Carray[], int ldc, int batchCount)
{
    const aclblasStatus_t st = ValidateSgemmGoldenArgs(handle, alpha, beta, m, n, k, batchCount);
    if (st != ACLBLAS_STATUS_SUCCESS || batchCount == 0 || m == 0 || n == 0) {
        return st;
    }
    const float alphaVal = *alpha;
    const float betaVal = *beta;
    for (int batch = 0; batch < batchCount; ++batch) {
        float* cData = (Carray != nullptr) ? Carray[batch] : nullptr;
        if (cData == nullptr) {
            continue;
        }
        const float* aData = (Aarray != nullptr) ? Aarray[batch] : nullptr;
        const float* bData = (Barray != nullptr) ? Barray[batch] : nullptr;
        ComputeSgemmGoldenBatch<UseF64Accum>(
            transA, transB, m, n, k, alphaVal, aData, lda, bData, ldb, betaVal, cData, ldc);
    }
    return ACLBLAS_STATUS_SUCCESS;
}

inline SGEMM_BATCHED_SIGNATURE(aclblasSgemmBatched_cpu)
{
    return RunSgemmBatchedGolden<false>(
        handle, transA, transB, m, n, k, alpha, Aarray, lda, Barray, ldb, beta, Carray, ldc, batchCount);
}

inline SGEMM_BATCHED_SIGNATURE(aclblasSgemmBatched_cpu_f64)
{
    return RunSgemmBatchedGolden<true>(
        handle, transA, transB, m, n, k, alpha, Aarray, lda, Barray, ldb, beta, Carray, ldc, batchCount);
}
