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
#include <cstdint>

#include "acl/acl.h"
#include "cann_ops_blas.h"

struct SsyrkxDeviceBuffers {
    void* dA = nullptr;
    void* dB = nullptr;
    void* dC = nullptr;

    ~SsyrkxDeviceBuffers()
    {
        if (dA != nullptr) {
            static_cast<void>(aclrtFree(dA));
        }
        if (dB != nullptr) {
            static_cast<void>(aclrtFree(dB));
        }
        if (dC != nullptr) {
            static_cast<void>(aclrtFree(dC));
        }
    }
};

static inline aclblasStatus_t SsyrkxAllocAndCopyOne(
    void*& devPtr, const void* hostPtr, size_t bytes, bool required)
{
    if (!required || bytes == 0) {
        return ACLBLAS_STATUS_SUCCESS;
    }
    aclError ret = aclrtMalloc(&devPtr, bytes, ACL_MEM_MALLOC_HUGE_FIRST);
    if (ret != ACL_SUCCESS) {
        return ACLBLAS_STATUS_ALLOC_FAILED;
    }
    if (hostPtr != nullptr) {
        ret = aclrtMemcpy(devPtr, bytes, hostPtr, bytes, ACL_MEMCPY_HOST_TO_DEVICE);
        if (ret != ACL_SUCCESS) {
            return ACLBLAS_STATUS_INTERNAL_ERROR;
        }
    }
    return ACLBLAS_STATUS_SUCCESS;
}

static inline bool SsyrkxHasValidEnums(aclblasFillMode_t uplo, aclblasOperation_t trans)
{
    const bool uploOk = (uplo == ACLBLAS_UPPER || uplo == ACLBLAS_LOWER);
    const bool transOk = (trans == ACLBLAS_OP_N || trans == ACLBLAS_OP_T || trans == ACLBLAS_OP_C);
    return uploOk && transOk;
}

static inline bool SsyrkxNeedsPassthrough(
    aclblasHandle_t handle, aclblasFillMode_t uplo, aclblasOperation_t trans,
    int n, int k, int lda, int ldb, int ldc,
    const float* alpha, const float* beta, const float* A, const float* B, float* C)
{
    if (handle == nullptr || n <= 0 || k < 0 || alpha == nullptr || beta == nullptr || C == nullptr) {
        return true;
    }
    if (!SsyrkxHasValidEnums(uplo, trans)) {
        return true;
    }
    const int minLd = std::max(1, (trans == ACLBLAS_OP_N) ? n : k);
    if (lda < minLd || ldb < minLd || ldc < std::max(1, n)) {
        return true;
    }
    return (k > 0 && (*alpha != 0.0f) && (A == nullptr || B == nullptr));
}

struct SsyrkxDeviceSizes {
    size_t aBytes = 0;
    size_t bBytes = 0;
    size_t cBytes = 0;
};

static inline aclblasStatus_t SsyrkxPrepareDeviceBuffers(
    aclblasOperation_t trans, int n, int k, const float* A, int lda,
    const float* B, int ldb, const float* C, int ldc,
    SsyrkxDeviceBuffers& buf, SsyrkxDeviceSizes& sizes)
{
    const int abCols = (trans == ACLBLAS_OP_N) ? k : n;
    const size_t abColsU = static_cast<size_t>(abCols);
    sizes.aBytes = (k > 0 && A != nullptr) ? static_cast<size_t>(lda) * abColsU * sizeof(float) : 0;
    sizes.bBytes = (k > 0 && B != nullptr) ? static_cast<size_t>(ldb) * abColsU * sizeof(float) : 0;
    sizes.cBytes = static_cast<size_t>(ldc) * static_cast<size_t>(n) * sizeof(float);

    aclblasStatus_t st = SsyrkxAllocAndCopyOne(buf.dA, A, sizes.aBytes, sizes.aBytes > 0);
    if (st != ACLBLAS_STATUS_SUCCESS) {
        return st;
    }
    st = SsyrkxAllocAndCopyOne(buf.dB, B, sizes.bBytes, sizes.bBytes > 0);
    if (st != ACLBLAS_STATUS_SUCCESS) {
        return st;
    }
    return SsyrkxAllocAndCopyOne(buf.dC, C, sizes.cBytes, true);
}

struct SsyrkxEventPair {
    aclrtEvent start = nullptr;
    aclrtEvent end = nullptr;

    ~SsyrkxEventPair()
    {
        if (start != nullptr) {
            static_cast<void>(aclrtDestroyEvent(start));
        }
        if (end != nullptr) {
            static_cast<void>(aclrtDestroyEvent(end));
        }
    }
};

static inline aclblasStatus_t SsyrkxRunTimedLoop(
    aclblasHandle_t handle, aclrtStream stream, aclblasFillMode_t uplo, aclblasOperation_t trans,
    int n, int k, const float* alpha, const float* dA, int lda, const float* dB, int ldb,
    const float* beta, float* dC, int ldc, int iters, double& avgUs)
{
    SsyrkxEventPair ev;
    if (aclrtCreateEvent(&ev.start) != ACL_SUCCESS || aclrtCreateEvent(&ev.end) != ACL_SUCCESS) {
        return ACLBLAS_STATUS_INTERNAL_ERROR;
    }
    aclError err = aclrtRecordEvent(ev.start, stream);
    for (int i = 0; i < iters && err == ACL_SUCCESS; ++i) {
        aclblasStatus_t st = aclblasSsyrkx(handle, uplo, trans, n, k, alpha, dA, lda, dB, ldb, beta, dC, ldc);
        if (st != ACLBLAS_STATUS_SUCCESS) {
            return st;
        }
    }
    if (err == ACL_SUCCESS) {
        err = aclrtRecordEvent(ev.end, stream);
    }
    if (err == ACL_SUCCESS) {
        err = aclrtSynchronizeStream(stream);
    }
    float elapsedMs = 0.0f;
    if (err == ACL_SUCCESS) {
        err = aclrtEventElapsedTime(&elapsedMs, ev.start, ev.end);
    }
    if (err != ACL_SUCCESS) {
        return ACLBLAS_STATUS_EXECUTION_FAILED;
    }
    const int safeIters = std::max(1, iters);
    avgUs = static_cast<double>(elapsedMs) * 1000.0 / static_cast<double>(safeIters);
    return ACLBLAS_STATUS_SUCCESS;
}

inline aclblasStatus_t aclblasSsyrkx_npu(
    aclblasHandle_t handle, aclblasFillMode_t uplo, aclblasOperation_t trans,
    int n, int k, const float* alpha,
    const float* A, int lda, const float* B, int ldb,
    const float* beta, float* C, int ldc)
{
    if (SsyrkxNeedsPassthrough(handle, uplo, trans, n, k, lda, ldb, ldc, alpha, beta, A, B, C)) {
        return aclblasSsyrkx(handle, uplo, trans, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
    }

    SsyrkxDeviceBuffers buf;
    SsyrkxDeviceSizes sizes;
    aclblasStatus_t st = SsyrkxPrepareDeviceBuffers(trans, n, k, A, lda, B, ldb, C, ldc, buf, sizes);
    if (st != ACLBLAS_STATUS_SUCCESS) {
        return st;
    }

    aclblasStatus_t ret = aclblasSsyrkx(
        handle, uplo, trans, n, k, alpha,
        (sizes.aBytes > 0) ? static_cast<const float*>(buf.dA) : nullptr, lda,
        (sizes.bBytes > 0) ? static_cast<const float*>(buf.dB) : nullptr, ldb,
        beta, static_cast<float*>(buf.dC), ldc);
    if (ret != ACLBLAS_STATUS_SUCCESS) {
        return ret;
    }

    if (aclrtSynchronizeDevice() != ACL_SUCCESS) {
        return ACLBLAS_STATUS_EXECUTION_FAILED;
    }
    if (aclrtMemcpy(C, sizes.cBytes, buf.dC, sizes.cBytes, ACL_MEMCPY_DEVICE_TO_HOST) != ACL_SUCCESS) {
        return ACLBLAS_STATUS_INTERNAL_ERROR;
    }
    return ret;
}

inline aclblasStatus_t aclblasSsyrkx_npu_perf(
    aclblasHandle_t handle, aclrtStream stream, aclblasFillMode_t uplo, aclblasOperation_t trans,
    int n, int k, const float* alpha,
    const float* A, int lda, const float* B, int ldb,
    const float* beta, const float* C, int ldc,
    int warmup, int iters, double& avgUs)
{
    SsyrkxDeviceBuffers buf;
    SsyrkxDeviceSizes sizes;
    aclblasStatus_t st = SsyrkxPrepareDeviceBuffers(trans, n, k, A, lda, B, ldb, C, ldc, buf, sizes);
    if (st != ACLBLAS_STATUS_SUCCESS) {
        return st;
    }

    const float* dA = (sizes.aBytes > 0) ? static_cast<const float*>(buf.dA) : nullptr;
    const float* dB = (sizes.bBytes > 0) ? static_cast<const float*>(buf.dB) : nullptr;
    float* dC = static_cast<float*>(buf.dC);

    for (int i = 0; i < warmup; ++i) {
        st = aclblasSsyrkx(handle, uplo, trans, n, k, alpha, dA, lda, dB, ldb, beta, dC, ldc);
        if (st != ACLBLAS_STATUS_SUCCESS) {
            return st;
        }
    }
    if (aclrtSynchronizeStream(stream) != ACL_SUCCESS) {
        return ACLBLAS_STATUS_EXECUTION_FAILED;
    }
    return SsyrkxRunTimedLoop(
        handle, stream, uplo, trans, n, k, alpha, dA, lda, dB, ldb, beta, dC, ldc, iters, avgUs);
}
