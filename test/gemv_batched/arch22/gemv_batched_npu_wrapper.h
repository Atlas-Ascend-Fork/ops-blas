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
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <vector>

#include "acl/acl.h"
#include "cann_ops_blas.h"
#include "device.h"

inline uint64_t SafeAbsStride(int inc)
{
    const int64_t v = static_cast<int64_t>(inc);
    return static_cast<uint64_t>(v < 0 ? -v : v);
}

template <typename T>
inline DeviceBuffer UploadBatchPtrArray(
    const T* hostBase, size_t stride, size_t perBatchBytes, int batchCount, std::vector<DeviceBuffer>& bufs)
{
    bufs.reserve(static_cast<size_t>(batchCount));
    std::vector<void*> hPtrs(static_cast<size_t>(batchCount));
    for (int b = 0; b < batchCount; ++b) {
        bufs.emplace_back(perBatchBytes);
        bufs.back().copyFromHost(hostBase + static_cast<size_t>(b) * stride, perBatchBytes);
        hPtrs[static_cast<size_t>(b)] = bufs.back().ptr();
    }
    const size_t ptrBytes = static_cast<size_t>(batchCount) * sizeof(void*);
    DeviceBuffer ptrArr(ptrBytes);
    ptrArr.copyFromHost(hPtrs.data(), ptrBytes);
    return ptrArr;
}

struct GemvBatchLayout {
    size_t aStride;
    size_t xStride;
    size_t yStride;
    size_t perBatchABytes;
    size_t perBatchXBytes;
    size_t perBatchYBytes;
};

template <typename TIn, typename TOut>
inline GemvBatchLayout ComputeGemvBatchLayout(aclblasOperation_t trans, int m, int n, int lda, int incx, int incy)
{
    const size_t absIncx = static_cast<size_t>(SafeAbsStride(incx));
    const size_t absIncy = static_cast<size_t>(SafeAbsStride(incy));
    const size_t aStride = static_cast<size_t>(lda) * static_cast<size_t>(n);
    const size_t xLen = static_cast<size_t>((trans == ACLBLAS_OP_N) ? n : m);
    const size_t yLen = static_cast<size_t>((trans == ACLBLAS_OP_N) ? m : n);
    const size_t xStride = (xLen - 1U) * absIncx + 1U;
    const size_t yStride = (yLen - 1U) * absIncy + 1U;
    return {aStride, xStride, yStride, aStride * sizeof(TIn), xStride * sizeof(TIn), yStride * sizeof(TOut)};
}

template <typename T>
inline DeviceBuffer UploadPackedPtrArray(const T* hostData, size_t perBatchBytes, int batchCount, DeviceBuffer& dAll)
{
    dAll.copyFromHost(hostData, static_cast<size_t>(batchCount) * perBatchBytes);
    std::vector<void*> hPtrs(static_cast<size_t>(batchCount));
    auto* base = static_cast<uint8_t*>(dAll.ptr());
    for (int b = 0; b < batchCount; ++b) {
        hPtrs[static_cast<size_t>(b)] = base + static_cast<size_t>(b) * perBatchBytes;
    }
    const size_t ptrBytes = static_cast<size_t>(batchCount) * sizeof(void*);
    DeviceBuffer dPtrArr(ptrBytes);
    dPtrArr.copyFromHost(hPtrs.data(), ptrBytes);
    return dPtrArr;
}

template <typename InvokeFn>
inline aclblasStatus_t MeasureStreamEvents(
    aclrtStream stream, InvokeFn invoke, int warmupIters, int timedIters, double& avgUsOut)
{
    for (int i = 0; i < warmupIters; ++i) {
        const aclblasStatus_t st = invoke();
        if (st != ACLBLAS_STATUS_SUCCESS) {
            return st;
        }
    }
    if (aclrtSynchronizeStream(stream) != ACL_SUCCESS) {
        return ACLBLAS_STATUS_INTERNAL_ERROR;
    }
    aclrtEvent evStart = nullptr;
    aclrtEvent evEnd = nullptr;
    if (aclrtCreateEvent(&evStart) != ACL_SUCCESS || aclrtCreateEvent(&evEnd) != ACL_SUCCESS) {
        if (evStart != nullptr) {
            aclrtDestroyEvent(evStart);
        }
        if (evEnd != nullptr) {
            aclrtDestroyEvent(evEnd);
        }
        return ACLBLAS_STATUS_INTERNAL_ERROR;
    }
    aclblasStatus_t ret =
        (aclrtRecordEvent(evStart, stream) == ACL_SUCCESS) ? ACLBLAS_STATUS_SUCCESS : ACLBLAS_STATUS_INTERNAL_ERROR;
    for (int i = 0; i < timedIters && ret == ACLBLAS_STATUS_SUCCESS; ++i) {
        ret = invoke();
    }
    if (ret == ACLBLAS_STATUS_SUCCESS &&
        (aclrtRecordEvent(evEnd, stream) != ACL_SUCCESS || aclrtSynchronizeStream(stream) != ACL_SUCCESS)) {
        ret = ACLBLAS_STATUS_INTERNAL_ERROR;
    }
    float elapsedMs = 0.0F;
    if (ret == ACLBLAS_STATUS_SUCCESS && aclrtEventElapsedTime(&elapsedMs, evStart, evEnd) != ACL_SUCCESS) {
        ret = ACLBLAS_STATUS_INTERNAL_ERROR;
    }
    aclrtDestroyEvent(evStart);
    aclrtDestroyEvent(evEnd);
    if (ret == ACLBLAS_STATUS_SUCCESS) {
        constexpr double US_PER_MS = 1000.0;
        avgUsOut = (static_cast<double>(elapsedMs) * US_PER_MS) / static_cast<double>(timedIters);
    }
    return ret;
}

template <typename TIn, typename TOut, typename ApiFn>
inline aclblasStatus_t GemvBatchedPtrArrayImpl(
    aclblasHandle_t handle, aclblasOperation_t trans, int m, int n, const float* alpha, const TIn* a, int lda,
    const TIn* x, int incx, const float* beta, TOut* y, int incy, int batchCount, ApiFn apiFn)
{
    const GemvBatchLayout lay = ComputeGemvBatchLayout<TIn, TOut>(trans, m, n, lda, incx, incy);
    std::vector<DeviceBuffer> dABufs;
    std::vector<DeviceBuffer> dXBufs;
    std::vector<DeviceBuffer> dYBufs;
    DeviceBuffer dAPtrArr = UploadBatchPtrArray(a, lay.aStride, lay.perBatchABytes, batchCount, dABufs);
    DeviceBuffer dXPtrArr = UploadBatchPtrArray(x, lay.xStride, lay.perBatchXBytes, batchCount, dXBufs);
    DeviceBuffer dYPtrArr = UploadBatchPtrArray(y, lay.yStride, lay.perBatchYBytes, batchCount, dYBufs);
    const aclblasStatus_t ret = apiFn(
        handle, trans, m, n, alpha, reinterpret_cast<const TIn* const*>(dAPtrArr.ptr()), lda,
        reinterpret_cast<const TIn* const*>(dXPtrArr.ptr()), incx, beta, reinterpret_cast<TOut* const*>(dYPtrArr.ptr()),
        incy, batchCount);
    if (aclrtSynchronizeDevice() != ACL_SUCCESS) {
        return ACLBLAS_STATUS_INTERNAL_ERROR;
    }
    if (ret == ACLBLAS_STATUS_SUCCESS) {
        for (int b = 0; b < batchCount; ++b) {
            dYBufs[static_cast<size_t>(b)].copyToHost(y + static_cast<size_t>(b) * lay.yStride, lay.perBatchYBytes);
        }
    }
    return ret;
}

template <typename TIn, typename TOut, typename ApiFn>
inline aclblasStatus_t GemvBatchedPerfMeasure(
    aclblasHandle_t handle, aclblasOperation_t trans, int m, int n, const float* alpha, const TIn* a, int lda,
    const TIn* x, int incx, const float* beta, const TOut* y, int incy, int batchCount, ApiFn apiFn, int warmupIters,
    int timedIters, double& avgUsOut)
{
    const GemvBatchLayout lay = ComputeGemvBatchLayout<TIn, TOut>(trans, m, n, lda, incx, incy);
    DeviceBuffer dAAll(static_cast<size_t>(batchCount) * lay.perBatchABytes);
    DeviceBuffer dXAll(static_cast<size_t>(batchCount) * lay.perBatchXBytes);
    DeviceBuffer dYAll(static_cast<size_t>(batchCount) * lay.perBatchYBytes);
    DeviceBuffer dAPtrArr = UploadPackedPtrArray(a, lay.perBatchABytes, batchCount, dAAll);
    DeviceBuffer dXPtrArr = UploadPackedPtrArray(x, lay.perBatchXBytes, batchCount, dXAll);
    DeviceBuffer dYPtrArr = UploadPackedPtrArray(y, lay.perBatchYBytes, batchCount, dYAll);

    aclrtStream stream = nullptr;
    if (aclblasGetStream(handle, &stream) != ACLBLAS_STATUS_SUCCESS) {
        return ACLBLAS_STATUS_INTERNAL_ERROR;
    }
    auto invoke = [&]() -> aclblasStatus_t {
        return apiFn(
            handle, trans, m, n, alpha, reinterpret_cast<const TIn* const*>(dAPtrArr.ptr()), lda,
            reinterpret_cast<const TIn* const*>(dXPtrArr.ptr()), incx, beta,
            reinterpret_cast<TOut* const*>(dYPtrArr.ptr()), incy, batchCount);
    };
    return MeasureStreamEvents(stream, invoke, warmupIters, timedIters, avgUsOut);
}

inline bool HasNullGemvArgs(
    aclblasHandle_t handle, const void* a, const void* x, const void* y, const float* alpha, const float* beta)
{
    return (handle == nullptr) || (a == nullptr) || (x == nullptr) || (y == nullptr) || (alpha == nullptr) ||
           (beta == nullptr);
}

inline bool HasNonLaunchGemvDims(aclblasOperation_t trans, int m, int n, int lda, int incx, int incy, int batchCount)
{
    const bool badTrans = (trans != ACLBLAS_OP_N) && (trans != ACLBLAS_OP_T) && (trans != ACLBLAS_OP_C);
    return badTrans || (m <= 0) || (n <= 0) || (batchCount <= 0) || (incx == 0) || (incy == 0) || (incx == INT32_MIN) ||
           (incy == INT32_MIN) || (lda < std::max(1, m));
}

template <typename TIn, typename TOut, typename ApiFn>
inline aclblasStatus_t GemvBatchedNpuEntry(
    aclblasHandle_t handle, aclblasOperation_t trans, int m, int n, const float* alpha, const TIn* a, int lda,
    const TIn* x, int incx, const float* beta, TOut* y, int incy, int batchCount, ApiFn apiFn)
{
    const bool badArgs =
        HasNullGemvArgs(handle, a, x, y, alpha, beta) || HasNonLaunchGemvDims(trans, m, n, lda, incx, incy, batchCount);
    if (badArgs) {
        using ConstInPtr = const TIn*;
        using OutPtr = TOut*;
        const ConstInPtr* aArr = (a == nullptr) ? nullptr : &a;
        const ConstInPtr* xArr = (x == nullptr) ? nullptr : &x;
        const OutPtr* yArr = (y == nullptr) ? nullptr : &y;
        return apiFn(handle, trans, m, n, alpha, aArr, lda, xArr, incx, beta, yArr, incy, batchCount);
    }
    return GemvBatchedPtrArrayImpl<TIn, TOut>(
        handle, trans, m, n, alpha, a, lda, x, incx, beta, y, incy, batchCount, apiFn);
}

inline aclblasStatus_t aclblasGemvBatchedS_npu(
    aclblasHandle_t handle, aclblasOperation_t trans, int m, int n, const float* alpha, const float* a, int lda,
    const float* x, int incx, const float* beta, float* y, int incy, int batchCount)
{
    return GemvBatchedNpuEntry<float, float>(
        handle, trans, m, n, alpha, a, lda, x, incx, beta, y, incy, batchCount, aclblasSgemvBatched);
}

inline aclblasStatus_t aclblasGemvBatchedHSH_npu(
    aclblasHandle_t handle, aclblasOperation_t trans, int m, int n, const float* alpha, const uint16_t* a, int lda,
    const uint16_t* x, int incx, const float* beta, uint16_t* y, int incy, int batchCount)
{
    return GemvBatchedNpuEntry<uint16_t, uint16_t>(
        handle, trans, m, n, alpha, a, lda, x, incx, beta, y, incy, batchCount, aclblasHSHgemvBatched);
}

inline aclblasStatus_t aclblasGemvBatchedHSS_npu(
    aclblasHandle_t handle, aclblasOperation_t trans, int m, int n, const float* alpha, const uint16_t* a, int lda,
    const uint16_t* x, int incx, const float* beta, float* y, int incy, int batchCount)
{
    return GemvBatchedNpuEntry<uint16_t, float>(
        handle, trans, m, n, alpha, a, lda, x, incx, beta, y, incy, batchCount, aclblasHSSgemvBatched);
}

inline aclblasStatus_t aclblasGemvBatchedTST_npu(
    aclblasHandle_t handle, aclblasOperation_t trans, int m, int n, const float* alpha, const uint16_t* a, int lda,
    const uint16_t* x, int incx, const float* beta, uint16_t* y, int incy, int batchCount)
{
    return GemvBatchedNpuEntry<uint16_t, uint16_t>(
        handle, trans, m, n, alpha, a, lda, x, incx, beta, y, incy, batchCount, aclblasTSTgemvBatched);
}

inline aclblasStatus_t aclblasGemvBatchedTSS_npu(
    aclblasHandle_t handle, aclblasOperation_t trans, int m, int n, const float* alpha, const uint16_t* a, int lda,
    const uint16_t* x, int incx, const float* beta, float* y, int incy, int batchCount)
{
    return GemvBatchedNpuEntry<uint16_t, float>(
        handle, trans, m, n, alpha, a, lda, x, incx, beta, y, incy, batchCount, aclblasTSSgemvBatched);
}
