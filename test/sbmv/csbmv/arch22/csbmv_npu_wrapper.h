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

#include <climits>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <mutex>
#include <unordered_set>

#include "acl/acl.h"
#include "cann_ops_blas.h"

namespace csbmv_native {

class CsbmvTimeoutHandleTracker {
public:
    static bool IsTimedOut(aclblasHandle_t handle)
    {
        std::lock_guard<std::mutex> lock(Mutex());
        return TimedOutHandles().count(handle) != 0U;
    }

    static void MarkTimedOut(aclblasHandle_t handle)
    {
        std::lock_guard<std::mutex> lock(Mutex());
        (void)TimedOutHandles().insert(handle);
    }

private:
    static std::mutex& Mutex()
    {
        static std::mutex mutex;
        return mutex;
    }

    static std::unordered_set<aclblasHandle_t>& TimedOutHandles()
    {
        static std::unordered_set<aclblasHandle_t> handles;
        return handles;
    }
};

inline aclblasStatus_t RestoreCsbmvTimeout(uint32_t savedTimeout, bool changed)
{
    if (!changed) {
        return ACLBLAS_STATUS_SUCCESS;
    }
    return aclrtSetOpExecuteTimeOutWithMs(savedTimeout) == ACL_SUCCESS ? ACLBLAS_STATUS_SUCCESS :
                                                                         ACLBLAS_STATUS_INTERNAL_ERROR;
}

class DeviceBuffer {
public:
    DeviceBuffer() = default;
    explicit DeviceBuffer(size_t bytes) : bytes_(bytes)
    {
        if (bytes_ != 0U) {
            (void)aclrtMalloc(&ptr_, bytes_, ACL_MEM_MALLOC_HUGE_FIRST);
        }
    }
    ~DeviceBuffer()
    {
        if (ptr_ != nullptr) {
            (void)aclrtFree(ptr_);
        }
    }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    void* get() const { return ptr_; }
    size_t bytes() const { return bytes_; }

private:
    void* ptr_ = nullptr;
    size_t bytes_ = 0U;
};

inline aclblasStatus_t DirectCsbmv(
    aclblasHandle_t handle, aclblasFillMode_t uplo, int n, int k, const aclblasComplex* alpha, const aclblasComplex* a,
    int lda, const aclblasComplex* x, int incx, const aclblasComplex* beta, aclblasComplex* y, int incy)
{
    return aclblasCsbmv(handle, uplo, n, k, alpha, a, lda, x, incx, beta, y, incy);
}

inline bool CheckedMulSize(size_t lhs, size_t rhs, size_t& result)
{
    if (lhs != 0U && rhs > std::numeric_limits<size_t>::max() / lhs) {
        return false;
    }
    result = lhs * rhs;
    return true;
}

inline bool CheckedVectorBytes(int n, int inc, size_t& bytes)
{
    const size_t absInc = static_cast<size_t>(inc < 0 ? -static_cast<int64_t>(inc) : inc);
    size_t span = 0U;
    size_t elements = 0U;
    if (!CheckedMulSize(static_cast<size_t>(n - 1), absInc, span) || span == std::numeric_limits<size_t>::max()) {
        return false;
    }
    elements = span + 1U;
    return CheckedMulSize(elements, sizeof(aclblasComplex), bytes);
}

inline bool NeedsDirectCsbmv(
    aclblasHandle_t handle, int n, const aclblasComplex* a, const aclblasComplex* x, const aclblasComplex* y)
{
    return handle == nullptr || n <= 0 || a == nullptr || x == nullptr || y == nullptr;
}

inline bool ValidCsbmvShape(int k, int lda, int incx, int incy)
{
    return k >= 0 && k != INT_MAX && lda >= k + 1 && incx != INT_MIN && incy != INT_MIN && incx != 0 && incy != 0;
}

inline bool ComputeCsbmvBytes(int n, int lda, int incx, int incy, size_t& aBytes, size_t& xBytes, size_t& yBytes)
{
    size_t aElements = 0U;
    if (!CheckedMulSize(static_cast<size_t>(lda), static_cast<size_t>(n), aElements) ||
        !CheckedMulSize(aElements, sizeof(aclblasComplex), aBytes) || !CheckedVectorBytes(n, incx, xBytes) ||
        !CheckedVectorBytes(n, incy, yBytes)) {
        return false;
    }
    return true;
}

inline aclblasStatus_t CopyCsbmvInputs(
    const DeviceBuffer& da, const DeviceBuffer& dx, const DeviceBuffer& dy, const aclblasComplex* a,
    const aclblasComplex* x, const aclblasComplex* y)
{
    if (aclrtMemcpy(da.get(), da.bytes(), a, da.bytes(), ACL_MEMCPY_HOST_TO_DEVICE) != ACL_SUCCESS ||
        aclrtMemcpy(dx.get(), dx.bytes(), x, dx.bytes(), ACL_MEMCPY_HOST_TO_DEVICE) != ACL_SUCCESS ||
        aclrtMemcpy(dy.get(), dy.bytes(), y, dy.bytes(), ACL_MEMCPY_HOST_TO_DEVICE) != ACL_SUCCESS) {
        return ACLBLAS_STATUS_INTERNAL_ERROR;
    }
    return ACLBLAS_STATUS_SUCCESS;
}

inline aclblasStatus_t ExecuteCsbmvNpu(
    aclblasHandle_t handle, aclblasFillMode_t uplo, int n, int k, const aclblasComplex* alpha, const DeviceBuffer& da,
    int lda, const DeviceBuffer& dx, int incx, const aclblasComplex* beta, const DeviceBuffer& dy, int incy,
    aclblasComplex* y, size_t yBytes)
{
    uint32_t savedTimeout = 0U;
    if (aclrtGetOpExecuteTimeout(&savedTimeout) != ACL_SUCCESS ||
        aclrtSetOpExecuteTimeOutWithMs(240000U) != ACL_SUCCESS) {
        return ACLBLAS_STATUS_INTERNAL_ERROR;
    }
    aclblasStatus_t status = aclblasCsbmv(
        handle, uplo, n, k, alpha, static_cast<const aclblasComplex*>(da.get()), lda,
        static_cast<const aclblasComplex*>(dx.get()), incx, beta, static_cast<aclblasComplex*>(dy.get()), incy);
    if (status == ACLBLAS_STATUS_SUCCESS && aclrtSynchronizeDeviceWithTimeout(270000U) != ACL_SUCCESS) {
        CsbmvTimeoutHandleTracker::MarkTimedOut(handle);
        status = ACLBLAS_STATUS_EXECUTION_FAILED;
    }
    const bool copyFailed = status == ACLBLAS_STATUS_SUCCESS &&
                            aclrtMemcpy(y, yBytes, dy.get(), yBytes, ACL_MEMCPY_DEVICE_TO_HOST) != ACL_SUCCESS;
    if (copyFailed) {
        status = ACLBLAS_STATUS_INTERNAL_ERROR;
    }
    return RestoreCsbmvTimeout(savedTimeout, true) == ACLBLAS_STATUS_SUCCESS ? status : ACLBLAS_STATUS_INTERNAL_ERROR;
}

inline aclblasStatus_t CsbmvNpu(
    aclblasHandle_t handle, aclblasFillMode_t uplo, int n, int k, const aclblasComplex* alpha, const aclblasComplex* a,
    int lda, const aclblasComplex* x, int incx, const aclblasComplex* beta, aclblasComplex* y, int incy)
{
    if (handle != nullptr && CsbmvTimeoutHandleTracker::IsTimedOut(handle)) {
        return ACLBLAS_STATUS_EXECUTION_FAILED;
    }

    if (NeedsDirectCsbmv(handle, n, a, x, y)) {
        return DirectCsbmv(handle, uplo, n, k, alpha, a, lda, x, incx, beta, y, incy);
    }
    if (!ValidCsbmvShape(k, lda, incx, incy)) {
        return ACLBLAS_STATUS_INVALID_VALUE;
    }
    size_t aBytes = 0U;
    size_t xBytes = 0U;
    size_t yBytes = 0U;
    if (!ComputeCsbmvBytes(n, lda, incx, incy, aBytes, xBytes, yBytes)) {
        return ACLBLAS_STATUS_INVALID_VALUE;
    }
    DeviceBuffer da(aBytes);
    DeviceBuffer dx(xBytes);
    DeviceBuffer dy(yBytes);
    if (da.get() == nullptr || dx.get() == nullptr || dy.get() == nullptr) {
        return ACLBLAS_STATUS_ALLOC_FAILED;
    }
    const aclblasStatus_t copyStatus = CopyCsbmvInputs(da, dx, dy, a, x, y);
    if (copyStatus != ACLBLAS_STATUS_SUCCESS) {
        return copyStatus;
    }
    return ExecuteCsbmvNpu(handle, uplo, n, k, alpha, da, lda, dx, incx, beta, dy, incy, y, yBytes);
}

} // namespace csbmv_native
