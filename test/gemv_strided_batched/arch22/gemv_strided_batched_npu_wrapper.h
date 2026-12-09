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

#include <vector>

#include "acl/acl.h"
#include "gemv_strided_batched_param.h"

inline aclError gemvSbCopyToDevice(void** devPtr, const void* hostPtr, size_t bytes)
{
    if (hostPtr == nullptr || bytes == 0) {
        return ACL_SUCCESS;
    }
    aclError ret = aclrtMalloc(devPtr, bytes, ACL_MEM_MALLOC_HUGE_FIRST);
    if (ret != ACL_SUCCESS) {
        return ret;
    }
    const aclError copyRet = aclrtMemcpy(*devPtr, bytes, hostPtr, bytes, ACL_MEMCPY_HOST_TO_DEVICE);
    if (copyRet != ACL_SUCCESS) {
        aclrtFree(*devPtr);
        *devPtr = nullptr;
        return copyRet;
    }
    return ACL_SUCCESS;
}

inline void gemvSbCleanupDevice(void* dA, void* dX, void* dY)
{
    if (dA != nullptr) {
        aclrtFree(dA);
    }
    if (dX != nullptr) {
        aclrtFree(dX);
    }
    if (dY != nullptr) {
        aclrtFree(dY);
    }
}

template <typename TIn, typename TOut, typename ApiFn>
inline aclblasStatus_t GemvStridedBatchedNpuImpl(
    aclblasHandle_t handle, const GemvStridedBatchedParam& p, const std::vector<TIn>& a, const std::vector<TIn>& x,
    std::vector<TOut>& y, ApiFn apiFn)
{
    void* dA = nullptr;
    void* dX = nullptr;
    void* dY = nullptr;
    const size_t yBytes = y.size() * sizeof(TOut);
    if (gemvSbCopyToDevice(&dA, a.data(), a.size() * sizeof(TIn)) != ACL_SUCCESS ||
        gemvSbCopyToDevice(&dX, x.data(), x.size() * sizeof(TIn)) != ACL_SUCCESS ||
        gemvSbCopyToDevice(&dY, y.data(), yBytes) != ACL_SUCCESS) {
        gemvSbCleanupDevice(dA, dX, dY);
        return ACLBLAS_STATUS_INTERNAL_ERROR;
    }
    aclblasStatus_t ret = apiFn(
        handle, p.trans, p.m, p.n, &p.alpha, static_cast<const TIn*>(dA), p.lda, p.strideA, static_cast<const TIn*>(dX),
        p.incx, p.stridex, &p.beta, static_cast<TOut*>(dY), p.incy, p.stridey, p.batchCount);
    if (ret == ACLBLAS_STATUS_SUCCESS &&
        (aclrtSynchronizeDevice() != ACL_SUCCESS ||
         (yBytes != 0 && aclrtMemcpy(y.data(), yBytes, dY, yBytes, ACL_MEMCPY_DEVICE_TO_HOST) != ACL_SUCCESS))) {
        ret = ACLBLAS_STATUS_INTERNAL_ERROR;
    }
    gemvSbCleanupDevice(dA, dX, dY);
    return ret;
}
