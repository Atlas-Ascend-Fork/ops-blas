/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cstdint>
#include <algorithm>
#include "log/log.h"
#include "cann_ops_blas.h"
#include "saxpy_tiling_data.h"
#include "saxpy_kernel.h"
#include "common/helper/aclblas_handle_internal.h"
#include "common/helper/host_utils.h"

static aclblasStatus_t ValidateSaxpyParams(const float* alpha, const float* x, int incx, float* y, int incy)
{
    if (alpha == nullptr) {
        OP_LOGE("aclblasSaxpy", "alpha must not be nullptr");
        return ACLBLAS_STATUS_INVALID_VALUE;
    }
    if (x == nullptr) {
        OP_LOGE("aclblasSaxpy", "x must not be nullptr");
        return ACLBLAS_STATUS_INVALID_VALUE;
    }
    if (y == nullptr) {
        OP_LOGE("aclblasSaxpy", "y must not be nullptr");
        return ACLBLAS_STATUS_INVALID_VALUE;
    }
    // issue #1405: INT32_MIN has no legitimate use (negation is signed-overflow UB and the
    // element offsets it produces address outside the vector), reject it like sdot arch35.
    if (incx == 0 || incx == INT32_MIN) {
        OP_LOGE("aclblasSaxpy", "incx must not be zero or INT32_MIN, got %d", incx);
        return ACLBLAS_STATUS_INVALID_VALUE;
    }
    if (incy == 0 || incy == INT32_MIN) {
        OP_LOGE("aclblasSaxpy", "incy must not be zero or INT32_MIN, got %d", incy);
        return ACLBLAS_STATUS_INVALID_VALUE;
    }
    return ACLBLAS_STATUS_SUCCESS;
}

static SaxpyTilingData CalSaxpyTilingDataContiguous(uint32_t totalN, uint32_t coreNum, float alpha)
{
    SaxpyTilingData tiling{};
    tiling.totalN = totalN;
    tiling.incx = 1;
    tiling.incy = 1;

    constexpr uint32_t alignUnit = SAXPY_ELEMENTS_PER_BLOCK;
    if (coreNum == 0) {
        OP_LOGE("aclblasSaxpy", "coreNum is 0, skip tiling calculation");
        return tiling;
    }
    uint32_t rawPerCore = totalN / coreNum;
    tiling.perCoreN = (rawPerCore / alignUnit) * alignUnit;
    tiling.remainder = totalN - tiling.perCoreN * coreNum;

    constexpr uint32_t queueCount = 2;
    // 连续路径单轮搬运 tile 的元素数上限（2^15）：kernel 按 tileLoop/tileTail 分轮搬运，
    // 该上限约束单轮 DataCopy 规模；UB 容量推导值低于上限时此封顶不生效
    constexpr uint32_t SAXPY_CONTIG_TILE_MAX_ELEMENTS = 32768;
    uint32_t maxElements = UB_SIZE / (queueCount * sizeof(float));
    maxElements = (maxElements / alignUnit) * alignUnit;
    if (maxElements > SAXPY_CONTIG_TILE_MAX_ELEMENTS) {
        maxElements = SAXPY_CONTIG_TILE_MAX_ELEMENTS;
    }
    tiling.tileSize = maxElements;

    tiling.alpha = alpha;

    return tiling;
}

static SaxpyTilingData CalSaxpyTilingDataStrided(
    int64_t n, int64_t incx, int64_t incy, uint32_t aivCoreNum, float alpha)
{
    SaxpyTilingData tiling{};
    tiling.totalN = static_cast<uint32_t>(n);
    tiling.incx = incx;
    tiling.incy = incy;
    tiling.alpha = alpha;

    uint32_t useCoreNum = std::min(aivCoreNum, static_cast<uint32_t>(n));
    if (useCoreNum == 0) {
        useCoreNum = 1;
    }
    if (useCoreNum > SAXPY_MAX_CORE_NUM) {
        useCoreNum = SAXPY_MAX_CORE_NUM;
    }
    tiling.useCoreNum = useCoreNum;

    // 分片计算与 sscal 同构，但这里保留显式游标推进写法（cursor 语义与下面
    // SAXPY_MAX_CORE_NUM 尾槽清零循环衔接），命名与 sscal 的 baseCount/remain 区分
    uint32_t perCoreCount = static_cast<uint32_t>(n) / useCoreNum;
    uint32_t remCount = static_cast<uint32_t>(n) % useCoreNum;
    uint32_t cursorOffset = 0;
    for (uint32_t i = 0; i < useCoreNum; i++) {
        tiling.startOffset[i] = cursorOffset;
        tiling.calCount[i] = perCoreCount + (i < remCount ? 1 : 0);
        cursorOffset += tiling.calCount[i];
    }
    for (uint32_t i = useCoreNum; i < SAXPY_MAX_CORE_NUM; i++) {
        tiling.startOffset[i] = 0;
        tiling.calCount[i] = 0;
    }

    tiling.nthreads = std::min(
        CeilAlign<uint32_t>(CeilDiv<uint32_t>(static_cast<uint32_t>(n), useCoreNum), SIMT_MIN_THREAD_NUM),
        SIMT_MAX_THREAD_NUM);

    return tiling;
}

static aclblasStatus_t LaunchSaxpyKernel(
    aclblasHandle_t handle, int n, int incx, int incy, const float* alpha, float* x, float* y)
{
    uint32_t coreNum = GetAivCoreCount();
    if (coreNum == 0) {
        OP_LOGE("aclblasSaxpy", "GetAivCoreCount failed");
        return ACLBLAS_STATUS_INTERNAL_ERROR;
    }

    uint32_t totalN = static_cast<uint32_t>(n);
    SaxpyTilingData tiling{};
    uint32_t numBlocks;

    if (incx == 1 && incy == 1) {
        numBlocks = (totalN < coreNum) ? totalN : coreNum;
        tiling = CalSaxpyTilingDataContiguous(totalN, numBlocks, *alpha);
    } else {
        numBlocks = std::min(CeilDiv<uint32_t>(totalN, SIMT_MIN_THREAD_NUM), coreNum);
        // kernel 以 blockIdx 直接索引 tiling.calCount[SAXPY_MAX_CORE_NUM] 定长数组，
        // 启动块数必须同步按该上限封顶（对照 sasum/scasum 的封顶口径），
        // 否则核数大于 SAXPY_MAX_CORE_NUM 的硬件上 blockIdx 越界读取 calCount
        if (numBlocks > SAXPY_MAX_CORE_NUM) {
            numBlocks = SAXPY_MAX_CORE_NUM;
        }
        tiling = CalSaxpyTilingDataStrided(n, incx, incy, numBlocks, *alpha);
    }

    OP_LOGD(
        "aclblasSaxpy", "tiling: n=%d incx=%d incy=%d numBlocks=%u alpha=%.6f", n, incx, incy, numBlocks,
        static_cast<double>(*alpha));
    OP_LOGI("aclblasSaxpy", "launching kernel: blocks=%u, cores=%u", numBlocks, coreNum);

    auto* h = handle;
    // issue #1975: 对齐 arch22 saxpy 口径，发射失败不再静默返回 SUCCESS
    const aclError launchErr = saxpy_kernel_do(
        reinterpret_cast<uint8_t*>(x), reinterpret_cast<uint8_t*>(y), nullptr, tiling, numBlocks, h->stream);
    if (launchErr != ACL_SUCCESS) {
        OP_LOGE("aclblasSaxpy", "saxpy_kernel_do launch failed: %d", static_cast<int>(launchErr));
        return ACLBLAS_STATUS_EXECUTION_FAILED;
    }

    return ACLBLAS_STATUS_SUCCESS;
}

aclblasStatus_t aclblasSaxpy(aclblasHandle_t handle, int n, const float* alpha, float* x, int incx, float* y, int incy)
{
    if (handle == nullptr) {
        OP_LOGE("aclblasSaxpy", "handle is nullptr");
        return ACLBLAS_STATUS_HANDLE_IS_NULLPTR;
    }

    // BLAS Level 1 standard: n <= 0 is a no-op, not an error
    if (n <= 0) {
        return ACLBLAS_STATUS_SUCCESS;
    }

    aclblasStatus_t validRet = ValidateSaxpyParams(alpha, x, incx, y, incy);
    if (validRet != ACLBLAS_STATUS_SUCCESS) {
        return validRet;
    }

    // issue #1810: resolve alpha via host/device probe before dereference
    float alphaHost = 0.0f;
    const aclblasStatus_t scalarStatus = ResolveAlphaHost(handle->stream, "aclblasSaxpy", alpha, alphaHost);
    if (scalarStatus != ACLBLAS_STATUS_SUCCESS) {
        return scalarStatus;
    }

    // BLAS Level 1 quick return: alpha == 0 must not read x or touch y,
    // otherwise NaN/Inf in x would pollute y via 0*NaN/0*Inf (matches cblas_saxpy)
    if (alphaHost == 0.0f) {
        return ACLBLAS_STATUS_SUCCESS;
    }

    OP_LOGI("aclblasSaxpy", "n=%d, incx=%d, incy=%d, alpha=%.6f", n, incx, incy, static_cast<double>(alphaHost));

    return LaunchSaxpyKernel(handle, n, incx, incy, &alphaHost, x, y);
}
