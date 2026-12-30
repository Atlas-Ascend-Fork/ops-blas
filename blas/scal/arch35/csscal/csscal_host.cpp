/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file csscal_host.cpp
 * \brief Host-side API implementation for aclblasCsscal:
 *        x[j] = alpha * x[j]（实数标量 alpha 乘以复数向量 x）
 */

#include <cstdint>
#include <algorithm>
#include "acl/acl.h"
#include "log/log.h"
#include "cann_ops_blas.h"
#include "common/helper/aclblas_handle_internal.h"
#include "common/helper/host_utils.h"
#include "csscal_tiling.h"

static uint32_t GetCachedAivCoreCount()
{
    // A single entry per thread avoids the platform singleton's mutex on the
    // hot path. Re-query on device/context changes; never cache a failure.
    static thread_local int32_t cachedDevice = -1;
    static thread_local aclrtContext cachedContext = nullptr;
    static thread_local uint32_t cachedCores = 0;
    int32_t device = -1;
    aclrtContext context = nullptr;
    if (aclrtGetDevice(&device) != ACL_SUCCESS || aclrtGetCurrentContext(&context) != ACL_SUCCESS) {
        return 0;
    }
    if (cachedCores != 0 && cachedDevice == device && cachedContext == context) {
        return cachedCores;
    }
    const uint32_t cores = GetAivCoreCount();
    if (cores != 0) {
        cachedDevice = device;
        cachedContext = context;
        cachedCores = cores;
    }
    return cores;
}

// 计算 incx == 1 的 tiling（连续访问，AIV SIMD 模式）
static CsscalTilingData CalCsscalTilingDataContiguous(uint32_t totalComplexNum, uint32_t aivCoreNum, float alpha)
{
    CsscalTilingData tiling{};
    tiling.totalN = totalComplexNum;
    tiling.incx = 1;

    if (aivCoreNum == 0U) {
        OP_LOGE("aclblasCsscal", "aivCoreNum is 0, skip tiling calculation");
        return tiling;
    }
    constexpr uint32_t alignUnit = CSSCAL_ALIGN_UNIT;
    uint32_t rawPerCore = totalComplexNum / aivCoreNum;
    tiling.perCoreN = (rawPerCore / alignUnit) * alignUnit;
    tiling.remainder = totalComplexNum - tiling.perCoreN * aivCoreNum;

    // One in-place UB region, clamped to the largest actual core workload.
    // A core requiring multiple tiles always uses CSSCAL_TILE_CAPACITY.
    uint32_t maxCoreN = tiling.perCoreN + tiling.remainder;
    tiling.tileSize = std::min(CSSCAL_TILE_CAPACITY, ((maxCoreN + alignUnit - 1) / alignUnit) * alignUnit);

    tiling.alpha = alpha;
    tiling.nthreads = 0;
    tiling.useCoreNum = 0;

    return tiling;
}

// 计算 incx != 1 的 tiling（跳步访问，SIMT 模式）
static CsscalTilingData CalCsscalTilingDataStrided(int64_t n, int64_t incx, uint32_t aivCoreNum, float alpha)
{
    CsscalTilingData tiling{};
    tiling.totalN = static_cast<uint32_t>(n);
    tiling.incx = incx;
    tiling.alpha = alpha;

    uint32_t useCoreNum = std::min(aivCoreNum, static_cast<uint32_t>(n));
    if (useCoreNum > CSSCAL_MAX_CORE_NUM) {
        useCoreNum = CSSCAL_MAX_CORE_NUM;
    }
    if (useCoreNum == 0U) {
        useCoreNum = 1U; // 调用点已保证非零，防御性检查
    }
    tiling.useCoreNum = useCoreNum;

    // 每核分片只传 baseCount/remain 两个标量，具体 startOffset/calCount 由 kernel 按 blockIdx 推导
    tiling.baseCount = static_cast<uint32_t>(n) / useCoreNum;
    tiling.remain = static_cast<uint32_t>(n) % useCoreNum;

    // issue #834: csscal 实测优选的线程排布（每线程处理 1 个复数=2 个 float 分量，
    // 32 线程起步/256 封顶），与全局 kernel_constant.h 的 SIMT_MIN/MAX_THREAD_NUM
    // （128/2048，面向 float 分量粒度的排布）取值不同。此前函数内重定义与全局
    // 同名常量互相遮蔽，重构时极易误删/误改导致线程数静默变化——改用 CSSCAL_
    // 前缀显式命名并注明差异原因，行为不变。
    constexpr uint32_t CSSCAL_SIMT_MIN_THREAD_NUM = 32;
    constexpr uint32_t CSSCAL_SIMT_MAX_THREAD_NUM = 256;
    tiling.nthreads = std::min(
        CeilAlign<uint32_t>(CeilDiv<uint32_t>(static_cast<uint32_t>(n), useCoreNum), CSSCAL_SIMT_MIN_THREAD_NUM),
        CSSCAL_SIMT_MAX_THREAD_NUM);

    tiling.perCoreN = 0;
    tiling.remainder = 0;
    tiling.tileSize = 0;

    return tiling;
}

// issue #1975: 发射状态透传（对齐 GEMM 族 #1914 已合入口径），发射+校验收敛为独立小函数
static aclblasStatus_t CsscalLaunchKernel(
    aclblasHandle_t handle, uint8_t* x, const CsscalTilingData& tiling, uint32_t numBlocks)
{
    const aclError launchErr =
        csscal_kernel_do(reinterpret_cast<uint8_t*>(x), nullptr, tiling, numBlocks, handle->stream);
    if (launchErr != ACL_SUCCESS) {
        OP_LOGE("aclblasCsscal", "csscal_kernel_do launch failed: %d", static_cast<int>(launchErr));
        return ACLBLAS_STATUS_EXECUTION_FAILED;
    }
    return ACLBLAS_STATUS_SUCCESS;
}

// n<=0 为合法 no-op（issue #1092 口径）：incx<0 显式 NOT_SUPPORTED，incx==0 返回
// INVALID_VALUE。抽出为独立小函数，与 sscal 同形校验段在此侧保持独立实现。
static aclblasStatus_t ValidateCsscalIncx(int incx)
{
    if (incx < 0) {
        OP_LOGE("aclblasCsscal", "negative incx is not supported, got incx=%d", incx);
        return ACLBLAS_STATUS_NOT_SUPPORTED;
    }
    if (incx == 0) {
        OP_LOGE("aclblasCsscal", "incx must not be zero");
        return ACLBLAS_STATUS_INVALID_VALUE;
    }
    return ACLBLAS_STATUS_SUCCESS;
}

aclblasStatus_t aclblasCsscal(aclblasHandle_t handle, int n, const float* alpha, aclblasComplex* x, int incx)
{
    // 1. 参数合法性检查
    if (handle == nullptr) {
        OP_LOGE("aclblasCsscal", "handle is nullptr");
        return ACLBLAS_STATUS_HANDLE_IS_NULLPTR;
    }

    // n <= 0 为合法 no-op（issue #1092: incx 不再与 n<=0 混合静默假成功，
    // 对齐 scalex 口径：incx<0 显式 NOT_SUPPORTED，incx==0 返回 INVALID_VALUE）
    if (n <= 0) {
        return ACLBLAS_STATUS_SUCCESS;
    }
    const aclblasStatus_t incxStatus = ValidateCsscalIncx(incx);
    if (incxStatus != ACLBLAS_STATUS_SUCCESS) {
        return incxStatus;
    }

    // n > 0 时检查 alpha 和 x
    if (alpha == nullptr || x == nullptr) {
        OP_LOGE("aclblasCsscal", "alpha and x must not be nullptr");
        return ACLBLAS_STATUS_INVALID_VALUE;
    }

    // issue #1094: alpha 支持 host/device 双位置（对齐同族 sscal #1111 已确立口径，
    // ReadScalarFromHostOrDevice 为 #652 既有 helper）：host 指针直接解引用，
    // device 指针经 handle stream 异步 D2H + 流同步后读回，消除 host 侧对
    // device 指针的裸解引用（段错误/垃圾值静默假成功风险）
    float alphaVal = 0.0f;
    aclblasStatus_t alphaStatus = ReadScalarFromHostOrDevice(alpha, handle->stream, alphaVal);
    if (alphaStatus != ACLBLAS_STATUS_SUCCESS) {
        return alphaStatus;
    }

    // alpha = 1.0 时提前返回（数值结果一致）
    if (alphaVal == 1.0f) {
        return ACLBLAS_STATUS_SUCCESS;
    }

    // alpha = 0.0 是置零操作，不是 no-op，继续执行

    uint32_t aivCoreNum = GetCachedAivCoreCount();
    if (aivCoreNum == 0) {
        OP_LOGE("aclblasCsscal", "GetAivCoreCount failed");
        return ACLBLAS_STATUS_EXECUTION_FAILED;
    }

    uint32_t totalN = static_cast<uint32_t>(n);

    CsscalTilingData tiling{};
    uint32_t numBlocks;

    if (incx == 1) {
        // 连续访问模式
        // At least 256 complex values per core except for a small single-core
        // vector. The former min(n, cores) launched many entirely idle cores.
        numBlocks = std::min(CeilDiv<uint32_t>(totalN, 256), aivCoreNum);
        tiling = CalCsscalTilingDataContiguous(totalN, numBlocks, alphaVal);
    } else {
        // 跳步访问模式
        // issue #1095: tiling 侧 useCoreNum 已按 CSSCAL_MAX_CORE_NUM 封顶，
        // kernel 由 blockIdx 推导元素偏移（baseCount/remain 按 useCoreNum 分片），
        // 启动块数必须同步按该上限封顶（对照 sscal 的封顶口径），否则核数大于
        // 64 的硬件上 blockIdx>=64 的块推导出越界偏移读写 GM（in-place x）
        numBlocks = std::min(CeilDiv<uint32_t>(totalN, 32), std::min(aivCoreNum, CSSCAL_MAX_CORE_NUM));
        tiling = CalCsscalTilingDataStrided(n, incx, numBlocks, alphaVal);
    }

    OP_LOGD(
        "aclblasCsscal", "tiling: n=%d incx=%d numBlocks=%u alpha=%.6f", n, incx, numBlocks,
        static_cast<double>(alphaVal));

    return CsscalLaunchKernel(handle, reinterpret_cast<uint8_t*>(x), tiling, numBlocks);
}
