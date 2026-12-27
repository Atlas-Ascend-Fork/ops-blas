/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file scopy.asc
 * \brief
 */

#include <iostream>
#include <vector>
#include <cstdint>
#include <cstring>
#include <algorithm>
#include <exception>
#include <iterator>
#include <map>
#include <mutex>
#include "acl/acl.h"
#include "cann_ops_blas.h"
#include "cann_ops_blas_common.h"
#include "common/helper/aclblas_handle_internal.h"
#include "common/helper/host_utils.h"

void scopy_kernel_do(uint8_t* x, uint8_t* y, uint8_t* workSpace, uint8_t* tilingGm, uint32_t numBlocks, void* stream);

constexpr uint64_t BYTENUM_PER_FLOAT32_TILING = 4;
constexpr uint64_t UB_BYTENUM_PER_BLOCK_TILING = 32;
constexpr uint64_t ELEMENTS_PER_BLOCK_TILING = UB_BYTENUM_PER_BLOCK_TILING / BYTENUM_PER_FLOAT32_TILING;

struct CopyTilingData {
    uint32_t n;
    uint32_t useCoreNum;
    uint32_t startOffset[40];
    uint32_t calNum[40];
};

CopyTilingData CalTilingData(uint32_t totalEleNum, uint32_t vecCoreNum)
{
    CopyTilingData tilingData{};
    tilingData.n = totalEleNum;
    tilingData.useCoreNum = 0;

    if (vecCoreNum == 0) {
        vecCoreNum = 1;
    }

    // Set zero for startOffset and calNum
    for (uint32_t i = 0; i < vecCoreNum; i++) {
        tilingData.startOffset[i] = 0;
        tilingData.calNum[i] = 0;
    }
    // Num of blocks
    uint32_t totalBlockNum = totalEleNum / ELEMENTS_PER_BLOCK_TILING;
    // Remain elements num
    uint32_t remainNum = totalEleNum % ELEMENTS_PER_BLOCK_TILING;

    if (totalBlockNum == 0) {
        // Use only 1 AIV core.
        tilingData.calNum[0] = remainNum;
        tilingData.useCoreNum = 1;
    } else if (totalBlockNum <= vecCoreNum) {
        for (uint32_t i = 0; i < totalBlockNum; i++) {
            tilingData.startOffset[i] = ELEMENTS_PER_BLOCK_TILING * i;
            tilingData.calNum[i] = ELEMENTS_PER_BLOCK_TILING;
        }
        tilingData.calNum[totalBlockNum - 1] += remainNum;
        tilingData.useCoreNum = totalBlockNum;
    } else {
        uint64_t blockNumEachCore;
        uint32_t remainBlock;

        blockNumEachCore = totalBlockNum / vecCoreNum;
        remainBlock = totalBlockNum % vecCoreNum;

        uint64_t currOffset = 0;
        uint64_t currCalNum = 0;

        for (uint32_t i = 0; i < vecCoreNum; i++) {
            if (i < remainBlock) {
                currCalNum = (blockNumEachCore + 1) * ELEMENTS_PER_BLOCK_TILING;
            } else {
                currCalNum = blockNumEachCore * ELEMENTS_PER_BLOCK_TILING;
            }
            tilingData.startOffset[i] = currOffset;
            tilingData.calNum[i] = currCalNum;
            currOffset += currCalNum;
        }
        tilingData.calNum[vecCoreNum - 1] += remainNum;
        tilingData.useCoreNum = vecCoreNum;
    }
    return tilingData;
}

// tiling 缓冲生命周期（免同步，stpsv/ctrsv/ctpsv 先例）：tiling GM 缓冲按 stream 维度
// 进程级缓存复用，aclrtMemcpyAsync 与 kernel 同 stream 下发——同 stream 任务天然按序，
// 下一轮 H2D 必然排在上一轮 kernel 读完之后执行，无竞态、无阻塞、无泄漏（每 stream
// 一个缓冲，sizeof(CopyTilingData) 足迹，进程生命周期驻留）。issue #1974 的核函数
// Init 阶段异步读 tiling 的 UAF 风险由此消除：缓冲不再随调用释放。内容去重：同 stream
// 连续调用 tiling 逐字节相同时跳过 H2D。
struct CopyTilingSlot {
    uint8_t* dev = nullptr;
    CopyTilingData last = {};
    bool valid = false;
    std::mutex mu; // 序列化同 stream 并发调用的去重读改写（跨 stream 由池锁隔离）
};

static CopyTilingSlot* CopyGetTilingSlot(void* stream)
{
    static std::mutex poolMu;
    static std::map<void*, CopyTilingSlot> pool;
    std::lock_guard<std::mutex> lock(poolMu);
    auto it = pool.find(stream);
    if (it != pool.end()) {
        return &it->second;
    }
    // 槽内含 std::mutex（不可拷贝）——try_emplace 原位默认构造，dev 事后回填
    auto ins = pool.try_emplace(stream);
    uint8_t* buf = nullptr;
    if (aclrtMalloc(reinterpret_cast<void**>(&buf), sizeof(CopyTilingData), ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS) {
        pool.erase(ins.first);
        return nullptr;
    }
    ins.first->second.dev = buf;
    return &ins.first->second;
}

// tiling 槽 H2D 去重 + kernel 下发。锁覆盖「去重判定 + H2D + kernel 下发」全序
// （TOCTOU 防护，stpsv/ctrsv 先例）；异步返回，无内部同步。
static aclblasStatus_t CopyLaunchKernel(
    const CopyTilingData& tiling, uint8_t* x, uint8_t* y, uint32_t numBlocks, void* useStream)
{
    CopyTilingSlot* tilingSlot = CopyGetTilingSlot(useStream);
    if (tilingSlot == nullptr || tilingSlot->dev == nullptr) {
        return ACLBLAS_STATUS_ALLOC_FAILED;
    }
    std::lock_guard<std::mutex> lock(tilingSlot->mu);
    if (!tilingSlot->valid || std::memcmp(&tilingSlot->last, &tiling, sizeof(CopyTilingData)) != 0) {
        const aclError copyRet = aclrtMemcpyAsync(
            tilingSlot->dev, sizeof(CopyTilingData), &tiling, sizeof(CopyTilingData), ACL_MEMCPY_HOST_TO_DEVICE,
            useStream);
        if (copyRet != ACL_SUCCESS) {
            LOG_PRINT("aclrtMemcpyAsync failed. ERROR: %d\n", copyRet);
            return ACLBLAS_STATUS_INTERNAL_ERROR;
        }
        tilingSlot->last = tiling;
        tilingSlot->valid = true;
    }
    scopy_kernel_do(x, y, nullptr, tilingSlot->dev, numBlocks, useStream);
    return ACLBLAS_STATUS_SUCCESS;
}

aclblasStatus_t aclblasScopy_legacy(
    aclblasHandle_t handle, uint8_t* x, uint8_t* y, const int64_t n, const int64_t incx, const int64_t incy)
{
    // issue #779: 对齐全库 handle 判空口径（#765），空 handle 不再静默取空流继续执行
    CHECK_RET(handle != nullptr, LOG_PRINT("aclblasScopy_legacy: handle is nullptr\n");
              return ACLBLAS_STATUS_HANDLE_IS_NULLPTR);
    if (n <= 0) {
        return ACLBLAS_STATUS_SUCCESS;
    }

    if (x == nullptr || y == nullptr) {
        return ACLBLAS_STATUS_INVALID_VALUE;
    }

    auto* h = handle;
    aclrtStream useStream = h->stream;

    uint32_t numBlocks = 8;
    CopyTilingData tiling = CalTilingData(n, numBlocks);

    // Kernel dispatch allocates via the per-stream tiling slot pool (static
    // std::map first-miss insertion) and aclrt device buffers; a std::exception
    // here must not cross the extern "C" boundary (sgemm_grouped_batched
    // contract). Parameter validation stays outside the guard.
    try {
        // 异步返回：无内部同步；调用方读回前自行 aclrtSynchronizeStream
        return CopyLaunchKernel(tiling, x, y, numBlocks, useStream);
    } catch (const std::exception&) {
        LOG_PRINT("aclblasScopy_legacy: host exception in kernel dispatch path\n");
        return ACLBLAS_STATUS_EXECUTION_FAILED;
    }
}

aclblasStatus_t aclblasCcopy(
    aclblasHandle_t handle, int n, const aclblasComplex* x, int incx, aclblasComplex* y, int incy)
{
    // issue #779: 对齐全库 handle 判空口径（#765），空 handle 不再静默取空流继续执行
    CHECK_RET(handle != nullptr, LOG_PRINT("aclblasCcopy: handle is nullptr\n");
              return ACLBLAS_STATUS_HANDLE_IS_NULLPTR);
    if (n <= 0) {
        return ACLBLAS_STATUS_SUCCESS;
    }

    if (x == nullptr || y == nullptr) {
        return ACLBLAS_STATUS_INVALID_VALUE;
    }
    // issue #734: 非连续步长在 arch22 kernel 向量化数据通路不支持步进（strided
    // 路径存在设备任务异常 507035），显式拒绝消除静默错算（对齐 caxpy #692/cgerc
    // #732 口径）。完整步长支持需 kernel 数据通路改造，已在 issue 留痕。
    if (incx != 1 || incy != 1) {
        LOG_PRINT("aclblasCcopy: arch22 kernel requires contiguous layout, got incx=%d incy=%d\n", incx, incy);
        return ACLBLAS_STATUS_INVALID_VALUE;
    }

    auto* h = handle;
    aclrtStream useStream = h->stream;

    uint32_t numBlocks = 8;
    // issue #734: 非连续步长走按复数分核的 strided 路径；连续步长保留原快路径
    const bool strided = (incx != 1 || incy != 1);
    CopyTilingData tiling = CalTilingData(static_cast<uint64_t>(n) * 2, numBlocks);

    // Kernel dispatch allocates via the per-stream tiling slot pool (static
    // std::map first-miss insertion) and aclrt device buffers; a std::exception
    // here must not cross the extern "C" boundary (sgemm_grouped_batched
    // contract). Parameter validation stays outside the guard.
    try {
        // 异步返回：无内部同步；调用方读回前自行 aclrtSynchronizeStream
        return CopyLaunchKernel(
            tiling, reinterpret_cast<uint8_t*>(const_cast<aclblasComplex*>(x)), reinterpret_cast<uint8_t*>(y),
            numBlocks, useStream);
    } catch (const std::exception&) {
        LOG_PRINT("aclblasCcopy: host exception in kernel dispatch path\n");
        return ACLBLAS_STATUS_EXECUTION_FAILED;
    }
}
