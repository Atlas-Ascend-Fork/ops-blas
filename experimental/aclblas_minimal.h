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
#include <acl/acl.h>
#include <cstddef>
#include <cstdint>
#include <complex>
#include <cstdio>
#include <string>
#include <fstream>
#include <sstream>
#include <vector>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include "../include/cann_ops_blas_common.h"

// GM_ADDR type for kernel function declarations
#define GM_ADDR uint8_t*

// Handle type
typedef void* aclblasHandle_t;

// Internal handle structure
struct _aclblas_handle {
    aclrtStream stream = nullptr;
    void* default_workspace = nullptr;
    size_t default_workspace_size = 0;
    void* user_workspace = nullptr;
    size_t user_workspace_size = 0;
    bool use_user_workspace = false;
};

// ---------------------------------------------------------------------------
// Host 入参维度公共校验（aclblasTrsmBatched 与 aclblasCtrsmBatched2 共用单份实现）
// ---------------------------------------------------------------------------

// 64 位尺寸写入 32 位 tiling 前的公共校验：非负与指针判空、INT32 可表示范围、
// lda/ldb 下限（issue #1361）。抽取为单份实现以消除两个 host 文件间的重复代码块；
// alpha/aArray/bArray 仅做判空，以 void* 传入以适配 float 与 std::complex 两种元素类型
inline aclblasStatus_t ValidateTrsmBatchedDims(
    aclblasSideMode_t side, int64_t m, int64_t n, int64_t lda, int64_t ldb, int64_t batchCount, const void* alpha,
    const void* aArray, const void* bArray)
{
    if (m < 0 || n < 0 || batchCount < 0 || alpha == nullptr || aArray == nullptr || bArray == nullptr) {
        return ACLBLAS_STATUS_INVALID_VALUE;
    }
    constexpr int64_t TILING_DIM_INT32_MAX = static_cast<int64_t>(INT32_MAX);
    if (m > TILING_DIM_INT32_MAX || n > TILING_DIM_INT32_MAX || lda > TILING_DIM_INT32_MAX ||
        ldb > TILING_DIM_INT32_MAX || batchCount > TILING_DIM_INT32_MAX) {
        return ACLBLAS_STATUS_INVALID_VALUE;
    }
    int64_t minLda = (side == ACLBLAS_SIDE_LEFT) ? std::max((int64_t)1, m) : std::max((int64_t)1, n);
    if (lda < minLda || ldb < std::max((int64_t)1, m)) {
        return ACLBLAS_STATUS_INVALID_VALUE;
    }
    return ACLBLAS_STATUS_SUCCESS;
}

// API declarations for TrsmBatched
#ifdef __cplusplus
extern "C" {
#endif

aclblasStatus_t aclblasStrsmBatchedEx(
    aclblasHandle_t handle, aclblasSideMode_t side, aclblasFillMode_t uplo, aclblasOperation_t trans,
    aclblasDiagType_t diag, int64_t m, int64_t n, const float* alpha, const float* const A[], int64_t lda,
    float* const B[], int64_t ldb, int64_t batchCount);

#ifdef __cplusplus
}
#endif

// C++ only API (uses std::complex)
#ifdef __cplusplus
aclblasStatus_t aclblasCtrsmBatched(
    aclblasHandle_t handle, aclblasSideMode_t side, aclblasFillMode_t uplo, aclblasOperation_t trans,
    aclblasDiagType_t diag, int64_t m, int64_t n, const std::complex<float>* alpha,
    const std::complex<float>* const A[], int64_t lda, std::complex<float>* const B[], int64_t ldb, int64_t batchCount);
#endif

// ---------------------------------------------------------------------------
// Test file I/O helpers (previously in each op's test/data_utils.h)
// ---------------------------------------------------------------------------

#ifndef ERROR_LOG
#define ERROR_LOG(fmt, args...) fprintf(stdout, "[ERROR]  " fmt "\n", ##args)
#endif

// 配置用例行可选尾列解析（trsm/ctrsm 批量测试 harness 共用）：
// ldb（0=默认 n）、expect（1=期望入参校验拒绝），缺失或非法时保持默认值
template <typename T>
inline void ParseCfgOptionalColumns(std::istringstream& ss, T& ldb, T& expect)
{
    if (!(ss >> ldb) || ldb < 0) {
        ldb = 0;
    }
    ss.clear();
    if (!(ss >> expect) || expect < 0) {
        expect = 0;
    }
}

// 批量释放 device/host 指针数组（未分配的指针保持 nullptr，跳过）：device 侧
// aclrtFree、host 侧 aclrtFreeHost（trsm/ctrsm 测试 harness 共用，两数组按 batch 等长）
template <typename TD, typename TH>
inline void FreeBatchPtrs(std::vector<TD*>& dev, std::vector<TH*>& host)
{
    for (size_t i = 0; i < host.size(); i++) {
        if (dev[i] != nullptr) {
            aclrtFree(dev[i]);
        }
        if (host[i] != nullptr) {
            aclrtFreeHost(host[i]);
        }
    }
}

/**
 * @brief Read data from file
 * @param [in] filePath: file path
 * @param [in] bufferSize: expected file size
 * @param [out] buffer: buffer to store data
 * @param [in] bufferLen: buffer length
 * @return read result
 */
inline bool ReadFile(const std::string& filePath, size_t bufferSize, void* buffer, size_t bufferLen)
{
    if (buffer == nullptr) {
        ERROR_LOG("buffer is nullptr");
        return false;
    }
    if (bufferSize > bufferLen) {
        ERROR_LOG("buffer size is larger than buffer length");
        return false;
    }

    std::ifstream file(filePath, std::ios::binary);
    if (!file.is_open()) {
        ERROR_LOG("Open file failed. path = %s", filePath.c_str());
        return false;
    }

    file.seekg(0, std::ios::end);
    const std::streamoff rawSize = file.tellg();
    if (!file || rawSize < 0) {
        ERROR_LOG("Get file size failed. path = %s", filePath.c_str());
        file.close();
        return false;
    }
    const size_t fileSize = static_cast<size_t>(rawSize);
    file.seekg(0, std::ios::beg);

    if (fileSize != bufferSize) {
        ERROR_LOG("file size %zu != expected size %zu", fileSize, bufferSize);
        file.close();
        return false;
    }

    file.read(static_cast<char*>(buffer), bufferSize);
    if (!file) {
        ERROR_LOG("Read file failed");
        file.close();
        return false;
    }

    file.close();
    return true;
}

/**
 * @brief Write data to file
 * @param [in] filePath: file path
 * @param [in] buffer: data to write to file
 * @param [in] size: size to write
 * @return write result
 */
inline bool WriteFile(const std::string& filePath, const void* buffer, size_t size)
{
    if (buffer == nullptr) {
        ERROR_LOG("Write file failed. buffer is nullptr");
        return false;
    }

    int fd = open(filePath.c_str(), O_RDWR | O_CREAT | O_TRUNC, S_IRUSR | S_IWUSR);
    if (fd < 0) {
        ERROR_LOG("Open file failed. path = %s", filePath.c_str());
        return false;
    }

    ssize_t writeSize = write(fd, buffer, size);
    close(fd);
    if (static_cast<size_t>(writeSize) != size) {
        ERROR_LOG("Write file Failed.");
        return false;
    }

    return true;
}
