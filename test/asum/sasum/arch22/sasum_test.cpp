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
 * \file sasum_test.cpp
 * \brief
 */

#include <cstdint>
#include <iostream>
#include <vector>
#include <algorithm>
#include <iterator>
#include <cmath>
#include "acl/acl.h"
#include "cann_ops_blas.h"

#define CHECK_RET(cond, return_expr) \
    do {                             \
        if (!(cond)) {               \
            return_expr;             \
        }                            \
    } while (0)

#define LOG_PRINT(message, ...)         \
    do {                                \
        printf(message, ##__VA_ARGS__); \
    } while (0)

uint32_t VerifyResult(float output, float golden)
{
    std::cout << "Output: " << output << std::endl;
    std::cout << "Golden: " << golden << std::endl;

    const float epsilon = 1e-4;
    if (std::abs(output - golden) < epsilon) {
        std::cout << "[Success] Case accuracy is verification passed." << std::endl;
        return 0;
    } else {
        std::cout << "[Failed] Case accuracy is verification failed!" << std::endl;
        return 1;
    }
}

int32_t RunStridedCase(
    aclblasHandle_t handle, aclrtStream stream, float* xDevice, float* resultDevice, float& stridedResult)
{
    constexpr size_t outputByteSize = sizeof(float);
    const float stridedInput[] = {1.0f, 99.0f, 2.0f, 99.0f, 3.0f};
    constexpr size_t stridedInputBytes = sizeof(stridedInput);
    aclError aclRet =
        aclrtMemcpy(xDevice, stridedInputBytes, stridedInput, stridedInputBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy strided input failed. ERROR: %d\n", aclRet); return aclRet);

    constexpr int stridedLength = 3;
    constexpr int stridedIncrement = 2;
    auto ret = aclblasSasum(handle, stridedLength, xDevice, stridedIncrement, resultDevice);
    CHECK_RET(ret == ACLBLAS_STATUS_SUCCESS, LOG_PRINT("aclblasSasum strided call failed. ERROR: %d\n", ret);
              return ret);
    aclRet = aclrtSynchronizeStream(stream);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream strided call failed. ERROR: %d\n", aclRet);
              return aclRet);
    aclRet = aclrtMemcpy(&stridedResult, outputByteSize, resultDevice, outputByteSize, ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy strided result failed. ERROR: %d\n", aclRet);
              return aclRet);

    return 0;
}

// issue #1322: 负向入参用例（n<0 与 incx<=0 写零返回成功、x/result 判空拒绝）
// 抽独立函数控制 main 规模（超大函数门禁预检）
static int32_t RunSasumNegativeCases(aclblasHandle_t handle, float* xDevice, float* resultDevice)
{
    constexpr uint32_t totalLength = 128;
    constexpr int incx = 1;
    constexpr size_t outputByteSize = sizeof(float);
    aclblasStatus_t ret;
    aclError aclRet;

    // issue #861: 空 handle 必须返回 HANDLE_IS_NULLPTR，不得解引用空指针
    ret = aclblasSasum(nullptr, totalLength, xDevice, incx, resultDevice);
    CHECK_RET(ret == ACLBLAS_STATUS_HANDLE_IS_NULLPTR,
              LOG_PRINT("aclblasSasum null-handle expect HANDLE_IS_NULLPTR, got %d\n", ret);
              return 1);

    // n <= 0 按 README 契约写零并返回成功，不再经 uint32 回绕越界读
    ret = aclblasSasum(handle, -1, xDevice, incx, resultDevice);
    if (ret != ACLBLAS_STATUS_SUCCESS) {
        LOG_PRINT("aclblasSasum n<0 expect SUCCESS, got %d\n", ret);
        return 1;
    }
    float negNResult = -1.0f;
    aclRet = aclrtMemcpy(&negNResult, outputByteSize, resultDevice, outputByteSize, ACL_MEMCPY_DEVICE_TO_HOST);
    if (aclRet != ACL_SUCCESS) {
        LOG_PRINT("aclrtMemcpy n<0 result failed. ERROR: %d\n", aclRet);
        return aclRet;
    }
    if (negNResult != 0.0f) {
        LOG_PRINT("aclblasSasum n<0 expect result zero, got %f\n", negNResult);
        return 1;
    }

    // incx <= 0 写零并返回成功，不再按连续内存静默错算
    ret = aclblasSasum(handle, totalLength, xDevice, 0, resultDevice);
    if (ret != ACLBLAS_STATUS_SUCCESS) {
        LOG_PRINT("aclblasSasum incx=0 expect SUCCESS, got %d\n", ret);
        return 1;
    }
    float zeroIncResult = -1.0f;
    aclRet = aclrtMemcpy(&zeroIncResult, outputByteSize, resultDevice, outputByteSize, ACL_MEMCPY_DEVICE_TO_HOST);
    if (aclRet != ACL_SUCCESS) {
        LOG_PRINT("aclrtMemcpy incx=0 result failed. ERROR: %d\n", aclRet);
        return aclRet;
    }
    if (zeroIncResult != 0.0f) {
        LOG_PRINT("aclblasSasum incx=0 expect result zero, got %f\n", zeroIncResult);
        return 1;
    }

    // n > 0 且 x/result 为 nullptr 必须返回 INVALID_VALUE
    ret = aclblasSasum(handle, totalLength, nullptr, incx, resultDevice);
    CHECK_RET(ret == ACLBLAS_STATUS_INVALID_VALUE, LOG_PRINT("aclblasSasum null-x expect INVALID_VALUE, got %d\n", ret);
              return 1);
    ret = aclblasSasum(handle, totalLength, xDevice, incx, nullptr);
    CHECK_RET(ret == ACLBLAS_STATUS_INVALID_VALUE,
              LOG_PRINT("aclblasSasum null-result expect INVALID_VALUE, got %d\n", ret);
              return 1);
    return 0;
}

static int32_t InitSasumRuntime(int32_t deviceId, aclblasHandle_t& handle, aclrtStream& stream)
{
    aclError initRet = aclInit(nullptr);
    if (initRet != ACL_SUCCESS) {
        LOG_PRINT("aclInit failed. ERROR: %d\n", initRet);
        return initRet;
    }
    initRet = aclrtSetDevice(deviceId);
    if (initRet != ACL_SUCCESS) {
        LOG_PRINT("aclrtSetDevice failed. ERROR: %d\n", initRet);
        return initRet;
    }
    auto ret = aclblasCreate(&handle);
    CHECK_RET(ret == ACLBLAS_STATUS_SUCCESS, LOG_PRINT("aclblasCreate failed. ERROR: %d\n", ret); return ret);
    initRet = aclrtCreateStream(&stream);
    if (initRet != ACL_SUCCESS) {
        LOG_PRINT("aclrtCreateStream failed. ERROR: %d\n", initRet);
        return initRet;
    }
    ret = aclblasSetStream(handle, stream);
    CHECK_RET(ret == ACLBLAS_STATUS_SUCCESS, LOG_PRINT("aclblasSetStream failed. ERROR: %d\n", ret); return ret);
    return 0;
}

int32_t main(int32_t argc, char* argv[])
{
    int32_t deviceId = 0;

    constexpr uint32_t totalLength = 128;
    constexpr float valueX = 1.2f;
    constexpr int incx = 1;

    std::vector<float> x(totalLength, valueX);
    float result = 0.0f;
    float stridedResult = 0.0f;

    aclblasHandle_t handle = nullptr;
    aclrtStream stream = nullptr;
    int32_t initStatus = InitSasumRuntime(deviceId, handle, stream);
    if (initStatus != 0) {
        return initStatus;
    }
    aclblasStatus_t ret = ACLBLAS_STATUS_SUCCESS;

    float* xDevice = nullptr;
    float* resultDevice = nullptr;

    size_t totalByteSize = totalLength * sizeof(float);
    size_t outputByteSize = sizeof(float);
    aclError aclRet = aclrtMalloc((void**)&xDevice, totalByteSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc xDevice failed. ERROR: %d\n", aclRet); return aclRet);
    aclRet = aclrtMalloc((void**)&resultDevice, outputByteSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc resultDevice failed. ERROR: %d\n", aclRet); return aclRet);

    aclRet = aclrtMemcpy(xDevice, totalByteSize, x.data(), totalByteSize, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy xDevice failed. ERROR: %d\n", aclRet); return aclRet);

    // issue #1322/#861: 负向入参校验（空 handle、n<0/incx<=0 写零、x/result 判空拒绝）
    int32_t negStatus = RunSasumNegativeCases(handle, xDevice, resultDevice);
    CHECK_RET(negStatus == 0, return negStatus);

    ret = aclblasSasum(handle, totalLength, xDevice, incx, resultDevice);
    CHECK_RET(ret == ACLBLAS_STATUS_SUCCESS, LOG_PRINT("aclblasSasum failed. ERROR: %d\n", ret); return ret);

    aclRet = aclrtSynchronizeStream(stream);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", aclRet); return aclRet);
    aclRet = aclrtMemcpy(&result, outputByteSize, resultDevice, outputByteSize, ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy result failed. ERROR: %d\n", aclRet); return aclRet);

    int32_t stridedStatus = RunStridedCase(handle, stream, xDevice, resultDevice, stridedResult);
    CHECK_RET(stridedStatus == 0, return stridedStatus);

    aclrtFree(xDevice);
    aclrtFree(resultDevice);

    aclblasDestroy(handle);
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();

    float golden = totalLength * std::abs(valueX);
    uint32_t status = VerifyResult(result, golden);
    status |= VerifyResult(stridedResult, 6.0f);
    return status;
}
