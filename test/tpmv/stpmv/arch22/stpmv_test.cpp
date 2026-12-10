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
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <algorithm>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <string>
#include <vector>
#include "acl/acl.h"
#include "cann_ops_blas.h"
#include "cann_ops_blas_common.h"

struct TestCase {
    const char* name;
    aclblasFillMode uplo;
    aclblasOperation trans;
    aclblasDiagType diag;
    int64_t n;
    int64_t incx;
    aclblasStatus_t expectResult;
    float tol;
};

static const std::vector<TestCase> gTests = {
    {"LOWER+N NON_UNIT n=32 incx=1", ACLBLAS_LOWER, ACLBLAS_OP_N, ACLBLAS_NON_UNIT, 32, 1, ACLBLAS_STATUS_SUCCESS,
     1e-5f},
    {"UPPER+N NON_UNIT n=32 incx=1", ACLBLAS_UPPER, ACLBLAS_OP_N, ACLBLAS_NON_UNIT, 32, 1, ACLBLAS_STATUS_SUCCESS,
     1e-5f},
    {"LOWER+T UNIT n=32 incx=1", ACLBLAS_LOWER, ACLBLAS_OP_T, ACLBLAS_UNIT, 32, 1, ACLBLAS_STATUS_SUCCESS, 1e-5f},
    {"UPPER+T UNIT n=32 incx=1", ACLBLAS_UPPER, ACLBLAS_OP_T, ACLBLAS_UNIT, 32, 1, ACLBLAS_STATUS_SUCCESS, 1e-5f},
    {"UPPER+C NON_UNIT n=63 incx=1", ACLBLAS_UPPER, ACLBLAS_OP_C, ACLBLAS_NON_UNIT, 63, 1, ACLBLAS_STATUS_SUCCESS,
     1e-4f},
    {"LOWER+N NON_UNIT n=64 incx=2", ACLBLAS_LOWER, ACLBLAS_OP_N, ACLBLAS_NON_UNIT, 64, 2, ACLBLAS_STATUS_SUCCESS,
     1e-4f},
    {"UPPER+T NON_UNIT n=65 incx=-1", ACLBLAS_UPPER, ACLBLAS_OP_T, ACLBLAS_NON_UNIT, 65, -1, ACLBLAS_STATUS_SUCCESS,
     1e-4f},
    {"LOWER+C UNIT n=129 incx=-2", ACLBLAS_LOWER, ACLBLAS_OP_C, ACLBLAS_UNIT, 129, -2, ACLBLAS_STATUS_SUCCESS, 1e-3f},
    {"LOWER+T NON_UNIT n=32 incx=1", ACLBLAS_LOWER, ACLBLAS_OP_T, ACLBLAS_NON_UNIT, 32, 1, ACLBLAS_STATUS_SUCCESS,
     1e-5f},
    {"UPPER+T NON_UNIT n=32 incx=1", ACLBLAS_UPPER, ACLBLAS_OP_T, ACLBLAS_NON_UNIT, 32, 1, ACLBLAS_STATUS_SUCCESS,
     1e-5f},
    {"LOWER+C NON_UNIT n=32 incx=1", ACLBLAS_LOWER, ACLBLAS_OP_C, ACLBLAS_NON_UNIT, 32, 1, ACLBLAS_STATUS_SUCCESS,
     1e-5f},
    {"UPPER+C NON_UNIT n=32 incx=1", ACLBLAS_UPPER, ACLBLAS_OP_C, ACLBLAS_NON_UNIT, 32, 1, ACLBLAS_STATUS_SUCCESS,
     1e-5f},
    {"LOWER+N NON_UNIT n=32 incx=-1", ACLBLAS_LOWER, ACLBLAS_OP_N, ACLBLAS_NON_UNIT, 32, -1, ACLBLAS_STATUS_SUCCESS,
     1e-5f},
    {"UPPER+N NON_UNIT n=32 incx=2", ACLBLAS_UPPER, ACLBLAS_OP_N, ACLBLAS_NON_UNIT, 32, 2, ACLBLAS_STATUS_SUCCESS,
     1e-5f},
    {"UPPER+N UNIT n=32 incx=1", ACLBLAS_UPPER, ACLBLAS_OP_N, ACLBLAS_UNIT, 32, 1, ACLBLAS_STATUS_SUCCESS, 1e-5f},
    {"LOWER+N UNIT n=32 incx=1", ACLBLAS_LOWER, ACLBLAS_OP_N, ACLBLAS_UNIT, 32, 1, ACLBLAS_STATUS_SUCCESS, 1e-5f},
    {"UPPER+C UNIT n=32 incx=1", ACLBLAS_UPPER, ACLBLAS_OP_C, ACLBLAS_UNIT, 32, 1, ACLBLAS_STATUS_SUCCESS, 1e-5f},
    {"n=0", ACLBLAS_LOWER, ACLBLAS_OP_N, ACLBLAS_NON_UNIT, 0, 1, ACLBLAS_STATUS_SUCCESS, 0.f},
    {"handle=nullptr with invalid uplo", ACLBLAS_UPPER, ACLBLAS_OP_N, ACLBLAS_NON_UNIT, 32, 1,
     ACLBLAS_STATUS_HANDLE_IS_NULLPTR, 0.f},
    {"n=1 LOWER+N NON_UNIT", ACLBLAS_LOWER, ACLBLAS_OP_N, ACLBLAS_NON_UNIT, 1, 1, ACLBLAS_STATUS_SUCCESS, 1e-5f},
    {"n=1 UPPER+N UNIT", ACLBLAS_UPPER, ACLBLAS_OP_N, ACLBLAS_UNIT, 1, 1, ACLBLAS_STATUS_SUCCESS, 1e-5f},
    {"n=1 LOWER+T NON_UNIT", ACLBLAS_LOWER, ACLBLAS_OP_T, ACLBLAS_NON_UNIT, 1, 1, ACLBLAS_STATUS_SUCCESS, 1e-5f},
    {"n=2 UPPER+N NON_UNIT", ACLBLAS_UPPER, ACLBLAS_OP_N, ACLBLAS_NON_UNIT, 2, 1, ACLBLAS_STATUS_SUCCESS, 1e-5f},
    {"n=2 LOWER+T UNIT", ACLBLAS_LOWER, ACLBLAS_OP_T, ACLBLAS_UNIT, 2, 1, ACLBLAS_STATUS_SUCCESS, 1e-5f},
    {"n=3 UPPER+N NON_UNIT", ACLBLAS_UPPER, ACLBLAS_OP_N, ACLBLAS_NON_UNIT, 3, 1, ACLBLAS_STATUS_SUCCESS, 1e-5f},
    {"n=127 UPPER+N NON_UNIT", ACLBLAS_UPPER, ACLBLAS_OP_N, ACLBLAS_NON_UNIT, 127, 1, ACLBLAS_STATUS_SUCCESS, 1e-4f},
    {"n=128 LOWER+N NON_UNIT", ACLBLAS_LOWER, ACLBLAS_OP_N, ACLBLAS_NON_UNIT, 128, 1, ACLBLAS_STATUS_SUCCESS, 1e-4f},
    {"n=255 UPPER+T NON_UNIT", ACLBLAS_UPPER, ACLBLAS_OP_T, ACLBLAS_NON_UNIT, 255, 1, ACLBLAS_STATUS_SUCCESS, 1e-4f},
    {"n=257 LOWER+N NON_UNIT", ACLBLAS_LOWER, ACLBLAS_OP_N, ACLBLAS_NON_UNIT, 257, 1, ACLBLAS_STATUS_SUCCESS, 1e-4f},
    {"n=512 LOWER+N UNIT incx=3", ACLBLAS_LOWER, ACLBLAS_OP_N, ACLBLAS_UNIT, 512, 3, ACLBLAS_STATUS_SUCCESS, 1e-4f},
    {"n=512 UPPER+N NON_UNIT incx=-1", ACLBLAS_UPPER, ACLBLAS_OP_N, ACLBLAS_NON_UNIT, 512, -1, ACLBLAS_STATUS_SUCCESS,
     1e-4f},
    {"n=1024 LOWER+N NON_UNIT", ACLBLAS_LOWER, ACLBLAS_OP_N, ACLBLAS_NON_UNIT, 1024, 1, ACLBLAS_STATUS_SUCCESS, 1e-4f},
    {"n=1024 UPPER+N NON_UNIT", ACLBLAS_UPPER, ACLBLAS_OP_N, ACLBLAS_NON_UNIT, 1024, 1, ACLBLAS_STATUS_SUCCESS, 1e-4f},
    {"n=2048 LOWER+T NON_UNIT", ACLBLAS_LOWER, ACLBLAS_OP_T, ACLBLAS_NON_UNIT, 2048, 1, ACLBLAS_STATUS_SUCCESS, 1e-4f},
    {"n=2048 UPPER+T NON_UNIT", ACLBLAS_UPPER, ACLBLAS_OP_T, ACLBLAS_NON_UNIT, 2048, 1, ACLBLAS_STATUS_SUCCESS, 1e-4f},
    {"INVALID uplo", static_cast<aclblasFillMode>(0), ACLBLAS_OP_N, ACLBLAS_NON_UNIT, 10, 1,
     ACLBLAS_STATUS_INVALID_VALUE, 0.f},
    {"INVALID trans", ACLBLAS_LOWER, static_cast<aclblasOperation>(0), ACLBLAS_NON_UNIT, 10, 1,
     ACLBLAS_STATUS_INVALID_VALUE, 0.f},
    {"INVALID diag", ACLBLAS_UPPER, ACLBLAS_OP_N, static_cast<aclblasDiagType>(0), 10, 1, ACLBLAS_STATUS_INVALID_VALUE,
     0.f},
    {"incx=0", ACLBLAS_LOWER, ACLBLAS_OP_N, ACLBLAS_NON_UNIT, 10, 0, ACLBLAS_STATUS_INVALID_VALUE, 0.f},
    {"n<0", ACLBLAS_UPPER, ACLBLAS_OP_N, ACLBLAS_NON_UNIT, -1, 1, ACLBLAS_STATUS_INVALID_VALUE, 0.f},
    {"handle is nullptr", ACLBLAS_LOWER, ACLBLAS_OP_N, ACLBLAS_NON_UNIT, 10, 1, ACLBLAS_STATUS_HANDLE_IS_NULLPTR, 0.f},
    {"n>UINT32_MAX", ACLBLAS_LOWER, ACLBLAS_OP_N, ACLBLAS_NON_UNIT,
     static_cast<int64_t>(std::numeric_limits<uint32_t>::max()) + 1LL, 1, ACLBLAS_STATUS_INVALID_VALUE, 0.f},
    {"n>UINT32_MAX negative incx", ACLBLAS_UPPER, ACLBLAS_OP_T, ACLBLAS_UNIT,
     static_cast<int64_t>(std::numeric_limits<uint32_t>::max()) + 1LL, -1, ACLBLAS_STATUS_INVALID_VALUE, 0.f},
    {"incx=INT64_MIN n=10", ACLBLAS_LOWER, ACLBLAS_OP_N, ACLBLAS_NON_UNIT, 10, std::numeric_limits<int64_t>::min(),
     ACLBLAS_STATUS_INVALID_VALUE, 0.f},
    {"incx=INT64_MIN n=1", ACLBLAS_UPPER, ACLBLAS_OP_T, ACLBLAS_NON_UNIT, 1, std::numeric_limits<int64_t>::min(),
     ACLBLAS_STATUS_INVALID_VALUE, 0.f},
    {"span overflow uint64_t positive", ACLBLAS_LOWER, ACLBLAS_OP_N, ACLBLAS_NON_UNIT, 4,
     std::numeric_limits<int64_t>::max(), ACLBLAS_STATUS_INVALID_VALUE, 0.f},
    {"span overflow uint64_t negative", ACLBLAS_UPPER, ACLBLAS_OP_T, ACLBLAS_NON_UNIT, 4,
     -std::numeric_limits<int64_t>::max(), ACLBLAS_STATUS_INVALID_VALUE, 0.f},
    {"span overflow uint64_t large n", ACLBLAS_LOWER, ACLBLAS_OP_N, ACLBLAS_NON_UNIT, 1000000000LL, 100000000000LL,
     ACLBLAS_STATUS_INVALID_VALUE, 0.f},
    {"byte span overflow size_t", ACLBLAS_LOWER, ACLBLAS_OP_N, ACLBLAS_NON_UNIT, 2, std::numeric_limits<int64_t>::max(),
     ACLBLAS_STATUS_INVALID_VALUE, 0.f},
    {"n=1 incx=INT64_MAX", ACLBLAS_LOWER, ACLBLAS_OP_N, ACLBLAS_NON_UNIT, 1, std::numeric_limits<int64_t>::max(),
     ACLBLAS_STATUS_SUCCESS, 1e-5f},
    {"n=1 incx=-INT64_MAX", ACLBLAS_UPPER, ACLBLAS_OP_T, ACLBLAS_NON_UNIT, 1, -std::numeric_limits<int64_t>::max(),
     ACLBLAS_STATUS_SUCCESS, 1e-5f},
};

static inline uint64_t AbsIncxU64(int64_t incx)
{
    return (incx >= 0) ? static_cast<uint64_t>(incx) : (static_cast<uint64_t>(-(incx + 1)) + 1ULL);
}

static inline bool IsFormulaA(uint32_t uplo, uint32_t trans)
{
    return (
        (uplo == ACLBLAS_LOWER && trans == ACLBLAS_OP_N) ||
        (uplo == ACLBLAS_UPPER && (trans == ACLBLAS_OP_T || trans == ACLBLAS_OP_C)));
}

static inline uint64_t PackedIndex(uint64_t row, uint64_t col, bool isFormulaA)
{
    if (isFormulaA) {
        return row * (row + 1ULL) / 2ULL + col;
    }
    return row + col * (col + 1ULL) / 2ULL;
}

static inline uint64_t PhysicalPos(uint64_t logical, uint64_t n, int64_t incx, uint64_t absIncx)
{
    return (incx >= 0) ? (logical * absIncx) : ((n - 1ULL - logical) * absIncx);
}

static void GeneratePacked(std::vector<float>& ap, uint32_t n, bool isUpper, uint32_t seed)
{
    size_t packedSize = static_cast<size_t>(n) * (n + 1ULL) / 2ULL;
    ap.assign(packedSize, 0.0f);
    std::mt19937 rng(seed + 100);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

    if (isUpper) {
        for (uint32_t col = 0; col < n; ++col) {
            for (uint32_t row = 0; row <= col; ++row) {
                ap[row + static_cast<size_t>(col) * (col + 1ULL) / 2ULL] = dist(rng);
            }
        }
    } else {
        for (uint32_t row = 0; row < n; ++row) {
            for (uint32_t col = 0; col <= row; ++col) {
                ap[static_cast<size_t>(row) * (row + 1ULL) / 2ULL + col] = dist(rng);
            }
        }
    }
}

static void GenerateX(std::vector<float>& x, uint32_t n, int64_t incx, uint32_t seed)
{
    uint64_t absInc = AbsIncxU64(incx);
    size_t bufSize = static_cast<size_t>(static_cast<uint64_t>(n - 1U) * absInc + 1ULL);
    x.assign(bufSize, 0.0f);
    std::mt19937 rng(seed + 200);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

    for (uint32_t i = 0; i < n; ++i) {
        uint64_t pos = PhysicalPos(i, n, incx, absInc);
        x[static_cast<size_t>(pos)] = dist(rng);
    }
}

static void ComputeGolden(
    const std::vector<float>& ap, const std::vector<float>& xInput, std::vector<float>& y, uint32_t n, uint32_t uplo,
    uint32_t trans, uint32_t diag, int64_t incx)
{
    bool isFormulaA = IsFormulaA(uplo, trans);
    bool isUnit = (diag == ACLBLAS_UNIT);
    uint64_t absInc = AbsIncxU64(incx);

    y.assign(xInput.size(), 0.0f);

    for (uint32_t row = 0; row < n; ++row) {
        float sum = 0.0f;
        uint32_t colStart, colEnd;
        if (isFormulaA) {
            colStart = 0;
            colEnd = row;
        } else {
            colStart = row;
            colEnd = n - 1U;
        }
        for (uint32_t col = colStart; col <= colEnd; ++col) {
            float aVal;
            if (isUnit && col == row) {
                aVal = 1.0f;
            } else {
                aVal = ap[static_cast<size_t>(PackedIndex(row, col, isFormulaA))];
            }
            uint64_t xPos = PhysicalPos(col, n, incx, absInc);
            sum += aVal * xInput[static_cast<size_t>(xPos)];
        }
        uint64_t yPos = PhysicalPos(row, n, incx, absInc);
        y[static_cast<size_t>(yPos)] = sum;
    }
}

static int RunCase(const TestCase& tc, aclblasHandle_t handle, aclrtStream stream)
{
    auto toLegacyUplo = static_cast<aclblasFillMode>(tc.uplo);
    auto toLegacyTrans = static_cast<aclblasOperation>(tc.trans);
    auto toLegacyDiag = static_cast<aclblasDiagType>(tc.diag);

    std::cout << "  " << tc.name << " ... " << std::flush;

    if (tc.n == 0 || tc.n < 0 || tc.expectResult != ACLBLAS_STATUS_SUCCESS) {
        aclblasHandle_t useHandle = (tc.expectResult == ACLBLAS_STATUS_HANDLE_IS_NULLPTR) ? nullptr : handle;
        float dummyA = 0.0f;
        float dummyX = 0.0f;
        float dummyY = 0.0f;
        // n==0 允许空指针快速返回；n>0 的负向校验用例提供非空哨兵指针，确保真正覆盖到目标参数校验分支
        const float* aPtr = (tc.n > 0) ? &dummyA : nullptr;
        const float* xPtr = (tc.n > 0) ? &dummyX : nullptr;
        float* yPtr = (tc.n > 0) ? &dummyY : nullptr;
        aclblasStatus_t ret =
            aclblasStpmv_legacy(useHandle, toLegacyUplo, toLegacyTrans, toLegacyDiag, tc.n, aPtr, xPtr, yPtr, tc.incx);
        if (ret != tc.expectResult) {
            std::cout << "FAILED: expected " << static_cast<int>(tc.expectResult) << ", got " << static_cast<int>(ret)
                      << std::endl;
            return 1;
        }
        if (tc.expectResult == ACLBLAS_STATUS_NOT_SUPPORTED) {
            std::cout << "PASSED (NOT_SUPPORTED)" << std::endl;
        } else {
            std::cout << "PASSED" << std::endl;
        }
        return 0;
    }

    uint32_t nU32 = static_cast<uint32_t>(tc.n);
    bool isUpper = (tc.uplo == ACLBLAS_UPPER);

    uint32_t seed = static_cast<uint32_t>(static_cast<uint64_t>(tc.n) + AbsIncxU64(tc.incx) * 1000ULL);

    std::vector<float> apHost;
    GeneratePacked(apHost, nU32, isUpper, seed);
    std::vector<float> xHost;
    GenerateX(xHost, nU32, tc.incx, seed);

    size_t packedBytes = apHost.size() * sizeof(float);
    size_t xBytes = xHost.size() * sizeof(float);

    void* dAP = nullptr;
    aclError aclRet = aclrtMalloc(&dAP, packedBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    if (aclRet != ACL_SUCCESS) {
        std::cout << "FAILED: aclrtMalloc dAP" << std::endl;
        return 1;
    }
    // issue #593: H2D 拷贝失败时报错退出，不得在未初始化设备内存上执行内核
    aclRet = aclrtMemcpy(dAP, packedBytes, apHost.data(), packedBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    if (aclRet != ACL_SUCCESS) {
        aclrtFree(dAP);
        std::cout << "FAILED: aclrtMemcpy dAP ERROR " << aclRet << std::endl;
        return 1;
    }

    void* dX = nullptr;
    aclRet = aclrtMalloc(&dX, xBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    if (aclRet != ACL_SUCCESS) {
        aclrtFree(dAP);
        std::cout << "FAILED: aclrtMalloc dX" << std::endl;
        return 1;
    }
    aclRet = aclrtMemcpy(dX, xBytes, xHost.data(), xBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    if (aclRet != ACL_SUCCESS) {
        aclrtFree(dAP);
        aclrtFree(dX);
        std::cout << "FAILED: aclrtMemcpy dX ERROR " << aclRet << std::endl;
        return 1;
    }

    void* dY = nullptr;
    aclRet = aclrtMalloc(&dY, xBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    if (aclRet != ACL_SUCCESS) {
        aclrtFree(dAP);
        aclrtFree(dX);
        std::cout << "FAILED: aclrtMalloc dY" << std::endl;
        return 1;
    }
    {
        std::vector<float> yZero(xHost.size(), 0.0f);
        aclRet = aclrtMemcpy(dY, xBytes, yZero.data(), xBytes, ACL_MEMCPY_HOST_TO_DEVICE);
        if (aclRet != ACL_SUCCESS) {
            aclrtFree(dAP);
            aclrtFree(dX);
            aclrtFree(dY);
            std::cout << "FAILED: aclrtMemcpy dY ERROR " << aclRet << std::endl;
            return 1;
        }
    }

    aclblasStatus_t blasRet = aclblasStpmv_legacy(
        handle, toLegacyUplo, toLegacyTrans, toLegacyDiag, tc.n, static_cast<const float*>(dAP),
        static_cast<const float*>(dX), static_cast<float*>(dY), tc.incx);

    if (blasRet != tc.expectResult) {
        aclrtFree(dAP);
        aclrtFree(dX);
        aclrtFree(dY);
        std::cout << "FAILED: expected " << static_cast<int>(tc.expectResult) << ", got " << static_cast<int>(blasRet)
                  << std::endl;
        return 1;
    }

    // issue #593: 同步/D2H 失败时报错退出，不得以全零或陈旧数据参与比较
    aclRet = aclrtSynchronizeStream(stream);
    if (aclRet != ACL_SUCCESS) {
        aclrtFree(dAP);
        aclrtFree(dX);
        aclrtFree(dY);
        std::cout << "FAILED: aclrtSynchronizeStream ERROR " << aclRet << std::endl;
        return 1;
    }

    std::vector<float> yNPU(xHost.size());
    aclRet = aclrtMemcpy(yNPU.data(), xBytes, dY, xBytes, ACL_MEMCPY_DEVICE_TO_HOST);
    if (aclRet != ACL_SUCCESS) {
        aclrtFree(dAP);
        aclrtFree(dX);
        aclrtFree(dY);
        std::cout << "FAILED: aclrtMemcpy D2H ERROR " << aclRet << std::endl;
        return 1;
    }

    std::vector<float> yGolden;
    ComputeGolden(
        apHost, xHost, yGolden, nU32, static_cast<uint32_t>(tc.uplo), static_cast<uint32_t>(tc.trans),
        static_cast<uint32_t>(tc.diag), tc.incx);

    aclrtFree(dAP);
    aclrtFree(dX);
    aclrtFree(dY);

    float maxDiff = 0.0f;
    for (size_t i = 0; i < yNPU.size(); ++i) {
        float diff = std::abs(yNPU[i] - yGolden[i]);
        if (diff > maxDiff)
            maxDiff = diff;
    }

    float absTol = tc.tol;
    float relTol = tc.tol;
    for (size_t i = 0; i < yNPU.size(); ++i) {
        float diff = std::abs(yNPU[i] - yGolden[i]);
        float scale = std::max(std::abs(yNPU[i]), std::abs(yGolden[i]));
        if (diff > absTol && diff > relTol * scale) {
            std::cout << "FAILED at index " << i << " (" << yNPU[i] << " vs " << yGolden[i] << " diff=" << diff << ")"
                      << std::endl;
            return 1;
        }
    }

    std::cout << "PASSED (maxDiff=" << maxDiff << ")" << std::endl;
    return 0;
}

static int RunExtraBoundaryAndIndexChecks(aclblasHandle_t handle)
{
    int failed = 0;
    float dummy = 0.0f;

    auto checkNullPtr = [&](const char* name, const float* ap, const float* x, float* y) {
        std::cout << "  " << name << " ... " << std::flush;
        aclblasStatus_t ret =
            aclblasStpmv_legacy(handle, ACLBLAS_LOWER, ACLBLAS_OP_N, ACLBLAS_NON_UNIT, 10, ap, x, y, 1);
        if (ret != ACLBLAS_STATUS_INVALID_VALUE) {
            std::cout << "FAILED: expected INVALID_VALUE, got " << static_cast<int>(ret) << std::endl;
            return 1;
        }
        std::cout << "PASSED" << std::endl;
        return 0;
    };

    failed += checkNullPtr("aPacked is nullptr", nullptr, &dummy, &dummy);
    failed += checkNullPtr("x is nullptr", &dummy, nullptr, &dummy);
    failed += checkNullPtr("y is nullptr", &dummy, &dummy, nullptr);

    // 校验 64 位无 UB 绝对值与超 2^32 跨度物理索引算术（n=100000, incx=±50000，总跨度 > UINT32_MAX）
    std::cout << "  64-bit position and INT64_MIN abs math ... " << std::flush;
    const uint64_t expectedInt64MinAbs = static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) + 1ULL;
    const uint64_t gotInt64MinAbs = AbsIncxU64(std::numeric_limits<int64_t>::min());
    const uint64_t bigN = 100000ULL;
    const int64_t bigInc = 50000LL;
    const uint64_t bigAbsInc = AbsIncxU64(bigInc);
    const uint64_t bigSpan = (bigN - 1ULL) * bigAbsInc + 1ULL;
    const uint64_t posEnd = PhysicalPos(bigN - 1ULL, bigN, bigInc, bigAbsInc);
    const uint64_t negStart = PhysicalPos(0ULL, bigN, -bigInc, bigAbsInc);
    const uint64_t negEnd = PhysicalPos(bigN - 1ULL, bigN, -bigInc, bigAbsInc);
    const uint64_t u32MaxN = static_cast<uint64_t>(std::numeric_limits<uint32_t>::max());
    const uint64_t u32PosEnd = PhysicalPos(u32MaxN - 1ULL, u32MaxN, 1LL, 1ULL);
    const uint64_t u32PackedLast = PackedIndex(u32MaxN - 1ULL, u32MaxN - 1ULL, true);
    if (gotInt64MinAbs != expectedInt64MinAbs || bigSpan != 4999950001ULL || posEnd != 4999950000ULL ||
        negStart != 4999950000ULL || negEnd != 0ULL || u32PosEnd != u32MaxN - 1ULL ||
        u32PackedLast != u32MaxN * (u32MaxN + 1ULL) / 2ULL - 1ULL) {
        std::cout << "FAILED" << std::endl;
        ++failed;
    } else {
        std::cout << "PASSED" << std::endl;
    }

    return failed;
}

int32_t main(int32_t argc, char* argv[])
{
    (void)argc;
    (void)argv;

    int32_t deviceId = 0;
    aclError ret = aclInit(nullptr);
    if (ret != ACL_SUCCESS) {
        fprintf(stderr, "aclInit failed. ERROR: %d\n", ret);
        return ret;
    }

    ret = aclrtSetDevice(deviceId);
    if (ret != ACL_SUCCESS) {
        fprintf(stderr, "aclrtSetDevice failed. ERROR: %d\n", ret);
        aclFinalize();
        return ret;
    }

    aclrtStream stream = nullptr;
    ret = aclrtCreateStream(&stream);
    if (ret != ACL_SUCCESS) {
        fprintf(stderr, "aclrtCreateStream failed. ERROR: %d\n", ret);
        aclrtResetDevice(deviceId);
        aclFinalize();
        return ret;
    }

    aclblasHandle_t handle = nullptr;
    // issue #593: 句柄创建/绑定失败时不得以未初始化句柄继续
    aclblasStatus_t blasRet = aclblasCreate(&handle);
    if (blasRet != ACLBLAS_STATUS_SUCCESS) {
        fprintf(stderr, "aclblasCreate failed. ERROR: %d\n", blasRet);
        aclrtDestroyStream(stream);
        aclrtResetDevice(deviceId);
        aclFinalize();
        return blasRet;
    }
    blasRet = aclblasSetStream(handle, stream);
    if (blasRet != ACLBLAS_STATUS_SUCCESS) {
        fprintf(stderr, "aclblasSetStream failed. ERROR: %d\n", blasRet);
        aclblasDestroy(handle);
        aclrtDestroyStream(stream);
        aclrtResetDevice(deviceId);
        aclFinalize();
        return blasRet;
    }

    int failed = 0;
    int total = static_cast<int>(gTests.size()) + 4;

    std::cout << "Running " << total << " stpmv arch22 test cases..." << std::endl;

    for (const auto& tc : gTests) {
        if (RunCase(tc, handle, stream) != 0) {
            ++failed;
        }
    }
    failed += RunExtraBoundaryAndIndexChecks(handle);

    std::cout << "\nResults: " << (total - failed) << "/" << total << " passed" << std::endl;

    aclblasDestroy(handle);
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();

    return (failed == 0) ? 0 : 1;
}
