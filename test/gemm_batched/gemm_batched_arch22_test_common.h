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

// Family-shared arch22 execution harness (pooled device allocation, negative
// case dispatch, accuracy execution, and perf timing). Each operator supplies
// its own interface-level <op>_param.h and <op>_golden.h via Traits.

#include <algorithm>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

#include "acl/acl.h"
#include "blas_test.h"
#include "cann_ops_blas.h"
#include "fill.h"
#include "gemm_batched_arch22_test_verify.h"

namespace gemm_batched_arch22_test {

struct PooledDeviceBuffers {
    void* aPool = nullptr;
    void* bPool = nullptr;
    void* cPool = nullptr;
    void* aPtrArr = nullptr;
    void* bPtrArr = nullptr;
    void* cPtrArr = nullptr;

    static void ReleasePtr(void*& ptr)
    {
        if (ptr != nullptr) {
            aclrtFree(ptr);
            ptr = nullptr;
        }
    }

    void Free()
    {
        ReleasePtr(aPool);
        ReleasePtr(bPool);
        ReleasePtr(cPool);
        ReleasePtr(aPtrArr);
        ReleasePtr(bPtrArr);
        ReleasePtr(cPtrArr);
    }
};

inline void InitBatchPoolPtrs(void* pool, void*& ptrArr, size_t elemBytes, int batchCount)
{
    const size_t ptrBytes = static_cast<size_t>(batchCount) * sizeof(void*);
    std::vector<void*> ptrs(static_cast<size_t>(batchCount), nullptr);
    for (int b = 0; b < batchCount; ++b) {
        ptrs[static_cast<size_t>(b)] = static_cast<uint8_t*>(pool) + static_cast<size_t>(b) * elemBytes;
    }
    ASSERT_EQ(aclrtMalloc(&ptrArr, ptrBytes, ACL_MEM_MALLOC_HUGE_FIRST), ACL_SUCCESS);
    ASSERT_EQ(aclrtMemcpy(ptrArr, ptrBytes, ptrs.data(), ptrBytes, ACL_MEMCPY_HOST_TO_DEVICE), ACL_SUCCESS);
}

inline void AllocAndUploadBatchPool(
    void*& pool, void*& ptrArr, const void* hostData, size_t elemBytes, int batchCount, bool zeroInit)
{
    const size_t totalBytes = elemBytes * static_cast<size_t>(batchCount);
    ASSERT_EQ(aclrtMalloc(&pool, totalBytes, ACL_MEM_MALLOC_HUGE_FIRST), ACL_SUCCESS);
    if (zeroInit) {
        ASSERT_EQ(aclrtMemset(pool, totalBytes, 0, totalBytes), ACL_SUCCESS);
    } else {
        ASSERT_EQ(aclrtMemcpy(pool, totalBytes, hostData, totalBytes, ACL_MEMCPY_HOST_TO_DEVICE), ACL_SUCCESS);
    }
    InitBatchPoolPtrs(pool, ptrArr, elemBytes, batchCount);
}

template <typename Traits>
inline void RunNegativeCase(
    const typename Traits::Param& p, aclblasHandle_t testHandle, const typename Traits::Elem* alphaPtr,
    const typename Traits::Elem* betaPtr)
{
    using Elem = typename Traits::Elem;
    void* dummyA = nullptr;
    void* dummyB = nullptr;
    void* dummyC = nullptr;
    if (!p.aarrayNull) {
        ASSERT_EQ(aclrtMalloc(&dummyA, sizeof(void*), ACL_MEM_MALLOC_HUGE_FIRST), ACL_SUCCESS);
    }
    if (!p.barrayNull) {
        ASSERT_EQ(aclrtMalloc(&dummyB, sizeof(void*), ACL_MEM_MALLOC_HUGE_FIRST), ACL_SUCCESS);
    }
    if (!p.carrayNull) {
        ASSERT_EQ(aclrtMalloc(&dummyC, sizeof(void*), ACL_MEM_MALLOC_HUGE_FIRST), ACL_SUCCESS);
    }
    const aclblasStatus_t ret = Traits::Invoke(
        testHandle, p.transA, p.transB, p.m, p.n, p.k, alphaPtr, reinterpret_cast<const Elem* const*>(dummyA), p.lda,
        reinterpret_cast<const Elem* const*>(dummyB), p.ldb, betaPtr, reinterpret_cast<Elem* const*>(dummyC), p.ldc,
        p.batchCount);
    PooledDeviceBuffers::ReleasePtr(dummyA);
    PooledDeviceBuffers::ReleasePtr(dummyB);
    PooledDeviceBuffers::ReleasePtr(dummyC);
    EXPECT_EQ(static_cast<int>(ret), static_cast<int>(p.expectResult)) << p.caseName;
}

template <typename Traits>
inline void RunPerfCase(
    const typename Traits::Param& p, aclblasHandle_t testHandle, aclrtStream stream,
    const typename Traits::Elem* alphaPtr, const typename Traits::Elem* betaPtr, size_t aElems, size_t bElems,
    size_t cElems)
{
    using Elem = typename Traits::Elem;
    PooledDeviceBuffers buf;
    AllocAndUploadBatchPool(buf.aPool, buf.aPtrArr, nullptr, aElems * sizeof(Elem), p.batchCount, true);
    AllocAndUploadBatchPool(buf.bPool, buf.bPtrArr, nullptr, bElems * sizeof(Elem), p.batchCount, true);
    AllocAndUploadBatchPool(buf.cPool, buf.cPtrArr, nullptr, cElems * sizeof(Elem), p.batchCount, true);

    const auto* dA = reinterpret_cast<const Elem* const*>(buf.aPtrArr);
    const auto* dB = reinterpret_cast<const Elem* const*>(buf.bPtrArr);
    auto* dC = reinterpret_cast<Elem* const*>(buf.cPtrArr);
    constexpr int kWarmups = 5;
    constexpr int kSamples = 10;
    for (int i = 0; i < kWarmups; ++i) {
        ASSERT_EQ(
            Traits::Invoke(
                testHandle, p.transA, p.transB, p.m, p.n, p.k, alphaPtr, dA, p.lda, dB, p.ldb, betaPtr, dC, p.ldc,
                p.batchCount),
            ACLBLAS_STATUS_SUCCESS);
    }
    ASSERT_EQ(aclrtSynchronizeStream(stream), ACL_SUCCESS);

    aclrtEvent evStart = nullptr;
    aclrtEvent evEnd = nullptr;
    ASSERT_EQ(aclrtCreateEvent(&evStart), ACL_SUCCESS);
    ASSERT_EQ(aclrtCreateEvent(&evEnd), ACL_SUCCESS);
    ASSERT_EQ(aclrtRecordEvent(evStart, stream), ACL_SUCCESS);
    for (int i = 0; i < kSamples; ++i) {
        ASSERT_EQ(
            Traits::Invoke(
                testHandle, p.transA, p.transB, p.m, p.n, p.k, alphaPtr, dA, p.lda, dB, p.ldb, betaPtr, dC, p.ldc,
                p.batchCount),
            ACLBLAS_STATUS_SUCCESS);
    }
    ASSERT_EQ(aclrtRecordEvent(evEnd, stream), ACL_SUCCESS);
    ASSERT_EQ(aclrtSynchronizeStream(stream), ACL_SUCCESS);

    float elapsedMs = 0.0f;
    ASSERT_EQ(aclrtEventElapsedTime(&elapsedMs, evStart, evEnd), ACL_SUCCESS);
    aclrtDestroyEvent(evStart);
    aclrtDestroyEvent(evEnd);
    buf.Free();

    const double avgUs = (static_cast<double>(elapsedMs) * 1000.0) / kSamples;
    std::cout << std::fixed << std::setprecision(3) << "[PERF] case=" << p.caseName << " m=" << p.m << " n=" << p.n
              << " k=" << p.k << " batch=" << p.batchCount << " avg_us=" << avgUs << std::endl;
}

template <typename Traits>
inline void PrepareHostInputs(
    const typename Traits::Param& p, bool needA, bool needB, size_t aElems, size_t bElems, size_t cElems,
    std::vector<typename Traits::Elem>& hA, std::vector<typename Traits::Elem>& hB,
    std::vector<typename Traits::Elem>& hC, std::vector<typename Traits::Elem>& hGold)
{
    using Elem = typename Traits::Elem;
    const Elem sentinel = Traits::PadSentinel();
    const int bCnt = p.batchCount;
    hA.resize(needA ? aElems * static_cast<size_t>(bCnt) : 0);
    hB.resize(needB ? bElems * static_cast<size_t>(bCnt) : 0);
    hC.resize(cElems * static_cast<size_t>(bCnt));
    hGold.resize(cElems * static_cast<size_t>(bCnt));

    for (int b = 0; b < bCnt; ++b) {
        const uint32_t seed = p.randomSeed + static_cast<uint32_t>(b * 3);
        if (needA) {
            auto tmp = makeBlasArray(static_cast<int64_t>(aElems), p.aFill, seed);
            Traits::ConvertFromF32(tmp, hA.data() + static_cast<size_t>(b) * aElems, aElems);
        }
        if (needB) {
            auto tmp = makeBlasArray(static_cast<int64_t>(bElems), p.bFill, seed + 1U);
            Traits::ConvertFromF32(tmp, hB.data() + static_cast<size_t>(b) * bElems, bElems);
        }
        auto tmpC = makeBlasArray(static_cast<int64_t>(cElems), p.cFill, seed + 2U);
        Elem* cDst = hC.data() + static_cast<size_t>(b) * cElems;
        Traits::ConvertFromF32(tmpC, cDst, cElems);
        FillPaddingSentinel(cDst, p.m, p.n, p.ldc, sentinel);
        std::copy_n(cDst, cElems, hGold.data() + static_cast<size_t>(b) * cElems);
    }
}

template <typename Traits>
inline void InvokeBatchGolden(
    const typename Traits::Param& p, aclblasHandle_t testHandle, const typename Traits::Elem* alphaPtr,
    const typename Traits::Elem* betaPtr, bool needA, bool needB, size_t aElems, size_t bElems, size_t cElems,
    const std::vector<typename Traits::Elem>& hA, const std::vector<typename Traits::Elem>& hB,
    std::vector<typename Traits::Elem>& hGold)
{
    using Elem = typename Traits::Elem;
    std::vector<const Elem*> goldA(needA ? static_cast<size_t>(p.batchCount) : 0, nullptr);
    std::vector<const Elem*> goldB(needB ? static_cast<size_t>(p.batchCount) : 0, nullptr);
    std::vector<Elem*> goldC(static_cast<size_t>(p.batchCount), nullptr);
    for (int b = 0; b < p.batchCount; ++b) {
        if (needA) {
            goldA[static_cast<size_t>(b)] = hA.data() + static_cast<size_t>(b) * aElems;
        }
        if (needB) {
            goldB[static_cast<size_t>(b)] = hB.data() + static_cast<size_t>(b) * bElems;
        }
        goldC[static_cast<size_t>(b)] = hGold.data() + static_cast<size_t>(b) * cElems;
    }
    ASSERT_EQ(
        Traits::InvokeGolden(
            testHandle, p.transA, p.transB, p.m, p.n, p.k, alphaPtr, needA ? goldA.data() : nullptr, p.lda,
            needB ? goldB.data() : nullptr, p.ldb, betaPtr, goldC.data(), p.ldc, p.batchCount),
        ACLBLAS_STATUS_SUCCESS)
        << p.caseName;
}

template <typename Traits>
inline void RunAccuracyCase(
    const typename Traits::Param& p, aclblasHandle_t testHandle, aclrtStream stream,
    const typename Traits::Elem* alphaPtr, const typename Traits::Elem* betaPtr, float alphaF, size_t aElems,
    size_t bElems, size_t cElems)
{
    using Elem = typename Traits::Elem;
    const bool needA = !p.aarrayNull && p.k > 0 && alphaF != 0.0f;
    const bool needB = !p.barrayNull && p.k > 0 && alphaF != 0.0f;
    std::vector<Elem> hA;
    std::vector<Elem> hB;
    std::vector<Elem> hC;
    std::vector<Elem> hGold;
    PrepareHostInputs<Traits>(p, needA, needB, aElems, bElems, cElems, hA, hB, hC, hGold);

    PooledDeviceBuffers buf;
    if (needA) {
        AllocAndUploadBatchPool(buf.aPool, buf.aPtrArr, hA.data(), aElems * sizeof(Elem), p.batchCount, false);
    }
    if (needB) {
        AllocAndUploadBatchPool(buf.bPool, buf.bPtrArr, hB.data(), bElems * sizeof(Elem), p.batchCount, false);
    }
    AllocAndUploadBatchPool(buf.cPool, buf.cPtrArr, hC.data(), cElems * sizeof(Elem), p.batchCount, false);

    const aclblasStatus_t ret = Traits::Invoke(
        testHandle, p.transA, p.transB, p.m, p.n, p.k, alphaPtr, reinterpret_cast<const Elem* const*>(buf.aPtrArr),
        p.lda, reinterpret_cast<const Elem* const*>(buf.bPtrArr), p.ldb, betaPtr,
        reinterpret_cast<Elem* const*>(buf.cPtrArr), p.ldc, p.batchCount);
    ASSERT_EQ(static_cast<int>(ret), static_cast<int>(ACLBLAS_STATUS_SUCCESS)) << p.caseName;
    ASSERT_EQ(aclrtSynchronizeStream(stream), ACL_SUCCESS) << p.caseName;
    const size_t totalCBytes = cElems * sizeof(Elem) * static_cast<size_t>(p.batchCount);
    ASSERT_EQ(aclrtMemcpy(hC.data(), totalCBytes, buf.cPool, totalCBytes, ACL_MEMCPY_DEVICE_TO_HOST), ACL_SUCCESS);
    buf.Free();

    CheckPaddingSentinel(hC.data(), p.m, p.n, p.ldc, p.batchCount, cElems, Traits::PadSentinel(), p.caseName);
    InvokeBatchGolden<Traits>(p, testHandle, alphaPtr, betaPtr, needA, needB, aElems, bElems, cElems, hA, hB, hGold);
    EXPECT_TRUE(VerifyMixedTolerance(
        hC.data(), hGold.data(), p.m, p.n, p.ldc, p.batchCount, Traits::VerifyCfg(), Traits::ToFloat, Traits::Ulp,
        p.caseName));
}

template <typename Traits>
inline void RunGemmBatchedCsvCase(const typename Traits::Param& p, aclblasHandle_t handle, aclrtStream stream)
{
    using Elem = typename Traits::Elem;
    aclblasHandle_t testHandle = handle;
    if (p.description.find("handle_null") != std::string::npos || p.expectResult == ACLBLAS_STATUS_HANDLE_IS_NULLPTR) {
        testHandle = nullptr;
    }
    const Elem alphaVal = Traits::FromFloat(p.alpha);
    const Elem betaVal = Traits::FromFloat(p.beta);
    const Elem* alphaPtr = p.alphaNull ? nullptr : &alphaVal;
    const Elem* betaPtr = p.betaNull ? nullptr : &betaVal;
    const float alphaF = p.alphaNull ? 0.0f : Traits::ToFloat(alphaVal);

    if (p.expectResult != ACLBLAS_STATUS_SUCCESS) {
        RunNegativeCase<Traits>(p, testHandle, alphaPtr, betaPtr);
        return;
    }
    if (p.batchCount == 0 || p.m == 0 || p.n == 0) {
        const aclblasStatus_t ret = Traits::Invoke(
            testHandle, p.transA, p.transB, p.m, p.n, p.k, alphaPtr, nullptr, p.lda, nullptr, p.ldb, betaPtr, nullptr,
            p.ldc, p.batchCount);
        EXPECT_EQ(static_cast<int>(ret), static_cast<int>(ACLBLAS_STATUS_SUCCESS)) << p.caseName;
        return;
    }

    const size_t physColsA = static_cast<size_t>(std::max(1, Traits::PhysCols(p.m, p.k, p.transA)));
    const size_t physColsB = static_cast<size_t>(std::max(1, Traits::PhysCols(p.k, p.n, p.transB)));
    const size_t aElems = static_cast<size_t>(std::max(1, p.lda)) * physColsA;
    const size_t bElems = static_cast<size_t>(std::max(1, p.ldb)) * physColsB;
    const size_t cElems = static_cast<size_t>(std::max(1, p.ldc)) * static_cast<size_t>(std::max(1, p.n));

    if (p.caseName.rfind("TC_PF_", 0) == 0) {
        RunPerfCase<Traits>(p, testHandle, stream, alphaPtr, betaPtr, aElems, bElems, cElems);
        return;
    }
    RunAccuracyCase<Traits>(p, testHandle, stream, alphaPtr, betaPtr, alphaF, aElems, bElems, cElems);
}

} // namespace gemm_batched_arch22_test
