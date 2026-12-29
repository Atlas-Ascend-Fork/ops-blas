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
 * \file ctrttp_npu_wrapper.h
 * \brief Device-buffer wrapper and bit-exact verification for aclblasCtrttp arch22 tests.
 */

#pragma once

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include "acl/acl.h"
#include "cann_ops_blas.h"
#include "ctrttp_golden.h"
#include "npu_event_timer.h"

namespace ctrttp_test {

struct CtrttpCaseOutcome {
    aclblasStatus_t status = ACLBLAS_STATUS_INTERNAL_ERROR;
    bool aUnchanged = true;
    bool tailIntact = true;
    bool apExact = true;
    std::string detail;

    bool Ok() const { return status == ACLBLAS_STATUS_SUCCESS && aUnchanged && tailIntact && apExact; }
};

inline std::string WordHex(uint32_t value)
{
    static const char kHexDigits[] = "0123456789ABCDEF";
    std::string text("0x00000000");
    for (size_t i = 0U; i < 8U; ++i) {
        text[2U + i] = kHexDigits[(value >> (28U - 4U * i)) & 0xFU];
    }
    return text;
}

// A is read-only: compare the whole physical region (other triangle plus lda
// padding rows) chunk by chunk so a large order does not need a second full-size
// host copy.
inline bool VerifyDeviceAUnchanged(void* dA, const std::vector<uint32_t>& aWords, std::string& detail)
{
    constexpr size_t kChunkBytes = 32U * 1024U * 1024U;
    const size_t totalBytes = aWords.size() * sizeof(uint32_t);
    std::vector<uint32_t> stage(kChunkBytes / sizeof(uint32_t));
    for (size_t offset = 0; offset < totalBytes; offset += kChunkBytes) {
        const size_t bytes = std::min(kChunkBytes, totalBytes - offset);
        if (aclrtMemcpy(stage.data(), bytes, static_cast<uint8_t*>(dA) + offset, bytes, ACL_MEMCPY_DEVICE_TO_HOST) !=
            ACL_SUCCESS) {
            detail = "device-to-host copy of A failed";
            return false;
        }
        const uint32_t* hostWords = aWords.data() + offset / sizeof(uint32_t);
        if (std::memcmp(stage.data(), hostWords, bytes) == 0) {
            continue;
        }
        for (size_t w = 0U; w < bytes / sizeof(uint32_t); ++w) {
            const uint32_t expected = hostWords[w];
            if (stage[w] != expected) {
                detail = "A modified at word " + std::to_string(offset / sizeof(uint32_t) + w) + ": expected " +
                         WordHex(expected) + " got " + WordHex(stage[w]);
                return false;
            }
        }
        detail = "A modified (mismatch not localized)";
        return false;
    }
    return true;
}

inline aclError AllocateCaseBuffers(
    const std::vector<uint32_t>& aWords, const std::vector<uint32_t>& apWords, void** dA, void** dAP)
{
    *dA = nullptr;
    *dAP = nullptr;
    const size_t aBytes = aWords.size() * sizeof(uint32_t);
    const size_t apBytes = apWords.size() * sizeof(uint32_t);
    aclError err = aclrtMalloc(dA, aBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    if (err == ACL_SUCCESS) {
        err = aclrtMalloc(dAP, apBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    }
    if (err == ACL_SUCCESS) {
        err = aclrtMemcpy(*dA, aBytes, aWords.data(), aBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    }
    if (err == ACL_SUCCESS) {
        err = aclrtMemcpy(*dAP, apBytes, apWords.data(), apBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    }
    if (err != ACL_SUCCESS) {
        if (*dAP != nullptr) {
            aclrtFree(*dAP);
            *dAP = nullptr;
        }
        if (*dA != nullptr) {
            aclrtFree(*dA);
            *dA = nullptr;
        }
    }
    return err;
}

// Runs one valid case end-to-end: copies A and the sentinel-prefilled AP buffer to
// device, calls the API, waits for the stream, verifies that A is untouched, that
// the AP tail keeps its sentinel and that every packed element is bit-exact.
inline CtrttpCaseOutcome RunCtrttpCase(
    aclblasHandle_t handle, aclrtStream stream, aclblasFillMode_t uplo, int n, int lda,
    const std::vector<uint32_t>& aWords, std::vector<uint32_t>& apBuffer)
{
    CtrttpCaseOutcome outcome;
    const size_t apBytes = apBuffer.size() * sizeof(uint32_t);
    void* dA = nullptr;
    void* dAP = nullptr;
    const aclError err = AllocateCaseBuffers(aWords, apBuffer, &dA, &dAP);
    if (err != ACL_SUCCESS) {
        outcome.status = ACLBLAS_STATUS_ALLOC_FAILED;
        outcome.detail = "device allocation/copy failed";
        return outcome;
    }

    outcome.status =
        aclblasCtrttp(handle, uplo, n, static_cast<const aclblasComplex*>(dA), lda, static_cast<aclblasComplex*>(dAP));
    if (outcome.status == ACLBLAS_STATUS_SUCCESS) {
        if (aclrtSynchronizeStream(stream) != ACL_SUCCESS) {
            outcome.status = ACLBLAS_STATUS_EXECUTION_FAILED;
            outcome.detail = "stream synchronize failed";
        } else if (!VerifyDeviceAUnchanged(dA, aWords, outcome.detail)) {
            outcome.aUnchanged = false;
        } else if (aclrtMemcpy(apBuffer.data(), apBytes, dAP, apBytes, ACL_MEMCPY_DEVICE_TO_HOST) != ACL_SUCCESS) {
            outcome.status = ACLBLAS_STATUS_INTERNAL_ERROR;
            outcome.detail = "device-to-host copy of AP failed";
        }
    }
    aclrtFree(dAP);
    aclrtFree(dA);
    if (outcome.status != ACLBLAS_STATUS_SUCCESS || !outcome.aUnchanged) {
        return outcome;
    }

    if (!VerifyCtrttpApTail(n, apBuffer, outcome.detail)) {
        outcome.tailIntact = false;
        return outcome;
    }
    if (!VerifyCtrttpAp(uplo, n, lda, aWords, apBuffer, outcome.detail)) {
        outcome.apExact = false;
    }
    return outcome;
}

// Measures the kernel time of repeated calls: 5 warmup launches followed by 10
// timed launches, all on device-resident buffers so no H2D/D2H enters the timed
// interval.
inline bool MeasureCtrttpUs(
    aclblasHandle_t handle, aclrtStream stream, aclblasFillMode_t uplo, int n, int lda,
    const std::vector<uint32_t>& aWords, double& avgUs, std::string& error)
{
    if (n <= 0) {
        return false;
    }
    const size_t apBytes = PackedCount(n) * kWordsPerComplex * sizeof(uint32_t);
    const size_t aBytes = aWords.size() * sizeof(uint32_t);
    void* dA = nullptr;
    void* dAP = nullptr;
    if (aclrtMalloc(&dA, aBytes, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS ||
        aclrtMalloc(&dAP, apBytes, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS ||
        aclrtMemcpy(dA, aBytes, aWords.data(), aBytes, ACL_MEMCPY_HOST_TO_DEVICE) != ACL_SUCCESS) {
        error = "device allocation failed";
        if (dAP != nullptr) {
            aclrtFree(dAP);
        }
        if (dA != nullptr) {
            aclrtFree(dA);
        }
        return false;
    }

    std::vector<double> samples;
    const int rc = blas_test::MeasureNpuEvent(
        stream, 5, 10, []() { return true; },
        [&]() {
            const aclblasComplex* aPtr = static_cast<const aclblasComplex*>(dA);
            aclblasComplex* apPtr = static_cast<aclblasComplex*>(dAP);
            return aclblasCtrttp(handle, uplo, n, aPtr, lda, apPtr) == ACLBLAS_STATUS_SUCCESS;
        },
        samples);
    if (dAP != nullptr) {
        aclrtFree(dAP);
    }
    if (dA != nullptr) {
        aclrtFree(dA);
    }
    if (rc != 0 || samples.empty()) {
        error = "event timing failed with code " + std::to_string(rc);
        return false;
    }
    avgUs = blas_test::MeanUs(samples);
    return true;
}

} // namespace ctrttp_test
