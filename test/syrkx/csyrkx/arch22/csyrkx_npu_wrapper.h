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

#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>

#include "acl/acl.h"
#include "cann_ops_blas.h"
#include "csyrkx_param.h"

namespace csyrkx_arch22_test {

inline void CheckAcl(aclError status, const char* operation)
{
    if (status != ACL_SUCCESS) {
        throw std::runtime_error(std::string(operation) + " failed: " + std::to_string(status));
    }
}

struct DeviceBuffer {
    DeviceBuffer() = default;
    explicit DeviceBuffer(const std::vector<aclblasComplex>& host) { Upload(host); }
    ~DeviceBuffer()
    {
        if (data_ != nullptr) {
            aclrtFree(data_);
        }
    }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    aclblasComplex* Data() const { return static_cast<aclblasComplex*>(data_); }
    size_t Size() const { return bytes_ / sizeof(aclblasComplex); }

    void Allocate(size_t bytes)
    {
        if (data_ != nullptr || bytes == 0U) {
            throw std::runtime_error("invalid DeviceBuffer allocation");
        }
        CheckAcl(aclrtMalloc(&data_, bytes, ACL_MEM_MALLOC_HUGE_FIRST), "aclrtMalloc");
        bytes_ = bytes;
    }

    void Upload(const std::vector<aclblasComplex>& host)
    {
        if (host.empty()) {
            return;
        }
        const size_t bytes = host.size() * sizeof(aclblasComplex);
        if (data_ == nullptr) {
            Allocate(bytes);
        }
        if (bytes != bytes_) {
            throw std::runtime_error("upload size mismatch");
        }
        CheckAcl(aclrtMemcpy(data_, bytes_, host.data(), bytes_, ACL_MEMCPY_HOST_TO_DEVICE), "H2D");
    }

    std::vector<aclblasComplex> Read(size_t start, size_t count) const
    {
        if (start > Size() || count > Size() - start) {
            throw std::runtime_error("read out of range");
        }
        std::vector<aclblasComplex> result(count);
        if (count > 0U) {
            CheckAcl(
                aclrtMemcpy(
                    result.data(), count * sizeof(aclblasComplex), Data() + start, count * sizeof(aclblasComplex),
                    ACL_MEMCPY_DEVICE_TO_HOST),
                "D2H");
        }
        return result;
    }

    void* data_ = nullptr;
    size_t bytes_ = 0U;
};

struct EventPair {
    aclrtEvent begin = nullptr;
    aclrtEvent end = nullptr;
    ~EventPair()
    {
        if (begin != nullptr) {
            aclrtDestroyEvent(begin);
        }
        if (end != nullptr) {
            aclrtDestroyEvent(end);
        }
    }
    void Init()
    {
        CheckAcl(aclrtCreateEvent(&begin), "aclrtCreateEvent(begin)");
        CheckAcl(aclrtCreateEvent(&end), "aclrtCreateEvent(end)");
    }
};

inline aclblasStatus_t InvokeCsyrkxNpu(
    aclblasHandle_t handle, const csyrkx_test::Param& p, const DeviceBuffer& dA, const DeviceBuffer& dB,
    const DeviceBuffer& dC)
{
    return aclblasCsyrkx(
        handle, p.uplo, p.trans, p.n, p.k, p.alphaNull ? nullptr : &p.alpha, p.aNull ? nullptr : dA.Data(), p.lda,
        p.bNull ? nullptr : dB.Data(), p.ldb, p.betaNull ? nullptr : &p.beta, p.cNull ? nullptr : dC.Data(), p.ldc);
}

} // namespace csyrkx_arch22_test
