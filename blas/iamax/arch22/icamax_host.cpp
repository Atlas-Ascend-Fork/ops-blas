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
 * \file icamax_host.cpp
 * \brief Host side implementation of aclblasIcamax (arch22, Atlas A2/A3).
 */

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

#include "acl/acl.h"
#include "cann_ops_blas.h"
#include "common/helper/aclblas_handle_internal.h"
#include "common/helper/host_utils.h"
#include "common/helper/iamax_host_common.h"
#include "icamax_tiling_data.h"

aclError icamax_kernel_do(
    uint8_t* x, uint8_t* result, uint8_t* workspace, const IcamaxTilingData& tiling, uint32_t numBlocks, void* stream);

namespace {

// Shared checks live in common/helper/iamax_host_common.h; the strided-span guard stays
// arch-local because the arch22 kernel addressing contract differs from the SIMT kernels.
// Validation order is part of the contract: `result` is rejected before the quick return so a
// null output is reported for every n, and the quick return precedes the `x` check.
aclblasStatus_t ValidateIcamaxParams(
    aclblasHandle_t handle, int n, const aclblasComplex* x, int incx, const int* result, bool& quickReturn)
{
    const aclblasStatus_t status = IcamaxValidateCommon(handle, n, x, incx, result, quickReturn);
    if (status != ACLBLAS_STATUS_SUCCESS || quickReturn) {
        return status;
    }
    // issue #745: the kernel addresses complex elements with 32-bit offsets, so the last element
    // reached by the strided vector must stay inside the int32 element range.
    const int64_t lastElement = static_cast<int64_t>(n - 1) * static_cast<int64_t>(incx);
    if (lastElement < 0 || lastElement > static_cast<int64_t>(std::numeric_limits<int32_t>::max())) {
        OP_LOGE("aclblasIcamax", "strided span overflows int32 element range: n=%d incx=%d", n, incx);
        return ACLBLAS_STATUS_INVALID_VALUE;
    }
    return ACLBLAS_STATUS_SUCCESS;
}

// n == 0 or incx <= 0: write 0 through the bound stream, no kernel is launched.
aclblasStatus_t WriteIcamaxQuickReturn(aclblasHandle_t handle, int* result)
{
    const aclError ret = aclrtMemsetAsync(result, sizeof(int32_t), 0, sizeof(int32_t), handle->stream);
    if (ret != ACL_SUCCESS) {
        OP_LOGE("aclblasIcamax", "failed to write the quick-return result, ret=%d", static_cast<int>(ret));
        return ACLBLAS_STATUS_EXECUTION_FAILED;
    }
    return ACLBLAS_STATUS_SUCCESS;
}

// Split into 256 B groups (32 complex): base groups per core, one extra group to each leading
// core, and the sub-group tail on the last core.
IcamaxTilingData CalcIcamaxTiling(uint32_t n, uint32_t incx, uint32_t numBlocks)
{
    IcamaxTilingData tiling{};
    // aclblasIcamax quick-returns for incx < 1 before any launch path, so incx is always
    // positive here; keep the stride-divisor contract explicit and degrade to the zero tiling.
    if (incx == 0U) {
        return tiling;
    }
    tiling.n = n;
    tiling.incx = incx;

    const uint32_t groups = n / ICAMAX_GROUP_COMPLEX;
    const uint32_t tail = n % ICAMAX_GROUP_COMPLEX;
    const uint32_t usefulCores = groups + (tail > 0U ? 1U : 0U);
    uint32_t usedCoreNum = std::min(numBlocks, usefulCores);
    if (usedCoreNum == 0U) {
        usedCoreNum = 1U;
    }
    tiling.usedCoreNum = usedCoreNum;
    tiling.perCoreGroups = groups / usedCoreNum;
    tiling.remainderGroups = groups % usedCoreNum;
    tiling.tailCount = tail;
    // Summary slots are aligned to one 32 B block, then the gather offsets (strided path only).
    const uint32_t summaryFloats = usedCoreNum * ICAMAX_WORKSPACE_WORDS_PER_CORE;
    const uint32_t summaryAligned = (summaryFloats + 7U) / 8U * 8U;
    tiling.offsetStart = summaryAligned;
    tiling.strideChunk = 0U;
    if (incx > 1U) {
        // The span copy needs whole 32-complex groups to stay inside the input buffer; beyond
        // that stride the kernel keeps the scalar gather (huge strides are sparse anyway).
        const uint32_t spanLimit = std::min(ICAMAX_TILE_COMPLEX, ICAMAX_SPAN_FLOATS / incx + 1U);
        // Whole 32-complex groups keep every tile a multiple of one PairReduceSum repeat.
        const uint32_t chunk = spanLimit / ICAMAX_GROUP_COMPLEX * ICAMAX_GROUP_COMPLEX;
        tiling.strideChunk = chunk >= ICAMAX_GROUP_COMPLEX ? chunk : 0U;
    }
    return tiling;
}

// The kernel moves the per-core summaries in whole 32 B blocks and appends the gather offsets
// (strided path), so the requirement must cover the padded payload rather than the exact size.
size_t IcamaxRequiredWorkspace(const IcamaxTilingData& tiling)
{
    constexpr size_t WORKSPACE_ALIGN_BYTES = 32U;
    const size_t rawWorkspace = static_cast<size_t>(tiling.offsetStart + 2U * tiling.strideChunk) * sizeof(float);
    return (rawWorkspace + WORKSPACE_ALIGN_BYTES - 1U) / WORKSPACE_ALIGN_BYTES * WORKSPACE_ALIGN_BYTES;
}

aclblasStatus_t LaunchIcamax(
    aclblasHandle_t handle, const aclblasComplex* x, int* result, const IcamaxTilingData& tiling)
{
    // Fallback guard: aclblasIcamax already rejects an undersized workspace before any device
    // write; keep the check so the kernel never launches without enough room either way.
    const size_t requiredWorkspace = IcamaxRequiredWorkspace(tiling);
    const size_t workspaceSize = GetEffectiveWorkspaceSize(handle);
    if (workspaceSize < requiredWorkspace) {
        OP_LOGE(
            "aclblasIcamax", "workspace too small: need %zu bytes, got %zu bytes", requiredWorkspace, workspaceSize);
        return ACLBLAS_STATUS_EXECUTION_FAILED;
    }

    // issue #2002: 发射状态不可丢弃，失败须显式上报，避免静默假成功
    const aclError launchErr = icamax_kernel_do(
        reinterpret_cast<uint8_t*>(const_cast<aclblasComplex*>(x)), reinterpret_cast<uint8_t*>(result),
        static_cast<uint8_t*>(GetEffectiveWorkspace(handle)), tiling, tiling.usedCoreNum,
        reinterpret_cast<void*>(handle->stream));
    CHECK_RET(launchErr == ACL_SUCCESS,
              OP_LOGE("aclblasIcamax", "icamax_kernel_do launch failed: %d", static_cast<int>(launchErr));
              return ACLBLAS_STATUS_EXECUTION_FAILED);
    return ACLBLAS_STATUS_SUCCESS;
}

} // namespace

aclblasStatus_t aclblasIcamax(aclblasHandle_t handle, int n, const aclblasComplex* x, int incx, int* result)
{
    aclblasStatus_t status = ACLBLAS_STATUS_SUCCESS;
    if (!IcamaxEntryProceed(handle, n, x, incx, result, ValidateIcamaxParams, WriteIcamaxQuickReturn, &status)) {
        return status;
    }

    const uint32_t aivCoreNum = GetAivCoreCount();
    if (aivCoreNum == 0U) {
        OP_LOGE("aclblasIcamax", "GetAivCoreCount failed");
        return ACLBLAS_STATUS_INTERNAL_ERROR;
    }
    // Every reported AIV core takes part; work beyond n is trimmed inside CalcIcamaxTiling.
    IcamaxTilingData tiling = CalcIcamaxTiling(static_cast<uint32_t>(n), static_cast<uint32_t>(incx), aivCoreNum);
    // issue #1831: the gather offset table lands at offsetStart inside the workspace, so the
    // upload below would run past the end of an undersized workspace before the launch-time
    // check fires. Reject the small workspace before ANY device write enters the stream.
    const size_t requiredWorkspace = IcamaxRequiredWorkspace(tiling);
    const size_t workspaceSize = GetEffectiveWorkspaceSize(handle);
    if (workspaceSize < requiredWorkspace) {
        OP_LOGE(
            "aclblasIcamax", "workspace too small: need %zu bytes, got %zu bytes", requiredWorkspace, workspaceSize);
        return ACLBLAS_STATUS_EXECUTION_FAILED;
    }
    if (tiling.strideChunk != 0U) {
        // Host-built gather offsets: complex i starts at float 2*i*incx inside the strided span.
        std::vector<uint32_t> offsets(2U * tiling.strideChunk);
        // Gather takes byte offsets (see FillInterleaveMetadata in blas/herk/arch22).
        for (uint32_t i = 0U; i < tiling.strideChunk; ++i) {
            const uint32_t base = 2U * i * static_cast<uint32_t>(incx) * sizeof(float);
            offsets[2U * i] = base;
            offsets[2U * i + 1U] = base + sizeof(float);
        }
        const size_t offsetBytes = offsets.size() * sizeof(uint32_t);
        const aclError ret = aclrtMemcpyAsync(
            static_cast<uint8_t*>(GetEffectiveWorkspace(handle)) +
                static_cast<size_t>(tiling.offsetStart) * sizeof(float),
            offsetBytes, offsets.data(), offsetBytes, ACL_MEMCPY_HOST_TO_DEVICE, handle->stream);
        if (ret != ACL_SUCCESS) {
            OP_LOGE("aclblasIcamax", "failed to upload the gather offsets, ret=%d", static_cast<int>(ret));
            return ACLBLAS_STATUS_EXECUTION_FAILED;
        }
    }
    return LaunchIcamax(handle, x, result, tiling);
}
