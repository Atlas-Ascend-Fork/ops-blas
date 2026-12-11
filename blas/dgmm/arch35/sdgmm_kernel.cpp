/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "acl/acl.h"
#include "sdgmm_kernel.h"
#include "../sdgmm_kernel_common.h"

namespace {
// Keep 8192-float window on arch35 (tileM is derived from UB_SIZE) so |incx| <= 1170 uses Vector Gather.
constexpr uint32_t SDGMM_ARCH35_WIN_MAX_ELEMS = 8192U;
} // namespace

extern "C" __global__ __aicore__ void sdgmm_aiv_kernel(
    const GM_ADDR x, const GM_ADDR A, const GM_ADDR C, const SdgmmTilingData tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    AscendC::TPipe pipe;
    aclblas_sdgmm::SdgmmKernelCommon<SdgmmTilingData, SDGMM_MODE_LEFT, SDGMM_ARCH35_WIN_MAX_ELEMS> op;
    op.Init(const_cast<GM_ADDR>(x), const_cast<GM_ADDR>(A), const_cast<GM_ADDR>(C), tiling, &pipe);
    op.Process();
}

// Kernel launcher: asynchronously launches the kernel.
// tiling.mode is the normalized value (SDGMM_MODE_LEFT / SDGMM_MODE_RIGHT).
// Explicit uint8_t* signature (see sdgmm_kernel.h): the GM_ADDR macro is
// redefined by the toolchain in kernel TUs, which split the host/kernel
// mangling of this symbol and broke the 950 test link.
aclError sdgmm_kernel_do(
    const uint8_t* x, const uint8_t* A, uint8_t* C, const SdgmmTilingData& tiling, uint32_t numBlocks, void* stream)
{
    // Drain any stale thread-level error so the post-launch check only reports
    // this pipeline's own launch failures (issue #1181 precedent).
    (void)aclrtGetLastError(ACL_RT_THREAD_LEVEL);
    sdgmm_aiv_kernel<<<numBlocks, nullptr, stream>>>(x, A, C, tiling);
    return aclrtGetLastError(ACL_RT_THREAD_LEVEL);
}
