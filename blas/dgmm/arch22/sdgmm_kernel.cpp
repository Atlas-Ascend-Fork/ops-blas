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

extern "C" __global__ __aicore__ void sdgmm_arch22_kernel(GM_ADDR x, GM_ADDR A, GM_ADDR C, const SdgmmTilingData tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    AscendC::TPipe pipe;
    aclblas_sdgmm::SdgmmKernelCommon<SdgmmTilingData, SDGMM_ARCH22_MODE_LEFT, SDGMM_ARCH22_WIN_MAX_ELEMS> op;
    op.Init(x, A, C, tiling, &pipe);
    op.Process();
}

aclError sdgmm_kernel_do(
    const uint8_t* x, const uint8_t* A, uint8_t* C, const SdgmmTilingData& tiling, uint32_t numBlocks, void* stream)
{
    (void)aclrtGetLastError(ACL_RT_THREAD_LEVEL);
    sdgmm_arch22_kernel<<<numBlocks, nullptr, stream>>>(const_cast<uint8_t*>(x), const_cast<uint8_t*>(A), C, tiling);
    return aclrtGetLastError(ACL_RT_THREAD_LEVEL);
}
