/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under
 * the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in
 * compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
 * EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR
 * A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the
 * License.
 */

#pragma once

#include <cstddef>

#include "acl/acl.h"
#include "cann_ops_blas.h"

inline void SsprFreeDeviceBuffers(void* deviceX, void* deviceAP)
{
    if (deviceX != nullptr) {
        (void)aclrtFree(deviceX);
    }
    if (deviceAP != nullptr) {
        (void)aclrtFree(deviceAP);
    }
}

inline aclblasStatus_t SsprSynchronizeAndCopy(aclblasStatus_t ret, float* ap, const void* deviceAP, size_t apBytes)
{
    const aclError syncRet = aclrtSynchronizeDevice();
    if (ret == ACLBLAS_STATUS_SUCCESS && syncRet != ACL_SUCCESS) {
        ret = ACLBLAS_STATUS_INTERNAL_ERROR;
    }
    if (ret == ACLBLAS_STATUS_SUCCESS && ap != nullptr) {
        const aclError copyRet = aclrtMemcpy(ap, apBytes, deviceAP, apBytes, ACL_MEMCPY_DEVICE_TO_HOST);
        if (copyRet != ACL_SUCCESS) {
            ret = ACLBLAS_STATUS_INTERNAL_ERROR;
        }
    }
    return ret;
}
