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

#include <cstdint>

#include "acl/acl.h"
#include "isamin_tiling_data.h"

// Launches the aclblasIsamin kernel pipeline. The thread-level launch status is
// returned so a failed launch is not reported as success (issue #2000).
aclError isamin_kernel_do(
    uint8_t* x, uint8_t* result, uint8_t* workSpace, const IsaminTilingData& tiling, uint32_t numBlocks, void* stream);
