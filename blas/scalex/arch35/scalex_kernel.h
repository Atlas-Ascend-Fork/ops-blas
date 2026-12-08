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

#include "scalex_tiling_data.h"

// Returns the launch-stage status of this invocation (parameter validation and
// task submission errors only; kernel execution errors are asynchronous and
// surface at stream synchronization). Stale thread-local runtime errors are
// pre-cleared before the launch so the return value reflects only this launch.
aclError scalex_kernel_do(uint8_t* x, void* alpha, const ScalexTilingData& tiling, uint32_t numBlocks, void* stream);
