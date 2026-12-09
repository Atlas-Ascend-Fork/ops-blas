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

#include "gemv_sb_device.h"
#include "gemv_strided_batched_tiling_data.h"
#include <type_traits>

namespace gemv_sb::device {

template <class Kernel>
class GemvVectorDispatch {
protected:
    __aicore__ inline bool BindActiveBlock(GM_ADDR a, GM_ADDR x, GM_ADDR y,
        const GemvStridedBatchedTilingData& tiling, TPipe* pipe)
    {
        auto& kernel = static_cast<Kernel&>(*this);
        kernel.tiling_ = tiling;
        kernel.pipe_ = pipe;
        kernel.blockIdx_ = GetBlockIdx();
        kernel.active_ = (kernel.tiling_.usedCoreNum > 0U) && (kernel.blockIdx_ < kernel.tiling_.usedCoreNum) &&
                         (kernel.tiling_.batchCount > 0U);
        if (!kernel.active_) {
            return false;
        }
        kernel.aAddr_ = a;
        kernel.xAddr_ = x;
        kernel.yAddr_ = y;
        return true;
    }

    __aicore__ inline void DispatchVectorType()
    {
        auto& kernel = static_cast<Kernel&>(*this);
        if (!kernel.active_) {
            return;
        }
        if (kernel.tiling_.dtype == 0U) {
            kernel.template ProcessTyped<half, half>();
        } else if (kernel.tiling_.dtype == 2U) {
            kernel.template ProcessTyped<half, float>();
        } else if (kernel.tiling_.dtype == 3U) {
            kernel.template ProcessTyped<bfloat16_t, bfloat16_t>();
        } else if (kernel.tiling_.dtype == 4U) {
            kernel.template ProcessTyped<bfloat16_t, float>();
        } else {
            kernel.template ProcessTyped<float, float>();
        }
    }
};

} // namespace gemv_sb::device
