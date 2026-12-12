/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CTPTTR_KERNEL_IMPL_H
#define CTPTTR_KERNEL_IMPL_H

#include <cstddef>
#include <cstdint>
#include "acl/acl.h"
#include "kernel_operator.h"
#include "ctpttr_kernel.h"
#include "ctpttr_pipeline.h"

using namespace AscendC;

namespace ctpttr_arch22 {
// Small matrices and devices without room for the panel pipeline use
// round-robin column copies with the same exact transfer bounds.
template <uint32_t Banks>
__aicore__ inline void CopyColumns(TPipe& pipe, GM_ADDR source, GM_ADDR destination, const CtpttrTilingData& t)
{
    using namespace ctpttr_pipeline;
    GlobalTensor<uint32_t> input, output;
    input.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(source));
    output.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(destination));
    TBuf<TPosition::VECIN> buffer;
    pipe.InitBuffer(buffer, Banks * t.bankWords * WORD_BYTES);
    auto ub = buffer.Get<uint32_t>();
    const DataCopyPadExtParams<uint32_t> padding{false, 0U, 0U, 0U};
    const bool upper = t.upper != 0U;
    for (uint32_t i = 0; i < Banks; ++i) {
        SetFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(i));
    }

    uint32_t slot = 0U;
    const uint32_t stride = GetBlockNum();
    for (uint64_t col = GetBlockIdx(); col < t.n; col += stride) {
        const uint64_t src = upper ? PackedStart<true>(col, t.n) : PackedStart<false>(col, t.n);
        const uint64_t dst = upper ? OutputStart<true>(col, t.lda) : OutputStart<false>(col, t.lda);
        const uint32_t words = upper ? ColumnWords<true>(col, t.n) : ColumnWords<false>(col, t.n);
        for (uint32_t done = 0; done < words;) {
            const uint32_t left = words - done;
            const uint32_t count = left < t.bankWords ? left : t.bankWords;
            const auto event = static_cast<event_t>(slot);
            auto stage = ub[slot * t.bankWords];
            const auto copy = CopyParams(count);
            WaitFlag<HardEvent::MTE3_MTE2>(event);
            DataCopyPad(stage, input[src + done], copy, padding);
            SetFlag<HardEvent::MTE2_MTE3>(event);
            WaitFlag<HardEvent::MTE2_MTE3>(event);
            DataCopyPad(output[dst + done], stage, copy);
            SetFlag<HardEvent::MTE3_MTE2>(event);
            slot = (slot + 1U) % Banks;
            done += count;
        }
    }
    for (uint32_t i = 0; i < Banks; ++i) {
        WaitFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(i));
    }
}

__aicore__ inline void Dispatch(TPipe& pipe, GM_ADDR source, GM_ADDR destination, const CtpttrTilingData& tiling)
{
    if (tiling.pipelineWords != 0U) {
        if (tiling.upper) {
            ctpttr_pipeline::Run<true>(pipe, source, destination, tiling);
        } else {
            ctpttr_pipeline::Run<false>(pipe, source, destination, tiling);
        }
    } else if (tiling.bankCount == ctpttr_tiling::COLUMN_BANKS) {
        CopyColumns<ctpttr_tiling::COLUMN_BANKS>(pipe, source, destination, tiling);
    } else {
        CopyColumns<ctpttr_tiling::PING_PONG_BANKS>(pipe, source, destination, tiling);
    }
}
} // namespace ctpttr_arch22

extern "C" __global__ __aicore__ void ctpttr_aiv_kernel(GM_ADDR source, GM_ADDR destination, CtpttrTilingData tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    ctpttr_arch22::Dispatch(pipe, source, destination, tiling);
}

// issue #1181: launch through aclrtGetFuncBySymbol + aclrtLaunchKernelWithHostArgs
// so the runtime status of the launch is returned to the caller: the <<<>>>
// statement form discards it (same pattern as stbmv/chbmv direct-return).
aclError ctpttr_kernel_do(const uint8_t* source, uint8_t* destination, const CtpttrTilingData& tiling, void* stream)
{
    aclrtFuncHandle function = nullptr;
    const aclError lookup = aclrtGetFuncBySymbol(reinterpret_cast<const void*>(ctpttr_aiv_kernel), &function);
    if (lookup != ACL_SUCCESS) {
        return lookup;
    }
    struct Arguments {
        uint8_t* source;
        uint8_t* destination;
        CtpttrTilingData tiling;
    } args{const_cast<uint8_t*>(source), destination, tiling};
    static_assert(offsetof(Arguments, tiling) == 2U * sizeof(uint8_t*), "kernel ABI mismatch");
    return aclrtLaunchKernelWithHostArgs(
        function, tiling.useCoreNum, stream, nullptr, &args, sizeof(args), nullptr, 0U);
}

#endif // CTPTTR_KERNEL_IMPL_H
