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

template <typename O, uint32_t stride, bool reverse>
static __aicore__ inline void MapSquareOutputIndices(
    LocalTensor<uint8_t>& mem, LocalTensor<int32_t>& coord, LocalTensor<int32_t>& source, LocalTensor<int32_t>& residue,
    LocalTensor<uint8_t>& flags)
{
    constexpr uint32_t count = 256;
    constexpr uint32_t width = count * stride;
    auto f32 = mem[43520].ReinterpretCast<float>();
    CreateVecIndex(coord, 0, width);
    PipeBarrier<PIPE_V>();
    if constexpr (stride == 8) {
        ShiftRight(source, coord, 3, width);
        Duplicate(flags.ReinterpretCast<uint16_t>(), uint16_t(0x0101), width / 16);
    } else {
        Muls(source, coord, int32_t(21846), width);
        PipeBarrier<PIPE_V>();
        ShiftRight(source, source, 16, width);
        PipeBarrier<PIPE_V>();
        Muls(residue, source, int32_t(3), width);
        PipeBarrier<PIPE_V>();
        Sub(residue, coord, residue, width);
        PipeBarrier<PIPE_V>();
        Cast(f32, residue, RoundMode::CAST_NONE, width);
        PipeBarrier<PIPE_V>();
        CompareScalar(flags, f32, 0.0f, CMPMODE::EQ, width);
    }
    PipeBarrier<PIPE_V>();
    if constexpr (reverse) {
        Muls(source, source, int32_t(-1), width);
        PipeBarrier<PIPE_V>();
        Adds(source, source, int32_t(count - 1), width);
        PipeBarrier<PIPE_V>();
    }
    Muls(source, source, int32_t(sizeof(O)), width);
}

template <typename O, uint32_t stride, bool reverse>
__aicore__ inline void StoreSquarePanel(GM_ADDR in, GM_ADDR y, const GemvStridedBatchedTilingData& t)
{
    using Bits = std::conditional_t<sizeof(O) == 2, half, float>;
    constexpr uint32_t count = 256;
    constexpr uint32_t width = count * stride;
    constexpr uint32_t span = width - stride + 1;
    TPipe pipe;
    TBuf<TPosition::VECCALC> storage;
    pipe.InitBuffer(storage, 80 * 1024);
    auto mem = storage.Get<uint8_t>();
    auto sums = mem.ReinterpretCast<float>();
    auto native = mem[1024].ReinterpretCast<O>();
    auto old = mem[2048].ReinterpretCast<Bits>();
    auto update = mem[10240].ReinterpretCast<Bits>();
    auto coord = mem[18432].ReinterpretCast<int32_t>();
    auto source = mem[26624].ReinterpretCast<int32_t>();
    auto residue = mem[34816].ReinterpretCast<int32_t>();
    auto flags = mem[43008];
    MapSquareOutputIndices<O, stride, reverse>(mem, coord, source, residue, flags);
    GlobalTensor<float> w;
    GlobalTensor<O> yg;
    w.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(in));
    yg.SetGlobalBuffer(reinterpret_cast<__gm__ O*>(y));
    DataCopyExtParams cp{1, span * sizeof(O), 0, 0, 0};
    DataCopyPadExtParams<O> pad{false, 0, 0, O(0)};
    const uint64_t tasks = uint64_t(t.batchCount) * (t.n / count);
    for (uint64_t j = GetBlockIdx(); j < tasks; j += GetBlockNum()) {
        const uint32_t col = (j % (t.n / count)) * count;
        const uint64_t b = j / (t.n / count);
        const uint64_t addr = b * t.stridey + (reverse ? t.n - col - count : col) * stride;
        DataCopy(sums, w[b * t.tempPitch + col], count);
        DataCopyPad(old.template ReinterpretCast<O>(), yg[addr], cp, pad);
        gemv_sb::WaitPipe<HardEvent::MTE2_V>(pipe);
        auto compact = sums.template ReinterpretCast<Bits>();
        if constexpr (sizeof(O) == 2) {
            Cast(native, sums, RoundMode::CAST_RINT, count);
            PipeBarrier<PIPE_V>();
            compact = native.template ReinterpretCast<Bits>();
        }
        Gather(update, compact, source.template ReinterpretCast<uint32_t>(), 0, width);
        PipeBarrier<PIPE_V>();
        Select(old, flags, update, old, SELMODE::VSEL_TENSOR_TENSOR_MODE, width);
        gemv_sb::WaitPipe<HardEvent::V_MTE3>(pipe);
        DataCopyPad(yg[addr], old.template ReinterpretCast<O>(), cp);
        gemv_sb::WaitPipe<HardEvent::MTE3_MTE2>(pipe);
        gemv_sb::WaitPipe<HardEvent::V_MTE2>(pipe);
    }
}

} // namespace gemv_sb::device
