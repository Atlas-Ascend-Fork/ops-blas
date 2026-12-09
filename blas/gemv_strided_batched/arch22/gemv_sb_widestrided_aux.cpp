/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <type_traits>
#include "kernel_operator.h"
#include "gemv_strided_batched_kernel.h"

using namespace AscendC;
namespace {
__aicore__ inline void PackFour(GM_ADDR x, GM_ADDR packed, const GemvStridedBatchedTilingData& t)
{
    constexpr uint32_t k = 1024;
    constexpr uint32_t span = 3070;
    constexpr uint32_t group = 4;
    TPipe pipe;
    TBuf<TPosition::VECCALC> rawBuf;
    TBuf<TPosition::VECCALC> outBuf;
    TBuf<TPosition::VECCALC> mapBuf;
    pipe.InitBuffer(rawBuf, group * 3072 * 2);
    pipe.InitBuffer(outBuf, group * k * 2);
    pipe.InitBuffer(mapBuf, group * k * 4);
    auto raw = rawBuf.Get<half>();
    auto out = outBuf.Get<half>();
    auto map = mapBuf.Get<int32_t>();
    ArithProgression(map, 0, 6, group * k);
    PipeBarrier<PIPE_V>();
    GlobalTensor<half> src;
    GlobalTensor<half> dst;
    src.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(x));
    dst.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(packed));
    const uint32_t start = uint64_t(t.batchCount) * GetBlockIdx() / GetBlockNum();
    const uint32_t end = uint64_t(t.batchCount) * (GetBlockIdx() + 1) / GetBlockNum();
    for (uint32_t b = start; b < end; b += group) {
        const uint32_t l = end - b < group ? end - b : group;
        DataCopyExtParams ic{static_cast<uint16_t>(l), span * 2, static_cast<uint32_t>((t.stridex - span) * 2), 0, 0};
        DataCopyPadExtParams<half> pad{false, 0, 0, half(0)};
        DataCopyPad(raw, src[uint64_t(b) * t.stridex], ic, pad);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        Gather(out, raw, map.template ReinterpretCast<uint32_t>(), 0, l * k);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopy(dst[uint64_t(b) * k], out, l * k);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
    }
}
template <typename O>
static __aicore__ inline void ExpandPackedOutput(
    LocalTensor<float>& fp, LocalTensor<O>& native,
    LocalTensor<std::conditional_t<sizeof(O) == 2, half, float>>& update, LocalTensor<int32_t>& q, uint32_t l)
{
    using Bits = std::conditional_t<sizeof(O) == 2, half, float>;
    constexpr uint32_t pitch = 512;
    constexpr uint32_t width = 1024;
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    auto compact = fp.template ReinterpretCast<Bits>();
    if constexpr (sizeof(O) == 2) {
        Cast(native, fp, RoundMode::CAST_RINT, l * pitch);
        PipeBarrier<PIPE_V>();
        compact = native.template ReinterpretCast<Bits>();
    }
    Gather(update, compact, q.template ReinterpretCast<uint32_t>(), 0, l * width);
    PipeBarrier<PIPE_V>();
}

template <typename O>
struct StoreFourViews {
    LocalTensor<float> fp;
    LocalTensor<O> native;
    LocalTensor<std::conditional_t<sizeof(O) == 2, half, float>> old;
    LocalTensor<std::conditional_t<sizeof(O) == 2, half, float>> update;
    LocalTensor<int32_t> q;
    LocalTensor<uint16_t> mask;
};

template <typename O>
static __aicore__ inline void WriteFourVectors(
    const GemvStridedBatchedTilingData& t, StoreFourViews<O>& views, GlobalTensor<float> sums, GlobalTensor<O>& yg)
{
    constexpr uint32_t pitch = 512;
    constexpr uint32_t span = 1021;
    constexpr uint32_t width = 1024;
    constexpr uint32_t group = 4;
    const uint32_t start = uint64_t(t.batchCount) * GetBlockIdx() / GetBlockNum();
    const uint32_t end = uint64_t(t.batchCount) * (GetBlockIdx() + 1) / GetBlockNum();
    for (uint32_t b = start; b < end; b += group) {
        const uint32_t l = end - b < group ? end - b : group;
        const uint64_t dst = uint64_t(b) * t.stridey;
        DataCopy(views.fp, sums[uint64_t(b) * pitch], l * pitch);
        DataCopyPadExtParams<O> pad{false, 0, 0, O(0)};
        DataCopyExtParams rc{
            static_cast<uint16_t>(l), static_cast<uint32_t>(span * sizeof(O)),
            static_cast<uint32_t>((t.stridey - span) * sizeof(O)), 0, 0};
        DataCopyExtParams wc{
            static_cast<uint16_t>(l), static_cast<uint32_t>(span * sizeof(O)), 0,
            static_cast<uint32_t>((t.stridey - span) * sizeof(O)), 0};
        DataCopyPad(views.old.template ReinterpretCast<O>(), yg[dst], rc, pad);
        ExpandPackedOutput<O>(views.fp, views.native, views.update, views.q, l);
        Select(
            views.old, views.mask.template ReinterpretCast<uint8_t>(), views.update, views.old,
            SELMODE::VSEL_TENSOR_TENSOR_MODE, l * width);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopyPad(yg[dst], views.old.template ReinterpretCast<O>(), wc);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
    }
}

template <typename O>
__aicore__ inline void StoreFour(GM_ADDR in, GM_ADDR y, const GemvStridedBatchedTilingData& t)
{
    constexpr uint32_t pitch = 512;
    constexpr uint32_t width = 1024;
    constexpr uint32_t group = 4;
    using Bits = std::conditional_t<sizeof(O) == 2, half, float>;
    TPipe pipe;
    TBuf<TPosition::VECCALC> inBuf;
    TBuf<TPosition::VECCALC> nativeBuf;
    TBuf<TPosition::VECCALC> oldBuf;
    TBuf<TPosition::VECCALC> upBuf;
    TBuf<TPosition::VECCALC> mapBuf;
    TBuf<TPosition::VECCALC> maskBuf;
    pipe.InitBuffer(inBuf, group * pitch * 4);
    pipe.InitBuffer(nativeBuf, group * pitch * sizeof(O));
    pipe.InitBuffer(oldBuf, group * width * sizeof(O));
    pipe.InitBuffer(upBuf, group * width * sizeof(O));
    pipe.InitBuffer(mapBuf, group * width * 4);
    pipe.InitBuffer(maskBuf, group * width / 8);
    StoreFourViews<O> views{
        inBuf.Get<float>(),
        nativeBuf.Get<O>(),
        oldBuf.Get<Bits>(),
        upBuf.Get<Bits>(),
        mapBuf.Get<int32_t>(),
        maskBuf.Get<uint16_t>()};
    CreateVecIndex(views.q, 0, group * width);
    PipeBarrier<PIPE_V>();
    ShiftRight(views.q, views.q, 1, group * width);
    PipeBarrier<PIPE_V>();
    Muls(views.q, views.q, int32_t(sizeof(O)), group * width);
    Duplicate(views.mask, uint16_t(0x5555), group * width / 16);
    PipeBarrier<PIPE_V>();
    GlobalTensor<float> sums;
    GlobalTensor<O> yg;
    sums.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(in));
    yg.SetGlobalBuffer(reinterpret_cast<__gm__ O*>(y));
    WriteFourVectors<O>(t, views, sums, yg);
}
} // namespace

namespace {
__aicore__ inline void ReversePack(GM_ADDR vx, GM_ADDR dest, const GemvStridedBatchedTilingData& t)
{
    TPipe pipe;
    const unsigned b = GetBlockIdx();
    GlobalTensor<half> x;
    GlobalTensor<half> y;
    x.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(vx));
    y.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(dest));
    LocalTensor<half> raw(TPosition::VECCALC, 0, 2048);
    LocalTensor<half> packed(TPosition::VECCALC, 4096, 1024);
    LocalTensor<int32_t> ix(TPosition::VECCALC, 6144, 1024);
    DataCopyPad(
        raw, x[uint64_t(b) * t.stridex], DataCopyExtParams{1, 4090, 0, 0, 0},
        DataCopyPadExtParams<half>{false, 0, 0, half(0)});
    ArithProgression(ix, 4088, -4, 1023);
    Duplicate(packed, half(0), 1024);
    PipeBarrier<PIPE_V>();
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    Gather(packed, raw, ix.ReinterpretCast<uint32_t>(), 0, 1023);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    DataCopy(y[b * 1024], packed, 1024);
}
__aicore__ inline void ReverseStore(GM_ADDR input, GM_ADDR dest, const GemvStridedBatchedTilingData& t)
{
    TPipe pipe;
    const unsigned b = GetBlockIdx();
    GlobalTensor<float> x;
    GlobalTensor<half> y;
    x.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(input));
    y.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(dest));
    LocalTensor<float> fp(TPosition::VECCALC, 0, 1024);
    LocalTensor<half> native(TPosition::VECCALC, 4096, 1024);
    LocalTensor<half> old(TPosition::VECCALC, 6144, 3072);
    LocalTensor<half> upd(TPosition::VECCALC, 12288, 3072);
    LocalTensor<int32_t> map(TPosition::VECCALC, 18432, 3072);
    LocalTensor<uint16_t> masks(TPosition::VECCALC, 30720, 192);
    DataCopy(fp, x[b * 1024], 1024);
    DataCopyPad(
        old, y[uint64_t(b) * t.stridey], DataCopyExtParams{1, 6140, 0, 0, 0},
        DataCopyPadExtParams<half>{false, 0, 0, half(0)});
    LocalTensor<int32_t> positions(TPosition::VECCALC, 31104, 3072);
    LocalTensor<int32_t> mod(TPosition::VECCALC, 43392, 3072);
    ArithProgression(positions, 0, 1, 3072);
    ArithProgression(map, 0, 21846, 3072);
    PipeBarrier<PIPE_V>();
    ShiftRight(map, map, 16, 3072);
    PipeBarrier<PIPE_V>();
    Muls(mod, map, 3, 3072);
    PipeBarrier<PIPE_V>();
    Sub(mod, positions, mod, 3072);
    PipeBarrier<PIPE_V>();
    Cast(positions.ReinterpretCast<float>(), mod, RoundMode::CAST_NONE, 3072);
    PipeBarrier<PIPE_V>();
    CompareScalar(masks.ReinterpretCast<uint8_t>(), positions.ReinterpretCast<float>(), 0.f, CMPMODE::EQ, 3072);
    Muls(map, map, -2, 3072);
    PipeBarrier<PIPE_V>();
    Adds(map, map, 2046, 3072);
    PipeBarrier<PIPE_V>();
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    Cast(native.ReinterpretCast<bfloat16_t>(), fp, RoundMode::CAST_RINT, 1024);
    PipeBarrier<PIPE_V>();
    Gather(upd, native, map.ReinterpretCast<uint32_t>(), 0, 3070);
    PipeBarrier<PIPE_V>();
    Select(old, masks.ReinterpretCast<uint8_t>(), upd, old, SELMODE::VSEL_TENSOR_TENSOR_MODE, 3070);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    DataCopyPad(y[uint64_t(b) * t.stridey], old, DataCopyExtParams{1, 6140, 0, 0, 0});
}
} // namespace
extern "C" __global__ __aicore__ void gemv_sb_widepack(GM_ADDR x, GM_ADDR packed, GemvStridedBatchedTilingData t)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if (t.incx == -2) {
        ReversePack(x, packed, t);
        return;
    }
    PackFour(x, packed, t);
}
extern "C" __global__ __aicore__ void gemv_sb_widestore(GM_ADDR partial, GM_ADDR y, GemvStridedBatchedTilingData t)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if (t.incx == -2) {
        ReverseStore(partial, y, t);
        return;
    }
    if (t.dtype == 0)
        StoreFour<half>(partial, y, t);
    else if (t.dtype == 3)
        StoreFour<bfloat16_t>(partial, y, t);
    else
        StoreFour<float>(partial, y, t);
}
aclError gemv_strided_batched_widestrided_do(
    uint8_t* a, uint8_t* x, uint8_t* y, uint8_t* work, const GemvStridedBatchedTilingData& t, uint32_t vecBlocks,
    uint32_t cubeBlocks, void* stream)
{
    auto* packed = work + t.packOffset;
    gemv_sb_widepack<<<vecBlocks, nullptr, stream>>>(x, packed, t);
    aclError status = aclrtGetLastError(ACL_RT_THREAD_LEVEL);
    if (status != ACL_SUCCESS)
        return status;
    status = gemv_strided_batched_widesquare_do(a, packed, work, t, cubeBlocks, stream);
    if (status != ACL_SUCCESS)
        return status;
    gemv_sb_widestore<<<vecBlocks, nullptr, stream>>>(work, y, t);
    return aclrtGetLastError(ACL_RT_THREAD_LEVEL);
}
