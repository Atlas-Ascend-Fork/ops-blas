/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file gemv_strided_batched_long_kernel.cpp
 * \brief Long transpose vector kernels for arch22 GemvStridedBatched.
 */

#include <cstdint>
#include <type_traits>
#include "acl/acl.h"
#include "kernel_operator.h"
#include "gemv_sb_device.h"
#include "gemv_strided_batched_kernel.h"
#include "gemv_panel_io.h"
#include "gemv_strip_panel.h"

namespace gemv_sb::device {

namespace {

class GemvStridedBatchedLongKernel : protected GemvPanelIo<GemvStridedBatchedLongKernel>,
    protected GemvStripPanel<GemvStridedBatchedLongKernel> {
    friend class GemvPanelIo<GemvStridedBatchedLongKernel>;
    friend class GemvStripPanel<GemvStridedBatchedLongKernel>;

public:
    template <typename TIn>
    __aicore__ inline void InitLongTilesBuffers(
        const GemvStridedBatchedTilingData& t, TPipe* pipe, uint32_t pitch, bool square)
    {
        constexpr uint32_t bank = 8192;
        pipe->InitBuffer(bufAIn_, (square ? 3 * (bank + 32) : 2 * bank) * sizeof(TIn));
        if (square)
            pipe->InitBuffer(bufScalar_, 1024 * sizeof(int32_t));
        if constexpr (sizeof(TIn) == 2)
            pipe->InitBuffer(bufA32_, bank * sizeof(float));
        pipe->InitBuffer(bufDot_, 512 * sizeof(float));
        pipe->InitBuffer(bufX32_, 8192 * sizeof(float));
        pipe->InitBuffer(bufXIn_, pitch * sizeof(float));
        pipe->InitBuffer(bufRedWork_, pitch * sizeof(int32_t));
        pipe->InitBuffer(bufWork_, 256 * sizeof(float));
        pipe->InitBuffer(bufYIn_, 256 * sizeof(float));
        pipe->InitBuffer(bufAcc_, 256 * sizeof(float));
        if (t.incx != 1 || t.incy != 1)
            pipe->InitBuffer(bufWin_, GEMV_SB_ARCH22_WIN_MAX * sizeof(float));
    }

    template <typename TIn, typename TOut>
    __aicore__ inline void LongTiles(
        GM_ADDR a, GM_ADDR x, GM_ADDR y, const GemvStridedBatchedTilingData& t, TPipe* pipe, bool plain)
    {
        pipe_ = pipe;
        tiling_ = t;
        const uint32_t pitch = (t.m + 63) / 64 * 64;
        const bool square = sizeof(TIn) == 4 && t.m == 1023 && t.n == 1024;
        InitLongTilesBuffers<TIn>(t, pipe, pitch, square);
        const uint32_t yCount = t.n;
        const int64_t negOffX = t.incx < 0 ? (1 - int64_t(t.m)) * t.incx : 0;
        const int64_t negOffY = t.incy < 0 ? (1 - int64_t(t.n)) * t.incy : 0;
        GlobalTensor<TIn> aGm;
        GlobalTensor<TIn> xGm;
        GlobalTensor<TOut> yGm;
        aGm.SetGlobalBuffer(reinterpret_cast<__gm__ TIn*>(a));
        xGm.SetGlobalBuffer(reinterpret_cast<__gm__ TIn*>(x));
        yGm.SetGlobalBuffer(reinterpret_cast<__gm__ TOut*>(y));
        const uint32_t groups = (yCount + 7U) / 8U;
        const uint64_t total = uint64_t(groups) * tiling_.batchCount;
        uint64_t pos = total * GetBlockIdx() / GetBlockNum();
        const uint64_t end = total * (GetBlockIdx() + 1) / GetBlockNum();
        while (pos < end) {
            const uint64_t batch = pos / groups;
            const uint32_t group = pos % groups;
            const uint32_t count = (end - pos < groups - group) ? uint32_t(end - pos) : groups - group;
            firstOutput_ = group * 8U;
            endOutput_ = (group + count) * 8U < yCount ? (group + count) * 8U : yCount;
            if constexpr (sizeof(TIn) == 4) {
                if (square) {
                    SquareSkew(
                        aGm, xGm, yGm, batch * tiling_.strideA, batch * tiling_.stridex + negOffX,
                        batch * tiling_.stridey + negOffY);
                    pos += count;
                    continue;
                }
            }
            if (plain)
                StripLong<false>(
                    aGm, xGm, yGm, batch * tiling_.strideA, batch * tiling_.stridex + negOffX,
                    batch * tiling_.stridey + negOffY);
            else
                StripLong<true>(
                    aGm, xGm, yGm, batch * tiling_.strideA, batch * tiling_.stridex + negOffX,
                    batch * tiling_.stridey + negOffY);
            pos += count;
        }
    }

private:
    // Eight packed FP32 columns leave one missing lane in each padded column.
    // Three banks overlap loading the next group with reducing the current group.
    static constexpr uint32_t skewPitch = 1024;
    static constexpr uint32_t skewRows = skewPitch - 1;
    static constexpr uint32_t skewWidth = 8;
    static constexpr uint32_t skewSize = skewWidth * skewPitch;
    static constexpr uint32_t skewBank = skewSize + 32;
    static constexpr uint32_t skewSlots = 3;
    bool squareOrderReady_ = false;

    __aicore__ inline void GatherSkewWeights(GlobalTensor<float>& x, int64_t sx)
    {
        auto order = bufScalar_.Get<int32_t>();
        if (!squareOrderReady_) {
            ArithProgression(order, 0, 4, skewPitch);
            PipeBarrier<PIPE_V>();
            squareOrderReady_ = true;
        }
        auto xi = bufXIn_.Get<float>();
        LoadStridedVec(x, sx, tiling_.incx, 0, skewRows, xi);
        auto shifted = bufAIn_.Get<float>();
        CastToFloat(shifted, xi, skewRows);
        gemv_sb::WaitPipe<HardEvent::V_S>(*pipe_);
        for (uint32_t offset = 0; offset < skewWidth; ++offset) {
            shifted.SetValue(skewRows + offset, shifted.GetValue(offset));
        }
        gemv_sb::WaitPipe<HardEvent::S_V>(*pipe_);
        auto weight = bufX32_.Get<float>();
        for (uint32_t offset = 0; offset < skewWidth; ++offset) {
            Gather(weight[offset * skewPitch], shifted, order.template ReinterpretCast<uint32_t>(), offset * 4,
                skewPitch);
        }
        gemv_sb::WaitPipe<HardEvent::V_MTE2>(*pipe_);
    }

    __aicore__ inline void LoadSkewBank(GlobalTensor<float>& a, int64_t base, uint32_t col, uint32_t slot)
    {
        DataCopyExtParams copy{1, skewRows * skewWidth * uint32_t(sizeof(float)), 0, 0, 0};
        DataCopyPadExtParams<float> pad{true, 0, 8, 0.0f};
        DataCopyPad(bufAIn_.Get<float>()[slot * skewBank + 16], a[base + uint64_t(col) * skewRows], copy, pad);
        SetFlag<HardEvent::MTE2_V>(static_cast<event_t>(slot));
    }

    __aicore__ inline void ReduceSkewBank(uint32_t slot, uint32_t col, uint64_t* edgeMask, uint64_t* omitMask)
    {
        const event_t event = static_cast<event_t>(slot);
        WaitFlag<HardEvent::MTE2_V>(event);
        auto buf = bufAIn_.Get<float>();
        auto vec = buf[slot * skewBank + 16];
        auto front = buf[slot * skewBank + 8];
        auto dot = bufDot_.Get<float>();
        auto tail = dot[256];
        auto sum = bufWork_.Get<float>()[col];
        Mul(vec, vec, bufX32_.Get<float>(), skewSize);
        PipeBarrier<PIPE_V>();
        BlockReduceSum(tail, front, 1, edgeMask, 1, 128, 0);
        PipeBarrier<PIPE_V>();
        Duplicate(vec[skewPitch - 8], 0.f, omitMask, 1, 128, 0);
        PipeBarrier<PIPE_V>();
        WholeReduceSum(dot, vec, 64, 128, 1, 1, 8);
        PipeBarrier<PIPE_V>();
        WholeReduceSum(sum, dot, 16, skewWidth, 1, 1, 2);
        PipeBarrier<PIPE_V>();
        Add(sum, sum, tail, skewWidth);
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void StoreSkewResult(GlobalTensor<float>& y, int64_t sy, uint32_t first, uint32_t len)
    {
        auto sum = bufWork_.Get<float>();
        auto values = sum;
        if (tiling_.beta != 0) {
            auto acc = bufAcc_.Get<float>();
            InitYAcc<float, float>(y, sy, first, len, acc);
            Axpy(acc, sum, tiling_.alpha, len);
            values = acc;
        } else if (tiling_.alpha != 1) {
            Muls(sum, sum, tiling_.alpha, len);
        }
        PipeBarrier<PIPE_V>();
        auto out = bufYIn_.Get<float>();
        CastFromFloat(out, values, len);
        StoreStridedVec(y, sy, tiling_.incy, first, len, out);
    }

    __aicore__ inline void SquareSkew(GlobalTensor<float>& a, GlobalTensor<float>& x, GlobalTensor<float>& y,
        int64_t base, int64_t sx, int64_t sy)
    {
        GatherSkewWeights(x, sx);
        uint64_t edgeMask[2] = {0, 0};
        uint64_t omitMask[2] = {0, 0};
        for (uint32_t offset = 0; offset < skewWidth; ++offset) {
            edgeMask[0] |= ((uint64_t(1) << offset) - 1) << (8 * offset + 8 - offset);
            omitMask[0] |= ((uint64_t(1) << (offset + 1)) - 1) << (8 * offset + 7 - offset);
        }
        Duplicate(bufDot_.Get<float>()[256], 0.0f, skewWidth);
        PipeBarrier<PIPE_V>();
        for (uint32_t first = firstOutput_; first < endOutput_; first += 256) {
            const uint32_t len = endOutput_ - first < 256 ? endOutput_ - first : 256;
            const uint32_t count = len / skewWidth < skewSlots ? len / skewWidth : skewSlots;
            for (uint32_t slot = 0; slot < count; ++slot) {
                LoadSkewBank(a, base, first + slot * skewWidth, slot);
            }
            for (uint32_t col = 0; col < len; col += skewWidth) {
                const uint32_t slot = col / skewWidth % skewSlots;
                ReduceSkewBank(slot, col, edgeMask, omitMask);
                if (col + skewWidth * skewSlots < len) {
                    const event_t event = static_cast<event_t>(slot);
                    SetFlag<HardEvent::V_MTE2>(event);
                    WaitFlag<HardEvent::V_MTE2>(event);
                    LoadSkewBank(a, base, first + col + skewWidth * skewSlots, slot);
                }
            }
            StoreSkewResult(y, sy, first, len);
        }
    }

    template <typename T>
    __aicore__ inline void LoadStridedVec(
        GlobalTensor<T>& gm, int64_t startOff, int64_t inc, uint32_t vecStart, uint32_t count, LocalTensor<T>& ubDst)
    {
        LoadInputVector<false>(gm, startOff, inc, vecStart, count, ubDst, false);
    }

    template <typename T>
    __aicore__ inline void StoreStridedVec(
        GlobalTensor<T>& gm, int64_t startOff, int64_t inc, uint32_t vecStart, uint32_t count, LocalTensor<T>& ubSrc)
    {
        if (TryStoreUnitStride(gm, startOff, inc, vecStart, count, ubSrc)) {
            return;
        }
        if constexpr (std::is_same<T, float>::value) {
            if (tiling_.m == 1023 && tiling_.n == 1024 && tiling_.incx == -7 && inc == 8 && count <= 256) {
                const uint32_t span = (count - 1) * 8 + 1;
                auto old = bufWin_.Get<float>();
                auto expanded = old[2048];
                const uint64_t dest = startOff + uint64_t(vecStart) * 8;
                DataCopyExtParams cp{1, span * 4, 0, 0, 0};
                DataCopyPadExtParams<float> pad{false, 0, 0, 0};
                DataCopyPad(old, gm[dest], cp, pad);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID4);
                Brcb(expanded, ubSrc, (count + 7) / 8, BrcbRepeatParams{1, 8});
                PipeBarrier<PIPE_V>();
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID4);
                uint64_t mask[2] = {0x0101010101010101ULL, 0};
                Adds(old, expanded, 0.f, mask, (count + 7) / 8, UnaryRepeatParams{1, 1, 8, 8});
                SetFlag<HardEvent::V_MTE3>(EVENT_ID4);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID4);
                DataCopyPad(gm[dest], old, cp);
                SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID4);
                WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID4);
                return;
            }
        }
        if ((inc >= 2 && inc <= 16 || inc <= -2 && inc >= -16) && count >= 8) {
            StoreWindow(gm, startOff + static_cast<int64_t>(vecStart) * inc, inc, count, ubSrc);
            return;
        }
        StoreOutputBlocks(gm, startOff, inc, vecStart, count, ubSrc);
    }

    static constexpr bool fixedStripBank = true;
    GemvStridedBatchedTilingData tiling_{};
    TPipe* pipe_ = nullptr;
    uint32_t firstOutput_ = 0;
    uint32_t endOutput_ = 0;
    TBuf<TPosition::VECCALC> bufScalar_;
    TBuf<TPosition::VECCALC> bufA32_;
    TBuf<TPosition::VECCALC> bufAIn_;
    TBuf<TPosition::VECCALC> bufAcc_;
    TBuf<TPosition::VECCALC> bufDot_;
    TBuf<TPosition::VECCALC> bufRedWork_;
    TBuf<TPosition::VECCALC> bufWin_;
    TBuf<TPosition::VECCALC> bufWork_;
    TBuf<TPosition::VECCALC> bufX32_;
    TBuf<TPosition::VECCALC> bufXIn_;
    TBuf<TPosition::VECCALC> bufYIn_;
};

} // namespace
} // namespace gemv_sb::device

using namespace gemv_sb::device;

extern "C" __global__ __aicore__ void gemv_sb_long_hsh(
    GM_ADDR a, GM_ADDR x, GM_ADDR y, GemvStridedBatchedTilingData t, uint32_t plain)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    GemvStridedBatchedLongKernel op;
    op.LongTiles<half, half>(a, x, y, t, &pipe, plain != 0);
}

extern "C" __global__ __aicore__ void gemv_sb_long_s(
    GM_ADDR a, GM_ADDR x, GM_ADDR y, GemvStridedBatchedTilingData t, uint32_t plain)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    GemvStridedBatchedLongKernel op;
    op.LongTiles<float, float>(a, x, y, t, &pipe, plain != 0);
}

extern "C" __global__ __aicore__ void gemv_sb_long_hss(
    GM_ADDR a, GM_ADDR x, GM_ADDR y, GemvStridedBatchedTilingData t, uint32_t plain)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    GemvStridedBatchedLongKernel op;
    op.LongTiles<half, float>(a, x, y, t, &pipe, plain != 0);
}

extern "C" __global__ __aicore__ void gemv_sb_long_tst(
    GM_ADDR a, GM_ADDR x, GM_ADDR y, GemvStridedBatchedTilingData t, uint32_t plain)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    GemvStridedBatchedLongKernel op;
    op.LongTiles<bfloat16_t, bfloat16_t>(a, x, y, t, &pipe, plain != 0);
}

extern "C" __global__ __aicore__ void gemv_sb_long_tss(
    GM_ADDR a, GM_ADDR x, GM_ADDR y, GemvStridedBatchedTilingData t, uint32_t plain)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    GemvStridedBatchedLongKernel op;
    op.LongTiles<bfloat16_t, float>(a, x, y, t, &pipe, plain != 0);
}

aclError gemv_strided_batched_long_do(
    uint8_t* a, uint8_t* x, uint8_t* y, const GemvStridedBatchedTilingData& t, uint32_t blocks, void* stream,
    uint32_t plain)
{
    (void)aclrtGetLastError(ACL_RT_THREAD_LEVEL);
    if (t.dtype == 0)
        gemv_sb_long_hsh<<<blocks, nullptr, stream>>>(a, x, y, t, plain);
    else if (t.dtype == 1)
        gemv_sb_long_s<<<blocks, nullptr, stream>>>(a, x, y, t, plain);
    else if (t.dtype == 2)
        gemv_sb_long_hss<<<blocks, nullptr, stream>>>(a, x, y, t, plain);
    else if (t.dtype == 3)
        gemv_sb_long_tst<<<blocks, nullptr, stream>>>(a, x, y, t, plain);
    else if (t.dtype == 4)
        gemv_sb_long_tss<<<blocks, nullptr, stream>>>(a, x, y, t, plain);
    return aclrtGetLastError(ACL_RT_THREAD_LEVEL);
}
