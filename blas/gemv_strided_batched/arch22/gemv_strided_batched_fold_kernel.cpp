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
 * \file gemv_strided_batched_fold_kernel.cpp
 * \brief Typed direct dot-product kernels for wide unit-stride transpose panels.
 */

#include <cstdint>
#include <type_traits>
#include "kernel_operator.h"
#include "gemv_sb_device.h"
#include "gemv_strided_batched_kernel.h"

using namespace AscendC;

namespace {

template <typename I, typename O, bool reverseInput = false>
class GemvStridedBatchedFoldKernel {
    // Each layout stages 8,192 FP32 coefficients in UB. A reverse-stride
    // panel doubles the reduction length and halves the number of live dots.
    static constexpr uint32_t K = reverseInput ? 2048 : 1024;
    static constexpr uint32_t lanes = 8192 / K;
    static constexpr uint32_t panels = 3 * lanes;
    static constexpr bool overlap = reverseInput && sizeof(O) == 2;
    using Bits = std::conditional_t<sizeof(O) == 2, half, float>;

public:
    __aicore__ inline explicit GemvStridedBatchedFoldKernel(TPipe& pipe) : pipe_(pipe) {}

    __aicore__ inline void Run(GM_ADDR a, GM_ADDR x, GM_ADDR y, const GemvStridedBatchedTilingData& t)
    {
        t_ = t;
        ag_.SetGlobalBuffer(reinterpret_cast<__gm__ I*>(a));
        xg_.SetGlobalBuffer(reinterpret_cast<__gm__ I*>(x));
        yg_.SetGlobalBuffer(reinterpret_cast<__gm__ O*>(y));
        Loop();
        // Tail reductions may leave a partial vector mask active on this core.
        AscendC::ResetMask();
    }

private:
    __aicore__ inline void InitBuffers()
    {
        pipe_.InitBuffer(raw_, 2 * panels * K * 2);
        pipe_.InitBuffer(expand_, lanes * K * 4);
        pipe_.InitBuffer(weights_, lanes * K * 4);
        pipe_.InitBuffer(partial_, (lanes * K / 8) * 4);
        pipe_.InitBuffer(folded_, (lanes * K / 64) * 4);
        if constexpr (overlap)
            pipe_.InitBuffer(xwin_, 2 * K * 2);
        pipe_.InitBuffer(idx_, (K + (overlap ? 160 : 128)) * 4);
        pipe_.InitBuffer(small_, 2048);
        pipe_.InitBuffer(spaced_, ((panels + 7) / 8 * 8) * 32);
        if constexpr (!reverseInput) {
            for (uint32_t slot = 0; slot < 2; ++slot) {
                ready_[slot] = static_cast<event_t>(pipe_.AllocEventID<HardEvent::MTE2_V>());
                free_[slot] = static_cast<event_t>(pipe_.AllocEventID<HardEvent::V_MTE2>());
            }
        }
    }

    __aicore__ inline void InitGatherIndices()
    {
        auto ii = idx_.Get<int32_t>();
        if constexpr (reverseInput) {
            ArithProgression(ii, int32_t((K - 1) * 4), -4, K);
        }
        auto gather = ii[K + 32];
        if constexpr (lanes < 8) {
            auto tmp = ii[K + 64];
            CreateVecIndex(gather, 0, panels);
            PipeBarrier<PIPE_V>();
            ShiftRight(tmp, gather, 2, panels);
            PipeBarrier<PIPE_V>();
            Muls(tmp, tmp, int32_t(8 - lanes), panels);
            PipeBarrier<PIPE_V>();
            Add(gather, gather, tmp, panels);
            PipeBarrier<PIPE_V>();
            Muls(gather, gather, 4, panels);
        }
        if constexpr (overlap) {
            auto reversePacked = ii[K + 96];
            auto tmpPacked = ii[K + 128];
            ArithProgression(reversePacked, int32_t(panels - 1), -1, panels);
            PipeBarrier<PIPE_V>();
            ShiftRight(tmpPacked, reversePacked, 2, panels);
            PipeBarrier<PIPE_V>();
            Muls(tmpPacked, tmpPacked, 4, panels);
            PipeBarrier<PIPE_V>();
            Add(reversePacked, reversePacked, tmpPacked, panels);
            PipeBarrier<PIPE_V>();
            Muls(reversePacked, reversePacked, 4, panels);
            PipeBarrier<PIPE_V>();
        } else {
            PipeBarrier<PIPE_V>();
        }
    }

    __aicore__ inline void RunPanels(uint64_t batch, uint32_t col, uint32_t end)
    {
        if constexpr (overlap) {
            DataCopyExtParams xc{1, (2 * K - 1) * 2, 0, 0, 0};
            DataCopyPadExtParams<I> xp{false, 0, 0, I(0)};
            DataCopyPad(xwin_.Get<I>(), xg_[batch * t_.stridex], xc, xp);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID3);
        } else {
            LoadX(batch);
        }
        Read(batch, col, gemv_sb::Smaller(panels, end - col), 0);
        if (end - col > panels)
            Read(batch, col + panels, gemv_sb::Smaller(panels, end - col - panels), 1);
        if constexpr (overlap)
            LoadX(batch);
        for (uint32_t off = col, slot = 0; off < end; off += panels, slot ^= 1) {
            const uint32_t count = gemv_sb::Smaller(panels, end - off);
            WaitFlag<HardEvent::MTE2_V>(reverseInput ? (slot ? EVENT_ID5 : EVENT_ID4) : ready_[slot]);
            Dot(slot, count);
            if (end - off > 2 * panels) {
                SetFlag<HardEvent::V_MTE2>(reverseInput ? (slot ? EVENT_ID5 : EVENT_ID4) : free_[slot]);
                WaitFlag<HardEvent::V_MTE2>(reverseInput ? (slot ? EVENT_ID5 : EVENT_ID4) : free_[slot]);
                Read(batch, off + 2 * panels, gemv_sb::Smaller(panels, end - off - 2 * panels), slot);
            }
            Write(batch, off, count);
        }
    }

    __aicore__ inline void ProcessColumnGroups()
    {
        const uint32_t groups = (t_.n + 7) / 8;
        if (groups == 0) {
            return;
        }
        const uint64_t total = uint64_t(groups) * t_.batchCount;
        const uint64_t limit = total * (GetBlockIdx() + 1) / GetBlockNum();
        for (uint64_t pos = total * GetBlockIdx() / GetBlockNum(); pos < limit;) {
            const uint32_t g = pos % groups;
            const uint32_t ng = gemv_sb::Smaller<uint64_t>(limit - pos, groups - g);
            const uint32_t col = 8 * g;
            const uint32_t end = gemv_sb::Smaller(8 * (g + ng), t_.n);
            const uint64_t batch = pos / groups;
            RunPanels(batch, col, end);
            pos += ng;
        }
    }

    __aicore__ inline void Loop()
    {
        InitBuffers();
        InitGatherIndices();
        ProcessColumnGroups();
        if constexpr (!reverseInput) {
            for (uint32_t slot = 0; slot < 2; ++slot) {
                pipe_.ReleaseEventID<HardEvent::MTE2_V>(ready_[slot]);
                pipe_.ReleaseEventID<HardEvent::V_MTE2>(free_[slot]);
            }
        }
    }

    __aicore__ inline void LoadX(uint64_t b)
    {
        auto raw = raw_.Get<I>();
        auto weights = weights_.Get<float>();
        if constexpr (overlap) {
            raw = xwin_.Get<I>();
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID3);
        } else {
            const uint32_t span = reverseInput ? 2 * K - 1 : K;
            DataCopyExtParams cp{1, span * 2, 0, 0, 0};
            DataCopyPadExtParams<I> pad{true, 0, 0, I(0)};
            DataCopyPad(raw, xg_[b * t_.stridex], cp, pad);
            gemv_sb::WaitPipe<HardEvent::MTE2_V>(pipe_);
        }
        if constexpr (reverseInput) {
            auto compact = expand_.Get<half>();
            Gather(compact, raw.template ReinterpretCast<half>(), idx_.Get<uint32_t>(), 0, t_.m);
            PipeBarrier<PIPE_V>();
            Cast(weights, compact.template ReinterpretCast<I>(), RoundMode::CAST_NONE, K);
        } else
            Cast(weights, raw, RoundMode::CAST_NONE, K);
        for (uint32_t p = 1; p < lanes; p *= 2) {
            PipeBarrier<PIPE_V>();
            DataCopy(weights[p * K], weights, p * K);
        }
        gemv_sb::WaitPipe<HardEvent::V_MTE2>(pipe_);
    }
    __aicore__ inline void Read(uint64_t b, uint32_t col, uint32_t rows, uint32_t slot)
    {
        auto raw = raw_.Get<I>()[slot * panels * K];
        const uint64_t addr = b * t_.strideA + uint64_t(col) * t_.lda;
        DataCopyExtParams cp{1, static_cast<uint32_t>(rows * K * sizeof(I)), 0, 0, 0};
        DataCopyPadExtParams<I> pad{true, 0, 0, I(0)};
        DataCopyPad(raw, ag_[addr], cp, pad);
        SetFlag<HardEvent::MTE2_V>(reverseInput ? (slot ? EVENT_ID5 : EVENT_ID4) : ready_[slot]);
    }
    __aicore__ inline void Dot(uint32_t slot, uint32_t rows)
    {
        auto raw = raw_.Get<I>()[slot * panels * K];
        auto fp = expand_.Get<float>();
        auto part = partial_.Get<float>();
        auto folded = folded_.Get<float>();
        auto w = weights_.Get<float>();
        auto out = small_.Get<float>()[64];
        if constexpr (lanes < 8)
            out = small_.Get<float>();
        for (uint32_t i = 0; i < rows; i += lanes) {
            const uint32_t count = gemv_sb::Smaller(lanes, rows - i);
            Cast(fp, raw[i * K], RoundMode::CAST_NONE, count * K);
            PipeBarrier<PIPE_V>();
            Mul(fp, fp, w, count * K);
            PipeBarrier<PIPE_V>();
            BlockReduceSum(part, fp, count * (K / 64), 64, 1, 1, 8);
            PipeBarrier<PIPE_V>();
            BlockReduceSum(folded, part, count * (K / 512), 64, 1, 1, 8);
            PipeBarrier<PIPE_V>();
            WholeReduceSum(out[8 * (i / lanes)], folded, K / 64, count, 1, 1, K / 512);
            PipeBarrier<PIPE_V>();
        }
        if constexpr (lanes < 8) {
            Gather(
                small_.Get<float>()[64], out, idx_.Get<uint32_t>()[overlap && rows == panels ? K + 96 : K + 32], 0,
                rows);
            PipeBarrier<PIPE_V>();
        }
    }
    __aicore__ inline void Write(uint64_t b, uint32_t col, uint32_t rows)
    {
        auto out = small_.Get<float>()[64];
        if (t_.incy < 0 && (!overlap || rows != panels)) {
            auto ri = idx_.Get<int32_t>()[K];
            auto rev = small_.Get<float>()[96];
            ArithProgression(ri, int32_t((rows - 1) * 4), -4, rows);
            PipeBarrier<PIPE_V>();
            Gather(rev, out, ri.template ReinterpretCast<uint32_t>(), 0, rows);
            PipeBarrier<PIPE_V>();
            out = rev;
        }
        auto value = out.template ReinterpretCast<Bits>();
        if constexpr (sizeof(O) == 2) {
            auto cast = small_.Get<O>()[320];
            Cast(cast, out, RoundMode::CAST_RINT, rows);
            PipeBarrier<PIPE_V>();
            value = cast.template ReinterpretCast<Bits>();
        }
        const uint32_t dy = t_.incy < 0 ? -t_.incy : t_.incy;
        const uint64_t address = b * t_.stridey + uint64_t(t_.incy < 0 ? t_.n - col - rows : col) * dy;
        if (dy == 1) {
            DataCopyExtParams cp{1, uint32_t(rows * sizeof(O)), 0, 0, 0};
            gemv_sb::WaitPipe<HardEvent::V_MTE3>(pipe_);
            DataCopyPad(yg_[address], value.template ReinterpretCast<O>(), cp);
        } else {
            auto rep = spaced_.Get<Bits>();
            Brcb(rep, value, (rows + 7) / 8, BrcbRepeatParams{1, 8});
            DataCopyExtParams cp{static_cast<uint16_t>(rows), sizeof(O), 0, uint32_t((dy - 1) * sizeof(O)), 0};
            gemv_sb::WaitPipe<HardEvent::V_MTE3>(pipe_);
            DataCopyPad(yg_[address], rep.template ReinterpretCast<O>(), cp);
        }
        gemv_sb::WaitPipe<HardEvent::MTE3_V>(pipe_);
        gemv_sb::WaitPipe<HardEvent::V_MTE2>(pipe_);
    }
    GemvStridedBatchedTilingData t_{};
    TPipe& pipe_;
    TBuf<TPosition::VECCALC> raw_;
    TBuf<TPosition::VECCALC> expand_;
    TBuf<TPosition::VECCALC> weights_;
    TBuf<TPosition::VECCALC> partial_;
    TBuf<TPosition::VECCALC> folded_;
    TBuf<TPosition::VECCALC> idx_;
    TBuf<TPosition::VECCALC> small_;
    TBuf<TPosition::VECCALC> spaced_;
    TBuf<TPosition::VECCALC> xwin_;
    GlobalTensor<I> ag_;
    GlobalTensor<I> xg_;
    GlobalTensor<O> yg_;
    event_t ready_[2]{};
    event_t free_[2]{};
};

} // namespace

extern "C" __global__ __aicore__ void gemv_sb_fold_hsh(GM_ADDR a, GM_ADDR x, GM_ADDR y, GemvStridedBatchedTilingData t)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    GemvStridedBatchedFoldKernel<half, half> op(pipe);
    op.Run(a, x, y, t);
}

extern "C" __global__ __aicore__ void gemv_sb_fold_hss(GM_ADDR a, GM_ADDR x, GM_ADDR y, GemvStridedBatchedTilingData t)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    GemvStridedBatchedFoldKernel<half, float> op(pipe);
    op.Run(a, x, y, t);
}

extern "C" __global__ __aicore__ void gemv_sb_fold_tst(GM_ADDR a, GM_ADDR x, GM_ADDR y, GemvStridedBatchedTilingData t)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    GemvStridedBatchedFoldKernel<bfloat16_t, bfloat16_t> op(pipe);
    op.Run(a, x, y, t);
}

extern "C" __global__ __aicore__ void gemv_sb_fold_tss(GM_ADDR a, GM_ADDR x, GM_ADDR y, GemvStridedBatchedTilingData t)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    GemvStridedBatchedFoldKernel<bfloat16_t, float> op(pipe);
    op.Run(a, x, y, t);
}

aclError gemv_strided_batched_fold_do(
    uint8_t* a, uint8_t* x, uint8_t* y, const GemvStridedBatchedTilingData& t, uint32_t blocks, void* stream)
{
    (void)aclrtGetLastError(ACL_RT_THREAD_LEVEL);
    if (t.dtype == 0)
        gemv_sb_fold_hsh<<<blocks, nullptr, stream>>>(a, x, y, t);
    else if (t.dtype == 2)
        gemv_sb_fold_hss<<<blocks, nullptr, stream>>>(a, x, y, t);
    else if (t.dtype == 3)
        gemv_sb_fold_tst<<<blocks, nullptr, stream>>>(a, x, y, t);
    else if (t.dtype == 4)
        gemv_sb_fold_tss<<<blocks, nullptr, stream>>>(a, x, y, t);
    return aclrtGetLastError(ACL_RT_THREAD_LEVEL);
}

extern "C" __global__ __aicore__ void gemv_sb_reverse2048_hsh(
    GM_ADDR a, GM_ADDR x, GM_ADDR y, GemvStridedBatchedTilingData t)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    GemvStridedBatchedFoldKernel<half, half, true> op(pipe);
    op.Run(a, x, y, t);
}

extern "C" __global__ __aicore__ void gemv_sb_reverse2048_hss(
    GM_ADDR a, GM_ADDR x, GM_ADDR y, GemvStridedBatchedTilingData t)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    GemvStridedBatchedFoldKernel<half, float, true> op(pipe);
    op.Run(a, x, y, t);
}

extern "C" __global__ __aicore__ void gemv_sb_reverse2048_tst(
    GM_ADDR a, GM_ADDR x, GM_ADDR y, GemvStridedBatchedTilingData t)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    GemvStridedBatchedFoldKernel<bfloat16_t, bfloat16_t, true> op(pipe);
    op.Run(a, x, y, t);
}

extern "C" __global__ __aicore__ void gemv_sb_reverse2048_tss(
    GM_ADDR a, GM_ADDR x, GM_ADDR y, GemvStridedBatchedTilingData t)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    GemvStridedBatchedFoldKernel<bfloat16_t, float, true> op(pipe);
    op.Run(a, x, y, t);
}

aclError gemv_strided_batched_reverse2048_do(
    uint8_t* a, uint8_t* x, uint8_t* y, const GemvStridedBatchedTilingData& t, uint32_t blocks, void* stream)
{
    (void)aclrtGetLastError(ACL_RT_THREAD_LEVEL);
    if (t.dtype == 0)
        gemv_sb_reverse2048_hsh<<<blocks, nullptr, stream>>>(a, x, y, t);
    else if (t.dtype == 2)
        gemv_sb_reverse2048_hss<<<blocks, nullptr, stream>>>(a, x, y, t);
    else if (t.dtype == 3)
        gemv_sb_reverse2048_tst<<<blocks, nullptr, stream>>>(a, x, y, t);
    else if (t.dtype == 4)
        gemv_sb_reverse2048_tss<<<blocks, nullptr, stream>>>(a, x, y, t);
    return aclrtGetLastError(ACL_RT_THREAD_LEVEL);
}
