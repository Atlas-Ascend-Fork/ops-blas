/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "kernel_operator.h"
#include "gemv_sb_device.h"
#include "gemv_strided_batched_kernel.h"
using namespace AscendC;
namespace {
static __aicore__ inline void BuildSkew129FloatOffsets(
    const GemvStridedBatchedTilingData& t, LocalTensor<float>& raw, LocalTensor<int32_t>& ix, int32_t step)
{
    constexpr uint32_t period = 1032;
    auto seq = raw.template ReinterpretCast<int32_t>();
    CreateVecIndex(ix, 0, period);
    ArithProgression(seq, 4096, (1 << 24) / 129, period);
    PipeBarrier<PIPE_V>();
    ShiftRight(seq, seq, 24, period);
    PipeBarrier<PIPE_V>();
    Muls(seq, seq, int32_t(129), period);
    PipeBarrier<PIPE_V>();
    Sub(ix, ix, seq, period);
    PipeBarrier<PIPE_V>();
    Muls(ix, ix, t.incx < 0 ? -step : step, period);
    PipeBarrier<PIPE_V>();
    if (t.incx < 0) {
        Adds(ix, ix, int32_t(128) * step, period);
        PipeBarrier<PIPE_V>();
    }
}

struct Skew129FloatLayout {
    uint32_t n;
    uint32_t dx;
    uint32_t dy;
    uint32_t panels;
    uint32_t span;
    bool sparse;
    uint32_t xp;
    uint64_t first;
    uint64_t end;
};

static __aicore__ inline Skew129FloatLayout MakeSkew129FloatLayout(
    const GemvStridedBatchedTilingData& t, const uint32_t cols)
{
    const uint32_t n = t.n;
    const uint32_t dx = gemv_sb::IncrementMagnitude(t.incx);
    const uint32_t dy = t.incy;
    const uint32_t panels = (n + cols - 1) / cols;
    const uint32_t span = 1 + 128 * dx;
    const bool sparse = span > 4096;
    const uint32_t xp = sparse ? 129 * 8 : (span + 7) / 8 * 8;
    const uint64_t tasks = uint64_t(panels) * t.batchCount;
    const uint64_t first = tasks * GetBlockIdx() / GetBlockNum();
    const uint64_t end = tasks * (GetBlockIdx() + 1) / GetBlockNum();
    return {n, dx, dy, panels, span, sparse, xp, first, end};
}

struct Skew129FloatWorkspace {
    TBuf<TPosition::VECCALC> ab;
    TBuf<TPosition::VECCALC> xb;
    TBuf<TPosition::VECCALC> ib;
    TBuf<TPosition::VECCALC> wb;
    TBuf<TPosition::VECCALC> ob;
    TBuf<TPosition::VECCALC> rdb;
    TBuf<TPosition::VECCALC> sb;

    __aicore__ inline void Init(const Skew129FloatLayout& layout, TPipe& pipe)
    {
        constexpr uint32_t cols = 64;
        constexpr uint32_t period = 1032;
        constexpr uint32_t cap = 8256;
        pipe.InitBuffer(ab, 2 * cap * 4);
        pipe.InitBuffer(xb, 2 * layout.xp * 4);
        pipe.InitBuffer(ib, (period + 128) * 4);
        pipe.InitBuffer(wb, cap * 4);
        pipe.InitBuffer(ob, 2 * cols * 32);
        pipe.InitBuffer(rdb, 1040 * 4);
        pipe.InitBuffer(sb, 4 * cols * 4);
    }
};

class GemvStridedBatchedSkewKernel {
public:
    __aicore__ inline GemvStridedBatchedSkewKernel(
        const GemvStridedBatchedTilingData& tiling, const Skew129FloatLayout& plan)
        : t(tiling), layout(plan)
    {
    }

    __aicore__ inline void Bind(GM_ADDR a, GM_ADDR x, GM_ADDR y)
    {
        ma.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(a));
        xg.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(x));
        yg.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(y));
        workspace.Init(layout, pipe);
        raw = workspace.ab.Get<float>();
        rx = workspace.xb.Get<float>();
        ix = workspace.ib.Get<int32_t>();
        yi = ix[period];
        lanes = yi[64];
        coeff = workspace.wb.Get<float>();
        original = workspace.ob.Get<float>();
        body = workspace.rdb.Get<float>();
        sum = workspace.sb.Get<float>();
        lead = sum[64];
        trail = lead[64];
        prior = trail[64];
    }

    __aicore__ inline void Run()
    {
        InitOffsets();
        AcquireEvents();
        for (uint64_t turn = layout.first; turn <= layout.end; ++turn) {
            if (turn < layout.end) {
                Prefetch(turn);
            }
            if (turn > layout.first) {
                Reduce(turn - 1);
            }
        }
        PipeBarrier<PIPE_ALL>();
        for (uint32_t i = 0; i < 2; ++i) {
            pipe.ReleaseEventID<HardEvent::MTE2_V>(ready[i]);
            pipe.ReleaseEventID<HardEvent::MTE3_MTE2>(free[i]);
        }
    }

private:
    __aicore__ inline void InitOffsets()
    {
        const int32_t step = layout.sparse ? 32 : layout.dx * 4;
        BuildSkew129FloatOffsets(t, raw, ix, step);
        ArithProgression(yi, 0, int32_t(4 * layout.dy), 64);
        ArithProgression(lanes, 4096, 65536 / 3, 64);
        PipeBarrier<PIPE_V>();
        ShiftRight(lanes, lanes, 16, 64);
        PipeBarrier<PIPE_V>();
        Muls(lanes, lanes, int32_t(4), 64);
        gemv_sb::WaitPipe<HardEvent::V_MTE2>(pipe);
    }

    __aicore__ inline void AcquireEvents()
    {
        for (uint32_t slot = 0; slot < 2; ++slot) {
            ready[slot] = static_cast<event_t>(pipe.AllocEventID<HardEvent::MTE2_V>());
        }
        for (uint32_t slot = 0; slot < 2; ++slot) {
            free[slot] = static_cast<event_t>(pipe.AllocEventID<HardEvent::MTE3_MTE2>());
        }
    }

    __aicore__ inline void Prefetch(uint64_t turn)
    {
        DataCopyPadExtParams<float> np{false, 0, 0, 0};
        DataCopyExtParams xc{
            uint16_t(layout.sparse ? 129 : 1), uint32_t((layout.sparse ? 1 : layout.span) * 4),
            uint32_t(layout.sparse ? (layout.dx - 1) * 4 : 0), 0, 0};
        const uint64_t b = turn / layout.panels;
        const uint32_t c = turn % layout.panels * cols;
        const uint32_t l = layout.n - c < cols ? layout.n - c : cols;
        const uint32_t sl = (turn - layout.first) & 1;
        if (turn >= layout.first + 2)
            WaitFlag<HardEvent::MTE3_MTE2>(free[sl]);
        if (turn == layout.first || (turn - 1) / layout.panels != b)
            DataCopyPad(rx[sl * layout.xp], xg[b * t.stridex], xc, np);
        DataCopyExtParams ac{1, l * 129 * 4, 0, 0, 0};
        DataCopyPad(raw[sl * cap], ma[b * t.strideA + uint64_t(c) * 129], ac, np);
        if (t.beta != 0) {
            DataCopyExtParams yc{1, (1 + (l - 1) * layout.dy) * 4, 0, 0, 0};
            DataCopyPad(original[sl * 512], yg[b * t.stridey + uint64_t(c) * layout.dy], yc, np);
        }
        SetFlag<HardEvent::MTE2_V>(ready[sl]);
    }

    __aicore__ inline void Reduce(uint64_t job)
    {
        uint64_t leading[2] = {0x80c0e0f0f8fcfeffULL, 0};
        uint64_t trailing[2] = {0xff7f3f1f0f070301ULL, 0};
        uint64_t center[2] = {0xfffe, 0};
        const uint64_t b = job / layout.panels;
        const uint32_t c = job % layout.panels * cols;
        const uint32_t l = layout.n - c < cols ? layout.n - c : cols;
        const uint32_t sl = (job - layout.first) & 1;
        const uint32_t groups = l / 8;
        WaitFlag<HardEvent::MTE2_V>(ready[sl]);
        if (job == layout.first || (job - 1) / layout.panels != b) {
            Gather(coeff, rx[sl * layout.xp], ix.template ReinterpretCast<uint32_t>(), 0, period);
            PipeBarrier<PIPE_V>();
            for (uint32_t i = 1; i < 8; i *= 2) {
                DataCopy(coeff[i * period], coeff, i * period);
                PipeBarrier<PIPE_V>();
            }
        }
        auto v = raw[sl * cap];
        Mul(v, v, coeff, l * 129);
        PipeBarrier<PIPE_V>();
        for (uint32_t g = 0; g < groups; ++g)
            BlockReduceSum(body[g * 128], v[g * period], 16, 64, 1, 1, 8);
        BlockReduceSum(lead, v, groups, leading, 1, 16, 129);
        BlockReduceSum(trail, v[128], groups, trailing, 1, 16, 129);
        auto old = original[sl * 512];
        if (t.beta != 0)
            Gather(prior, old, yi.template ReinterpretCast<uint32_t>(), 0, l);
        PipeBarrier<PIPE_V>();
        WholeReduceSum(sum, body, center, l, 1, 1, 2);
        Add(lead, lead, trail, l);
        PipeBarrier<PIPE_V>();
        Add(sum, sum, lead, l);
        PipeBarrier<PIPE_V>();
        Store(b, c, l, groups, old);
        if (job + 2 < layout.end) {
            SetFlag<HardEvent::MTE3_MTE2>(free[sl]);
        }
    }

    __aicore__ inline void Store(uint64_t b, uint32_t c, uint32_t l, uint32_t groups, LocalTensor<float> old)
    {
        if (t.beta != 0) {
            Add(sum, sum, prior, l);
            PipeBarrier<PIPE_V>();
            const uint32_t width = (l - 1) * 3 + 1;
            for (uint32_t pos = 0; pos < width; pos += 64) {
                uint64_t mask[2] = {0x9249249249249249ULL << ((3 - pos % 3) % 3), 0};
                if (width - pos < 64)
                    mask[0] &= (uint64_t(1) << (width - pos)) - 1;
                Gather(old[pos], sum, lanes.template ReinterpretCast<uint32_t>(), ((pos + 2) / 3) * 4, mask, 1, 8);
            }
            gemv_sb::WaitPipe<HardEvent::V_MTE3>(pipe);
            DataCopyExtParams oc{1, width * 4, 0, 0, 0};
            DataCopyPad(yg[b * t.stridey + uint64_t(c) * layout.dy], old, oc);
        } else {
            Brcb(old, sum, groups, BrcbRepeatParams{1, 8});
            gemv_sb::WaitPipe<HardEvent::V_MTE3>(pipe);
            DataCopyExtParams oc{uint16_t(l), 4, 0, (layout.dy - 1) * 4, 0};
            DataCopyPad(yg[b * t.stridey + uint64_t(c) * layout.dy], old, oc);
        }
    }

    static constexpr uint32_t cols = 64;
    static constexpr uint32_t period = 1032;
    static constexpr uint32_t cap = 8256;
    const GemvStridedBatchedTilingData& t;
    const Skew129FloatLayout& layout;
    GlobalTensor<float> ma;
    GlobalTensor<float> xg;
    GlobalTensor<float> yg;
    TPipe pipe;
    Skew129FloatWorkspace workspace;
    event_t ready[2];
    event_t free[2];
    LocalTensor<float> raw;
    LocalTensor<float> rx;
    LocalTensor<int32_t> ix;
    LocalTensor<int32_t> yi;
    LocalTensor<int32_t> lanes;
    LocalTensor<float> coeff;
    LocalTensor<float> original;
    LocalTensor<float> body;
    LocalTensor<float> sum;
    LocalTensor<float> lead;
    LocalTensor<float> trail;
    LocalTensor<float> prior;
};

__aicore__ inline void Skew129Float(GM_ADDR a, GM_ADDR x, GM_ADDR y, const GemvStridedBatchedTilingData& t)
{
    constexpr uint32_t columns = 64;
    const auto layout = MakeSkew129FloatLayout(t, columns);
    if (layout.first == layout.end) {
        return;
    }
    GemvStridedBatchedSkewKernel pipeline(t, layout);
    pipeline.Bind(a, x, y);
    pipeline.Run();
}

} // namespace
extern "C" __global__ __aicore__ void gemv_sb_skew_s(GM_ADDR a, GM_ADDR x, GM_ADDR y, GemvStridedBatchedTilingData t)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    Skew129Float(a, x, y, t);
}
aclError gemv_strided_batched_skew_do(
    uint8_t* a, uint8_t* x, uint8_t* y, const GemvStridedBatchedTilingData& t, uint32_t blocks, void* stream)
{
    gemv_sb_skew_s<<<blocks, nullptr, stream>>>(a, x, y, t);
    return aclrtGetLastError(ACL_RT_THREAD_LEVEL);
}
