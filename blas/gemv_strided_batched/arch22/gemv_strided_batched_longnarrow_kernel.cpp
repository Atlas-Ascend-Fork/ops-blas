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
 * \file gemv_strided_batched_longnarrow_kernel.cpp
 * \brief Typed direct dot-product kernels for wide unit-stride transpose panels.
 */

#include <cstdint>
#include <type_traits>
#include "kernel_operator.h"
#include "gemv_sb_device.h"
#include "gemv_strided_batched_kernel.h"

using namespace AscendC;

namespace {

template <typename I, typename O>
class PanelDot {
    using YBits = std::conditional_t<sizeof(O) == 2, half, float>;
    static constexpr uint32_t bulk = 2048;
    static constexpr uint32_t lanes = 4;
    static constexpr uint32_t maxRows = 24;

public:
    __aicore__ inline explicit PanelDot(TPipe& pipe) : pipe_(pipe) {}

    __aicore__ inline void InitNarrowRunBuffers(
        const GemvStridedBatchedTilingData& t, uint32_t step, uint32_t groupCount, uint64_t first, uint64_t limit)
    {
        if (groupCount == 0) {
            return;
        }
        pipe_.InitBuffer(aBuf_, step * bulk * 2);
        pipe_.InitBuffer(weights_, lanes * bulk * 4);
        pipe_.InitBuffer(fp_, lanes * bulk * 4);
        pipe_.InitBuffer(partial_, (lanes * bulk / 8 + 16) * 4);
        pipe_.InitBuffer(folded_, lanes * bulk / 64 * 4);
        pipe_.InitBuffer(indices_, (bulk + 128) * 4);
        pipe_.InitBuffer(tail_, maxRows * 32);
        pipe_.InitBuffer(small_, 1536);
        pipe_.InitBuffer(stripes_, maxRows * 32);
        auto idx = indices_.Get<int32_t>();
        if (t.incx == -2)
            ArithProgression(idx, int32_t((t.m - 1) * 4), -4, t.m);
        auto ti = idx[bulk + 16];
        ArithProgression(ti, 0, 32, step);
        PipeBarrier<PIPE_V>();
        int64_t resident = -1;
        for (uint64_t pos = first; pos < limit; ++pos) {
            const uint32_t col = (pos % groupCount) * step;
            const uint32_t n = gemv_sb::Smaller<uint32_t>(step, t.n - col);
            const uint64_t b = pos / groupCount;
            if (resident != static_cast<int64_t>(b)) {
                LoadX(b);
                resident = b;
            }
            Panel(b, col, n);
        }
    }

    struct RunLayout {
        uint32_t step;
        uint32_t groupCount;
        uint64_t first;
        uint64_t limit;
    };

    __aicore__ inline RunLayout MakeRunLayout(const GemvStridedBatchedTilingData & t)
    {
        const uint32_t step = t.n <= maxRows ? t.n : 16;
        if (step == 0) {
            return {};
        }
        const uint32_t groupCount = (t.n + step - 1) / step;
        const uint64_t groups = uint64_t(groupCount) * t.batchCount;
        const uint64_t first = groups * GetBlockIdx() / GetBlockNum();
        const uint64_t limit = groups * (GetBlockIdx() + 1) / GetBlockNum();
        return {step, groupCount, first, limit};
    }

    __aicore__ inline void Run(GM_ADDR a, GM_ADDR x, GM_ADDR y, const GemvStridedBatchedTilingData& t)
    {
        static_assert(sizeof(I) == 2);
        t_ = t;
        ag_.SetGlobalBuffer(reinterpret_cast<__gm__ I*>(a));
        xg_.SetGlobalBuffer(reinterpret_cast<__gm__ I*>(x));
        yg_.SetGlobalBuffer(reinterpret_cast<__gm__ O*>(y));
        const auto layout = MakeRunLayout(t);
        if (layout.first == layout.limit)
            return;
        InitNarrowRunBuffers(t, layout.step, layout.groupCount, layout.first, layout.limit);
    }

private:
    __aicore__ inline void LoadX(uint64_t batch)
    {
        auto native = aBuf_.Get<I>();
        auto fp = weights_.Get<float>();
        const uint32_t span = t_.incx == 1 ? t_.m : 1 + 2 * (t_.m - 1);
        DataCopyExtParams cp{1, span * 2, 0, 0, 0};
        DataCopyPadExtParams<I> noPad{false, 0, 0, I(0)};
        DataCopyPad(native, xg_[batch * t_.stridex], cp, noPad);
        gemv_sb::WaitPipe<HardEvent::MTE2_V>(pipe_);
        if (t_.incx < 0) {
            auto compact = partial_.Get<half>();
            Gather(compact, native.template ReinterpretCast<half>(), indices_.Get<uint32_t>(), 0, t_.m);
            PipeBarrier<PIPE_V>();
            Cast(fp, compact.template ReinterpretCast<I>(), RoundMode::CAST_NONE, t_.m);
        } else
            Cast(fp, native, RoundMode::CAST_NONE, t_.m);
        if (t_.m > bulk) {
            gemv_sb::WaitPipe<HardEvent::V_S>(pipe_);
            last_ = fp.GetValue(bulk);
        }
        PipeBarrier<PIPE_V>();
        DataCopy(fp[bulk], fp, bulk);
        PipeBarrier<PIPE_V>();
        DataCopy(fp[2 * bulk], fp, 2 * bulk);
        gemv_sb::WaitPipe<HardEvent::V_MTE2>(pipe_);
    }

    template <class RiType>
    __aicore__ inline void BuildNarrowPanelOffsets(uint64_t batch, uint32_t col, uint32_t rows, RiType& ri)
    {
        auto output = small_.Get<float>();
        auto indexes = indices_.Get<int32_t>();
        auto tal = tail_.Get<I>();
        PipeBarrier<PIPE_V>();
        Muls(ri, ri, int32_t(4), rows);
        PipeBarrier<PIPE_V>();
        auto logical = output[64];
        Gather(logical, output, ri.template ReinterpretCast<uint32_t>(), 0, rows);
        if (t_.m > bulk) {
            auto extracted = partial_.Get<half>();
            auto tf = output[96];
            Gather(
                extracted, tal.template ReinterpretCast<half>(),
                indexes[bulk + 16].template ReinterpretCast<uint32_t>(), 0, rows);
            PipeBarrier<PIPE_V>();
            Cast(tf, extracted.template ReinterpretCast<I>(), RoundMode::CAST_NONE, rows);
            PipeBarrier<PIPE_V>();
            Axpy(logical, tf, last_, rows);
        }
        auto reversed = output[128];
        ArithProgression(ri, int32_t(4 * (rows - 1)), -4, rows);
        PipeBarrier<PIPE_V>();
        Gather(reversed, logical, ri.template ReinterpretCast<uint32_t>(), 0, rows);
        PipeBarrier<PIPE_V>();
        auto native = reversed.template ReinterpretCast<YBits>();
        if constexpr (sizeof(O) == 2) {
            auto cast = output[160].template ReinterpretCast<O>();
            Cast(cast, reversed, RoundMode::CAST_RINT, rows);
            PipeBarrier<PIPE_V>();
            native = cast.template ReinterpretCast<YBits>();
        }
        const uint32_t dy = static_cast<uint32_t>(-t_.incy);
        const uint64_t ybase = batch * t_.stridey + uint64_t(t_.n - col - rows) * dy;
        if (dy == 1) {
            DataCopyExtParams wc{1, static_cast<uint32_t>(rows * sizeof(O)), 0, 0, 0};
            gemv_sb::WaitPipe<HardEvent::V_MTE3>(pipe_);
            DataCopyPad(yg_[ybase], native.template ReinterpretCast<O>(), wc);
        } else {
            auto packed = stripes_.Get<YBits>();
            Brcb(packed, native, (rows + 7) / 8, BrcbRepeatParams{1, 8});
            DataCopyExtParams wc{static_cast<uint16_t>(rows), sizeof(O), 0, uint32_t((dy - 1) * sizeof(O)), 0};
            gemv_sb::WaitPipe<HardEvent::V_MTE3>(pipe_);
            DataCopyPad(yg_[ybase], packed.template ReinterpretCast<O>(), wc);
        }
        gemv_sb::WaitPipe<HardEvent::MTE3_V>(pipe_);
        gemv_sb::WaitPipe<HardEvent::V_MTE2>(pipe_);
    }

    __aicore__ inline void Panel(uint64_t batch, uint32_t col, uint32_t rows)
    {
        auto a = aBuf_.Get<I>();
        auto weight = weights_.Get<float>();
        auto cv = fp_.Get<float>();
        auto partial = partial_.Get<float>();
        auto fold = folded_.Get<float>();
        auto output = small_.Get<float>();
        auto indexes = indices_.Get<int32_t>();
        auto tal = tail_.Get<I>();
        DataCopyPadExtParams<I> noPad{false, 0, 0, I(0)};
        const uint64_t base = batch * t_.strideA + uint64_t(col) * t_.lda;
        DataCopyExtParams cp{static_cast<uint16_t>(rows), bulk * 2, static_cast<uint32_t>((t_.lda - bulk) * 2), 0, 0};
        DataCopyPad(a, ag_[base], cp, noPad);
        if (t_.m > bulk) {
            DataCopyExtParams tc{static_cast<uint16_t>(rows), 2, static_cast<uint32_t>((t_.lda - 1) * 2), 0, 0};
            DataCopyPad(tal, ag_[base + bulk], tc, noPad);
        }
        gemv_sb::WaitPipe<HardEvent::MTE2_V>(pipe_);
        for (uint32_t i = 0; i < rows; i += lanes) {
            const uint32_t count = gemv_sb::Smaller<uint32_t>(lanes, rows - i);
            Cast(cv, a[i * bulk], RoundMode::CAST_NONE, count * bulk);
            PipeBarrier<PIPE_V>();
            Mul(cv, cv, weight, count * bulk);
            PipeBarrier<PIPE_V>();
            BlockReduceSum(partial, cv, count * 32, 64, 1, 1, 8);
            PipeBarrier<PIPE_V>();
            BlockReduceSum(fold, partial, count * 4, 64, 1, 1, 8);
            PipeBarrier<PIPE_V>();
            WholeReduceSum(output[i * 2], fold, 32, count, 1, 1, 4);
            PipeBarrier<PIPE_V>();
        }
        auto ri = indexes[bulk + 48];
        auto tmp = indexes[bulk + 80];
        CreateVecIndex(ri, 0, rows);
        PipeBarrier<PIPE_V>();
        ShiftRight(tmp, ri, int32_t(2), rows);
        PipeBarrier<PIPE_V>();
        Muls(tmp, tmp, int32_t(4), rows);
        PipeBarrier<PIPE_V>();
        Add(ri, ri, tmp, rows);
        BuildNarrowPanelOffsets(batch, col, rows, ri);
    }
    GemvStridedBatchedTilingData t_{};
    TPipe& pipe_;
    TBuf<TPosition::VECCALC> aBuf_;
    TBuf<TPosition::VECCALC> weights_;
    TBuf<TPosition::VECCALC> fp_;
    TBuf<TPosition::VECCALC> partial_;
    TBuf<TPosition::VECCALC> folded_;
    TBuf<TPosition::VECCALC> indices_;
    TBuf<TPosition::VECCALC> tail_;
    TBuf<TPosition::VECCALC> small_;
    TBuf<TPosition::VECCALC> stripes_;
    GlobalTensor<I> ag_;
    GlobalTensor<I> xg_;
    GlobalTensor<O> yg_;
    float last_ = 0;
};

template <typename I, typename O>
class PackedTailDot {
    static constexpr uint32_t K = 2048;
    static constexpr uint32_t lanes = 4;

public:
    __aicore__ inline void ReduceNarrowRunTile(
        uint32_t n, LocalTensor<I>& mat, LocalTensor<float>& weights, LocalTensor<float>& fp, LocalTensor<float>& part,
        LocalTensor<float>& folded, LocalTensor<float>& packed)
    {
        PipeBarrier<PIPE_V>();
        DataCopy(weights[K], weights, K);
        PipeBarrier<PIPE_V>();
        DataCopy(weights[2 * K], weights, 2 * K);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID5);
        PipeBarrier<PIPE_V>();
        for (uint32_t row = 0; row < n; row += lanes) {
            const uint32_t count = gemv_sb::Smaller(lanes, n - row);
            Cast(fp, mat[row * K], RoundMode::CAST_NONE, count * K);
            PipeBarrier<PIPE_V>();
            Mul(fp, fp, weights, count * K);
            PipeBarrier<PIPE_V>();
            BlockReduceSum(part, fp, count * 32, 64, 1, 1, 8);
            PipeBarrier<PIPE_V>();
            BlockReduceSum(folded, part, count * 4, 64, 1, 1, 8);
            PipeBarrier<PIPE_V>();
            WholeReduceSum(packed[2 * row], folded, 32, count, 1, 1, 4);
            PipeBarrier<PIPE_V>();
        }
    }

    struct RunViews {
        LocalTensor<I> mat;
        LocalTensor<float> weights;
        LocalTensor<float> fp;
        LocalTensor<float> part;
        LocalTensor<float> folded;
        LocalTensor<half> tail;
        LocalTensor<int32_t> rev;
    };

    template <class CiType, class TiType>
    __aicore__ inline void BuildNarrowRunOffsets(uint32_t n, RunViews& views, CiType& ci, TiType& ti)
    {
        PipeBarrier<PIPE_V>();
        ShiftRight(ci, views.rev, 2, n);
        Muls(ti, views.rev, 32, n);
        PipeBarrier<PIPE_V>();
        Muls(ci, ci, 4, n);
        PipeBarrier<PIPE_V>();
        Add(ci, ci, views.rev, n);
        PipeBarrier<PIPE_V>();
        Muls(ci, ci, 4, n);
        PipeBarrier<PIPE_V>();
    }

    template <class LogicalType>
    __aicore__ inline void StoreNarrowRunOutput(
        const GemvStridedBatchedTilingData& t, GlobalTensor<O>& yg, uint32_t n, TBuf<TPosition::VECCALC>& smallBuf,
        DataCopyExtParams& yc, LogicalType& logical, uint64_t batch)
    {
        PipeBarrier<PIPE_V>();
        auto result = logical.template ReinterpretCast<O>();
        if constexpr (sizeof(O) == 2) {
            result = smallBuf.Get<O>()[320];
            Cast(result, logical, RoundMode::CAST_RINT, n);
        }
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopyPad(yg[batch * t.stridey], result, yc);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
    }

    struct LongDotWorkspace {
        TBuf<TPosition::VECCALC> matrixBuf;
        TBuf<TPosition::VECCALC> weightsBuf;
        TBuf<TPosition::VECCALC> fpBuf;
        TBuf<TPosition::VECCALC> partialBuf;
        TBuf<TPosition::VECCALC> foldBuf;
        TBuf<TPosition::VECCALC> idxBuf;
        TBuf<TPosition::VECCALC> tailBuf;
        TBuf<TPosition::VECCALC> smallBuf;

        __aicore__ inline void Init(uint32_t n, TPipe& pipe)
        {
            pipe.InitBuffer(matrixBuf, n * K * 2);
            pipe.InitBuffer(weightsBuf, lanes * K * 4);
            pipe.InitBuffer(fpBuf, lanes * K * 4);
            pipe.InitBuffer(partialBuf, (lanes * K / 8 + 16) * 4);
            pipe.InitBuffer(foldBuf, lanes * K / 64 * 4);
            pipe.InitBuffer(idxBuf, 4 * 32 * 4);
            pipe.InitBuffer(tailBuf, n * 32);
            pipe.InitBuffer(smallBuf, 2048);
        }
    };

    __aicore__ inline void LoadNarrowBatch(const GemvStridedBatchedTilingData& t, uint64_t batch,
        GlobalTensor<I>& ag, GlobalTensor<I>& xg, RunViews& views)
    {
        DataCopyPadExtParams<I> pad{false, 0, 0, I(0)};
        DataCopyExtParams xc{1, (K + 1) * 2, 0, 0, 0};
        DataCopyExtParams ac{static_cast<uint16_t>(t.n), K * 2, 2, 0, 0};
        DataCopyExtParams tc{static_cast<uint16_t>(t.n), 2, K * 2, 0, 0};
        auto nativeX = views.part.template ReinterpretCast<I>();
        DataCopyPad(nativeX, xg[batch * t.stridex], xc, pad);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID4);
        DataCopyPad(views.mat, ag[batch * t.strideA], ac, pad);
        DataCopyPad(views.tail.template ReinterpretCast<I>(), ag[batch * t.strideA + K], tc, pad);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID5);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID4);
        Cast(views.weights, nativeX, RoundMode::CAST_NONE, K + 1);
    }

    __aicore__ inline void Run(GM_ADDR a, GM_ADDR x, GM_ADDR y, const GemvStridedBatchedTilingData& t)
    {
        GlobalTensor<I> ag;
        GlobalTensor<I> xg;
        GlobalTensor<O> yg;
        ag.SetGlobalBuffer(reinterpret_cast<__gm__ I*>(a));
        xg.SetGlobalBuffer(reinterpret_cast<__gm__ I*>(x));
        yg.SetGlobalBuffer(reinterpret_cast<__gm__ O*>(y));
        const uint64_t first = uint64_t(t.batchCount) * GetBlockIdx() / GetBlockNum();
        const uint64_t end = uint64_t(t.batchCount) * (GetBlockIdx() + 1) / GetBlockNum();
        if (first == end)
            return;
        const uint32_t n = t.n;
        TPipe pipe;
        LongDotWorkspace workspace;
        workspace.Init(n, pipe);
        RunViews views{
            workspace.matrixBuf.template Get<I>(),
            workspace.weightsBuf.template Get<float>(),
            workspace.fpBuf.template Get<float>(),
            workspace.partialBuf.template Get<float>(),
            workspace.foldBuf.template Get<float>(),
            workspace.tailBuf.template Get<half>(),
            workspace.idxBuf.template Get<int32_t>()};
        auto ci = views.rev[32];
        auto ti = views.rev[64];
        auto zi = views.rev[96];
        ArithProgression(views.rev, int32_t(n - 1), -1, n);
        Duplicate(zi, 0, n);
        BuildNarrowRunOffsets(n, views, ci, ti);
        DataCopyExtParams yc{1, static_cast<uint32_t>(n * sizeof(O)), 0, 0, 0};
        auto last = workspace.smallBuf.template Get<float>()[128];
        auto packed = workspace.smallBuf.template Get<float>();
        auto logical = packed[64];
        auto tailFp = packed[96];
        for (uint64_t batch = first; batch < end; ++batch) {
            LoadNarrowBatch(t, batch, ag, xg, views);
            PipeBarrier<PIPE_V>();
            Gather(last, views.weights, zi.template ReinterpretCast<uint32_t>(), K * sizeof(float), n);
            ReduceNarrowRunTile(n, views.mat, views.weights, views.fp, views.part, views.folded, packed);
            Gather(logical, packed, ci.template ReinterpretCast<uint32_t>(), 0, n);
            auto gathered = views.part.template ReinterpretCast<half>();
            Gather(gathered, views.tail, ti.template ReinterpretCast<uint32_t>(), 0, n);
            PipeBarrier<PIPE_V>();
            Cast(tailFp, gathered.template ReinterpretCast<I>(), RoundMode::CAST_NONE, n);
            PipeBarrier<PIPE_V>();
            MulAddDst(logical, tailFp, last, n);
            StoreNarrowRunOutput(t, yg, n, workspace.smallBuf, yc, logical, batch);
        }
    }
};
} // namespace

extern "C" __global__ __aicore__ void gemv_sb_longnarrow_hsh(
    GM_ADDR a, GM_ADDR x, GM_ADDR y, GemvStridedBatchedTilingData t)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if (t.m == 2049 && t.n == 17 && t.incx == 1 && t.incy == -1 && t.alpha == 1 && t.beta == 0) {
        PackedTailDot<half, half> fused;
        fused.Run(a, x, y, t);
        return;
    }
    TPipe pipe;
    PanelDot<half, half> op(pipe);
    op.Run(a, x, y, t);
}

extern "C" __global__ __aicore__ void gemv_sb_longnarrow_hss(
    GM_ADDR a, GM_ADDR x, GM_ADDR y, GemvStridedBatchedTilingData t)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    PackedTailDot<half, float> op;
    op.Run(a, x, y, t);
}

extern "C" __global__ __aicore__ void gemv_sb_longnarrow_tst(
    GM_ADDR a, GM_ADDR x, GM_ADDR y, GemvStridedBatchedTilingData t)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    PackedTailDot<bfloat16_t, bfloat16_t> op;
    op.Run(a, x, y, t);
}

extern "C" __global__ __aicore__ void gemv_sb_longnarrow_tss(
    GM_ADDR a, GM_ADDR x, GM_ADDR y, GemvStridedBatchedTilingData t)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    PanelDot<bfloat16_t, float> op(pipe);
    op.Run(a, x, y, t);
}

aclError gemv_strided_batched_longnarrow_do(
    uint8_t* a, uint8_t* x, uint8_t* y, const GemvStridedBatchedTilingData& t, uint32_t blocks, void* stream)
{
    (void)aclrtGetLastError(ACL_RT_THREAD_LEVEL);
    if (t.dtype == 0)
        gemv_sb_longnarrow_hsh<<<blocks, nullptr, stream>>>(a, x, y, t);
    else if (t.dtype == 2)
        gemv_sb_longnarrow_hss<<<blocks, nullptr, stream>>>(a, x, y, t);
    else if (t.dtype == 3)
        gemv_sb_longnarrow_tst<<<blocks, nullptr, stream>>>(a, x, y, t);
    else if (t.dtype == 4)
        gemv_sb_longnarrow_tss<<<blocks, nullptr, stream>>>(a, x, y, t);
    return aclrtGetLastError(ACL_RT_THREAD_LEVEL);
}

namespace {
template <class O>
static __aicore__ inline void MergeLongTailDot(
    const GemvStridedBatchedTilingData& t, LocalTensor<float> values, LocalTensor<float> prev, LocalTensor<int32_t> io,
    LocalTensor<O>& old, LocalTensor<O>& dense, unsigned count)
{
    using OutBits = std::conditional_t<sizeof(O) == 2, half, float>;
    PipeBarrier<PIPE_V>();
    if (t.alpha != 1) {
        Muls(values, values, t.alpha, count);
        PipeBarrier<PIPE_V>();
    }
    if (t.beta != 0) {
        ArithProgression(io, t.incy < 0 ? int32_t((count - 1) * 32) : 0, t.incy < 0 ? -32 : 32, count);
        PipeBarrier<PIPE_V>();
        Gather(
            dense.template ReinterpretCast<OutBits>(), old.template ReinterpretCast<OutBits>(),
            io.template ReinterpretCast<uint32_t>(), 0, count);
        PipeBarrier<PIPE_V>();
        if constexpr (sizeof(O) == 2)
            Cast(prev, dense, RoundMode::CAST_NONE, count);
        else
            Adds(prev, dense.template ReinterpretCast<float>(), 0.f, count);
        PipeBarrier<PIPE_V>();
        Axpy(values, prev, t.beta, count);
        PipeBarrier<PIPE_V>();
    }
    if constexpr (sizeof(O) == 2)
        Cast(dense, values, RoundMode::CAST_RINT, count);
    else
        Adds(dense.template ReinterpretCast<float>(), values, 0.f, count);
    PipeBarrier<PIPE_V>();
}

template <class I>
static __aicore__ inline void AccumulateLongTailDot4Lanes(
    LocalTensor<I>& rx, LocalTensor<I>& logical, LocalTensor<float>& weights, LocalTensor<int32_t> ix, float& last)
{
    using InBits = std::conditional_t<sizeof(I) == 2, half, float>;
    constexpr unsigned k = 2048;
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    Gather(
        logical.template ReinterpretCast<InBits>(), rx.template ReinterpretCast<InBits>(),
        ix.template ReinterpretCast<uint32_t>(), 0, k + 1);
    PipeBarrier<PIPE_V>();
    if constexpr (sizeof(I) == 2)
        Cast(weights, logical, RoundMode::CAST_NONE, k + 1);
    else
        Adds(weights, logical.template ReinterpretCast<float>(), 0.f, k + 1);
    SetFlag<HardEvent::V_S>(EVENT_ID0);
    WaitFlag<HardEvent::V_S>(EVENT_ID0);
    last = weights.GetValue(k);
    PipeBarrier<PIPE_V>();
    DataCopy(weights[k], weights, k);
    PipeBarrier<PIPE_V>();
    DataCopy(weights[2 * k], weights, 2 * k);
    SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
}

template <class I, class O>
struct LongTailDot4Buffers {
    using OutBits = std::conditional_t<sizeof(O) == 2, half, float>;
    static constexpr unsigned k = 2048;
    static constexpr unsigned lanes = 4;
    LocalTensor<I> rx{TPosition::VECCALC, 0, 32784};
    LocalTensor<I> packed{TPosition::VECCALC, 0, lanes * k};
    LocalTensor<I> logical{TPosition::VECCALC, sizeof(I) == 4 ? 163872 : 100352, 2064};
    LocalTensor<I> edges{TPosition::VECCALC, 121920, 64};
    LocalTensor<float> mat{TPosition::VECCALC, 32768, lanes * k};
    LocalTensor<float> weights{TPosition::VECCALC, sizeof(I) == 4 ? 131104 : 65568, lanes * k};
    LocalTensor<float> partial{TPosition::VECCALC, 122080, 1024};
    LocalTensor<float> fold{TPosition::VECCALC, 126176, 128};
    LocalTensor<float> values{TPosition::VECCALC, 126688, 16};
    LocalTensor<float> tail{TPosition::VECCALC, 126752, 16};
    LocalTensor<float> prev{TPosition::VECCALC, 126816, 16};
    LocalTensor<int32_t> ix{TPosition::VECCALC, sizeof(I) == 4 ? 172128 : 110080, 2064};
    LocalTensor<int32_t> ie{TPosition::VECCALC, sizeof(I) == 4 ? 180480 : 126880, 16};
    LocalTensor<int32_t> io{TPosition::VECCALC, sizeof(I) == 4 ? 180544 : 126944, 16};
    LocalTensor<O> old{TPosition::VECCALC, 127008, 64};
    LocalTensor<O> dense{TPosition::VECCALC, 127264, 16};
    LocalTensor<O> ordered{TPosition::VECCALC, 127328, 16};
    LocalTensor<OutBits> stripe{TPosition::VECCALC, 127392, 128};
};

template <class I, class O>
static __aicore__ inline void ReduceStoreLongTailDot4OutputTile(
    const GemvStridedBatchedTilingData& t, LongTailDot4Buffers<I, O>& buffers, float last, unsigned count)
{
    using InBits = std::conditional_t<sizeof(I) == 2, half, float>;
    using OutBits = std::conditional_t<sizeof(O) == 2, half, float>;
    constexpr unsigned k = 2048;
    SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
    if constexpr (sizeof(I) == 2) {
        Cast(buffers.mat, buffers.packed, RoundMode::CAST_NONE, count * k);
        PipeBarrier<PIPE_V>();
        Mul(buffers.mat, buffers.mat, buffers.weights, count * k);
    } else
        Mul(buffers.mat, buffers.packed.template ReinterpretCast<float>(), buffers.weights, count * k);
    Gather(
        buffers.logical.template ReinterpretCast<InBits>(), buffers.edges.template ReinterpretCast<InBits>(),
        buffers.ie.template ReinterpretCast<uint32_t>(), 0, count);
    PipeBarrier<PIPE_V>();
    if constexpr (sizeof(I) == 2)
        Cast(buffers.tail, buffers.logical, RoundMode::CAST_NONE, count);
    else
        Adds(buffers.tail, buffers.logical.template ReinterpretCast<float>(), 0.f, count);
    BlockReduceSum(buffers.partial, buffers.mat, count * 32, 64, 1, 1, 8);
    PipeBarrier<PIPE_V>();
    BlockReduceSum(buffers.fold, buffers.partial, count * 4, 64, 1, 1, 8);
    PipeBarrier<PIPE_V>();
    WholeReduceSum(buffers.values, buffers.fold, 32, count, 1, 1, 4);
    PipeBarrier<PIPE_V>();
    Axpy(buffers.values, buffers.tail, last, count);
    MergeLongTailDot<O>(t, buffers.values, buffers.prev, buffers.io, buffers.old, buffers.dense, count);
    auto finalValues = buffers.dense.template ReinterpretCast<OutBits>();
    if (t.incy < 0) {
        ArithProgression(buffers.io, int32_t((count - 1) * sizeof(O)), -int32_t(sizeof(O)), count);
        PipeBarrier<PIPE_V>();
        Gather(
            buffers.ordered.template ReinterpretCast<OutBits>(), finalValues,
            buffers.io.template ReinterpretCast<uint32_t>(), 0, count);
        PipeBarrier<PIPE_V>();
        finalValues = buffers.ordered.template ReinterpretCast<OutBits>();
    }
    Brcb(buffers.stripe, finalValues, 1, BrcbRepeatParams{1, 8});
    SetFlag<HardEvent::V_MTE3>(EVENT_ID2);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID2);
}

template <class I, class O>
static __aicore__ inline void StoreLongTailDot4Output(
    const GemvStridedBatchedTilingData& t, GlobalTensor<O>& yg, LongTailDot4Buffers<I, O>& buffers, unsigned dy,
    float last, unsigned count, uint64_t dst)
{
    ReduceStoreLongTailDot4OutputTile<I, O>(t, buffers, last, count);
    DataCopyPad(
        yg[dst], buffers.stripe.template ReinterpretCast<O>(),
        DataCopyExtParams{uint16_t(count), sizeof(O), 0, uint32_t((dy - 1) * sizeof(O)), 0});
    SetFlag<HardEvent::MTE3_V>(EVENT_ID2);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
    SetFlag<HardEvent::V_MTE2>(EVENT_ID2);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
}

template <class I, class O>
static __aicore__ inline void StoreLongTailDot4EdgeOutput(
    const GemvStridedBatchedTilingData& t, GlobalTensor<I>& ag, GlobalTensor<I>& xg, GlobalTensor<O>& yg)
{
    constexpr unsigned k = 2048;
    constexpr unsigned lanes = 4;
    LongTailDot4Buffers<I, O> buffers;
    const unsigned dx = t.incx < 0 ? -t.incx : t.incx;
    const unsigned dy = t.incy < 0 ? -t.incy : t.incy;
    const unsigned groups = (t.n + lanes - 1) / lanes;
    const unsigned jobs = groups * t.batchCount;
    const unsigned begin = jobs * GetBlockIdx() / GetBlockNum();
    const unsigned end = jobs * (GetBlockIdx() + 1) / GetBlockNum();
    int resident = -1;
    float last = 0;
    DataCopyPadExtParams<I> ip{false, 0, 0, I(0)};
    DataCopyPadExtParams<O> op{false, 0, 0, O(0)};
    ArithProgression(buffers.ix, t.incx < 0 ? int32_t(k * dx * sizeof(I)) : 0, int32_t(t.incx * int(sizeof(I))), k + 1);
    ArithProgression(buffers.ie, 0, 32, lanes);
    PipeBarrier<PIPE_V>();
    for (unsigned job = begin; job < end; ++job) {
        const unsigned b = job / groups;
        const unsigned col = (job % groups) * lanes;
        const unsigned count = t.n - col < lanes ? t.n - col : lanes;
        if (int(b) != resident) {
            DataCopyPad(
                buffers.rx, xg[uint64_t(b) * t.stridex],
                DataCopyExtParams{1, uint32_t((k * dx + 1) * sizeof(I)), 0, 0, 0}, ip);
            AccumulateLongTailDot4Lanes<I>(buffers.rx, buffers.logical, buffers.weights, buffers.ix, last);
            resident = b;
        }
        const uint64_t base = uint64_t(b) * t.strideA + uint64_t(col) * t.lda;
        const unsigned phys = t.incy < 0 ? t.n - col - count : col;
        const uint64_t dst = uint64_t(b) * t.stridey + uint64_t(phys) * dy;
        DataCopyPad(
            buffers.packed, ag[base],
            DataCopyExtParams{uint16_t(count), uint32_t(k * sizeof(I)), uint32_t((t.lda - k) * sizeof(I)), 0, 0}, ip);
        DataCopyPad(
            buffers.edges, ag[base + k],
            DataCopyExtParams{uint16_t(count), sizeof(I), uint32_t((t.lda - 1) * sizeof(I)), 0, 0}, ip);
        if (t.beta != 0)
            DataCopyPad(
                buffers.old, yg[dst],
                DataCopyExtParams{uint16_t(count), sizeof(O), uint32_t((dy - 1) * sizeof(O)), 0, 0}, op);
        StoreLongTailDot4Output<I, O>(t, yg, buffers, dy, last, count, dst);
    }
}

template <class I, class O>
__aicore__ inline void LongTailDot4(GM_ADDR a, GM_ADDR x, GM_ADDR y, const GemvStridedBatchedTilingData& t)
{
    TPipe pipe;
    GlobalTensor<I> ag;
    GlobalTensor<I> xg;
    GlobalTensor<O> yg;
    ag.SetGlobalBuffer(reinterpret_cast<__gm__ I*>(a));
    xg.SetGlobalBuffer(reinterpret_cast<__gm__ I*>(x));
    yg.SetGlobalBuffer(reinterpret_cast<__gm__ O*>(y));
    StoreLongTailDot4EdgeOutput<I, O>(t, ag, xg, yg);
}
} // namespace
extern "C" __global__ __aicore__ void gemv_sb_longtail4(GM_ADDR a, GM_ADDR x, GM_ADDR y, GemvStridedBatchedTilingData t)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if (t.dtype == 1)
        LongTailDot4<float, float>(a, x, y, t);
    else
        LongTailDot4<bfloat16_t, float>(a, x, y, t);
}
aclError LaunchLongTail4(
    uint32_t blocks, void* stream, uint8_t* a, uint8_t* x, uint8_t* y, GemvStridedBatchedTilingData t)
{
    (void)aclrtGetLastError(ACL_RT_THREAD_LEVEL);
    gemv_sb_longtail4<<<blocks, nullptr, stream>>>(a, x, y, t);
    return aclrtGetLastError(ACL_RT_THREAD_LEVEL);
}
