/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// Cube matrix-vector kernels and their vector packing and writeback stages.
#include <cstdint>
#include <type_traits>
#include "kernel_operator.h"
#include "lib/matmul_intf.h"
#include "gemv_sb_device.h"
#include "gemv_strided_batched_kernel.h"

using namespace gemv_sb::device;

namespace {
using namespace matmul;
template <typename T>
using Dense = MatmulType<TPosition::GM, CubeFormat::ND, T>;
constexpr MatmulShapeParams PANEL_SHAPE{16, 1040, 8192, 16, 512, 32};
constexpr MatmulFuncParams PANEL_FUNC{false, false, false, false, 0, IterateOrder::UNDEF, ScheduleType::INNER_PRODUCT,
                                      true,  true};
constexpr MatmulBiasParams PANEL_BIAS{false};
constexpr auto PANEL_CONFIG = GetMMConfig<MatmulConfigMode::CONFIG_NORM>(PANEL_SHAPE, PANEL_FUNC, PANEL_BIAS);

constexpr MatmulShapeParams NARROW_SHAPE{16, 256, 8192, 16, 64, 128};
constexpr MatmulShapeParams SHALLOW_SHAPE{16, 2064, 256, 16, 256, 64};
constexpr auto NARROW_CONFIG = GetMMConfig<MatmulConfigMode::CONFIG_NORM>(NARROW_SHAPE, PANEL_FUNC, PANEL_BIAS);
constexpr auto SHALLOW_CONFIG = GetMMConfig<MatmulConfigMode::CONFIG_NORM>(SHALLOW_SHAPE, PANEL_FUNC, PANEL_BIAS);
template <typename I, typename O, int shape>
constexpr auto panelPlan = GetMatmulApiTiling<Dense<I>, Dense<I>, Dense<O>, Dense<float>>(
    shape == 1 ? NARROW_CONFIG : (shape == 2 ? SHALLOW_CONFIG : PANEL_CONFIG));

template <typename I, typename O, int shape>
__aicore__ inline void CubeShape(GM_ADDR a, GM_ADDR x, GM_ADDR y, const GemvStridedBatchedTilingData& t)
{
    TPipe pipe;
    MatmulImpl<Dense<I>, Dense<I>, Dense<O>, Dense<float>, panelPlan<I, O, shape>> mm;
    mm.SetSubBlockIdx(0);
    mm.Init(static_cast<const TCubeTiling*>(nullptr), &pipe);
    mm.DisableBias();

    const uint32_t slices = (t.m + t.cubeWidth - 1) / t.cubeWidth;
    for (uint64_t job = GetBlockIdx(); job < uint64_t(slices) * t.batchCount * t.cubeSplits; job += GetBlockNum()) {
        const int64_t b = (job / t.cubeSplits) / slices;
        const uint32_t split = job % t.cubeSplits;
        const uint32_t start = split * t.cubeK;
        const uint32_t inner = t.n - start < t.cubeK ? t.n - start : t.cubeK;
        const uint32_t first = ((job / t.cubeSplits) % slices) * t.cubeWidth;
        const uint32_t width = t.m - first < t.cubeWidth ? t.m - first : t.cubeWidth;
        GlobalTensor<I> lhs;
        GlobalTensor<I> rhs;
        GlobalTensor<O> out;
        lhs.SetGlobalBuffer(
            reinterpret_cast<__gm__ I*>(x) + b * (t.vectorPitch ? t.vectorPitch : t.stridex) + start, inner);
        rhs.SetGlobalBuffer(
            reinterpret_cast<__gm__ I*>(a) + b * t.strideA + uint64_t(start) * t.lda + first,
            uint64_t(inner - 1) * t.lda + width);
        const uint64_t outBase =
            t.tempPitch ? (uint64_t(b) * t.cubeSplits + split) * t.tempPitch : uint64_t(b) * t.stridey;
        out.SetGlobalBuffer(reinterpret_cast<__gm__ O*>(y) + outBase + first, width);
        mm.SetOrgShape(1, t.lda, inner, inner, t.m);
        mm.SetSingleShape(1, width, inner);
        mm.SetTensorA(lhs, false);
        mm.SetTensorB(rhs, false);
        mm.IterateAll(out, 0);
    }
    mm.End();
}
template <typename T>
using MatrixT = MatmulType<TPosition::GM, CubeFormat::ND, T, true>;
constexpr MatmulShapeParams COLUMN_SHAPE{128, 16, 4096, 64, 16, 128};
constexpr auto COLUMN_CONFIG = GetMMConfig<MatmulConfigMode::CONFIG_NORM>(COLUMN_SHAPE, PANEL_FUNC, PANEL_BIAS);
template <typename I>
constexpr auto columnPlan = GetMatmulApiTiling<Dense<I>, MatrixT<I>, Dense<float>, Dense<float>>(COLUMN_CONFIG);

template <typename I>
__aicore__ inline void ColumnCube(GM_ADDR a, GM_ADDR x, GM_ADDR y, const GemvStridedBatchedTilingData& t)
{
    TPipe pipe;
    MatmulImpl<Dense<I>, MatrixT<I>, Dense<float>, Dense<float>, columnPlan<I>> mm;
    mm.SetSubBlockIdx(0);
    mm.Init(static_cast<const TCubeTiling*>(nullptr), &pipe);
    mm.DisableBias();
    const uint32_t groups = (t.n + t.cubeWidth - 1) / t.cubeWidth;
    for (uint64_t job = GetBlockIdx(); job < uint64_t(t.batchCount) * groups; job += GetBlockNum()) {
        const uint64_t batch = job / groups;
        const uint32_t first = (job % groups) * t.cubeWidth;
        const uint32_t rows = t.n - first < t.cubeWidth ? t.n - first : t.cubeWidth;
        GlobalTensor<I> mat;
        GlobalTensor<I> vec;
        GlobalTensor<float> out;
        mat.SetGlobalBuffer(
            reinterpret_cast<__gm__ I*>(a) + batch * t.strideA + uint64_t(first) * t.lda,
            uint64_t(rows - 1) * t.lda + t.m);
        vec.SetGlobalBuffer(reinterpret_cast<__gm__ I*>(x) + batch * (t.vectorPitch ? t.vectorPitch : t.stridex), t.m);
        out.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(y) + batch * t.tempPitch + uint64_t(first) * 8, rows * 8);
        mm.SetOrgShape(rows, 1, t.lda, t.m, 8);
        mm.SetSingleShape(rows, 1, t.m);
        mm.SetTensorA(mat, false);
        mm.SetTensorB(vec, true);
        mm.IterateAll(out, 0);
    }
    mm.End();
}
template <typename I, typename O>
__aicore__ inline void CubeNormal(GM_ADDR a, GM_ADDR x, GM_ADDR y, const GemvStridedBatchedTilingData& t)
{
    if (t.trans)
        ColumnCube<I>(a, x, y, t);
    else if (t.m <= 256)
        CubeShape<I, O, 1>(a, x, y, t);
    else if (t.n <= 256)
        CubeShape<I, O, 2>(a, x, y, t);
    else
        CubeShape<I, O, 0>(a, x, y, t);
}

} // namespace

template <typename O>
static __aicore__ inline void StoreTallCubeAccumulator(
    uint32_t m, uint32_t mpad, uint32_t b, LocalTensor<float> accum, GlobalTensor<O>& yy)
{
    SetFlag<HardEvent::M_FIX>(EVENT_ID0);
    WaitFlag<HardEvent::M_FIX>(EVENT_ID0);
    FixpipeParamsV220 fx{uint16_t(m), 1, 16, mpad, false};
    if constexpr (std::is_same_v<O, half>)
        fx.quantPre = QuantMode_t::F322F16;
    if constexpr (std::is_same_v<O, bfloat16_t>)
        fx.quantPre = QuantMode_t::F322BF16;
    Fixpipe(yy[uint64_t(b) * mpad], accum, fx);
    CrossCoreSetFlag<2, PIPE_FIX>(8);
}

struct TallStageCubeLayout {
    uint32_t m;
    uint32_t k;
    uint32_t mpad;
    uint32_t slab;
    uint32_t tiles;
    uint32_t b;
};

static __aicore__ inline TallStageCubeLayout MakeTallStageCubeLayout(const GemvStridedBatchedTilingData & t)
{
    const uint32_t m = t.m;
    const uint32_t k = t.n;
    const uint32_t mpad = (m + 15) / 16 * 16;
    const uint32_t slab = 16 * mpad;
    const uint32_t tiles = k / 16;
    const uint32_t b = GetBlockIdx();
    return {m, k, mpad, slab, tiles, b};
}

template <typename I, class LayoutType>
static __aicore__ inline void ComputeTallStageCubeCubeTile(
    LayoutType& layout, LocalTensor<I>& l1, LocalTensor<I>& l1x, LocalTensor<I>& l0a, LocalTensor<I>& l0b,
    LoadData2DParams& la, LoadData2DParams& lb, uint32_t j)
{
    const uint32_t slot = j % 2;
    if (!j)
        WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
    else
        WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_MTE1>(event_t(slot));
    LoadData(l0a, l1x[j * 256], la);
    LoadData(l0b, l1[slot * layout.slab], lb);
    if (j + 2 < layout.tiles)
        SetFlag<HardEvent::MTE1_MTE2>(event_t(slot));
    SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
    WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
}

template <typename I, typename O>
__aicore__ inline void TallStageCube(GM_ADDR ma, GM_ADDR scratch, const GemvStridedBatchedTilingData& t)
{
    const auto layout = MakeTallStageCubeLayout(t);
    LocalTensor<I> l1(TPosition::B1, 0, 2 * layout.slab);
    LocalTensor<I> l1x(TPosition::A1, 256 * 1024, 16 * layout.k);
    LocalTensor<I> l0a(TPosition::A2, 0, 256);
    LocalTensor<I> l0b(TPosition::B2, 0, layout.slab);
    LocalTensor<float> accum(TPosition::CO1, 0, layout.mpad * 16);
    GlobalTensor<I> a;
    GlobalTensor<I> x;
    GlobalTensor<O> yy;
    a.SetGlobalBuffer(reinterpret_cast<__gm__ I*>(ma));
    x.SetGlobalBuffer(reinterpret_cast<__gm__ I*>(scratch));
    yy.SetGlobalBuffer(reinterpret_cast<__gm__ O*>(scratch + uint64_t(t.batchCount) * layout.k * sizeof(I)));
    Nd2NzParams cp{1, 16, uint16_t(layout.m), 0, uint16_t(layout.m), 16, 1, 0};
    LoadData2DParams la{};
    LoadData2DParams lb{};
    la.srcStride = 1;
    la.repeatTimes = 1;
    lb.srcStride = 1;
    lb.repeatTimes = layout.mpad / 16;
    lb.ifTranspose = true;
    for (uint32_t wave = 0; wave <= layout.tiles; ++wave) {
        if (wave < layout.tiles) {
            const uint32_t slot = wave % 2;
            if (wave >= 2)
                WaitFlag<HardEvent::MTE1_MTE2>(event_t(slot));
            DataCopy(l1[slot * layout.slab], a[uint64_t(layout.b) * t.strideA + uint64_t(wave) * 16 * layout.m], cp);
            SetFlag<HardEvent::MTE2_MTE1>(event_t(slot));
        }
        if (!wave) {
            CrossCoreWaitFlag<2>(4);
            Nd2NzParams cx{1, 1, uint16_t(layout.k), 0, uint16_t(layout.k), 16, 1, 0};
            DataCopy(l1x, x[uint64_t(layout.b) * layout.k], cx);
            SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
            continue;
        }
        const uint32_t j = wave - 1;
        ComputeTallStageCubeCubeTile<I>(layout, l1, l1x, l0a, l0b, la, lb, j);
        MmadParams mm{16, uint16_t(layout.m), 16, 0, false, j == 0};
        Mmad(accum, l0a, l0b, mm);
        if (j + 1 < layout.tiles)
            SetFlag<HardEvent::M_MTE1>(EVENT_ID0);
    }
    StoreTallCubeAccumulator<O>(layout.m, layout.mpad, layout.b, accum, yy);
}
template <typename O, class HposType, class IdxType>
static __aicore__ inline void BuildTallVectorMap(uint32_t cap, LocalTensor<int32_t>& p, HposType& hpos, IdxType& idx)
{
    ArithProgression(p, 0, 1, cap);
    PipeBarrier<PIPE_V>();
    ShiftRight(hpos, p, 1, cap);
    Muls(idx, p, int32_t(sizeof(O)), cap);
    PipeBarrier<PIPE_V>();
    Adds(hpos, hpos, int32_t(cap), cap);
    PipeBarrier<PIPE_V>();
    Muls(hpos, hpos, int32_t(sizeof(O)), cap);
    PipeBarrier<PIPE_V>();
    uint64_t even[2] = {0x5555555555555555ULL, 0};
    Adds(idx, hpos, int32_t(0), even, cap / 64, UnaryRepeatParams{1, 1, 8, 8});
    PipeBarrier<PIPE_V>();
    CrossCoreWaitFlag<2>(8);
}

struct TallStageVectorLayout {
    uint32_t b;
    uint32_t k;
    uint32_t mpad;
    uint32_t startX;
    uint32_t partX;
    uint32_t xwords;
    uint32_t first;
    uint32_t count;
    uint32_t words;
    uint32_t cap;
};

static __aicore__ inline TallStageVectorLayout MakeTallStageVectorLayout(const GemvStridedBatchedTilingData & t)
{
    const uint32_t b = GetBlockIdx() / 2;
    const uint32_t lane = GetSubBlockIdx();
    const uint32_t k = t.n;
    const uint32_t m = t.m;
    const uint32_t mpad = (m + 15) / 16 * 16;
    const uint32_t h = k / 2;
    const uint32_t startX = lane * h;
    const uint32_t partX = lane ? k - h : h;
    const uint32_t xwords = (partX - 1) * t.incx + 1;
    const uint32_t halfRows = (mpad / 32 + int(mpad % 32 != 0)) * 16;
    const uint32_t first = lane * halfRows;
    const uint32_t count = m - first < halfRows ? m - first : halfRows;
    const uint32_t words = 2 * count - 1;
    const uint32_t cap = (words + 63) / 64 * 64;
    return {b, k, mpad, startX, partX, xwords, first, count, words, cap};
}

template <typename I, typename O, class LayoutType>
static __aicore__ inline void BuildTallStageVectorOffsets(
    const GemvStridedBatchedTilingData& t, LayoutType& layout, TPipe& pipe,
    LocalTensor<std::conditional_t<sizeof(O) == 2, half, float>>& old, LocalTensor<int32_t>& p, LocalTensor<I>& packed,
    GlobalTensor<I>& x, GlobalTensor<I>& px)
{
    using IBits = half;
    DataCopyPad(
        old.template ReinterpretCast<I>(), x[uint64_t(layout.b) * t.stridex + uint64_t(layout.startX) * t.incx],
        DataCopyExtParams{1, uint32_t(layout.xwords * sizeof(I)), 0, 0, 0},
        DataCopyPadExtParams<I>{false, 0, 0, static_cast<I>(0)});
    ArithProgression(p, 0, int32_t(t.incx * sizeof(I)), layout.partX);
    PipeBarrier<PIPE_V>();
    gemv_sb::WaitPipe<HardEvent::MTE2_V>(pipe);
    Gather(
        packed.template ReinterpretCast<IBits>(), old.template ReinterpretCast<IBits>(),
        p.template ReinterpretCast<uint32_t>(), 0, layout.partX);
    gemv_sb::WaitPipe<HardEvent::V_MTE3>(pipe);
    DataCopyPad(
        px[uint64_t(layout.b) * layout.k + layout.startX], packed,
        DataCopyExtParams{1, uint32_t(layout.partX * sizeof(I)), 0, 0, 0});
    CrossCoreSetFlag<2, PIPE_MTE3>(4);
    gemv_sb::WaitPipe<HardEvent::V_MTE2>(pipe);
}

template <typename I, typename O>
__aicore__ inline void TallStageVector(GM_ADDR ve, GM_ADDR yy, GM_ADDR scratch, const GemvStridedBatchedTilingData& t)
{
    const auto layout = MakeTallStageVectorLayout(t);
    using OBits = std::conditional_t<sizeof(O) == 2, half, float>;
    TPipe pipe;
    TBuf<TPosition::VECCALC> oldBuffer;
    TBuf<TPosition::VECCALC> indexBuffer;
    TBuf<TPosition::VECCALC> outputBuffer;
    pipe.InitBuffer(oldBuffer, (layout.cap + layout.count + 64) * sizeof(O));
    pipe.InitBuffer(indexBuffer, 3 * layout.cap * 4);
    pipe.InitBuffer(outputBuffer, layout.cap * sizeof(O));
    auto old = oldBuffer.Get<OBits>();
    auto out = outputBuffer.Get<OBits>();
    auto p = indexBuffer.Get<int32_t>();
    auto hpos = p[layout.cap];
    auto idx = p[2 * layout.cap];
    auto packed = out.template ReinterpretCast<I>();
    GlobalTensor<I> x;
    GlobalTensor<I> px;
    GlobalTensor<O> y;
    GlobalTensor<O> res;
    x.SetGlobalBuffer(reinterpret_cast<__gm__ I*>(ve));
    px.SetGlobalBuffer(reinterpret_cast<__gm__ I*>(scratch));
    res.SetGlobalBuffer(reinterpret_cast<__gm__ O*>(scratch + uint64_t(t.batchCount) * layout.k * sizeof(I)));
    y.SetGlobalBuffer(reinterpret_cast<__gm__ O*>(yy));
    BuildTallStageVectorOffsets<I, O>(t, layout, pipe, old, p, packed, x, px);
    DataCopyPad(
        old.template ReinterpretCast<O>(), y[uint64_t(layout.b) * t.stridey + uint64_t(layout.first) * 2],
        DataCopyExtParams{1, uint32_t(layout.words * sizeof(O)), 0, 0, 0},
        DataCopyPadExtParams<O>{false, 0, 0, static_cast<O>(0)});
    BuildTallVectorMap<O>(layout.cap, p, hpos, idx);
    DataCopyPad(
        old[layout.cap].template ReinterpretCast<O>(), res[uint64_t(layout.b) * layout.mpad + layout.first],
        DataCopyExtParams{1, uint32_t(layout.count * sizeof(O)), 0, 0, 0},
        DataCopyPadExtParams<O>{false, 0, 0, static_cast<O>(0)});
    gemv_sb::WaitPipe<HardEvent::MTE2_V>(pipe);
    gemv_sb::WaitPipe<HardEvent::MTE3_V>(pipe);
    Gather(out, old, idx.template ReinterpretCast<uint32_t>(), 0, layout.words);
    gemv_sb::WaitPipe<HardEvent::V_MTE3>(pipe);
    DataCopyPad(
        y[uint64_t(layout.b) * t.stridey + uint64_t(layout.first) * 2], out.template ReinterpretCast<O>(),
        DataCopyExtParams{1, uint32_t(layout.words * sizeof(O)), 0, 0, 0});
}
extern "C" __schedmode__(1) __global__ __aicore__
    __mix__(1, 2) void gemv_sb_tall_staged(GM_ADDR a, GM_ADDR x, GM_ADDR y, GM_ADDR ws, GemvStridedBatchedTilingData t)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    if ASCEND_IS_AIC {
        if (t.dtype == 0)
            TallStageCube<half, half>(a, ws, t);
        else if (t.dtype == 2)
            TallStageCube<half, float>(a, ws, t);
        else if (t.dtype == 3)
            TallStageCube<bfloat16_t, bfloat16_t>(a, ws, t);
        else
            TallStageCube<bfloat16_t, float>(a, ws, t);
    }
    if ASCEND_IS_AIV {
        if (t.dtype == 0)
            TallStageVector<half, half>(x, y, ws, t);
        else if (t.dtype == 2)
            TallStageVector<half, float>(x, y, ws, t);
        else if (t.dtype == 3)
            TallStageVector<bfloat16_t, bfloat16_t>(x, y, ws, t);
        else
            TallStageVector<bfloat16_t, float>(x, y, ws, t);
    }
}
struct ManualNarrowColumnLayout {
    uint32_t k;
    uint32_t kp;
    uint32_t sa;
    uint32_t sb;
};

static __aicore__ inline ManualNarrowColumnLayout MakeManualNarrowColumnLayout(
    const GemvStridedBatchedTilingData& t, const uint32_t m, const uint32_t fractal)
{
    const uint32_t k = t.n;
    const uint32_t kp = (k + 15) / 16 * 16;
    const uint32_t sa = m * kp;
    const uint32_t sb = fractal * kp;
    return {k, kp, sa, sb};
}

struct ManualNarrowColumnPartition {
    uint32_t lo;
    uint32_t hi;
    uint32_t length;
    uint32_t groups;
};

static __aicore__ inline ManualNarrowColumnPartition MakeManualNarrowColumnPartition(
    const GemvStridedBatchedTilingData& t)
{
    const uint32_t lo = uint64_t(GetBlockIdx()) * t.batchCount / GetBlockNum();
    const uint32_t hi = uint64_t(GetBlockIdx() + 1) * t.batchCount / GetBlockNum();
    const uint32_t length = hi - lo;
    const uint32_t groups = (length + 1) / 2;
    return {lo, hi, length, groups};
}

template <typename I, class LayoutType, class PartitioningType>
static __aicore__ inline void CopyManualNarrowColumnTile(
    const GemvStridedBatchedTilingData& t, LayoutType& layout, LocalTensor<I>& l1a, LocalTensor<I>& l1b,
    GlobalTensor<I>& a, GlobalTensor<I>& x, PartitioningType& partitioning, uint32_t wave)
{
    constexpr uint32_t m = 32;
    if (wave < partitioning.groups) {
        const uint32_t slot = wave % 2;
        const uint32_t b = partitioning.lo + 2 * wave;
        const uint32_t cnt = (partitioning.hi - b < 2 ? partitioning.hi - b : 2);
        if (wave >= 2)
            WaitFlag<HardEvent::MTE1_MTE2>(event_t(slot));
        Nd2NzParams ca{uint16_t(cnt), uint16_t(layout.k),  uint16_t(m), uint16_t(t.strideA),
                       uint16_t(m),   uint16_t(layout.kp), 1,           uint16_t(layout.sa)};
        Nd2NzParams cx{uint16_t(cnt),      1, uint16_t(layout.k), uint16_t(t.stridex), uint16_t(layout.k), 16, 1,
                       uint16_t(layout.sb)};
        DataCopy(l1a[slot * 2 * layout.sa], a[uint64_t(b) * t.strideA], ca);
        DataCopy(l1b[slot * 2 * layout.sb], x[uint64_t(b) * t.stridex], cx);
        SetFlag<HardEvent::MTE2_MTE1>(event_t(slot));
    }
}

template <typename I>
static __aicore__ inline void ComputeManualNarrowColumnCubeTile(
    LocalTensor<I>& l0a, LocalTensor<I>& l0b, LocalTensor<float>& l0c, MmadParams& mm,
    const ManualNarrowColumnPartition& partitioning, uint32_t index)
{
    constexpr uint32_t m = 32;
    constexpr uint32_t fractal = 16;
    SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
    WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
    if (index >= 2)
        WaitFlag<HardEvent::FIX_M>(event_t(index % 2));
    Mmad(l0c[(index % 2) * m * fractal], l0a, l0b, mm);
    if (index + 1 < partitioning.length)
        SetFlag<HardEvent::M_MTE1>(EVENT_ID0);
    SetFlag<HardEvent::M_FIX>(EVENT_ID0);
    WaitFlag<HardEvent::M_FIX>(EVENT_ID0);
}

static __aicore__ inline LoadData2DParams MakeNarrowOperandLoad(uint32_t elements, bool transpose)
{
    LoadData2DParams load{};
    load.srcStride = 1;
    load.repeatTimes = elements / 256;
    load.ifTranspose = transpose;
    return load;
}

template <typename I, typename O>
__aicore__ inline void ManualNarrowColumn(
    GM_ADDR matrix, GM_ADDR vector, GM_ADDR dst, const GemvStridedBatchedTilingData& t)
{
    constexpr uint32_t m = 32;
    constexpr uint32_t batchGroup = 2;
    constexpr uint32_t fractal = 16;
    const auto layout = MakeManualNarrowColumnLayout(t, m, fractal);
    LocalTensor<I> l1a(TPosition::A1, 0, 2 * batchGroup * layout.sa);
    LocalTensor<I> l1b(TPosition::B1, 256 * 1024, 2 * batchGroup * layout.sb);
    LocalTensor<I> l0a(TPosition::A2, 0, layout.sa);
    LocalTensor<I> l0b(TPosition::B2, 0, layout.sb);
    LocalTensor<float> l0c(TPosition::CO1, 0, 2 * m * fractal);
    GlobalTensor<I> a;
    GlobalTensor<I> x;
    GlobalTensor<O> y;
    a.SetGlobalBuffer(reinterpret_cast<__gm__ I*>(matrix));
    x.SetGlobalBuffer(reinterpret_cast<__gm__ I*>(vector));
    y.SetGlobalBuffer(reinterpret_cast<__gm__ O*>(dst));
    const auto la = MakeNarrowOperandLoad(layout.sa, (t.cubeSplits & 1) != 0);
    const auto lb = MakeNarrowOperandLoad(layout.sb, (t.cubeSplits & 2) != 0);
    MmadParams mm{uint16_t(m), 1, uint16_t(layout.k), 0, false, true};
    FixpipeParamsV220 out{1, uint16_t(m), uint16_t(m), uint32_t(t.incy), false};
    if constexpr (std::is_same_v<O, half>)
        out.quantPre = QuantMode_t::F322F16;
    if constexpr (std::is_same_v<O, bfloat16_t>)
        out.quantPre = QuantMode_t::F322BF16;
    const auto partitioning = MakeManualNarrowColumnPartition(t);
    for (uint32_t wave = 0; wave <= partitioning.groups; ++wave) {
        CopyManualNarrowColumnTile<I>(t, layout, l1a, l1b, a, x, partitioning, wave);
        if (wave == 0)
            continue;
        const uint32_t seq = wave - 1;
        const uint32_t slot = seq % 2;
        const uint32_t b = partitioning.lo + 2 * seq;
        const uint32_t cnt = partitioning.hi - b < 2 ? partitioning.hi - b : 2;
        WaitFlag<HardEvent::MTE2_MTE1>(event_t(slot));
        for (uint32_t j = 0; j < cnt; ++j) {
            const uint32_t index = 2 * seq + j;
            const uint32_t bank = slot * 2 + j;
            if (index)
                WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
            LoadData(l0a, l1a[bank * layout.sa], la);
            LoadData(l0b, l1b[bank * layout.sb], lb);
            if (j + 1 == cnt && seq + 2 < partitioning.groups)
                SetFlag<HardEvent::MTE1_MTE2>(event_t(slot));
            ComputeManualNarrowColumnCubeTile<I>(l0a, l0b, l0c, mm, partitioning, index);
            Fixpipe(y[uint64_t(b + j) * t.stridey], l0c[(index % 2) * m * fractal], out);
            if (index + 2 < partitioning.length)
                SetFlag<HardEvent::FIX_M>(event_t(index % 2));
        }
    }
}
template <typename O>
static __aicore__ inline void ConvertNarrowOutput(
    uint32_t cap, LocalTensor<float>& f, LocalTensor<O>& converted,
    LocalTensor<std::conditional_t<sizeof(O) == 2, half, float>>& old, uint32_t cnt)
{
    using Bits = std::conditional_t<sizeof(O) == 2, half, float>;
    constexpr uint32_t m = 32;
    constexpr uint32_t align = 32 / sizeof(O);
    if constexpr (std::is_same_v<O, float>)
        Muls(converted, f, 1.0f, m * cnt);
    else
        Cast(converted, f, RoundMode::CAST_RINT, m * cnt);
    PipeBarrier<PIPE_V>();
    DataCopy(
        old[cap], converted.template ReinterpretCast<Bits>(),
        DataCopyParams{uint16_t(cnt), uint16_t(m / align), 0, uint16_t(cap / align)});
    PipeBarrier<PIPE_V>();
}

struct StageNarrowWriteOutputSlice {
    uint32_t lo;
    uint32_t hi;
    uint32_t stride;
    uint32_t words;
    uint32_t cap;
    uint32_t pitch;
};

static __aicore__ inline StageNarrowWriteOutputSlice MakeStageNarrowWriteOutputSlice(
    const GemvStridedBatchedTilingData& t, const uint32_t m, const uint32_t align)
{
    const uint32_t cluster = GetBlockIdx() / 2;
    const uint32_t lane = GetSubBlockIdx();
    const uint32_t clusters = t.usedCoreNum;
    const uint32_t start = uint64_t(cluster) * t.batchCount / clusters;
    const uint32_t stop = uint64_t(cluster + 1) * t.batchCount / clusters;
    const uint32_t mid = (start + stop + 1) / 2;
    const uint32_t lo = lane ? mid : start;
    const uint32_t hi = lane ? stop : mid;
    const uint32_t stride = t.incy;
    const uint32_t words = (m - 1) * stride + 1;
    const uint32_t cap = (words + align - 1) / align * align;
    const uint32_t pitch = cap + m;
    return {lo, hi, stride, words, cap, pitch};
}

template <typename O>
struct StageNarrowWriteViews {
    LocalTensor<float> f;
    LocalTensor<O> converted;
    LocalTensor<std::conditional_t<sizeof(O) == 2, half, float>> old;
    LocalTensor<std::conditional_t<sizeof(O) == 2, half, float>> out;
    LocalTensor<int32_t> idx;
};

template <typename O, class OutputSliceType>
static __aicore__ inline void StoreStageNarrowWriteOutput(
    const GemvStridedBatchedTilingData& t, OutputSliceType& outputSlice, TPipe& pipe, StageNarrowWriteViews<O>& views,
    GlobalTensor<float> src, GlobalTensor<O>& y)
{
    constexpr uint32_t m = 32;
    constexpr uint32_t align = 32 / sizeof(O);
    constexpr uint32_t group = 8;
    ArithProgression(views.idx, int32_t(0), int32_t(sizeof(O)), outputSlice.cap);
    gemv_sb::WaitPipe<HardEvent::V_S>(pipe);
    for (uint32_t j = 0; j < m; ++j)
        views.idx.SetValue(outputSlice.stride * j, (outputSlice.cap + j) * sizeof(O));
    gemv_sb::WaitPipe<HardEvent::S_V>(pipe);
    if (outputSlice.lo < outputSlice.hi) {
        const uint32_t cnt = outputSlice.hi - outputSlice.lo < group ? outputSlice.hi - outputSlice.lo : group;
        DataCopyPad(
            views.old.template ReinterpretCast<O>(), y[uint64_t(outputSlice.lo) * t.stridey],
            DataCopyExtParams{
                uint16_t(cnt), uint32_t(outputSlice.words * sizeof(O)),
                uint32_t((t.stridey - outputSlice.words) * sizeof(O)), uint32_t(m / align), 0},
            DataCopyPadExtParams<O>{false, 0, 0, static_cast<O>(0)});
    }
    CrossCoreWaitFlag<2>(8);
    for (uint32_t b = outputSlice.lo; b < outputSlice.hi; b += group) {
        const uint32_t cnt = outputSlice.hi - b < group ? outputSlice.hi - b : group;
        if (b != outputSlice.lo)
            DataCopyPad(
                views.old.template ReinterpretCast<O>(), y[uint64_t(b) * t.stridey],
                DataCopyExtParams{
                    uint16_t(cnt), uint32_t(outputSlice.words * sizeof(O)),
                    uint32_t((t.stridey - outputSlice.words) * sizeof(O)), uint32_t(m / align), 0},
                DataCopyPadExtParams<O>{false, 0, 0, static_cast<O>(0)});
        DataCopy(views.f, src[uint64_t(b) * m], m * cnt);
        gemv_sb::WaitPipe<HardEvent::MTE2_V>(pipe);
        ConvertNarrowOutput<O>(outputSlice.cap, views.f, views.converted, views.old, cnt);
        for (uint32_t i = 0; i < cnt; ++i)
            Gather(
                views.out[i * outputSlice.cap], views.old[i * outputSlice.pitch],
                views.idx.template ReinterpretCast<uint32_t>(), 0, outputSlice.words);
        gemv_sb::WaitPipe<HardEvent::V_MTE3>(pipe);
        DataCopyPad(
            y[uint64_t(b) * t.stridey], views.out.template ReinterpretCast<O>(),
            DataCopyExtParams{
                uint16_t(cnt), uint32_t(outputSlice.words * sizeof(O)), 0,
                uint32_t((t.stridey - outputSlice.words) * sizeof(O)), 0});
        gemv_sb::WaitPipe<HardEvent::MTE3_MTE2>(pipe);
        gemv_sb::WaitPipe<HardEvent::MTE3_V>(pipe);
    }
}

template <typename O>
__aicore__ inline void StageNarrowWrite(GM_ADDR intermediate, GM_ADDR dst, const GemvStridedBatchedTilingData& t)
{
    constexpr uint32_t m = 32;
    constexpr uint32_t align = 32 / sizeof(O);
    constexpr uint32_t group = 8;
    using Bits = std::conditional_t<sizeof(O) == 2, half, float>;
    const auto outputSlice = MakeStageNarrowWriteOutputSlice(t, m, align);
    TPipe pipe;
    TBuf<TPosition::VECCALC> input;
    TBuf<TPosition::VECCALC> values;
    TBuf<TPosition::VECCALC> source;
    TBuf<TPosition::VECCALC> output;
    TBuf<TPosition::VECCALC> indices;
    pipe.InitBuffer(input, group * m * 4);
    pipe.InitBuffer(values, group * m * sizeof(O));
    pipe.InitBuffer(source, group * outputSlice.pitch * sizeof(O));
    pipe.InitBuffer(output, group * outputSlice.cap * sizeof(O));
    pipe.InitBuffer(indices, outputSlice.cap * 4);
    StageNarrowWriteViews<O> views{
        input.Get<float>(),
        values.Get<O>(),
        source.Get<Bits>(),
        output.Get<Bits>(),
        indices.Get<int32_t>()};
    GlobalTensor<float> src;
    GlobalTensor<O> y;
    src.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(intermediate));
    y.SetGlobalBuffer(reinterpret_cast<__gm__ O*>(dst));
    StoreStageNarrowWriteOutput<O>(t, outputSlice, pipe, views, src, y);
}
extern "C" __schedmode__(1) __global__ __aicore__ __mix__(1, 2) void gemv_sb_narrow_packed(
    GM_ADDR a, GM_ADDR x, GM_ADDR y, GM_ADDR packed, GemvStridedBatchedTilingData t)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    if ASCEND_IS_AIC {
        auto dense = t;
        dense.incy = 1;
        dense.stridey = 32;
        if (t.dtype == 0)
            ManualNarrowColumn<half, float>(a, x, packed, dense);
        else
            ManualNarrowColumn<bfloat16_t, float>(a, x, packed, dense);
        CrossCoreSetFlag<2, PIPE_FIX>(8);
    }
    if ASCEND_IS_AIV {
        if (t.dtype == 0)
            StageNarrowWrite<half>(packed, y, t);
        else
            StageNarrowWrite<bfloat16_t>(packed, y, t);
    }
}
extern "C" __global__ __aicore__ __cube__ void gemv_sb_cube(
    GM_ADDR a, GM_ADDR x, GM_ADDR y, GemvStridedBatchedTilingData t)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    AscendC::SetHF32Mode(AscendC::HF32Mode::DISABLE);
    if (t.panelMode == GemvPanelMode::ManualNarrowColumn) {
        if (t.dtype == 2)
            ManualNarrowColumn<half, float>(a, x, y, t);
        else
            ManualNarrowColumn<bfloat16_t, float>(a, x, y, t);
        return;
    }
    if (t.dtype == 1)
        CubeNormal<float, float>(a, x, y, t);
    else if (t.dtype == 0 && !t.tempPitch)
        CubeNormal<half, half>(a, x, y, t);
    else if (t.dtype == 0 || t.dtype == 2)
        CubeNormal<half, float>(a, x, y, t);
    else if (t.dtype == 3 && !t.tempPitch)
        CubeNormal<bfloat16_t, bfloat16_t>(a, x, y, t);
    else
        CubeNormal<bfloat16_t, float>(a, x, y, t);
}

void LaunchPackedCubeStage(
    uint32_t blocks, void* stream, uint8_t* a, uint8_t* x, uint8_t* y, uint8_t* workspace,
    const GemvStridedBatchedTilingData& t)
{
    if (t.panelMode == GemvPanelMode::TallStaged) {
        gemv_sb_tall_staged<<<blocks, nullptr, stream>>>(a, x, y, workspace, t);
    } else {
        gemv_sb_narrow_packed<<<blocks, nullptr, stream>>>(a, x, y, workspace, t);
    }
}

void LaunchDenseCube(
    uint32_t blocks, void* stream, uint8_t* a, uint8_t* x, uint8_t* y, const GemvStridedBatchedTilingData& t)
{
    gemv_sb_cube<<<blocks, nullptr, stream>>>(a, x, y, t);
}

static __aicore__ inline void BuildHalfTallPairOffsets(
    unsigned b, unsigned lo, unsigned count, GlobalTensor<float>& rw, LocalTensor<int32_t>& iy,
    LocalTensor<float>& result, LocalTensor<float>& old)
{
    constexpr uint32_t pitch = 2048;
    CreateVecIndex(iy, 0, 2048);
    PipeBarrier<PIPE_V>();
    ShiftRight(iy, iy, 1, 2048);
    PipeBarrier<PIPE_V>();
    Muls(iy, iy, 4, 2048);
    CrossCoreWaitFlag<2>(8);
    DataCopyPad(
        result, rw[b * pitch + lo], DataCopyExtParams{1, count * 4, 0, 0, 0},
        DataCopyPadExtParams<float>{false, 0, 0, 0});
    SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
    PipeBarrier<PIPE_V>();
    uint64_t mask[2] = {0x5555555555555555ULL, 0};
    Gather(old, result, iy.ReinterpretCast<uint32_t>(), 0, mask, 32, 8);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
}

static __aicore__ inline void BuildHalfTallPairInputOffsets(
    const GemvStridedBatchedTilingData& t, unsigned b, unsigned lane, GlobalTensor<half>& x, LocalTensor<half>& raw,
    LocalTensor<half>& packed, LocalTensor<int32_t>& ix)
{
    DataCopyPad(
        raw, x[uint64_t(b) * t.stridex + lane * 64 * 3], DataCopyExtParams{1, 380, 0, 0, 0},
        DataCopyPadExtParams<half>{false, 0, 0, 0});
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    ArithProgression(ix, 0, 6, 64);
    PipeBarrier<PIPE_V>();
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    Gather(packed, raw, ix.ReinterpretCast<uint32_t>(), 0, 64);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
}

struct HalfTallCubeBuffers {
    static constexpr uint32_t pitch = 2048;
    static constexpr uint32_t k = 128;
    static constexpr uint32_t slab = 32 * pitch;
    LocalTensor<half> l1{TPosition::B1, 0, 2 * slab};
    LocalTensor<half> lx{TPosition::A1, 2 * slab * sizeof(half), 16 * k};
    LocalTensor<half> la{TPosition::A2, 0, 256};
    LocalTensor<half> lb{TPosition::B2, 0, 16 * pitch};
    LocalTensor<float> sum{TPosition::CO1, 0, 16 * pitch};
};

static __aicore__ inline void MultiplyHalfTallTile(HalfTallCubeBuffers& buffers, unsigned tile, unsigned slot)
{
    constexpr unsigned m = 2047;
    constexpr unsigned rows = 32;
    constexpr unsigned k = HalfTallCubeBuffers::k;
    constexpr unsigned pitch = HalfTallCubeBuffers::pitch;
    constexpr unsigned slab = HalfTallCubeBuffers::slab;
    LoadData2DParams pa{};
    LoadData2DParams pb{};
    pa.srcStride = 1;
    pa.repeatTimes = 1;
    pb.srcStride = rows / 16;
    pb.repeatTimes = pitch / 16;
    pb.ifTranspose = true;
    for (unsigned s = 0; s < rows / 16; ++s) {
        const unsigned j = tile * (rows / 16) + s;
        if (j)
            WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
        LoadData(buffers.la, buffers.lx[j * 256], pa);
        LoadData(buffers.lb, buffers.l1[slot * slab + s * 256], pb);
        if (s + 1 == rows / 16 && tile + 2 < k / rows)
            SetFlag<HardEvent::MTE1_MTE2>(event_t(slot));
        SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
        WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
        MmadParams mm{16, m, 16, 0, false, j == 0};
        Mmad(buffers.sum, buffers.la, buffers.lb, mm);
        if (j + 1 < k / 16)
            SetFlag<HardEvent::M_MTE1>(EVENT_ID0);
    }
}

static __aicore__ inline void AccumulateHalfTallCube(
    GM_ADDR ma, GM_ADDR scratch, const GemvStridedBatchedTilingData& t)
{
    constexpr uint32_t m = 2047;
    constexpr uint32_t k = 128;
    constexpr uint32_t pitch = 2048;
    constexpr uint32_t rows = 32;
    constexpr uint32_t slab = rows * pitch;
    const uint32_t b = GetBlockIdx();
    HalfTallCubeBuffers buffers;
    auto a = gemv_sb::BindGlobalTensor<half>(ma);
    auto x = gemv_sb::BindGlobalTensor<half>(scratch);
    auto out = gemv_sb::BindGlobalTensor<float>(scratch + uint64_t(t.batchCount) * k * 2);
    Nd2NzParams cp{1, rows, m, 0, m, rows, 1, 0};
    Nd2NzParams cx{1, 1, k, 0, k, 16, 1, 0};
    for (unsigned wave = 0; wave <= k / rows; ++wave) {
        if (wave < k / rows) {
            const unsigned slot = wave % 2;
            if (wave >= 2)
                WaitFlag<HardEvent::MTE1_MTE2>(event_t(slot));
            DataCopy(buffers.l1[slot * slab], a[uint64_t(b) * t.strideA + wave * rows * m], cp);
            SetFlag<HardEvent::MTE2_MTE1>(event_t(slot));
        }
        if (!wave) {
            CrossCoreWaitFlag<2>(4);
            DataCopy(buffers.lx, x[b * k], cx);
            SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
            continue;
        }
        const unsigned tile = wave - 1;
        const unsigned slot = tile % 2;
        if (!tile)
            WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
        WaitFlag<HardEvent::MTE2_MTE1>(event_t(slot));
        MultiplyHalfTallTile(buffers, tile, slot);
    }
    SetFlag<HardEvent::M_FIX>(EVENT_ID0);
    WaitFlag<HardEvent::M_FIX>(EVENT_ID0);
    FixpipeParamsV220 fp{m, 1, 16, pitch, false};
    Fixpipe(out[b * pitch], buffers.sum, fp);
    CrossCoreSetFlag<2, PIPE_FIX>(8);
}

static __aicore__ inline void UpdateHalfTallOutput(
    GM_ADDR ve, GM_ADDR dest, GM_ADDR scratch, const GemvStridedBatchedTilingData& t)
{
    constexpr uint32_t k = 128;
    TPipe pipe;
    const unsigned b = GetBlockIdx() / 2;
    const unsigned lane = GetSubBlockIdx();
    const unsigned lo = 1024 * lane;
    const unsigned count = 1024 - lane;
    const unsigned words = 2 * count - 1;
    GlobalTensor<half> x;
    GlobalTensor<half> xw;
    GlobalTensor<float> rw;
    GlobalTensor<float> y;
    x.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(ve));
    xw.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(scratch));
    rw.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scratch + uint64_t(t.batchCount) * k * 2));
    y.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(dest));
    LocalTensor<half> raw(TPosition::VECCALC, 0, 192);
    LocalTensor<half> packed(TPosition::VECCALC, 384, 64);
    LocalTensor<int32_t> ix(TPosition::VECCALC, 512, 64);
    LocalTensor<int32_t> iy(TPosition::VECCALC, 768, 2048);
    LocalTensor<float> result(TPosition::VECCALC, 8960, 1024);
    LocalTensor<float> old(TPosition::VECCALC, 13056, 2048);
    BuildHalfTallPairInputOffsets(t, b, lane, x, raw, packed, ix);
    DataCopy(xw[b * k + lane * 64], packed, 64);
    CrossCoreSetFlag<2, PIPE_MTE3>(4);
    DataCopyPad(
        old, y[uint64_t(b) * t.stridey + lo * 2], DataCopyExtParams{1, words * 4, 0, 0, 0},
        DataCopyPadExtParams<float>{false, 0, 0, 0});
    BuildHalfTallPairOffsets(b, lo, count, rw, iy, result, old);
    DataCopyPad(y[uint64_t(b) * t.stridey + lo * 2], old, DataCopyExtParams{1, words * 4, 0, 0, 0});
}

extern "C" __schedmode__(1) __global__ __aicore__ __mix__(1, 2) void gemv_sb_half_tall_pair(
    GM_ADDR ma, GM_ADDR ve, GM_ADDR dest, GM_ADDR scratch, GemvStridedBatchedTilingData t)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    if ASCEND_IS_AIC {
        AccumulateHalfTallCube(ma, scratch, t);
    }
    if ASCEND_IS_AIV {
        UpdateHalfTallOutput(ve, dest, scratch, t);
    }
}
aclError LaunchHalfTallPair(
    void* stream, uint8_t* a, uint8_t* x, uint8_t* y, uint8_t* ws, GemvStridedBatchedTilingData t)
{
    (void)aclrtGetLastError(ACL_RT_THREAD_LEVEL);
    gemv_sb_half_tall_pair<<<t.batchCount, nullptr, stream>>>(a, x, y, ws, t);
    return aclrtGetLastError(ACL_RT_THREAD_LEVEL);
}
