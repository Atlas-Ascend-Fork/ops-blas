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
static __aicore__ inline void BuildResidentInputIndex(LocalTensor<int32_t> xi, LocalTensor<int32_t> sel)
{
    ArithProgression(sel, 4096, 65536 / 3, 64);
    PipeBarrier<PIPE_V>();
    ShiftRight(sel, sel, 16, 64);
    PipeBarrier<PIPE_V>();
    Muls(sel, sel, int32_t(4), 64);
    SetFlag<HardEvent::V_S>(EVENT_ID6);
    WaitFlag<HardEvent::V_S>(EVENT_ID6);
    for (unsigned r = 0; r < 8; ++r) {
        for (unsigned j = 0; j < 8; ++j)
            xi.SetValue(r * 8 + j, 4 * (j < r ? r * 511 + j : 4088));
    }
    SetFlag<HardEvent::S_V>(EVENT_ID6);
    WaitFlag<HardEvent::S_V>(EVENT_ID6);
}

template <class RrType>
static __aicore__ inline void ReduceResidentDenseTile(
    LocalTensor<float> partial, LocalTensor<float>& sums, LocalTensor<float> prior, LocalTensor<float> headsum,
    uint32_t n, RrType& rr)
{
    PipeBarrier<PIPE_V>();
    // The repeat field is eight bits. Each padded column takes eight
    // 64-lane repeats and writes 64 block sums for the following reduction.
    constexpr uint32_t repeatsPerColumn = 8;
    constexpr uint32_t maxColumnsPerInstruction = UINT8_MAX / repeatsPerColumn;
    for (uint32_t col = 0; col < n; col += maxColumnsPerInstruction) {
        const uint32_t left = n - col;
        const uint32_t width = left < maxColumnsPerInstruction ? left : maxColumnsPerInstruction;
        BlockReduceSum(partial[col * 64], rr[col * 512], uint8_t(width * repeatsPerColumn), 64, 1, 1, 8);
    }
    PipeBarrier<PIPE_V>();
    WholeReduceSum(sums, partial, 64, n, 1, 1, 8);
    PipeBarrier<PIPE_V>();
    Add(sums, sums, headsum, n);
    PipeBarrier<PIPE_V>();
    Add(sums, sums, prior, n);
    PipeBarrier<PIPE_V>();
}

struct ResidentDenseBuffers {
    LocalTensor<float> raw{TPosition::VECCALC, 0, 32768};
    LocalTensor<float> weights{TPosition::VECCALC, 131104, 4096};
    LocalTensor<float> rx{TPosition::VECCALC, 147584, 2048};
    LocalTensor<float> partial{TPosition::VECCALC, 155808, 2048};
    LocalTensor<float> old{TPosition::VECCALC, 164032, 192};
    LocalTensor<float> sums{TPosition::VECCALC, 164832, 32};
    LocalTensor<float> prior{TPosition::VECCALC, 164992, 32};
    LocalTensor<float> head{TPosition::VECCALC, 165152, 256};
    LocalTensor<float> headsum{TPosition::VECCALC, 166208, 32};
    LocalTensor<int32_t> xi{TPosition::VECCALC, 166368, 64};
    LocalTensor<int32_t> yi{TPosition::VECCALC, 166656, 32};
    LocalTensor<int32_t> sel{TPosition::VECCALC, 166816, 64};
};

struct ResidentDensePartition {
    uint32_t n;
    uint32_t groups;
    uint32_t whole;
    uint32_t tail;
    uint32_t cores;
};

static __aicore__ inline ResidentDensePartition MakeResidentDensePartition(const GemvStridedBatchedTilingData & t)
{
    const uint32_t n = t.n;
    const uint32_t groups = (n + 7) / 8;
    const uint32_t whole = n / 8;
    const uint32_t tail = n % 8;
    const uint32_t cores = GetBlockNum();
    return {n, groups, whole, tail, cores};
}

template <class PartitioningType>
static __aicore__ inline void StoreResidentDenseOutput(
    const GemvStridedBatchedTilingData& t, GlobalTensor<float> yg, ResidentDenseBuffers& buffers,
    uint64_t (&clearSpill)[2], PartitioningType& partitioning, uint32_t start, uint32_t end, uint32_t turn)
{
    const uint32_t b = turn - 1;
    const uint32_t slot = (b - start) & 1;
    WaitFlag<HardEvent::MTE2_V>(event_t(slot));
    auto rr = buffers.raw[slot * 16384];
    auto prev = buffers.old[slot * 96];
    if ASCEND_IS_AIV {
        SetMaskCount();
        set_vector_mask(0, 1021);
        auto* target = reinterpret_cast<__ubuf__ uint32_t*>(buffers.weights.GetPhyAddr());
        auto* input = reinterpret_cast<__ubuf__ uint32_t*>(buffers.rx[slot * 1024].GetPhyAddr());
        vreducev2(target, input, input, 8, 1, 1, 0, 0);
        SetMaskNorm();
        ResetMask();
    }
    PipeBarrier<PIPE_V>();
    for (unsigned g = 0; g < partitioning.groups; ++g) {
        const unsigned len = (g == partitioning.whole && partitioning.tail) ? partitioning.tail * 511 : 4088;
        Mul(rr[g * 4096], rr[g * 4096], buffers.weights, len);
    }
    PipeBarrier<PIPE_V>();
    for (unsigned g = 0; g < partitioning.groups; ++g)
        Gather(buffers.head[g * 64], rr[g * 4096], buffers.xi.ReinterpretCast<uint32_t>(), 0, 64);
    Gather(buffers.prior, prev, buffers.yi.ReinterpretCast<uint32_t>(), 0, partitioning.n);
    PipeBarrier<PIPE_V>();
    for (unsigned g = 0; g < partitioning.groups; ++g)
        Duplicate(rr[g * 4096 + 504], 0.0f, clearSpill, 1, 64, 0);
    BlockReduceSum(buffers.headsum, buffers.head, partitioning.groups, 64, 1, 1, 8);
    ReduceResidentDenseTile(buffers.partial, buffers.sums, buffers.prior, buffers.headsum, partitioning.n, rr);
    const uint32_t span = 1 + (partitioning.n - 1) * 3;
    for (unsigned pos = 0; pos < span; pos += 64) {
        unsigned shift = (3 - pos % 3) % 3;
        uint64_t bits = 0x9249249249249249ULL << shift;
        if (span - pos < 64)
            bits &= (uint64_t(1) << (span - pos)) - 1;
        uint64_t keep[2] = {bits, 0};
        Gather(prev[pos], buffers.sums, buffers.sel.ReinterpretCast<uint32_t>(), ((pos + 2) / 3) * 4, keep, 1, 8);
    }
    SetFlag<HardEvent::V_MTE3>(EVENT_ID6);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID6);
    DataCopyPad(yg[uint64_t(b) * t.stridey], prev, DataCopyExtParams{1, span * 4, 0, 0, 0});
    if (b + 2 < end)
        SetFlag<HardEvent::MTE3_MTE2>(event_t(slot));
}

static __aicore__ inline void StoreResidentDenseTailOutput(
    const GemvStridedBatchedTilingData& t, GlobalTensor<float>& ag, GlobalTensor<float>& xg, GlobalTensor<float>& yg)
{
    ResidentDenseBuffers buffers;
    ArithProgression(buffers.yi, 0, 12, 32);
    BuildResidentInputIndex(buffers.xi, buffers.sel);
    uint64_t z = 0;
    for (unsigned r = 0; r < 8; ++r)
        z |= ((uint64_t(1) << (r + 1)) - 1) << (8 * r + 7 - r);
    uint64_t clearSpill[2] = {z, 0};
    for (unsigned i = 0; i < 8; ++i)
        Duplicate(buffers.raw[i * 4096 + 4088], 0.0f, 8);
    SetFlag<HardEvent::V_MTE2>(EVENT_ID6);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID6);
    const auto partitioning = MakeResidentDensePartition(t);
    if (partitioning.cores == 0) {
        return;
    }
    const uint64_t core = GetBlockIdx();
    const uint32_t start = t.batchCount * core / partitioning.cores;
    const uint32_t end = t.batchCount * (core + 1) / partitioning.cores;
    DataCopyPadExtParams<float> np{false, 0, 0, 0};
    DataCopyPadExtParams<float> pad{true, 0, uint8_t((8 - (partitioning.tail * 511) % 8) % 8), 0};
    for (uint32_t turn = start; turn <= end; ++turn) {
        if (turn < end) {
            const unsigned slot = (turn - start) & 1;
            if (turn >= start + 2)
                WaitFlag<HardEvent::MTE3_MTE2>(event_t(slot));
            auto rr = buffers.raw[16384 * slot];
            if (partitioning.whole)
                DataCopyPad(
                    rr, ag[uint64_t(turn) * t.strideA],
                    DataCopyExtParams{uint16_t(partitioning.whole), 4088 * 4, 0, 1, 0}, np);
            if (partitioning.tail)
                DataCopyPad(
                    rr[partitioning.whole * 4096], ag[uint64_t(turn) * t.strideA + partitioning.whole * 4088],
                    DataCopyExtParams{1, partitioning.tail * 511 * 4, 0, 0, 0}, pad);
            DataCopyPad(
                buffers.rx[slot * 1024], xg[uint64_t(turn) * t.stridex], DataCopyExtParams{1, 1021 * 4, 0, 0, 0}, np);
            DataCopyPad(
                buffers.old[slot * 96], yg[uint64_t(turn) * t.stridey],
                DataCopyExtParams{1, (1 + (partitioning.n - 1) * 3) * 4, 0, 0, 0}, np);
            SetFlag<HardEvent::MTE2_V>(event_t(slot));
        }
        if (turn == start)
            continue;
        StoreResidentDenseOutput(t, yg, buffers, clearSpill, partitioning, start, end, turn);
    }
    PipeBarrier<PIPE_ALL>();
}

__aicore__ inline void ResidentDense(GM_ADDR a, GM_ADDR x, GM_ADDR y, const GemvStridedBatchedTilingData& t)
{
    GlobalTensor<float> ag;
    GlobalTensor<float> xg;
    GlobalTensor<float> yg;
    ag.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(a));
    xg.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(x));
    yg.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(y));
    StoreResidentDenseTailOutput(t, ag, xg, yg);
}
} // namespace
extern "C" __global__ __aicore__ void gemv_sb_resident_dense(
    GM_ADDR a, GM_ADDR x, GM_ADDR y, GemvStridedBatchedTilingData t)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    ResidentDense(a, x, y, t);
}
aclError LaunchResidentDense(void* stream, uint8_t* a, uint8_t* x, uint8_t* y, GemvStridedBatchedTilingData t)
{
    (void)aclrtGetLastError(ACL_RT_THREAD_LEVEL);
    gemv_sb_resident_dense<<<t.usedCoreNum, nullptr, stream>>>(a, x, y, t);
    return aclrtGetLastError(ACL_RT_THREAD_LEVEL);
}

namespace {
static __aicore__ inline void PrefetchSparseBatches(
    const GemvStridedBatchedTilingData& t, unsigned core, uint32_t firstBatch, uint32_t batches, GlobalTensor<float> ag,
    GlobalTensor<float> xg, LocalTensor<float> raw, LocalTensor<float> rx)
{
    const DataCopyPadExtParams<float> np{false, 0, 0, 0};
    const DataCopyPadExtParams<float> pad{true, 0, 7, 0};
    for (unsigned j = 0; j < batches; ++j) {
        const unsigned b = firstBatch + j;
        for (unsigned i = 0; i < 4; ++i) {
            const unsigned h = (i + 3 * core + 9 * b) & 3;
            const unsigned k = h * 128;
            const unsigned sz = h == 3 ? 127 : 128;
            DataCopyPad(
                rx[j * 4096 + k * 8], xg[uint64_t(b) * t.stridex + k * 127],
                DataCopyExtParams{uint16_t(sz), 4, 126 * 4, 0, 0}, np);
            const unsigned g = (i + core) & 3;
            if (g == 3)
                DataCopyPad(
                    raw[j * 16384 + g * 4096], ag[uint64_t(b) * t.strideA + g * 4088],
                    DataCopyExtParams{1, 3577 * 4, 0, 0, 0}, pad);
            else
                DataCopyPad(
                    raw[j * 16384 + g * 4096], ag[uint64_t(b) * t.strideA + g * 4088],
                    DataCopyExtParams{1, 4088 * 4, 0, 0, 0}, np);
        }
        SetFlag<HardEvent::MTE2_V>(event_t(j));
    }
}

template <class RrType>
static __aicore__ inline void AccumulateSparseDotProducts(
    LocalTensor<float> coef, LocalTensor<float> weights, RrType& rr)
{
    PipeBarrier<PIPE_V>();
    if ASCEND_IS_AIV {
        SetMaskCount();
        set_vector_mask(0, 511);
        auto* dest = reinterpret_cast<__ubuf__ uint32_t*>(weights.GetPhyAddr());
        auto* src = reinterpret_cast<__ubuf__ uint32_t*>(coef.GetPhyAddr());
        vreducev2(dest, src, src, 8, 1, 7, 0, 0);
        SetMaskNorm();
        ResetMask();
    }
    PipeBarrier<PIPE_V>();
    for (unsigned g = 0; g < 4; ++g)
        Mul(rr[g * 4096], rr[g * 4096], weights, g == 3 ? 3577 : 4088);
    PipeBarrier<PIPE_V>();
}

struct SparseDotBuffers {
    LocalTensor<float> raw{TPosition::VECCALC, 0, 32768};
    LocalTensor<float> rx{TPosition::VECCALC, 131104, 8192};
    LocalTensor<float> coef{TPosition::VECCALC, 163904, 512};
    LocalTensor<float> weights{TPosition::VECCALC, 166016, 4096};
    LocalTensor<float> partial{TPosition::VECCALC, 182432, 2048};
    LocalTensor<float> sums{TPosition::VECCALC, 190656, 32};
    LocalTensor<float> head{TPosition::VECCALC, 190816, 256};
    LocalTensor<float> headsum{TPosition::VECCALC, 191872, 32};
    LocalTensor<float> staged{TPosition::VECCALC, 192032, 512};
    LocalTensor<int32_t> idx{TPosition::VECCALC, 194112, 512};
    LocalTensor<int32_t> xi{TPosition::VECCALC, 196192, 64};
};

static __aicore__ inline void StoreSparseDotOutput(
    const GemvStridedBatchedTilingData& t, unsigned core, uint32_t firstBatch, uint32_t batches, GlobalTensor<float> ag,
    GlobalTensor<float> xg, GlobalTensor<float> yg)
{
    xg.SetL2CacheHint<CacheRwMode::READ>(CacheMode::CACHE_MODE_DISABLE);
    ag.SetL2CacheHint<CacheRwMode::READ>(CacheMode::CACHE_MODE_DISABLE);
    SparseDotBuffers buffers;
    PrefetchSparseBatches(t, core, firstBatch, batches, ag, xg, buffers.raw, buffers.rx);
    ArithProgression(buffers.idx, 510 * 32, -32, 511);
    Duplicate(buffers.xi, 16352, 64);
    PipeBarrier<PIPE_V>();
    for (unsigned r = 1; r < 8; ++r)
        ArithProgression(buffers.xi[r * 8], int32_t(4 * r * 511), 4, r);
    for (unsigned i = 0; i < 8; ++i)
        Duplicate(buffers.raw[i * 4096 + 4088], 0.f, 8);
    uint64_t spill = 0;
    for (unsigned r = 0; r < 8; ++r)
        spill |= ((uint64_t(1) << (r + 1)) - 1) << (8 * r + 7 - r);
    uint64_t clear[2] = {spill, 0};
    PipeBarrier<PIPE_V>();
    for (unsigned j = 0; j < batches; ++j) {
        const unsigned b = firstBatch + j;
        auto rr = buffers.raw[j * 16384];
        WaitFlag<HardEvent::MTE2_V>(event_t(j));
        Gather(buffers.coef, buffers.rx[j * 4096], buffers.idx.ReinterpretCast<uint32_t>(), 0, 511);
        AccumulateSparseDotProducts(buffers.coef, buffers.weights, rr);
        for (unsigned g = 0; g < 4; ++g)
            Gather(buffers.head[g * 64], rr[g * 4096], buffers.xi.ReinterpretCast<uint32_t>(), 0, 64);
        PipeBarrier<PIPE_V>();
        for (unsigned g = 0; g < 4; ++g)
            Duplicate(rr[g * 4096 + 504], 0.f, clear, 1, 64, 0);
        BlockReduceSum(buffers.headsum, buffers.head, 4, 64, 1, 1, 8);
        PipeBarrier<PIPE_V>();
        BlockReduceSum(buffers.partial, rr, 248, 64, 1, 1, 8);
        PipeBarrier<PIPE_V>();
        WholeReduceSum(buffers.sums, buffers.partial, 64, 31, 1, 1, 8);
        PipeBarrier<PIPE_V>();
        Add(buffers.sums, buffers.sums, buffers.headsum, 31);
        PipeBarrier<PIPE_V>();
        Brcb(buffers.staged[j * 256], buffers.sums, 4, BrcbRepeatParams{1, 8});
        SetFlag<HardEvent::V_MTE3>(EVENT_ID6);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID6);
        DataCopyPad(yg[uint64_t(b) * t.stridey], buffers.staged[j * 256], DataCopyExtParams{31, 4, 0, 63 * 4, 0});
    }
    PipeBarrier<PIPE_ALL>();
}

__aicore__ inline void SparseDot(GM_ADDR a, GM_ADDR x, GM_ADDR y, const GemvStridedBatchedTilingData& t)
{
    const unsigned core = GetBlockIdx();
    const uint32_t firstBatch = GEMV_SB_SPARSE_PAIR_BATCHES * core;
    const uint32_t remaining = t.batchCount - firstBatch;
    const uint32_t batches = remaining < GEMV_SB_SPARSE_PAIR_BATCHES ? remaining : GEMV_SB_SPARSE_PAIR_BATCHES;
    GlobalTensor<float> ag;
    GlobalTensor<float> xg;
    GlobalTensor<float> yg;
    ag.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(a));
    xg.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(x));
    yg.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(y));
    StoreSparseDotOutput(t, core, firstBatch, batches, ag, xg, yg);
}
} // namespace
extern "C" __global__ __aicore__ void gemv_sb_sparse_pair_s(
    GM_ADDR a, GM_ADDR x, GM_ADDR y, GemvStridedBatchedTilingData t)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    SparseDot(a, x, y, t);
}
aclError LaunchSparsePair(void* stream, uint8_t* a, uint8_t* x, uint8_t* y, GemvStridedBatchedTilingData t)
{
    (void)aclrtGetLastError(ACL_RT_THREAD_LEVEL);
    gemv_sb_sparse_pair_s<<<t.usedCoreNum, nullptr, stream>>>(a, x, y, t);
    return aclrtGetLastError(ACL_RT_THREAD_LEVEL);
}

template <unsigned M, bool narrow>
static __aicore__ inline void StoreDirectHalfResults(
    const GemvStridedBatchedTilingData& t, GlobalTensor<std::conditional_t<narrow, half, float>>& yg,
    LocalTensor<half>& bank, LocalTensor<float> accum, LocalTensor<float> work, LocalTensor<int32_t> index, uint32_t b)
{
    constexpr uint32_t span = (M + 30) / 16 * 16;
    for (unsigned j = 1; j < 4; ++j) {
        if constexpr (M % 16) {
            Gather(work, accum[j * span], index.ReinterpretCast<uint32_t>(), (j * M % 16) * 4, M);
            PipeBarrier<PIPE_V>();
            Add(accum, accum, work, M);
        } else
            Add(accum, accum, accum[j * span], M);
        PipeBarrier<PIPE_V>();
    }
    if constexpr (narrow) {
        auto out = work.ReinterpretCast<half>();
        Cast(out, accum, RoundMode::CAST_RINT, M);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID2);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID2);
        DataCopyPad(yg[uint64_t(b) * t.stridey], out, DataCopyExtParams{1, M * 2, 0, 0, 0});
    } else {
        auto ymap = bank.ReinterpretCast<int32_t>();
        DataCopyPad(
            work, yg[uint64_t(b) * t.stridey], DataCopyExtParams{1, 2041 * 4, 0, 0, 0},
            DataCopyPadExtParams<float>{false, 0, 0, 0});
        ArithProgression(ymap, 0, 1, 2048);
        PipeBarrier<PIPE_V>();
        ShiftRight(ymap, ymap, 3, 2048);
        PipeBarrier<PIPE_V>();
        Muls(ymap, ymap, int32_t(4), 2048);
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::MTE2_V>(EVENT_ID3);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID3);
        uint64_t mask[] = {0x0101010101010101ULL, 0};
        Gather(work, accum, ymap.ReinterpretCast<uint32_t>(), 0, mask, 32, 8);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID2);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID2);
        DataCopyPad(yg[uint64_t(b) * t.stridey], work, DataCopyExtParams{1, 2041 * 4, 0, 0, 0});
        SetFlag<HardEvent::V_MTE2>(EVENT_ID3);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID3);
    }
    SetFlag<HardEvent::MTE3_V>(EVENT_ID2);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID2);
    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID2);
}

template <unsigned M, unsigned K, class WType>
static __aicore__ inline void AccumulateDirectHalfColumnsProducts(
    const GemvStridedBatchedTilingData& t, GlobalTensor<half>& ag, LocalTensor<half>& bank, LocalTensor<float>& accum,
    const DataCopyPadExtParams<half>& hp, uint32_t b, WType& w)
{
    constexpr uint32_t quad = (4 * M + 15) / 16 * 16;
    constexpr uint32_t span = (M + 30) / 16 * 16;
    SetFlag<HardEvent::V_S>(EVENT_ID3);
    WaitFlag<HardEvent::V_S>(EVENT_ID3);
    SetFlag<HardEvent::MTE2_S>(EVENT_ID3);
    WaitFlag<HardEvent::MTE2_S>(EVENT_ID3);
    for (unsigned wave = 0; wave <= K / 8; ++wave) {
        const unsigned slot = wave % 2;
        if (wave < K / 8) {
            if (wave >= 2)
                WaitFlag<HardEvent::V_MTE2>(event_t(slot));
            DataCopyPad(
                bank[slot * 2 * quad], ag[uint64_t(b) * t.strideA + wave * 8 * M],
                DataCopyExtParams{2, 4 * M * 2, 0, 0, 0}, hp);
            SetFlag<HardEvent::MTE2_V>(event_t(slot));
        }
        if (wave) {
            const unsigned s = (wave - 1) % 2;
            WaitFlag<HardEvent::MTE2_V>(event_t(s));
            for (unsigned h = 0; h < 2; ++h) {
                for (unsigned j = 0; j < 4; ++j) {
                    const uint32_t mis = (j * M) % 16;
                    Axpy<float, half>(
                        accum[j * span], bank[(s * 2 + h) * quad + j * M - mis],
                        w.GetValue((wave - 1) * 8 + h * 4 + j), M + mis);
                }
                PipeBarrier<PIPE_V>();
            }
            if (wave - 1 + 2 < K / 8)
                SetFlag<HardEvent::V_MTE2>(event_t(s));
        }
    }
}

template <unsigned M, unsigned K, bool narrow>
__aicore__ inline void DirectHalfColumns(GM_ADDR a, GM_ADDR x, GM_ADDR y, const GemvStridedBatchedTilingData& t)
{
    TPipe pipe;
    constexpr uint32_t quad = (4 * M + 15) / 16 * 16;
    constexpr uint32_t span = (M + 30) / 16 * 16;
    GlobalTensor<half> ag;
    GlobalTensor<half> xg;
    ag.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(a));
    xg.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(x));
    using Out = std::conditional_t<narrow, half, float>;
    GlobalTensor<Out> yg;
    yg.SetGlobalBuffer(reinterpret_cast<__gm__ Out*>(y));
    LocalTensor<half> bank(TPosition::VECCALC, 0, 4 * quad);
    LocalTensor<half> rx(TPosition::VECCALC, 65600, 512);
    LocalTensor<half> weights(TPosition::VECCALC, 66688, 128);
    LocalTensor<float> accum(TPosition::VECCALC, 67008, span * 4);
    LocalTensor<float> work(TPosition::VECCALC, 100128, 2048);
    LocalTensor<int32_t> index(TPosition::VECCALC, 108384, 2048);
    LocalTensor<int32_t> reverseX(TPosition::VECCALC, 116640, 128);
    const uint32_t xspan = narrow ? K : 1 + (K - 1) * 7;
    ArithProgression(index, 0, 4, M);
    if constexpr (!narrow) {
        ArithProgression(reverseX, int32_t((K - 1) * 7 * 2), -14, K);
    }
    const DataCopyPadExtParams<half> hp{false, 0, 0, half(0)};
    for (uint32_t b = GetBlockIdx(); b < t.batchCount; b += GetBlockNum()) {
        DataCopyPad(rx, xg[uint64_t(b) * t.stridex], DataCopyExtParams{1, xspan * 2, 0, 0, 0}, hp);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID3);
        Duplicate(accum, 0.f, 4 * span);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID3);
        PipeBarrier<PIPE_V>();
        auto w = rx;
        if constexpr (!narrow) {
            Gather(weights, rx, reverseX.ReinterpretCast<uint32_t>(), 0, K);
            w = weights;
        }
        AccumulateDirectHalfColumnsProducts<M, K>(t, ag, bank, accum, hp, b, w);
        StoreDirectHalfResults<M, narrow>(t, yg, bank, accum, work, index, b);
    }
}
extern "C" __global__ __aicore__ void gemv_sb_half_columns(
    GM_ADDR a, GM_ADDR x, GM_ADDR y, GemvStridedBatchedTilingData t)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    DirectHalfColumns<2047, 128, true>(a, x, y, t);
}
aclError LaunchHalfColumns(
    uint32_t blocks, void* stream, uint8_t* a, uint8_t* x, uint8_t* y, GemvStridedBatchedTilingData t)
{
    (void)aclrtGetLastError(ACL_RT_THREAD_LEVEL);
    gemv_sb_half_columns<<<blocks, nullptr, stream>>>(a, x, y, t);
    return aclrtGetLastError(ACL_RT_THREAD_LEVEL);
}

struct BfSparse129Buffers {
    static constexpr uint32_t k = 129;
    static constexpr uint32_t w = 64;
    static constexpr uint32_t cap = w * k;
    LocalTensor<half> raw{TPosition::VECCALC, 0, cap * 2};
    LocalTensor<half> rx{TPosition::VECCALC, 33088, 2 * 129 * 16};
    LocalTensor<half> gathered{TPosition::VECCALC, 41408, 1040};
    LocalTensor<int32_t> ix{TPosition::VECCALC, 43520, 1040};
    LocalTensor<int32_t> seq{TPosition::VECCALC, 47712, 1040};
    LocalTensor<float> coeff{TPosition::VECCALC, 51904, cap};
    LocalTensor<float> prod{TPosition::VECCALC, 84960, cap};
    LocalTensor<float> body{TPosition::VECCALC, 118016, 1040};
    LocalTensor<float> sum{TPosition::VECCALC, 122208, 64};
    LocalTensor<float> lead{TPosition::VECCALC, 122496, 64};
    LocalTensor<float> trail{TPosition::VECCALC, 122784, 64};
    LocalTensor<half> converted{TPosition::VECCALC, 123072, 64};
    LocalTensor<half> staged{TPosition::VECCALC, 123232, 2 * w * 16};
};

static __aicore__ inline void CopyBfSparse129Tile(
    GemvStridedBatchedTilingData& t, GlobalTensor<bfloat16_t>& ag, GlobalTensor<bfloat16_t>& xg,
    BfSparse129Buffers& buffers, uint32_t start, uint32_t stop, const DataCopyPadExtParams<bfloat16_t>& np,
    uint32_t turn)
{
    constexpr uint32_t k = 129;
    constexpr uint32_t w = 64;
    constexpr uint32_t cap = w * k;
    if (turn < stop) {
        const uint32_t b = turn / 8;
        const uint32_t col = (turn % 8) * w;
        const uint32_t sl = (turn - start) % 2;
        if (turn >= start + 2)
            WaitFlag<HardEvent::MTE3_MTE2>(event_t(sl));
        if (turn == start || turn % 8 == 0)
            DataCopyPad(
                buffers.rx[sl * 129 * 16].ReinterpretCast<bfloat16_t>(), xg[uint64_t(b) * t.stridex],
                DataCopyExtParams{129, 2, 252, 0, 0}, np);
        DataCopyPad(
            buffers.raw[sl * cap].ReinterpretCast<bfloat16_t>(), ag[uint64_t(b) * t.strideA + col * k],
            DataCopyExtParams{1, cap * 2, 0, 0, 0}, np);
        SetFlag<HardEvent::MTE2_V>(event_t(sl));
    }
}

static __aicore__ inline void ReduceBfSparse129Tile(
    BfSparse129Buffers& buffers, uint64_t (&lmask)[2], uint64_t (&rmask)[2], uint64_t (&center)[2])
{
    constexpr uint32_t w = 64;
    BlockReduceSum(buffers.lead, buffers.prod, 8, lmask, 1, 16, 129);
    BlockReduceSum(buffers.trail, buffers.prod[128], 8, rmask, 1, 16, 129);
    PipeBarrier<PIPE_V>();
    WholeReduceSum(buffers.sum, buffers.body, center, w, 1, 1, 2);
    Add(buffers.lead, buffers.lead, buffers.trail, w);
    PipeBarrier<PIPE_V>();
    Add(buffers.sum, buffers.sum, buffers.lead, w);
    PipeBarrier<PIPE_V>();
}

static __aicore__ inline void WriteSparseBfloatTile(const GemvStridedBatchedTilingData& t, GM_ADDR y,
    GlobalTensor<bfloat16_t>& yg, BfSparse129Buffers& buffers, unsigned job, unsigned sl)
{
    constexpr unsigned w = 64;
    if (t.dtype == 4) {
        GlobalTensor<float> yf;
        yf.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(y));
        auto stage = buffers.staged[sl * w * 16].ReinterpretCast<float>();
        Brcb(stage, buffers.sum, 8, BrcbRepeatParams{1, 8});
        SetFlag<HardEvent::V_MTE3>(event_t(sl));
        WaitFlag<HardEvent::V_MTE3>(event_t(sl));
        DataCopyPad(
            yf[uint64_t(job / 8) * t.stridey + (job % 8) * w * 64], stage, DataCopyExtParams{w, 4, 0, 252, 0});
    } else {
        Cast(buffers.converted.ReinterpretCast<bfloat16_t>(), buffers.sum, RoundMode::CAST_RINT, w);
        PipeBarrier<PIPE_V>();
        Brcb(buffers.staged[sl * w * 16], buffers.converted, 8, BrcbRepeatParams{1, 8});
        SetFlag<HardEvent::V_MTE3>(event_t(sl));
        WaitFlag<HardEvent::V_MTE3>(event_t(sl));
        DataCopyPad(
            yg[uint64_t(job / 8) * t.stridey + (job % 8) * w * 64],
            buffers.staged[sl * w * 16].ReinterpretCast<bfloat16_t>(), DataCopyExtParams{w, 2, 0, 126, 0});
    }
}

static __aicore__ inline void BuildSparseBfloatInputMap(BfSparse129Buffers& buffers, uint32_t period)
{
    CreateVecIndex(buffers.ix, 0, period);
    ArithProgression(buffers.seq, 4096, (1 << 24) / 129, period);
    PipeBarrier<PIPE_V>();
    ShiftRight(buffers.seq, buffers.seq, 24, period);
    PipeBarrier<PIPE_V>();
    Muls(buffers.seq, buffers.seq, int32_t(129), period);
    PipeBarrier<PIPE_V>();
    Sub(buffers.ix, buffers.ix, buffers.seq, period);
    PipeBarrier<PIPE_V>();
    Muls(buffers.ix, buffers.ix, -32, period);
    PipeBarrier<PIPE_V>();
    Adds(buffers.ix, buffers.ix, 128 * 32, period);
}

extern "C" __global__ __aicore__ void gemv_sb_bf_sparse129(
    GM_ADDR a, GM_ADDR x, GM_ADDR y, GemvStridedBatchedTilingData t)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    constexpr uint32_t k = 129;
    constexpr uint32_t w = 64;
    constexpr uint32_t period = 8 * k;
    constexpr uint32_t cap = w * k;
    auto ag = gemv_sb::BindGlobalTensor<bfloat16_t>(a);
    auto xg = gemv_sb::BindGlobalTensor<bfloat16_t>(x);
    auto yg = gemv_sb::BindGlobalTensor<bfloat16_t>(y);
    BfSparse129Buffers buffers;
    BuildSparseBfloatInputMap(buffers, period);
    uint64_t lmask[2] = {0x80c0e0f0f8fcfeffULL, 0};
    uint64_t rmask[2] = {0xff7f3f1f0f070301ULL, 0};
    uint64_t center[2] = {0xfffe, 0};
    const uint32_t total = t.batchCount * 8;
    const uint32_t start = uint64_t(total) * GetBlockIdx() / GetBlockNum();
    const uint32_t stop = uint64_t(total) * (GetBlockIdx() + 1) / GetBlockNum();
    const DataCopyPadExtParams<bfloat16_t> np{false, 0, 0, bfloat16_t(0)};
    for (uint32_t turn = start; turn <= stop; ++turn) {
        CopyBfSparse129Tile(t, ag, xg, buffers, start, stop, np, turn);
        if (turn == start)
            continue;
        const uint32_t job = turn - 1;
        const uint32_t sl = (job - start) % 2;
        WaitFlag<HardEvent::MTE2_V>(event_t(sl));
        if (job == start || job % 8 == 0) {
            Gather(buffers.gathered, buffers.rx[sl * 129 * 16], buffers.ix.ReinterpretCast<uint32_t>(), 0, period);
            PipeBarrier<PIPE_V>();
            Cast(buffers.coeff, buffers.gathered.ReinterpretCast<bfloat16_t>(), RoundMode::CAST_NONE, period);
            PipeBarrier<PIPE_V>();
            for (uint32_t n = 1; n < 8; n *= 2) {
                DataCopy(buffers.coeff[n * period], buffers.coeff, n * period);
                PipeBarrier<PIPE_V>();
            }
        }
        Cast(buffers.prod, buffers.raw[sl * cap].ReinterpretCast<bfloat16_t>(), RoundMode::CAST_NONE, cap);
        PipeBarrier<PIPE_V>();
        Mul(buffers.prod, buffers.prod, buffers.coeff, cap);
        PipeBarrier<PIPE_V>();
        for (unsigned r = 0; r < 8; ++r)
            BlockReduceSum(buffers.body[r * 128], buffers.prod[r * period], 16, 64, 1, 1, 8);
        ReduceBfSparse129Tile(buffers, lmask, rmask, center);
        WriteSparseBfloatTile(t, y, yg, buffers, job, sl);
        if (job + 2 < stop)
            SetFlag<HardEvent::MTE3_MTE2>(event_t(sl));
    }
    PipeBarrier<PIPE_ALL>();
}
aclError LaunchSparse129(
    uint32_t blocks, void* stream, uint8_t* a, uint8_t* x, uint8_t* y, GemvStridedBatchedTilingData t)
{
    (void)aclrtGetLastError(ACL_RT_THREAD_LEVEL);
    gemv_sb_bf_sparse129<<<blocks, nullptr, stream>>>(a, x, y, t);
    return aclrtGetLastError(ACL_RT_THREAD_LEVEL);
}

template <class I>
static __aicore__ inline void AccumulateBfloatTile(
    LocalTensor<I>& raw, LocalTensor<float> sum, LocalTensor<float> val, LocalTensor<float> wx, uint32_t count,
    uint32_t size, const BinaryRepeatParams& rep, uint32_t wave)
{
    constexpr uint32_t k = 128;
    constexpr uint32_t cols = 16;
    constexpr uint32_t cap = 512 * cols;
    if (wave) {
        const unsigned tile = wave - 1;
        const unsigned slot = tile % 2;
        WaitFlag<HardEvent::MTE2_V>(event_t(slot));
        Cast(val, raw[slot * cap], RoundMode::CAST_NONE, size);
        if (tile + 2 < k / cols)
            SetFlag<HardEvent::V_MTE2>(event_t(slot));
        PipeBarrier<PIPE_V>();
        for (unsigned r = 0; r < count; r += 64) {
            const uint32_t l = count - r < 64 ? count - r : 64;
            if (!tile)
                Mul(sum[r], val[r], wx[tile * cols * 8], l, cols, rep);
            else
                MulAddDst(sum[r], val[r], wx[tile * cols * 8], l, cols, rep);
        }
        PipeBarrier<PIPE_V>();
    }
}

template <class I>
struct BfRowTilesBuffers {
    static constexpr uint32_t k = 128;
    static constexpr uint32_t cols = 16;
    static constexpr uint32_t cap = 512 * cols;
    LocalTensor<I> raw{TPosition::VECCALC, 0, cap * 2};
    LocalTensor<I> rx{TPosition::VECCALC, 32800, k};
    LocalTensor<I> out{TPosition::VECCALC, 33120, 512};
    LocalTensor<float> sum{TPosition::VECCALC, 34208, cap};
    LocalTensor<float> val{TPosition::VECCALC, 67008, cap};
    LocalTensor<float> xt{TPosition::VECCALC, 99840, k};
    LocalTensor<float> wx{TPosition::VECCALC, 100416, k * 8};
    LocalTensor<int32_t> rev{TPosition::VECCALC, 104576, 512};
};

template <class I>
static __aicore__ inline void GatherBfRowTilesLanes(
    GlobalTensor<I>& ag, BfRowTilesBuffers<I>& buffers, const DataCopyPadExtParams<I>& pad, uint32_t count,
    uint32_t pitch, uint32_t size, uint64_t base)
{
    constexpr uint32_t m = 2047;
    constexpr uint32_t k = 128;
    constexpr uint32_t cols = 16;
    constexpr uint32_t cap = 512 * cols;
    Cast(buffers.xt, buffers.rx, RoundMode::CAST_NONE, k);
    PipeBarrier<PIPE_V>();
    Brcb(buffers.wx, buffers.xt, k / 8, BrcbRepeatParams{1, 8});
    const BinaryRepeatParams rep{1, 1, 0, uint8_t(pitch / 8), uint8_t(pitch / 8), 1};
    for (uint32_t wave = 0; wave <= k / cols; ++wave) {
        if (wave < k / cols) {
            const unsigned slot = wave % 2;
            if (wave >= 2)
                WaitFlag<HardEvent::V_MTE2>(event_t(slot));
            DataCopyPad(
                buffers.raw[slot * cap], ag[base + wave * cols * m],
                DataCopyExtParams{cols, count * 2, (m - count) * 2, 0, 0}, pad);
            SetFlag<HardEvent::MTE2_V>(event_t(slot));
        }
        AccumulateBfloatTile<I>(buffers.raw, buffers.sum, buffers.val, buffers.wx, count, size, rep, wave);
    }
    for (unsigned n = cols / 2; n; n /= 2) {
        Add(buffers.sum, buffers.sum, buffers.sum[n * pitch], n * pitch);
        PipeBarrier<PIPE_V>();
    }
}

template <class I, class O>
static __aicore__ inline void StoreBfRowTilesOutput(
    GemvStridedBatchedTilingData& t, GlobalTensor<O>& yg, BfRowTilesBuffers<I>& buffers, LocalTensor<half>& sparseOut,
    uint32_t b, uint32_t lo, uint32_t count)
{
    Muls(buffers.val, buffers.sum, t.alpha, count);
    PipeBarrier<PIPE_V>();
    Cast(buffers.out, buffers.val, RoundMode::CAST_RINT, count);
    PipeBarrier<PIPE_V>();
    Brcb(sparseOut, buffers.out.template ReinterpretCast<half>(), (count + 7) / 8, BrcbRepeatParams{1, 8});
    SetFlag<HardEvent::V_MTE3>(EVENT_ID2);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID2);
    DataCopyPad(
        yg[uint64_t(b) * t.stridey + uint64_t(lo) * 31], sparseOut.ReinterpretCast<I>(),
        DataCopyExtParams{uint16_t(count), 2, 0, 60, 0});
}

template <class I, class O, bool reverseSeven>
__aicore__ inline void WriteBfloatRowBand(GemvStridedBatchedTilingData& t, GlobalTensor<O>& yg,
    BfRowTilesBuffers<I>& buffers, LocalTensor<half>& sparseOut, uint32_t b, uint32_t lo, uint32_t hi)
{
    constexpr uint32_t m = 2047;
    const uint32_t count = hi - lo;
    if constexpr (reverseSeven) {
        Gather(buffers.val, buffers.sum, buffers.rev.template ReinterpretCast<uint32_t>(), 0, count);
        PipeBarrier<PIPE_V>();
        Cast(buffers.out, buffers.val, RoundMode::CAST_RINT, count);
        PipeBarrier<PIPE_V>();
        Brcb(sparseOut, buffers.out.template ReinterpretCast<half>(), (count + 7) / 8, BrcbRepeatParams{1, 8});
        SetFlag<HardEvent::V_MTE3>(EVENT_ID2);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID2);
        DataCopyPad(
            yg[uint64_t(b) * t.stridey + uint64_t(m - hi) * 7], sparseOut.ReinterpretCast<O>(),
            DataCopyExtParams{uint16_t(count), 2, 0, 12, 0});
    } else if constexpr (sizeof(O) == 4) {
        Gather(buffers.val, buffers.sum, buffers.rev.template ReinterpretCast<uint32_t>(), 0, count);
        PipeBarrier<PIPE_V>();
        auto stage = sparseOut.ReinterpretCast<float>();
        Brcb(stage, buffers.val, (count + 7) / 8, BrcbRepeatParams{1, 8});
        SetFlag<HardEvent::V_MTE3>(EVENT_ID2);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID2);
        DataCopyPad(
            yg[uint64_t(b) * t.stridey + uint64_t(m - hi) * 3], stage,
            DataCopyExtParams{uint16_t(count), 4, 0, 8, 0});
    } else if (t.incx != 1) {
        StoreBfRowTilesOutput<I, O>(t, yg, buffers, sparseOut, b, lo, count);
    } else {
        Gather(buffers.val, buffers.sum, buffers.rev.template ReinterpretCast<uint32_t>(), 0, count);
        PipeBarrier<PIPE_V>();
        Cast(buffers.out, buffers.val, RoundMode::CAST_RINT, count);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID2);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID2);
        DataCopyPad(yg[uint64_t(b) * t.stridey + m - hi], buffers.out, DataCopyExtParams{1, count * 2, 0, 0, 0});
    }
    SetFlag<HardEvent::MTE3_V>(EVENT_ID2);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
    SetFlag<HardEvent::V_MTE2>(EVENT_ID2);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
}

template <bool reverseSeven>
__aicore__ inline uint32_t SelectBfloatRowBands(const GemvStridedBatchedTilingData& t, bool sparse)
{
    if constexpr (reverseSeven) {
        return 4;
    }
    const uint32_t perBatch = GetBlockNum() / t.batchCount;
    if (sparse) {
        return perBatch;
    }
    return perBatch < 4 ? 4 : gemv_sb::Smaller(perBatch, 8U);
}

template <class I, class O, bool reverseSeven = false>
__aicore__ inline void BfRowTiles(GM_ADDR a, GM_ADDR x, GM_ADDR y, GemvStridedBatchedTilingData t)
{
    TPipe pipe;
    constexpr uint32_t m = 2047;
    constexpr uint32_t k = 128;
    constexpr uint32_t cols = 16;
    auto ag = gemv_sb::BindGlobalTensor<I>(a);
    auto xg = gemv_sb::BindGlobalTensor<I>(x);
    auto yg = gemv_sb::BindGlobalTensor<O>(y);
    BfRowTilesBuffers<I> buffers;
    const bool sparse = t.incx != 1;
    const uint32_t bands = SelectBfloatRowBands<reverseSeven>(t, sparse);
    LocalTensor<half> sparseX(TPosition::VECCALC, 106624, 2048);
    LocalTensor<half> sparseOut(TPosition::VECCALC, 110720, 8192);
    LocalTensor<int32_t> xIndex(TPosition::VECCALC, 127104, 128);
    if (sparse) {
        ArithProgression(xIndex, t.incx < 0 ? int32_t((k - 1) * (-t.incx) * 2) : 0, int32_t(t.incx * 2), k);
        PipeBarrier<PIPE_V>();
    }
    const uint32_t jobs = t.batchCount * bands;
    const DataCopyPadExtParams<I> pad{false, 0, 0, I(0)};
    for (uint32_t j = GetBlockIdx(); j < jobs; j += GetBlockNum()) {
        const uint32_t b = j / bands;
        const uint32_t p = j % bands;
        const uint32_t lo = m * p / bands;
        const uint32_t hi = m * (p + 1) / bands;
        const uint32_t count = hi - lo;
        const uint32_t pitch = (count + 15) / 16 * 16;
        const uint32_t size = cols * pitch;
        const uint64_t base = uint64_t(b) * t.strideA + lo;
        if (sparse)
            DataCopyPad(
                sparseX.ReinterpretCast<I>(), xg[uint64_t(b) * t.stridex],
                DataCopyExtParams{1, uint32_t((1 + (k - 1) * (t.incx < 0 ? -t.incx : t.incx)) * 2), 0, 0, 0}, pad);
        else
            DataCopyPad(buffers.rx, xg[uint64_t(b) * t.stridex], DataCopyExtParams{1, k * 2, 0, 0, 0}, pad);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
        ArithProgression(buffers.rev, int32_t(count - 1) * 4, -4, count);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
        if (sparse) {
            Gather(buffers.rx.template ReinterpretCast<half>(), sparseX, xIndex.ReinterpretCast<uint32_t>(), 0, k);
            PipeBarrier<PIPE_V>();
        }
        GatherBfRowTilesLanes<I>(ag, buffers, pad, count, pitch, size, base);
        WriteBfloatRowBand<I, O, reverseSeven>(t, yg, buffers, sparseOut, b, lo, hi);
    }
}
// Multiply four coalesced columns with vector-broadcast x and collapse their row phases.
static __aicore__ inline void AccumulateCoalescedRows(
    GlobalTensor<bfloat16_t>& a, LocalTensor<bfloat16_t>& raw, LocalTensor<float> fp, LocalTensor<float> acc,
    LocalTensor<float> vx, LocalTensor<half>& packed, uint64_t base, LocalTensor<uint32_t>& ordered)
{
    constexpr unsigned m = 2047;
    constexpr unsigned k = 128;
    constexpr unsigned pitch = 2048;
    constexpr unsigned bank = 8 * pitch;
    PipeBarrier<PIPE_V>();
    SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
    Gather(packed, raw.ReinterpretCast<half>(), ordered, 0, k);
    PipeBarrier<PIPE_V>();
    Cast(vx, packed.ReinterpretCast<bfloat16_t>(), RoundMode::CAST_NONE, k);
    Duplicate(acc, 0.0f, 4 * pitch);
    SetFlag<HardEvent::V_S>(EVENT_ID2);
    WaitFlag<HardEvent::V_S>(EVENT_ID2);
    SetFlag<HardEvent::V_MTE2>(EVENT_ID2);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
    for (unsigned wave = 0; wave <= k / 8; ++wave) {
        if (wave < k / 8) {
            const auto ev = event_t(wave % 2);
            if (wave >= 2)
                WaitFlag<HardEvent::V_MTE2>(ev);
            DataCopyPad(
                raw[(wave % 2) * bank], a[base + wave * 8 * m], DataCopyExtParams{8, m * 2, 0, 0, 0},
                DataCopyPadExtParams<bfloat16_t>{false, 0, 0, bfloat16_t(0)});
            SetFlag<HardEvent::MTE2_V>(ev);
        }
        if (wave) {
            unsigned j = wave - 1;
            auto ev = event_t(j % 2);
            WaitFlag<HardEvent::MTE2_V>(ev);
            Cast(fp, raw[(j % 2) * bank], RoundMode::CAST_NONE, bank);
            PipeBarrier<PIPE_V>();
            if (j + 2 < k / 8)
                SetFlag<HardEvent::V_MTE2>(ev);
            for (unsigned h = 0; h < 2; ++h) {
                for (unsigned c = 0; c < 4; ++c)
                    Axpy(acc[c * pitch], fp[(h * 4 + c) * pitch], vx.GetValue(8 * j + h * 4 + c), pitch);
                PipeBarrier<PIPE_V>();
            }
        }
    }
    Add(acc, acc, acc[2 * pitch], 2 * pitch);
    PipeBarrier<PIPE_V>();
    Add(acc, acc, acc[pitch], pitch);
    PipeBarrier<PIPE_V>();
}

static __aicore__ inline void BuildCoalescedBfloatRowsOffsets(LocalTensor<float>& acc, LocalTensor<int32_t>& idx)
{
    constexpr unsigned pitch = 2048;
    constexpr unsigned cap = 3584;
    auto pos = idx[cap];
    auto q = idx[2 * cap];
    auto tmp = idx[3 * cap];
    auto mask = acc[2 * pitch].ReinterpretCast<uint8_t>();
    auto maskFp = tmp.ReinterpretCast<float>();
    ArithProgression(pos, 0, 1, cap);
    ArithProgression(q, 0, 9363, cap);
    PipeBarrier<PIPE_V>();
    ShiftRight(q, q, 16, cap);
    PipeBarrier<PIPE_V>();
    Muls(tmp, q, 7, cap);
    PipeBarrier<PIPE_V>();
    Sub(tmp, pos, tmp, cap);
    PipeBarrier<PIPE_V>();
    Cast(maskFp, tmp, RoundMode::CAST_NONE, cap);
    PipeBarrier<PIPE_V>();
    CompareScalar(mask, maskFp, 0.f, CMPMODE::EQ, cap);
    Adds(q, q, int32_t(cap), cap);
    PipeBarrier<PIPE_V>();
    Select(
        idx.ReinterpretCast<float>(), mask, q.ReinterpretCast<float>(), pos.ReinterpretCast<float>(),
        SELMODE::VSEL_TENSOR_TENSOR_MODE, cap);
    PipeBarrier<PIPE_V>();
    Muls(idx, idx, 2, cap);
}

static __aicore__ inline void StoreCoalescedBfloatRowsOutput(
    const GemvStridedBatchedTilingData& t, GlobalTensor<half>& y, LocalTensor<bfloat16_t>& raw, LocalTensor<float> fp,
    LocalTensor<float> acc, LocalTensor<int32_t> reverse, uint32_t batch, LocalTensor<uint32_t>& ordered)
{
    constexpr unsigned m = 2047;
    constexpr unsigned pitch = 2048;
    constexpr unsigned cap = 3584;
    auto joint = raw.ReinterpretCast<half>();
    auto out = joint[2 * cap];
    auto idx = fp.ReinterpretCast<int32_t>();
    BuildCoalescedBfloatRowsOffsets(acc, idx);
    ArithProgression(reverse, int32_t((m - 1) * 2), -2, m);
    auto native = acc[pitch].ReinterpretCast<half>();
    auto rev = acc[3 * pitch].ReinterpretCast<half>();
    Cast(native.ReinterpretCast<bfloat16_t>(), acc, RoundMode::CAST_RINT, m);
    PipeBarrier<PIPE_V>();
    Gather(rev, native, ordered, 0, m);
    PipeBarrier<PIPE_V>();
    for (unsigned row = 0; row < m; row += 512) {
        const unsigned count = m - row < 512 ? m - row : 512;
        const unsigned extent = (count - 1) * 7 + 1;
        const uint64_t baseY = uint64_t(batch) * t.stridey + row * 7;
        DataCopyPad(
            joint, y[baseY], DataCopyExtParams{1, extent * 2, 0, 0, 0},
            DataCopyPadExtParams<half>{false, 0, 0, half(0)});
        DataCopy(joint[cap], rev[row], (count + 15) / 16 * 16);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID3);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID3);
        PipeBarrier<PIPE_V>();
        Gather(out, joint, idx.ReinterpretCast<uint32_t>(), 0, extent);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID3);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID3);
        DataCopyPad(y[baseY], out, DataCopyExtParams{1, extent * 2, 0, 0, 0});
        SetFlag<HardEvent::MTE3_V>(EVENT_ID3);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID3);
        SetFlag<HardEvent::V_MTE2>(EVENT_ID3);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID3);
    }
}

__aicore__ inline void CoalescedBfloatRows(GM_ADDR ma, GM_ADDR ve, GM_ADDR dest, const GemvStridedBatchedTilingData& t)
{
    TPipe pipe;
    constexpr unsigned k = 128;
    constexpr unsigned pitch = 2048;
    constexpr unsigned bank = 8 * pitch;
    GlobalTensor<bfloat16_t> a;
    GlobalTensor<bfloat16_t> x;
    a.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(ma));
    x.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(ve));
    GlobalTensor<half> y;
    y.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(dest));
    LocalTensor<bfloat16_t> raw(TPosition::VECCALC, 0, 2 * bank);
    LocalTensor<float> fp(TPosition::VECCALC, 65536, bank);
    LocalTensor<float> acc(TPosition::VECCALC, 131072, 4 * pitch);
    LocalTensor<float> vx(TPosition::VECCALC, 163840, k);
    LocalTensor<int32_t> reverse(TPosition::VECCALC, 164352, 2048);
    LocalTensor<half> packed(TPosition::VECCALC, 172544, k);
    const uint32_t batch = GetBlockIdx();
    if (batch >= t.batchCount)
        return;
    const uint64_t base = uint64_t(batch) * t.strideA;
    auto ordered = reverse.ReinterpretCast<uint32_t>();
    DataCopyPad(
        raw, x[uint64_t(batch) * t.stridex], DataCopyExtParams{1, 2034, 0, 0, 0},
        DataCopyPadExtParams<bfloat16_t>{false, 0, 0, bfloat16_t(0)});
    ArithProgression(reverse, 0, 16, k);
    AccumulateCoalescedRows(a, raw, fp, acc, vx, packed, base, ordered);
    StoreCoalescedBfloatRowsOutput(t, y, raw, fp, acc, reverse, batch, ordered);
}
template <unsigned width>
static __aicore__ inline void AccumulateAlignedStripe(
    GlobalTensor<bfloat16_t>& a, unsigned count, LocalTensor<bfloat16_t>& raw, LocalTensor<float> fp,
    LocalTensor<float> acc, LocalTensor<float> vx, uint64_t base)
{
    constexpr unsigned m = 2047;
    constexpr unsigned k = 128;
    constexpr unsigned cols = 16;
    constexpr unsigned bank = width * cols;
    Duplicate(acc, 0.f, 4 * width);
    SetFlag<HardEvent::V_S>(EVENT_ID2);
    WaitFlag<HardEvent::V_S>(EVENT_ID2);
    SetFlag<HardEvent::V_MTE2>(EVENT_ID2);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
    for (unsigned wave = 0; wave <= k / cols; ++wave) {
        if (wave < k / cols) {
            auto ev = event_t(wave % 2);
            if (wave >= 2)
                WaitFlag<HardEvent::V_MTE2>(ev);
            DataCopyPad(
                raw[(wave % 2) * bank], a[base + wave * cols * m],
                DataCopyExtParams{cols, count * 2, (m - count) * 2, 0, 0},
                DataCopyPadExtParams<bfloat16_t>{false, 0, 0, bfloat16_t(0)});
            SetFlag<HardEvent::MTE2_V>(ev);
        }
        if (wave) {
            const unsigned j = wave - 1;
            auto ev = event_t(j % 2);
            WaitFlag<HardEvent::MTE2_V>(ev);
            Cast(fp, raw[(j % 2) * bank], RoundMode::CAST_NONE, bank);
            PipeBarrier<PIPE_V>();
            if (j + 2 < k / cols)
                SetFlag<HardEvent::V_MTE2>(ev);
            for (unsigned h = 0; h < cols / 4; ++h) {
                for (unsigned c = 0; c < 4; ++c)
                    Axpy(acc[c * width], fp[(4 * h + c) * width], vx.GetValue(j * cols + 4 * h + c), width);
                PipeBarrier<PIPE_V>();
            }
        }
    }
    Add(acc, acc, acc[2 * width], 2 * width);
    PipeBarrier<PIPE_V>();
    Add(acc, acc, acc[width], width);
    PipeBarrier<PIPE_V>();
}

template <unsigned inc>
static __aicore__ inline void BuildAlignedFloatStripeOffsets(
    const GemvStridedBatchedTilingData& t, GlobalTensor<bfloat16_t>& x, unsigned batch, LocalTensor<bfloat16_t>& raw,
    LocalTensor<int32_t>& map, LocalTensor<half>& packed)
{
    constexpr unsigned k = 128;
    if constexpr (inc == 1) {
        DataCopy(packed.ReinterpretCast<bfloat16_t>(), x[uint64_t(batch) * t.stridex], k);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
    } else {
        DataCopyPad(
            raw, x[uint64_t(batch) * t.stridex], DataCopyExtParams{1, ((k - 1) * inc + 1) * 2, 0, 0, 0},
            DataCopyPadExtParams<bfloat16_t>{false, 0, 0, bfloat16_t(0)});
        ArithProgression(map, 0, int32_t(inc * 2), k);
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
        Gather(packed, raw.ReinterpretCast<half>(), map.ReinterpretCast<uint32_t>(), 0, k);
        PipeBarrier<PIPE_V>();
    }
}

template <unsigned width>
struct AlignedFloatStripeBuffers {
    static constexpr unsigned k = 128;
    static constexpr unsigned cols = 16;
    static constexpr unsigned bank = width * cols;
    LocalTensor<bfloat16_t> raw{TPosition::VECCALC, 0, 2 * bank};
    LocalTensor<float> fp{TPosition::VECCALC, 65536, bank};
    LocalTensor<float> acc{TPosition::VECCALC, 131072, 4 * width};
    LocalTensor<float> vx{TPosition::VECCALC, 149504, k};
    LocalTensor<int32_t> map{TPosition::VECCALC, 150016, 2048};
    LocalTensor<half> packed{TPosition::VECCALC, 158208, k};
};

template <unsigned width>
static __aicore__ inline void BuildAlignedFloatStripeMaskOffsets(
    unsigned count, AlignedFloatStripeBuffers<width>& buffers, unsigned extent, uint64_t offset,
    GlobalTensor<half>& bits, LocalTensor<half>& old)
{
    auto converted = buffers.raw;
    DataCopyPad(
        old, bits[offset], DataCopyExtParams{1, extent * 2, 0, 0, 0},
        DataCopyPadExtParams<half>{false, 0, 0, half(0)});
    Cast(converted, buffers.acc, RoundMode::CAST_RINT, count);
    ArithProgression(buffers.map, 0, 1, 2 * width);
    PipeBarrier<PIPE_V>();
    ShiftRight(buffers.map, buffers.map, 1, 2 * width);
    PipeBarrier<PIPE_V>();
    Muls(buffers.map, buffers.map, 2, 2 * width);
    PipeBarrier<PIPE_V>();
    SetFlag<HardEvent::MTE2_V>(EVENT_ID3);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID3);
    uint64_t mask[2] = {0x5555555555555555ULL, 0x5555555555555555ULL};
    Gather(
        old, converted.template ReinterpretCast<half>(), buffers.map.template ReinterpretCast<uint32_t>(), 0, mask,
        (extent + 127) / 128, 8);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID3);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID3);
}

template <unsigned width, class OutType>
static __aicore__ inline void StoreAlignedFloatStripeOutput(
    GlobalTensor<float>& y, AlignedFloatStripeBuffers<width>& buffers, OutType& out, unsigned extent, uint64_t offset)
{
    DataCopyPad(
        out, y[offset], DataCopyExtParams{1, extent * 4, 0, 0, 0}, DataCopyPadExtParams<float>{false, 0, 0, 0});
    ArithProgression(buffers.map, 0, 1, 2 * width);
    PipeBarrier<PIPE_V>();
    ShiftRight(buffers.map, buffers.map, 1, 2 * width);
    PipeBarrier<PIPE_V>();
    Muls(buffers.map, buffers.map, 4, 2 * width);
    PipeBarrier<PIPE_V>();
    SetFlag<HardEvent::MTE2_V>(EVENT_ID3);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID3);
    uint64_t active[2] = {0x5555555555555555ULL, 0};
    Gather(out, buffers.acc, buffers.map.template ReinterpretCast<uint32_t>(), 0, active, (extent + 63) / 64, 8);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID3);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID3);
    DataCopyPad(y[offset], out, DataCopyExtParams{1, extent * 4, 0, 0, 0});
}

template <unsigned width, unsigned inc>
__aicore__ inline void AlignedFloatStripe(GM_ADDR ma, GM_ADDR ve, GM_ADDR dest, const GemvStridedBatchedTilingData& t)
{
    TPipe pipe;
    constexpr unsigned m = 2047;
    constexpr unsigned k = 128;
    constexpr unsigned slices = 2048 / width;
    GlobalTensor<bfloat16_t> a;
    GlobalTensor<bfloat16_t> x;
    a.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(ma));
    x.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(ve));
    GlobalTensor<float> y;
    y.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(dest));
    const unsigned block = GetBlockIdx();
    const unsigned batch = block / slices;
    const unsigned row = (block % slices) * width;
    const unsigned count = (row + width > m ? m - row : width);
    AlignedFloatStripeBuffers<width> buffers;
    const uint64_t base = uint64_t(batch) * t.strideA + row;
    BuildAlignedFloatStripeOffsets<inc>(t, x, batch, buffers.raw, buffers.map, buffers.packed);
    Cast(buffers.vx, buffers.packed.template ReinterpretCast<bfloat16_t>(), RoundMode::CAST_NONE, k);
    AccumulateAlignedStripe<width>(a, count, buffers.raw, buffers.fp, buffers.acc, buffers.vx, base);
    auto out = buffers.fp;
    if constexpr (inc == 1) {
        ArithProgression(buffers.map, int32_t((count - 1) * 4), -4, count);
        PipeBarrier<PIPE_V>();
        Gather(out, buffers.acc, buffers.map.template ReinterpretCast<uint32_t>(), 0, count);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID3);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID3);
        DataCopyPad(y[uint64_t(batch) * t.stridey + m - row - count], out, DataCopyExtParams{1, count * 4, 0, 0, 0});
    } else {
        const unsigned extent = count * 2 - 1;
        const uint64_t offset = uint64_t(batch) * t.stridey + row * 2;
        SetFlag<HardEvent::V_MTE2>(EVENT_ID3);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID3);
        if (t.dtype == 3) {
            GlobalTensor<bfloat16_t> yb;
            yb.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(dest));
            GlobalTensor<half> bits;
            bits.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(dest));
            auto old = out.template ReinterpretCast<half>();
            BuildAlignedFloatStripeMaskOffsets<width>(count, buffers, extent, offset, bits, old);
            DataCopyPad(
                yb[offset], old.template ReinterpretCast<bfloat16_t>(), DataCopyExtParams{1, extent * 2, 0, 0, 0});
            return;
        }
        StoreAlignedFloatStripeOutput<width>(y, buffers, out, extent, offset);
    }
}
static __aicore__ inline void ReduceReverseFloatRows(
    const GemvStridedBatchedTilingData& t, unsigned b, GlobalTensor<bfloat16_t>& a, LocalTensor<bfloat16_t>& raw,
    LocalTensor<float> xf, LocalTensor<float> w, LocalTensor<float> fp, LocalTensor<float> acc)
{
    constexpr unsigned rows = 32;
    constexpr unsigned cols = 128;
    constexpr unsigned bank = rows * cols;
    constexpr unsigned k = 1000;
    PipeBarrier<PIPE_V>();
    Brcb(w, xf, k / 8, BrcbRepeatParams{1, 8});
    PipeBarrier<PIPE_V>();
    const BinaryRepeatParams rep{1, 1, 0, 4, 4, 1};
    for (unsigned wave = 0; wave <= 8; ++wave) {
        if (wave < 8) {
            const unsigned nc = wave == 7 ? k - 7 * cols : cols;
            auto e = event_t(wave % 2);
            if (wave >= 2)
                WaitFlag<HardEvent::V_MTE2>(e);
            DataCopyPad(
                raw[(wave % 2) * bank], a[uint64_t(b) * t.strideA + wave * bank],
                DataCopyExtParams{1, nc * rows * 2, 0, 0, 0},
                DataCopyPadExtParams<bfloat16_t>{false, 0, 0, bfloat16_t(0)});
            SetFlag<HardEvent::MTE2_V>(e);
        }
        if (wave) {
            unsigned j = wave - 1;
            unsigned nc = j == 7 ? k - 7 * cols : cols;
            auto e = event_t(j % 2);
            WaitFlag<HardEvent::MTE2_V>(e);
            Cast(fp, raw[(j % 2) * bank], RoundMode::CAST_NONE, nc * rows);
            PipeBarrier<PIPE_V>();
            if (j + 2 < 8)
                SetFlag<HardEvent::V_MTE2>(e);
            if (j)
                MulAddDst(acc, fp, w[j * cols * 8], rows, nc, rep);
            else
                Mul(acc, fp, w, rows, nc, rep);
            PipeBarrier<PIPE_V>();
        }
    }
    for (unsigned nc = cols / 2; nc; nc /= 2) {
        Add(acc, acc, acc[nc * rows], nc * rows);
        PipeBarrier<PIPE_V>();
    }
    SetFlag<HardEvent::V_MTE3>(EVENT_ID2);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID2);
}

__aicore__ inline void ReversedNarrowFloat(GM_ADDR ma, GM_ADDR ve, GM_ADDR dest, const GemvStridedBatchedTilingData& t)
{
    TPipe pipe;
    constexpr unsigned rows = 32;
    constexpr unsigned cols = 128;
    constexpr unsigned bank = rows * cols;
    constexpr unsigned k = 1000;
    const unsigned b = GetBlockIdx();
    GlobalTensor<bfloat16_t> a;
    GlobalTensor<bfloat16_t> x;
    GlobalTensor<float> y;
    a.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(ma));
    x.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(ve));
    y.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(dest));
    LocalTensor<bfloat16_t> raw(TPosition::VECCALC, 0, 2 * bank);
    LocalTensor<bfloat16_t> xraw(TPosition::VECCALC, 16384, 1024);
    LocalTensor<half> reversed(TPosition::VECCALC, 18432, 1024);
    LocalTensor<int32_t> idx(TPosition::VECCALC, 20480, 1024);
    LocalTensor<float> xf(TPosition::VECCALC, 24576, 1024);
    LocalTensor<float> w(TPosition::VECCALC, 28672, 8192);
    LocalTensor<float> fp(TPosition::VECCALC, 61440, bank);
    LocalTensor<float> acc(TPosition::VECCALC, 77824, bank);
    DataCopyPad(
        xraw, x[uint64_t(b) * t.stridex], DataCopyExtParams{1, k * 2, 0, 0, 0},
        DataCopyPadExtParams<bfloat16_t>{false, 0, 0, bfloat16_t(0)});
    ArithProgression(idx, int32_t(2 * (k - 1)), -2, k);
    PipeBarrier<PIPE_V>();
    SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
    Gather(reversed, xraw.ReinterpretCast<half>(), idx.ReinterpretCast<uint32_t>(), 0, k);
    PipeBarrier<PIPE_V>();
    Cast(xf, reversed.ReinterpretCast<bfloat16_t>(), RoundMode::CAST_NONE, k);
    ReduceReverseFloatRows(t, b, a, raw, xf, w, fp, acc);
    DataCopy(y[uint64_t(b) * t.stridey], acc, rows);
}
__aicore__ inline void SparseHalfDot31Float(
    GM_ADDR mat, GM_ADDR vector, GM_ADDR dest, const GemvStridedBatchedTilingData& t)
{
    TPipe pipe;
    constexpr unsigned k = 31;
    constexpr unsigned pitch = 32;
    constexpr unsigned capacity = 160;
    const unsigned batch = GetBlockIdx() / 13;
    const unsigned segment = GetBlockIdx() % 13;
    const unsigned first = (segment * 128 / 13) * 16;
    const unsigned cols = ((segment + 1) * 128 / 13) * 16 - first;
    GlobalTensor<half> a;
    GlobalTensor<half> x;
    GlobalTensor<float> y;
    a.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(mat));
    x.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(vector));
    y.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(dest));
    LocalTensor<half> raw(TPosition::VECCALC, 0, capacity * pitch);
    LocalTensor<half> vx(TPosition::VECCALC, 10240, 2048);
    LocalTensor<half> compact(TPosition::VECCALC, 14336, pitch);
    LocalTensor<float> fp(TPosition::VECCALC, 14400, capacity * pitch);
    LocalTensor<float> weight(TPosition::VECCALC, 34880, pitch);
    LocalTensor<float> dots(TPosition::VECCALC, 35008, capacity);
    LocalTensor<float> stage(TPosition::VECCALC, 35648, capacity * 8);
    LocalTensor<int32_t> index(TPosition::VECCALC, 40768, pitch);
    DataCopyPad(
        vx, x[uint64_t(batch) * t.stridex], DataCopyExtParams{1, 3842, 0, 0, 0},
        DataCopyPadExtParams<half>{false, 0, 0, 0});
    DataCopyPad(
        raw, a[uint64_t(batch) * t.strideA + first * k], DataCopyExtParams{uint16_t(cols), k * 2, 0, 0, 0},
        DataCopyPadExtParams<half>{true, 0, 1, 0});
    ArithProgression(index, 0, 128, pitch);
    PipeBarrier<PIPE_V>();
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    Gather(compact, vx, index.ReinterpretCast<uint32_t>(), 0, k);
    Cast(fp, raw, RoundMode::CAST_NONE, cols * pitch);
    PipeBarrier<PIPE_V>();
    Cast(weight, compact, RoundMode::CAST_NONE, k);
    PipeBarrier<PIPE_V>();
    Mul(fp, fp, weight, k, cols, BinaryRepeatParams{1, 1, 1, 4, 4, 0});
    PipeBarrier<PIPE_V>();
    WholeReduceSum(dots, fp, k, cols, 1, 1, 4);
    PipeBarrier<PIPE_V>();
    Brcb(stage, dots, cols / 8, BrcbRepeatParams{1, 8});
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    DataCopyPad(y[uint64_t(batch) * t.stridey + first * 127], stage, DataCopyExtParams{uint16_t(cols), 4, 0, 504, 0});
}
static __aicore__ inline void DispatchBfRowTilesType(GM_ADDR a, GM_ADDR x, GM_ADDR y, GemvStridedBatchedTilingData& t)
{
    if (t.dtype == 4 && t.m == 32 && t.n == 1000) {
        ReversedNarrowFloat(a, x, y, t);
        return;
    }
    if ((t.dtype == 4 || t.dtype == 3) && t.incx == 3 && t.incy == 2 && t.batchCount == 16) {
        AlignedFloatStripe<1024, 3>(a, x, y, t);
        return;
    }
    if (t.dtype == 4 && t.incx == 1 && t.incy == -1 && t.batchCount == 8) {
        AlignedFloatStripe<512, 1>(a, x, y, t);
        return;
    }
    if (t.dtype == 3 && t.incy == -7) {
        CoalescedBfloatRows(a, x, y, t);
        return;
    }
    if (t.dtype == 0)
        BfRowTiles<half, half>(a, x, y, t);
    else if (t.dtype == 4)
        BfRowTiles<bfloat16_t, float>(a, x, y, t);
    else
        BfRowTiles<bfloat16_t, bfloat16_t>(a, x, y, t);
}

extern "C" __global__ __aicore__ void gemv_sb_bf_row_tiles(
    GM_ADDR a, GM_ADDR x, GM_ADDR y, GemvStridedBatchedTilingData t)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if (t.dtype == 2 && t.trans && t.m == 31 && t.n == 2048) {
        SparseHalfDot31Float(a, x, y, t);
        return;
    }
    DispatchBfRowTilesType(a, x, y, t);
}
aclError LaunchSmallTall(
    uint32_t blocks, void* stream, uint8_t* a, uint8_t* x, uint8_t* y, GemvStridedBatchedTilingData t)
{
    (void)aclrtGetLastError(ACL_RT_THREAD_LEVEL);
    gemv_sb_bf_row_tiles<<<blocks, nullptr, stream>>>(a, x, y, t);
    return aclrtGetLastError(ACL_RT_THREAD_LEVEL);
}

static __aicore__ inline void BuildFiveRowMaps(
    LocalTensor<int32_t> rowIndex, LocalTensor<int32_t> xidx, LocalTensor<int32_t> ymap)
{
    constexpr unsigned k = 256;
    constexpr unsigned g = 8;
    constexpr unsigned block = k * g;
    for (unsigned b = 0; b < g; ++b) {
        for (unsigned i = 0; i < 9; ++i)
            ymap.SetValue(9 * b + i, int32_t(2 * (i % 2 == 0 ? 80 + (i / 2) * 16 + b : 9 * b + i)));
    }
    SetFlag<HardEvent::S_V>(EVENT_ID3);
    WaitFlag<HardEvent::S_V>(EVENT_ID3);
    ArithProgression(rowIndex, 0, 10, block);

    for (uint32_t b = 0; b < g; ++b)
        ArithProgression(xidx[b * k], int32_t(b * 768 * 2), 6, k);
    PipeBarrier<PIPE_V>();
}

struct FiveRowBatchBuffers {
    static constexpr unsigned m = 5;
    static constexpr unsigned k = 256;
    static constexpr unsigned g = 8;
    static constexpr unsigned block = k * g;
    static constexpr unsigned all = m * block;
    LocalTensor<float> vals{TPosition::VECCALC, 0, all};
    LocalTensor<float> weights{TPosition::VECCALC, 144224, block};
    LocalTensor<int32_t> rowIndex{TPosition::VECCALC, 41024, all};
    LocalTensor<int32_t> xidx{TPosition::VECCALC, 135936, block};
    LocalTensor<half> reshaped{TPosition::VECCALC, 82048, all};
    LocalTensor<half> raw{TPosition::VECCALC, 102592, all};
    LocalTensor<half> xx{TPosition::VECCALC, 123136, 768 * g};
    LocalTensor<float> partial{TPosition::VECCALC, 152480, all / 8 + 64};
    LocalTensor<float> s64{TPosition::VECCALC, 157888, 256};
    LocalTensor<float> s128{TPosition::VECCALC, 158976, 128};
    LocalTensor<float> result{TPosition::VECCALC, 159552, 64};
    LocalTensor<half> out{TPosition::VECCALC, 159872, 96};
    LocalTensor<half> staged{TPosition::VECCALC, 160128, m * g * 16};
    LocalTensor<int32_t> ymap{TPosition::VECCALC, 161472, 96};
    LocalTensor<half> mixed{TPosition::VECCALC, 161920, 256};
    LocalTensor<half> finished{TPosition::VECCALC, 162496, 96};
};

template <class Lane>
static __aicore__ inline void ComputeFiveRowBatch(
    const GemvStridedBatchedTilingData& t, GlobalTensor<Lane>& ag, GlobalTensor<Lane>& xg, GlobalTensor<Lane>& yg,
    FiveRowBatchBuffers& buffers, const DataCopyPadExtParams<Lane>& z)
{
    constexpr unsigned m = 5;
    constexpr unsigned k = 256;
    constexpr unsigned g = 8;
    constexpr unsigned block = k * g;
    for (uint32_t b = GetBlockIdx() * g; b < t.batchCount; b += GetBlockNum() * g) {
        DataCopyPad(
            buffers.raw.ReinterpretCast<Lane>(), ag[uint64_t(b) * t.strideA],
            DataCopyExtParams{g, m * k * 2, uint32_t((t.strideA - m * k) * 2), 0, 0}, z);
        DataCopyPad(
            buffers.xx.ReinterpretCast<Lane>(), xg[uint64_t(b) * t.stridex],
            DataCopyExtParams{g, 766 * 2, uint32_t((t.stridex - 766) * 2), 0, 0}, z);
        DataCopyPad(
            buffers.mixed.ReinterpretCast<Lane>(), yg[uint64_t(b) * t.stridey],
            DataCopyExtParams{1, g * 9 * 2, 0, 0, 0}, z);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        Gather(buffers.reshaped, buffers.xx, buffers.xidx.ReinterpretCast<uint32_t>(), 0, block);
        PipeBarrier<PIPE_V>();
        Cast(buffers.weights, buffers.reshaped.ReinterpretCast<Lane>(), RoundMode::CAST_NONE, block);
        PipeBarrier<PIPE_V>();
        for (unsigned r = 0; r < m; ++r) {
            Gather(buffers.reshaped, buffers.raw, buffers.rowIndex.ReinterpretCast<uint32_t>(), r * 2, block);
            PipeBarrier<PIPE_V>();
            Cast(buffers.vals, buffers.reshaped.ReinterpretCast<Lane>(), RoundMode::CAST_NONE, block);
            PipeBarrier<PIPE_V>();
            Mul(buffers.vals, buffers.vals, buffers.weights, block);
            PipeBarrier<PIPE_V>();
            BlockReduceSum(buffers.partial, buffers.vals, block / 64, 64, 1, 1, 8);
            PipeBarrier<PIPE_V>();
            WholeReduceSum(buffers.s64, buffers.partial, 32, g, 1, 1, 4);
            PipeBarrier<PIPE_V>();
            Cast(buffers.mixed[80 + r * 16].ReinterpretCast<Lane>(), buffers.s64, RoundMode::CAST_RINT, g);
            PipeBarrier<PIPE_V>();
        }
        Gather(buffers.finished, buffers.mixed, buffers.ymap.ReinterpretCast<uint32_t>(), 0, 72);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopyPad(
            yg[uint64_t(b) * t.stridey], buffers.finished.ReinterpretCast<Lane>(),
            DataCopyExtParams{1, g * 9 * 2, 0, 0, 0});
        SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
        SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
    }
}

template <class Lane>
static __aicore__ inline void StoreFiveRowBatchOutput(
    const GemvStridedBatchedTilingData& t, GlobalTensor<Lane>& ag, GlobalTensor<Lane>& xg, GlobalTensor<Lane>& yg)
{
    FiveRowBatchBuffers buffers;
    BuildFiveRowMaps(buffers.rowIndex, buffers.xidx, buffers.ymap);
    const DataCopyPadExtParams<Lane> z{false, 0, 0, Lane(0)};
    ComputeFiveRowBatch<Lane>(t, ag, xg, yg, buffers, z);
}

template <class Lane>
__aicore__ inline void FiveRowBatch(GM_ADDR a, GM_ADDR x, GM_ADDR y, const GemvStridedBatchedTilingData& t)
{
    TPipe pipe;
    GlobalTensor<Lane> ag;
    GlobalTensor<Lane> xg;
    GlobalTensor<Lane> yg;
    ag.SetGlobalBuffer(reinterpret_cast<__gm__ Lane*>(a));
    xg.SetGlobalBuffer(reinterpret_cast<__gm__ Lane*>(x));
    yg.SetGlobalBuffer(reinterpret_cast<__gm__ Lane*>(y));
    StoreFiveRowBatchOutput<Lane>(t, ag, xg, yg);
}
extern "C" __global__ __aicore__ void gemv_sb_five_rows(GM_ADDR a, GM_ADDR x, GM_ADDR y, GemvStridedBatchedTilingData t)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if (t.dtype == 0)
        FiveRowBatch<half>(a, x, y, t);
    else
        FiveRowBatch<bfloat16_t>(a, x, y, t);
}
aclError LaunchFiveRows(
    uint32_t blocks, void* stream, uint8_t* a, uint8_t* x, uint8_t* y, GemvStridedBatchedTilingData t)
{
    (void)aclrtGetLastError(ACL_RT_THREAD_LEVEL);
    gemv_sb_five_rows<<<blocks, nullptr, stream>>>(a, x, y, t);
    return aclrtGetLastError(ACL_RT_THREAD_LEVEL);
}

struct HalfPackedLanesBuffers {
    static constexpr unsigned m = 256;
    static constexpr unsigned k = 64;
    static constexpr unsigned words = m * k;
    LocalTensor<half> raw{TPosition::VECCALC, 0, 2 * words};
    LocalTensor<half> xr{TPosition::VECCALC, 65536, 2 * 448};
    LocalTensor<half> xp{TPosition::VECCALC, 67328, 64};
    LocalTensor<float> stage{TPosition::VECCALC, 67584, words};
    LocalTensor<float> xb{TPosition::VECCALC, 133120, 64};
    LocalTensor<float> broadcast{TPosition::VECCALC, 133376, 512};
    LocalTensor<float> physical{TPosition::VECCALC, 135424, 4096};
    LocalTensor<int32_t> ix{TPosition::VECCALC, 151808, 64};
    LocalTensor<int32_t> iy{TPosition::VECCALC, 152064, 2048};
};

static __aicore__ inline void StoreHalfPackedLanesOutput(
    GemvStridedBatchedTilingData& t, GlobalTensor<float> y, HalfPackedLanesBuffers& buffers,
    const BinaryRepeatParams& mul, unsigned j, unsigned wave)
{
    constexpr unsigned m = 256;
    constexpr unsigned k = 64;
    constexpr unsigned words = m * k;
    constexpr unsigned yspan = 2041;
    if (wave) {
        unsigned slot = (wave - 1) % 2;
        unsigned b = j - GetBlockNum();
        WaitFlag<HardEvent::MTE2_V>(event_t(slot));
        Gather(buffers.xp, buffers.xr[slot * 448], buffers.ix.ReinterpretCast<uint32_t>(), 0, k);
        if (t.dtype == 4)
            Cast(buffers.stage, buffers.raw[slot * words].ReinterpretCast<bfloat16_t>(), RoundMode::CAST_NONE, words);
        else
            Cast(buffers.stage, buffers.raw[slot * words], RoundMode::CAST_NONE, words);
        PipeBarrier<PIPE_V>();
        if (b + 2 * GetBlockNum() < t.batchCount)
            SetFlag<HardEvent::V_MTE2>(event_t(slot));
        if (t.dtype == 4)
            Cast(buffers.xb, buffers.xp.ReinterpretCast<bfloat16_t>(), RoundMode::CAST_NONE, k);
        else
            Cast(buffers.xb, buffers.xp, RoundMode::CAST_NONE, k);
        PipeBarrier<PIPE_V>();
        Brcb(buffers.broadcast, buffers.xb, 8, BrcbRepeatParams{1, 8});
        PipeBarrier<PIPE_V>();
        for (unsigned row = 0; row < m; row += 64)
            Mul(buffers.stage[row], buffers.stage[row], buffers.broadcast, 64, k, mul);
        PipeBarrier<PIPE_V>();
        for (unsigned halfSize = words / 2; halfSize >= m; halfSize /= 2) {
            Add(buffers.stage, buffers.stage, buffers.stage[halfSize], halfSize);
            PipeBarrier<PIPE_V>();
        }
        uint64_t active[2] = {0x0101010101010101ULL, 0};
        Gather(buffers.physical[slot * 2048], buffers.stage, buffers.iy.ReinterpretCast<uint32_t>(), 0, active, 32, 8);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID2);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID2);
        DataCopyPad(
            y[uint64_t(b) * t.stridey], buffers.physical[slot * 2048], DataCopyExtParams{1, yspan * 4, 0, 0, 0});
        if (b + 2 * GetBlockNum() < t.batchCount)
            SetFlag<HardEvent::MTE3_MTE2>(event_t(slot));
    }
}

extern "C" __global__ __aicore__ void gemv_sb_half_packed_lanes(
    GM_ADDR ma, GM_ADDR ve, GM_ADDR dest, GemvStridedBatchedTilingData t)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    constexpr unsigned m = 256;
    constexpr unsigned k = 64;
    constexpr unsigned words = m * k;
    constexpr unsigned xspan = 442;
    constexpr unsigned yspan = 2041;
    GlobalTensor<half> a;
    GlobalTensor<half> x;
    GlobalTensor<float> y;
    a.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(ma));
    x.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(ve));
    y.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(dest));
    HalfPackedLanesBuffers buffers;
    ArithProgression(buffers.ix, 882, -14, k);
    CreateVecIndex(buffers.iy, 0, 2048);
    PipeBarrier<PIPE_V>();
    ShiftRight(buffers.iy, buffers.iy, 3, 2048);
    PipeBarrier<PIPE_V>();
    Muls(buffers.iy, buffers.iy, 4, 2048);
    const DataCopyPadExtParams<half> hp{false, 0, 0, 0};
    const DataCopyPadExtParams<float> fp{false, 0, 0, 0};
    const BinaryRepeatParams mul{1, 1, 0, 32, 32, 1};
    for (unsigned j = GetBlockIdx(), wave = 0; j < t.batchCount + GetBlockNum(); j += GetBlockNum(), ++wave) {
        if (j < t.batchCount) {
            unsigned slot = wave % 2;
            if (wave >= 2) {
                WaitFlag<HardEvent::V_MTE2>(event_t(slot));
                WaitFlag<HardEvent::MTE3_MTE2>(event_t(slot));
            }
            DataCopyPad(
                buffers.raw[slot * words], a[uint64_t(j) * t.strideA], DataCopyExtParams{1, words * 2, 0, 0, 0}, hp);
            DataCopyPad(
                buffers.xr[slot * 448], x[uint64_t(j) * t.stridex], DataCopyExtParams{1, xspan * 2, 0, 0, 0}, hp);
            DataCopyPad(
                buffers.physical[slot * 2048], y[uint64_t(j) * t.stridey], DataCopyExtParams{1, yspan * 4, 0, 0, 0},
                fp);
            SetFlag<HardEvent::MTE2_V>(event_t(slot));
        }
        StoreHalfPackedLanesOutput(t, y, buffers, mul, j, wave);
    }
    PipeBarrier<PIPE_ALL>();
}
aclError LaunchHalfPackedLanes(
    uint32_t blocks, void* stream, uint8_t* a, uint8_t* x, uint8_t* y, GemvStridedBatchedTilingData t)
{
    (void)aclrtGetLastError(ACL_RT_THREAD_LEVEL);
    gemv_sb_half_packed_lanes<<<blocks, nullptr, stream>>>(a, x, y, t);
    return aclrtGetLastError(ACL_RT_THREAD_LEVEL);
}

struct reverse33Buffers {
    static constexpr unsigned bank = 8448;
    LocalTensor<float> raw{TPosition::VECCALC, 0, 2 * bank};
    LocalTensor<float> dense{TPosition::VECCALC, 2 * bank * 4, 8192};
    LocalTensor<int32_t> amap{TPosition::VECCALC, 100352, 8192};
    LocalTensor<int32_t> amore{TPosition::VECCALC, 133120, 256};
    LocalTensor<int32_t> xmap{TPosition::VECCALC, 134144, 64};
    LocalTensor<int32_t> rev{TPosition::VECCALC, 134400, 256};
    LocalTensor<float> tail{TPosition::VECCALC, 135424, 256};
    LocalTensor<float> sums{TPosition::VECCALC, 136448, 256};
    LocalTensor<float> sorted{TPosition::VECCALC, 137472, 4096};
    LocalTensor<float> xs{TPosition::VECCALC, 153856, 528};
    LocalTensor<float> weights{TPosition::VECCALC, 155968, 64};
    LocalTensor<half> rawHalf{TPosition::VECCALC, 156224, 2 * bank};
    LocalTensor<half> coeffHalf{TPosition::VECCALC, 190016, 64};
};

static __aicore__ inline void Storereverse33Output(
    GemvStridedBatchedTilingData& t, GlobalTensor<float> y, reverse33Buffers& buffers, bool sparse,
    const BinaryRepeatParams& mult, uint64_t batch, unsigned slot, float last)
{
    constexpr unsigned n = 255;
    constexpr unsigned bank = 8448;
    constexpr unsigned pairs = n / 2;
    Gather(buffers.dense, buffers.raw[slot * bank], buffers.amap.ReinterpretCast<uint32_t>(), 0, n * 32);
    Gather(buffers.tail, buffers.raw[slot * bank], buffers.amore.ReinterpretCast<uint32_t>(), 0, n);
    PipeBarrier<PIPE_V>();
    if (batch + 2 * GetBlockNum() < t.batchCount)
        SetFlag<HardEvent::V_MTE2>(event_t(slot));
    Mul(buffers.dense, buffers.dense, buffers.weights, 64, pairs, mult);
    Mul(buffers.dense[pairs * 64], buffers.dense[pairs * 64], buffers.weights, 32);
    PipeBarrier<PIPE_V>();
    WholeReduceSum(buffers.sums, buffers.dense, 32, n, 1, 1, 4);
    PipeBarrier<PIPE_V>();
    Axpy(buffers.sums, buffers.tail, last, n);
    PipeBarrier<PIPE_V>();
    if (sparse)
        Brcb(buffers.sorted[slot * 2048], buffers.sums, 32, BrcbRepeatParams{1, 8});
    else
        Gather(buffers.sorted[slot * 2048], buffers.sums, buffers.rev.ReinterpretCast<uint32_t>(), 0, n);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID2);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID2);
    if (sparse)
        DataCopyPad(
            y[batch * t.stridey], buffers.sorted[slot * 2048],
            DataCopyExtParams{n, 4, 0, uint32_t((t.incy - 1) * 4), 0});
    else
        DataCopyPad(y[batch * t.stridey], buffers.sorted[slot * 2048], DataCopyExtParams{1, n * 4, 0, 0, 0});
    if (batch + 2 * GetBlockNum() < t.batchCount)
        SetFlag<HardEvent::MTE3_V>(event_t(slot));
}

static __aicore__ inline void Buildreverse33Offsets(reverse33Buffers& buffers, bool sparse)
{
    constexpr unsigned n = 255;
    auto idx = buffers.dense.ReinterpretCast<int32_t>();
    CreateVecIndex(idx, 0, n * 32);
    PipeBarrier<PIPE_V>();
    ShiftRight(buffers.amap, idx, 5, n * 32);
    PipeBarrier<PIPE_V>();
    Add(buffers.amap, idx, buffers.amap, n * 32);
    PipeBarrier<PIPE_V>();
    Muls(buffers.amap, buffers.amap, 4, n * 32);
    ArithProgression(buffers.amore, 32 * 4, 33 * 4, n);
    ArithProgression(buffers.rev, int32_t((n - 1) * 4), -4, n);
    const int32_t firstX = sparse ? 0 : 32 * 4;
    const int32_t stepX = sparse ? 32 : -4;
    ArithProgression(buffers.xmap, firstX, stepX, 32);
    ArithProgression(buffers.xmap[32], firstX, stepX, 32);
}

static __aicore__ inline void LoadReverseColumnTile(const GemvStridedBatchedTilingData& t,
    GM_ADDR ma, GM_ADDR ve, reverse33Buffers& buffers, uint64_t b, unsigned slot)
{
    constexpr unsigned m = 33;
    constexpr unsigned area = m * 255;
    constexpr unsigned bank = 8448;
    GlobalTensor<half> ah;
    GlobalTensor<half> xh;
    GlobalTensor<float> a;
    GlobalTensor<float> x;
    ah.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(ma));
    xh.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(ve));
    a.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(ma));
    x.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(ve));
    const DataCopyPadExtParams<float> fp{false, 0, 0, 0};
    if (t.dtype == 2) {
        DataCopyPad(
            buffers.rawHalf[slot * bank], ah[b * t.strideA], DataCopyExtParams{1, area * 2, 0, 0, 0},
            DataCopyPadExtParams<half>{false, 0, 0, half(0)});
        DataCopyPad(
            buffers.xs[slot * 264].ReinterpretCast<half>(), xh[b * t.stridex],
            DataCopyExtParams{m, 2, 126, 0, 0}, DataCopyPadExtParams<half>{false, 0, 0, half(0)});
    } else {
        DataCopyPad(buffers.raw[slot * bank], a[b * t.strideA], DataCopyExtParams{1, area * 4, 0, 0, 0}, fp);
        if (t.incx > 0)
            DataCopyPad(
                buffers.xs[slot * 264], x[b * t.stridex],
                DataCopyExtParams{m, 4, uint32_t((t.incx - 1) * 4), 0, 0}, fp);
        else
            DataCopyPad(buffers.xs[slot * 264], x[b * t.stridex], DataCopyExtParams{1, m * 4, 0, 0, 0}, fp);
    }
}

extern "C" __global__ __aicore__ void gemv_sb_reverse33(
    GM_ADDR ma, GM_ADDR ve, GM_ADDR dest, GemvStridedBatchedTilingData t)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    constexpr unsigned m = 33;
    constexpr unsigned n = 255;
    constexpr unsigned area = m * n;
    constexpr unsigned bank = 8448;
    auto y = gemv_sb::BindGlobalTensor<float>(dest);
    reverse33Buffers buffers;
    const bool sparse = t.incx > 0;
    Buildreverse33Offsets(buffers, sparse);
    const BinaryRepeatParams mult{1, 1, 1, 8, 8, 0};
    for (uint64_t b = GetBlockIdx(), wave = 0; b < uint64_t(t.batchCount) + GetBlockNum(); b += GetBlockNum(), ++wave) {
        if (b < t.batchCount) {
            unsigned slot = wave % 2;
            if (wave >= 2) {
                WaitFlag<HardEvent::V_MTE2>(event_t(slot));
                WaitFlag<HardEvent::MTE3_V>(event_t(slot));
            }
            LoadReverseColumnTile(t, ma, ve, buffers, b, slot);
            SetFlag<HardEvent::MTE2_V>(event_t(slot));
        }
        if (!wave)
            continue;
        const uint64_t batch = b - GetBlockNum();
        const unsigned slot = (wave - 1) % 2;
        WaitFlag<HardEvent::MTE2_V>(event_t(slot));
        SetFlag<HardEvent::MTE2_S>(EVENT_ID2);
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID2);
        float last;
        if (t.dtype == 2) {
            last = float(buffers.xs[slot * 264].ReinterpretCast<half>().GetValue(512));
            Cast(buffers.raw[slot * bank], buffers.rawHalf[slot * bank], RoundMode::CAST_NONE, area);
            Gather(
                buffers.coeffHalf, buffers.xs[slot * 264].ReinterpretCast<half>(),
                buffers.xmap.ReinterpretCast<uint32_t>(), 0, 64);
            PipeBarrier<PIPE_V>();
            Cast(buffers.weights, buffers.coeffHalf, RoundMode::CAST_NONE, 64);
            PipeBarrier<PIPE_V>();
        } else {
            last = buffers.xs.GetValue(slot * 264 + (sparse ? 256 : 0));
            Gather(buffers.weights, buffers.xs[slot * 264], buffers.xmap.ReinterpretCast<uint32_t>(), 0, 64);
        }
        Storereverse33Output(t, y, buffers, sparse, mult, batch, slot, last);
    }
    PipeBarrier<PIPE_ALL>();
}
aclError LaunchReverse33(
    uint32_t blocks, void* stream, uint8_t* a, uint8_t* x, uint8_t* y, GemvStridedBatchedTilingData t)
{
    (void)aclrtGetLastError(ACL_RT_THREAD_LEVEL);
    gemv_sb_reverse33<<<blocks, nullptr, stream>>>(a, x, y, t);
    return aclrtGetLastError(ACL_RT_THREAD_LEVEL);
}

// Prefetch contiguous x windows and pick the reversed stride-127 lanes in UB.
template <class I>
static __aicore__ inline void LoadSparseHalfWindows(
    const GemvStridedBatchedTilingData& t, GlobalTensor<I>& x, LocalTensor<half>& rx, LocalTensor<half>& xf,
    LocalTensor<int32_t> ix, LocalTensor<int32_t> last, unsigned core)
{
    constexpr unsigned k = 511;
    constexpr unsigned pitch = 512;
    constexpr unsigned window = 16384;
    for (unsigned turn = 0; turn <= 8; ++turn) {
        if (turn < 8) {
            const unsigned slot = turn % 2;
            const unsigned j = turn / 4;
            const unsigned h = turn % 4;
            const unsigned count = h == 3 ? 127 : 128;
            const unsigned lo = k - h * 128 - count;
            if (turn >= 2)
                WaitFlag<HardEvent::V_MTE2>(event_t(slot));
            DataCopyPad(
                rx[slot * window].ReinterpretCast<I>(), x[uint64_t(2 * core + j) * t.stridex + lo * 127],
                DataCopyExtParams{1, uint32_t(((count - 1) * 127 + 1) * 2), 0, 0, 0},
                DataCopyPadExtParams<I>{false, 0, 0, I(0)});
            SetFlag<HardEvent::MTE2_V>(event_t(slot));
        }
        if (turn) {
            const unsigned id = turn - 1;
            const unsigned slot = id % 2;
            const unsigned j = id / 4;
            const unsigned h = id % 4;
            const unsigned count = h == 3 ? 127 : 128;
            WaitFlag<HardEvent::MTE2_V>(event_t(slot));
            Gather(
                xf[j * pitch + h * 128], rx[slot * window], (h == 3 ? last : ix).ReinterpretCast<uint32_t>(), 0, count);
            if (id + 2 < 8)
                SetFlag<HardEvent::V_MTE2>(event_t(slot));
        }
    }
}

template <class O>
struct WindowedSparseHalfBuffers {
    using Storage = std::conditional_t<sizeof(O) == 2, half, float>;
    static constexpr unsigned n = 31;
    static constexpr unsigned pitch = 512;
    static constexpr unsigned window = 16384;
    LocalTensor<half> raw{TPosition::VECCALC, 0, 2 * n * pitch};
    LocalTensor<half> rx{TPosition::VECCALC, 63488, 2 * window};
    LocalTensor<half> xf{TPosition::VECCALC, 129024, 2 * pitch};
    LocalTensor<int32_t> ix{TPosition::VECCALC, 131072, 128};
    LocalTensor<int32_t> last{TPosition::VECCALC, 131584, 128};
    LocalTensor<float> coeff{TPosition::VECCALC, 132096, 512};
    LocalTensor<float> product{TPosition::VECCALC, 134144, 16 * pitch};
    LocalTensor<float> part{TPosition::VECCALC, 166912, 1024};
    LocalTensor<float> sum{TPosition::VECCALC, 171008, 64};
    LocalTensor<Storage> staged{TPosition::VECCALC, 171264, 1024};
    LocalTensor<Storage> narrow{TPosition::VECCALC, 175360, 64};
};

template <class I, class O>
static __aicore__ inline void StoreWindowedSparseHalfOutput(
    const GemvStridedBatchedTilingData& t, GlobalTensor<I>& a, GlobalTensor<I>& x, GlobalTensor<O>& y)
{
    constexpr unsigned n = 31;
    constexpr unsigned pitch = 512;
    WindowedSparseHalfBuffers<O> buffers;
    const unsigned core = GetBlockIdx();
    ArithProgression(buffers.ix, int32_t(127 * 127 * 2), -254, 128);
    ArithProgression(buffers.last, int32_t(126 * 127 * 2), -254, 127);
    Duplicate(buffers.xf, half(0), 2 * pitch);
    PipeBarrier<PIPE_V>();
    for (unsigned j = 0; j < 2; ++j)
        DataCopyPad(
            buffers.raw[j * n * pitch].template ReinterpretCast<I>(), a[uint64_t(2 * core + j) * t.strideA],
            DataCopyExtParams{n, 1022, 0, 0, 0}, DataCopyPadExtParams<I>{true, 0, 1, I(0)});
    LoadSparseHalfWindows<I>(t, x, buffers.rx, buffers.xf, buffers.ix, buffers.last, core);
    PipeBarrier<PIPE_V>();
    const BinaryRepeatParams mul{1, 1, 1, 64, 64, 0};
    for (unsigned j = 0; j < 2; ++j) {
        Cast(buffers.coeff, buffers.xf[j * pitch].template ReinterpretCast<I>(), RoundMode::CAST_NONE, 512);
        PipeBarrier<PIPE_V>();
        for (unsigned first = 0; first < n; first += 16) {
            const unsigned count = first == 0 ? 16 : 15;
            Cast(
                buffers.product, buffers.raw[(j * n + first) * pitch].template ReinterpretCast<I>(),
                RoundMode::CAST_NONE, count * pitch);
            PipeBarrier<PIPE_V>();
            for (unsigned r = 0; r < pitch; r += 64)
                Mul(buffers.product[r], buffers.product[r], buffers.coeff[r], 64, count, mul);
            PipeBarrier<PIPE_V>();
            BlockReduceSum(buffers.part, buffers.product, count * 8, 64, 1, 1, 8);
            PipeBarrier<PIPE_V>();
            WholeReduceSum(buffers.sum[first], buffers.part, 64, count, 1, 1, 8);
            PipeBarrier<PIPE_V>();
        }
        if constexpr (sizeof(O) == 2) {
            Cast(buffers.narrow.template ReinterpretCast<O>(), buffers.sum, RoundMode::CAST_RINT, n);
            PipeBarrier<PIPE_V>();
            Brcb(buffers.staged[j * 512], buffers.narrow, 4, BrcbRepeatParams{1, 8});
        } else {
            Brcb(buffers.staged[j * 512].template ReinterpretCast<float>(), buffers.sum, 4, BrcbRepeatParams{1, 8});
        }
        SetFlag<HardEvent::V_MTE3>(EVENT_ID5);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID5);
        DataCopyPad(
            y[uint64_t(core * 2 + j) * t.stridey], buffers.staged[j * 512].template ReinterpretCast<O>(),
            DataCopyExtParams{n, sizeof(O), 0, 63 * sizeof(O), 0});
    }
    PipeBarrier<PIPE_ALL>();
}

template <class I, class O>
__aicore__ inline void WindowedSparseHalf(GM_ADDR ma, GM_ADDR ve, GM_ADDR dest, const GemvStridedBatchedTilingData& t)
{
    TPipe pipe;
    GlobalTensor<I> a;
    GlobalTensor<I> x;
    GlobalTensor<O> y;
    a.SetGlobalBuffer(reinterpret_cast<__gm__ I*>(ma));
    x.SetGlobalBuffer(reinterpret_cast<__gm__ I*>(ve));
    y.SetGlobalBuffer(reinterpret_cast<__gm__ O*>(dest));
    StoreWindowedSparseHalfOutput<I, O>(t, a, x, y);
}
namespace {
static __aicore__ inline void ReduceWideSparseColumns(
    LocalTensor<half> packed, LocalTensor<float> weights, LocalTensor<float> values)
{
    // Once Gather has consumed the sparse input, reuse its UB space for all matrix columns.
    constexpr unsigned columns = 31;
    constexpr unsigned pitch = 512;
    LocalTensor<float> mat(TPosition::VECCALC, 0, columns * pitch);
    LocalTensor<float> partial(TPosition::VECCALC, columns * pitch * sizeof(float), columns * 64);
    const BinaryRepeatParams mul{1, 1, 1, 64, 64, 0};
    Cast(mat, packed.ReinterpretCast<bfloat16_t>(), RoundMode::CAST_NONE, columns * pitch);
    PipeBarrier<PIPE_V>();
    for (unsigned r = 0; r < pitch; r += 64) {
        Mul(mat[r], mat[r], weights[r], 64, columns, mul);
    }
    PipeBarrier<PIPE_V>();
    BlockReduceSum(partial, mat, columns * (pitch / 64), 64, 1, 1, 8);
    PipeBarrier<PIPE_V>();
    WholeReduceSum(values, partial, 64, columns, 1, 1, 8);
    PipeBarrier<PIPE_V>();
}

static __aicore__ inline void StoreWideSparseWindowOutput(
    const GemvStridedBatchedTilingData& t, GlobalTensor<bfloat16_t>& ag, GlobalTensor<bfloat16_t>& xg,
    GlobalTensor<float> yg, LocalTensor<half>& dense, LocalTensor<half>& packed, LocalTensor<half>& coeffBits,
    LocalTensor<int32_t> offsets)
{
    LocalTensor<float> weights(TPosition::VECCALC, 164384, 512);
    LocalTensor<float> values(TPosition::VECCALC, 166432, 64);
    LocalTensor<float> expanded(TPosition::VECCALC, 166688, 256);
    DataCopyPadExtParams<bfloat16_t> pad{false, 0, 0, bfloat16_t(0)};
    ArithProgression(offsets, 510 * 254, -254, 511);
    for (unsigned b = GetBlockIdx(); b < t.batchCount; b += GetBlockNum()) {
        DataCopyPad(
            dense.ReinterpretCast<bfloat16_t>(), xg[uint64_t(b) * t.stridex], DataCopyExtParams{1, 64771 * 2, 0, 0, 0},
            pad);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        DataCopyPad(
            packed.ReinterpretCast<bfloat16_t>(), ag[uint64_t(b) * t.strideA], DataCopyExtParams{31, 1022, 0, 0, 0},
            DataCopyPadExtParams<bfloat16_t>{true, 0, 1, bfloat16_t(0)});
        SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
        Duplicate(coeffBits, half(0), 512);
        PipeBarrier<PIPE_V>();
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        Gather(coeffBits, dense, offsets.ReinterpretCast<uint32_t>(), 0, 511);
        PipeBarrier<PIPE_V>();
        Cast(weights, coeffBits.ReinterpretCast<bfloat16_t>(), RoundMode::CAST_NONE, 512);
        PipeBarrier<PIPE_V>();
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
        ReduceWideSparseColumns(packed, weights, values);
        Brcb(expanded, values, 4, BrcbRepeatParams{1, 8});
        SetFlag<HardEvent::V_MTE3>(EVENT_ID2);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID2);
        DataCopyPad(yg[uint64_t(b) * t.stridey], expanded, DataCopyExtParams{31, 4, 0, 252, 0});
        SetFlag<HardEvent::MTE3_V>(EVENT_ID2);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
        SetFlag<HardEvent::V_MTE2>(EVENT_ID2);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
    }
}

__aicore__ inline void WideSparseWindow(
    GM_ADDR matrix, GM_ADDR input, GM_ADDR output, const GemvStridedBatchedTilingData& t)
{
    TPipe pipe;
    GlobalTensor<bfloat16_t> ag;
    GlobalTensor<bfloat16_t> xg;
    GlobalTensor<float> yg;
    ag.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(matrix));
    xg.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(input));
    yg.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(output));
    xg.SetL2CacheHint<CacheRwMode::READ>(CacheMode::CACHE_MODE_DISABLE);
    LocalTensor<half> dense(TPosition::VECCALC, 0, 64784);
    LocalTensor<half> packed(TPosition::VECCALC, 129568, 31 * 512);
    LocalTensor<half> coeffBits(TPosition::VECCALC, 161312, 512);
    LocalTensor<int32_t> offsets(TPosition::VECCALC, 162336, 512);
    StoreWideSparseWindowOutput(t, ag, xg, yg, dense, packed, coeffBits, offsets);
}
} // namespace
extern "C" __global__ __aicore__ void gemv_sb_half_sparse_pair(
    GM_ADDR a, GM_ADDR x, GM_ADDR y, GemvStridedBatchedTilingData t)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if (t.dtype == 2)
        WindowedSparseHalf<half, float>(a, x, y, t);
    else if (t.dtype == 3)
        WindowedSparseHalf<bfloat16_t, bfloat16_t>(a, x, y, t);
    else
        WideSparseWindow(a, x, y, t);
}
aclError LaunchHalfSparsePair(void* stream, uint8_t* a, uint8_t* x, uint8_t* y, GemvStridedBatchedTilingData t)
{
    (void)aclrtGetLastError(ACL_RT_THREAD_LEVEL);
    // This layout stages two complete batches per logical block.
    const uint32_t pairs = t.batchCount / GEMV_SB_SPARSE_PAIR_BATCHES;
    gemv_sb_half_sparse_pair<<<pairs, nullptr, stream>>>(a, x, y, t);
    return aclrtGetLastError(ACL_RT_THREAD_LEVEL);
}
