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

#include "kernel_operator.h"
#include "lib/matmul_intf.h"
#include "gemm_batched_tiling_data.h"

namespace gemm_batched22 {

using namespace AscendC;
using namespace matmul;

constexpr uint16_t kFlagCubeDone = 8;
constexpr uint16_t kFlagVecFree = 9;
constexpr uint16_t kPackFlagInputReady = 8;
constexpr uint16_t kPackFlagInputConsumed = 9;
constexpr uint16_t kPackFlagCubeOutReady = 10;
constexpr uint16_t kPackFlagCubeOutFree = 11;

template <typename T, bool TRANS>
using GmInType = MatmulType<TPosition::GM, CubeFormat::ND, T, TRANS>;
template <typename T>
using GmOutType = MatmulType<TPosition::GM, CubeFormat::ND, T>;

constexpr MatmulFuncParams kInnerFunc{false, false, false, false, 0, IterateOrder::UNDEF, ScheduleType::INNER_PRODUCT,
                                      true,  true};
constexpr MatmulFuncParams kOuterFunc{false, false, false, false, 0, IterateOrder::ORDER_M, ScheduleType::OUTER_PRODUCT,
                                      true,  true};
constexpr MatmulBiasParams kNoBias{false};

constexpr MatmulShapeParams kSgemmShapes[8] = {
    {128, 128, 4096, 128, 128, 64}, {128, 64, 4096, 128, 64, 64}, {64, 128, 4096, 64, 128, 64},
    {64, 64, 4096, 64, 64, 64},     {32, 32, 4096, 32, 32, 32},   {128, 256, 64, 128, 64, 64},
    {256, 128, 64, 128, 64, 64},    {128, 128, 32, 128, 128, 32},
};
constexpr uint32_t kSgemmH[8] = {128, 128, 64, 64, 32, 128, 256, 128};
constexpr uint32_t kSgemmW[8] = {128, 64, 128, 64, 32, 256, 128, 128};

constexpr MatmulShapeParams kHgemmShapes[10] = {
    {128, 256, 4096, 128, 256, 64}, {256, 128, 4096, 256, 128, 64}, {128, 128, 4096, 128, 128, 64},
    {64, 128, 4096, 64, 128, 64},   {128, 64, 4096, 128, 64, 64},   {64, 64, 4096, 64, 64, 64},
    {32, 32, 4096, 32, 32, 32},     {64, 256, 4096, 64, 256, 64},   {256, 64, 4096, 256, 64, 64},
    {128, 256, 32, 128, 256, 32},
};
constexpr uint32_t kHgemmH[10] = {128, 256, 128, 64, 128, 64, 32, 64, 256, 128};
constexpr uint32_t kHgemmW[10] = {256, 128, 128, 128, 64, 64, 32, 256, 64, 256};

template <uint32_t P>
__aicore__ constexpr MatmulConfig MakeSgemmConfig()
{
    constexpr bool isOuter = (P == 5U || P == 6U);
    MatmulConfig cfg =
        GetMMConfig<MatmulConfigMode::CONFIG_MDL>(kSgemmShapes[P], isOuter ? kOuterFunc : kInnerFunc, kNoBias);
    cfg.enUnitFlag = true;
    return cfg;
}

template <uint32_t P>
__aicore__ constexpr MatmulConfig MakeHgemmConfig()
{
    MatmulConfig cfg = GetMMConfig<MatmulConfigMode::CONFIG_MDL>(kHgemmShapes[P], kInnerFunc, kNoBias);
    cfg.enUnitFlag = true;
    return cfg;
}

template <HardEvent Event>
__aicore__ inline void SyncEv()
{
    const auto ev = GetTPipePtr()->FetchEventID(Event);
    SetFlag<Event>(ev);
    WaitFlag<Event>(ev);
}

template <typename T>
__aicore__ inline void BindPtr(GlobalTensor<T>& dst, const GlobalTensor<uint64_t>& ptrs, uint32_t batch)
{
    dst.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(ptrs.GetValue(batch)));
}

__aicore__ inline uint64_t ComputeMyIters(uint64_t totalTasks, uint32_t idx, uint32_t num)
{
    if (num == 0U || totalTasks <= idx) {
        return 0ULL;
    }
    return (totalTasks - 1ULL - idx) / num + 1ULL;
}

__aicore__ inline void ComputeBatchRange(
    uint32_t totalBatches, uint32_t idx, uint32_t num, uint32_t& begin, uint32_t& end)
{
    if (num == 0U) {
        begin = 0U;
        end = 0U;
        return;
    }
    begin = static_cast<uint32_t>((static_cast<uint64_t>(totalBatches) * idx) / num);
    end = static_cast<uint32_t>((static_cast<uint64_t>(totalBatches) * (idx + 1U)) / num);
}

__aicore__ inline void MapTaskToTile(
    uint64_t task, uint64_t rows, uint64_t cols, bool swizzle, uint32_t& batch, uint64_t& rowIdx, uint64_t& colIdx)
{
    if (rows == 0ULL || cols == 0ULL) {
        batch = 0U;
        rowIdx = 0ULL;
        colIdx = 0ULL;
        return;
    }
    const uint64_t grid = rows * cols;
    batch = static_cast<uint32_t>(task / grid);
    const uint64_t rem = task % grid;
    if (!swizzle) {
        rowIdx = rem / cols;
        colIdx = rem % cols;
        return;
    }
    constexpr uint64_t kGroup = 4ULL;
    const uint64_t groupId = rem / (kGroup * cols);
    const uint64_t firstRow = groupId * kGroup;
    const uint64_t curRows = (rows - firstRow < kGroup) ? (rows - firstRow) : kGroup;
    const uint64_t inGroup = rem - firstRow * cols;
    uint64_t c = (curRows > 0ULL) ? (inGroup / curRows) : 0ULL;
    if ((groupId & 1ULL) != 0ULL) {
        c = cols - 1ULL - c;
    }
    rowIdx = firstRow + ((curRows > 0ULL) ? (inGroup % curRows) : 0ULL);
    colIdx = c;
}

__aicore__ inline void FastMapTaskToTile(
    uint64_t task, uint64_t rows, uint64_t cols, uint32_t batchCount, bool swizzle, bool tailLast, uint32_t& batch,
    uint64_t& rowIdx, uint64_t& colIdx)
{
    if (rows == 0ULL || cols == 0ULL) {
        batch = 0U;
        rowIdx = 0ULL;
        colIdx = 0ULL;
        return;
    }
    if (!tailLast) {
        MapTaskToTile(task, rows, cols, swizzle, batch, rowIdx, colIdx);
        return;
    }
    const uint64_t fullRows = rows - 1ULL;
    const uint64_t fullPerBatch = fullRows * cols;
    const uint64_t fullTotal = fullPerBatch * static_cast<uint64_t>(batchCount);
    if (task < fullTotal && fullPerBatch > 0ULL) {
        batch = static_cast<uint32_t>(task / fullPerBatch);
        const uint64_t rem = task % fullPerBatch;
        rowIdx = rem / cols;
        colIdx = rem % cols;
        return;
    }
    const uint64_t tailTask = task - fullTotal;
    batch = static_cast<uint32_t>(tailTask / cols);
    rowIdx = rows - 1ULL;
    colIdx = tailTask % cols;
}

template <typename T>
__aicore__ inline void ZeroL1Buffer(const LocalTensor<T>& dst, uint32_t totalBytes)
{
    uint32_t offsetElems = 0U;
    uint32_t remBytes = totalBytes;
    while (remBytes > 0U) {
        const uint32_t chunkBytes = (remBytes > 4096U) ? 4096U : remBytes;
        InitConstValueParams<T> p;
        p.repeatTimes = 1U;
        p.blockNum = static_cast<uint16_t>(chunkBytes / 32U);
        p.dstGap = 0U;
        p.initValue = static_cast<T>(0);
        InitConstValue(dst[offsetElems], p);
        offsetElems += chunkBytes / sizeof(T);
        remBytes -= chunkBytes;
    }
}

__aicore__ inline bool CheckUniformPtrStrideElems(
    const uint64_t* ptrs, uint32_t count, uint32_t elemBytes, uint32_t minAlignBytes, uint16_t& strideElems)
{
    strideElems = 0U;
    if (count <= 1U) {
        return true;
    }
    if (elemBytes == 0U || minAlignBytes == 0U || ptrs[1] <= ptrs[0]) {
        return false;
    }
    const uint64_t p0 = ptrs[0];
    const uint64_t diff = ptrs[1] - p0;
    if ((diff % elemBytes) != 0ULL || (diff % minAlignBytes) != 0ULL) {
        return false;
    }
    const uint64_t elems = diff / elemBytes;
    if (elems == 0ULL || elems > 65535ULL) {
        return false;
    }
    for (uint32_t i = 2U; i < count; ++i) {
        if (ptrs[i] != p0 + static_cast<uint64_t>(i) * diff) {
            return false;
        }
    }
    strideElems = static_cast<uint16_t>(elems);
    return true;
}

template <typename MaskT>
__aicore__ inline void BuildRowBitmask(const LocalTensor<MaskT>& pat, uint32_t validLen, uint32_t words)
{
    constexpr uint32_t kBits = static_cast<uint32_t>(sizeof(MaskT) * 8U);
    for (uint32_t w = 0U; w < words; ++w) {
        MaskT bits = 0U;
        for (uint32_t b = 0U; b < kBits; ++b) {
            if (w * kBits + b < validLen) {
                bits = static_cast<MaskT>(bits | static_cast<MaskT>(1U << b));
            }
        }
        pat.SetValue(w, bits);
    }
}

template <typename MmT, typename T>
__aicore__ inline void InitMatmulOrgShape(
    MmT& mm, TPipe* pipe, const GemmBatched22Tiling& t, bool ta, bool tb, int32_t outLd)
{
    mm.SetSubBlockIdx(0);
    mm.Init(static_cast<const TCubeTiling*>(nullptr), pipe);
    mm.DisableBias();
    if constexpr (sizeof(T) == 4) {
        mm.SetHF32(false);
    }
    mm.SetOrgShape(tb ? t.ldb : t.n, ta ? t.m : t.lda, tb ? t.k : t.ldb, ta ? t.lda : t.k, outLd);
}

template <typename T, bool TA, bool TB, typename MmT, typename OutT>
__aicore__ inline void RunMatmulKLoop(
    MmT& mm, const GlobalTensor<T>& ag, const GlobalTensor<T>& bg, const GlobalTensor<OutT>& dst,
    const GemmBatched22Tiling& t, uint64_t row, uint64_t col, uint32_t curM, uint32_t curN, int64_t kStep,
    uint32_t& prevM, uint32_t& prevN, uint32_t& prevK)
{
    for (int64_t start = 0; start < t.k; start += kStep) {
        const uint32_t curK = (t.k - start < kStep) ? static_cast<uint32_t>(t.k - start) : static_cast<uint32_t>(kStep);
        if (curM != prevM || curN != prevN || curK != prevK) {
            mm.SetSingleShape(curM, curN, curK);
            prevM = curM;
            prevN = curN;
            prevK = curK;
        }
        const uint64_t bOff = TB ? (static_cast<uint64_t>(start) * t.ldb + row) : (row * t.ldb + start);
        const uint64_t aOff = TA ? (col * t.lda + start) : (static_cast<uint64_t>(start) * t.lda + col);
        mm.SetTensorA(bg[bOff], TB);
        mm.SetTensorB(ag[aOff], TA);
        mm.IterateAll(dst, start != 0);
    }
}

template <typename T, bool TA, bool TB, uint32_t H, uint32_t W, int64_t KStep, typename MmT>
__aicore__ inline void RunMatmulCubeTask(
    MmT& mm, const GlobalTensor<uint64_t>& ap, const GlobalTensor<uint64_t>& bp, const GlobalTensor<uint64_t>& cp,
    const GemmBatched22Tiling& t, uint64_t task, uint64_t rows, uint64_t cols, bool swizzle, uint32_t& prevBatch,
    GlobalTensor<T>& ag, GlobalTensor<T>& bg, GlobalTensor<T>& cg, uint32_t& prevM, uint32_t& prevN, uint32_t& prevK)
{
    uint32_t batch = 0U;
    uint64_t rowIdx = 0ULL;
    uint64_t colIdx = 0ULL;
    MapTaskToTile(task, rows, cols, swizzle, batch, rowIdx, colIdx);
    if (batch != prevBatch) {
        BindPtr(ag, ap, batch);
        BindPtr(bg, bp, batch);
        BindPtr(cg, cp, batch);
        prevBatch = batch;
    }
    const uint64_t row = rowIdx * H;
    const uint64_t col = colIdx * W;
    const uint32_t curM = (static_cast<uint64_t>(t.n) - row < H) ? static_cast<uint32_t>(t.n - row) : H;
    const uint32_t curN = (static_cast<uint64_t>(t.m) - col < W) ? static_cast<uint32_t>(t.m - col) : W;
    RunMatmulKLoop<T, TA, TB>(
        mm, ag, bg, cg[row * static_cast<uint64_t>(t.ldc) + col], t, row, col, curM, curN, KStep, prevM, prevN, prevK);
}

template <typename T, bool TA, bool TB, uint32_t H, uint32_t W, int64_t KStep, const MatmulApiStaticTiling& Tiling>
__aicore__ inline void RunMatmulCubeCore(GM_ADDR aarray, GM_ADDR barray, GM_ADDR carray, const GemmBatched22Tiling& t)
{
    TPipe pipe;
    MatmulImpl<GmInType<T, TB>, GmInType<T, TA>, GmOutType<T>, GmOutType<T>, Tiling> mm;
    InitMatmulOrgShape<decltype(mm), T>(mm, &pipe, t, TA, TB, t.ldc);
    GlobalTensor<uint64_t> ap;
    GlobalTensor<uint64_t> bp;
    GlobalTensor<uint64_t> cp;
    ap.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(aarray));
    bp.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(barray));
    cp.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(carray));

    const uint64_t rows = (static_cast<uint64_t>(t.n) + H - 1U) / H;
    const uint64_t cols = (static_cast<uint64_t>(t.m) + W - 1U) / W;
    const uint64_t totalTasks = rows * cols * static_cast<uint64_t>(t.batchCount);
    const bool swizzle = (t.flags & GB22_FLAG_SWIZZLE) != 0U;
    uint32_t prevBatch = 0xFFFFFFFFU;
    uint32_t prevM = 0U;
    uint32_t prevN = 0U;
    uint32_t prevK = 0U;
    GlobalTensor<T> ag;
    GlobalTensor<T> bg;
    GlobalTensor<T> cg;
    bool computed = false;
    for (uint64_t task = GetBlockIdx(); task < totalTasks; task += GetBlockNum()) {
        RunMatmulCubeTask<T, TA, TB, H, W, KStep>(
            mm, ap, bp, cp, t, task, rows, cols, swizzle, prevBatch, ag, bg, cg, prevM, prevN, prevK);
        computed = true;
    }
    if (computed) {
        mm.End();
    }
}

template <typename T>
__aicore__ inline void LoadMatrix2D(
    const LocalTensor<T>& dst, const GlobalTensor<T>& src, uint32_t rows, uint32_t cols, uint32_t ld, uint32_t pitch)
{
    const uint32_t rowBytes = rows * sizeof(T);
    const uint64_t gapBytes = (static_cast<uint64_t>(ld) - rows) * sizeof(T);
    const uint32_t rightPad = pitch - rows;
    const DataCopyPadExtParams<T> pad{rightPad > 0U, 0, static_cast<uint8_t>(rightPad), static_cast<T>(0)};
    if (gapBytes <= 0xFFFFFFFFULL && cols <= 65535U) {
        const DataCopyExtParams ext{static_cast<uint16_t>(cols), rowBytes, static_cast<uint32_t>(gapBytes), 0, 0};
        DataCopyPad(dst, src, ext, pad);
        return;
    }
    const DataCopyExtParams ext{1, rowBytes, 0, 0, 0};
    for (uint32_t c = 0U; c < cols; ++c) {
        DataCopyPad(dst[c * pitch], src[static_cast<uint64_t>(c) * ld], ext, pad);
    }
}

template <typename T>
__aicore__ inline void StoreMatrix2D(
    const GlobalTensor<T>& dst, const LocalTensor<T>& src, uint32_t rows, uint32_t cols, uint32_t ld, uint32_t pitch)
{
    const uint32_t rowBytes = rows * sizeof(T);
    const uint64_t gapBytes = (static_cast<uint64_t>(ld) - rows) * sizeof(T);
    const uint32_t alignedBytes = ((rowBytes + 31U) / 32U) * 32U;
    const uint32_t srcStrideBlocks = (pitch * sizeof(T) - alignedBytes) / 32U;
    if (gapBytes <= 0xFFFFFFFFULL && cols <= 65535U && srcStrideBlocks <= 0xFFFFFFFFU) {
        const DataCopyExtParams ext{
            static_cast<uint16_t>(cols), rowBytes, srcStrideBlocks, static_cast<uint32_t>(gapBytes), 0};
        DataCopyPad(dst, src, ext);
        return;
    }
    const DataCopyExtParams ext{1, rowBytes, 0, 0, 0};
    for (uint32_t c = 0U; c < cols; ++c) {
        DataCopyPad(dst[static_cast<uint64_t>(c) * ld], src[c * pitch], ext);
    }
}

template <typename T, bool TA, bool TB, typename MmT>
__aicore__ inline void RunSplitKTileStep(
    MmT& mm, const GlobalTensor<uint64_t>& ap, const GlobalTensor<uint64_t>& bp, const GlobalTensor<float>& partial,
    const GemmBatched22Tiling& t, uint64_t work, uint64_t rows, uint64_t cols, uint32_t& prevBatch, GlobalTensor<T>& ag,
    GlobalTensor<T>& bg, uint32_t& prevM, uint32_t& prevN, uint32_t& prevK)
{
    constexpr uint32_t kTile = 128U;
    if (t.splitParts == 0U) {
        return;
    }
    const uint64_t tileIdx = work / t.splitParts;
    const uint32_t part = static_cast<uint32_t>(work % t.splitParts);
    uint32_t batch = 0U;
    uint64_t rowIdx = 0ULL;
    uint64_t colIdx = 0ULL;
    MapTaskToTile(tileIdx, rows, cols, false, batch, rowIdx, colIdx);
    if (batch != prevBatch) {
        BindPtr(ag, ap, batch);
        BindPtr(bg, bp, batch);
        prevBatch = batch;
    }
    const uint64_t row = rowIdx * kTile;
    const uint64_t col = colIdx * kTile;
    const int64_t start = static_cast<int64_t>(part) * t.splitK;
    const uint32_t curM = (static_cast<uint64_t>(t.n) - row < kTile) ? static_cast<uint32_t>(t.n - row) : kTile;
    const uint32_t curN = (static_cast<uint64_t>(t.m) - col < kTile) ? static_cast<uint32_t>(t.m - col) : kTile;
    const uint32_t curK = (t.k - start < t.splitK) ? static_cast<uint32_t>(t.k - start) : t.splitK;
    if (curM != prevM || curN != prevN || curK != prevK) {
        mm.SetSingleShape(curM, curN, curK);
        prevM = curM;
        prevN = curN;
        prevK = curK;
    }
    mm.SetTensorA(bg[TB ? static_cast<uint64_t>(start) * t.ldb + row : row * t.ldb + start], TB);
    mm.SetTensorB(ag[TA ? col * t.lda + start : static_cast<uint64_t>(start) * t.lda + col], TA);
    mm.IterateAll(partial[(tileIdx * t.splitParts + part) * kTile * kTile], false);
}

template <typename T, bool TA, bool TB, const MatmulApiStaticTiling& Tiling>
__aicore__ inline void RunMatmulSplitKCubeCore(
    GM_ADDR aarray, GM_ADDR barray, GM_ADDR partialGm, const GemmBatched22Tiling& t)
{
    constexpr uint32_t kTile = 128U;
    if (t.splitParts == 0U) {
        return;
    }
    TPipe pipe;
    MatmulImpl<GmInType<T, TB>, GmInType<T, TA>, GmOutType<float>, GmOutType<float>, Tiling> mm;
    InitMatmulOrgShape<decltype(mm), T>(mm, &pipe, t, TA, TB, static_cast<int32_t>(kTile));
    GlobalTensor<uint64_t> ap;
    GlobalTensor<uint64_t> bp;
    GlobalTensor<float> partial;
    ap.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(aarray));
    bp.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(barray));
    partial.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(partialGm));

    const uint64_t rows = (static_cast<uint64_t>(t.n) + kTile - 1U) / kTile;
    const uint64_t cols = (static_cast<uint64_t>(t.m) + kTile - 1U) / kTile;
    const uint64_t totalWork = rows * cols * static_cast<uint64_t>(t.batchCount) * static_cast<uint64_t>(t.splitParts);
    uint32_t prevBatch = 0xFFFFFFFFU;
    uint32_t prevM = 0U;
    uint32_t prevN = 0U;
    uint32_t prevK = 0U;
    GlobalTensor<T> ag;
    GlobalTensor<T> bg;
    bool computed = false;
    for (uint64_t work = GetBlockIdx(); work < totalWork; work += GetBlockNum()) {
        RunSplitKTileStep<T, TA, TB>(mm, ap, bp, partial, t, work, rows, cols, prevBatch, ag, bg, prevM, prevN, prevK);
        computed = true;
    }
    if (computed) {
        mm.End();
    }
}

} // namespace gemm_batched22

#define DEF_GB22_CUBE_4OP(PREFIX, CALL)                                                                                \
    extern "C" __global__ __aicore__ __cube__ void PREFIX##_ff(GM_ADDR a, GM_ADDR b, GM_ADDR c, GemmBatched22Tiling t) \
    {                                                                                                                  \
        CALL<false, false>(a, b, c, t);                                                                                \
    }                                                                                                                  \
    extern "C" __global__ __aicore__ __cube__ void PREFIX##_ft(GM_ADDR a, GM_ADDR b, GM_ADDR c, GemmBatched22Tiling t) \
    {                                                                                                                  \
        CALL<false, true>(a, b, c, t);                                                                                 \
    }                                                                                                                  \
    extern "C" __global__ __aicore__ __cube__ void PREFIX##_tf(GM_ADDR a, GM_ADDR b, GM_ADDR c, GemmBatched22Tiling t) \
    {                                                                                                                  \
        CALL<true, false>(a, b, c, t);                                                                                 \
    }                                                                                                                  \
    extern "C" __global__ __aicore__ __cube__ void PREFIX##_tt(GM_ADDR a, GM_ADDR b, GM_ADDR c, GemmBatched22Tiling t) \
    {                                                                                                                  \
        CALL<true, true>(a, b, c, t);                                                                                  \
    }

#define LAUNCH_GB22_CUBE_4OP(PREFIX, blocks, stream, a, b, c, t)  \
    do {                                                          \
        if (!(t).transA && !(t).transB) {                         \
            PREFIX##_ff<<<blocks, nullptr, stream>>>(a, b, c, t); \
        } else if (!(t).transA && (t).transB) {                   \
            PREFIX##_ft<<<blocks, nullptr, stream>>>(a, b, c, t); \
        } else if ((t).transA && !(t).transB) {                   \
            PREFIX##_tf<<<blocks, nullptr, stream>>>(a, b, c, t); \
        } else {                                                  \
            PREFIX##_tt<<<blocks, nullptr, stream>>>(a, b, c, t); \
        }                                                         \
    } while (0)

#define DEF_GB22_MIX_4OP(PREFIX, CALL)                                                \
    extern "C" __schedmode__(1) __global__ __aicore__ __mix__(1, 2) void PREFIX##_ff( \
        GM_ADDR a, GM_ADDR b, GM_ADDR c, GM_ADDR aux, GemmBatched22Tiling t)          \
    {                                                                                 \
        CALL<false, false>(a, b, c, aux, t);                                          \
    }                                                                                 \
    extern "C" __schedmode__(1) __global__ __aicore__ __mix__(1, 2) void PREFIX##_ft( \
        GM_ADDR a, GM_ADDR b, GM_ADDR c, GM_ADDR aux, GemmBatched22Tiling t)          \
    {                                                                                 \
        CALL<false, true>(a, b, c, aux, t);                                           \
    }                                                                                 \
    extern "C" __schedmode__(1) __global__ __aicore__ __mix__(1, 2) void PREFIX##_tf( \
        GM_ADDR a, GM_ADDR b, GM_ADDR c, GM_ADDR aux, GemmBatched22Tiling t)          \
    {                                                                                 \
        CALL<true, false>(a, b, c, aux, t);                                           \
    }                                                                                 \
    extern "C" __schedmode__(1) __global__ __aicore__ __mix__(1, 2) void PREFIX##_tt( \
        GM_ADDR a, GM_ADDR b, GM_ADDR c, GM_ADDR aux, GemmBatched22Tiling t)          \
    {                                                                                 \
        CALL<true, true>(a, b, c, aux, t);                                            \
    }

#define LAUNCH_GB22_MIX_4OP(PREFIX, blocks, stream, a, b, c, aux, t)   \
    do {                                                               \
        if (!(t).transA && !(t).transB) {                              \
            PREFIX##_ff<<<blocks, nullptr, stream>>>(a, b, c, aux, t); \
        } else if (!(t).transA && (t).transB) {                        \
            PREFIX##_ft<<<blocks, nullptr, stream>>>(a, b, c, aux, t); \
        } else if ((t).transA && !(t).transB) {                        \
            PREFIX##_tf<<<blocks, nullptr, stream>>>(a, b, c, aux, t); \
        } else {                                                       \
            PREFIX##_tt<<<blocks, nullptr, stream>>>(a, b, c, aux, t); \
        }                                                              \
    } while (0)
