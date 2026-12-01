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

#include "gemm_batched_small_cube_core.h"

namespace gemm_batched22 {

template <bool TA, bool TB>
__aicore__ inline void FastZeroK1Tail(
    const LocalTensor<half>& a1, const LocalTensor<half>& b1, uint32_t mPad, uint32_t nPad, uint32_t k1Pad)
{
    const uint32_t k1Blks = k1Pad >> 4;
    if constexpr (!TB) {
        ZeroL1Buffer(a1[(k1Blks - 1U) * mPad * 16U], mPad * 16U * sizeof(half));
    } else {
        ZeroL1Buffer(a1, mPad * k1Pad * sizeof(half));
    }
    if constexpr (TA) {
        ZeroL1Buffer(b1[(k1Blks - 1U) * nPad * 16U], nPad * 16U * sizeof(half));
    } else {
        ZeroL1Buffer(b1, k1Pad * nPad * sizeof(half));
    }
    PipeBarrier<PIPE_ALL>();
}

struct FastCubeCtx {
    uint32_t m;
    uint32_t n;
    uint32_t k;
    uint32_t kChunks;
    uint32_t aicIdx;
    uint32_t aicNum;
    uint64_t rows;
    uint64_t cols;
    bool swizzle;
    bool tailLast;
};

struct FastTileInfo {
    uint64_t iter;
    uint32_t kc;
    uint32_t batch;
    uint64_t row;
    uint64_t col;
    uint32_t curM;
    uint32_t curN;
    uint32_t curK1;
    uint32_t mPad;
    uint32_t nPad;
    uint32_t k1Pad;
};

__aicore__ inline FastTileInfo DecodeFastTile(uint64_t stepIdx, const FastCubeCtx& ctx, uint32_t batchCount)
{
    constexpr uint32_t kTM = 128U;
    constexpr uint32_t kTN = 256U;
    constexpr uint32_t kTK1 = 256U;
    FastTileInfo ti{};
    if (ctx.kChunks == 0U) {
        return ti;
    }
    ti.iter = stepIdx / ctx.kChunks;
    ti.kc = static_cast<uint32_t>(stepIdx % ctx.kChunks);
    uint64_t rowIdx = 0ULL;
    uint64_t colIdx = 0ULL;
    FastMapTaskToTile(
        static_cast<uint64_t>(ctx.aicIdx) + ti.iter * ctx.aicNum, ctx.rows, ctx.cols, batchCount, ctx.swizzle,
        ctx.tailLast, ti.batch, rowIdx, colIdx);
    ti.row = rowIdx * kTM;
    ti.col = colIdx * kTN;
    ti.curM = (static_cast<uint64_t>(ctx.n) - ti.row < kTM) ? static_cast<uint32_t>(ctx.n - ti.row) : kTM;
    ti.curN = (static_cast<uint64_t>(ctx.m) - ti.col < kTN) ? static_cast<uint32_t>(ctx.m - ti.col) : kTN;
    const uint32_t kBase = ti.kc * kTK1;
    ti.curK1 = (ctx.k - kBase < kTK1) ? (ctx.k - kBase) : kTK1;
    ti.mPad = ((ti.curM + 15U) / 16U) * 16U;
    ti.nPad = ((ti.curN + 15U) / 16U) * 16U;
    ti.k1Pad = ((ti.curK1 + 15U) / 16U) * 16U;
    return ti;
}

template <bool TA, bool TB>
__aicore__ inline void FastIssueL1Load(
    uint64_t stepIdx, const FastCubeCtx& ctx, const GemmBatched22Tiling& t, const GlobalTensor<uint64_t>& ap,
    const GlobalTensor<uint64_t>& bp, const LocalTensor<half>& a1All, const LocalTensor<half>& b1All,
    uint32_t& loadPrevBatch, GlobalTensor<half>& loadAg, GlobalTensor<half>& loadBg)
{
    constexpr uint32_t kTM = 128U;
    constexpr uint32_t kTN = 256U;
    constexpr uint32_t kTK1 = 256U;
    if (ctx.kChunks == 0U) {
        return;
    }
    const FastTileInfo ti = DecodeFastTile(stepIdx, ctx, t.batchCount);
    const uint32_t s1 = static_cast<uint32_t>(stepIdx & 1ULL);
    const event_t ev1 = static_cast<event_t>(s1);
    if (ti.batch != loadPrevBatch) {
        BindPtr(loadAg, ap, ti.batch);
        BindPtr(loadBg, bp, ti.batch);
        loadPrevBatch = ti.batch;
    }
    auto a1 = a1All[s1 * kTM * kTK1];
    auto b1 = b1All[s1 * kTK1 * kTN];
    const uint32_t kBase = ti.kc * kTK1;
    WaitFlag<HardEvent::MTE1_MTE2>(ev1);
    if (ti.curK1 != ti.k1Pad) {
        FastZeroK1Tail<TA, TB>(a1, b1, ti.mPad, ti.nPad, ti.k1Pad);
    }
    Nd2NzParams ca = MakeSmallNd2Nz(
        TB ? ti.curK1 : ti.curM, TB ? ti.curM : ti.curK1, static_cast<uint32_t>(t.ldb), TB ? ti.k1Pad : ti.mPad, 0U);
    const uint64_t bOff =
        TB ? (static_cast<uint64_t>(kBase) * t.ldb + ti.row) : (ti.row * static_cast<uint64_t>(t.ldb) + kBase);
    DataCopy(a1, loadBg[bOff], ca);

    Nd2NzParams cb = MakeSmallNd2Nz(
        TA ? ti.curN : ti.curK1, TA ? ti.curK1 : ti.curN, static_cast<uint32_t>(t.lda), TA ? ti.nPad : ti.k1Pad, 0U);
    const uint64_t aOff =
        TA ? (ti.col * static_cast<uint64_t>(t.lda) + kBase) : (static_cast<uint64_t>(kBase) * t.lda + ti.col);
    DataCopy(b1, loadAg[aOff], cb);
    SetFlag<HardEvent::MTE2_MTE1>(ev1);
}

template <bool TA, bool TB>
__aicore__ inline void FastLoadK0ToL0(
    const LocalTensor<half>& a1, const LocalTensor<half>& b1, const LocalTensor<half>& a2, const LocalTensor<half>& b2,
    uint32_t mBlks, uint32_t nBlks, uint32_t k1Blks, uint32_t kb0, uint32_t kStepBlks)
{
    if constexpr (TB) {
        const LoadData2dParams lpA(0U, static_cast<uint8_t>(kStepBlks), 1U, 0U, 0U, true, 0U);
        for (uint32_t mb = 0U; mb < mBlks; ++mb) {
            LoadData(a2[mb * kStepBlks * 256U], a1[(mb * k1Blks + kb0) * 256U], lpA);
        }
    } else {
        const LoadData2dParams lpA(
            0U, static_cast<uint8_t>(kStepBlks), static_cast<uint16_t>(mBlks), 0U, 0U, false, 0U);
        for (uint32_t mb = 0U; mb < mBlks; ++mb) {
            LoadData(a2[mb * kStepBlks * 256U], a1[(kb0 * mBlks + mb) * 256U], lpA);
        }
    }
    if constexpr (TA) {
        const LoadData2dParams lpB(0U, static_cast<uint8_t>(kStepBlks * nBlks), 1U, 0U, 0U, false, 0U);
        LoadData(b2, b1[kb0 * nBlks * 256U], lpB);
    } else {
        const LoadData2dParams lpB(0U, static_cast<uint8_t>(nBlks), static_cast<uint16_t>(k1Blks), 0U, 0U, true, 0U);
        for (uint32_t kb = 0U; kb < kStepBlks; ++kb) {
            LoadData(b2[kb * nBlks * 256U], b1[(kb0 + kb) * 256U], lpB);
        }
    }
}

template <bool TA, bool TB>
__aicore__ inline void FastRunK0Loop(
    const LocalTensor<half>& a1, const LocalTensor<half>& b1, const LocalTensor<half>& a2All,
    const LocalTensor<half>& b2All, const LocalTensor<float>& cLoc, uint32_t mPad, uint32_t nPad, uint32_t k1Pad,
    uint32_t kc, event_t ev1, uint32_t& k0Idx)
{
    constexpr uint32_t kTK0 = 64U;
    constexpr uint32_t kBankElems = 16384U;
    const uint32_t mBlks = mPad >> 4;
    const uint32_t nBlks = nPad >> 4;
    const uint32_t k1Blks = k1Pad >> 4;

    WaitFlag<HardEvent::MTE2_MTE1>(ev1);
    for (uint32_t k0 = 0U; k0 < k1Pad; k0 += kTK0, ++k0Idx) {
        const uint32_t s0 = k0Idx & 1U;
        const event_t ev0 = static_cast<event_t>(s0);
        const uint32_t curK0 = (k1Pad - k0 < kTK0) ? (k1Pad - k0) : kTK0;
        auto a2 = a2All[s0 * kBankElems];
        auto b2 = b2All[s0 * kBankElems];
        WaitFlag<HardEvent::M_MTE1>(ev0);
        FastLoadK0ToL0<TA, TB>(a1, b1, a2, b2, mBlks, nBlks, k1Blks, k0 >> 4, curK0 >> 4);
        if (k0 + kTK0 >= k1Pad) {
            SetFlag<HardEvent::MTE1_MTE2>(ev1);
        }
        SetFlag<HardEvent::MTE1_M>(ev0);
        WaitFlag<HardEvent::MTE1_M>(ev0);
        if (kc == 0U && k0 == 0U) {
            WaitFlag<HardEvent::FIX_M>(EVENT_ID0);
        } else if (mBlks * nBlks < 64U) {
            PipeBarrier<PIPE_M>();
        }
        Mmad(cLoc, a2, b2, MakeMmadParams(mPad, nPad, curK0, kc == 0U && k0 == 0U));
        SetFlag<HardEvent::M_MTE1>(ev0);
    }
}

template <bool IS_MIX>
__aicore__ inline void FastStoreTile(
    const LocalTensor<float>& cLoc, const GlobalTensor<uint64_t>& cp, const GlobalTensor<float>& ring,
    const GemmBatched22Tiling& t, uint32_t aicIdx, const FastTileInfo& ti, uint32_t& outPrevBatch,
    GlobalTensor<half>& outCg)
{
    SetFlag<HardEvent::M_FIX>(EVENT_ID0);
    WaitFlag<HardEvent::M_FIX>(EVENT_ID0);
    if constexpr (IS_MIX) {
        const uint32_t slot = static_cast<uint32_t>(ti.iter & 1ULL);
        if (ti.iter >= 2ULL) {
            CrossCoreWaitFlag<2>(kFlagVecFree);
        }
        const uint64_t slotBase = static_cast<uint64_t>(aicIdx * 2U + slot) * t.ringTileElems;
        FixpipeParamsV220 fp(
            static_cast<uint16_t>(ti.curN), static_cast<uint16_t>(ti.curM), static_cast<uint16_t>(ti.mPad), 256U,
            false);
        fp.quantPre = QuantMode_t::NoQuant;
        fp.ndNum = 1U;
        Fixpipe<float, float, CFG_ROW_MAJOR>(ring[slotBase], cLoc, fp);
        CrossCoreSetFlag<2, PIPE_FIX>(kFlagCubeDone);
    } else {
        if (ti.batch != outPrevBatch) {
            BindPtr(outCg, cp, ti.batch);
            outPrevBatch = ti.batch;
        }
        FixpipeParamsV220 fp(
            static_cast<uint16_t>(ti.curN), static_cast<uint16_t>(ti.curM), static_cast<uint16_t>(ti.mPad),
            static_cast<uint32_t>(t.ldc), false);
        fp.quantPre = QuantMode_t::F322F16;
        fp.ndNum = 1U;
        Fixpipe<half, float, CFG_ROW_MAJOR>(outCg[ti.row * static_cast<uint64_t>(t.ldc) + ti.col], cLoc, fp);
    }
    SetFlag<HardEvent::FIX_M>(EVENT_ID0);
}

__aicore__ inline void FastCubeSetOrWaitFlags(bool isWait)
{
    if (!isWait) {
        SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
        SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
        SetFlag<HardEvent::M_MTE1>(EVENT_ID0);
        SetFlag<HardEvent::M_MTE1>(EVENT_ID1);
        SetFlag<HardEvent::FIX_M>(EVENT_ID0);
        return;
    }
    WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
    WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
    WaitFlag<HardEvent::M_MTE1>(EVENT_ID1);
    WaitFlag<HardEvent::FIX_M>(EVENT_ID0);
    PipeBarrier<PIPE_ALL>();
}

template <bool IS_MIX>
__aicore__ inline FastCubeCtx MakeFastCubeCtx(const GemmBatched22Tiling& t, uint64_t& myIters)
{
    constexpr uint32_t kTM = 128U;
    constexpr uint32_t kTN = 256U;
    constexpr uint32_t kTK1 = 256U;
    FastCubeCtx ctx{};
    ctx.m = static_cast<uint32_t>(t.m);
    ctx.n = static_cast<uint32_t>(t.n);
    ctx.k = static_cast<uint32_t>(t.k);
    ctx.kChunks = (ctx.k + kTK1 - 1U) / kTK1;
    ctx.rows = (static_cast<uint64_t>(ctx.n) + kTM - 1U) / kTM;
    ctx.cols = (static_cast<uint64_t>(ctx.m) + kTN - 1U) / kTN;
    ctx.aicIdx = GetBlockIdx();
    ctx.aicNum = GetBlockNum();
    ctx.swizzle = (t.flags & GB22_FLAG_SWIZZLE) != 0U;
    const uint64_t totalTasks = ctx.rows * ctx.cols * static_cast<uint64_t>(t.batchCount);
    ctx.tailLast = !IS_MIX && !ctx.swizzle && (ctx.rows > 1ULL) && ((ctx.n % kTM) != 0U) &&
                   ((ctx.n % kTM) < (kTM >> 1)) && (totalTasks <= 2ULL * static_cast<uint64_t>(ctx.aicNum));
    myIters = ComputeMyIters(totalTasks, ctx.aicIdx, ctx.aicNum);
    return ctx;
}

template <bool TA, bool TB, bool IS_MIX>
__aicore__ inline void FastCubeRunSteps(
    const FastCubeCtx& ctx, const GemmBatched22Tiling& t, const GlobalTensor<uint64_t>& ap,
    const GlobalTensor<uint64_t>& bp, const GlobalTensor<uint64_t>& cp, const GlobalTensor<float>& ring,
    const LocalTensor<half>& a1All, const LocalTensor<half>& b1All, const LocalTensor<half>& a2All,
    const LocalTensor<half>& b2All, const LocalTensor<float>& cLoc, uint64_t totalSteps)
{
    constexpr uint32_t kTM = 128U;
    constexpr uint32_t kTN = 256U;
    constexpr uint32_t kTK1 = 256U;
    uint32_t loadPrevBatch = 0xFFFFFFFFU;
    uint32_t outPrevBatch = 0xFFFFFFFFU;
    GlobalTensor<half> loadAg;
    GlobalTensor<half> loadBg;
    GlobalTensor<half> outCg;
    uint32_t k0Idx = 0U;

    FastCubeSetOrWaitFlags(false);
    FastIssueL1Load<TA, TB>(0ULL, ctx, t, ap, bp, a1All, b1All, loadPrevBatch, loadAg, loadBg);
    for (uint64_t step = 0ULL; step < totalSteps; ++step) {
        if (step + 1ULL < totalSteps) {
            FastIssueL1Load<TA, TB>(step + 1ULL, ctx, t, ap, bp, a1All, b1All, loadPrevBatch, loadAg, loadBg);
        }
        const FastTileInfo ti = DecodeFastTile(step, ctx, t.batchCount);
        const uint32_t s1 = static_cast<uint32_t>(step & 1ULL);
        FastRunK0Loop<TA, TB>(
            a1All[s1 * kTM * kTK1], b1All[s1 * kTK1 * kTN], a2All, b2All, cLoc, ti.mPad, ti.nPad, ti.k1Pad, ti.kc,
            static_cast<event_t>(s1), k0Idx);
        if (ti.kc + 1U == ctx.kChunks) {
            FastStoreTile<IS_MIX>(cLoc, cp, ring, t, ctx.aicIdx, ti, outPrevBatch, outCg);
        }
    }
    FastCubeSetOrWaitFlags(true);
}

template <bool TA, bool TB, bool IS_MIX>
__aicore__ inline void RunHgemmFastCubeImpl(
    GM_ADDR aarray, GM_ADDR barray, GM_ADDR carray, GM_ADDR ringGm, const GemmBatched22Tiling& t)
{
    constexpr uint32_t kTM = 128U;
    constexpr uint32_t kTN = 256U;
    constexpr uint32_t kTK1 = 256U;
    uint64_t myIters = 0ULL;
    const FastCubeCtx ctx = MakeFastCubeCtx<IS_MIX>(t, myIters);
    if (myIters == 0ULL || ctx.kChunks == 0U) {
        return;
    }
    InitSocState();
    LocalTensor<half> a1All(TPosition::A1, 0U, 2U * kTM * kTK1);
    LocalTensor<half> b1All(TPosition::B1, 2U * kTM * kTK1 * sizeof(half), 2U * kTK1 * kTN);
    LocalTensor<half> a2All(TPosition::A2, 0U, 2U * 16384U);
    LocalTensor<half> b2All(TPosition::B2, 0U, 2U * 16384U);
    LocalTensor<float> cLoc(TPosition::CO1, 0U, kTM * kTN);

    GlobalTensor<uint64_t> ap;
    GlobalTensor<uint64_t> bp;
    GlobalTensor<uint64_t> cp;
    GlobalTensor<float> ring;
    ap.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(aarray));
    bp.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(barray));
    if constexpr (!IS_MIX) {
        cp.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(carray));
    } else {
        ring.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(ringGm));
    }
    FastCubeRunSteps<TA, TB, IS_MIX>(
        ctx, t, ap, bp, cp, ring, a1All, b1All, a2All, b2All, cLoc, myIters * static_cast<uint64_t>(ctx.kChunks));
}

} // namespace gemm_batched22
