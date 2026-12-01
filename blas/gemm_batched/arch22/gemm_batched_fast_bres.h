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

__aicore__ inline void FastBResDecodeStep(
    uint64_t stepIdx, uint64_t fullSteps, uint64_t fullPairs, uint32_t aicIdx, uint32_t aicNum, uint64_t& pairTask,
    uint32_t& colIdx, uint32_t& kc, bool& loadB, bool& releaseB)
{
    if (stepIdx < fullSteps) {
        pairTask = static_cast<uint64_t>(aicIdx) + (stepIdx >> 3) * aicNum;
        const uint32_t sub = static_cast<uint32_t>(stepIdx & 7ULL);
        colIdx = sub >> 2;
        kc = sub & 3U;
        loadB = (colIdx == 0U);
        releaseB = (colIdx == 1U);
        return;
    }
    pairTask = fullPairs + static_cast<uint64_t>(aicIdx >> 1);
    colIdx = aicIdx & 1U;
    kc = static_cast<uint32_t>(stepIdx - fullSteps);
    loadB = true;
    releaseB = true;
}

__aicore__ inline void FastBResIssueL1(
    uint64_t stepIdx, uint64_t fullSteps, uint64_t fullPairs, uint32_t aicIdx, uint32_t aicNum,
    const GemmBatched22Tiling& t, const GlobalTensor<uint64_t>& ap, const GlobalTensor<uint64_t>& bp,
    const LocalTensor<half>& a1All, const LocalTensor<half>& b1All, uint32_t& loadPrevBatch, GlobalTensor<half>& loadAg,
    GlobalTensor<half>& loadBg)
{
    constexpr uint32_t kTM = 128U;
    constexpr uint32_t kTN = 256U;
    constexpr uint32_t kTK1 = 256U;
    uint64_t pairTask = 0ULL;
    uint32_t colIdx = 0U;
    uint32_t kc = 0U;
    bool loadB = false;
    bool releaseB = false;
    FastBResDecodeStep(stepIdx, fullSteps, fullPairs, aicIdx, aicNum, pairTask, colIdx, kc, loadB, releaseB);
    const uint32_t s1 = static_cast<uint32_t>(stepIdx & 1ULL);
    const event_t evB1 = static_cast<event_t>(s1);
    const uint32_t batch = static_cast<uint32_t>(pairTask >> 2);
    const uint64_t row = (pairTask & 3ULL) * kTM;
    const uint64_t col = static_cast<uint64_t>(colIdx) * kTN;
    const uint32_t kBase = kc * kTK1;
    if (batch != loadPrevBatch) {
        BindPtr(loadAg, ap, batch);
        BindPtr(loadBg, bp, batch);
        loadPrevBatch = batch;
    }
    if (loadB) {
        WaitFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(2U + kc));
        Nd2NzParams ca = MakeSmallNd2Nz(kTK1, kTM, static_cast<uint32_t>(t.ldb), kTK1, 0U);
        DataCopy(a1All[kc * kTM * kTK1], loadBg[static_cast<uint64_t>(kBase) * t.ldb + row], ca);
    }
    WaitFlag<HardEvent::MTE1_MTE2>(evB1);
    Nd2NzParams cb = MakeSmallNd2Nz(kTK1, kTN, static_cast<uint32_t>(t.lda), kTK1, 0U);
    DataCopy(b1All[s1 * kTK1 * kTN], loadAg[static_cast<uint64_t>(kBase) * t.lda + col], cb);
    SetFlag<HardEvent::MTE2_MTE1>(evB1);
}

__aicore__ inline void FastBResMmadChunk(
    const LocalTensor<half>& a1, const LocalTensor<half>& b1, const LocalTensor<half>& a2All,
    const LocalTensor<half>& b2All, const LocalTensor<float>& cLoc, uint32_t kc, bool releaseB, event_t evB1,
    uint32_t& k0Idx)
{
    const LoadData2dParams lpA(0U, 4U, 1U, 0U, 0U, true, 0U);
    const LoadData2dParams lpB(0U, 16U, 16U, 0U, 0U, true, 0U);
    WaitFlag<HardEvent::MTE2_MTE1>(evB1);
    for (uint32_t k0 = 0U; k0 < 256U; k0 += 64U, ++k0Idx) {
        const uint32_t s0 = k0Idx & 1U;
        const event_t ev0 = static_cast<event_t>(s0);
        const uint32_t kb0 = k0 >> 4;
        auto a2 = a2All[s0 * 16384U];
        auto b2 = b2All[s0 * 16384U];
        WaitFlag<HardEvent::M_MTE1>(ev0);
        for (uint32_t mb = 0U; mb < 8U; ++mb) {
            LoadData(a2[mb * 1024U], a1[(mb * 16U + kb0) * 256U], lpA);
        }
        for (uint32_t kb = 0U; kb < 4U; ++kb) {
            LoadData(b2[kb * 4096U], b1[(kb0 + kb) * 256U], lpB);
        }
        if (k0 + 64U >= 256U) {
            SetFlag<HardEvent::MTE1_MTE2>(evB1);
            if (releaseB) {
                SetFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(2U + kc));
            }
        }
        SetFlag<HardEvent::MTE1_M>(ev0);
        WaitFlag<HardEvent::MTE1_M>(ev0);
        if (kc == 0U && k0 == 0U) {
            WaitFlag<HardEvent::FIX_M>(EVENT_ID0);
        }
        Mmad(cLoc, a2, b2, MakeMmadParams(128U, 256U, 64U, kc == 0U && k0 == 0U));
        SetFlag<HardEvent::M_MTE1>(ev0);
    }
}

__aicore__ inline void FastBResSetOrWaitFlags(bool isWait)
{
    if (!isWait) {
        for (uint32_t i = 0U; i < 6U; ++i) {
            SetFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(i));
        }
        SetFlag<HardEvent::M_MTE1>(EVENT_ID0);
        SetFlag<HardEvent::M_MTE1>(EVENT_ID1);
        SetFlag<HardEvent::FIX_M>(EVENT_ID0);
        return;
    }
    for (uint32_t i = 0U; i < 6U; ++i) {
        WaitFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(i));
    }
    WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
    WaitFlag<HardEvent::M_MTE1>(EVENT_ID1);
    WaitFlag<HardEvent::FIX_M>(EVENT_ID0);
    PipeBarrier<PIPE_ALL>();
}

__aicore__ inline void FastBResStoreTile(
    const LocalTensor<float>& cLoc, const GlobalTensor<uint64_t>& cp, const FixpipeParamsV220& fp, uint64_t pairTask,
    uint32_t colIdx, int32_t ldc, uint32_t& outPrevBatch, GlobalTensor<half>& outCg)
{
    const uint32_t batch = static_cast<uint32_t>(pairTask >> 2);
    if (batch != outPrevBatch) {
        BindPtr(outCg, cp, batch);
        outPrevBatch = batch;
    }
    SetFlag<HardEvent::M_FIX>(EVENT_ID0);
    WaitFlag<HardEvent::M_FIX>(EVENT_ID0);
    Fixpipe<half, float, CFG_ROW_MAJOR>(
        outCg[(pairTask & 3ULL) * 128ULL * static_cast<uint64_t>(ldc) + static_cast<uint64_t>(colIdx) * 256U], cLoc,
        fp);
    SetFlag<HardEvent::FIX_M>(EVENT_ID0);
}

__aicore__ inline uint64_t ComputeFastBResPlan(
    uint32_t batchCount, uint32_t aicIdx, uint32_t aicNum, uint64_t& fullPairs, uint64_t& fullSteps)
{
    if (aicNum == 0U) {
        return 0ULL;
    }
    const uint64_t totalPairs = 4ULL * static_cast<uint64_t>(batchCount);
    fullPairs = (totalPairs / aicNum) * static_cast<uint64_t>(aicNum);
    const uint64_t remPairs = totalPairs - fullPairs;
    const bool splitTail = (remPairs > 0ULL) && (2ULL * remPairs <= static_cast<uint64_t>(aicNum));
    fullSteps = splitTail ? ((totalPairs / aicNum) * 8ULL) : (ComputeMyIters(totalPairs, aicIdx, aicNum) * 8ULL);
    return splitTail ? (fullSteps + ((static_cast<uint64_t>(aicIdx) < 2ULL * remPairs) ? 4ULL : 0ULL)) : fullSteps;
}

__aicore__ inline void FastBResRunLoop(
    const GlobalTensor<uint64_t>& ap, const GlobalTensor<uint64_t>& bp, const GlobalTensor<uint64_t>& cp,
    const LocalTensor<half>& a1All, const LocalTensor<half>& b1All, const LocalTensor<half>& a2All,
    const LocalTensor<half>& b2All, const LocalTensor<float>& cLoc, const GemmBatched22Tiling& t, uint32_t aicIdx,
    uint32_t aicNum, uint64_t fullPairs, uint64_t fullSteps, uint64_t totalSteps)
{
    uint32_t loadPrevBatch = 0xFFFFFFFFU;
    uint32_t outPrevBatch = 0xFFFFFFFFU;
    GlobalTensor<half> loadAg;
    GlobalTensor<half> loadBg;
    GlobalTensor<half> outCg;
    uint32_t k0Idx = 0U;
    FixpipeParamsV220 fp(256U, 128U, 128U, static_cast<uint32_t>(t.ldc), false);
    fp.quantPre = QuantMode_t::F322F16;
    fp.ndNum = 1U;

    FastBResSetOrWaitFlags(false);
    FastBResIssueL1(0ULL, fullSteps, fullPairs, aicIdx, aicNum, t, ap, bp, a1All, b1All, loadPrevBatch, loadAg, loadBg);
    for (uint64_t step = 0ULL; step < totalSteps; ++step) {
        if (step + 1ULL < totalSteps) {
            FastBResIssueL1(
                step + 1ULL, fullSteps, fullPairs, aicIdx, aicNum, t, ap, bp, a1All, b1All, loadPrevBatch, loadAg,
                loadBg);
        }
        uint64_t pairTask = 0ULL;
        uint32_t colIdx = 0U;
        uint32_t kc = 0U;
        bool loadB = false;
        bool releaseB = false;
        FastBResDecodeStep(step, fullSteps, fullPairs, aicIdx, aicNum, pairTask, colIdx, kc, loadB, releaseB);
        const uint32_t s1 = static_cast<uint32_t>(step & 1ULL);
        FastBResMmadChunk(
            a1All[kc * 32768U], b1All[s1 * 65536U], a2All, b2All, cLoc, kc, releaseB, static_cast<event_t>(s1), k0Idx);
        if (kc == 3U) {
            FastBResStoreTile(cLoc, cp, fp, pairTask, colIdx, t.ldc, outPrevBatch, outCg);
        }
    }
    FastBResSetOrWaitFlags(true);
}

__aicore__ inline void RunHgemmFastBResNT(GM_ADDR aarray, GM_ADDR barray, GM_ADDR carray, const GemmBatched22Tiling& t)
{
    const uint32_t aicIdx = GetBlockIdx();
    const uint32_t aicNum = GetBlockNum();
    uint64_t fullPairs = 0ULL;
    uint64_t fullSteps = 0ULL;
    const uint64_t totalSteps = ComputeFastBResPlan(t.batchCount, aicIdx, aicNum, fullPairs, fullSteps);
    if (totalSteps == 0ULL) {
        return;
    }
    InitSocState();
    LocalTensor<half> a1All(TPosition::A1, 0U, 4U * 32768U);
    LocalTensor<half> b1All(TPosition::B1, 4U * 32768U * sizeof(half), 2U * 65536U);
    LocalTensor<half> a2All(TPosition::A2, 0U, 2U * 16384U);
    LocalTensor<half> b2All(TPosition::B2, 0U, 2U * 16384U);
    LocalTensor<float> cLoc(TPosition::CO1, 0U, 32768U);
    GlobalTensor<uint64_t> ap;
    GlobalTensor<uint64_t> bp;
    GlobalTensor<uint64_t> cp;
    ap.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(aarray));
    bp.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(barray));
    cp.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(carray));
    FastBResRunLoop(ap, bp, cp, a1All, b1All, a2All, b2All, cLoc, t, aicIdx, aicNum, fullPairs, fullSteps, totalSteps);
}

} // namespace gemm_batched22
