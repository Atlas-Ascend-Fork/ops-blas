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

template <typename T>
struct ShortKDirectBufs {
    TBuf<TPosition::A1> a1Buf;
    TBuf<TPosition::B1> b1Buf;
    TBuf<TPosition::A2> a2Buf;
    TBuf<TPosition::B2> b2Buf;
    TBuf<TPosition::CO1> cBuf;
    LocalTensor<T> a1All;
    LocalTensor<T> b1All;
    LocalTensor<T> a2All;
    LocalTensor<T> b2;
    LocalTensor<float> cAll;

    __aicore__ inline void Init(TPipe& pipe, uint32_t kPad, bool zeroL1)
    {
        constexpr uint32_t kTM = 32U;
        constexpr uint32_t kTN = 512U;
        pipe.InitBuffer(a1Buf, 3U * kTM * kPad * sizeof(T));
        pipe.InitBuffer(b1Buf, 2U * kPad * kTN * sizeof(T));
        pipe.InitBuffer(a2Buf, 2U * kTM * kPad * sizeof(T));
        pipe.InitBuffer(b2Buf, kPad * kTN * sizeof(T));
        pipe.InitBuffer(cBuf, 2U * kTM * kTN * sizeof(float));
        a1All = a1Buf.Get<T>();
        b1All = b1Buf.Get<T>();
        a2All = a2Buf.Get<T>();
        b2 = b2Buf.Get<T>();
        cAll = cBuf.Get<float>();
        if (zeroL1) {
            ZeroL1Buffer(a1All, 3U * kTM * kPad * sizeof(T));
            ZeroL1Buffer(b1All, 2U * kPad * kTN * sizeof(T));
            PipeBarrier<PIPE_ALL>();
        }
    }
};

template <typename T, bool TA, bool TB>
__aicore__ inline void RunShortKRowTile(
    const LocalTensor<T>& a1All, const LocalTensor<T>& a2All, const LocalTensor<T>& b2, const LocalTensor<float>& cAll,
    const GlobalTensor<T>& bg, const GlobalTensor<T>& cg, const GemmBatched22Tiling& t, uint32_t kPad, uint32_t curN,
    uint32_t nPad, uint64_t col0, uint64_t row0, uint32_t s)
{
    constexpr uint32_t kTM = 32U;
    constexpr uint32_t kTN = 512U;
    const uint32_t n = static_cast<uint32_t>(t.n);
    const uint32_t k = static_cast<uint32_t>(t.k);
    const uint32_t aSlotElems = kTM * kPad;
    const uint32_t cSlotElems = kTM * kTN;
    const uint32_t curM = (static_cast<uint64_t>(n) - row0 < kTM) ? static_cast<uint32_t>(n - row0) : kTM;
    const uint32_t mPad = ((curM + 15U) / 16U) * 16U;
    const event_t ev = static_cast<event_t>(s);
    auto a1Use = (curM < kTM) ? a1All[2U * aSlotElems] : a1All[s * aSlotElems];
    auto a2Use = a2All[s * aSlotElems];
    auto cLoc = cAll[s * cSlotElems];

    WaitFlag<HardEvent::MTE1_MTE2>(ev);
    Nd2NzParams ca = MakeSmallNd2Nz(TB ? k : curM, TB ? curM : k, static_cast<uint32_t>(t.ldb), TB ? kPad : mPad, 0U);
    DataCopy(a1Use, bg[TB ? row0 : row0 * static_cast<uint64_t>(t.ldb)], ca);
    SetFlag<HardEvent::MTE2_MTE1>(ev);

    WaitFlag<HardEvent::MTE2_MTE1>(ev);
    WaitFlag<HardEvent::M_MTE1>(ev);
    const LoadData3DParamsV2<float> la3d = TB ? MakeSmallLoad3D(kPad, mPad, true) : MakeSmallLoad3D(mPad, kPad, false);
    LoadSmallL0A<T, TB>(a2Use, a1Use, mPad, kPad, la3d);
    SetFlag<HardEvent::MTE1_MTE2>(ev);
    SetFlag<HardEvent::MTE1_M>(ev);

    WaitFlag<HardEvent::MTE1_M>(ev);
    WaitFlag<HardEvent::FIX_M>(ev);
    Mmad(cLoc, a2Use, b2, MakeMmadParams(mPad, nPad, kPad, true));
    SetFlag<HardEvent::M_MTE1>(ev);
    SetFlag<HardEvent::M_FIX>(ev);

    WaitFlag<HardEvent::M_FIX>(ev);
    FixpipeParamsV220 fp(
        static_cast<uint16_t>(curN), static_cast<uint16_t>(curM), static_cast<uint16_t>(mPad),
        static_cast<uint32_t>(t.ldc), false);
    fp.quantPre = (sizeof(T) == 2) ? QuantMode_t::F322F16 : QuantMode_t::NoQuant;
    fp.ndNum = 1U;
    Fixpipe<T, float, CFG_ROW_MAJOR>(cg[row0 * static_cast<uint64_t>(t.ldc) + col0], cLoc, fp);
    SetFlag<HardEvent::FIX_M>(ev);
}

template <typename T, bool TA, bool TB>
__aicore__ inline void RunShortKTask(
    ShortKDirectBufs<T>& buf, const GlobalTensor<uint64_t>& ap, const GlobalTensor<uint64_t>& bp,
    const GlobalTensor<uint64_t>& cp, const GemmBatched22Tiling& t, uint64_t task, uint64_t perBatchTasks,
    uint64_t rowTiles, uint32_t rowChunks, uint32_t kPad, uint32_t& prevBatch, GlobalTensor<T>& ag, GlobalTensor<T>& bg,
    GlobalTensor<T>& cg)
{
    constexpr uint32_t kTM = 32U;
    constexpr uint32_t kTN = 512U;
    if (perBatchTasks == 0ULL || rowChunks == 0U) {
        return;
    }
    const uint32_t m = static_cast<uint32_t>(t.m);
    const uint32_t k = static_cast<uint32_t>(t.k);
    const uint32_t batch = static_cast<uint32_t>(task / perBatchTasks);
    const uint64_t rem = task % perBatchTasks;
    const uint64_t col0 = (rem / rowChunks) * kTN;
    const uint64_t chunkIdx = rem % rowChunks;
    const uint64_t rStart = (rowTiles * chunkIdx) / rowChunks;
    const uint64_t rEnd = (rowTiles * (chunkIdx + 1ULL)) / rowChunks;
    if (rStart >= rEnd) {
        return;
    }
    if (batch != prevBatch) {
        BindPtr(ag, ap, batch);
        BindPtr(bg, bp, batch);
        BindPtr(cg, cp, batch);
        prevBatch = batch;
    }
    const uint32_t curN = (static_cast<uint64_t>(m) - col0 < kTN) ? static_cast<uint32_t>(m - col0) : kTN;
    const uint32_t nPad = ((curN + 15U) / 16U) * 16U;
    auto b1Use = (curN < kTN) ? buf.b1All[kPad * kTN] : buf.b1All;
    Nd2NzParams cb = MakeSmallNd2Nz(TA ? curN : k, TA ? k : curN, static_cast<uint32_t>(t.lda), TA ? nPad : kPad, 0U);
    DataCopy(b1Use, ag[TA ? col0 * static_cast<uint64_t>(t.lda) : col0], cb);
    PipeBarrier<PIPE_ALL>();
    LoadSmallL0B<T, TA>(buf.b2, b1Use, kPad, nPad, MakeSmallLoad3D(kPad, nPad, true));
    PipeBarrier<PIPE_ALL>();

    SmallCubeInitFlags();
    for (uint64_t r = rStart; r < rEnd; ++r) {
        RunShortKRowTile<T, TA, TB>(
            buf.a1All, buf.a2All, buf.b2, buf.cAll, bg, cg, t, kPad, curN, nPad, col0, r * kTM,
            static_cast<uint32_t>((r - rStart) & 1ULL));
    }
    SmallCubeDrainFlags();
}

template <typename T, bool TA, bool TB>
__aicore__ inline void RunShortKDirectCube(GM_ADDR aarray, GM_ADDR barray, GM_ADDR carray, const GemmBatched22Tiling& t)
{
    constexpr uint32_t kTM = 32U;
    constexpr uint32_t kTN = 512U;
    const uint32_t m = static_cast<uint32_t>(t.m);
    const uint32_t n = static_cast<uint32_t>(t.n);
    const uint32_t k = static_cast<uint32_t>(t.k);
    const uint32_t kPad = ((k + 15U) / 16U) * 16U;
    const uint64_t rowTiles = (static_cast<uint64_t>(n) + kTM - 1U) / kTM;
    const uint64_t colTiles = (static_cast<uint64_t>(m) + kTN - 1U) / kTN;
    const uint32_t rowChunks = (t.splitParts >= 1U) ? t.splitParts : 1U;
    const uint64_t perBatchTasks = colTiles * static_cast<uint64_t>(rowChunks);
    const uint64_t totalTasks = perBatchTasks * static_cast<uint64_t>(t.batchCount);
    if (GetBlockIdx() >= totalTasks || perBatchTasks == 0ULL) {
        return;
    }
    InitSmallCubeSoc<T>();
    TPipe pipe;
    ShortKDirectBufs<T> buf;
    buf.Init(pipe, kPad, (k & 15U) != 0U || (m & 15U) != 0U || (n & 15U) != 0U);
    GlobalTensor<uint64_t> ap;
    GlobalTensor<uint64_t> bp;
    GlobalTensor<uint64_t> cp;
    ap.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(aarray));
    bp.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(barray));
    cp.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(carray));

    uint32_t prevBatch = 0xFFFFFFFFU;
    GlobalTensor<T> ag;
    GlobalTensor<T> bg;
    GlobalTensor<T> cg;
    for (uint64_t task = GetBlockIdx(); task < totalTasks; task += GetBlockNum()) {
        RunShortKTask<T, TA, TB>(
            buf, ap, bp, cp, t, task, perBatchTasks, rowTiles, rowChunks, kPad, prevBatch, ag, bg, cg);
    }
}

} // namespace gemm_batched22
