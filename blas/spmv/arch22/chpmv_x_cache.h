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
#include "chpmv_compute.h"

// The matrix workspace is not in use while x is cached. Stage a bounded
// valid-element DMA layout there, then Gather the requested complex elements.
class ChpmvXCache {
public:
    static constexpr uint32_t MAX_STRIDE = CHPMV_SHORT_X_MAX_STRIDE;
    template <bool Wide = false, uint32_t Chunk = 512>
    __aicore__ inline static void Run(
        const ChpmvTilingData& t, AscendC::GlobalTensor<float> gm, AscendC::LocalTensor<float> dst,
        AscendC::LocalTensor<float> workspace, AscendC::TPipe* pipe)
    {
        const uint64_t stride = t.incx < 0 ? -t.incx : t.incx;
        if (!Wide && stride > 1 && stride <= 3 &&
            reinterpret_cast<uint64_t>(gm.GetPhyAddr(0)) % sizeof(uint64_t) == 0) {
            CacheWords(t, gm, dst, pipe, stride);
            return;
        }
        static_assert(Chunk > 0 && Chunk % INDEX_LANES == 0 && Chunk <= 512);
        constexpr uint32_t indexBase = Chunk * CHPMV_ALIGNMENT / sizeof(float);
        auto index = workspace.ReinterpretCast<int32_t>()[indexBase];
        auto parity = workspace.ReinterpretCast<int32_t>()[indexBase + 2 * Chunk];
        for (uint32_t begin = 0; begin < t.n; begin += Chunk) {
            const uint32_t count = chpmv::Min(Chunk, t.n - begin);
            const int64_t first = t.xStart + int64_t(t.incx < 0 ? begin + count - 1 : begin) * t.incx;
            const uint32_t localStride = stride == 1 ? 1 : CHPMV_ALIGNMENT / COMPLEX_BYTES;
            Indices(index, parity, count, localStride, t.incx < 0);
            Sync<AscendC::HardEvent::V_MTE2>(pipe);
            Load(workspace, gm[2 * first], count, stride);
            Sync<AscendC::HardEvent::MTE2_V>(pipe);
            AscendC::Gather(dst[2 * begin], workspace, index.ReinterpretCast<uint32_t>(), 0, 2 * count);
            AscendC::PipeBarrier<PIPE_V>();
        }
        Sync<AscendC::HardEvent::V_S>(pipe);
    }

private:
    static constexpr uint32_t INDEX_LANES = 64;
    static constexpr uint32_t COMPLEX_BYTES = 2 * sizeof(float);
    static_assert(512 * (CHPMV_ALIGNMENT + 4 * sizeof(float)) <= CHPMV_MATRIX_BYTES);
    __aicore__ inline static void Load(
        AscendC::LocalTensor<float> dst, AscendC::GlobalTensor<float> gm, uint32_t count, uint64_t stride)
    {
        const AscendC::DataCopyPadExtParams<float> pad{false, 0, 0, 0};
        if (stride == 1) {
            AscendC::DataCopyPad(dst, gm, AscendC::DataCopyExtParams{1, count * COMPLEX_BYTES, 0, 0, 0}, pad);
        } else if (stride <= CHPMV_MAX_DMA_X_STRIDE) {
            AscendC::DataCopyPad(
                dst, gm,
                AscendC::DataCopyExtParams{
                    static_cast<uint16_t>(count), COMPLEX_BYTES, static_cast<uint32_t>((stride - 1) * COMPLEX_BYTES), 0,
                    0},
                pad);
        } else {
            // A DMA stride is only 32 bits; keep wider addresses in 64 bits.
            // This exceptional copy loop is bounded by the x tile, not n.
            for (uint32_t i = 0; i < count; ++i)
                AscendC::DataCopyPad(
                    dst[i * (CHPMV_ALIGNMENT / sizeof(float))], gm[2 * i * stride],
                    AscendC::DataCopyExtParams{1, COMPLEX_BYTES, 0, 0, 0}, pad);
        }
    }
    // Cache a short window of valid elements; scalar loads preserve both
    // float components bit-for-bit and never materialize stride holes in UB.
    __aicore__ inline static void CacheWords(
        const ChpmvTilingData& t, AscendC::GlobalTensor<float> gm, AscendC::LocalTensor<float> dst,
        AscendC::TPipe* pipe, uint32_t stride)
    {
        Sync<AscendC::HardEvent::V_S>(pipe);
        AscendC::GlobalTensor<uint64_t> words;
        words.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(gm.GetPhyAddr(0)));
        auto cached = dst.ReinterpretCast<uint64_t>();
        constexpr uint32_t cacheLineBytes = 64;
        constexpr uint32_t prefetchRows = 32;
        const uint32_t step = chpmv::Min(prefetchRows, cacheLineBytes / (stride * COMPLEX_BYTES));
        for (uint32_t begin = 0; begin < t.n; begin += prefetchRows) {
            const uint32_t end = begin + chpmv::Min(prefetchRows, t.n - begin);
            for (uint32_t i = begin; i < end; i += step)
                AscendC::DataCachePreload(words[t.xStart + int64_t(i) * t.incx], int16_t(0));
            for (uint32_t i = begin; i < end; ++i)
                cached.SetValue(i, words.GetValue(t.xStart + int64_t(i) * t.incx));
        }
    }
    template <AscendC::HardEvent Event>
    __aicore__ inline static void Sync(AscendC::TPipe* pipe)
    {
        const auto event = static_cast<event_t>(pipe->FetchEventID(Event));
        AscendC::SetFlag<Event>(event);
        AscendC::WaitFlag<Event>(event);
    }
    __aicore__ inline static void Indices(
        AscendC::LocalTensor<int32_t> index, AscendC::LocalTensor<int32_t> parity, uint32_t count, uint32_t stride,
        bool reverse)
    {
        // Gather reads a full vector of offsets even for a masked tail.
        // Keep unused offsets initialized and pointing inside the staged span.
        if ((2 * count) % INDEX_LANES != 0)
            AscendC::Duplicate(index, int32_t(0), (2 * count + INDEX_LANES - 1) / INDEX_LANES * INDEX_LANES);
        AscendC::CreateVecIndex(parity, int32_t(0), 2 * count);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::ShiftRight(index, parity, int32_t(1), 2 * count);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Muls(index, index, int32_t(2), 2 * count);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Sub(parity, parity, index, 2 * count);
        AscendC::PipeBarrier<PIPE_V>();
        const int32_t scale = int32_t(stride * sizeof(float));
        AscendC::Muls(index, index, reverse ? -scale : scale, 2 * count);
        AscendC::Muls(parity, parity, int32_t(sizeof(float)), 2 * count);
        AscendC::PipeBarrier<PIPE_V>();
        if (reverse) {
            AscendC::Adds(index, index, int32_t((count - 1) * stride * COMPLEX_BYTES), 2 * count);
            AscendC::PipeBarrier<PIPE_V>();
        }
        AscendC::Add(index, index, parity, 2 * count);
        AscendC::PipeBarrier<PIPE_V>();
    }
};
