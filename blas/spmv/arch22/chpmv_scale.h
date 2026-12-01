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

// alpha=0 needs only beta*y. Work in physical ascending order within each
// owned output tile, so positive and negative strides share the same DMA.
template <bool Strided, uint32_t TileRows = 256>
class ChpmvScale {
public:
    __aicore__ inline explicit ChpmvScale(const ChpmvTilingData& tiling) : t(tiling) {}
    __aicore__ inline void Run(GM_ADDR y)
    {
        AscendC::TPipe pipe;
        Init(y, &pipe);
        const uint32_t block = AscendC::GetBlockIdx();
        const uint32_t begin = chpmv::BlockBegin(t, block);
        const uint32_t end = chpmv::BlockEnd(t, block);
        const uint64_t stride = t.incy < 0 ? -t.incy : t.incy;
        const uint32_t gap = static_cast<uint32_t>((stride - 1) * COMPLEX_BYTES);
        for (uint32_t start = begin; start < end; start += ROWS) {
            const uint32_t count = chpmv::Min(ROWS, end - start);
            const int64_t first = t.yStart + int64_t(t.incy < 0 ? start + count - 1 : start) * t.incy;
            if (t.betaReal == 0 && t.betaImag == 0) {
                AscendC::Duplicate(raw, 0.0f, STORAGE_STRIDE * count);
            } else {
                Load(first, count, gap);
                Compute(count);
            }
            Store(first, count, gap);
        }
        AscendC::SetVectorMask<float>(~0ULL, ~0ULL);
        pipe_ = nullptr;
    }

private:
    static constexpr uint32_t ROWS = TileRows;
    static constexpr uint32_t COMPLEX_BYTES = 2 * sizeof(float);
    static constexpr uint32_t STORAGE_STRIDE = Strided ? 8 : 2;
    static constexpr uint32_t REAL = STORAGE_STRIDE * ROWS;
    static constexpr uint32_t IMAG = REAL + ROWS;
    static constexpr uint32_t PRODUCT_0 = IMAG + ROWS;
    static constexpr uint32_t PRODUCT_1 = PRODUCT_0 + ROWS;
    static constexpr uint32_t PRODUCT_2 = PRODUCT_1 + ROWS;
    static constexpr uint32_t PRODUCT_3 = PRODUCT_2 + ROWS;
    static constexpr uint32_t INDEX = PRODUCT_3 + ROWS;
    static constexpr uint32_t INDEX_COUNT = STORAGE_STRIDE * ROWS;
    static constexpr uint32_t WORK = INDEX + INDEX_COUNT;
    static constexpr uint32_t BYTES = (WORK + INDEX_COUNT) * sizeof(float);
    static_assert(ROWS % 64 == 0 && BYTES <= 32 * 1024);
    static_assert((STORAGE_STRIDE * (ROWS - 1) + 2) * sizeof(float) <= REAL * sizeof(float));

    __aicore__ inline void Init(GM_ADDR y, AscendC::TPipe* pipe)
    {
        pipe_ = pipe;
        gm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(y));
        pipe->InitBuffer(buffer, BYTES);
        raw = buffer.Get<float>();
        real = raw[REAL];
        imag = raw[IMAG];
        p0 = raw[PRODUCT_0];
        p1 = raw[PRODUCT_1];
        p2 = raw[PRODUCT_2];
        p3 = raw[PRODUCT_3];
        index = buffer.Get<uint32_t>()[INDEX];
        inputIndex = buffer.Get<uint32_t>()[WORK];
        if (t.betaReal != 0 || t.betaImag != 0)
            Indices();
    }
    __aicore__ inline void Indices()
    {
        auto out = index.ReinterpretCast<int32_t>();
        auto work = inputIndex.ReinterpretCast<int32_t>();
        AscendC::CreateVecIndex(work, int32_t(0), INDEX_COUNT);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::ShiftRight(out, work, int32_t(1), INDEX_COUNT);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Muls(out, out, int32_t(2), INDEX_COUNT);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Sub(out, work, out, INDEX_COUNT);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::ShiftRight(work, work, int32_t(Strided ? 3 : 1), INDEX_COUNT);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Muls(out, out, int32_t(ROWS * sizeof(float)), INDEX_COUNT);
        AscendC::Muls(work, work, int32_t(sizeof(float)), INDEX_COUNT);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Add(out, out, work, INDEX_COUNT);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::CreateVecIndex(work, int32_t(0), ROWS);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Muls(work, work, int32_t(STORAGE_STRIDE * sizeof(float)), ROWS);
        AscendC::PipeBarrier<PIPE_V>();
    }
    template <AscendC::HardEvent Event>
    __aicore__ inline void Sync()
    {
        const auto event = static_cast<event_t>(pipe_->FetchEventID(Event));
        AscendC::SetFlag<Event>(event);
        AscendC::WaitFlag<Event>(event);
    }
    __aicore__ inline void Load(int64_t first, uint32_t count, uint32_t gap)
    {
        Sync<AscendC::HardEvent::V_MTE2>();
        if constexpr (Strided) {
            AscendC::DataCopyPad(
                raw, gm[first * 2], AscendC::DataCopyExtParams{static_cast<uint16_t>(count), COMPLEX_BYTES, gap, 0, 0},
                AscendC::DataCopyPadExtParams<float>{false, 0, 0, 0});
        } else {
            AscendC::DataCopyPad(
                raw, gm[first * 2], AscendC::DataCopyExtParams{1, count * COMPLEX_BYTES, 0, 0, 0},
                AscendC::DataCopyPadExtParams<float>{false, 0, 0, 0});
        }
        Sync<AscendC::HardEvent::MTE2_V>();
    }
    __aicore__ inline void Compute(uint32_t count)
    {
        AscendC::Gather(real, raw, inputIndex, 0, count);
        AscendC::Gather(imag, raw, inputIndex, sizeof(float), count);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Muls(p0, real, t.betaReal, count);
        AscendC::Muls(p1, imag, t.betaImag, count);
        AscendC::Muls(p2, imag, t.betaReal, count);
        AscendC::Muls(p3, real, t.betaImag, count);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Sub(real, p0, p1, count);
        AscendC::Add(imag, p2, p3, count);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Gather(raw, real, index, 0, STORAGE_STRIDE * count);
        AscendC::PipeBarrier<PIPE_V>();
    }
    __aicore__ inline void Store(int64_t first, uint32_t count, uint32_t gap)
    {
        Sync<AscendC::HardEvent::V_MTE3>();
        if constexpr (Strided) {
            AscendC::DataCopyPad(
                gm[first * 2], raw, AscendC::DataCopyExtParams{static_cast<uint16_t>(count), COMPLEX_BYTES, 0, gap, 0});
        } else {
            AscendC::DataCopyPad(gm[first * 2], raw, AscendC::DataCopyExtParams{1, count * COMPLEX_BYTES, 0, 0, 0});
        }
        Sync<AscendC::HardEvent::MTE3_V>();
    }
    const ChpmvTilingData& t;
    AscendC::TPipe* pipe_ = nullptr;
    AscendC::TBuf<AscendC::TPosition::VECCALC> buffer;
    AscendC::GlobalTensor<float> gm;
    AscendC::LocalTensor<float> raw, real, imag, p0, p1, p2, p3;
    AscendC::LocalTensor<uint32_t> index, inputIndex;
};
