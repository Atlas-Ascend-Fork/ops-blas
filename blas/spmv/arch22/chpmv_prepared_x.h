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

class ChpmvPreparedX {
    static constexpr uint32_t LANES = CHPMV_COLS;
    static constexpr uint32_t BROADCAST = LANES * 8;
    static constexpr uint32_t PLANES = 4;
    static constexpr uint32_t INDEX = PLANES * (LANES + BROADCAST);
    static constexpr uint32_t BYTES = (INDEX + LANES) * sizeof(float);

public:
    __aicore__ inline void Init(AscendC::TPipe* pipe)
    {
        pipe->InitBuffer(buffer, BYTES);
        values = buffer.Get<float>();
        index = buffer.Get<uint32_t>()[INDEX];
        auto signedIndex = buffer.Get<int32_t>()[INDEX];
        AscendC::CreateVecIndex(signedIndex, int32_t(0), LANES);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Muls(signedIndex, signedIndex, int32_t(sizeof(float)), LANES);
        AscendC::PipeBarrier<PIPE_V>();
    }
    __aicore__ inline void Prepare(
        AscendC::LocalTensor<float> x, AscendC::LocalTensor<float> temp0, AscendC::LocalTensor<float> temp1,
        const ChpmvTilingData& t)
    {
        const uint32_t active = (t.n + 7) / 8 * 8;
        const auto repeats = static_cast<uint16_t>((t.n + 31) / 32);
        uint64_t selected = 0;
        auto real = values;
        auto imag = values[LANES];
        auto scaledReal = values[2 * LANES];
        auto scaledImag = values[3 * LANES];
        AscendC::GatherMask(real, x, 1, false, 0, {1, repeats, 8, 0}, selected);
        AscendC::GatherMask(imag, x, 2, false, 0, {1, repeats, 8, 0}, selected);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Muls(temp0, real, t.alphaReal, active);
        AscendC::Muls(temp1, imag, t.alphaImag, active);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Sub(scaledReal, temp0, temp1, active);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Muls(temp0, real, t.alphaImag, active);
        AscendC::Muls(temp1, imag, t.alphaReal, active);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Add(scaledImag, temp0, temp1, active);
        AscendC::PipeBarrier<PIPE_V>();
        for (uint32_t plane = 0; plane < PLANES; ++plane)
            AscendC::Brcb(values[PLANES * LANES + plane * BROADCAST], values[plane * LANES], active / 8, {1, 8});
        AscendC::PipeBarrier<PIPE_V>();
    }
    __aicore__ inline AscendC::LocalTensor<float> Get(uint32_t base, bool mirror, bool imag)
    {
        const uint32_t plane = (mirror ? 0 : 2) + (imag ? 1 : 0);
        return values[PLANES * LANES + plane * BROADCAST + base * 8];
    }
    __aicore__ inline void Diagonal(
        AscendC::LocalTensor<float> real, AscendC::LocalTensor<float> imag, uint32_t base, uint32_t rows)
    {
        AscendC::Gather(real, values[2 * LANES], index, base * sizeof(float), rows);
        AscendC::Gather(imag, values[3 * LANES], index, base * sizeof(float), rows);
        AscendC::PipeBarrier<PIPE_V>();
    }

private:
    static_assert(LANES == 64 && PLANES * (LANES + BROADCAST) == INDEX);
    static_assert(BYTES == CHPMV_PREPARED_X_BYTES);
    AscendC::TBuf<AscendC::TPosition::VECCALC> buffer;
    AscendC::LocalTensor<float> values;
    AscendC::LocalTensor<uint32_t> index;
};

template <bool Enabled>
struct ChpmvPreparedStorage {};

template <>
struct ChpmvPreparedStorage<true> {
    ChpmvPreparedX prepared;
};
