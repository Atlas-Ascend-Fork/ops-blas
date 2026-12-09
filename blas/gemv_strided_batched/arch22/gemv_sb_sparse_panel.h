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

#include <type_traits>
#include "gemv_sb_device.h"
#include "gemv_strided_batched_tiling_data.h"

namespace gemv_sb {
template <class I, class O, bool alignedGather = false>
class GemvSbSparsePanel {
    using InputBits = std::conditional_t<sizeof(I) == 2, half, float>;
    using OutputBits = std::conditional_t<sizeof(O) == 2, half, float>;
    static_assert(!alignedGather || (std::is_same_v<I, float> && std::is_same_v<O, float>));

public:
    __aicore__ inline GemvSbSparsePanel(const GemvStridedBatchedTilingData& tiling, AscendC::TPipe& pipeline)
        : layout(tiling), pipe(pipeline)
    {}

    __aicore__ inline void Run(GM_ADDR a, GM_ADDR x, GM_ADDR y)
    {
        InitLayout(a, x, y);
        if (first == end) {
            return;
        }
        BindBuffers();
        PrepareOutputMap();
        PrepareInputs();
        AllocateEvents();
        // MTE2 prefetches the next panel while V reduces the previous one.
        for (uint64_t turn = first; turn < end + 1; ++turn) {
            if (turn < end) {
                Preload(turn);
            }
            if (turn > first) {
                ReduceAndWrite(turn - 1);
            }
        }
        AscendC::PipeBarrier<PIPE_ALL>();
        for (uint32_t i = 0; i < 2; ++i) {
            pipe.ReleaseEventID<AscendC::HardEvent::MTE2_V>(ready[i]);
            pipe.ReleaseEventID<AscendC::HardEvent::V_MTE3>(emit[i]);
            pipe.ReleaseEventID<AscendC::HardEvent::MTE3_MTE2>(slotFree[i]);
        }
    }

private:
    __aicore__ inline void InitLayout(GM_ADDR a, GM_ADDR x, GM_ADDR y)
    {
        rows = layout.m;
        columns = layout.n;
        inputStep = layout.incx < 0 ? -int64_t(layout.incx) : layout.incx;
        outputStep = layout.incy;
        inputSpan = 1 + (rows - 1) * inputStep;
        alignedRows = (rows + ALIGN_ELEMENTS - 1) / ALIGN_ELEMENTS * ALIGN_ELEMENTS;
        rowPitch = rows <= 128 ? 128 : 512;
        gatherInput = inputSpan * sizeof(I) > 16384;
        scatterOutput = outputStep >= 32 && layout.beta == 0;
        matrix.SetGlobalBuffer(reinterpret_cast<__gm__ I*>(a));
        input.SetGlobalBuffer(reinterpret_cast<__gm__ I*>(x));
        output.SetGlobalBuffer(reinterpret_cast<__gm__ O*>(y));
        panelsPerBatch = (columns + 15) / 16;
        const uint64_t jobs = uint64_t(panelsPerBatch) * layout.batchCount;
        const uint32_t cores = AscendC::GetBlockNum();
        if (cores == 0 || panelsPerBatch == 0) {
            first = 0;
            end = 0;
            return;
        }
        const uint64_t block = AscendC::GetBlockIdx();
        const uint64_t whole = jobs / cores;
        const uint64_t extra = jobs % cores;
        first = block * whole + block * extra / cores;
        end = (block + 1) * whole + (block + 1) * extra / cores;
    }

    __aicore__ inline void BindBuffers()
    {
        pipe.InitBuffer(localBuffer, 176 * 1024);
        bytes = localBuffer.Get<uint8_t>();
        matrixSlots = bytes.ReinterpretCast<I>();
        inputSlots = bytes[65536].ReinterpretCast<InputBits>();
        previousOutput = bytes[99328].ReinterpretCast<OutputBits>();
        converted = bytes[108544].ReinterpretCast<float>();
        coeff = bytes[142336].ReinterpretCast<float>();
        xmap = bytes[144384].ReinterpretCast<int32_t>();
        partial = bytes[146432].ReinterpretCast<float>();
        gathered = bytes[151552].ReinterpretCast<InputBits>();
        sums = bytes[154624].ReinterpretCast<float>();
        prior = bytes[154880].ReinterpretCast<float>();
        dst = bytes[155136].ReinterpretCast<O>();
        yidx = bytes[155392].ReinterpretCast<int32_t>();
        map = bytes[155648].ReinterpretCast<int32_t>();
        key = bytes[160000];
        wide = bytes[161792].ReinterpretCast<OutputBits>();
        tmp = bytes[166400].ReinterpretCast<int32_t>();
    }

    __aicore__ inline void PrepareOutputMap()
    {
        const int32_t step = (gatherInput ? 32 : inputStep * sizeof(I)) * (layout.incx < 0 ? -1 : 1);
        AscendC::ArithProgression(xmap, layout.incx < 0 ? int32_t(rows - 1) * -step : 0, step, rows);
        AscendC::ArithProgression(yidx, 0, int32_t(outputStep * sizeof(O)), 16);
        const uint32_t plane = (1 + 15 * outputStep + 127) / 128 * 128;
        auto coord = converted.template ReinterpretCast<int32_t>();
        if (!scatterOutput) {
            AscendC::CreateVecIndex(coord, 0, plane);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(partial, coord, AscendC::RoundMode::CAST_NONE, plane);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Adds(partial, partial, 0.125f, plane);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Muls(partial, partial, 1.0f / outputStep, plane);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(map, partial, AscendC::RoundMode::CAST_FLOOR, plane);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Muls(tmp, map, int32_t(outputStep), plane);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Sub(tmp, coord, tmp, plane);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(partial, tmp, AscendC::RoundMode::CAST_NONE, plane);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::CompareScalar(key, partial, 0.0f, AscendC::CMPMODE::EQ, plane);
            AscendC::Muls(map, map, int32_t(sizeof(O)), plane);
        }
    }

    __aicore__ inline void PrepareInputs()
    {
        if constexpr (alignedGather) {
            matrixIndex = bytes[32768].template ReinterpretCast<int32_t>();
            auto sequence = bytes[40960].template ReinterpretCast<int32_t>();
            AscendC::ArithProgression(sequence, 0, 1, 16 * 128);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::ShiftRight(matrixIndex, sequence, 7, 16 * 128);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Muls(matrixIndex, matrixIndex, int32_t(-63), 16 * 128);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add(matrixIndex, matrixIndex, sequence, 16 * 128);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Muls(matrixIndex, matrixIndex, int32_t(4), 16 * 128);
            AscendC::Duplicate(matrixSlots.template ReinterpretCast<float>(), 0.0f, 4096);
        }
        AscendC::Duplicate(coeff, 0.0f, 512);
        if constexpr (!alignedGather) {
            if (alignedRows < rowPitch)
                AscendC::Duplicate(
                    matrixSlots.template ReinterpretCast<uint16_t>(), uint16_t(0), 2 * 8192 * sizeof(I) / 2);
        }
        AscendC::PipeBarrier<PIPE_V>();
        gemv_sb::WaitPipe<AscendC::HardEvent::V_MTE2>(pipe);
    }

    __aicore__ inline void AllocateEvents()
    {
        for (uint32_t slot = 0; slot < 2; ++slot) {
            ready[slot] = static_cast<event_t>(pipe.AllocEventID<AscendC::HardEvent::MTE2_V>());
        }
        for (uint32_t slot = 0; slot < 2; ++slot) {
            emit[slot] = static_cast<event_t>(pipe.AllocEventID<AscendC::HardEvent::V_MTE3>());
        }
        for (uint32_t slot = 0; slot < 2; ++slot) {
            slotFree[slot] = static_cast<event_t>(pipe.AllocEventID<AscendC::HardEvent::MTE3_MTE2>());
        }
    }

    __aicore__ inline void LoadPadded(
        uint32_t slot, uint64_t batch, uint32_t firstColumn, uint32_t columnCount, bool newBatch)
    {
        AscendC::DataCopyExtParams ac{
            uint16_t(rows == rowPitch ? 1 : columnCount),
            uint32_t((rows == rowPitch ? columnCount : 1) * rows * sizeof(I)), 0,
            uint32_t((rowPitch - alignedRows) / ALIGN_ELEMENTS), 0};
        AscendC::DataCopyPadExtParams<I> ap{true, 0, uint8_t(alignedRows - rows), I(0)};
        AscendC::DataCopyPad(
            matrixSlots[slot * 8192], matrix[batch * layout.strideA + uint64_t(firstColumn) * rows], ac, ap);
        AscendC::DataCopyExtParams xc{
            uint16_t(gatherInput ? rows : 1), uint32_t((gatherInput ? 1 : inputSpan) * sizeof(I)),
            uint32_t(gatherInput ? (inputStep - 1) * sizeof(I) : 0), 0, 0};
        AscendC::DataCopyPadExtParams<I> xp{false, 0, 0, I(0)};
        if (newBatch)
            AscendC::DataCopyPad(
                inputSlots[slot * 16384 / sizeof(I)].template ReinterpretCast<I>(), input[batch * layout.stridex], xc,
                xp);
    }

    __aicore__ inline void LoadAligned(uint32_t slot, uint64_t batch, uint32_t firstColumn, uint32_t columnCount)
    {
        AscendC::DataCopyPad(
            matrixSlots[slot * 2048], matrix[batch * layout.strideA + uint64_t(firstColumn) * rows],
            AscendC::DataCopyExtParams{1, uint32_t(columnCount * rows * sizeof(I)), 0, 0, 0},
            AscendC::DataCopyPadExtParams<I>{false, 0, 0, I(0)});
        const uint64_t begin = uint64_t(batch) * layout.stridex;
        const uint64_t limit = uint64_t(layout.batchCount - 1) * layout.stridex + inputSpan;
        const uint64_t low = begin / 8 * 8;
        const uint64_t last = low + uint64_t(rows - 1) * inputStep;
        const unsigned bulk = last + 8 <= limit ? rows : rows - 1;
        auto target = inputSlots[slot * 16384 / sizeof(I)].template ReinterpretCast<I>();
        AscendC::DataCopy(
            target, input[low], AscendC::DataCopyParams{uint16_t(bulk), 1, uint16_t(inputStep / 8 - 1), 0});
        if (bulk < rows)
            AscendC::DataCopyPad(
                target[bulk * 8], input[last],
                AscendC::DataCopyExtParams{1, uint32_t((limit - last) * sizeof(I)), 0, 0, 0},
                AscendC::DataCopyPadExtParams<I>{false, 0, 0, I(0)});
    }

    __aicore__ inline void Preload(uint64_t turn)
    {
        const uint32_t slot = (turn - first) & 1;
        const uint64_t batch = turn / panelsPerBatch;
        const uint32_t firstColumn = (turn % panelsPerBatch) * 16;
        const uint32_t columnCount = columns - firstColumn < 16 ? columns - firstColumn : 16;
        if (turn >= first + 2)
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(slotFree[slot]);
        if constexpr (alignedGather) {
            LoadAligned(slot, batch, firstColumn, columnCount);
        } else {
            LoadPadded(slot, batch, firstColumn, columnCount, turn == first || (turn - 1) / panelsPerBatch != batch);
        }
        AscendC::DataCopyExtParams yc{1, uint32_t((1 + (columnCount - 1) * outputStep) * sizeof(O)), 0, 0, 0};
        AscendC::DataCopyPadExtParams<O> yp{false, 0, 0, O(0)};
        if (!scatterOutput)
            AscendC::DataCopyPad(
                previousOutput[slot * 1024].template ReinterpretCast<O>(),
                output[batch * layout.stridey + uint64_t(firstColumn) * outputStep], yc, yp);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(ready[slot]);
    }

    __aicore__ inline AscendC::LocalTensor<float> LoadOperands(
        uint32_t slot, uint64_t batch, uint32_t columnCount, bool newBatch)
    {
        auto inputSlot = inputSlots[slot * 16384 / sizeof(I)];
        constexpr uint32_t slotElements = alignedGather ? 2048 : 8192;
        auto matrixSlot = matrixSlots[slot * slotElements];
        auto products = matrixSlot.template ReinterpretCast<float>();
        if constexpr (alignedGather) {
            products = converted;
            AscendC::Gather(
                converted, matrixSlot.template ReinterpretCast<float>(),
                matrixIndex.template ReinterpretCast<uint32_t>(), 0, columnCount * 128);
        }
        if constexpr (sizeof(I) == 2) {
            if (newBatch) {
                AscendC::Gather(gathered, inputSlot, xmap.template ReinterpretCast<uint32_t>(), 0, rows);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Cast(coeff, gathered.template ReinterpretCast<I>(), AscendC::RoundMode::CAST_NONE, rows);
            }
            AscendC::Cast(converted, matrixSlot, AscendC::RoundMode::CAST_NONE, columnCount * rowPitch);
            products = converted;
        } else if (newBatch) {
            const uint32_t byteOffset = alignedGather ? uint32_t((batch * layout.stridex) % 8) * sizeof(I) : 0;
            AscendC::Gather(
                coeff, inputSlot.template ReinterpretCast<float>(), xmap.template ReinterpretCast<uint32_t>(),
                byteOffset, rows);
        }
        AscendC::PipeBarrier<PIPE_V>();
        return products;
    }

    __aicore__ inline void ReduceColumns(AscendC::LocalTensor<float> products, uint32_t columnCount)
    {
        const AscendC::BinaryRepeatParams rep{1, 1, 1, uint8_t(rowPitch / 8), uint8_t(rowPitch / 8), 0};
        for (uint32_t j = 0; j < rowPitch; j += 64)
            AscendC::Mul(products[j], products[j], coeff[j], 64, columnCount, rep);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::BlockReduceSum(partial, products, columnCount * (rowPitch / 64), 64, 1, 1, 8);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::WholeReduceSum(sums, partial, rowPitch / 8, columnCount, 1, 1, rowPitch / 64);
        AscendC::PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void FormatOutput(AscendC::LocalTensor<OutputBits> keep, uint32_t columnCount)
    {
        if (layout.beta != 0) {
            auto tmpy = dst.template ReinterpretCast<OutputBits>();
            AscendC::Gather(tmpy, keep, yidx.template ReinterpretCast<uint32_t>(), 0, columnCount);
            AscendC::PipeBarrier<PIPE_V>();
            auto prev = tmpy.template ReinterpretCast<float>();
            if constexpr (sizeof(O) == 2) {
                AscendC::Cast(prior, tmpy.template ReinterpretCast<O>(), AscendC::RoundMode::CAST_NONE, columnCount);
                AscendC::PipeBarrier<PIPE_V>();
                prev = prior;
            }
            AscendC::Add(sums, sums, prev, columnCount);
            AscendC::PipeBarrier<PIPE_V>();
        }
        auto small = sums.template ReinterpretCast<OutputBits>();
        if constexpr (sizeof(O) == 2) {
            AscendC::Cast(dst, sums, AscendC::RoundMode::CAST_RINT, columnCount);
            AscendC::PipeBarrier<PIPE_V>();
            small = dst.template ReinterpretCast<OutputBits>();
        }
        const uint32_t length = 1 + (columnCount - 1) * outputStep;
        const uint32_t rounded = (length + 127) / 128 * 128;
        if (scatterOutput) {
            AscendC::Brcb(keep, small, (columnCount + 7) / 8, AscendC::BrcbRepeatParams{1, 8});
        } else {
            AscendC::Gather(wide, small, map.template ReinterpretCast<uint32_t>(), 0, length);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Select(keep, key, wide, keep, AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, rounded);
        }
    }

    __aicore__ inline void ReduceAndWrite(uint64_t job)
    {
        const uint64_t batch = job / panelsPerBatch;
        const uint32_t firstColumn = (job % panelsPerBatch) * 16;
        const uint32_t columnCount = columns - firstColumn < 16 ? columns - firstColumn : 16;
        const uint32_t slot = (job - first) & 1;
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(ready[slot]);
        auto products = LoadOperands(slot, batch, columnCount, job == first || (job - 1) / panelsPerBatch != batch);
        ReduceColumns(products, columnCount);
        auto keep = previousOutput[slot * 1024];
        FormatOutput(keep, columnCount);
        const uint32_t length = 1 + (columnCount - 1) * outputStep;
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(emit[slot]);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(emit[slot]);
        AscendC::DataCopyExtParams oc{
            uint16_t(scatterOutput ? columnCount : 1), uint32_t((scatterOutput ? 1 : length) * sizeof(O)), 0,
            uint32_t((scatterOutput ? outputStep - 1 : 0) * sizeof(O)), 0};
        AscendC::DataCopyPad(
            output[batch * layout.stridey + uint64_t(firstColumn) * outputStep], keep.template ReinterpretCast<O>(),
            oc);
        if (job + 2 < end)
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(slotFree[slot]);
    }

    const GemvStridedBatchedTilingData& layout;
    AscendC::TPipe& pipe;
    static constexpr uint32_t ALIGN_ELEMENTS = 32 / sizeof(I);
    uint32_t rows, columns, inputStep, outputStep, inputSpan, alignedRows, rowPitch, panelsPerBatch;
    uint64_t first, end;
    bool gatherInput, scatterOutput;
    AscendC::GlobalTensor<I> matrix, input;
    AscendC::GlobalTensor<O> output;
    AscendC::TBuf<AscendC::TPosition::VECCALC> localBuffer;
    AscendC::LocalTensor<uint8_t> bytes, key;
    AscendC::LocalTensor<I> matrixSlots;
    AscendC::LocalTensor<InputBits> inputSlots, gathered;
    AscendC::LocalTensor<OutputBits> previousOutput, wide;
    AscendC::LocalTensor<O> dst;
    AscendC::LocalTensor<float> converted, coeff, partial, sums, prior;
    AscendC::LocalTensor<int32_t> xmap, yidx, map, tmp, matrixIndex;
    event_t ready[2], emit[2], slotFree[2];
};

template <class I, class O, bool alignedGather = false>
__aicore__ inline void SparsePanel(GM_ADDR a, GM_ADDR x, GM_ADDR y, const GemvStridedBatchedTilingData& layout)
{
    AscendC::TPipe pipe;
    GemvSbSparsePanel<I, O, alignedGather> panel(layout, pipe);
    panel.Run(a, x, y);
}
} // namespace gemv_sb
