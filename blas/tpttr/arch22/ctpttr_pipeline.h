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

#include <cstdint>
#include "kernel_operator.h"
#include "ctpttr_tiling_data.h"

namespace ctpttr_pipeline {
using namespace AscendC;

constexpr uint32_t WORD_BYTES = sizeof(uint32_t);
constexpr uint32_t WORDS_PER_ELEMENT = ctpttr_tiling::COMPLEX_BYTES / WORD_BYTES;
constexpr uint32_t ALIGN_WORDS = ctpttr_tiling::LOCAL_TRANSFER_WORDS;
constexpr uint32_t BANKS = ctpttr_tiling::PING_PONG_BANKS;
constexpr uint32_t WORD_TO_BYTE_SHIFT = 2U;
static_assert((1U << WORD_TO_BYTE_SHIFT) == WORD_BYTES);

__aicore__ inline uint32_t AlignDown(uint32_t words) { return words / ALIGN_WORDS * ALIGN_WORDS; }

__aicore__ inline uint32_t AlignUp(uint32_t words) { return (words + ALIGN_WORDS - 1U) / ALIGN_WORDS * ALIGN_WORDS; }

template <bool Upper>
__aicore__ inline uint64_t PackedStart(uint32_t col, uint32_t n)
{
    const uint64_t c = col;
    return Upper ? c * (c + 1U) : c * (2ULL * n - c + 1U);
}

template <bool Upper>
__aicore__ inline uint32_t ColumnWords(uint32_t col, uint32_t n)
{
    return (Upper ? col + 1U : n - col) * WORDS_PER_ELEMENT;
}

template <bool Upper>
__aicore__ inline uint64_t OutputStart(uint32_t col, uint32_t lda)
{
    return uint64_t(col) * (uint64_t(lda) + (Upper ? 0U : 1U)) * WORDS_PER_ELEMENT;
}

__aicore__ inline DataCopyExtParams CopyParams(uint32_t words) { return {1U, words * WORD_BYTES, 0U, 0U, 0U}; }

struct Panel {
    uint32_t first;
    uint32_t end;
};

template <bool Upper>
class CtpttrPipeline {
public:
    __aicore__ inline CtpttrPipeline(TPipe& pipe, GM_ADDR source, GM_ADDR destination, const CtpttrTilingData& t)
        : pipe_(pipe), t_(t)
    {
        auto* packed = reinterpret_cast<__gm__ uint32_t*>(source);
        input_.SetGlobalBuffer(packed);
        streamedInput_.SetGlobalBuffer(packed);
        streamedInput_.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
        auto* full = reinterpret_cast<__gm__ uint32_t*>(destination);
        output_.SetGlobalBuffer(full);
        streamedOutput_.SetGlobalBuffer(full);
        streamedOutput_.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    }

    __aicore__ inline void Process()
    {
        const uint32_t offsetWords = AlignDown(t_.pipelineWords / ctpttr_tiling::PANEL_CAPACITY_SHARES);
        const uint32_t panelWords = AlignDown((t_.pipelineWords - offsetWords) / ctpttr_tiling::PANEL_BUFFER_REGIONS);
        const uint32_t maxPanelRows = offsetWords / WORDS_PER_ELEMENT;
        const uint32_t shortRows = t_.n < maxPanelRows ? t_.n : maxPanelRows;
        ProcessPanels(panelWords, shortRows);
        if (shortRows < t_.n) {
            // All panel stores are drained. Reuse the same UB for long columns
            // so a column need only be split if it exceeds the entire UB.
            pipe_.Reset();
            ProcessLongColumns(shortRows);
        }
    }

private:
    __aicore__ inline bool InCacheWindow(uint32_t col, uint32_t excluded) const
    {
        return (Upper ? col : t_.n - 1U - col) >= excluded;
    }

    __aicore__ inline GlobalTensor<uint32_t>& Input(uint32_t col)
    {
        return InCacheWindow(col, t_.inputCacheBoundary) ? input_ : streamedInput_;
    }

    __aicore__ inline GlobalTensor<uint32_t>& Output(uint32_t col)
    {
        return InCacheWindow(col, t_.cacheBoundary) ? output_ : streamedOutput_;
    }

    __aicore__ inline void Read(Panel panel, LocalTensor<uint32_t> raw, event_t slot)
    {
        const uint64_t start = PackedStart<Upper>(panel.first, t_.n);
        const uint32_t words = PackedStart<Upper>(panel.end, t_.n) - start;
        const DataCopyPadExtParams<uint32_t> padding{false, 0U, 0U, 0U};
        WaitFlag<HardEvent::V_MTE2>(slot);
        DataCopyPad(raw, Input(panel.first)[start], CopyParams(words), padding);
        SetFlag<HardEvent::MTE2_V>(slot);
    }

    __aicore__ inline void Rearrange(
        Panel panel, LocalTensor<uint32_t> raw, LocalTensor<uint32_t> aligned, LocalTensor<uint32_t> offsets,
        event_t slot)
    {
        WaitFlag<HardEvent::MTE2_V>(slot);
        WaitFlag<HardEvent::MTE3_V>(slot);
        uint32_t packed = 0U;
        uint32_t out = 0U;
        for (uint32_t col = panel.first; col < panel.end; ++col) {
            const uint32_t words = ColumnWords<Upper>(col, t_.n);
            Gather(aligned[out], raw, offsets, packed * WORD_BYTES, words);
            packed += words;
            out += AlignUp(words);
        }
        SetFlag<HardEvent::V_MTE2>(slot);
        SetFlag<HardEvent::V_MTE3>(slot);
    }

    __aicore__ inline void Store(Panel panel, LocalTensor<uint32_t> aligned, event_t slot)
    {
        WaitFlag<HardEvent::V_MTE3>(slot);
        uint32_t from = 0U;
        for (uint32_t col = panel.first; col < panel.end; ++col) {
            const uint32_t words = ColumnWords<Upper>(col, t_.n);
            DataCopyPad(Output(col)[OutputStart<Upper>(col, t_.lda)], aligned[from], CopyParams(words));
            from += AlignUp(words);
        }
        SetFlag<HardEvent::MTE3_V>(slot);
    }

    __aicore__ inline LocalTensor<uint32_t> PreparePanels(LocalTensor<int32_t> index, uint32_t indexCount)
    {
        CreateVecIndex(index, int32_t(0), indexCount);
        PipeBarrier<PIPE_V>();
        ShiftLeft(index, index, int32_t(WORD_TO_BYTE_SHIFT), indexCount);
        PipeBarrier<PIPE_V>();
        auto offsets = index.ReinterpretCast<uint32_t>();
        for (uint32_t i = 0; i < BANKS; ++i) {
            SetFlag<HardEvent::V_MTE2>(static_cast<event_t>(i));
            SetFlag<HardEvent::MTE3_V>(static_cast<event_t>(i));
        }
        return offsets;
    }

    __aicore__ inline void ProcessPanels(uint32_t capacity, uint32_t rows)
    {
        TBuf<TPosition::VECIN> rawBuffer;
        TBuf<TPosition::VECOUT> alignedBuffer;
        TBuf<TPosition::VECCALC> offsetBuffer;
        pipe_.InitBuffer(rawBuffer, BANKS * capacity * WORD_BYTES);
        pipe_.InitBuffer(alignedBuffer, BANKS * capacity * WORD_BYTES);
        const uint32_t indexCount = AlignUp(rows * WORDS_PER_ELEMENT);
        pipe_.InitBuffer(offsetBuffer, indexCount * WORD_BYTES);
        auto raw = rawBuffer.Get<uint32_t>();
        auto aligned = alignedBuffer.Get<uint32_t>();
        auto offsets = PreparePanels(offsetBuffer.Get<int32_t>(), indexCount);

        Panel previous{};
        uint32_t bank = 0U;
        const uint32_t inputSplit = Upper ? t_.inputCacheBoundary : t_.n - t_.inputCacheBoundary;
        // Columns in a band differ by at most a factor of two in length.
        // Stride over panels, rather than assigning a core only long or only short columns.
        for (uint32_t limit = rows; limit != 0U; limit /= 2U) {
            const uint32_t begin = Upper ? limit / 2U : t_.n - limit;
            const uint32_t end = Upper ? limit : t_.n - limit / 2U;
            const uint32_t width = capacity / AlignUp(limit * WORDS_PER_ELEMENT);
            const uint64_t stride = uint64_t(GetBlockNum()) * width;
            for (uint64_t first = begin + uint64_t(GetBlockIdx()) * width; first < end; first += stride) {
                const uint64_t next = first + width;
                const uint32_t panelEnd = next < end ? static_cast<uint32_t>(next) : end;
                // Split only the panel that crosses the input policy boundary.
                // Each resulting read remains a contiguous run of full columns.
                for (uint32_t cursor = static_cast<uint32_t>(first); cursor < panelEnd;) {
                    const uint32_t last = cursor < inputSplit && inputSplit < panelEnd ? inputSplit : panelEnd;
                    const Panel current{cursor, last};
                    Read(current, raw[bank * capacity], static_cast<event_t>(bank));
                    bank = (bank + 1U) % BANKS;
                    if (previous.first != previous.end) {
                        const auto slot = static_cast<event_t>(bank);
                        Rearrange(previous, raw[bank * capacity], aligned[bank * capacity], offsets, slot);
                        Store(previous, aligned[bank * capacity], slot);
                    }
                    previous = current;
                    cursor = last;
                }
            }
        }
        if (previous.first != previous.end) {
            bank = (bank + 1U) % BANKS;
            Rearrange(previous, raw[bank * capacity], aligned[bank * capacity], offsets, static_cast<event_t>(bank));
            Store(previous, aligned[bank * capacity], static_cast<event_t>(bank));
        }
        for (uint32_t i = 0; i < BANKS; ++i) {
            WaitFlag<HardEvent::V_MTE2>(static_cast<event_t>(i));
            WaitFlag<HardEvent::MTE3_V>(static_cast<event_t>(i));
        }
    }

    __aicore__ inline void ProcessLongColumns(uint32_t shortRows)
    {
        const uint32_t pingPongWords = AlignDown(t_.pipelineWords / BANKS);
        const bool useBoth = uint64_t(t_.n) * WORDS_PER_ELEMENT <= pingPongWords;
        const uint32_t banks = useBoth ? BANKS : 1U;
        const uint32_t capacity = useBoth ? pingPongWords : t_.pipelineWords;
        TBuf<TPosition::VECIN> storage;
        pipe_.InitBuffer(storage, banks * capacity * WORD_BYTES);
        auto ub = storage.Get<uint32_t>();

        for (uint32_t i = 0; i < banks; ++i) {
            SetFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(i));
        }
        const uint32_t first = Upper ? shortRows : 0U;
        const uint32_t end = Upper ? t_.n : t_.n - shortRows;
        uint32_t bank = 0U;
        const DataCopyPadExtParams<uint32_t> padding{false, 0U, 0U, 0U};
        for (uint64_t col = uint64_t(first) + GetBlockIdx(); col < end; col += GetBlockNum()) {
            const uint32_t words = ColumnWords<Upper>(col, t_.n);
            const uint64_t src = PackedStart<Upper>(col, t_.n);
            const uint64_t dst = OutputStart<Upper>(col, t_.lda);
            for (uint32_t done = 0U; done < words;) {
                const uint32_t count = words - done < capacity ? words - done : capacity;
                const auto slot = static_cast<event_t>(bank);
                const auto stage = ub[bank * capacity];
                const auto params = CopyParams(count);
                WaitFlag<HardEvent::MTE3_MTE2>(slot);
                DataCopyPad(stage, Input(col)[src + done], params, padding);
                SetFlag<HardEvent::MTE2_MTE3>(slot);
                WaitFlag<HardEvent::MTE2_MTE3>(slot);
                DataCopyPad(Output(col)[dst + done], stage, params);
                SetFlag<HardEvent::MTE3_MTE2>(slot);
                bank = (bank + 1U) % banks;
                done += count;
            }
        }
        for (uint32_t i = 0; i < banks; ++i) {
            WaitFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(i));
        }
    }

    TPipe& pipe_;
    const CtpttrTilingData& t_;
    GlobalTensor<uint32_t> input_;
    GlobalTensor<uint32_t> streamedInput_;
    GlobalTensor<uint32_t> output_;
    GlobalTensor<uint32_t> streamedOutput_;
};

template <bool Upper>
__aicore__ inline void Run(TPipe& pipe, GM_ADDR source, GM_ADDR destination, const CtpttrTilingData& t)
{
    CtpttrPipeline<Upper>(pipe, source, destination, t).Process();
}
} // namespace ctpttr_pipeline
