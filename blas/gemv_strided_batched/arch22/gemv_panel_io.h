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

#include "gemv_sb_device.h"
#include "gemv_strided_batched_tiling_data.h"
#include <type_traits>

namespace gemv_sb::device {

template <class Kernel>
class GemvPanelIo {
protected:
// Private transfers shared by the generic, long transpose and direct vector kernels.
// Each caller owns its pipe, DMA staging and gather-index buffers.
    template <typename T>
    __aicore__ inline void GatherInputLanes(
        LocalTensor<T> dst, LocalTensor<T> staging, LocalTensor<int32_t> idx, uint32_t len)
    {
        auto& kernel = static_cast<Kernel&>(*this);
        PipeBarrier<PIPE_V>();
        gemv_sb::WaitPipe<HardEvent::MTE2_V>(*kernel.pipe_);
        using Lane = std::conditional_t<sizeof(T) == 2, half, float>;
        Gather(
            dst.template ReinterpretCast<Lane>(), staging.template ReinterpretCast<Lane>(),
            idx.template ReinterpretCast<uint32_t>(), 0, len);
        PipeBarrier<PIPE_V>();
        gemv_sb::WaitPipe<HardEvent::V_MTE2>(*kernel.pipe_);
    }

    template <typename T>
    __aicore__ inline void LoadInputWindow(
        GlobalTensor<T>& gm, int64_t p0, int64_t inc, uint32_t stride, uint32_t count, LocalTensor<T>& ubDst,
        bool wideWindow)
    {
        auto& kernel = static_cast<Kernel&>(*this);
        DataCopyPadExtParams<T> noPad{false, 0U, 0U, static_cast<T>(0.0F)};
        constexpr uint32_t align = 32 / sizeof(T);
        auto win = kernel.bufWin_.template Get<T>();
        auto idx = kernel.bufRedWork_.template Get<int32_t>();
        if (stride == 0)
            return;
        uint32_t cap = (GEMV_SB_ARCH22_WIN_MAX / stride) / align * align;
        if (!wideWindow && cap > GEMV_SB_ARCH22_TILE)
            cap = GEMV_SB_ARCH22_TILE;
        for (uint32_t i = 0; i < count; i += cap) {
            const uint32_t len = count - i < cap ? count - i : cap;
            const int64_t first = p0 + static_cast<int64_t>(i + (inc > 0 ? 0 : len - 1)) * inc;
            const uint32_t bytes = (1 + (len - 1) * stride) * sizeof(T);
            DataCopyExtParams copy{1, bytes, 0, 0, 0};
            DataCopyPad(win, gm[first], copy, noPad);
            ArithProgression(
                idx, static_cast<int32_t>(inc > 0 ? 0 : (len - 1) * stride * sizeof(T)),
                static_cast<int32_t>(inc * static_cast<int64_t>(sizeof(T))), static_cast<int32_t>(len));
            GatherInputLanes(ubDst[i], win, idx, len);
        }
    }

    template <bool ScalarGather, typename T>
    __aicore__ inline void LoadInputBlocks(
        GlobalTensor<T>& gm, int64_t p0, int64_t inc, uint32_t stride, uint32_t count, LocalTensor<T>& ubDst)
    {
        auto& kernel = static_cast<Kernel&>(*this);
        DataCopyPadExtParams<T> noPad{false, 0U, 0U, static_cast<T>(0.0F)};
        constexpr uint32_t lanes = 32 / sizeof(T);
        constexpr uint32_t cap = GEMV_SB_ARCH22_WIN_MAX / lanes;
        auto staging = kernel.bufWin_.template Get<T>();
        for (uint32_t i = 0; i < count; i += cap) {
            const uint32_t len = count - i < cap ? count - i : cap;
            const auto lo = inc > 0 ? p0 + i * inc : p0 + (i + len - 1) * inc;
            const uint64_t gap = (uint64_t(stride) - 1) * sizeof(T);
            if (gap <= 0xffffffffULL) {
                DataCopyExtParams copy{static_cast<uint16_t>(len), sizeof(T), uint32_t(gap), 0U, 0U};
                DataCopyPad(staging, gm[lo], copy, noPad);
            } else {
                DataCopyExtParams copy{1U, sizeof(T), 0U, 0U, 0U};
                for (uint32_t j = 0; j < len; ++j)
                    DataCopyPad(staging[j * lanes], gm[lo + uint64_t(j) * stride], copy, noPad);
            }
            if constexpr (ScalarGather) {
                gemv_sb::WaitPipe<HardEvent::MTE2_S>(*kernel.pipe_);
                for (uint32_t j = 0; j < len; ++j) {
                    ubDst.SetValue(i + j, staging.GetValue((inc > 0 ? j : len - 1 - j) * lanes));
                }
                gemv_sb::WaitPipe<HardEvent::S_MTE2>(*kernel.pipe_);
            } else {
                auto idx = kernel.bufRedWork_.template Get<int32_t>();
                ArithProgression(idx, inc > 0 ? 0 : int32_t((len - 1) * 32), inc > 0 ? 32 : -32, len);
                GatherInputLanes(ubDst[i], staging, idx, len);
            }
        }
    }

    template <bool Direct, typename T>
    __aicore__ inline void LoadInputVector(
        GlobalTensor<T>& gm, int64_t startOff, int64_t inc, uint32_t vecStart, uint32_t count, LocalTensor<T>& ubDst,
        bool wideWindow)
    {
        auto& kernel = static_cast<Kernel&>(*this);
        DataCopyPadExtParams<T> noPad{false, 0U, 0U, static_cast<T>(0.0F)};
        if (inc == 1) {
            DataCopyExtParams cp{1U, static_cast<uint32_t>(count * sizeof(T)), 0U, 0U, 0U};
            DataCopyPad(ubDst, gm[static_cast<uint64_t>(startOff + vecStart)], cp, noPad);
            gemv_sb::WaitPipe<HardEvent::MTE2_V>(*kernel.pipe_);
            return;
        }
        const int64_t p0 = startOff + static_cast<int64_t>(vecStart) * inc;
        const uint32_t stride = static_cast<uint32_t>(inc > 0 ? inc : -inc);
        constexpr uint32_t align = 32 / sizeof(T);
        const auto windowLimit = GEMV_SB_ARCH22_WIN_MAX / (2 * align);
        const bool useWindow =
            Direct ? stride <= windowLimit : stride <= 2 * align || (count < 8 && stride <= windowLimit);
        if (useWindow) {
            LoadInputWindow(gm, p0, inc, stride, count, ubDst, wideWindow);
        } else {
            LoadInputBlocks<Direct>(gm, p0, inc, stride, count, ubDst);
        }
        gemv_sb::WaitPipe<HardEvent::S_V>(*kernel.pipe_);
    }

    template <typename I>
    __aicore__ inline void CopyMatrixColumns(
        LocalTensor<I> dest, GlobalTensor<I>& a, int64_t first, uint32_t count, uint32_t rows, uint32_t pitch,
        const DataCopyPadExtParams<I>& padding)
    {
        auto& kernel = static_cast<Kernel&>(*this);
        constexpr uint32_t align = 32 / sizeof(I);
        const uint32_t rounded = (rows + align - 1) / align * align;
        const uint64_t gapBytes = static_cast<uint64_t>(kernel.tiling_.lda - rows) * sizeof(I);
        if (gapBytes > UINT32_MAX) {
            // The GM column pitch is wider than one DMA descriptor's source-gap field.
            const DataCopyExtParams column{1, uint32_t(rows * sizeof(I)), 0, 0, 0};
            for (uint32_t col = 0; col < count; ++col) {
                DataCopyPad(dest[col * pitch], a[first + int64_t(col) * kernel.tiling_.lda], column, padding);
            }
            return;
        }
        const DataCopyExtParams panel{static_cast<uint16_t>(count), uint32_t(rows * sizeof(I)),
            static_cast<uint32_t>(gapBytes), (pitch - rounded) / align, 0};
        DataCopyPad(dest, a[first], panel, padding);
    }

    template <typename I>
    __aicore__ inline void CopyPaddedMatrixPanel(
        LocalTensor<I> dest, GlobalTensor<I>& a, int64_t first, uint32_t rows, uint32_t count, uint32_t pitch)
    {
        auto& kernel = static_cast<Kernel&>(*this);
        constexpr uint32_t align = 32 / sizeof(I);
        const uint32_t rounded = (rows + align - 1) / align * align;
        DataCopyPadExtParams<I> padding{true, 0, static_cast<uint8_t>(rounded - rows), static_cast<I>(0)};
        if (kernel.tiling_.lda == rows && pitch == rows) {
            const DataCopyExtParams flat{1, uint32_t(rows * sizeof(I) * count), 0, 0, 0};
            DataCopyPad(dest, a[first], flat, padding);
            return;
        }
        CopyMatrixColumns(dest, a, first, count, rows, pitch, padding);
    }

    template <typename I>
    __aicore__ inline void CopyPanel(
        LocalTensor<I> dest, GlobalTensor<I>& a, int64_t base, uint32_t start, uint32_t count, uint32_t pitch)
    {
        auto& kernel = static_cast<Kernel&>(*this);
        CopyPaddedMatrixPanel(dest, a, base + int64_t(start) * kernel.tiling_.lda, kernel.tiling_.m, count, pitch);
    }

    template <typename T>
    __aicore__ inline void StoreOutputBlocks(
        GlobalTensor<T>& gm, int64_t startOff, int64_t inc, uint32_t vecStart, uint32_t count, LocalTensor<T>& ubSrc)
    {
        auto& kernel = static_cast<Kernel&>(*this);
        constexpr uint32_t lanes = 32 / sizeof(T);
        constexpr uint32_t cap = GEMV_SB_ARCH22_WIN_MAX / lanes;
        using Lane = std::conditional_t<sizeof(T) == 2, half, float>;
        auto staging = kernel.bufWin_.template Get<Lane>();
        auto index = kernel.bufRedWork_.template Get<int32_t>();
        const uint64_t stride = inc > 0 ? inc : -inc;
        for (uint32_t i = 0; i < count; i += cap) {
            const uint32_t len = count - i < cap ? count - i : cap;
            const int64_t first = startOff + static_cast<int64_t>(vecStart + i + (inc > 0 ? 0 : len - 1)) * inc;
            auto src = ubSrc[i].template ReinterpretCast<Lane>();
            if (inc < 0) {
                ArithProgression(
                    index, static_cast<int32_t>((len - 1) * sizeof(T)), -static_cast<int32_t>(sizeof(T)), len);
                PipeBarrier<PIPE_V>();
                auto reversed = kernel.bufXIn_.template Get<Lane>();
                Gather(reversed, src, index.template ReinterpretCast<uint32_t>(), 0, len);
                PipeBarrier<PIPE_V>();
                src = reversed;
            }
            if (stride == 1) {
                gemv_sb::WaitPipe<HardEvent::V_MTE3>(*kernel.pipe_);
                DataCopyExtParams copy{1, uint32_t(len * sizeof(T)), 0, 0, 0};
                DataCopyPad(gm[first], src.template ReinterpretCast<T>(), copy);
            } else {
                BrcbRepeatParams rep{1, 8};
                Brcb(staging, src, (len + 7) / 8, rep);
                gemv_sb::WaitPipe<HardEvent::V_MTE3>(*kernel.pipe_);
                const uint64_t gap = (stride - 1) * sizeof(T);
                if (gap <= 0xffffffffULL) {
                    DataCopyExtParams copy{static_cast<uint16_t>(len), sizeof(T), 0, static_cast<uint32_t>(gap), 0};
                    DataCopyPad(gm[first], staging.template ReinterpretCast<T>(), copy);
                } else {
                    DataCopyExtParams copy{1, sizeof(T), 0, 0, 0};
                    for (uint32_t j = 0; j < len; ++j)
                        DataCopyPad(gm[first + j * stride], staging[j * lanes].template ReinterpretCast<T>(), copy);
                }
            }
            gemv_sb::WaitPipe<HardEvent::MTE3_V>(*kernel.pipe_);
            gemv_sb::WaitPipe<HardEvent::MTE3_MTE2>(*kernel.pipe_);
        }
    }

    template <typename T>
    __aicore__ inline void BuildOutputMap(
        LocalTensor<int32_t> pos, LocalTensor<int32_t> tmp, LocalTensor<int32_t> q, LocalTensor<uint8_t> mask,
        int32_t stride, int64_t inc, uint32_t len, uint32_t padded)
    {
        auto f = tmp.template ReinterpretCast<float>();
        CreateVecIndex(pos, 0, padded);
        if ((stride & (stride - 1)) == 0) {
            const int32_t shift = stride == 2 ? 1 : stride == 4 ? 2 : stride == 8 ? 3 : 4;
            PipeBarrier<PIPE_V>();
            ShiftRight(q, pos, shift, padded);
        } else {
            PipeBarrier<PIPE_V>();
            Cast(f, pos, RoundMode::CAST_NONE, padded);
            PipeBarrier<PIPE_V>();
            Adds(f, f, 0.125f, padded);
            PipeBarrier<PIPE_V>();
            Muls(f, f, 1.0f / stride, padded);
            PipeBarrier<PIPE_V>();
            Cast(q, f, RoundMode::CAST_FLOOR, padded);
        }
        PipeBarrier<PIPE_V>();
        Muls(tmp, q, stride, padded);
        PipeBarrier<PIPE_V>();
        Sub(pos, pos, tmp, padded);
        PipeBarrier<PIPE_V>();
        Cast(f, pos, RoundMode::CAST_NONE, padded);
        PipeBarrier<PIPE_V>();
        CompareScalar(mask, f, 0.0f, AscendC::CMPMODE::EQ, padded);
        if (inc < 0) {
            Muls(q, q, int32_t(-1), padded);
            PipeBarrier<PIPE_V>();
            Adds(q, q, static_cast<int32_t>(len - 1), padded);
            PipeBarrier<PIPE_V>();
        }
        Muls(q, q, static_cast<int32_t>(sizeof(T)), padded);
        PipeBarrier<PIPE_V>();
    }

    struct OutputWindowTile {
        int64_t low;
        uint32_t length;
        uint32_t span;
        uint32_t padded;
    };

    __aicore__ inline OutputWindowTile MakeOutputWindowTile(int64_t first, int64_t inc, uint32_t off,
        uint32_t count, uint32_t perTile, uint32_t stride)
    {
        const uint32_t length = gemv_sb::Smaller(count - off, perTile);
        const uint32_t span = 1 + (length - 1) * stride;
        const int64_t low = first + static_cast<int64_t>(off + (inc > 0 ? 0 : length - 1)) * inc;
        return {low, length, span, (span + 63U) / 64U * 64U};
    }

    template <typename T, typename Lane>
    __aicore__ inline void WriteOutputWindow(
        GlobalTensor<T>& gm, int64_t low, LocalTensor<T> values, LocalTensor<Lane> old, LocalTensor<Lane> update,
        LocalTensor<int32_t> q, LocalTensor<uint8_t> mask, uint32_t span, uint32_t padded)
    {
        auto& kernel = static_cast<Kernel&>(*this);
        DataCopyExtParams cp{1, uint32_t(span * sizeof(T)), 0, 0, 0};
        DataCopyPadExtParams<T> pad{false, 0, 0, static_cast<T>(0)};
        DataCopyPad(old.template ReinterpretCast<T>(), gm[low], cp, pad);
        Gather(
            update, values.template ReinterpretCast<Lane>(), q.template ReinterpretCast<uint32_t>(), 0, span);
        gemv_sb::WaitPipe<HardEvent::MTE2_V>(*kernel.pipe_);
        PipeBarrier<PIPE_V>();
        Select(old, mask, update, old, SELMODE::VSEL_TENSOR_TENSOR_MODE, padded);
        gemv_sb::WaitPipe<HardEvent::V_MTE3>(*kernel.pipe_);
        DataCopyPad(gm[low], old.template ReinterpretCast<T>(), cp);
        gemv_sb::WaitPipe<HardEvent::MTE3_MTE2>(*kernel.pipe_);
        gemv_sb::WaitPipe<HardEvent::MTE3_V>(*kernel.pipe_);
    }

    template <typename T>
    __aicore__ inline void CastToFloat(LocalTensor<float>& dst, LocalTensor<T>& src, uint32_t count)
    {
        if (std::is_same<T, float>::value) {
            Muls(dst, src.template ReinterpretCast<float>(), 1.0F, static_cast<int32_t>(count));
        } else {
            Cast(dst, src, RoundMode::CAST_NONE, count);
        }
        PipeBarrier<PIPE_V>();
    }

    template <typename T>
    __aicore__ inline void CastFromFloat(LocalTensor<T>& dst, LocalTensor<float>& src, uint32_t count)
    {
        if (std::is_same<T, float>::value) {
            Muls(dst.template ReinterpretCast<float>(), src, 1.0F, static_cast<int32_t>(count));
        } else {
            Cast(dst, src, RoundMode::CAST_RINT, count);
        }
        PipeBarrier<PIPE_V>();
    }

    template <typename TIn, typename TOut>
    __aicore__ inline void InitYAcc(
        GlobalTensor<TOut>& yGm, int64_t startOffY, uint32_t offset, uint32_t count, LocalTensor<float>& acc)
    {
        auto& kernel = static_cast<Kernel&>(*this);
        if (kernel.tiling_.beta == 0.0F) {
            Duplicate(acc, 0.0F, static_cast<int32_t>(count));
            PipeBarrier<PIPE_V>();
            return;
        }
        LocalTensor<TOut> yIn = kernel.bufYIn_.template Get<TOut>();
        kernel.template LoadStridedVec<TOut>(yGm, startOffY, kernel.tiling_.incy, offset, count, yIn);
        CastToFloat<TOut>(acc, yIn, count);
        Muls(acc, acc, kernel.tiling_.beta, static_cast<int32_t>(count));
        PipeBarrier<PIPE_V>();
    }

    template <typename T>
    __aicore__ inline void StoreContiguousVector(
        GlobalTensor<T>& gm, int64_t offset, uint32_t count, LocalTensor<T>& ubSrc)
    {
        auto& kernel = static_cast<Kernel&>(*this);
        gemv_sb::WaitPipe<HardEvent::V_MTE3>(*kernel.pipe_);
        DataCopyExtParams cp{1U, static_cast<uint32_t>(count * sizeof(T)), 0U, 0U, 0U};
        DataCopyPad(gm[static_cast<uint64_t>(offset)], ubSrc, cp);
        gemv_sb::WaitPipe<HardEvent::MTE3_MTE2>(*kernel.pipe_);
        gemv_sb::WaitPipe<HardEvent::MTE3_V>(*kernel.pipe_);
    }

    template <typename T>
    __aicore__ inline bool TryStoreUnitStride(GlobalTensor<T>& gm, int64_t start, int64_t inc,
        uint32_t first, uint32_t count, LocalTensor<T>& values)
    {
        if (inc != 1) {
            return false;
        }
        StoreContiguousVector(gm, start + first, count, values);
        return true;
    }

    struct WindowMapCache {
        TBuf<TPosition::VECCALC>& buffer;
        uint32_t (&lengths)[2];
    };

    template <typename T>
    __aicore__ inline void StoreWindow(
        GlobalTensor<T>& gm, int64_t firstIndex, int64_t inc, uint32_t count, LocalTensor<T> values,
        WindowMapCache* cache = nullptr)
    {
        auto& kernel = static_cast<Kernel&>(*this);
        // A packed write preserves the original gap bytes with a vector select.
        // Distinct output slices cover disjoint physical intervals, also for a negative increment.
        const uint32_t window = cache != nullptr ? 1024 : 512;
        constexpr uint32_t align = 32 / sizeof(T);
        const int32_t stride = inc > 0 ? inc : -inc;
        const uint32_t perTile = (window / stride) / align * align;
        auto base = kernel.bufWin_.template Get<int32_t>();
        auto pos = base;
        auto tmp = base[window];
        auto q = base[2 * window];
        auto mask = base[3 * window].template ReinterpretCast<uint8_t>();
        using Lane = std::conditional_t<sizeof(T) == 2, half, float>;
        auto old = base[cache != nullptr ? 2 * window : 3 * window + 64].template ReinterpretCast<Lane>();
        auto update = base[cache != nullptr ? 3 * window : 4 * window + 64].template ReinterpretCast<Lane>();
        uint32_t cached = 0;
        for (uint32_t off = 0; off < count; off += perTile) {
            const auto tile = MakeOutputWindowTile(firstIndex, inc, off, count, perTile, stride);
            const uint32_t slot = tile.length == perTile ? 0 : 1;
            if (cache != nullptr) {
                q = cache->buffer.template Get<int32_t>()[slot * (1024 + 32)];
                mask = q[1024].template ReinterpretCast<uint8_t>();
            }
            if (cache != nullptr ? tile.length != cache->lengths[slot] : tile.length != cached) {
                if (cache != nullptr)
                    cache->lengths[slot] = tile.length;
                cached = tile.length;
                BuildOutputMap<T>(pos, tmp, q, mask, stride, inc, tile.length, tile.padded);
            }
            WriteOutputWindow(gm, tile.low, values[off], old, update, q, mask, tile.span, tile.padded);
        }
    }
};

} // namespace gemv_sb::device
