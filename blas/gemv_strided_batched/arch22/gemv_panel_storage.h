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
#include "gemv_panel_io.h"
#include "../../trsv/arch22/ctrsv_kernel_utils.h"

namespace gemv_sb::device {

class GemvPanelStorage : protected GemvPanelIo<GemvPanelStorage> {
    friend class GemvPanelIo<GemvPanelStorage>;

protected:
    template <typename T>
    __aicore__ inline void LoadStridedVec(
        GlobalTensor<T>& gm, int64_t startOff, int64_t inc, uint32_t vecStart, uint32_t count, LocalTensor<T>& ubDst)
    {
        LoadInputVector<false>(gm, startOff, inc, vecStart, count, ubDst, false);
    }
    __aicore__ inline uint64_t PeriodBits(uint32_t step)
    {
        // One bit per output within a 64-bit vector mask.
        constexpr uint64_t bits[17] = {
            0,
            0,
            0x5555555555555555ULL,
            0x9249249249249249ULL,
            0x1111111111111111ULL,
            0x1084210842108421ULL,
            0x1041041041041041ULL,
            0x8102040810204081ULL,
            0x101010101010101ULL,
            0x8040201008040201ULL,
            0x1004010040100401ULL,
            0x80100200400801ULL,
            0x1001001001001001ULL,
            0x10008004002001ULL,
            0x100040010004001ULL,
            0x1000200040008001ULL,
            0x1000100010001ULL};
        return bits[step];
    }
    __aicore__ inline uint64_t TailBits(uint32_t bits) { return bits >= 64 ? ~uint64_t(0) : (uint64_t(1) << bits) - 1; }
    template <typename T>
    __aicore__ inline void BuildWriteMaskedVectorWindowOffsets(
        GlobalTensor<T>& gm, int64_t firstIndex, int64_t inc, uint32_t count, LocalTensor<T>& values, uint32_t stride,
        uint32_t perTile, uint64_t base)
    {
        using Lane = std::conditional_t<sizeof(T) == 2, half, float>;
        constexpr uint32_t width = 256 / sizeof(T);
        auto old = bufWin_.Get<Lane>();
        const int32_t increment = (65536 * sizeof(T) + stride / 2) / stride;
        for (uint32_t off = 0; off < count; off += perTile) {
            const uint32_t len = count - off < perTile ? count - off : perTile;
            const uint32_t span = 1 + (len - 1) * stride;
            const uint32_t padded = (span + width - 1) / width * width;
            const int64_t low = firstIndex + int64_t(off + (inc > 0 ? 0 : len - 1)) * inc;
            const uint32_t slot = len == perTile ? 0 : 1;
            auto index = outputMap_.Get<int32_t>()[slot * (1024 + 32)];
            DataCopyExtParams cp{1, uint32_t(span * sizeof(T)), 0, 0, 0};
            DataCopyPadExtParams<T> pad{false, 0, 0, static_cast<T>(0)};
            DataCopyPad(old.template ReinterpretCast<T>(), gm[low], cp, pad);
            if (mapLengths_[slot] != len) {
                mapLengths_[slot] = len;
                const int32_t first = 32768 + (inc > 0 ? 0 : int32_t((len - 1) * sizeof(T) * 65536));
                ArithProgression(index, first, inc > 0 ? increment : -increment, padded);
                PipeBarrier<PIPE_V>();
                ShiftRight(index, index, 16, padded);
                PipeBarrier<PIPE_V>();
            }
            gemv_sb::WaitPipe<HardEvent::MTE2_V>(*pipe_);
            auto src = values[off].template ReinterpretCast<Lane>();
            const uint32_t full = span / width;
            uint32_t pos = 0;
            if (width % stride == 0 && full) {
                uint64_t mask[2] = {base, sizeof(T) == 2 ? base : 0};
                Gather(old, src, index.template ReinterpretCast<uint32_t>(), 0, mask, uint8_t(full), 8);
                pos = full * width;
            }
            for (; pos < span; pos += width) {
                const uint32_t remain = span - pos < width ? span - pos : width;
                uint64_t mask[2] = {base << ((stride - pos % stride) % stride), 0};
                mask[0] &= TailBits(remain);
                if constexpr (sizeof(T) == 2) {
                    if (remain > 64)
                        mask[1] = (base << ((stride - (pos + 64) % stride) % stride)) & TailBits(remain - 64);
                }
                Gather(old[pos], src, index[pos].template ReinterpretCast<uint32_t>(), 0, mask, 1, 8);
            }
            gemv_sb::WaitPipe<HardEvent::V_MTE3>(*pipe_);
            DataCopyPad(gm[low], old.template ReinterpretCast<T>(), cp);
            gemv_sb::WaitPipe<HardEvent::MTE3_MTE2>(*pipe_);
            gemv_sb::WaitPipe<HardEvent::MTE3_V>(*pipe_);
        }
    }

    template <typename T>
    __aicore__ inline void WriteMaskedVectorWindow(
        GlobalTensor<T>& gm, int64_t firstIndex, int64_t inc, uint32_t count, LocalTensor<T>& values)
    {
        constexpr uint32_t window = 1024;
        constexpr uint32_t align = 32 / sizeof(T);
        const uint32_t stride = inc > 0 ? inc : -inc;
        const uint32_t perTile = (window / stride) / align * align;
        const uint64_t base = PeriodBits(stride);
        BuildWriteMaskedVectorWindowOffsets<T>(gm, firstIndex, inc, count, values, stride, perTile, base);
    }
    template <typename T>
    __aicore__ inline void MaskedWindow(
        GlobalTensor<T>& gm, int64_t firstIndex, int64_t inc, uint32_t count, LocalTensor<T> values)
    {
        WriteMaskedVectorWindow<T>(gm, firstIndex, inc, count, values);
    }
    template <typename T>
    __aicore__ inline void StoreStridedVec(
        GlobalTensor<T>& gm, int64_t startOff, int64_t inc, uint32_t vecStart, uint32_t count, LocalTensor<T>& ubSrc)
    {
        if (TryStoreUnitStride(gm, startOff, inc, vecStart, count, ubSrc)) {
            return;
        }
        if ((inc >= 2 && inc <= 16 || inc <= -2 && inc >= -16) && count >= 8 && !(compactNormal_ && inc == 8)) {
            if (oneColumn_ && cacheMap_)
                MaskedWindow(gm, startOff + static_cast<int64_t>(vecStart) * inc, inc, count, ubSrc);
            else {
                WindowMapCache cache{outputMap_, mapLengths_};
                StoreWindow(gm, startOff + static_cast<int64_t>(vecStart) * inc, inc, count, ubSrc,
                    cacheMap_ ? &cache : nullptr);
            }
            return;
        }
        StoreOutputBlocks(gm, startOff, inc, vecStart, count, ubSrc);
    }
    template <bool compactPhase, typename I>
    __aicore__ inline void LoadBandInput(GlobalTensor<I>& x, int64_t sx, uint32_t k, uint32_t quad)
    {
        auto raw = bufAIn_.Get<I>();
        auto rx = bufXIn_.Get<I>();
        if (compactPhase && tiling_.incx != 1) {
            const uint32_t stride = tiling_.incx > 0 ? tiling_.incx : -tiling_.incx;
            const uint32_t extent = 1 + (k - 1) * stride;
            const int64_t low = sx + (tiling_.incx < 0 ? int64_t(k - 1) * tiling_.incx : 0);
            DataCopyExtParams cp{1, uint32_t(extent * sizeof(I)), 0, 0, 0};
            DataCopyPadExtParams<I> pad{false, 0, 0, static_cast<I>(0)};
            DataCopyPad(raw, x[low], cp, pad);
            auto ii = raw[2 * quad].template ReinterpretCast<int32_t>();
            ArithProgression(
                ii, tiling_.incx < 0 ? int32_t((extent - 1) * sizeof(I)) : 0, int32_t(tiling_.incx * int(sizeof(I))),
                k);
            PipeBarrier<PIPE_V>();
            gemv_sb::WaitPipe<HardEvent::MTE2_V>(*pipe_);
            using Bits = std::conditional_t<sizeof(I) == 2, half, float>;
            Gather(
                rx.template ReinterpretCast<Bits>(), raw.template ReinterpretCast<Bits>(),
                ii.template ReinterpretCast<uint32_t>(), 0, k);
            PipeBarrier<PIPE_V>();
            gemv_sb::WaitPipe<HardEvent::V_MTE2>(*pipe_);
        } else
            LoadStridedVec(x, sx, tiling_.incx, 0, k, rx);
    }
    template <typename I>
    __aicore__ inline void BuildMultiplyPhaseBandsOffsets(
        GlobalTensor<I>& a, int64_t base, uint32_t quad, uint32_t span, uint32_t& slot)
    {
        const uint32_t m = tiling_.m;
        const uint32_t k = tiling_.n;
        constexpr uint32_t lanes = std::is_same_v<I, half> ? 16 : 8;
        auto raw = bufAIn_.Get<I>();
        auto rx = bufXIn_.Get<I>();
        auto vx = bufX32_.Get<float>();
        auto sums = bufAcc_.Get<float>();
        DataCopyPadExtParams<I> pad{false, 0, 0, static_cast<I>(0)};
        DataCopyExtParams cp{2, uint32_t(4 * m * sizeof(I)), 0, 0, 0};
        DataCopyPad(raw, a[base], cp, pad);
        for (uint32_t col = 0; col < k; col += 8) {
            auto cur = raw[slot * 2 * quad];
            gemv_sb::WaitPipe<HardEvent::MTE2_V>(*pipe_);
            if (col + 8 < k)
                DataCopyPad(raw[(1 - slot) * 2 * quad], a[base + int64_t(col + 8) * m], cp, pad);
            auto matrix = cur.template ReinterpretCast<float>();
            if constexpr (std::is_same_v<I, bfloat16_t>) {
                matrix = bufA32_.Get<float>();
                CastToFloat(matrix, cur, 2 * quad);
            }
            for (uint32_t halfBlock = 0; halfBlock < 2; ++halfBlock) {
                for (uint32_t c = 0; c < 4; ++c) {
                    const uint32_t shift = c * m % lanes;
                    const uint32_t offset = halfBlock * quad + c * m - shift;
                    const uint32_t j = col + halfBlock * 4 + c;
                    if constexpr (std::is_same_v<I, half>)
                        Axpy<float, half>(sums[c * span], cur[offset], rx.GetValue(j), m + shift);
                    else
                        Axpy(sums[c * span], matrix[offset], vx.GetValue(j), m + shift);
                }
                PipeBarrier<PIPE_V>();
            }
            gemv_sb::WaitPipe<HardEvent::V_MTE2>(*pipe_);
            slot = 1 - slot;
        }
        auto temp = raw.template ReinterpretCast<float>();
        auto idx = raw[2 * quad].template ReinterpretCast<int32_t>();
        ArithProgression(idx, 0, 4, m);
        PipeBarrier<PIPE_V>();
        for (uint32_t c = 1; c < 4; ++c) {
            Gather(temp, sums[c * span], idx.template ReinterpretCast<uint32_t>(), (c * m % lanes) * 4, m);
            PipeBarrier<PIPE_V>();
            Add(sums, sums, temp, m);
            PipeBarrier<PIPE_V>();
        }
    }

    template <typename I>
    __aicore__ inline void MultiplyPhaseBands(GlobalTensor<I>& a, int64_t base, uint32_t quad, uint32_t span)
    {
        const uint32_t m = tiling_.m;
        const uint32_t k = tiling_.n;
        auto rx = bufXIn_.Get<I>();
        auto vx = bufX32_.Get<float>();
        auto sums = bufAcc_.Get<float>();
        if constexpr (!std::is_same_v<I, half>)
            CastToFloat(vx, rx, k);
        Duplicate(sums, 0.0f, 4 * span);
        PipeBarrier<PIPE_V>();
        gemv_sb::WaitPipe<HardEvent::V_S>(*pipe_);
        uint32_t slot = 0;
        BuildMultiplyPhaseBandsOffsets<I>(a, base, quad, span, slot);
    }
    template <bool compactPhase, typename I>
    __aicore__ inline void AccumulateBand(GlobalTensor<I>& a, GlobalTensor<I>& x, int64_t base, int64_t sx)
    {
        const uint32_t m = tiling_.m;
        const uint32_t k = tiling_.n;
        constexpr uint32_t align = 32 / sizeof(I);
        constexpr uint32_t lanes = std::is_same_v<I, half> ? 16 : 8;
        const uint32_t quad = (4 * m + align - 1) / align * align;
        const uint32_t span = (m + 2 * lanes - 2) / lanes * lanes;
        LoadBandInput<compactPhase>(x, sx, k, quad);
        MultiplyPhaseBands<I>(a, base, quad, span);
    }
    template <typename O>
    __aicore__ inline void PrepareBandMap(LocalTensor<int32_t> ints, uint32_t cap, uint32_t stride)
    {
        if (preparedMap_)
            return;
        auto map = bufRedWork_.Get<int32_t>();
        auto pos = ints;
        auto q = ints[cap];
        auto temp = ints[2 * cap];
        auto f = temp.template ReinterpretCast<float>();
        auto mask = ints[3 * cap].template ReinterpretCast<uint8_t>();
        ArithProgression(pos, 0, 1, cap);
        PipeBarrier<PIPE_V>();
        Cast(f, pos, RoundMode::CAST_NONE, cap);
        PipeBarrier<PIPE_V>();
        Adds(f, f, 0.125f, cap);
        PipeBarrier<PIPE_V>();
        Muls(f, f, 1.0f / stride, cap);
        PipeBarrier<PIPE_V>();
        Cast(q, f, RoundMode::CAST_FLOOR, cap);
        PipeBarrier<PIPE_V>();
        Muls(temp, q, int32_t(stride), cap);
        PipeBarrier<PIPE_V>();
        Sub(temp, pos, temp, cap);
        PipeBarrier<PIPE_V>();
        Cast(f, temp, RoundMode::CAST_NONE, cap);
        PipeBarrier<PIPE_V>();
        CompareScalar(mask, f, 0.0f, CMPMODE::EQ, cap);
        Adds(q, q, int32_t(cap), cap);
        PipeBarrier<PIPE_V>();
        Select(
            map.template ReinterpretCast<float>(), mask, q.template ReinterpretCast<float>(),
            pos.template ReinterpretCast<float>(), SELMODE::VSEL_TENSOR_TENSOR_MODE, cap);
        PipeBarrier<PIPE_V>();
        Muls(map, map, int32_t(sizeof(O)), cap);
        PipeBarrier<PIPE_V>();
        preparedMap_ = true;
    }
    template <typename O, typename Lane>
    __aicore__ inline void StoreMappedBand(
        GlobalTensor<O>& y, int64_t low, uint32_t m, uint32_t stride, LocalTensor<Lane> src, LocalTensor<Lane> old,
        uint32_t cap)
    {
        constexpr uint32_t alignment = 32 / sizeof(O);
        const uint32_t per = cap / stride / alignment * alignment;
        auto map = bufRedWork_.Get<int32_t>();
        auto result = old[2 * cap];
        DataCopyPadExtParams<O> noPad{false, 0, 0, static_cast<O>(0)};
        for (uint32_t row = 0; row < m; row += per) {
            const uint32_t count = m - row < per ? m - row : per;
            const uint32_t extent = 1 + (count - 1) * stride;
            DataCopyExtParams cp{1, uint32_t(extent * sizeof(O)), 0, 0, 0};
            // Finish vector reads of the shared bank before DMA overwrites it.
            gemv_sb::WaitPipe<HardEvent::V_MTE2>(*pipe_);
            DataCopyPad(old.template ReinterpretCast<O>(), y[low + int64_t(row) * stride], cp, noPad);
            DataCopy(old[cap], src[row], (count + alignment - 1) / alignment * alignment);
            gemv_sb::WaitPipe<HardEvent::MTE2_V>(*pipe_);
            PipeBarrier<PIPE_V>();
            Gather(result, old, map.template ReinterpretCast<uint32_t>(), 0, extent);
            gemv_sb::WaitPipe<HardEvent::V_MTE3>(*pipe_);
            DataCopyPad(y[low + int64_t(row) * stride], result.template ReinterpretCast<O>(), cp);
            gemv_sb::WaitPipe<HardEvent::MTE3_V>(*pipe_);
            gemv_sb::WaitPipe<HardEvent::MTE3_MTE2>(*pipe_);
        }
    }
    template <typename I, typename O>
    __aicore__ inline void StoreBandStrides(GlobalTensor<O>& y, int64_t sy, uint32_t m, LocalTensor<float> sums)
    {
        constexpr uint32_t lanes = std::is_same_v<I, half> ? 16 : 8;
        const uint32_t span = (tiling_.m + 2 * lanes - 2) / lanes * lanes;
        auto raw = bufAIn_.Get<I>();
        const int64_t inc = tiling_.incy;
        const uint32_t stride = inc > 0 ? inc : -inc;
        using YL = std::conditional_t<sizeof(O) == 2, half, float>;
        // Four map workspaces share the matrix staging buffer (four padded quads).
        constexpr uint32_t inputBlock = 32 / sizeof(I);
        const uint32_t quad = (4 * tiling_.m + inputBlock - 1) / inputBlock * inputBlock;
        const uint32_t mapCapacity = quad * sizeof(I) / sizeof(int32_t) / 64 * 64;
        const uint32_t cap = mapCapacity < 4096 ? mapCapacity : 4096;
        auto ints = raw.template ReinterpretCast<int32_t>();
        // PhaseWindow and ResidualPhase admit at most 16 elements between outputs.
        if (stride > 1)
            PrepareBandMap<O>(ints, cap, stride);
        auto src = sums.template ReinterpretCast<YL>();
        if constexpr (!std::is_same_v<O, float>) {
            auto native = sums[span].template ReinterpretCast<O>();
            CastFromFloat(native, sums, m);
            src = native.template ReinterpretCast<YL>();
        }
        if (inc < 0) {
            auto rev = sums[2 * span].template ReinterpretCast<YL>();
            ArithProgression(ints, int32_t((m - 1) * sizeof(O)), -int32_t(sizeof(O)), m);
            PipeBarrier<PIPE_V>();
            Gather(rev, src, ints.template ReinterpretCast<uint32_t>(), 0, m);
            PipeBarrier<PIPE_V>();
            src = rev;
        }
        const int64_t low = sy + (inc < 0 ? int64_t(m - 1) * inc : 0);
        if (stride == 1) {
            gemv_sb::WaitPipe<HardEvent::V_MTE3>(*pipe_);
            DataCopyExtParams st{1, uint32_t(m * sizeof(O)), 0, 0, 0};
            DataCopyPad(y[low], src.template ReinterpretCast<O>(), st);
        } else {
            StoreMappedBand(y, low, m, stride, src, raw.template ReinterpretCast<YL>(), cap);
        }
        gemv_sb::WaitPipe<HardEvent::MTE3_MTE2>(*pipe_);
        gemv_sb::WaitPipe<HardEvent::MTE3_V>(*pipe_);
    }
    template <typename I, typename O, bool compactPhase = true, bool directFloat = true>
    __aicore__ inline void WriteBand(GlobalTensor<O>& y, int64_t sy, uint32_t m)
    {
        auto sums = bufAcc_.Get<float>();
        if (tiling_.alpha != 1)
            Muls(sums, sums, tiling_.alpha, m);
        PipeBarrier<PIPE_V>();
        if constexpr (directFloat && std::is_same_v<O, float>) {
            if (tiling_.incy == 1) {
                gemv_sb::WaitPipe<HardEvent::V_MTE3>(*pipe_);
                DataCopyPad(y[sy], sums, DataCopyExtParams{1, uint32_t(m * 4), 0, 0, 0});
                gemv_sb::WaitPipe<HardEvent::MTE3_V>(*pipe_);
                gemv_sb::WaitPipe<HardEvent::MTE3_MTE2>(*pipe_);
                return;
            }
        }
        if (!compactPhase || tiling_.incy == 1) {
            auto out = bufAIn_.Get<O>();
            CastFromFloat(out, sums, m);
            StoreStridedVec(y, sy, tiling_.incy, 0, m, out);
            return;
        }
        StoreBandStrides<I>(y, sy, m, sums);
    }
    GemvStridedBatchedTilingData tiling_{};
    TPipe* pipe_ = nullptr;
    uint32_t firstOutput_ = 0U;
    uint32_t endOutput_ = 0U;
    TBuf<TPosition::VECCALC> bufAIn_;
    TBuf<TPosition::VECCALC> bufA32_;
    TBuf<TPosition::VECCALC> bufXIn_;
    TBuf<TPosition::VECCALC> bufX32_;
    TBuf<TPosition::VECCALC> bufYIn_;
    TBuf<TPosition::VECCALC> bufAcc_;
    TBuf<TPosition::VECCALC> bufWork_;
    TBuf<TPosition::VECCALC> bufScalar_;
    TBuf<TPosition::VECCALC> bufDot_;
    TBuf<TPosition::VECCALC> bufRedWork_;
    TBuf<TPosition::VECCALC> bufWin_;
    TBuf<TPosition::VECCALC> outputMap_;
    uint32_t mapLengths_[2] = {0, 0};
    bool cacheMap_ = false;
    __aicore__ inline void InitOutputMap(const GemvStridedBatchedTilingData& t)
    {
        const int64_t stride = t.incy > 0 ? t.incy : -int64_t(t.incy);
        cacheMap_ = stride >= 2 && stride <= 16 && !(t.trans && t.m > 512 && t.m <= 4096);
        if (cacheMap_)
            pipe_->InitBuffer(outputMap_, 2 * (1024 + 32) * sizeof(int32_t));
    }
    bool oneColumn_ = false;
    bool compactNormal_ = false;
    bool preparedMap_ = false;
};

} // namespace gemv_sb::device
