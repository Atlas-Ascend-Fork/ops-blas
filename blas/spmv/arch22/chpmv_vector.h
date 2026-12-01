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
#include "chpmv_packed_cache.h"
#include "chpmv_x_cache.h"
#include "chpmv_window_pair.h"
#include "chpmv_prepared_x.h"

// Each lane owns one row; mirrored packed columns are transposed in UB.
template <
    bool Window = false, bool Small = false, bool Shifted = false, bool UnitX = false, bool Paired = false,
    bool Prepared = false, bool WideX = false>
class ChpmvVector : private ChpmvPreparedStorage<Prepared> {
    static_assert(!Prepared || (Small && !Window), "prepared x requires the small packed path");
    static_assert(!WideX || (!Window && !Small && !UnitX), "wide x requires the full strided cache");
    static constexpr bool BOUNDED = UnitX || WideX;
    static constexpr uint32_t ROWS = Window ? CHPMV_WINDOW_ROWS : CHPMV_ROWS;
    static constexpr uint32_t ROW_REPEATS = ROWS / 64;
    static constexpr uint32_t MATRIX_BYTES = 4 * ROWS * CHPMV_COLS * sizeof(float);
    static constexpr uint32_t SCRATCH_BYTES = 20 * ROWS * sizeof(float);
    static constexpr uint32_t BROADCAST_BYTES = 2 * CHPMV_COLS * ROW_REPEATS * 8 * sizeof(float);

public:
    __aicore__ inline explicit ChpmvVector(const ChpmvTilingData& tiling) : t(tiling) {}
    __aicore__ inline void Run(GM_ADDR ap, GM_ADDR x, GM_ADDR y);

private:
    __aicore__ inline void ProcessRows()
    {
        LoadY();
        if (t.alphaReal != 0 || t.alphaImag != 0) {
            Range(0, start, t.upper != 0);
            if constexpr (Window)
                DiagonalSlices();
            else
                DiagonalBlock();
            Range(start + rows, t.n, t.upper == 0);
            if (!t.upper)
                ApplyMirror();
        }
        Store();
    }
    static constexpr uint32_t COMPONENT = ROWS * CHPMV_COLS;
    static constexpr uint32_t REAL = 2 * COMPONENT;
    static constexpr uint32_t IMAG = 3 * COMPONENT;
    static constexpr uint32_t PRODUCT_0 = 0 * COMPONENT;
    static constexpr uint32_t PRODUCT_1 = 1 * COMPONENT;
    static constexpr uint32_t PRODUCT_2 = 2 * COMPONENT;
    static constexpr uint32_t PRODUCT_3 = 3 * COMPONENT;
    enum Slot : uint32_t { YR, YI, MR, MI, P0, P1, P2, P3, VR, VI, PACKED };
    static_assert(YI == YR + 1 && MI == MR + 1);
    static constexpr uint32_t X_INDEX = PACKED + 2;
    static constexpr uint32_t DIAGONAL = PACKED + 8;
    static constexpr uint32_t DIAGONAL_INDEX = DIAGONAL + 1;
    // Raw interleaved data occupies segments 0/1. Decode/transpose writes
    // segments 2/3. After products 0/1 finish, products 2/3 may overwrite the decoded inputs.
    static_assert(ROWS % 64 == 0 && CHPMV_COLS == 64, "vector mask and transpose tile geometry");
    static_assert((PACKED * ROWS + ROWS * 8) * sizeof(float) <= SCRATCH_BYTES);
    static_assert((X_INDEX + 1) * ROWS <= DIAGONAL * ROWS);
    static_assert((DIAGONAL_INDEX + 1) * ROWS * sizeof(float) <= SCRATCH_BYTES);
    static_assert((IMAG + COMPONENT) * sizeof(float) <= MATRIX_BYTES);
    static_assert((PRODUCT_3 + COMPONENT) * sizeof(float) <= MATRIX_BYTES);
    static_assert(2 * CHPMV_COLS * ROW_REPEATS * 8 * sizeof(float) <= BROADCAST_BYTES);

    __aicore__ inline void Init(GM_ADDR ap, GM_ADDR x, GM_ADDR y, AscendC::TPipe* pipe)
    {
        pipe_ = pipe;
        aGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(ap));
        xGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(x));
        yGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(y));
        pipe->InitBuffer(matrixBuffer, MATRIX_BYTES);
        pipe->InitBuffer(xBuffer, t.xBytes);
        pipe->InitBuffer(scratch, SCRATCH_BYTES);
        pipe->InitBuffer(broadcastBuffer, BROADCAST_BYTES);
        broadcast = broadcastBuffer.Get<float>();
        matrix = matrixBuffer.Get<float>();
        xCache = xBuffer.Get<float>();
        auto s = scratch.Get<float>();
        yr = s[YR * ROWS];
        yi = s[YI * ROWS];
        mr = s[MR * ROWS];
        mi = s[MI * ROWS];
        p0 = s[P0 * ROWS];
        p1 = s[P1 * ROWS];
        p2 = s[P2 * ROWS];
        p3 = s[P3 * ROWS];
        vr = s[VR * ROWS];
        vi = s[VI * ROWS];
        packed = s[PACKED * ROWS];
        diagonal = s[DIAGONAL * ROWS];
        auto index = scratch.Get<int32_t>()[DIAGONAL_INDEX * ROWS];
        AscendC::CreateVecIndex(index, int32_t(0), ROWS);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Muls(index, index, int32_t(2 * (ROWS + 1) * sizeof(float)), ROWS);
        AscendC::PipeBarrier<PIPE_V>();
        if constexpr (Small || (Paired && !Window))
            smallCache.Init<Small>(pipe);
        if constexpr (Prepared)
            this->prepared.Init(pipe);
    }
    template <AscendC::HardEvent E>
    __aicore__ inline void Sync()
    {
        const auto event = static_cast<event_t>(pipe_->FetchEventID(E));
        AscendC::SetFlag<E>(event);
        AscendC::WaitFlag<E>(event);
    }
    __aicore__ inline void LoadX()
    {
        // GatherMask may read a full repeat beyond the last logical element.
        AscendC::Duplicate(xCache, 0.0f, t.xBytes / sizeof(float));
        if constexpr (Small) {
            Sync<AscendC::HardEvent::V_MTE2>();
            smallCache.Load(aGm, t.n);
            AscendC::DataCopyPad(
                xCache, xGm, AscendC::DataCopyExtParams{1, t.n * 8, 0, 0, 0},
                AscendC::DataCopyPadExtParams<float>{false, 0, 0, 0});
            Sync<AscendC::HardEvent::MTE2_V>();
            if constexpr (Prepared)
                this->prepared.Prepare(xCache, p2, p3, t);
            return;
        }
        if constexpr (Window)
            return;
        if constexpr (WideX) {
            ChpmvXCache::Run<true>(t, xGm, xCache, matrix, pipe_);
            return;
        }
        if (UnitX || t.incx == 1) {
            Sync<AscendC::HardEvent::V_MTE2>();
            AscendC::DataCopyPad(
                xCache, xGm, AscendC::DataCopyExtParams{1, t.n * 8, 0, 0, 0},
                AscendC::DataCopyPadExtParams<float>{false, 0, 0, 0});
            Sync<AscendC::HardEvent::MTE2_S>();
        } else if (t.incx >= -int64_t(ChpmvXCache::MAX_STRIDE) && t.incx <= ChpmvXCache::MAX_STRIDE) {
            ChpmvXCache::Run(t, xGm, xCache, matrix, pipe_);
        } else {
            Sync<AscendC::HardEvent::V_S>();
            for (uint32_t i = 0; i < t.n; ++i) {
                const auto v = chpmv::Load(xGm, t.xStart + int64_t(i) * t.incx);
                xCache.SetValue(2 * i, v.real);
                xCache.SetValue(2 * i + 1, v.imag);
            }
        }
    }
    __aicore__ inline void LoadY()
    {
        if (Window || (t.betaReal == 0 && t.betaImag == 0)) {
            AscendC::Duplicate(yr, 0.0f, ROWS);
            AscendC::Duplicate(yi, 0.0f, ROWS);
        }
        if (t.betaReal != 0 || t.betaImag != 0) {
            if constexpr (Window)
                Sync<AscendC::HardEvent::V_S>();
            for (uint32_t i = 0; i < rows; ++i) {
                const auto value = chpmv::Initial(yGm, t, start + i);
                yr.SetValue(i, value.real);
                yi.SetValue(i, value.imag);
            }
        }
        // xCache may be staged by scalar stores (CacheWords / wide-stride
        // fallback); publish them to the vector pipe before the gathers read it.
        Sync<AscendC::HardEvent::S_V>();
        AscendC::Duplicate(mr, 0.0f, ROWS);
        AscendC::Duplicate(mi, 0.0f, ROWS);
        AscendC::PipeBarrier<PIPE_V>();
        // Strided Store reuses this scratch, so rebuild gather indices per row tile.
        if constexpr (!Window && Shifted) {
            auto xIndex = scratch.Get<int32_t>()[X_INDEX * ROWS];
            AscendC::CreateVecIndex(xIndex, int32_t(0), CHPMV_COLS);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Muls(xIndex, xIndex, int32_t(2 * sizeof(float)), CHPMV_COLS);
            AscendC::PipeBarrier<PIPE_V>();
        }
    }
    __aicore__ inline void LoadWindow(uint32_t base, uint32_t count)
    {
        if constexpr (Window) {
            if (t.incx == 1) {
                AscendC::DataCopyPad(
                    xCache, xGm[2 * base], AscendC::DataCopyExtParams{1, count * 8, 0, 0, 0},
                    AscendC::DataCopyPadExtParams<float>{false, 0, 0, 0});
            } else {
                ChpmvTilingData window = t;
                window.n = count;
                window.xStart = t.incx < 0 ? -int64_t(count - 1) * t.incx : 0;
                const int64_t first = t.xStart + int64_t(base) * t.incx - window.xStart;
                ChpmvXCache::Run<true, CHPMV_COLS>(window, xGm[2 * first], xCache, xCache[2 * CHPMV_COLS], pipe_);
            }
        }
    }
    __aicore__ inline void LoadTile(uint32_t base, uint32_t count, bool mirror)
    {
        const uint32_t columns = Small ? (mirror ? (rows + 15) / 16 * 16 : count) : CHPMV_COLS;
        const uint32_t extent =
            BOUNDED ? (mirror ? 2 * CHPMV_COLS * ((rows + 15) / 16 * 16) : 2 * ROWS * count) : 2 * ROWS * columns;
        AscendC::Duplicate(matrix, 0.0f, extent);
        if constexpr (Small) {
            AscendC::PipeBarrier<PIPE_V>();
            smallCache.Tile(matrix, t, start, rows, base, count, mirror);
            if (mirror)
                Transpose(count);
            else
                Decode(count);
            return;
        }
        Sync<AscendC::HardEvent::V_MTE2>();
        if (mirror) {
            for (uint32_t i = 0; i < rows; ++i) {
                const uint32_t col = start + i;
                const uint64_t index = chpmv::Column(col, t) + base - (t.upper ? 0 : col);
                AscendC::DataCopyPad(
                    matrix[i * CHPMV_COLS * 2], aGm[index * 2], AscendC::DataCopyExtParams{1, count * 8, 0, 0, 0},
                    AscendC::DataCopyPadExtParams<float>{false, 0, 0, 0});
            }
        } else {
            for (uint32_t j = 0; j < count; ++j) {
                const uint32_t col = base + j;
                const uint64_t index = chpmv::Column(col, t) + start - (t.upper ? 0 : col);
                AscendC::DataCopyPad(
                    matrix[j * ROWS * 2], aGm[index * 2], AscendC::DataCopyExtParams{1, rows * 8, 0, 0, 0},
                    AscendC::DataCopyPadExtParams<float>{false, 0, 0, 0});
            }
        }
        LoadWindow(base, count);
        Sync<AscendC::HardEvent::MTE2_V>();
        if (mirror) {
            Transpose(count);
        } else {
            Decode(count);
        }
    }
    __aicore__ inline void Decode(uint32_t count)
    {
        constexpr uint32_t batch = 128 / (ROWS / 32);
        uint64_t selected = 0;
        for (uint32_t col = 0; col < count; col += batch) {
            const auto repeats = static_cast<uint16_t>(chpmv::Min(batch, count - col) * (ROWS / 32));
            AscendC::GatherMask(
                matrix[REAL + col * ROWS], matrix[2 * col * ROWS], 1, false, 0, {1, repeats, 8, 8}, selected);
            AscendC::GatherMask(
                matrix[IMAG + col * ROWS], matrix[2 * col * ROWS], 2, false, 0, {1, repeats, 8, 8}, selected);
        }
        AscendC::PipeBarrier<PIPE_V>();
    }
    __aicore__ inline void Transpose(uint32_t count, uint32_t inputStride = CHPMV_COLS)
    {
        if (rows < ROWS) {
            const uint32_t extent = Small || BOUNDED ? ((count + 3) / 4 * 4) * ROWS : 2 * COMPONENT;
            AscendC::Duplicate(matrix[REAL], 0.0f, extent);
            if constexpr (Small || BOUNDED)
                AscendC::Duplicate(matrix[IMAG], 0.0f, extent);
            AscendC::PipeBarrier<PIPE_V>();
        }
        for (uint32_t group = 0; group < rows; group += 16) {
            uint64_t src[16];
            uint64_t dst[16];
#pragma unroll
            for (uint32_t i = 0; i < 16; ++i)
                src[i] = reinterpret_cast<uint64_t>(matrix[(group + i) * inputStride * 2].GetPhyAddr());
#pragma unroll
            for (uint32_t i = 0; i < 4; ++i) {
                dst[4 * i] = reinterpret_cast<uint64_t>(matrix[REAL + i * ROWS + group].GetPhyAddr());
                dst[4 * i + 1] = reinterpret_cast<uint64_t>(matrix[REAL + i * ROWS + group + 8].GetPhyAddr());
                dst[4 * i + 2] = reinterpret_cast<uint64_t>(matrix[IMAG + i * ROWS + group].GetPhyAddr());
                dst[4 * i + 3] = reinterpret_cast<uint64_t>(matrix[IMAG + i * ROWS + group + 8].GetPhyAddr());
            }
            const uint32_t repeats = (count + 3) / 4;
            AscendC::TransDataTo5HD<float>(
                dst, src,
                AscendC::TransDataTo5HDParams(
                    false, false, repeats, repeats == 1 ? 0 : ROWS / 2, repeats == 1 ? 0 : 1));
        }
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Muls(matrix[IMAG], matrix[IMAG], -1.0f, count * ROWS);
        AscendC::PipeBarrier<PIPE_V>();
    }
    __aicore__ inline void PrepareBroadcast(uint32_t base, uint32_t count, bool mirror);
    __aicore__ inline void BatchProducts(uint32_t base, uint32_t count, bool mirror)
    {
        auto xr = broadcast;
        auto xi = broadcast[CHPMV_COLS * ROW_REPEATS * 8];
        if constexpr (Prepared) {
            xr = this->prepared.Get(base, mirror, false);
            xi = this->prepared.Get(base, mirror, true);
        } else {
            PrepareBroadcast(base, count, mirror);
        }
        const auto repeats = static_cast<uint8_t>(count * ROW_REPEATS);
        const auto mask = uint64_t(64);
        AscendC::Mul(matrix[PRODUCT_0], matrix[REAL], xr, mask, repeats, {1, 1, 0, 8, 8, 1});
        AscendC::Mul(matrix[PRODUCT_1], matrix[IMAG], xi, mask, repeats, {1, 1, 0, 8, 8, 1});
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mul(matrix[PRODUCT_2], matrix[REAL], xi, mask, repeats, {1, 1, 0, 8, 8, 1});
        AscendC::Mul(matrix[PRODUCT_3], matrix[IMAG], xr, mask, repeats, {1, 1, 0, 8, 8, 1});
        AscendC::PipeBarrier<PIPE_V>();
        if constexpr (Small || (Paired && !Window)) {
            smallCache.Combine(matrix, repeats);
        } else {
            AscendC::Sub(matrix[PRODUCT_0], matrix[PRODUCT_0], matrix[PRODUCT_1], mask, repeats, {1, 1, 1, 8, 8, 8});
            AscendC::Add(matrix[PRODUCT_2], matrix[PRODUCT_2], matrix[PRODUCT_3], mask, repeats, {1, 1, 1, 8, 8, 8});
            if constexpr (Window && Paired)
                ChpmvWindowPair::Rearrange(matrix, count);
        }
        AscendC::PipeBarrier<PIPE_V>();
    }
    __aicore__ inline void Accumulate(uint32_t base, uint32_t count, bool mirror, bool diagonal = false)
    {
        // Invalid triangular lanes and the imaginary diagonal never enter the
        // output recurrence; the mask below selects only referenced products.
        BatchProducts(base, count, mirror);
        if (!diagonal)
            AscendC::SetVectorMask<float>(0ULL, chpmv::LaneBits(0, chpmv::Min(rows, 64)));
        const auto repeats = static_cast<uint8_t>((rows + 63) / 64);
        for (uint32_t j = 0; j < count; ++j) {
            if (diagonal) {
                const uint32_t lane = base + j - start;
                const bool before = (t.upper != 0) != mirror;
                const uint64_t bits = before ? chpmv::LaneBits(0, lane) : chpmv::LaneBits(lane + 1, rows);
                if (!bits)
                    continue;
                AscendC::SetVectorMask<float>(0ULL, bits);
            }
            const uint32_t at = j * ROWS;
            if constexpr (Small || (Paired && !Window)) {
                smallCache.Accumulate(mirror ? mr : yr, j);
            } else if constexpr (Window && Paired) {
                ChpmvWindowPair::Accumulate(mirror ? mr : yr, matrix, j, repeats);
            } else {
                AscendC::Add<float, false>(
                    mirror ? mr : yr, mirror ? mr : yr, matrix[PRODUCT_0 + at], uint64_t(0), repeats,
                    {1, 1, 1, 8, 8, 8});
                AscendC::Add<float, false>(
                    mirror ? mi : yi, mirror ? mi : yi, matrix[PRODUCT_2 + at], uint64_t(0), repeats,
                    {1, 1, 1, 8, 8, 8});
            }
            AscendC::PipeBarrier<PIPE_V>();
        }
        AscendC::SetVectorMask<float>(~0ULL, ~0ULL);
    }
    __aicore__ inline void Range(uint32_t begin, uint32_t end, bool mirror)
    {
        for (uint32_t col = begin; col < end; col += CHPMV_COLS) {
            const uint32_t count = chpmv::Min(CHPMV_COLS, end - col);
            LoadTile(col, count, mirror);
            Accumulate(col, count, mirror);
        }
    }
    __aicore__ inline void DiagonalSlices()
    {
        const uint32_t first = start;
        const uint32_t total = rows;
        auto outR = yr;
        auto outI = yi;
        auto sumR = mr;
        auto sumI = mi;
        for (uint32_t offset = 0; offset < total; offset += CHPMV_COLS) {
            start = first + offset;
            rows = chpmv::Min(CHPMV_COLS, total - offset);
            yr = outR[offset];
            yi = outI[offset];
            mr = sumR[offset];
            mi = sumI[offset];
            Range(first, start, t.upper != 0);
            DiagonalBlock();
            Range(start + rows, first + total, t.upper == 0);
        }
        start = first;
        rows = total;
        yr = outR;
        yi = outI;
        mr = sumR;
        mi = sumI;
    }
    __aicore__ inline void LoadDiagonalTile()
    {
        const uint32_t columns = Small || BOUNDED ? (rows + 15) / 16 * 16 : CHPMV_COLS;
        AscendC::Duplicate(matrix, 0.0f, 2 * ROWS * columns);
        if constexpr (Small) {
            AscendC::PipeBarrier<PIPE_V>();
            smallCache.Tile(matrix, t, start, rows, start, rows, false);
            return;
        }
        Sync<AscendC::HardEvent::V_MTE2>();
        for (uint32_t j = 0; j < rows; ++j) {
            const uint32_t lo = t.upper ? 0 : j;
            const uint32_t hi = t.upper ? j + 1 : rows;
            const uint32_t col = start + j;
            const uint64_t index = chpmv::Column(col, t) + start + lo - (t.upper ? 0 : col);
            const uint32_t aligned = lo / 4 * 4;
            const uint8_t head = 2 * (lo - aligned);
            const uint8_t tail = (8 - (head + 2 * (hi - lo)) % 8) % 8;
            AscendC::DataCopyPad(
                matrix[(j * ROWS + aligned) * 2], aGm[index * 2], AscendC::DataCopyExtParams{1, (hi - lo) * 8, 0, 0, 0},
                AscendC::DataCopyPadExtParams<float>{true, head, tail, 0});
        }
        LoadWindow(start, rows);
        Sync<AscendC::HardEvent::MTE2_V>();
    }
    __aicore__ inline void DiagonalBlock()
    {
        // Each triangular side reuses the product scratch. Reloading the small
        // diagonal tile avoids a full extra matrix buffer. Imaginary diagonals are masked.
        LoadDiagonalTile();
        // Keep only real diagonal entries before product scratch overwrites the tile.
        AscendC::Gather(diagonal, matrix, scratch.Get<uint32_t>()[DIAGONAL_INDEX * ROWS], 0, rows);
        AscendC::PipeBarrier<PIPE_V>();
        if (t.upper)
            Transpose(rows, ROWS);
        else
            Decode(rows);
        Accumulate(start, rows, t.upper != 0, true);
        AddDiagonal();
        // Keep complex scaling and the final addition in separate FP32 vector instructions.
        if (t.upper)
            ApplyMirror();
        LoadDiagonalTile();
        if (t.upper)
            Decode(rows);
        else
            Transpose(rows, ROWS);
        Accumulate(start, rows, t.upper == 0, true);
    }
    __aicore__ inline void AddDiagonal()
    {
        // BatchProducts leaves x in p0/p1 on the mirrored side, alpha*x otherwise.
        if constexpr (Prepared) {
            this->prepared.Diagonal(p0, p1, start, rows);
        } else if (t.upper) {
            AscendC::Muls(p2, p0, t.alphaReal, rows);
            AscendC::Muls(p3, p1, t.alphaImag, rows);
            AscendC::Muls(vr, p0, t.alphaImag, rows);
            AscendC::Muls(vi, p1, t.alphaReal, rows);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Sub(p0, p2, p3, rows);
            AscendC::Add(p1, vr, vi, rows);
            AscendC::PipeBarrier<PIPE_V>();
        }
        AscendC::Mul(vr, p0, diagonal, rows);
        AscendC::Mul(vi, p1, diagonal, rows);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Add(yr, yr, vr, rows);
        AscendC::Add(yi, yi, vi, rows);
        AscendC::PipeBarrier<PIPE_V>();
    }
    __aicore__ inline void ApplyMirror()
    {
        AscendC::Muls(p0, mr, t.alphaReal, rows);
        AscendC::Muls(p1, mi, t.alphaImag, rows);
        AscendC::Muls(p2, mr, t.alphaImag, rows);
        AscendC::Muls(p3, mi, t.alphaReal, rows);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Sub(vr, p0, p1, rows);
        AscendC::Add(vi, p2, p3, rows);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Add(yr, yr, vr, rows);
        AscendC::Add(yi, yi, vi, rows);
        AscendC::PipeBarrier<PIPE_V>();
    }
    __aicore__ inline void Store()
    {
        Sync<AscendC::HardEvent::V_S>();
        const uint64_t stride = t.incy < 0 ? -t.incy : t.incy;
        for (uint32_t i = 0; i < rows; ++i) {
            const uint32_t lane = t.incy < 0 ? rows - 1 - i : i;
            const uint32_t at = i * (stride == 1 ? 2 : 8);
            packed.SetValue(at, yr.GetValue(lane));
            packed.SetValue(at + 1, yi.GetValue(lane));
        }
        Sync<AscendC::HardEvent::S_MTE3>();
        const int64_t first = t.yStart + int64_t(t.incy < 0 ? start + rows - 1 : start) * t.incy;
        if (stride == 1) {
            AscendC::DataCopyPad(yGm[first * 2], packed, AscendC::DataCopyExtParams{1, rows * 8, 0, 0, 0});
        } else {
            for (uint32_t i = 0; i < rows; ++i)
                AscendC::DataCopyPad(
                    yGm[(first + i * stride) * 2], packed[i * 8], AscendC::DataCopyExtParams{1, 8, 0, 0, 0});
        }
        Sync<AscendC::HardEvent::MTE3_S>();
        Sync<AscendC::HardEvent::S_V>();
    }
    const ChpmvTilingData& t;
    uint32_t start = 0;
    uint32_t rows = 0;
    AscendC::TPipe* pipe_ = nullptr;
    AscendC::TBuf<AscendC::TPosition::VECCALC> matrixBuffer, xBuffer, scratch, broadcastBuffer;
    ChpmvPackedCache smallCache;
    AscendC::GlobalTensor<float> aGm, xGm, yGm;
    AscendC::LocalTensor<float> matrix, xCache, yr, yi, mr, mi, p0, p1, p2, p3, vr, vi, packed, broadcast, diagonal;
};

#include "chpmv_vector_broadcast_impl.h"

#include "chpmv_vector_run_impl.h"
