/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "kernel_operator.h"
#include "chpr2_kernel.h"

using namespace AscendC;
namespace {
constexpr uint32_t WIDTH = CHPR2_TILE * 2;
template <HardEvent EVENT>
__aicore__ inline __attribute__((always_inline)) void Sync()
{
    SetFlag<EVENT>(0);
    WaitFlag<EVENT>(0);
}
template <
    bool UPPER, uint32_t PHASES = 1, bool FUSED = true, bool BATCHED = false, uint32_t BATCH_WIDTH = 4,
    bool UNIT_ALPHA = false, uint32_t TILE = CHPR2_TILE, bool ROW_TILED = false>
class Chpr2Kernel {
    static constexpr uint32_t WIDTH = TILE * 2;
    static constexpr bool STREAM_COLUMNS =
        BATCHED && ((BATCH_WIDTH == 8 && !FUSED) || (!UPPER && PHASES == 4 && BATCH_WIDTH == 4 && FUSED));
    static constexpr bool SHIFT_AP = BATCHED && BATCH_WIDTH == 8 && !FUSED && !UPPER;
    static constexpr uint32_t AP_COLUMNS = SHIFT_AP ? 2 * BATCH_WIDTH : BATCH_WIDTH;

public:
    __aicore__ inline __attribute__((always_inline)) explicit Chpr2Kernel(const Chpr2TilingData& data) : t(data) {}
    __aicore__ inline __attribute__((always_inline)) void Init(GM_ADDR x, GM_ADDR y, GM_ADDR ap)
    {
        xGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(x));
        yGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(y));
        aGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(ap));
        phaseFloats = ROW_TILED ? TILE * 2 : (PHASES > 1 || BATCHED) ? ((t.n + 31) & ~31U) * 2 : 2 * t.cacheElements;
        if constexpr (BATCHED) {
            InitBatchBuffers(phaseFloats * PHASES);
        } else if constexpr (ROW_TILED) {
            InitRowBuffers();
        } else {
            InitColumnBuffers(phaseFloats * PHASES);
        }
        if constexpr (BATCHED && (BATCH_WIDTH >= 8 || STREAM_COLUMNS)) {
            // Unit-stride short matrices: overlap the two input loads with
            // index initialization. These cache regions have no prior users.
            DataCopyPad(xc, xGm, {1, t.n * 8, 0, 0, 0}, {false, 0, 0, 0.0f});
            DataCopyPad(yc, yGm, {1, t.n * 8, 0, 0, 0}, {false, 0, 0, 0.0f});
            SetFlag<HardEvent::MTE2_V>(0);
        }
        const uint32_t indexCount = ((Min(t.n, TILE) * 2 + 63) / 64) * 64;
        CreateVecIndex(idx.ReinterpretCast<int32_t>(), 0, indexCount);
        PipeBarrier<PIPE_V>();
        // Adjacent complex components swap as (index + 1) on even lanes,
        // (index - 1) on odd lanes. Avoid the former parity calculation.
        Adds(swap.ReinterpretCast<int32_t>(), idx.ReinterpretCast<int32_t>(), 1, indexCount);
        PipeBarrier<PIPE_V>();
        uint64_t odd[2] = {0xAAAAAAAAAAAAAAAAULL, 0};
        Adds(swap.ReinterpretCast<int32_t>(), swap.ReinterpretCast<int32_t>(), -2, odd, indexCount / 64, {1, 1, 8, 8});
        PipeBarrier<PIPE_V>();
        ShiftLeft(swap, swap, 2U, indexCount);
        ShiftLeft(idx, idx, 2U, indexCount);
        PipeBarrier<PIPE_V>();
        cached = t.n;
    }
    __aicore__ inline __attribute__((always_inline)) void Run()
    {
        // Each core scans the logical inputs before writing its own packed interval.
        for (uint32_t begin = 0; begin < t.n; begin += cacheCount) {
            LoadInputs(begin);
            if (NeedsRowOrder()) {
                RunRowOrder();
                return;
            }
        }
        if constexpr (ROW_TILED) {
            RunRows();
            return;
        }
        if constexpr (BATCHED) {
            if constexpr (STREAM_COLUMNS)
                RunShort();
            else
                RunBatch();
            return;
        }
        RunPacked();
    }

private:
    struct Column {
        float xr;
        float xi;
        float yr;
        float yi;
        float c1r;
        float c1i;
        float c2r;
        float c2i;
        bool active;
    };

    __aicore__ inline __attribute__((always_inline)) void InitBatchBuffers(uint32_t cacheFloats)
    {
        pipe.InitBuffer(buffer, (4 * cacheFloats + (AP_COLUMNS + 2) * phaseFloats + 2 * WIDTH) * sizeof(float));
        mem = buffer.Get<float>();
        View(xc, mem, 0, cacheFloats);
        View(yc, mem, cacheFloats * 4, cacheFloats);
        View(ixc, mem, 2 * cacheFloats * 4, cacheFloats);
        View(iyc, mem, 3 * cacheFloats * 4, cacheFloats);
        View(a, mem, 4 * cacheFloats * 4, BATCH_WIDTH * phaseFloats);
        if constexpr (SHIFT_AP) {
            View(v, mem, (4 * cacheFloats + BATCH_WIDTH * phaseFloats) * 4, BATCH_WIDTH * phaseFloats);
        }
        View(u, mem, (4 * cacheFloats + AP_COLUMNS * phaseFloats) * 4, phaseFloats);
        View(tmp, mem, (4 * cacheFloats + (AP_COLUMNS + 1) * phaseFloats) * 4, phaseFloats);
        View(idx, mem, (4 * cacheFloats + (AP_COLUMNS + 2) * phaseFloats) * 4, WIDTH);
        View(swap, mem, (4 * cacheFloats + (AP_COLUMNS + 2) * phaseFloats + WIDTH) * 4, WIDTH);
    }

    __aicore__ inline __attribute__((always_inline)) void InitRowBuffers()
    {
        static_assert(FUSED && PHASES == 1 && !BATCHED, "compact row layout");
        pipe.InitBuffer(buffer, (UPPER ? 11 : 13) * WIDTH * sizeof(float));
        mem = buffer.Get<float>();
        View(xc, mem, 0, WIDTH);
        View(yc, mem, WIDTH * 4, WIDTH);
        View(ixc, mem, 2 * WIDTH * 4, WIDTH);
        View(iyc, mem, 3 * WIDTH * 4, WIDTH);
        View(a, mem, 4 * WIDTH * 4, 2 * WIDTH);
        View(u, mem, 6 * WIDTH * 4, WIDTH);
        View(v, mem, 7 * WIDTH * 4, WIDTH);
        View(xv, mem, 8 * WIDTH * 4, WIDTH);
        View(idx, mem, 9 * WIDTH * 4, WIDTH);
        View(swap, mem, 10 * WIDTH * 4, WIDTH);
        if constexpr (!UPPER)
            View(tmp, mem, 11 * WIDTH * 4, 2 * WIDTH);
    }

    __aicore__ inline __attribute__((always_inline)) void InitColumnBuffers(uint32_t cacheFloats)
    {
        pipe.InitBuffer(buffer, (4 * cacheFloats + 11 * WIDTH) * sizeof(float));
        mem = buffer.Get<float>();
        View(xc, mem, 0, cacheFloats);
        View(yc, mem, cacheFloats * 4, cacheFloats);
        View(ixc, mem, 2 * cacheFloats * 4, cacheFloats);
        View(iyc, mem, 3 * cacheFloats * 4, cacheFloats);
        View(a, mem, (4 * cacheFloats) * 4, 2 * WIDTH);
        View(u, mem, (4 * cacheFloats + 2 * WIDTH) * 4, WIDTH);
        View(v, mem, (4 * cacheFloats + 3 * WIDTH) * 4, WIDTH);
        View(tmp, mem, (4 * cacheFloats + 4 * WIDTH) * 4, WIDTH);
        View(xv, mem, (4 * cacheFloats + 5 * WIDTH) * 4, WIDTH);
        View(ixv, mem, (4 * cacheFloats + 6 * WIDTH) * 4, WIDTH);
        View(yv, mem, (4 * cacheFloats + 7 * WIDTH) * 4, WIDTH);
        View(iyv, mem, (4 * cacheFloats + 8 * WIDTH) * 4, WIDTH);
        View(idx, mem, (4 * cacheFloats + 9 * WIDTH) * 4, WIDTH);
        View(swap, mem, (4 * cacheFloats + 10 * WIDTH) * 4, WIDTH);
    }

    template <bool CHECK_BITS = false>
    __aicore__ inline __attribute__((always_inline)) Column ReadColumnData(uint32_t col)
    {
        Column c;
        ReadColumn(xGm, xc, t.xStart, t.incx, col, c.xr, c.xi);
        ReadColumn(yGm, yc, t.yStart, t.incy, col, c.yr, c.yi);
        const float ar = UNIT_ALPHA ? 1.0f : t.alphaReal;
        const float ai = UNIT_ALPHA ? 0.0f : t.alphaImag;
        // Preserve exact zero products for the special-value cases.
        ColumnCoefficients(c.xr, c.xi, c.yr, c.yi, ar, ai, c.c1r, c.c1i, c.c2r, c.c2i);
        if constexpr (CHECK_BITS) {
            c.active = ((Bits(c.xr) | Bits(c.xi) | Bits(c.yr) | Bits(c.yi)) & 0x7fffffffU) != 0;
        } else {
            c.active = c.xr != 0.0f || c.xi != 0.0f || c.yr != 0.0f || c.yi != 0.0f;
        }
        return c;
    }

    __aicore__ inline __attribute__((always_inline)) float DiagonalDelta(const Column& c)
    {
        return RealProduct(c.xr, c.xi, c.c1r, c.c1i) + RealProduct(c.yr, c.yi, c.c2r, c.c2i);
    }

    __aicore__ inline __attribute__((always_inline)) uint32_t FirstPackedColumn(uint32_t firstCol, uint64_t p)
    {
        uint32_t lo = t.n <= 256 ? firstCol : 0;
        uint32_t hi = t.n <= 256 ? firstCol + 1 : t.n;
        if (t.n <= 256) {
            while (lo + 1 < t.n && Base(lo + 1) <= p)
                ++lo;
        }
        while (lo + 1 < hi) {
            uint32_t mid = lo + (hi - lo) / 2;
            if (Base(mid) <= p)
                lo = mid;
            else
                hi = mid;
        }
        return lo;
    }

    __aicore__ inline __attribute__((always_inline)) void RunPacked()
    {
        const uint32_t firstCol = Boundary(GetBlockIdx());
        const uint32_t endCol = Boundary(GetBlockIdx() + 1);
        uint64_t p = Min((Base(firstCol) + 3) & ~uint64_t(3), t.packedLength);
        uint64_t end = Min((Base(endCol) + 3) & ~uint64_t(3), t.packedLength);
        if (p >= end)
            return;
        uint32_t col = FirstPackedColumn(firstCol, p);
        if (cacheCount == t.n) {
            TransformCache();
        } else {
            LoadCache(UPPER ? 0 : col / t.cacheElements * t.cacheElements);
        }
        uint32_t slot = 0;
        SetFlag<HardEvent::MTE3_MTE2>(0);
        SetFlag<HardEvent::MTE3_MTE2>(1);
        while (p < end) {
            const uint64_t base = Base(col);
            uint32_t row = static_cast<uint32_t>(p - base) + (UPPER ? 0 : col);
            const Column c = ReadColumnData(col);
            const uint64_t colEnd = Min(Base(col + 1), end);
            while (p < colEnd) {
                if (row < cached || row >= cached + cacheCount) {
                    LoadCache(row / t.cacheElements * t.cacheElements);
                }
                const uint32_t count =
                    Min(static_cast<uint32_t>(Min(uint64_t(TILE), colEnd - p)), cached + cacheCount - row);
                UpdatePackedTile(p, row, col, count, slot, c);
                slot ^= 1;
                p += count;
                row += count;
            }
            ++col;
        }
        WaitFlag<HardEvent::MTE3_MTE2>(0);
        WaitFlag<HardEvent::MTE3_MTE2>(1);
    }

    __aicore__ inline __attribute__((always_inline)) void AccumulateCached(
        const LocalTensor<float>& acc, uint32_t row, uint32_t count, const Column& c)
    {
        const uint32_t elementOffset = (row - cached) * 2;
        const uint32_t phase = (row - cached) & 3U;
        if (phase < PHASES) {
            const uint32_t off = phase * phaseFloats + elementOffset - phase * 2;
            Product(u, xc[off], ixc[off], c.c1r, c.c1i, count * 2);
            Product(v, yc[off], iyc[off], c.c2r, c.c2i, count * 2);
        } else {
            uint32_t off = elementOffset * sizeof(float);
            Gather(xv, xc, idx, off, count * 2);
            Gather(ixv, ixc, idx, off, count * 2);
            Gather(yv, yc, idx, off, count * 2);
            Gather(iyv, iyc, idx, off, count * 2);
            PipeBarrier<PIPE_V>();
            Product(u, xv, ixv, c.c1r, c.c1i, count * 2);
            Product(v, yv, iyv, c.c2r, c.c2i, count * 2);
        }
        Add(acc, acc, u, count * 2);
        PipeBarrier<PIPE_V>();
        Add(acc, acc, v, count * 2);
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline __attribute__((always_inline)) void UpdatePackedTile(
        uint64_t p, uint32_t row, uint32_t col, uint32_t count, uint32_t slot, const Column& c)
    {
        WaitFlag<HardEvent::MTE3_MTE2>(slot);
        auto acc = a[slot * WIDTH];
        DataCopyPad(acc, aGm[p * 2], {1, count * 8, 0, 0, 0}, {false, 0, 0, 0.0f});
        Sync<HardEvent::MTE2_V>();
        bool diagonal = row <= col && col < row + count;
        uint32_t d = (col - row) * 2;
        float diag = 0.0f;
        if (diagonal) {
            Sync<HardEvent::V_S>();
            Sync<HardEvent::MTE2_S>();
            diag = acc.GetValue(d);
            if (c.active) {
                diag += DiagonalDelta(c);
            }
        }
        // Finish scalar reads of AP before vector writes reuse it.
        if (diagonal)
            Sync<HardEvent::S_V>();
        if (c.active) {
            AccumulateCached(acc, row, count, c);
        }
        if (diagonal) {
            Sync<HardEvent::V_S>();
            acc.SetValue(d, diag);
            acc.SetValue(d + 1, 0.0f);
            Sync<HardEvent::S_MTE3>();
        } else {
            Sync<HardEvent::V_MTE3>();
        }
        DataCopyPad(aGm[p * 2], acc, {1, count * 8, 0, 0, 0});
        SetFlag<HardEvent::MTE3_MTE2>(slot);
    }

    __aicore__ inline __attribute__((always_inline)) void RowProduct(
        const LocalTensor<float>& out, const LocalTensor<float>& z, const LocalTensor<float>& iz, uint32_t row,
        uint32_t count, float real, float imag)
    {
        const uint32_t prefix = row & 3U;
        const uint32_t aligned = (row - prefix) * 2;
        if (prefix == 0) {
            Product(out, z[aligned], iz[aligned], real, imag, count * 2);
        } else {
            Product(xv, z[aligned], iz[aligned], real, imag, (count + prefix) * 2);
            Gather(out, xv, idx, prefix * 8, count * 2);
            PipeBarrier<PIPE_V>();
        }
    }
    __aicore__ inline __attribute__((always_inline)) uint32_t RowGroup(uint32_t round, uint32_t cores)
    {
        const uint32_t rank = (round & 1U) ? cores - 1U - GetBlockIdx() : GetBlockIdx();
        return round * cores + rank;
    }

    __aicore__ inline __attribute__((always_inline)) bool HasRowWork(
        uint32_t rowBegin, uint32_t rowEnd, uint32_t cores, uint32_t groups)
    {
        for (uint32_t round = 0; round * cores < groups; ++round) {
            const uint32_t group = RowGroup(round, cores);
            if (group >= groups)
                continue;
            const uint32_t first = group * 8U;
            const uint32_t last = Min(first + 8U, t.n);
            if (UPPER ? last > rowBegin : first < rowEnd) {
                return true;
            }
        }
        return false;
    }

    __aicore__ inline __attribute__((always_inline)) void RunRows()
    {
        // Eight adjacent columns have 32-byte-aligned packed boundaries.
        // Mirrored rounds pair short and long column groups across the AIVs.
        const uint32_t cores = GetBlockNum();
        const uint32_t groups = (t.n + 7U) / 8U;
        uint32_t slot = 0;
        SetFlag<HardEvent::MTE3_MTE2>(0);
        SetFlag<HardEvent::MTE3_MTE2>(1);
        uint32_t nextRow = UPPER ? 0U : t.n;
        while (UPPER ? nextRow < t.n : nextRow != 0U) {
            const uint32_t rowBegin = UPPER ? nextRow : (nextRow > TILE ? ((nextRow - TILE + 3U) & ~3U) : 0U);
            const uint32_t rowEnd = UPPER ? Min(rowBegin + TILE, t.n) : nextRow;
            nextRow = UPPER ? rowEnd : rowBegin;
            if (!HasRowWork(rowBegin, rowEnd, cores, groups)) {
                continue;
            }
            LoadCache(rowBegin, rowEnd - rowBegin);
            for (uint32_t round = 0; round * cores < groups; ++round) {
                const uint32_t group = RowGroup(round, cores);
                if (group >= groups)
                    continue;
                const uint32_t first = group * 8U;
                const uint32_t last = Min(first + 8U, t.n);
                for (uint32_t col = first; col < last; ++col) {
                    UpdateRowColumn(rowBegin, rowEnd, col, slot);
                }
            }
        }
        WaitFlag<HardEvent::MTE3_MTE2>(0);
        WaitFlag<HardEvent::MTE3_MTE2>(1);
    }

    __aicore__ inline __attribute__((always_inline)) void UpdateRowColumn(
        uint32_t rowBegin, uint32_t rowEnd, uint32_t col, uint32_t& slot)
    {
        const uint32_t begin = UPPER ? rowBegin : (rowBegin > col ? rowBegin : col);
        const uint32_t end = UPPER ? Min(rowEnd, col + 1U) : rowEnd;
        if (begin >= end)
            return;
        const uint32_t count = end - begin;
        const uint64_t address = Base(col) + begin - (UPPER ? 0U : col);
        const Column c = ReadColumnData(col);
        if constexpr (!UPPER) {
            const uint32_t prefix = (begin - rowBegin) & 3U;
            if (c.active && prefix != 0U) {
                UpdatePaddedRow(address, begin - rowBegin, count, prefix, slot, c);
                slot ^= 1U;
                return;
            }
        }
        UpdateAlignedRow(address, begin - rowBegin, count, col - begin, begin <= col && col < end, slot, c);
        slot ^= 1U;
    }

    __aicore__ inline __attribute__((always_inline)) void UpdatePaddedRow(
        uint64_t address, uint32_t rowOffset, uint32_t count, uint32_t prefix, uint32_t slot, const Column& c)
    {
        // A misaligned lower segment starts at its diagonal.
        // Pad AP to the aligned input window and gather the final sum once.
        WaitFlag<HardEvent::MTE3_MTE2>(slot);
        auto acc = a[slot * WIDTH];
        auto output = tmp[slot * WIDTH];
        DataCopyPad(
            acc, aGm[address * 2U], {1, count * 8U, 0, 0, 0}, {true, static_cast<uint8_t>(prefix * 2U), 0, 0.0f});
        Sync<HardEvent::MTE2_S>();
        const float diagonal = acc.GetValue(prefix * 2U) + (DiagonalDelta(c));
        Sync<HardEvent::S_V>();
        const uint32_t aligned = (rowOffset - prefix) * 2U;
        const uint32_t span = (count + prefix) * 2U;
        Product(u, xc[aligned], ixc[aligned], c.c1r, c.c1i, span);
        Product(v, yc[aligned], iyc[aligned], c.c2r, c.c2i, span);
        Sync<HardEvent::MTE2_V>();
        Add(acc, acc, u, span);
        PipeBarrier<PIPE_V>();
        Add(acc, acc, v, span);
        PipeBarrier<PIPE_V>();
        Sync<HardEvent::V_S>();
        acc.SetValue(prefix * 2U, diagonal);
        acc.SetValue(prefix * 2U + 1U, 0.0f);
        Sync<HardEvent::S_V>();
        Gather(output, acc, idx, prefix * 8U, count * 2U);
        PipeBarrier<PIPE_V>();
        Sync<HardEvent::V_MTE3>();
        DataCopyPad(aGm[address * 2U], output, {1, count * 8U, 0, 0, 0});
        SetFlag<HardEvent::MTE3_MTE2>(slot);
    }

    __aicore__ inline __attribute__((always_inline)) void UpdateAlignedRow(
        uint64_t address, uint32_t rowOffset, uint32_t count, uint32_t diagonalOffset, bool diagonal, uint32_t slot,
        const Column& c)
    {
        WaitFlag<HardEvent::MTE3_MTE2>(slot);
        auto acc = a[slot * WIDTH];
        DataCopyPad(acc, aGm[address * 2], {1, count * 8, 0, 0, 0}, {false, 0, 0, 0.0f});
        const uint32_t d = diagonalOffset * 2;
        float diag = 0.0f;
        if (diagonal) {
            Sync<HardEvent::MTE2_S>();
            diag = acc.GetValue(d);
            if (c.active)
                diag += DiagonalDelta(c);
            Sync<HardEvent::S_V>();
        }
        if (c.active) {
            RowProduct(u, xc, ixc, rowOffset, count, c.c1r, c.c1i);
            RowProduct(v, yc, iyc, rowOffset, count, c.c2r, c.c2i);
        }
        Sync<HardEvent::MTE2_V>();
        if (c.active) {
            Add(acc, acc, u, count * 2);
            PipeBarrier<PIPE_V>();
            Add(acc, acc, v, count * 2);
            PipeBarrier<PIPE_V>();
        }
        if (diagonal) {
            Sync<HardEvent::V_S>();
            acc.SetValue(d, diag);
            acc.SetValue(d + 1U, 0.0f);
            Sync<HardEvent::S_MTE3>();
        }
        Sync<HardEvent::V_MTE3>();
        DataCopyPad(aGm[address * 2], acc, {1, count * 8, 0, 0, 0});
        SetFlag<HardEvent::MTE3_MTE2>(slot);
    }

    __aicore__ inline __attribute__((always_inline)) uint32_t Bits(float value)
    {
        union {
            float value;
            uint32_t bits;
        } representation{value};
        return representation.bits;
    }
    __aicore__ inline bool NeedsRowOrder()
    {
        // Below 2^40 the three factors cannot overflow FP32, including both complex additions.
        constexpr uint32_t exponentMask = 0x7f800000U;
        constexpr uint32_t largeExponent = 0x53800000U;
        if ((Bits(t.alphaReal) & exponentMask) >= largeExponent ||
            (Bits(t.alphaImag) & exponentMask) >= largeExponent) {
            return true;
        }
        // Scan the loaded vectors before TransformCache reuses ixc/iyc. Masking the exponent
        // maps every NaN to +Inf so it cannot be lost by a floating-point max reduction.
        constexpr uint32_t lanes = 64;
        const uint32_t count = 2 * cacheCount;
        const uint32_t groups = (count + lanes - 1) / lanes;
        if (count % lanes != 0) {
            Duplicate(ixc[count / lanes * lanes], 0.0f, lanes);
        }
        Duplicate(iyc.ReinterpretCast<uint32_t>(), exponentMask, count);
        PipeBarrier<PIPE_V>();
        auto mask = iyc.ReinterpretCast<uint16_t>();
        And(ixc.ReinterpretCast<uint16_t>(), xc.ReinterpretCast<uint16_t>(), mask, count * 2);
        And(mask, yc.ReinterpretCast<uint16_t>(), mask, count * 2);
        PipeBarrier<PIPE_V>();
        Max(ixc, ixc, iyc, count);
        PipeBarrier<PIPE_V>();
        WholeReduceMax(a, ixc, uint64_t(lanes), groups, 1U, 1U, 8U, ReduceOrder::ORDER_ONLY_VALUE);
        PipeBarrier<PIPE_V>();
        // The largest cache holds 4096 complex values, hence at most two groups of 64 maxima.
        auto maxima = a[128];
        WholeReduceMax(maxima, a, uint64_t(Min(groups, lanes)), 1U, 1U, 1U, 8U, ReduceOrder::ORDER_ONLY_VALUE);
        if (groups > lanes) {
            WholeReduceMax(
                maxima[8], a[lanes], uint64_t(groups - lanes), 1U, 1U, 1U, 8U, ReduceOrder::ORDER_ONLY_VALUE);
        }
        PipeBarrier<PIPE_ALL>();
        return Bits(maxima.GetValue(0)) >= largeExponent ||
               (groups > lanes && Bits(maxima.GetValue(8)) >= largeExponent);
    }

    struct ScalarComplex {
        float real;
        float imag;
    };

    __aicore__ inline ScalarComplex Multiply(ScalarComplex x, ScalarComplex y)
    {
        return {RealProduct(x.real, x.imag, y.real, y.imag), RealProduct(x.real, -x.imag, y.imag, y.real)};
    }

    __aicore__ inline ScalarComplex OrderedInput(
        const GlobalTensor<float>& gm, const LocalTensor<float>& cache, int64_t start, int64_t inc, uint32_t index)
    {
        ScalarComplex value;
        ReadColumn(gm, cache, start, inc, index, value.real, value.imag);
        return value;
    }

    __aicore__ inline void RunRowOrder()
    {
        // cuBLAS scales the row first. Folding alpha into the column or skipping a zero
        // column changes which components become NaN when the other operand is infinite.
        const ScalarComplex alpha{t.alphaReal, t.alphaImag};
        const ScalarComplex conjAlpha{t.alphaReal, -t.alphaImag};
        constexpr uint32_t tile = 64;
        for (uint64_t begin = uint64_t(GetBlockIdx()) * tile; begin < t.packedLength;
             begin += uint64_t(GetBlockNum()) * tile) {
            const uint32_t count = static_cast<uint32_t>(Min(uint64_t(tile), t.packedLength - begin));
            DataCopyPad(a, aGm[2 * begin], {1, count * 8, 0, 0, 0}, {false, 0, 0, 0.0f});
            PipeBarrier<PIPE_ALL>();
            uint32_t col = FirstPackedColumn(0, begin);
            for (uint32_t k = 0; k < count; ++col) {
                const auto xj = OrderedInput(xGm, xc, t.xStart, t.incx, col);
                const auto yj = OrderedInput(yGm, yc, t.yStart, t.incy, col);
                const uint64_t base = Base(col);
                const uint64_t end = Base(col + 1);
                for (; k < count && begin + k < end; ++k) {
                    const uint32_t row = static_cast<uint32_t>(begin + k - base) + (UPPER ? 0U : col);
                    const auto ax = Multiply(alpha, OrderedInput(xGm, xc, t.xStart, t.incx, row));
                    const auto ay = Multiply(conjAlpha, OrderedInput(yGm, yc, t.yStart, t.incy, row));
                    const auto first = Multiply(ax, {yj.real, -yj.imag});
                    const auto second = Multiply(ay, {xj.real, -xj.imag});
                    a.SetValue(2 * k, (a.GetValue(2 * k) + first.real) + second.real);
                    a.SetValue(2 * k + 1, row == col ? 0.0f : (a.GetValue(2 * k + 1) + first.imag) + second.imag);
                }
            }
            PipeBarrier<PIPE_ALL>();
            DataCopyPad(aGm[2 * begin], a, {1, count * 8, 0, 0, 0});
            PipeBarrier<PIPE_ALL>();
        }
    }

    __aicore__ inline __attribute__((always_inline)) float RealProduct(float r, float i, float tr, float ti)
    {
#pragma clang fp contract(off)
        // Materialize both FP32 products before the subtraction, just as the
        // vector path and Netlib do, even after inlining this scalar helper.
        const volatile float real = r * tr;
        const volatile float imag = i * ti;
        return real - imag;
    }
    __aicore__ inline __attribute__((always_inline)) void ColumnCoefficients(
        float xr, float xi, float yr, float yi, float ar, float ai, float& c1r, float& c1i, float& c2r, float& c2i)
    {
        if (ar == 1.0f && ai == 0.0f) {
            // These multiplications are exact for finite values. Retain the
            // zero products for the original signed-zero and Inf/NaN rules.
            c1r = ar * yr + ai * yi;
            c1i = ai * yr - ar * yi;
            c2r = ar * xr - ai * xi;
            c2i = -(ar * xi + ai * xr);
        } else {
            c1r = RealProduct(ar, -ai, yr, yi);
            c1i = RealProduct(ai, ar, yr, yi);
            c2r = RealProduct(ar, ai, xr, xi);
            c2i = -RealProduct(ar, -ai, xi, xr);
        }
    }
    template <typename T>
    __aicore__ inline __attribute__((always_inline)) void View(
        LocalTensor<T>& dst, const LocalTensor<float>& source, uint32_t byteOffset, uint32_t count)
    {
        // Materialize descriptor fields for instrumented device code as well.
        volatile TBuffAddr* address = &dst.address_;
        address->dataLen = count * sizeof(T);
        address->bufferAddr = source.address_.bufferAddr + byteOffset;
        address->bufferHandle = source.address_.bufferHandle;
        address->logicPos = static_cast<uint8_t>(TPosition::VECCALC);
        dst.SetShapeInfo(ShapeInfo{});
    }
    template <typename T>
    __aicore__ inline __attribute__((always_inline)) T Min(T x, T y)
    {
        return x < y ? x : y;
    }
    __aicore__ inline __attribute__((always_inline)) uint64_t Base(uint32_t col)
    {
        if constexpr (UPPER)
            return uint64_t(col) * (uint64_t(col) + 1) / 2;
        return uint64_t(col) * (2ULL * t.n - col + 1) / 2;
    }
    __aicore__ inline __attribute__((always_inline)) uint32_t Boundary(uint32_t block)
    {
        const uint32_t blocks = GetBlockNum();
        if (blocks == 0) {
            return 0;
        }
        if (t.n <= 256) {
            // Keep the column-count difference within one, assigning the
            // extra columns to the shorter end of the triangular matrix.
            if constexpr (UPPER) {
                return t.shortColumns * block + Min(block, t.shortRemainder);
            } else {
                const uint32_t extraStart = blocks - t.shortRemainder;
                return t.shortColumns * block + (block > extraStart ? block - extraStart : 0);
            }
        }
        // Model ceil(columnLength / TILE): packed work plus half a tile per column.
        // This balances both memory volume and the fixed column setup/sync cost.
        const uint64_t weight = TILE / 2;
        const uint64_t total = t.packedLength + weight * t.n;
        const uint64_t target = total / blocks * block + total % blocks * block / blocks;
        uint32_t lo = 0;
        uint32_t hi = t.n;
        while (lo < hi) {
            uint32_t mid = lo + (hi - lo + 1) / 2;
            if (Base(mid) + weight * mid <= target)
                lo = mid;
            else
                hi = mid - 1;
        }
        return lo;
    }
    __aicore__ inline __attribute__((always_inline)) void ReadColumn(
        const GlobalTensor<float>& gm, const LocalTensor<float>& cache, int64_t start, int64_t inc, uint32_t col,
        float& r, float& i)
    {
        if (col >= cached && col < cached + cacheCount) {
            r = cache.GetValue((col - cached) * 2);
            i = cache.GetValue((col - cached) * 2 + 1);
        } else {
            uint64_t off = uint64_t(start + int64_t(col) * inc) * 2;
            r = gm.GetValue(off);
            i = gm.GetValue(off + 1);
        }
    }
    __aicore__ inline __attribute__((always_inline)) void LoadVector(
        const LocalTensor<float>& dst, const GlobalTensor<float>& src, int64_t start, int64_t inc)
    {
        if (inc == 1) {
            DataCopyPad(dst, src[uint64_t(cached) * 2], {1, cacheCount * 8, 0, 0, 0}, {false, 0, 0, 0.0f});
            Sync<HardEvent::MTE2_V>();
            return;
        }
        if constexpr (!ROW_TILED && !BATCHED) {
            const uint64_t step = inc < 0 ? -inc : inc;
            if (step != 0 && step <= 0x20000000ULL) {
                LoadStridedVector(dst, src, start, inc, step);
                return;
            }
        }
        for (uint32_t k = 0; k < cacheCount; ++k) {
            uint64_t off = uint64_t(start + int64_t(cached + k) * inc) * 2;
            dst.SetValue(2 * k, src.GetValue(off));
            dst.SetValue(2 * k + 1, src.GetValue(off + 1));
        }
        Sync<HardEvent::S_V>();
    }

    __aicore__ inline __attribute__((always_inline)) void LoadStridedVector(
        const LocalTensor<float>& dst, const GlobalTensor<float>& src, int64_t start, int64_t inc, uint64_t step)
    {
        if (step == 0) {
            return;
        }
        // Small strides use a contiguous physical window; larger strides
        // use one 32-byte UB block per complex. Gather compacts or
        // reverses the loaded values into the logical input cache.
        // Reuse four consecutive work tiles; AP slots stay separate.
        LocalTensor<float> raw;
        View(raw, u, 0, 4 * WIDTH);
        auto offsets = ixv.ReinterpretCast<uint32_t>();
        const bool contiguousWindow = step <= 32;
        const uint32_t chunk = contiguousWindow ? Min(TILE, static_cast<uint32_t>(4 * TILE / step) & ~3U) : TILE;
        const uint32_t gatherStep = contiguousWindow ? static_cast<uint32_t>(step) : 4U;
        for (uint32_t k = 0; k < cacheCount; k += chunk) {
            const uint32_t count = Min(chunk, cacheCount - k);
            const uint32_t floats = count * 2;
            const uint32_t first = cached + k + (inc < 0 ? count - 1 : 0);
            const uint64_t address = uint64_t(start + int64_t(first) * inc) * 2;
            if (contiguousWindow) {
                DataCopyPad(
                    raw, src[address], {1, static_cast<uint32_t>(((count - 1) * step + 1) * 8), 0, 0, 0},
                    {false, 0, 0, 0.0f});
            } else {
                DataCopyPad(
                    raw, src[address], {static_cast<uint16_t>(count), 8, static_cast<uint32_t>((step - 1) * 8), 0, 0},
                    {true, 0, 6, 0.0f});
            }
            SetGatherOffsets(offsets, gatherStep, inc < 0, count);
            Sync<HardEvent::MTE2_V>();
            Gather(dst[k * 2], raw, offsets, 0, floats);
            Sync<HardEvent::V_MTE2>();
        }
    }

    __aicore__ inline __attribute__((always_inline)) void SetGatherOffsets(
        const LocalTensor<uint32_t>& offsets, uint32_t gatherStep, bool reversed, uint32_t count)
    {
        const uint32_t floats = count * 2;
        Muls(
            offsets.ReinterpretCast<int32_t>(), idx.ReinterpretCast<int32_t>(), static_cast<int32_t>(gatherStep),
            floats);
        PipeBarrier<PIPE_V>();
        if (reversed) {
            Duplicate(yv.ReinterpretCast<int32_t>(), static_cast<int32_t>((count - 1) * gatherStep * 8), floats);
            PipeBarrier<PIPE_V>();
            Sub(offsets.ReinterpretCast<int32_t>(), yv.ReinterpretCast<int32_t>(), offsets.ReinterpretCast<int32_t>(),
                floats);
            PipeBarrier<PIPE_V>();
        }
        uint64_t odd[2] = {0xAAAAAAAAAAAAAAAAULL, 0};
        const int32_t correction =
            reversed ? 4 + 4 * static_cast<int32_t>(gatherStep) : 4 - 4 * static_cast<int32_t>(gatherStep);
        const uint32_t full = floats / 64;
        const uint32_t tail = floats % 64;
        if (full) {
            Adds(
                offsets.ReinterpretCast<int32_t>(), offsets.ReinterpretCast<int32_t>(), correction, odd, full,
                {1, 1, 8, 8});
        }
        if (tail) {
            odd[0] &= (1ULL << tail) - 1;
            Adds(
                offsets.ReinterpretCast<int32_t>()[full * 64], offsets.ReinterpretCast<int32_t>()[full * 64],
                correction, odd, 1, {1, 1, 8, 8});
        }
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline __attribute__((always_inline)) void LoadInputs(uint32_t begin, uint32_t limit = 0xffffffffU)
    {
        cached = begin;
        cacheCount = Min(Min(ROW_TILED ? TILE : t.cacheElements, t.n - begin), limit);
        if constexpr (BATCHED && (BATCH_WIDTH >= 8 || STREAM_COLUMNS)) {
            WaitFlag<HardEvent::MTE2_V>(0);
            Sync<HardEvent::MTE2_S>();
        } else {
            Sync<HardEvent::V_MTE2>();
            LoadVector(xc, xGm, t.xStart, t.incx);
            LoadVector(yc, yGm, t.yStart, t.incy);
            Sync<HardEvent::MTE2_S>();
        }
    }
    __aicore__ inline __attribute__((always_inline)) void LoadCache(uint32_t begin, uint32_t limit = 0xffffffffU)
    {
        LoadInputs(begin, limit);
        TransformCache();
    }
    __aicore__ inline __attribute__((always_inline)) void TransformCache()
    {
        for (uint32_t k = 0; k < cacheCount; k += TILE) {
            uint32_t cnt = Min(TILE, cacheCount - k) * 2;
            Gather(ixc[k * 2], xc, swap, k * 8, cnt);
            Gather(iyc[k * 2], yc, swap, k * 8, cnt);
            PipeBarrier<PIPE_V>();
            uint64_t mask[2] = {0x5555555555555555ULL, 0};
            uint32_t full = cnt / 64;
            uint32_t tail = cnt % 64;
            if (full) {
                Muls(ixc[k * 2], ixc[k * 2], -1.0f, mask, full, {1, 1, 8, 8});
                Muls(iyc[k * 2], iyc[k * 2], -1.0f, mask, full, {1, 1, 8, 8});
            }
            if (tail) {
                mask[0] &= (1ULL << tail) - 1;
                Muls(ixc[k * 2 + full * 64], ixc[k * 2 + full * 64], -1.0f, mask, 1, {1, 1, 8, 8});
                Muls(iyc[k * 2 + full * 64], iyc[k * 2 + full * 64], -1.0f, mask, 1, {1, 1, 8, 8});
            }
            PipeBarrier<PIPE_V>();
        }
        if constexpr (PHASES > 1) {
            for (uint32_t phase = 1; phase < PHASES; ++phase) {
                for (uint32_t k = 0; k < cacheCount - phase; k += TILE) {
                    const uint32_t count = Min(TILE, cacheCount - phase - k) * 2;
                    const uint32_t dest = phase * phaseFloats + k * 2;
                    const uint32_t offset = (k + phase) * 8;
                    Gather(xc[dest], xc, idx, offset, count);
                    Gather(ixc[dest], ixc, idx, offset, count);
                    Gather(yc[dest], yc, idx, offset, count);
                    Gather(iyc[dest], iyc, idx, offset, count);
                    PipeBarrier<PIPE_V>();
                }
            }
        }
        Sync<HardEvent::V_S>();
    }
    __aicore__ inline __attribute__((always_inline)) void Product(
        const LocalTensor<float>& out, const LocalTensor<float>& z, const LocalTensor<float>& iz, float real,
        float imag, uint32_t count)
    {
        Muls(out, z, real, count);
        PipeBarrier<PIPE_V>();
        if constexpr (FUSED || (BATCHED && BATCH_WIDTH == 8)) {
            Axpy(out, iz, imag, count);
        } else {
            Muls(tmp, iz, imag, count);
            PipeBarrier<PIPE_V>();
            Add(out, out, tmp, count);
        }
        PipeBarrier<PIPE_V>();
    }
    template <bool OMIT_DIAGONAL = false>
    __aicore__ inline __attribute__((always_inline)) void BatchProduct(
        const LocalTensor<float>& acc, const LocalTensor<float>& z, const LocalTensor<float>& iz, uint32_t row,
        float real, float imag, uint32_t count, bool diagonal = false)
    {
        const uint32_t phase = row & 3U;
        if (phase < PHASES) {
            const uint32_t off = phase * phaseFloats + (row - phase) * 2;
            Product(u, z[off], iz[off], real, imag, count);
        } else {
            for (uint32_t k = 0; k < count; k += WIDTH) {
                const uint32_t span = Min(WIDTH, count - k);
                Gather(u[k], z, idx, row * 8 + k * 4, span);
                Gather(tmp[k], iz, idx, row * 8 + k * 4, span);
            }
            PipeBarrier<PIPE_V>();
            Muls(u, u, real, count);
            PipeBarrier<PIPE_V>();
            if constexpr (FUSED || (BATCHED && BATCH_WIDTH == 8)) {
                Axpy(u, tmp, imag, count);
            } else {
                Muls(tmp, tmp, imag, count);
                PipeBarrier<PIPE_V>();
                Add(u, u, tmp, count);
            }
            PipeBarrier<PIPE_V>();
        }
        if constexpr (!OMIT_DIAGONAL) {
            Add(acc, acc, u, count);
        } else if (!diagonal) {
            Add(acc, acc, u, count);
        } else if constexpr (UPPER) {
            if (count > 2)
                Add(acc, acc, u, count - 2);
        } else {
            const uint32_t first = Min(count, 64U);
            uint64_t mask[2] = {first < 64 ? (1ULL << first) - 1 : ~0ULL, 0};
            mask[0] &= ~3ULL;
            if (first > 2)
                Add(acc, acc, u, mask, 1, {1, 1, 1, 8, 8, 8});
            if (count > 64)
                Add(acc[64], acc[64], u[64], count - 64);
        }
        PipeBarrier<PIPE_V>();
    }
    __aicore__ inline __attribute__((always_inline)) void CountUpdate(
        const LocalTensor<float>& acc, uint32_t offset, uint32_t span, float c1r, float c1i, float c2r, float c2i)
    {
        // One counter mask covers the complete ordered rank-two update.
        // The original diagonal is saved separately and restored afterwards.
        SetMaskCount();
        SetVectorMask<float, MaskMode::COUNTER>(0U, span);
        Muls<float, false>(u, xc[offset], c1r, MASK_PLACEHOLDER, 1U, {1, 1, 8, 8});
        PipeBarrier<PIPE_V>();
        Axpy<float, float, false>(u, ixc[offset], c1i, MASK_PLACEHOLDER, 1U, {1, 1, 8, 8});
        PipeBarrier<PIPE_V>();
        Add<float, false>(acc, acc, u, MASK_PLACEHOLDER, 1U, {1, 1, 1, 8, 8, 8});
        PipeBarrier<PIPE_V>();
        Muls<float, false>(u, yc[offset], c2r, MASK_PLACEHOLDER, 1U, {1, 1, 8, 8});
        PipeBarrier<PIPE_V>();
        Axpy<float, float, false>(u, iyc[offset], c2i, MASK_PLACEHOLDER, 1U, {1, 1, 8, 8});
        PipeBarrier<PIPE_V>();
        Add<float, false>(acc, acc, u, MASK_PLACEHOLDER, 1U, {1, 1, 1, 8, 8, 8});
        PipeBarrier<PIPE_V>();
        SetMaskNorm();
        ResetMask();
    }
    __aicore__ inline __attribute__((always_inline)) uint32_t ShortBase(uint32_t col)
    {
        // Streaming batches are host-limited to n <= 2048; packed offsets fit uint32.
        return col * (UPPER ? col + 1 : 2 * t.n - col + 1) / 2;
    }
    struct ShortSegment {
        uint32_t start;
        uint32_t count;
        uint32_t row;
    };

    __aicore__ inline __attribute__((always_inline)) ShortSegment
    NextShortSegment(uint32_t col, uint32_t start, uint32_t finish, uint32_t& base)
    {
        const uint32_t next = base + (UPPER ? col + 1 : t.n - col);
        const uint32_t p = base > start ? base : start;
        const uint32_t count = Min(next, finish) - p;
        const uint32_t row = p - base + (UPPER ? 0 : col);
        base = next;
        return {p, count, row};
    }

    template <bool WRITE>
    __aicore__ inline __attribute__((always_inline)) void TransferShortGroup(
        uint32_t group, uint32_t columns, uint32_t start, uint32_t finish)
    {
        uint32_t base = ShortBase(group);
        for (uint32_t k = 0; k < columns; ++k) {
            const ShortSegment seg = NextShortSegment(group + k, start, finish, base);
            if constexpr (!WRITE) {
                DataCopyPad(
                    a[k * phaseFloats], aGm[seg.start * 2], {1, seg.count * 8, 0, 0, 0},
                    {SHIFT_AP, uint8_t(SHIFT_AP ? (seg.row & 3U) * 2 : 0), 0, 0.0f});
            } else if constexpr (SHIFT_AP) {
                DataCopyPad(aGm[seg.start * 2], v[k * phaseFloats], {1, seg.count * 8, 0, 0, 0});
            } else {
                DataCopyPad(aGm[seg.start * 2], a[k * phaseFloats], {1, seg.count * 8, 0, 0, 0});
            }
        }
    }

    __aicore__ inline __attribute__((always_inline)) void RunShort()
    {
        uint32_t first = Boundary(GetBlockIdx());
        uint32_t last = Boundary(GetBlockIdx() + 1);
        const uint32_t start = Min((ShortBase(first) + 3) & ~3U, uint32_t(t.packedLength));
        const uint32_t finish = Min((ShortBase(last) + 3) & ~3U, uint32_t(t.packedLength));
        if (start >= finish) {
            return;
        }
        while (first + 1 < t.n && ShortBase(first + 1) <= start)
            ++first;
        while (last < t.n && ShortBase(last) < finish)
            ++last;
        for (uint32_t group = first; group < last; group += BATCH_WIDTH) {
            const uint32_t columns = Min(BATCH_WIDTH, last - group);
            TransferShortGroup<false>(group, columns, start, finish);
            // AP transfers use a separate region, so overlap their first
            // batch with vector construction of the shifted input caches.
            if (group == first)
                TransformCache();
            Sync<HardEvent::MTE2_V>();
            uint32_t base = ShortBase(group);
            for (uint32_t k = 0; k < columns; ++k) {
                const uint32_t col = group + k;
                const ShortSegment seg = NextShortSegment(col, start, finish, base);
                UpdateShortColumn(k, col, seg.row, seg.count);
            }
            Sync<HardEvent::V_MTE3>();
            TransferShortGroup<true>(group, columns, start, finish);
            Sync<HardEvent::MTE3_MTE2>();
        }
    }

    __aicore__ inline __attribute__((always_inline)) void UpdateShortColumn(
        uint32_t k, uint32_t col, uint32_t row, uint32_t count)
    {
        const Column c = ReadColumnData<UNIT_ALPHA>(col);
        const bool diagonal = row <= col && col < row + count;
        auto acc = a[k * phaseFloats];
        const bool hasUpdates = c.active && (!diagonal || count > 1);
        if (hasUpdates) {
            if constexpr (SHIFT_AP) {
                const uint32_t prefix = row & 3U;
                if (diagonal) {
                    const uint32_t d = (col - row + prefix) * 2;
                    const uint32_t offset = d & ~7U;
                    uint64_t mask[2] = {1ULL << (d & 7U), 0};
                    Adds(tmp[offset], acc[offset], 0.0f, mask, 1, {1, 1, 8, 8});
                    PipeBarrier<PIPE_V>();
                }
                CountUpdate(acc, (row - prefix) * 2, (count + prefix) * 2, c.c1r, c.c1i, c.c2r, c.c2i);
            } else {
                BatchProduct<true>(acc, xc, ixc, row, c.c1r, c.c1i, count * 2, diagonal);
                BatchProduct<true>(acc, yc, iyc, row, c.c2r, c.c2i, count * 2, diagonal);
            }
        }
        if (diagonal) {
            WriteShortDiagonal(acc, (col - row + (SHIFT_AP ? (row & 3U) : 0)) * 2, hasUpdates, c);
        }
        if constexpr (SHIFT_AP) {
            // Shift the final result only once; the two products use
            // aligned phase-zero input caches throughout.
            Gather(v[k * phaseFloats], acc, idx, (row & 3U) * 8, count * 2);
        }
    }

    __aicore__ inline __attribute__((always_inline)) void WriteShortDiagonal(
        const LocalTensor<float>& acc, uint32_t d, bool hasUpdates, const Column& c)
    {
        const uint32_t offset = d & ~7U;
        uint64_t mask[2] = {1ULL << (d & 7U), 0};
        if (c.active) {
            const float delta = DiagonalDelta(c);
            if (hasUpdates && SHIFT_AP) {
                Adds(acc[offset], tmp[offset], delta, mask, 1, {1, 1, 8, 8});
            } else {
                Adds(acc[offset], acc[offset], delta, mask, 1, {1, 1, 8, 8});
            }
            PipeBarrier<PIPE_V>();
        }
        mask[0] <<= 1;
        Duplicate(acc[offset], 0.0f, mask, 1, 1, 8);
        PipeBarrier<PIPE_V>();
    }

    struct BatchColumns {
        uint64_t starts[BATCH_WIDTH];
        uint32_t counts[BATCH_WIDTH];
        uint32_t rows[BATCH_WIDTH];
        uint32_t flags[BATCH_WIDTH];
        uint32_t diagonals[BATCH_WIDTH];
        float c1r[BATCH_WIDTH];
        float c1i[BATCH_WIDTH];
        float c2r[BATCH_WIDTH];
        float c2i[BATCH_WIDTH];
        float diagonalReal[BATCH_WIDTH];
    };

    __aicore__ inline __attribute__((always_inline)) void RunBatch()
    {
        uint32_t first = Boundary(GetBlockIdx());
        uint32_t last = Boundary(GetBlockIdx() + 1);
        const uint64_t start = Min((Base(first) + 3) & ~uint64_t(3), t.packedLength);
        const uint64_t finish = Min((Base(last) + 3) & ~uint64_t(3), t.packedLength);
        if (start >= finish) {
            return;
        }
        while (first + 1 < t.n && Base(first + 1) <= start)
            ++first;
        while (last < t.n && Base(last) < finish)
            ++last;
        TransformCache();
        for (uint32_t group = first; group < last; group += BATCH_WIDTH) {
            const uint32_t columns = Min(BATCH_WIDTH, last - group);
            BatchColumns batch;
            LoadBatch(batch, group, columns, start, finish);
            PrepareBatch(batch, group, columns);
            StoreUpdatedBatch(batch, columns);
        }
    }

    __aicore__ inline __attribute__((always_inline)) void LoadBatch(
        BatchColumns& batch, uint32_t group, uint32_t columns, uint64_t start, uint64_t finish)
    {
        for (uint32_t k = 0; k < columns; ++k) {
            const uint32_t col = group + k;
            const uint64_t base = Base(col);
            batch.starts[k] = base > start ? base : start;
            batch.counts[k] = uint32_t(Min(Base(col + 1), finish) - batch.starts[k]);
            batch.rows[k] = uint32_t(batch.starts[k] - base) + (UPPER ? 0 : col);
            DataCopyPad(
                a[k * phaseFloats], aGm[batch.starts[k] * 2], {1, batch.counts[k] * 8, 0, 0, 0}, {false, 0, 0, 0.0f});
        }
        Sync<HardEvent::MTE2_V>();
        Sync<HardEvent::MTE2_S>();
        Sync<HardEvent::V_S>();
    }

    __aicore__ inline __attribute__((always_inline)) void PrepareBatch(
        BatchColumns& batch, uint32_t group, uint32_t columns)
    {
        for (uint32_t k = 0; k < columns; ++k) {
            const uint32_t col = group + k;
            const Column c = ReadColumnData(col);
            batch.c1r[k] = c.c1r;
            batch.c1i[k] = c.c1i;
            batch.c2r[k] = c.c2r;
            batch.c2i[k] = c.c2i;
            const bool diagonal = batch.rows[k] <= col && col < batch.rows[k] + batch.counts[k];
            batch.flags[k] = uint32_t(c.active) | (uint32_t(diagonal) << 1);
            batch.diagonals[k] = (col - batch.rows[k]) * 2;
            if (diagonal) {
                batch.diagonalReal[k] = a.GetValue(k * phaseFloats + batch.diagonals[k]);
                if (c.active) {
                    batch.diagonalReal[k] += DiagonalDelta(c);
                }
            }
        }
        // Vector accumulation must not overtake scalar diagonal reads.
        Sync<HardEvent::S_V>();
    }

    __aicore__ inline __attribute__((always_inline)) void StoreUpdatedBatch(const BatchColumns& batch, uint32_t columns)
    {
        for (uint32_t k = 0; k < columns; ++k) {
            if (batch.flags[k] & 1U) {
                auto acc = a[k * phaseFloats];
                BatchProduct(acc, xc, ixc, batch.rows[k], batch.c1r[k], batch.c1i[k], batch.counts[k] * 2);
                BatchProduct(acc, yc, iyc, batch.rows[k], batch.c2r[k], batch.c2i[k], batch.counts[k] * 2);
            }
        }
        Sync<HardEvent::V_S>();
        for (uint32_t k = 0; k < columns; ++k) {
            if (batch.flags[k] & 2U) {
                a.SetValue(k * phaseFloats + batch.diagonals[k], batch.diagonalReal[k]);
                a.SetValue(k * phaseFloats + batch.diagonals[k] + 1, 0.0f);
            }
        }
        Sync<HardEvent::S_MTE3>();
        Sync<HardEvent::V_MTE3>();
        for (uint32_t k = 0; k < columns; ++k) {
            DataCopyPad(aGm[batch.starts[k] * 2], a[k * phaseFloats], {1, batch.counts[k] * 8, 0, 0, 0});
        }
        Sync<HardEvent::MTE3_MTE2>();
    }

    const Chpr2TilingData& t;
    TPipe pipe;
    TBuf<TPosition::VECCALC> buffer;
    LocalTensor<float> mem;
    LocalTensor<float> xc;
    LocalTensor<float> yc;
    LocalTensor<float> ixc;
    LocalTensor<float> iyc;
    LocalTensor<float> a;
    LocalTensor<float> u;
    LocalTensor<float> v;
    LocalTensor<float> tmp;
    LocalTensor<float> xv;
    LocalTensor<float> ixv;
    LocalTensor<float> yv;
    LocalTensor<float> iyv;
    LocalTensor<uint32_t> idx;
    LocalTensor<uint32_t> swap;
    GlobalTensor<float> xGm;
    GlobalTensor<float> yGm;
    GlobalTensor<float> aGm;
    uint32_t cached;
    uint32_t cacheCount;
    uint32_t phaseFloats;
};
__aicore__ inline bool ResolveAlpha(Chpr2TilingData& tiling)
{
    if (tiling.alphaAddress == 0) {
        return true;
    }
    GlobalTensor<float> scalar;
    scalar.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(tiling.alphaAddress), 2);
    tiling.alphaReal = scalar.GetValue(0);
    tiling.alphaImag = scalar.GetValue(1);
    return tiling.alphaReal != 0.0f || tiling.alphaImag != 0.0f;
}

__aicore__ inline __attribute__((always_inline)) void FinishChpr2()
{
    PipeBarrier<PIPE_ALL>();
    SetMaskNorm();
    ResetMask();
}
} // namespace
__global__ __aicore__ void chpr2_kernel_small_unit_lower(GM_ADDR x, GM_ADDR y, GM_ADDR ap, const Chpr2TilingData tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    {
        Chpr2Kernel<false, 1, false, true, 8, true> kernel(tiling);
        kernel.Init(x, y, ap);
        kernel.Run();
    }
    FinishChpr2();
}
__global__ __aicore__ void chpr2_kernel_small(GM_ADDR x, GM_ADDR y, GM_ADDR ap, Chpr2TilingData tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if (!ResolveAlpha(tiling)) {
        return;
    }
    {
        Chpr2Kernel<true, 1, false, true, 8> kernel(tiling);
        kernel.Init(x, y, ap);
        kernel.Run();
    }
    FinishChpr2();
}
__global__ __aicore__ void chpr2_kernel_small_lower(GM_ADDR x, GM_ADDR y, GM_ADDR ap, Chpr2TilingData tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if (!ResolveAlpha(tiling)) {
        return;
    }
    {
        Chpr2Kernel<false, 1, false, true, 8> kernel(tiling);
        kernel.Init(x, y, ap);
        kernel.Run();
    }
    FinishChpr2();
}
namespace {
template <typename Kernel>
__aicore__ inline __attribute__((always_inline)) void RunChpr2Variant(
    GM_ADDR x, GM_ADDR y, GM_ADDR ap, const Chpr2TilingData& tiling)
{
    Kernel kernel(tiling);
    kernel.Init(x, y, ap);
    kernel.Run();
}

__aicore__ inline __attribute__((always_inline)) void RunBatchedVariant(
    GM_ADDR x, GM_ADDR y, GM_ADDR ap, const Chpr2TilingData& tiling)
{
    if (tiling.uplo == 121) {
        if (tiling.n < 512) {
            RunChpr2Variant<Chpr2Kernel<true, 1, false, true, 16>>(x, y, ap, tiling);
        } else {
            RunChpr2Variant<Chpr2Kernel<true, 1, true, true, 16>>(x, y, ap, tiling);
        }
    } else if (tiling.n < 512) {
        RunChpr2Variant<Chpr2Kernel<false, 4, false, true, 16>>(x, y, ap, tiling);
    } else if (tiling.cachePhases == 4) {
        if (tiling.batchColumns == 8) {
            RunChpr2Variant<Chpr2Kernel<false, 4, true, true, 8>>(x, y, ap, tiling);
        } else if (tiling.alphaReal == 1.0f && tiling.alphaImag == 0.0f) {
            // Select the unit-scalar stream once, outside the column loop.
            RunChpr2Variant<Chpr2Kernel<false, 4, true, true, 4, true>>(x, y, ap, tiling);
        } else {
            RunChpr2Variant<Chpr2Kernel<false, 4, true, true>>(x, y, ap, tiling);
        }
    } else if (tiling.cachePhases == 3) {
        RunChpr2Variant<Chpr2Kernel<false, 3, true, true>>(x, y, ap, tiling);
    } else {
        RunChpr2Variant<Chpr2Kernel<false, 2, true, true>>(x, y, ap, tiling);
    }
}
} // namespace
__global__ __aicore__ void chpr2_kernel(GM_ADDR x, GM_ADDR y, GM_ADDR ap, Chpr2TilingData tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if (!ResolveAlpha(tiling)) {
        return;
    }
    if (tiling.batchColumns != 0) {
        RunBatchedVariant(x, y, ap, tiling);
    } else if (tiling.n < 512) {
        if (tiling.uplo == 121) {
            RunChpr2Variant<Chpr2Kernel<true, 1, false>>(x, y, ap, tiling);
        } else {
            RunChpr2Variant<Chpr2Kernel<false, 1, false>>(x, y, ap, tiling);
        }
    } else if (tiling.uplo == 121) {
        RunChpr2Variant<Chpr2Kernel<true>>(x, y, ap, tiling);
    } else if (tiling.cachePhases == 4) {
        RunChpr2Variant<Chpr2Kernel<false, 4>>(x, y, ap, tiling);
    } else if (tiling.cachePhases == 3) {
        RunChpr2Variant<Chpr2Kernel<false, 3>>(x, y, ap, tiling);
    } else if (tiling.cachePhases == 2) {
        RunChpr2Variant<Chpr2Kernel<false, 2>>(x, y, ap, tiling);
    } else {
        RunChpr2Variant<Chpr2Kernel<false>>(x, y, ap, tiling);
    }
    // Restore the ABI state even for blocks with empty aligned intervals.
    FinishChpr2();
}
__global__ __aicore__ void chpr2_kernel_rows(GM_ADDR x, GM_ADDR y, GM_ADDR ap, Chpr2TilingData tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if (!ResolveAlpha(tiling)) {
        return;
    }
    if (tiling.uplo == 121) {
        Chpr2Kernel<true, 1, true, false, 4, false, CHPR2_ROW_TILE, true> kernel(tiling);
        kernel.Init(x, y, ap);
        kernel.Run();
    } else {
        Chpr2Kernel<false, 1, true, false, 4, false, 1024, true> kernel(tiling);
        kernel.Init(x, y, ap);
        kernel.Run();
    }
    FinishChpr2();
}
aclError chpr2_kernel_do(
    const uint8_t* x, const uint8_t* y, uint8_t* ap, const Chpr2TilingData& tiling, uint32_t blocks, void* stream)
{
    (void)aclrtGetLastError(ACL_RT_THREAD_LEVEL);
    // Separate entry limits the small problem's instruction/register footprint.
    // Each public API call still launches exactly one kernel.
    if (tiling.batchColumns == CHPR2_ROW_MODE) {
        chpr2_kernel_rows<<<blocks, nullptr, stream>>>(const_cast<uint8_t*>(x), const_cast<uint8_t*>(y), ap, tiling);
    } else if (
        tiling.batchColumns != 0 && tiling.n <= 256 && tiling.uplo == 122 && tiling.alphaReal == 1.0f &&
        tiling.alphaImag == 0.0f) {
        chpr2_kernel_small_unit_lower<<<blocks, nullptr, stream>>>(
            const_cast<uint8_t*>(x), const_cast<uint8_t*>(y), ap, tiling);
    } else if (tiling.batchColumns != 0 && tiling.n <= 256 && tiling.uplo == 122) {
        chpr2_kernel_small_lower<<<blocks, nullptr, stream>>>(
            const_cast<uint8_t*>(x), const_cast<uint8_t*>(y), ap, tiling);
    } else if (tiling.batchColumns != 0 && tiling.n <= 256) {
        chpr2_kernel_small<<<blocks, nullptr, stream>>>(const_cast<uint8_t*>(x), const_cast<uint8_t*>(y), ap, tiling);
    } else {
        chpr2_kernel<<<blocks, nullptr, stream>>>(const_cast<uint8_t*>(x), const_cast<uint8_t*>(y), ap, tiling);
    }
    return aclrtGetLastError(ACL_RT_THREAD_LEVEL);
}
