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
#include "simt_api/asc_simt.h"
#include "cherk_ex_element.h"

#pragma clang fp contract(off)
namespace {
constexpr uint32_t THREADS = 64;

template <class T>
__simt_vf__ __aicore__ LAUNCH_BOUND(64) inline void Ordered(
    __gm__ const T* a, __gm__ float* c, Cherk3mShape t, uint32_t block, uint32_t blocks)
{
    for (uint64_t cell = uint64_t(block) * THREADS + threadIdx.x; cell < uint64_t(t.n) * t.n;
         cell += uint64_t(blocks) * THREADS) {
        const uint32_t row = cell % t.n;
        const uint32_t col = cell / t.n;
        if (t.upper ? row > col : row < col) {
            continue;
        }
        CherkExElement(a, c, t, row, col);
    }
}

__simt_callee__ inline void LoadSmallUnitTerm(
    __gm__ const float* a, const Cherk3mShape& t, uint32_t row, uint32_t col, uint32_t l, float& real, float& imag)
{
#pragma clang fp contract(off)
    const uint64_t x = 2 * (t.conjugate ? uint64_t(row) * t.lda + l : uint64_t(l) * t.lda + row);
    const uint64_t y = 2 * (t.conjugate ? uint64_t(col) * t.lda + l : uint64_t(l) * t.lda + col);
    const float xr = a[x];
    const float xi = a[x + 1];
    const float yr = a[y];
    const float yi = a[y + 1];
    const volatile float rr = xr * yr;
    const volatile float ii = xi * yi;
    const volatile float ir = xi * yr;
    const volatile float ri = xr * yi;
    real = rr + ii;
    imag = t.conjugate ? ri - ir : ir - ri;
}

// Lanes fetch consecutive depths together. Replaying their contributions in
// lane order preserves Netlib rounding while avoiding dependent global loads.
template <uint32_t WIDTH>
__simt_vf__ __aicore__ LAUNCH_BOUND(128) inline void SmallUnit(
    __gm__ const float* a, __gm__ float* c, Cherk3mShape t, uint32_t block, uint32_t blocks)
{
#pragma clang fp contract(off)
    constexpr uint32_t outputs = 128 / WIDTH;
    const uint32_t lane = threadIdx.x % WIDTH;
    const uint32_t warpBase = threadIdx.x % 32 - lane;
    for (uint32_t cell = block * outputs + threadIdx.x / WIDTH; cell < t.n * t.n; cell += blocks * outputs) {
        const uint32_t row = cell % t.n;
        const uint32_t col = cell / t.n;
        if (t.upper ? row > col : row < col) {
            continue;
        }
        float sumR = 0;
        float sumI = 0;
        for (uint32_t start = 0; start < t.k; start += WIDTH) {
            const uint32_t l = start + lane;
            float real = 0;
            float imag = 0;
            if (l < t.k) {
                LoadSmallUnitTerm(a, t, row, col, l, real, imag);
            }
#pragma unroll
            for (uint32_t j = 0; j < WIDTH; ++j) {
                sumR += __shfl(real, warpBase + j);
                sumI += __shfl(imag, warpBase + j);
            }
        }
        if (lane == 0) {
            if (!__builtin_isfinite(sumR) || !__builtin_isfinite(sumI)) {
                CherkExElement(a, c, t, row, col);
            } else {
                const uint64_t dst = 2 * (uint64_t(col) * t.ldc + row);
                c[dst] = sumR;
                c[dst + 1] = row == col ? 0.0f : sumI;
            }
        }
    }
}

template <uint32_t WIDTH>
__global__ __aicore__ void cherk_ex_small_unit(GM_ADDR a, GM_ADDR c, Cherk3mShape t)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    AscendC::Simt::VF_CALL<SmallUnit<WIDTH>>(
        AscendC::Simt::Dim3(128), (__gm__ const float*)a, (__gm__ float*)c, t, AscendC::GetBlockIdx(),
        AscendC::GetBlockNum());
}
using ComplexPair = float __attribute__((ext_vector_type(2)));

// Compact power-of-two squares need only one input column load per operand
// per rank. Fix the depth at compile time so independent loads can overlap.
template <uint32_t SIDE>
__simt_vf__ __aicore__ LAUNCH_BOUND(32) inline void CompactSquare(
    __gm__ const ComplexPair* a, __gm__ ComplexPair* c, bool upper, uint32_t block, uint32_t blocks)
{
#pragma clang fp contract(off)
    for (uint32_t col = block; col < SIDE; col += blocks) {
        for (uint32_t row = threadIdx.x; row < SIDE; row += 32) {
            if (upper ? row > col : row < col) {
                continue;
            }
            float re = 0;
            float im = 0;
#pragma unroll
            for (uint32_t k = 0; k < SIDE; ++k) {
                const ComplexPair x = a[k * SIDE + row];
                const ComplexPair y = a[k * SIDE + col];
                const float rr = __fmul_rn(x[0], y[0]);
                const float ii = __fmul_rn(x[1], y[1]);
                const float ir = __fmul_rn(x[1], y[0]);
                const float ri = __fmul_rn(x[0], y[1]);
                re += rr + ii;
                im += ir - ri;
            }
            if (__builtin_isfinite(re) && __builtin_isfinite(im)) {
                c[col * SIDE + row] = ComplexPair{re, row == col ? 0.f : im};
            } else {
                Cherk3mShape t{};
                t.n = t.k = t.lda = t.ldc = SIDE;
                t.alpha = 1;
                CherkExElement((__gm__ const float*)a, (__gm__ float*)c, t, row, col);
            }
        }
    }
}

// Register/mask types are deduced so the host pass never needs MicroAPI types
// in a function signature, while guaranteeing identical inlined vector code.
template <typename FloatRegister, typename MaskRegister>
__simd_callee__ __attribute__((always_inline)) inline void AccumulateCompactRank(
    __ubuf__ float* rank, uint32_t col, FloatRegister& zero, FloatRegister& re, FloatRegister& im, MaskRegister& all)
{
    using namespace AscendC::Reg;
    RegTensor<float> xr;
    RegTensor<float> xi;
    RegTensor<float> yr;
    RegTensor<float> yi;
    RegTensor<float> tr;
    RegTensor<float> ti;
    RegTensor<float> p;
    RegTensor<float> q;
    RegTensor<float> term;
    LoadAlign<float, LoadDist::DIST_DINTLV_B32>(xr, xi, rank);
    LoadAlign<float, LoadDist::DIST_BRC_B32>(yr, rank + 2 * col);
    LoadAlign<float, LoadDist::DIST_BRC_B32>(yi, rank + 2 * col + 1);
    MaskReg zr;
    MaskReg zi;
    MaskReg skip;
    Compare<float, AscendC::CMPMODE::EQ>(zr, yr, zero, all);
    Compare<float, AscendC::CMPMODE::EQ>(zi, yi, zero, all);
    And(skip, zr, zi, all);
    Mul(p, zero, yi, all);
    Add(tr, yr, p, all);
    Mul(p, zero, yr, all);
    Sub(ti, p, yi, all);
    Mul(p, xr, tr, all);
    Mul(q, xi, ti, all);
    Sub(term, p, q, all);
    Select(term, zero, term, skip);
    Add(re, re, term, all);
    Mul(p, xr, ti, all);
    Mul(q, xi, tr, all);
    Add(term, p, q, all);
    Select(term, zero, term, skip);
    Add(im, im, term, all);
}

// Keep the input in UB while a vector register accumulates all rows of a
// column. The scalar multiplications of Netlib are complex even for alpha=1.
template <uint32_t SIDE>
__simd_vf__ inline void CompactColumn(__ubuf__ float* in, __ubuf__ float* out, uint32_t col, uint32_t first)
{
    using namespace AscendC::Reg;
    auto all = CreateMask<float, MaskPattern::ALL>();
    RegTensor<float> re;
    RegTensor<float> im;
    RegTensor<float> zero;
    Duplicate(zero, 0.0f);
    Duplicate(re, 0.0f);
    Duplicate(im, 0.0f);
    for (uint16_t k = 0; k < SIDE; ++k) {
        AccumulateCompactRank(in + 2U * k * SIDE, col, zero, re, im, all);
    }
    RegTensor<uint32_t> rows;
    RegTensor<uint32_t> diagonal;
    Arange(reinterpret_cast<RegTensor<int32_t>&>(rows), int32_t(0));
    Duplicate(diagonal, col);
    MaskReg onDiagonal;
    Compare<uint32_t, AscendC::CMPMODE::EQ>(onDiagonal, rows, diagonal, all);
    Select(im, zero, im, onDiagonal);
    RegTensor<float> lo;
    RegTensor<float> hi;
    if (first) {
        RegTensor<uint32_t> shift;
        RegTensor<uint32_t> mask;
        Adds(shift, rows, first, all);
        Duplicate(mask, uint32_t(63));
        And(shift, shift, mask, all);
        RegTensor<float> r;
        RegTensor<float> i;
        Gather(r, re, shift);
        Gather(i, im, shift);
        Interleave(lo, hi, r, i);
    } else {
        Interleave(lo, hi, re, im);
    }
    StoreAlign(out, lo, all);
    StoreAlign(out + 64, hi, all);
}

template <uint32_t SIDE>
__global__ __aicore__ void cherk_ex_compact_square(GM_ADDR a, GM_ADDR c, bool upper)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if constexpr (SIDE < 16) {
        AscendC::Simt::VF_CALL<CompactSquare<SIDE>>(
            AscendC::Simt::Dim3(32), (__gm__ const ComplexPair*)a, (__gm__ ComplexPair*)c, upper,
            AscendC::GetBlockIdx(), AscendC::GetBlockNum());
    } else {
        using namespace AscendC;
        constexpr uint32_t input = 2 * SIDE * SIDE;
        constexpr uint32_t output = input + 128; // guard for the final de-interleaving load
        GlobalTensor<float> ga;
        GlobalTensor<float> gc;
        ga.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(a));
        gc.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(c));
        LocalTensor<float> ub(TPosition::VECCALC, 0, output + 128);
        auto data = reinterpret_cast<__ubuf__ float*>(ub.GetPhyAddr());
        DataCopy(ub, ga, input);
        SetFlag<HardEvent::MTE2_V>(0);
        WaitFlag<HardEvent::MTE2_V>(0);
        for (uint32_t col = GetBlockIdx(); col < SIDE; col += GetBlockNum()) {
            const uint32_t first = upper ? 0 : col;
            const uint32_t count = upper ? col + 1 : SIDE - col;
            asc_vf_call<CompactColumn<SIDE>>(data, data + output, col, first);
            SetFlag<HardEvent::V_MTE3>(0);
            WaitFlag<HardEvent::V_MTE3>(0);
            DataCopyPad(gc[2 * (col * SIDE + first)], ub[output], DataCopyExtParams{1, 8 * count, 0, 0, 0});
            SetFlag<HardEvent::MTE3_V>(0);
            WaitFlag<HardEvent::MTE3_V>(0);
        }
    }
}

template <uint32_t SIDE>
void LaunchCompactSquare(const void* a, void* c, bool upper, uint32_t cores, void* stream)
{
    // clang-format off
    cherk_ex_compact_square<SIDE><<<SIDE < cores ? SIDE : cores, nullptr, stream>>>((GM_ADDR)a, (GM_ADDR)c, upper);
    // clang-format on
}

} // namespace

__global__ __aicore__ void cherk_ex_ordered(GM_ADDR a, GM_ADDR c, Cherk3mShape t)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if (t.int8) {
        AscendC::Simt::VF_CALL<Ordered<int8_t>>(
            AscendC::Simt::Dim3(THREADS), (__gm__ const int8_t*)a, (__gm__ float*)c, t, AscendC::GetBlockIdx(),
            AscendC::GetBlockNum());
    } else {
        AscendC::Simt::VF_CALL<Ordered<float>>(
            AscendC::Simt::Dim3(THREADS), (__gm__ const float*)a, (__gm__ float*)c, t, AscendC::GetBlockIdx(),
            AscendC::GetBlockNum());
    }
}

void CherkExOrdered(const void* a, void* c, Cherk3mShape t, uint32_t blocks, void* stream)
{
    cherk_ex_ordered<<<blocks, nullptr, stream>>>((GM_ADDR)a, (GM_ADDR)c, t);
}

template <uint32_t WIDTH>
static void LaunchSmallUnit(const void* a, void* c, Cherk3mShape t, uint32_t cores, void* stream)
{
    const uint32_t outputs = 128 / WIDTH;
    const uint32_t tiles = (t.n * t.n + outputs - 1) / outputs;
    // clang-format off
    cherk_ex_small_unit<WIDTH><<<tiles < cores ? tiles : cores, nullptr, stream>>>((GM_ADDR)a, (GM_ADDR)c, t);
    // clang-format on
}

void CherkExSmallUnit(const void* a, void* c, Cherk3mShape t, uint32_t cores, void* stream)
{
    if (!t.conjugate && t.k == t.n && t.lda == t.n && t.ldc == t.n &&
        (reinterpret_cast<uintptr_t>(a) & 31) == 0 && (reinterpret_cast<uintptr_t>(c) & 7) == 0) {
        switch (t.n) {
            case 2:
                return LaunchCompactSquare<2>(a, c, t.upper, cores, stream);
            case 4:
                return LaunchCompactSquare<4>(a, c, t.upper, cores, stream);
            case 8:
                return LaunchCompactSquare<8>(a, c, t.upper, cores, stream);
            case 16:
                return LaunchCompactSquare<16>(a, c, t.upper, cores, stream);
            case 32:
                return LaunchCompactSquare<32>(a, c, t.upper, cores, stream);
            case 64:
                return LaunchCompactSquare<64>(a, c, t.upper, cores, stream);
            default:
                break;
        }
    }
    if (t.k <= 4) {
        LaunchSmallUnit<4>(a, c, t, cores, stream);
    } else if (t.k <= 8) {
        LaunchSmallUnit<8>(a, c, t, cores, stream);
    } else if (t.k <= 16) {
        LaunchSmallUnit<16>(a, c, t, cores, stream);
    } else {
        LaunchSmallUnit<32>(a, c, t, cores, stream);
    }
}
