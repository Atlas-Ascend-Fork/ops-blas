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
constexpr uint32_t THREADS = 256;

template <class T>
__simt_vf__ __aicore__ LAUNCH_BOUND(256) inline void Pack(
    __gm__ const T* a, __gm__ float* w, Cherk3mShape t, uint32_t block, uint32_t blocks)
{
    for (uint64_t i = uint64_t(block) * THREADS + threadIdx.x; i < uint64_t(t.n) * t.k;
         i += uint64_t(blocks) * THREADS) {
        uint64_t src = (i / t.rows * t.lda + i % t.rows) * 2;
        float r = a[src], im = a[src + 1];
        if (t.conjugate)
            im = -im;
        w[i] = r;
        w[t.inputPlane + i] = im;
        w[2 * t.inputPlane + i] = r + im;
        w[3 * t.inputPlane + i] = r - im;
    }
}

__simt_callee__ inline void AddCompensated(float term, float& sum, float& residual)
{
#pragma clang fp contract(off)
    float next = sum + term;
    float part = next - sum;
    residual += (sum - (next - part)) + (term - part);
    sum = next;
}

template <class T>
__simt_callee__ inline void DirectProduct(
    __gm__ const T* a, const Cherk3mShape& t, uint32_t row, uint32_t col, float& re, float& im)
{
    float p0 = 0, p1 = 0, p2 = 0;
    float reError = 0, imError = 0;
    for (uint32_t l = 0; l < t.k; ++l) {
        uint64_t x = 2 * (t.conjugate ? uint64_t(row) * t.lda + l : uint64_t(l) * t.lda + row);
        uint64_t y = 2 * (t.conjugate ? uint64_t(col) * t.lda + l : uint64_t(l) * t.lda + col);
        float xr = a[x], xi = a[x + 1], yr = a[y], yi = a[y + 1];
        if (__builtin_fabsf(t.alpha) > 1.0f && !t.int8) {
            // Accumulate each rank-one 3M contribution with its FMA
            // residual before a large alpha can amplify cancellation.
            float r = xr * yr, v = xi * yi;
            float sum = xr + xi, dif = yr - yi;
            float dx = sum - xr, dy = dif - yr;
            float sx = (xr - (sum - dx)) + (xi - dx);
            float sy = (yr - (dif - dy)) + (-yi - dy);
            float dr = fmaf(xr, yr, -r);
            float dv = fmaf(xi, yi, -v);
            float cross = sum * dif;
            AddCompensated(r, re, reError);
            AddCompensated(v, re, reError);
            reError += dr + dv;
            AddCompensated(cross, im, imError);
            AddCompensated(-r, im, imError);
            AddCompensated(v, im, imError);
            imError += (sx * dif + sy * sum) + (dv - dr) + fmaf(sum, dif, -cross);
            continue;
        }
        p0 += xr * yr;
        p1 += xi * yi;
        p2 += (xr + xi) * (yr - yi);
    }
    re += reError + (p0 + p1);
    im += imError + ((p2 - p0) + p1);
    if (t.conjugate)
        im = -im;
}

__simt_callee__ inline bool HasNonFinitePair(float x, float y)
{
    return !__builtin_isfinite(x) || !__builtin_isfinite(y);
}

__simt_callee__ inline void AccumulateProducts(
    __gm__ const float* products, const Cherk3mShape& t, uint32_t row, uint32_t col, float& re, float& im)
{
    uint64_t pos = uint64_t(col) * t.productLd + row;
    const uint64_t stride = t.parts * t.productPlane;
    for (uint32_t part = 0; part < t.parts; ++part, pos += t.productPlane) {
        const float p0 = products[pos];
        const float p1 = products[stride + pos];
        const float p2 = products[2 * stride + pos];
        re += p0 + p1;
        im += (p2 - p0) + p1;
    }
}

template <class T>
__simt_callee__ inline float RecoverDirectImaginary(
    __gm__ const T* a, const Cherk3mShape& t, uint32_t row, uint32_t col)
{
#pragma clang fp contract(off)
    float im = 0;
    for (uint32_t l = 0; l < t.k; ++l) {
        const uint64_t x = 2 * (uint64_t(l) * t.lda + row);
        const uint64_t y = 2 * (uint64_t(l) * t.lda + col);
        const float xr = a[x];
        const float xi = a[x + 1];
        const float yr = a[y];
        const float yi = a[y + 1];
        const volatile float iy = xi * yr;
        const volatile float ry = xr * yi;
        im += iy - ry;
    }
    return im;
}

template <class T>
__simt_callee__ inline void ApplyScaleAndStore(
    __gm__ const T* a, __gm__ float* c, const Cherk3mShape& t, uint32_t row, uint32_t col, float re, float im)
{
    re *= t.alpha;
    im *= t.alpha;
    const uint64_t dst = 2 * (uint64_t(col) * t.ldc + row);
    const bool offDiag = row != col;
    const bool hasBeta = t.beta != 0;
    const float cr = hasBeta ? c[dst] : 0.0f;
    const float ci = (hasBeta && offDiag) ? c[dst + 1] : 0.0f;
    const bool nonFiniteBeta = hasBeta && (!__builtin_isfinite(t.beta) || HasNonFinitePair(cr, ci));
    if (t.netlibOrder && (HasNonFinitePair(re, im) || nonFiniteBeta)) {
        CherkExElement(a, c, t, row, col);
        return;
    }
    if (hasBeta) {
        re += t.beta * cr;
        if (offDiag) {
            im += t.beta * ci;
        }
    }
    if (t.netlibOrder && HasNonFinitePair(re, offDiag ? im : 0.0f)) {
        CherkExElement(a, c, t, row, col);
        return;
    }
    c[dst] = re;
    c[dst + 1] = offDiag ? im : 0.0f;
}

template <class T>
__simt_vf__ __aicore__ LAUNCH_BOUND(256) inline void Update(
    __gm__ const T* a, __gm__ float* c, __gm__ const float* products, Cherk3mShape t, uint32_t block, uint32_t blocks)
{
    for (uint64_t i = uint64_t(block) * THREADS + threadIdx.x; i < uint64_t(t.n) * t.n;
         i += uint64_t(blocks) * THREADS) {
        const uint32_t row = i % t.n;
        const uint32_t col = i / t.n;
        if (t.upper ? row > col : row < col) {
            continue;
        }
        float re = 0;
        float im = 0;
        if (products) {
            AccumulateProducts(products, t, row, col, re, im);
            // Sequential float32 sums diverge most on long, positive diagonals.
            // A nonfinite 3M intermediate can also obscure a finite component.
            if (t.netlibOrder && ((row == col && t.k >= 256) || HasNonFinitePair(re, im))) {
                CherkExElement(a, c, t, row, col);
                continue;
            }
        } else if (t.alpha != 0) {
            DirectProduct(a, t, row, col, re, im);
        }
        // Gauss pre-addition may overflow before a representable imaginary
        // result is formed. Recover that component in the reference order.
        if (t.alpha != 0 && !__builtin_isfinite(im) && row != col) {
#pragma clang fp contract(off)
            im = 0;
            for (uint32_t l = 0; l < t.k; ++l) {
                uint64_t x = 2 * (t.conjugate ? uint64_t(row) * t.lda + l : uint64_t(l) * t.lda + row);
                uint64_t y = 2 * (t.conjugate ? uint64_t(col) * t.lda + l : uint64_t(l) * t.lda + col);
                float xr = a[x], xi = a[x + 1], yr = a[y], yi = a[y + 1];
                volatile float iy = xi * yr, ry = xr * yi;
                im += t.conjugate ? ry - iy : iy - ry;
            }
        }
        ApplyScaleAndStore(a, c, t, row, col, re, im);
    }
}
// Each block owns whole columns. Long diagonals are computed by a second VF in
// the same launch so a warp writing adjacent rows never waits for a serial dot.
template <class T>
__simt_vf__ __aicore__ LAUNCH_BOUND(256) inline void StoreUnitColumns(
    __gm__ const T* a, __gm__ float* c, __gm__ const float* products, Cherk3mShape t, uint32_t block, uint32_t blocks)
{
    const uint64_t stride = t.parts * t.productPlane;
    for (uint32_t col = block; col < t.n; col += blocks) {
        const uint32_t begin = t.upper ? 0 : col;
        const uint32_t end = t.upper ? col + 1 : t.n;
        for (uint32_t row = begin + threadIdx.x; row < end; row += THREADS) {
            if (row == col && t.k >= 256) {
                continue;
            }
            uint64_t pos = uint64_t(col) * t.productLd + row;
            float re = 0;
            float im = 0;
            for (uint32_t part = 0; part < t.parts; ++part, pos += t.productPlane) {
                const float rr = products[pos];
                const float ii = products[stride + pos];
                const float mix = products[2 * stride + pos];
                re += rr + ii;
                im += (mix - rr) + ii;
            }
            if (!__builtin_isfinite(re) || !__builtin_isfinite(im)) {
                CherkExElement(a, c, t, row, col);
            } else {
                const uint64_t dst = 2 * (uint64_t(col) * t.ldc + row);
                c[dst] = re;
                c[dst + 1] = row == col ? 0.0f : im;
            }
        }
    }
}

template <class T>
__simt_vf__ __aicore__ LAUNCH_BOUND(256) inline void OrderedUnitDiagonal(
    __gm__ const T* a, __gm__ float* c, Cherk3mShape t, uint32_t block, uint32_t blocks)
{
#pragma clang fp contract(off)
    constexpr uint32_t warp = 32;
    constexpr uint32_t warps = THREADS / warp;
    const uint32_t lane = threadIdx.x % warp;
    for (uint32_t col = block * warps + threadIdx.x / warp; col < t.n; col += blocks * warps) {
        float sum = 0;
        for (uint32_t start = 0; start < t.k; start += warp) {
            const uint32_t k = start + lane;
            float term = 0;
            if (k < t.k) {
                const uint64_t src = 2 * (t.conjugate ? uint64_t(col) * t.lda + k : uint64_t(k) * t.lda + col);
                const float r = a[src];
                const float i = a[src + 1];
                const volatile float rr = r * r;
                const volatile float ii = i * i;
                term = rr + ii;
            }
            // Cooperatively load a depth tile, then round each addition in
            // increasing k, including after int8 square sums exceed 2^24.
#pragma unroll
            for (uint32_t j = 0; j < warp; ++j) {
                sum += __shfl(term, j);
            }
        }
        if (lane == 0) {
            if (!__builtin_isfinite(sum)) {
                CherkExElement(a, c, t, col, col);
            } else {
                const uint64_t dst = 2 * (uint64_t(col) * t.ldc + col);
                c[dst] = sum;
                c[dst + 1] = 0;
            }
        }
    }
}

namespace bulk_store {
using namespace AscendC;
constexpr uint32_t ROWS = 1024;
constexpr uint32_t PARTS = 8;
constexpr uint32_t OUTPUT = 3 * ROWS * PARTS;
constexpr uint32_t FLAG = OUTPUT + 2 * ROWS;

__simd_vf__ inline void Merge(__ubuf__ float* data, uint32_t parts, uint32_t count)
{
    namespace V = AscendC::MicroAPI;
    auto all = V::CreateMask<float, V::MaskPattern::ALL>();
    V::RegTensor<uint32_t> largest;
    V::RegTensor<uint32_t> magnitude;
    V::RegTensor<uint32_t> zero;
    V::Duplicate(largest, uint32_t(0));
    V::Duplicate(zero, uint32_t(0));
    V::Duplicate(magnitude, uint32_t(0x7fffffff));
    uint32_t remaining = count;
    for (uint32_t i = 0; i < count; i += 64) {
        V::RegTensor<float> re;
        V::RegTensor<float> im;
        V::Duplicate(re, 0.f);
        V::Duplicate(im, 0.f);
        for (uint16_t k = 0; k < parts; ++k) {
            V::RegTensor<float> x;
            V::RegTensor<float> y;
            V::RegTensor<float> z;
            V::RegTensor<float> sum;
            V::RegTensor<float> diff;
            auto part = data + k * ROWS + i;
            V::LoadAlign(x, part);
            V::LoadAlign(y, part + PARTS * ROWS);
            V::LoadAlign(z, part + 2 * PARTS * ROWS);
            V::Add(sum, x, y, all);
            V::Add(re, re, sum, all);
            V::Sub(diff, z, x, all);
            V::Add(diff, diff, y, all);
            V::Add(im, im, diff, all);
        }
        V::RegTensor<uint32_t> rb;
        V::RegTensor<uint32_t> ib;
        V::And(rb, reinterpret_cast<V::RegTensor<uint32_t>&>(re), magnitude, all);
        V::And(ib, reinterpret_cast<V::RegTensor<uint32_t>&>(im), magnitude, all);
        V::Max(rb, rb, ib, all);
        auto valid = V::UpdateMask<float>(remaining);
        V::Select(rb, rb, zero, valid);
        V::Max(largest, largest, rb, all);
        V::RegTensor<float> lo;
        V::RegTensor<float> hi;
        V::Interleave(lo, hi, re, im);
        V::StoreAlign(data + OUTPUT + 2 * i, lo, all);
        V::StoreAlign(data + OUTPUT + 2 * i + 64, hi, all);
    }
    V::Reduce<V::ReduceType::MAX>(largest, largest, all);
    V::StoreAlign(reinterpret_cast<__ubuf__ uint32_t*>(data + FLAG), largest, all);
}

template <class T>
__simt_vf__ __aicore__ LAUNCH_BOUND(256) inline void Repair(
    __gm__ const T* a, __gm__ float* c, __ubuf__ const float* result, Cherk3mShape t, uint32_t row, uint32_t col,
    uint32_t count)
{
    for (uint32_t i = threadIdx.x; i < count; i += THREADS) {
        if (row + i == col || !__builtin_isfinite(result[2 * i]) || !__builtin_isfinite(result[2 * i + 1])) {
            CherkExElement(a, c, t, row + i, col);
        }
    }
}

template <class T>
__aicore__ inline void Write(GM_ADDR a, GM_ADDR c, GM_ADDR p, const Cherk3mShape& t)
{
    GlobalTensor<float> products;
    GlobalTensor<float> out;
    products.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(p));
    out.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(c));
    LocalTensor<float> ub(TPosition::VECCALC, 0, FLAG + 64);
    auto data = reinterpret_cast<__ubuf__ float*>(ub.GetPhyAddr());
    const uint64_t stride = t.parts * t.productPlane;
    for (uint32_t col = GetBlockIdx(); col < t.n; col += GetBlockNum()) {
        const uint32_t begin = t.upper ? 0 : col + (t.k >= 256);
        const uint32_t end = t.upper ? col + (t.k < 256) : t.n;
        for (uint32_t row = begin; row < end; row += ROWS) {
            const uint32_t count = end - row < ROWS ? end - row : ROWS;
            const uint64_t source = uint64_t(col) * t.productLd + row;
            // Copy all depth partitions of one product with a strided transfer.
            const DataCopyExtParams load{
                uint16_t(t.parts), count * 4, uint32_t((t.productPlane - count) * 4),
                (ROWS - ((count + 7) / 8) * 8) / 8, 0};
            for (uint32_t plane = 0; plane < 3; ++plane) {
                DataCopyPad(
                    ub[plane * PARTS * ROWS], products[source + plane * stride], load,
                    DataCopyPadExtParams<float>{false, 0, 0, 0});
            }
            PipeBarrier<PIPE_ALL>();
            asc_vf_call<Merge>(data, t.parts, count);
            PipeBarrier<PIPE_ALL>();
            const bool repair = ub.template ReinterpretCast<uint32_t>().GetValue(FLAG) >= 0x7f800000u;
            if (t.k < 256 && row <= col && col < row + count) {
                ub.SetValue(OUTPUT + 2 * (col - row) + 1, 0.f);
            }
            PipeBarrier<PIPE_ALL>();
            DataCopyPad(out[2 * (uint64_t(col) * t.ldc + row)], ub[OUTPUT], DataCopyExtParams{1, count * 8, 0, 0, 0});
            PipeBarrier<PIPE_ALL>();
            if (repair) {
                AscendC::Simt::VF_CALL<Repair<T>>(
                    AscendC::Simt::Dim3(THREADS), (__gm__ const T*)a, (__gm__ float*)c,
                    (__ubuf__ const float*)(data + OUTPUT), t, row, col, count);
            }
        }
    }
}
} // namespace bulk_store

template <class T>
__aicore__ inline void WriteUnitProduct(GM_ADDR a, GM_ADDR c, GM_ADDR p, Cherk3mShape t)
{
    const auto block = AscendC::GetBlockIdx();
    const auto blocks = AscendC::GetBlockNum();
    const auto threads = AscendC::Simt::Dim3(THREADS);
    if (t.n >= 512 && t.n <= 8192 && t.parts <= bulk_store::PARTS) {
        bulk_store::Write<T>(a, c, p, t);
    } else {
        AscendC::Simt::VF_CALL<StoreUnitColumns<T>>(
            threads, (__gm__ const T*)a, (__gm__ float*)c, (__gm__ const float*)p, t, block, blocks);
    }
    if (t.k >= 256) {
        AscendC::Simt::VF_CALL<OrderedUnitDiagonal<T>>(threads, (__gm__ const T*)a, (__gm__ float*)c, t, block, blocks);
    }
}

// One warp owns one output. Distributing the reduction over lanes bounds the
// serial load chain on small matrices, where a separate Cube launch is costly.
__simt_vf__ __aicore__ LAUNCH_BOUND(256) inline void SmallUnitUpdate(
    __gm__ const float* a, __gm__ float* c, Cherk3mShape t, uint32_t block, uint32_t blocks)
{
    const uint32_t lane = threadIdx.x % 32;
    for (uint32_t pos = block * 8 + threadIdx.x / 32; pos < t.n * t.n; pos += blocks * 8) {
        const uint32_t row = pos % t.n, col = pos / t.n;
        if (t.upper ? row > col : row < col)
            continue;
        float rr = 0, ii = 0, mix = 0;
        for (uint32_t l = lane; l < t.k; l += 32) {
            const uint64_t x = 2 * (uint64_t(l) * t.lda + row), y = 2 * (uint64_t(l) * t.lda + col);
            const float xr = a[x], xi = a[x + 1], yr = a[y], yi = a[y + 1];
            rr += xr * yr;
            ii += xi * yi;
            mix += (xr + xi) * (yr - yi);
        }
        for (uint32_t step = 16; step; step >>= 1) {
            rr += __shfl_down(rr, step);
            ii += __shfl_down(ii, step);
            mix += __shfl_down(mix, step);
        }
        if (lane == 0) {
            float im = (mix - rr) + ii;
            if (row != col && !__builtin_isfinite(im)) {
                im = 0;
                for (uint32_t l = 0; l < t.k; ++l) {
                    const uint64_t x = 2 * (uint64_t(l) * t.lda + row), y = 2 * (uint64_t(l) * t.lda + col);
                    volatile float iy = a[x + 1] * a[y], ry = a[x] * a[y + 1];
                    im += iy - ry;
                }
            }
            const uint64_t dst = 2 * (uint64_t(col) * t.ldc + row);
            c[dst] = rr + ii;
            c[dst + 1] = row == col ? 0 : im;
        }
    }
}
} // namespace

__global__ __aicore__ void cherk3m_pack(GM_ADDR a, GM_ADDR w, Cherk3mShape t)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if (t.int8) {
        AscendC::Simt::VF_CALL<Pack<int8_t>>(
            AscendC::Simt::Dim3(THREADS), (__gm__ const int8_t*)a, (__gm__ float*)w, t, AscendC::GetBlockIdx(),
            AscendC::GetBlockNum());
    } else {
        AscendC::Simt::VF_CALL<Pack<float>>(
            AscendC::Simt::Dim3(THREADS), (__gm__ const float*)a, (__gm__ float*)w, t, AscendC::GetBlockIdx(),
            AscendC::GetBlockNum());
    }
}
__global__ __aicore__ void cherk3m_update(GM_ADDR a, GM_ADDR c, GM_ADDR p, Cherk3mShape t)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if (t.int8) {
        AscendC::Simt::VF_CALL<Update<int8_t>>(
            AscendC::Simt::Dim3(THREADS), (__gm__ const int8_t*)a, (__gm__ float*)c, (__gm__ const float*)p, t,
            AscendC::GetBlockIdx(), AscendC::GetBlockNum());
    } else {
        AscendC::Simt::VF_CALL<Update<float>>(
            AscendC::Simt::Dim3(THREADS), (__gm__ const float*)a, (__gm__ float*)c, (__gm__ const float*)p, t,
            AscendC::GetBlockIdx(), AscendC::GetBlockNum());
    }
}
__global__ __aicore__ void cherk_ex_unit_store(GM_ADDR a, GM_ADDR c, GM_ADDR p, Cherk3mShape t)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if (t.int8) {
        WriteUnitProduct<int8_t>(a, c, p, t);
    } else {
        WriteUnitProduct<float>(a, c, p, t);
    }
}

void CherkExUnitStore(const void* a, void* c, const void* p, Cherk3mShape t, uint32_t blocks, void* stream)
{
    cherk_ex_unit_store<<<blocks, nullptr, stream>>>((GM_ADDR)a, (GM_ADDR)c, (GM_ADDR)p, t);
}

__global__ __aicore__ void cherk3m_small_unit(GM_ADDR a, GM_ADDR c, Cherk3mShape t)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    AscendC::Simt::VF_CALL<SmallUnitUpdate>(
        AscendC::Simt::Dim3(THREADS), (__gm__ const float*)a, (__gm__ float*)c, t, AscendC::GetBlockIdx(),
        AscendC::GetBlockNum());
}
void Cherk3mSmallUnit(const void* a, void* c, Cherk3mShape t, uint32_t blocks, void* stream)
{
    cherk3m_small_unit<<<blocks, nullptr, stream>>>((GM_ADDR)a, (GM_ADDR)c, t);
}
void Cherk3mPack(const void* a, void* w, Cherk3mShape t, uint32_t blocks, void* stream)
{
    cherk3m_pack<<<blocks, nullptr, stream>>>((GM_ADDR)a, (GM_ADDR)w, t);
}
void Cherk3mUpdate(const void* a, void* c, const void* p, Cherk3mShape t, uint32_t blocks, void* stream)
{
    cherk3m_update<<<blocks, nullptr, stream>>>((GM_ADDR)a, (GM_ADDR)c, (GM_ADDR)p, t);
}
