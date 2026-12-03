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
#include "cherk3m_ex_kernel.h"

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

template <class T>
__simt_vf__ __aicore__ LAUNCH_BOUND(256) inline void Update(
    __gm__ const T* a, __gm__ float* c, __gm__ const float* products, Cherk3mShape t, uint32_t block, uint32_t blocks)
{
    for (uint64_t i = uint64_t(block) * THREADS + threadIdx.x; i < uint64_t(t.n) * t.n;
         i += uint64_t(blocks) * THREADS) {
        uint32_t row = i % t.n, col = i / t.n;
        if (t.upper ? row > col : row < col)
            continue;
        float re = 0, im = 0;
        if (products) {
            uint64_t pos = uint64_t(col) * t.productLd + row;
            uint64_t stride = t.parts * t.productPlane;
            for (uint32_t part = 0; part < t.parts; ++part, pos += t.productPlane) {
                const float p0 = products[pos];
                const float p1 = products[stride + pos];
                const float p2 = products[2 * stride + pos];
                re += p0 + p1;
                im += (p2 - p0) + p1;
            }
        } else if (t.alpha != 0) {
            DirectProduct(a, t, row, col, re, im);
        }
        // Gauss pre-addition may overflow before a representable imaginary
        // result is formed. Recover that component in the reference order.
        if (!t.conjugate && t.alpha != 0 && !__builtin_isfinite(im) && row != col) {
#pragma clang fp contract(off)
            im = 0;
            for (uint32_t l = 0; l < t.k; ++l) {
                uint64_t x = 2 * (uint64_t(l) * t.lda + row);
                uint64_t y = 2 * (uint64_t(l) * t.lda + col);
                float xr = a[x], xi = a[x + 1], yr = a[y], yi = a[y + 1];
                volatile float iy = xi * yr, ry = xr * yi;
                im += iy - ry;
            }
        }
        re *= t.alpha;
        im *= t.alpha;
        uint64_t dst = 2 * (uint64_t(col) * t.ldc + row);
        if (t.beta != 0) {
            re += t.beta * c[dst];
            if (row != col)
                im += t.beta * c[dst + 1];
        }
        c[dst] = re;
        c[dst + 1] = row == col ? 0.0f : im;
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
