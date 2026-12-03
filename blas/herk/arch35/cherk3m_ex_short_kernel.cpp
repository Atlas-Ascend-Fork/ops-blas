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

// Compact complex input can be loaded as one aligned real/imaginary pair.
using ShortComplex = float __attribute__((ext_vector_type(2)));

__simt_vf__ __aicore__ LAUNCH_BOUND(256) inline void PackContiguous(
    __gm__ const ShortComplex* a, __gm__ float* w, uint32_t total, uint32_t plane, bool conjugate, uint32_t block,
    uint32_t blocks)
{
    for (uint32_t index = block * THREADS + threadIdx.x; index < total; index += blocks * THREADS) {
        ShortComplex z = a[index];
        float im = conjugate ? -z[1] : z[1];
        w[index] = z[0];
        w[index + plane] = im;
        w[index + 2 * plane] = z[0] + im;
        w[index + 3 * plane] = z[0] - im;
    }
}

namespace short_depth {
using namespace AscendC;
constexpr uint32_t CHUNK = 4096, LANES = 64;
__simd_vf__ inline void Combine(__ubuf__ float* ub, uint32_t count, bool inspect)
{
    namespace V = AscendC::MicroAPI;
    auto all = V::CreateMask<float, V::MaskPattern::ALL>();
    V::RegTensor<uint32_t> exponents, largest, bits;
    V::Duplicate(exponents, uint32_t(0x7f800000));
    V::Duplicate(largest, uint32_t(0));
    for (uint32_t i = 0; i < count; i += LANES) {
        V::RegTensor<float> x, y, z, re, im, lo, hi;
        V::LoadAlign(x, ub + i);
        V::LoadAlign(y, ub + CHUNK + i);
        V::LoadAlign(z, ub + 2 * CHUNK + i);
        V::Add(re, x, y, all);
        V::Sub(im, z, x, all);
        V::Add(im, im, y, all);
        if (inspect) {
            V::And(bits, reinterpret_cast<V::RegTensor<uint32_t>&>(im), exponents, all);
            V::Max(largest, largest, bits, all);
        }
        V::Interleave(lo, hi, re, im);
        V::StoreAlign(ub + 3 * CHUNK + 2 * i, lo, all);
        V::StoreAlign(ub + 3 * CHUNK + 2 * i + LANES, hi, all);
    }
    if (inspect) {
        V::Reduce<V::ReduceType::MAX>(largest, largest, all);
        V::StoreAlign(reinterpret_cast<__ubuf__ uint32_t*>(ub + 5 * CHUNK), largest, all);
    }
}
__aicore__ inline void RepairChunk(
    const GlobalTensor<float>& a, LocalTensor<float>& ub, const Cherk3mShape& t, uint32_t row, uint32_t col,
    uint32_t count)
{
    for (uint32_t i = 0; i < count; ++i) {
        uint32_t cell = 3 * CHUNK + 2 * i + 1;
        if (row + i == col || __builtin_isfinite(ub.GetValue(cell)))
            continue;
        float im = 0;
        for (uint32_t l = 0; l < t.k; ++l) {
            const uint32_t x = 2 * (l * t.lda + row + i);
            const uint32_t y = 2 * (l * t.lda + col);
            volatile float ir = a.GetValue(x + 1) * a.GetValue(y);
            volatile float ri = a.GetValue(x) * a.GetValue(y + 1);
            im += ir - ri;
        }
        ub.SetValue(cell, im);
    }
}

__aicore__ inline void WriteTriangle(GM_ADDR input, GM_ADDR output, GM_ADDR products, Cherk3mShape t)
{
    GlobalTensor<float> p;
    GlobalTensor<float> c;
    GlobalTensor<float> a;
    p.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(products));
    c.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(output));
    a.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(input));
    LocalTensor<float> ub(TPosition::VECCALC, 0, 5 * CHUNK + LANES);
    auto ptr = reinterpret_cast<__ubuf__ float*>(ub.GetPhyAddr());
    const uint32_t plane = t.productPlane;
    for (uint32_t col = GetBlockIdx(); col < t.n; col += GetBlockNum()) {
        const uint32_t begin = t.upper ? 0 : col;
        const uint32_t end = t.upper ? col + 1 : t.n;
        for (uint32_t row = begin; row < end; row += CHUNK) {
            const uint32_t count = end - row > CHUNK ? CHUNK : end - row;
            const uint32_t pos = col * t.productLd + row;
            const DataCopyExtParams load{1, count * 4, 0, 0, 0};
            for (uint32_t j = 0; j < 3; ++j)
                DataCopyPad(ub[j * CHUNK], p[j * plane + pos], load, DataCopyPadExtParams<float>{false, 0, 0, 0});
            PipeBarrier<PIPE_ALL>();
            asc_vf_call<Combine>(ptr, count, !t.conjugate);
            PipeBarrier<PIPE_ALL>();
            if (!t.conjugate && ub.ReinterpretCast<uint32_t>().GetValue(5 * CHUNK) == 0x7f800000) {
                RepairChunk(a, ub, t, row, col, count);
            }
            if (row <= col && col < row + count)
                ub.SetValue(3 * CHUNK + 2 * (col - row) + 1, 0.f);
            PipeBarrier<PIPE_ALL>();
            DataCopyPad(c[2 * (col * t.ldc + row)], ub[3 * CHUNK], DataCopyExtParams{1, 8 * count, 0, 0, 0});
            PipeBarrier<PIPE_ALL>();
        }
    }
}
} // namespace short_depth
} // namespace

__global__ __aicore__ void cherk3m_pack_contiguous(GM_ADDR a, GM_ADDR w, Cherk3mShape t)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    AscendC::Simt::VF_CALL<PackContiguous>(
        AscendC::Simt::Dim3(THREADS), (__gm__ const ShortComplex*)a, (__gm__ float*)w, t.n * t.k,
        uint32_t(t.inputPlane), t.conjugate, AscendC::GetBlockIdx(), AscendC::GetBlockNum());
}
__global__ __aicore__ void cherk3m_store_single(GM_ADDR a, GM_ADDR c, GM_ADDR p, Cherk3mShape t)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    short_depth::WriteTriangle(a, c, p, t);
}
void Cherk3mPackContiguous(const void* a, void* w, Cherk3mShape t, uint32_t blocks, void* stream)
{
    cherk3m_pack_contiguous<<<blocks, nullptr, stream>>>((GM_ADDR)a, (GM_ADDR)w, t);
}
void Cherk3mStoreSingle(const void* a, void* c, const void* p, Cherk3mShape t, uint32_t blocks, void* stream)
{
    cherk3m_store_single<<<blocks, nullptr, stream>>>((GM_ADDR)a, (GM_ADDR)c, (GM_ADDR)p, t);
}
