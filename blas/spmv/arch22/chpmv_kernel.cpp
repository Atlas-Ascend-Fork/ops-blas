/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <cstddef>
#include "kernel_operator.h"
#include "chpmv_kernel.h"

#pragma clang fp contract(off)
#include "chpmv_compute.h"
#include "chpmv_vector.h"
#include "chpmv_scale.h"

__aicore__ inline void PrepareSmallAlpha(
    AscendC::LocalTensor<float> x, AscendC::LocalTensor<float> ax, const ChpmvTilingData& t)
{
    // Reuse alpha*x while preserving FP32 products and column order.
    for (uint32_t c = 0; c < t.n; ++c) {
        const auto value = chpmv::Mul({t.alphaReal, t.alphaImag}, chpmv::Load(x, c));
        ax.SetValue(2 * c, value.real);
        ax.SetValue(2 * c + 1, value.imag);
    }
}

template <bool Upper>
__aicore__ inline void SmallRows(
    AscendC::LocalTensor<float> ap, AscendC::LocalTensor<float> x, AscendC::LocalTensor<float> ax,
    AscendC::GlobalTensor<float> y, AscendC::LocalTensor<float> output, ChpmvTilingData t, uint32_t begin, uint32_t end)
{
    t.upper = Upper;
    for (uint32_t row = begin; row < end; ++row) {
        const auto result = chpmv::RowImpl<true>(ap, x, y, t, row, ax);
        output.SetValue(2 * (row - begin), result.real);
        output.SetValue(2 * (row - begin) + 1, result.imag);
    }
}

template <bool Shifted>
__aicore__ inline void SmallChpmv(GM_ADDR ap, GM_ADDR x, GM_ADDR y, const ChpmvTilingData& t)
{
    using namespace AscendC;
    GlobalTensor<float> aGm, xGm, yGm;
    aGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(ap));
    xGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(x));
    yGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(y));
    TPipe pipe;
    TBuf<TPosition::VECCALC> aBuffer, xBuffer, axBuffer, outBuffer;
    pipe.InitBuffer(aBuffer, CHPMV_SMALL_MATRIX_BYTES);
    pipe.InitBuffer(xBuffer, CHPMV_SMALL_X_BYTES);
    pipe.InitBuffer(outBuffer, CHPMV_SMALL_Y_BYTES);
    pipe.InitBuffer(axBuffer, CHPMV_SMALL_X_BYTES);
    auto aCache = aBuffer.Get<float>();
    auto xCache = xBuffer.Get<float>();
    auto output = outBuffer.Get<float>();
    auto ax = axBuffer.Get<float>();
    if (t.alphaReal != 0 || t.alphaImag != 0) {
        DataCopyPad(
            aCache, aGm, DataCopyExtParams{1, t.n * (t.n + 1) / 2 * 8, 0, 0, 0},
            DataCopyPadExtParams<float>{false, 0, 0, 0});
        DataCopyPad(xCache, xGm, DataCopyExtParams{1, t.n * 8, 0, 0, 0}, DataCopyPadExtParams<float>{false, 0, 0, 0});
        SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
        PrepareSmallAlpha(xCache, ax, t);
    }
    const uint32_t block = GetBlockIdx();
    const uint32_t begin = Shifted ? chpmv::BlockBegin(t, block) : block * t.blockRows;
    const uint32_t end = Shifted ? chpmv::BlockEnd(t, block) : begin + chpmv::Min(t.blockRows, t.n - begin);
    if (t.upper)
        SmallRows<true>(aCache, xCache, ax, yGm, output, t, begin, end);
    else
        SmallRows<false>(aCache, xCache, ax, yGm, output, t, begin, end);
    SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
    DataCopyPad(yGm[2 * begin], output, DataCopyExtParams{1, (end - begin) * 8, 0, 0, 0});
    SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
}

template <bool Shifted>
__aicore__ inline void ScalarChpmv(GM_ADDR ap, GM_ADDR x, GM_ADDR y, const ChpmvTilingData& t)
{
    // Host tiling restricts this path to n <= CHPMV_SCALAR_MAX_N.
    using namespace AscendC;
    GlobalTensor<float> aGm, xGm, yGm;
    aGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(ap));
    xGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(x));
    yGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(y));
    TPipe pipe;
    TBuf<TPosition::VECCALC> buffer;
    pipe.InitBuffer(buffer, CHPMV_ALIGNMENT);
    auto output = buffer.Get<float>();
    const uint32_t block = GetBlockIdx();
    const uint32_t begin = Shifted ? chpmv::BlockBegin(t, block) : block * t.blockRows;
    const uint32_t end = Shifted ? chpmv::BlockEnd(t, block) : begin + chpmv::Min(t.blockRows, t.n - begin);
    for (uint32_t row = begin; row < end; ++row) {
        const auto result = chpmv::Row(aGm, xGm, yGm, t, row);
        output.SetValue(0, result.real);
        output.SetValue(1, result.imag);
        SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
        DataCopyPad(yGm[2 * (t.yStart + int64_t(row) * t.incy)], output, DataCopyExtParams{1, 8, 0, 0, 0});
        SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
    }
}

template <bool Shifted>
__aicore__ inline void RunChpmv(GM_ADDR ap, GM_ADDR x, GM_ADDR y, const ChpmvTilingData& t)
{
    if (t.small == CHPMV_SCALAR_CACHE) {
        SmallChpmv<Shifted>(ap, x, y, t);
    } else if (t.vectorRows != 0) {
        if (t.windowX) {
            ChpmvVector<true, false, Shifted> kernel(t);
            kernel.Run(ap, x, y);
        } else {
            ChpmvVector<false, false, Shifted> kernel(t);
            kernel.Run(ap, x, y);
        }
    } else {
        ScalarChpmv<Shifted>(ap, x, y, t);
    }
}

extern "C" __global__ __aicore__ void chpmv_kernel(GM_ADDR ap, GM_ADDR x, GM_ADDR y, ChpmvTilingData t)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    RunChpmv<false>(ap, x, y, t);
}

extern "C" __global__ __aicore__ void chpmv_shifted_kernel(GM_ADDR ap, GM_ADDR x, GM_ADDR y, ChpmvTilingData t)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    RunChpmv<true>(ap, x, y, t);
}

extern "C" __global__ __aicore__ void chpmv_small_kernel(GM_ADDR ap, GM_ADDR x, GM_ADDR y, ChpmvTilingData t)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    ChpmvVector<false, true> kernel(t);
    kernel.Run(ap, x, y);
}

extern "C" __global__ __aicore__ void chpmv_small_shifted_kernel(GM_ADDR ap, GM_ADDR x, GM_ADDR y, ChpmvTilingData t)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    ChpmvVector<false, true, true> kernel(t);
    kernel.Run(ap, x, y);
}

// Prepared packed x has separate entries so the original single-core kernels
// do not carry both object layouts or the prepared-path selection branch.
extern "C" __global__ __aicore__ void chpmv_prepared_kernel(GM_ADDR ap, GM_ADDR x, GM_ADDR y, ChpmvTilingData t)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    ChpmvVector<false, true, false, false, false, true> kernel(t);
    kernel.Run(ap, x, y);
}
extern "C" __global__ __aicore__ void chpmv_prepared_shifted_kernel(GM_ADDR ap, GM_ADDR x, GM_ADDR y, ChpmvTilingData t)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    ChpmvVector<false, true, true, false, false, true> kernel(t);
    kernel.Run(ap, x, y);
}

// Unit-stride x has a separate entry so bounded clearing cannot alter
// the compiled scalar x-cache path used by non-unit strides.
extern "C" __global__ __aicore__ void chpmv_unit_x_kernel(GM_ADDR ap, GM_ADDR x, GM_ADDR y, ChpmvTilingData t)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    ChpmvVector<false, false, false, true> kernel(t);
    kernel.Run(ap, x, y);
}

extern "C" __global__ __aicore__ void chpmv_unit_x_shifted_kernel(GM_ADDR ap, GM_ADDR x, GM_ADDR y, ChpmvTilingData t)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    ChpmvVector<false, false, true, true> kernel(t);
    kernel.Run(ap, x, y);
}

extern "C" __global__ __aicore__ void chpmv_scale_kernel(GM_ADDR ap, GM_ADDR x, GM_ADDR y, ChpmvTilingData t)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    ChpmvScale<false> kernel(t);
    kernel.Run(y);
}

extern "C" __global__ __aicore__ void chpmv_scale_strided_kernel(GM_ADDR ap, GM_ADDR x, GM_ADDR y, ChpmvTilingData t)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    ChpmvScale<true> kernel(t);
    kernel.Run(y);
}

extern "C" __global__ __aicore__ void chpmv_scale_small_kernel(GM_ADDR ap, GM_ADDR x, GM_ADDR y, ChpmvTilingData t)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    ChpmvScale<false, 64> kernel(t);
    kernel.Run(y);
}

extern "C" __global__ __aicore__ void chpmv_scale_small_strided_kernel(
    GM_ADDR ap, GM_ADDR x, GM_ADDR y, ChpmvTilingData t)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    ChpmvScale<true, 64> kernel(t);
    kernel.Run(y);
}

// A bounded small scale avoids vector setup for sparse output blocks.
extern "C" __global__ __aicore__ void chpmv_scale_tiny_kernel(GM_ADDR ap, GM_ADDR x, GM_ADDR y, ChpmvTilingData t)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    using namespace AscendC;
    GlobalTensor<float> gm;
    gm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(y));
    TPipe pipe;
    TBuf<TPosition::VECCALC> buffer;
    pipe.InitBuffer(buffer, CHPMV_SCALE_TINY_MAX_ROWS * CHPMV_ALIGNMENT);
    auto output = buffer.Get<float>();
    const uint32_t block = GetBlockIdx();
    const uint32_t begin = chpmv::BlockBegin(t, block);
    const uint32_t end = chpmv::BlockEnd(t, block);
    const uint64_t stride = t.incy < 0 ? -t.incy : t.incy;
    const int64_t first = t.yStart + int64_t(t.incy < 0 ? end - 1 : begin) * t.incy;
    const chpmv::Complex beta{t.betaReal, t.betaImag};
    for (uint32_t i = 0; i < end - begin; ++i) {
        const auto result = chpmv::Mul(beta, chpmv::Load(gm, first + i * stride));
        const uint32_t at = i * (CHPMV_ALIGNMENT / sizeof(float));
        output.SetValue(at, result.real);
        output.SetValue(at + 1, result.imag);
    }
    SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
    DataCopyPad(
        gm[first * 2], output,
        DataCopyExtParams{
            static_cast<uint16_t>(end - begin), 2 * sizeof(float), 0,
            static_cast<uint32_t>((stride - 1) * 2 * sizeof(float)), 0});
    SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
}

extern "C" __global__ __aicore__ void chpmv_device_scalar_kernel(GM_ADDR ap, GM_ADDR x, GM_ADDR y, ChpmvTilingData t)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    AscendC::GlobalTensor<float> scalar;
    if (t.alphaAddress != 0) {
        scalar.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(t.alphaAddress));
        t.alphaReal = scalar.GetValue(0);
        t.alphaImag = scalar.GetValue(1);
    }
    if (t.betaAddress != 0) {
        scalar.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(t.betaAddress));
        t.betaReal = scalar.GetValue(0);
        t.betaImag = scalar.GetValue(1);
    }
    if (t.alphaReal == 0 && t.alphaImag == 0 && t.betaReal == 1 && t.betaImag == 0)
        return;
    // Preserve the host's bounded scalar/vector dispatch even when device alpha
    // is zero; the selected kernels already skip AP/x and compute only beta*y.
    if (t.small == CHPMV_VECTOR_CACHE || t.small == CHPMV_PREPARED_CACHE) {
        ChpmvVector<false, true, true> kernel(t);
        kernel.Run(ap, x, y);
    } else {
        RunChpmv<true>(ap, x, y, t);
    }
}

namespace {
const void* MatrixKernelSymbol(const ChpmvTilingData& t)
{
    if (t.windowX != 0) {
        return chpmv_pair_window_symbol(t.rowBias != 0);
    } else if (t.small == CHPMV_PAIR_CACHE) {
        return chpmv_pair_x_symbol(t.rowBias != 0);
    } else if (t.small == CHPMV_WIDE_X_CACHE) {
        return chpmv_wide_x_symbol(t.rowBias != 0);
    } else if (t.small == CHPMV_PAIRED_STRIDED_X_CACHE) {
        return chpmv_paired_strided_x_symbol(t.rowBias != 0);
    } else if (t.small == 0 && t.vectorRows != 0 && t.incx == 1) {
        return t.rowBias == 0 ? reinterpret_cast<const void*>(chpmv_unit_x_kernel) :
                                reinterpret_cast<const void*>(chpmv_unit_x_shifted_kernel);
    } else if (t.small == CHPMV_PREPARED_CACHE) {
        return t.rowBias == 0 ? reinterpret_cast<const void*>(chpmv_prepared_kernel) :
                                reinterpret_cast<const void*>(chpmv_prepared_shifted_kernel);
    } else if (t.rowBias != 0) {
        return t.small == CHPMV_VECTOR_CACHE ? reinterpret_cast<const void*>(chpmv_small_shifted_kernel) :
                                               reinterpret_cast<const void*>(chpmv_shifted_kernel);
    } else {
        return t.small == CHPMV_VECTOR_CACHE ? reinterpret_cast<const void*>(chpmv_small_kernel) :
                                               reinterpret_cast<const void*>(chpmv_kernel);
    }
}

const void* KernelSymbol(const ChpmvTilingData& t)
{
    if (t.alphaAddress != 0 || t.betaAddress != 0)
        return reinterpret_cast<const void*>(chpmv_device_scalar_kernel);
    if (t.small == CHPMV_SCALE_TINY)
        return reinterpret_cast<const void*>(chpmv_scale_tiny_kernel);
    if (t.small != CHPMV_SCALE_ONLY)
        return MatrixKernelSymbol(t);
    const uint64_t stride = t.incy < 0 ? -t.incy : t.incy;
    if (t.blockRows <= 64)
        return stride == 1 ? reinterpret_cast<const void*>(chpmv_scale_small_kernel) :
                             reinterpret_cast<const void*>(chpmv_scale_small_strided_kernel);
    return stride == 1 ? reinterpret_cast<const void*>(chpmv_scale_kernel) :
                         reinterpret_cast<const void*>(chpmv_scale_strided_kernel);
}
} // namespace

aclError chpmv_kernel_do(uint8_t* ap, uint8_t* x, uint8_t* y, ChpmvTilingData t, aclrtStream stream)
{
    aclrtFuncHandle function = nullptr;
    const void* symbol = KernelSymbol(t);
    const auto lookup = aclrtGetFuncBySymbol(symbol, &function);
    if (lookup != ACL_SUCCESS)
        return lookup;
    struct Arguments {
        uint8_t* ap;
        uint8_t* x;
        uint8_t* y;
        ChpmvTilingData tiling;
    } arguments{ap, x, y, t};
    static_assert(offsetof(Arguments, tiling) == 3 * sizeof(uint8_t*));
    return aclrtLaunchKernelWithHostArgs(
        function, t.numBlocks, stream, nullptr, &arguments, sizeof(arguments), nullptr, 0);
}
