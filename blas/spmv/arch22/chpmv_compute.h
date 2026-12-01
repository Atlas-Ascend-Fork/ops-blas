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
#include "kernel_operator.h"
#include "chpmv_tiling_data.h"

namespace chpmv {
__aicore__ inline uint64_t LaneBits(uint32_t lo, uint32_t hi)
{
    return lo >= hi ? 0 : (hi == 64 ? ~0ULL : (1ULL << hi) - 1) & (~0ULL << lo);
}
__aicore__ inline uint32_t Min(uint32_t a, uint32_t b) { return a < b ? a : b; }
// The first block is shortened so subsequent physical y boundaries align.
__aicore__ inline uint32_t BlockBegin(const ChpmvTilingData& t, uint32_t block)
{
    return block == 0 ? 0 : block * t.blockRows - t.rowBias;
}
__aicore__ inline uint32_t BlockEnd(const ChpmvTilingData& t, uint32_t block)
{
    return block + 1 == t.numBlocks ? t.n : (block + 1) * t.blockRows - t.rowBias;
}
struct Complex {
    float real;
    float imag;
};
__aicore__ inline Complex Add(Complex a, Complex b) { return {a.real + b.real, a.imag + b.imag}; }
__aicore__ inline Complex Mul(Complex a, Complex b)
{
    return {a.real * b.real - a.imag * b.imag, a.real * b.imag + a.imag * b.real};
}
template <typename Tensor>
__aicore__ inline Complex Load(const Tensor& p, int64_t i)
{
    return {p.GetValue(2 * i), p.GetValue(2 * i + 1)};
}
__aicore__ inline uint64_t Column(uint32_t col, const ChpmvTilingData& t)
{
    return t.upper ? uint64_t(col) * (uint64_t(col) + 1) / 2 : uint64_t(col) * (2 * uint64_t(t.n) - col + 1) / 2;
}
__aicore__ inline Complex Initial(const AscendC::GlobalTensor<float>& y, const ChpmvTilingData& t, uint32_t r)
{
    if (t.betaReal == 0 && t.betaImag == 0)
        return {0, 0};
    const auto v = Load(y, t.yStart + int64_t(r) * t.incy);
    return t.betaReal == 1 && t.betaImag == 0 ? v : Mul({t.betaReal, t.betaImag}, v);
}
// Keep Netlib's column order while moving diagonal and triangle decisions
// outside the inner loops. Packed column starts advance by their exact length.
template <bool PreScaled, typename Matrix, typename Vector>
__aicore__ inline void Direct(
    const Matrix& ap, const Vector& x, const Vector& ax, const ChpmvTilingData& t, uint32_t r, uint32_t begin,
    uint32_t end, Complex& out)
{
    uint64_t index = Column(begin, t) + r - (t.upper ? 0 : begin);
    int64_t xi = t.xStart + int64_t(begin) * t.incx;
    const Complex alpha{t.alphaReal, t.alphaImag};
    for (uint32_t c = begin; c < end; ++c) {
        Complex scaled;
        if constexpr (PreScaled)
            scaled = Load(ax, xi);
        else
            scaled = Mul(alpha, Load(x, xi));
        out = Add(out, Mul(scaled, Load(ap, index)));
        index += t.upper ? c + 1 : t.n - c - 1;
        xi += t.incx;
    }
}

template <typename Matrix, typename Vector>
__aicore__ inline void Mirror(
    const Matrix& ap, const Vector& x, const ChpmvTilingData& t, uint32_t r, uint32_t begin, uint32_t end, Complex& sum)
{
    uint64_t index = Column(r, t) + begin - (t.upper ? 0 : r);
    int64_t xi = t.xStart + int64_t(begin) * t.incx;
    for (uint32_t c = begin; c < end; ++c) {
        auto av = Load(ap, index);
        av.imag = -av.imag;
        sum = Add(sum, Mul(av, Load(x, xi)));
        ++index;
        xi += t.incx;
    }
}

template <bool PreScaled, typename Matrix, typename Vector>
__aicore__ inline Complex RowImpl(
    const Matrix& ap, const Vector& x, const AscendC::GlobalTensor<float>& y, const ChpmvTilingData& t, uint32_t r,
    const Vector& ax)
{
    auto out = Initial(y, t, r);
    if (t.alphaReal == 0 && t.alphaImag == 0)
        return out;
    const Complex alpha{t.alphaReal, t.alphaImag};
    Complex mirror{0, 0};
    if (t.upper)
        Mirror(ap, x, t, r, 0, r, mirror);
    else
        Direct<PreScaled>(ap, x, ax, t, r, 0, r, out);
    const float diag = ap.GetValue(2 * (Column(r, t) + (t.upper ? r : 0)));
    Complex scaled;
    if constexpr (PreScaled)
        scaled = Load(ax, t.xStart + int64_t(r) * t.incx);
    else
        scaled = Mul(alpha, Load(x, t.xStart + int64_t(r) * t.incx));
    // Materialize the two diagonal products before adding the prior row sum.
    volatile float diagonalReal = scaled.real * diag;
    volatile float diagonalImag = scaled.imag * diag;
    out = Add(out, {diagonalReal, diagonalImag});
    if (t.upper) {
        out = Add(out, Mul(alpha, mirror));
        Direct<PreScaled>(ap, x, ax, t, r, r + 1, t.n, out);
    } else {
        Mirror(ap, x, t, r, r + 1, t.n, mirror);
        out = Add(out, Mul(alpha, mirror));
    }
    return out;
}
// GM scalar reads are reserved for n <= CHPMV_SCALAR_MAX_N. ConfigureMatrix
// routes larger uncached inputs to the DMA window kernel, including strided x.
__aicore__ inline Complex Row(
    const AscendC::GlobalTensor<float>& ap, const AscendC::GlobalTensor<float>& x,
    const AscendC::GlobalTensor<float>& y, const ChpmvTilingData& t, uint32_t r)
{
    return RowImpl<false>(ap, x, y, t, r, x);
}
} // namespace chpmv
