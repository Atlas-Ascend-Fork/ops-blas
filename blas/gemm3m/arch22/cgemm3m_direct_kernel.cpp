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

#include "cgemm3m_kernel.h"
#include "../../gemm_batched/arch22/cgemm_batched_float.h"

using namespace AscendC;

namespace {
constexpr float MAX_FINITE_FLOAT = 0x1.fffffep127F;
constexpr float LARGE_COMPONENT = 0x1p48F;
constexpr float RANGE_DOWN = 0x1p-80F;
constexpr float RANGE_UP = 0x1p80F;

struct ComplexValue {
    float real;
    float imag;
};

struct FloatSum {
    float main = 0.0F;
    float residue = 0.0F;

    __aicore__ inline void Add(float value)
    {
        const float next = main + value;
        const float carried = next - main;
        residue += (main - (next - carried)) + (value - carried);
        main = next;
    }

    __aicore__ inline float Value() const { return main + residue; }
};

struct DirectInputs {
    LocalTensor<float> a;
    LocalTensor<float> b;
    Cgemm3mDirectTilingData tiling;

    __aicore__ inline ComplexValue ReadA(uint32_t row, uint32_t inner) const
    {
        const uint32_t index = 2U * (tiling.ta == 0U ? inner * tiling.lda + row : row * tiling.lda + inner);
        const float imag = a.GetValue(index + 1U);
        return {a.GetValue(index), tiling.ta == 2U ? -imag : imag};
    }

    __aicore__ inline ComplexValue ReadB(uint32_t inner, uint32_t col) const
    {
        const uint32_t index = 2U * (tiling.tb == 0U ? col * tiling.ldb + inner : inner * tiling.ldb + col);
        const float imag = b.GetValue(index + 1U);
        return {b.GetValue(index), tiling.tb == 2U ? -imag : imag};
    }
};

__aicore__ inline bool IsFinite(float value) { return value <= MAX_FINITE_FLOAT && value >= -MAX_FINITE_FLOAT; }

__aicore__ inline bool IsLarge(const ComplexValue& value)
{
    return value.real > LARGE_COMPONENT || value.real < -LARGE_COMPONENT || value.imag > LARGE_COMPONENT ||
           value.imag < -LARGE_COMPONENT;
}

__aicore__ inline void AddAccurateProduct(FloatSum& sum, float lhs, float rhs)
{
    const float rounded = lhs * rhs;
    sum.Add(rounded);
    sum.Add(CgbtFma(lhs, rhs, -rounded));
}

template <bool replay, class Inputs>
__aicore__ inline ComplexValue ThreeProducts(
    const Inputs& input, uint32_t row, uint32_t col, float aScale, float bScale)
{
    FloatSum p0, p1, p2;
    for (uint32_t inner = 0; inner < input.tiling.k; ++inner) {
        const auto a = input.ReadA(row, inner);
        const auto b = input.ReadB(inner, col);
        const float ar = a.real * aScale;
        const float ai = a.imag * aScale;
        const float br = b.real * bScale;
        const float bi = b.imag * bScale;
        if constexpr (replay) {
            FloatSum aSum, bSum;
            aSum.Add(ar);
            aSum.Add(ai);
            bSum.Add(br);
            bSum.Add(bi);
            AddAccurateProduct(p0, ar, br);
            AddAccurateProduct(p1, ai, bi);
            AddAccurateProduct(p2, aSum.main, bSum.main);
            p2.Add(aSum.main * bSum.residue);
            p2.Add(aSum.residue * bSum.main);
            p2.Add(aSum.residue * bSum.residue);
        } else {
            p0.Add(ar * br);
            p1.Add(ai * bi);
            p2.Add((ar + ai) * (br + bi));
        }
    }
    FloatSum real, imag;
    real.Add(p0.main);
    real.Add(-p1.main);
    real.Add(p0.residue);
    real.Add(-p1.residue);
    imag.Add(p2.main);
    imag.Add(-p0.main);
    imag.Add(-p1.main);
    imag.Add(p2.residue);
    imag.Add(-p0.residue);
    imag.Add(-p1.residue);
    return {real.Value(), imag.Value()};
}

__aicore__ inline ComplexValue ApplyScalar(float sr, float si, const ComplexValue& value)
{
    const float directRe = sr == 0.0F ? 0.0F : sr * value.real;
    const float directIm = sr == 0.0F ? 0.0F : sr * value.imag;
    if (si == 0.0F) {
        return {directRe, directIm};
    }
    return {directRe - si * value.imag, directIm + si * value.real};
}

template <bool accurate, class Inputs>
__aicore__ inline ComplexValue ScaledDot(const Inputs& input, uint32_t row, uint32_t col)
{
    const auto& t = input.tiling;
    auto product = ThreeProducts<accurate>(input, row, col, 1.0F, 1.0F);
    if (IsFinite(product.real) && IsFinite(product.imag)) {
        return ApplyScalar(t.alphaRe, t.alphaIm, product);
    }

    bool scaleA = false;
    bool scaleB = false;
    for (uint32_t inner = 0; inner < t.k; ++inner) {
        const auto a = input.ReadA(row, inner);
        const auto b = input.ReadB(inner, col);
        if (!IsFinite(a.real) || !IsFinite(a.imag) || !IsFinite(b.real) || !IsFinite(b.imag)) {
            return ApplyScalar(t.alphaRe, t.alphaIm, product);
        }
        scaleA = scaleA || IsLarge(a);
        scaleB = scaleB || IsLarge(b);
    }
    // A finite dot can overflow in any of the three products before cancellation.
    // Replay with exact powers of two and restore the range after reconstruction.
    product = ThreeProducts<true>(input, row, col, scaleA ? RANGE_DOWN : 1.0F, scaleB ? RANGE_DOWN : 1.0F);
    product = ApplyScalar(t.alphaRe, t.alphaIm, product);
    if (scaleA) {
        product.real *= RANGE_UP;
        product.imag *= RANGE_UP;
    }
    if (scaleB) {
        product.real *= RANGE_UP;
        product.imag *= RANGE_UP;
    }
    return product;
}

struct SmallVectorProducts {
    LocalTensor<float> ar;
    LocalTensor<float> ai;
    LocalTensor<float> sum;
    LocalTensor<float> p0;
    LocalTensor<float> p1;
    LocalTensor<float> p2;

    __aicore__ inline void Run(const DirectInputs& input, uint32_t col)
    {
        const auto& t = input.tiling;
        Duplicate(p0, 0.0F, t.m);
        Duplicate(p1, 0.0F, t.m);
        Duplicate(p2, 0.0F, t.m);
        PipeBarrier<PIPE_V>();
        for (uint32_t inner = 0; inner < t.k; ++inner) {
            const auto b = input.ReadB(inner, col);
            const uint32_t offset = inner * t.lda;
            Axpy(p0, ar[offset], b.real, t.m);
            Axpy(p1, ai[offset], b.imag, t.m);
            Axpy(p2, sum[offset], b.real + b.imag, t.m);
            PipeBarrier<PIPE_V>();
        }
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
    }

    __aicore__ inline ComplexValue Output(const DirectInputs& input, uint32_t row, uint32_t col) const
    {
        const float r = p0.GetValue(row);
        const float i = p1.GetValue(row);
        const float s = p2.GetValue(row);
        const ComplexValue product{r - i, (s - r) - i};
        if (!IsFinite(product.real) || !IsFinite(product.imag) || IsLarge(product)) {
            return ScaledDot<false>(input, row, col);
        }
        return ApplyScalar(input.tiling.alphaRe, input.tiling.alphaIm, product);
    }
};

__aicore__ inline SmallVectorProducts PrepareVectorProducts(
    LocalTensor<float> scratch, LocalTensor<float> aLocal, uint32_t aPlane, uint32_t repeats, uint32_t length)
{
    SmallVectorProducts vector{
        scratch,
        scratch[aPlane],
        scratch[2U * aPlane],
        scratch[3U * aPlane],
        scratch[3U * aPlane + CGEMM3M_VECTOR_ROWS],
        scratch[3U * aPlane + 2U * CGEMM3M_VECTOR_ROWS]};
    if (aPlane != length) {
        Duplicate(aLocal[2U * length], 0.0F, 2U * (aPlane - length));
        PipeBarrier<PIPE_V>();
    }
    uint64_t unused = 0;
    const auto rpt = static_cast<uint16_t>(repeats);
    GatherMask(vector.ar, aLocal, 1, false, 0, {1, rpt, 8, 8}, unused);
    GatherMask(vector.ai, aLocal, 2, false, 0, {1, rpt, 8, 8}, unused);
    PipeBarrier<PIPE_V>();
    Add(vector.sum, vector.ar, vector.ai, length);
    PipeBarrier<PIPE_V>();
    return vector;
}

__aicore__ inline void LoadDirectOperands(
    GM_ADDR a, GM_ADDR b, LocalTensor<float> aLocal, LocalTensor<float> bLocal, uint32_t aBytes, uint32_t bBytes)
{
    GlobalTensor<float> aGm;
    GlobalTensor<float> bGm;
    aGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(a));
    bGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(b));
    const DataCopyPadExtParams<float> pad{false, 0U, 0U, 0.0F};
    DataCopyPad(aLocal, aGm, {1U, aBytes, 0U, 0U, 0U}, pad);
    DataCopyPad(bLocal, bGm, {1U, bBytes, 0U, 0U, 0U}, pad);
    SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
}

__aicore__ inline void ComputeDirectColumn(
    const DirectInputs& input, SmallVectorProducts& vector, LocalTensor<float> cLocal, uint32_t col, bool useVector,
    bool useBeta)
{
    const auto& tiling = input.tiling;
    if (useVector) {
        vector.Run(input, col);
    }
    for (uint32_t row = 0; row < tiling.m; ++row) {
        auto result = useVector ? vector.Output(input, row, col) : ScaledDot<false>(input, row, col);
        if (useBeta) {
            const ComplexValue old{cLocal.GetValue(2U * row), cLocal.GetValue(2U * row + 1U)};
            const auto addend = ApplyScalar(tiling.betaRe, tiling.betaIm, old);
            result.real += addend.real;
            result.imag += addend.imag;
        }
        cLocal.SetValue(2U * row, result.real);
        cLocal.SetValue(2U * row + 1U, result.imag);
    }
}

__aicore__ inline void StoreDirectColumn(
    const GlobalTensor<float>& cGm, LocalTensor<float> cLocal, uint64_t offset, const DataCopyExtParams& copyC,
    bool useBeta)
{
    SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
    DataCopyPad(cGm[offset], cLocal, copyC);
    if (useBeta) {
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    } else {
        SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
    }
}

__aicore__ inline bool InitProductBuffers(
    TPipe& pipe, TBuf<TPosition::VECCALC>& a, TBuf<TPosition::VECCALC>& b, TBuf<TPosition::VECCALC>& c,
    const Cgemm3mDirectTilingData& t)
{
    return pipe.InitBuffer(a, t.aBufferBytes) && pipe.InitBuffer(b, t.bBufferBytes) &&
           pipe.InitBuffer(c, t.cBufferBytes);
}
} // namespace

extern "C" __global__ __aicore__ void cgemm3m_direct_kernel(
    GM_ADDR a, GM_ADDR b, GM_ADDR c, Cgemm3mDirectTilingData tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    TBuf<TPosition::VECCALC> aBuffer;
    TBuf<TPosition::VECCALC> bBuffer;
    TBuf<TPosition::VECCALC> cBuffer;
    TBuf<TPosition::VECCALC> vectorBuffer;
    const bool useVector = tiling.vectorBufferBytes != 0U;
    if (!InitProductBuffers(pipe, aBuffer, bBuffer, cBuffer, tiling) ||
        (useVector && !pipe.InitBuffer(vectorBuffer, tiling.vectorBufferBytes))) {
        // Surface an unexpected allocation failure through the asynchronous runtime.
        AscendC::Trap();
        return;
    }
    auto aLocal = aBuffer.Get<float>();
    auto bLocal = bBuffer.Get<float>();
    auto cLocal = cBuffer.Get<float>();
    LoadDirectOperands(a, b, aLocal, bLocal, tiling.aCopyBytes, tiling.bCopyBytes);
    GlobalTensor<float> cGm;
    cGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(c));

    const DirectInputs input{aLocal, bLocal, tiling};
    SmallVectorProducts vector{};
    if (useVector) {
        const uint32_t repeats = tiling.aBufferBytes / CGEMM3M_DIRECT_REPEAT_BYTES;
        const uint32_t aPlane = tiling.aBufferBytes / (2U * sizeof(float));
        const uint32_t length = tiling.aCopyBytes / (2U * sizeof(float));
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        vector = PrepareVectorProducts(vectorBuffer.Get<float>(), aLocal, aPlane, repeats, length);
    }
    const DataCopyPadExtParams<float> pad{false, 0U, 0U, 0.0F};
    const bool useBeta = tiling.betaRe != 0.0F || tiling.betaIm != 0.0F;
    const DataCopyExtParams copyC{1U, tiling.cCopyBytes, 0U, 0U, 0U};
    for (uint32_t col = GetBlockIdx(); col < tiling.n; col += GetBlockNum()) {
        const uint64_t offset = 2ULL * col * tiling.ldc;
        if (useBeta) {
            DataCopyPad(cLocal, cGm[offset], copyC, pad);
            SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
        }
        if (useVector && col != static_cast<uint32_t>(GetBlockIdx())) {
            // The previous scalar epilogue still reads the vector product buffers.
            SetFlag<HardEvent::S_V>(EVENT_ID0);
            WaitFlag<HardEvent::S_V>(EVENT_ID0);
        }
        ComputeDirectColumn(input, vector, cLocal, col, useVector, useBeta);
        StoreDirectColumn(cGm, cLocal, offset, copyC, useBeta);
    }
}

void cgemm3m_direct_kernel_do(
    uint32_t blocks, void* stream, GM_ADDR a, GM_ADDR b, GM_ADDR c, Cgemm3mDirectTilingData tiling)
{
    cgemm3m_direct_kernel<<<blocks, nullptr, stream>>>(a, b, c, tiling);
}

namespace {
// One row of op(A) and one column of op(B), in reduction order.
struct DotInputs {
    LocalTensor<float> a;
    LocalTensor<float> b;
    Cgemm3mDirectTilingData tiling;
    uint32_t aStride;
    uint32_t bStride;

    __aicore__ inline ComplexValue ReadA(uint32_t, uint32_t inner) const
    {
        const uint32_t offset = inner * aStride;
        const float imag = a.GetValue(offset + 1U);
        return {a.GetValue(offset), tiling.ta == 2U ? -imag : imag};
    }

    __aicore__ inline ComplexValue ReadB(uint32_t inner, uint32_t) const
    {
        const uint32_t offset = inner * bStride;
        const float imag = b.GetValue(offset + 1U);
        return {b.GetValue(offset), tiling.tb == 2U ? -imag : imag};
    }
};

__aicore__ inline void LoadDotInput(
    LocalTensor<float> output, const GlobalTensor<float>& input, uint64_t complexOffset, uint32_t length,
    uint32_t stride)
{
    constexpr uint32_t elementBytes = 2U * sizeof(float);
    if (stride == 1U) {
        DataCopyPad(output, input[complexOffset * 2U], {1U, length * elementBytes, 0U, 0U, 0U}, {false, 0U, 0U, 0.0F});
    } else {
        const DataCopyExtParams copy{static_cast<uint16_t>(length), elementBytes, (stride - 1U) * elementBytes, 0U, 0U};
        DataCopyPad(output, input[complexOffset * 2U], copy, {true, 0U, 6U, 0.0F});
    }
}

__aicore__ inline void ComputeDotRows(
    const DotInputs& input, const GlobalTensor<float>& aGm, LocalTensor<float> output, uint32_t firstRow,
    uint32_t count, uint32_t aStep, bool useBeta)
{
    const auto& t = input.tiling;
    for (uint32_t localRow = 0; localRow < count; ++localRow) {
        const uint64_t row = firstRow + localRow;
        const uint64_t aOffset = t.ta == 0U ? row : row * t.lda;
        LoadDotInput(input.a, aGm, aOffset, t.k, aStep);
        SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
        auto result = ScaledDot<true>(input, 0U, 0U);
        if (useBeta) {
            const auto previous =
                ApplyScalar(t.betaRe, t.betaIm, {output.GetValue(2U * localRow), output.GetValue(2U * localRow + 1U)});
            result.real += previous.real;
            result.imag += previous.imag;
        }
        output.SetValue(2U * localRow, result.real);
        output.SetValue(2U * localRow + 1U, result.imag);
        if (localRow + 1U < count) {
            SetFlag<HardEvent::S_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::S_MTE2>(EVENT_ID0);
        }
    }
}
} // namespace

extern "C" __global__ __aicore__ void cgemm3m_precise_dot_kernel(
    GM_ADDR a, GM_ADDR b, GM_ADDR c, Cgemm3mDirectTilingData t)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    constexpr uint32_t rowsPerTile = CGEMM3M_DOT_ROWS_PER_TILE;
    TPipe pipe;
    TBuf<TPosition::VECCALC> aBuffer;
    TBuf<TPosition::VECCALC> bBuffer;
    TBuf<TPosition::VECCALC> cBuffer;
    const uint32_t aStep = t.ta == 0U ? t.lda : 1U;
    const uint32_t bStep = t.tb == 0U ? 1U : t.ldb;
    const uint32_t aStride = aStep == 1U ? 2U : CGEMM3M_UB_BLOCK_BYTES / sizeof(float);
    const uint32_t bStride = bStep == 1U ? 2U : CGEMM3M_UB_BLOCK_BYTES / sizeof(float);
    if (!InitProductBuffers(pipe, aBuffer, bBuffer, cBuffer, t)) {
        AscendC::Trap();
        return;
    }
    const DotInputs input{aBuffer.Get<float>(), bBuffer.Get<float>(), t, aStride, bStride};
    auto output = cBuffer.Get<float>();
    GlobalTensor<float> aGm;
    GlobalTensor<float> bGm;
    GlobalTensor<float> cGm;
    aGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(a));
    bGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(b));
    cGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(c));

    const bool useBeta = t.betaRe != 0.0F || t.betaIm != 0.0F;
    const uint32_t rowTiles = (t.m + rowsPerTile - 1U) / rowsPerTile;
    const uint64_t tiles = static_cast<uint64_t>(rowTiles) * t.n;
    for (uint64_t tile = GetBlockIdx(); tile < tiles; tile += GetBlockNum()) {
        const uint32_t firstRow = static_cast<uint32_t>(tile % rowTiles) * rowsPerTile;
        const uint64_t col = tile / rowTiles;
        const uint32_t count = min(rowsPerTile, t.m - firstRow);
        const uint64_t outputOffset = (col * t.ldc + firstRow) * 2U;
        const uint64_t bOffset = t.tb == 0U ? col * t.ldb : col;
        const DataCopyExtParams copyC{1U, count * 2U * static_cast<uint32_t>(sizeof(float)), 0U, 0U, 0U};
        LoadDotInput(input.b, bGm, bOffset, t.k, bStep);
        if (useBeta) {
            DataCopyPad(output, cGm[outputOffset], copyC, {false, 0U, 0U, 0.0F});
        }
        ComputeDotRows(input, aGm, output, firstRow, count, aStep, useBeta);
        SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
        DataCopyPad(cGm[outputOffset], output, copyC);
        // The following tile's operand loads and scalar reads both follow this fence.
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    }
}

void cgemm3m_precise_dot_kernel_do(
    uint32_t blocks, void* stream, GM_ADDR a, GM_ADDR b, GM_ADDR c, Cgemm3mDirectTilingData t)
{
    cgemm3m_precise_dot_kernel<<<blocks, nullptr, stream>>>(a, b, c, t);
}
