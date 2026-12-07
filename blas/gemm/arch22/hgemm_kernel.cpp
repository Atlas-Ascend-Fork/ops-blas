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
#include "lib/matmul_intf.h"
#include "hgemm_kernel.h"

using namespace AscendC;
using namespace matmul;

namespace {
template <bool Trans>
using Operand = MatmulType<TPosition::GM, CubeFormat::ND, half, Trans>;
template <typename T>
using Result = MatmulType<TPosition::GM, CubeFormat::ND, T>;
template <uint32_t Tile>
constexpr MatmulShapeParams SHAPE{Tile, Tile, HGEMM_MAX_CUBE_K, Tile == HGEMM_WIDE_TILE ? 64 : 128, Tile, 128};
constexpr MatmulFuncParams FUNC{false, false, false, false, 0, IterateOrder::UNDEF, ScheduleType::INNER_PRODUCT,
                                true,  true};
constexpr MatmulBiasParams BIAS{false};
template <uint32_t Tile>
constexpr MatmulConfig CONFIG = GetMMConfig<MatmulConfigMode::CONFIG_MDL>(SHAPE<Tile>, FUNC, BIAS);
template <bool TA, bool TB, typename T, uint32_t Tile>
constexpr MatmulApiStaticTiling TILING =
    GetMatmulApiTiling<Operand<TB>, Operand<TA>, Result<T>, Result<float>>(CONFIG<Tile>);

// Public column-major storage is row-major storage for C^T = op(B)^T * op(A)^T.
// One Cube computes a complete output tile across K in FP32 before conversion.
template <bool TA, bool TB, typename T, uint32_t Tile>
__aicore__ inline void Multiply(GM_ADDR a, GM_ADDR b, GM_ADDR product, const HgemmLayout& t, TPipe& pipe)
{
    MatmulImpl<Operand<TB>, Operand<TA>, Result<T>, Result<float>, TILING<TA, TB, T, Tile>> mm;
    mm.SetSubBlockIdx(0);
    mm.Init(static_cast<const TCubeTiling*>(nullptr), &pipe);
    mm.DisableBias();
    mm.SetOrgShape(TB ? t.ldb : t.n, TA ? t.m : t.lda, TB ? t.k : t.ldb, TA ? t.lda : t.k, t.ldc);
    GlobalTensor<half> ag, bg;
    GlobalTensor<T> dst;
    ag.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(a));
    bg.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(b));
    dst.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(product));
    const uint32_t cols = (t.m + Tile - 1) / Tile;
    const uint32_t tiles = cols * ((t.n + Tile - 1) / Tile);
    for (uint32_t job = GetBlockIdx(); job < tiles * t.parts; job += GetBlockNum()) {
        const uint32_t part = job / tiles, tile = job % tiles;
        const uint32_t firstK = part * HGEMM_K_PANEL;
        const uint32_t k = t.parts == 1 ? uint32_t(t.k) : min(HGEMM_K_PANEL, uint32_t(t.k) - firstK);
        const uint32_t r = (tile / cols) * Tile, c = (tile % cols) * Tile;
        mm.SetSingleShape(min(Tile, uint32_t(t.n) - r), min(Tile, uint32_t(t.m) - c), k);
        mm.SetTensorA(
            bg[TB ? static_cast<uint64_t>(firstK) * t.ldb + r : static_cast<uint64_t>(r) * t.ldb + firstK], TB);
        mm.SetTensorB(
            ag[TA ? static_cast<uint64_t>(c) * t.lda + firstK : static_cast<uint64_t>(firstK) * t.lda + c], TA);
        mm.IterateAll(dst[(static_cast<uint64_t>(part) * t.n + r) * t.ldc + c], false);
        mm.End();
    }
}

template <typename T, uint32_t Tile = HGEMM_CUBE_TILE>
__aicore__ inline void DispatchCube(GM_ADDR a, GM_ADDR b, GM_ADDR product, const HgemmLayout& t, TPipe& pipe)
{
    if (t.transA) {
        if (t.transB)
            Multiply<true, true, T, Tile>(a, b, product, t, pipe);
        else
            Multiply<true, false, T, Tile>(a, b, product, t, pipe);
    } else {
        if (t.transB)
            Multiply<false, true, T, Tile>(a, b, product, t, pipe);
        else
            Multiply<false, false, T, Tile>(a, b, product, t, pipe);
    }
}

template <typename T>
__aicore__ inline void Load(LocalTensor<T> dst, GlobalTensor<T> src, uint32_t count)
{
    DataCopyExtParams p{1, static_cast<uint32_t>(count * sizeof(T)), 0, 0, 0};
    DataCopyPad(dst, src, p, DataCopyPadExtParams<T>{false, 0, 0, 0});
}

// The scalar B broadcast in the vector dot product uses exact IEEE FP16 promotion.
__aicore__ inline float DecodeHalf(uint16_t bits)
{
    uint32_t word = static_cast<uint32_t>(bits & 0x8000U) << 16;
    const uint32_t exponent = (bits >> 10) & 31U;
    uint32_t mantissa = bits & 1023U;
    if (exponent == 0 && mantissa != 0) {
        uint32_t e = 113;
        while ((mantissa & 1024U) == 0) {
            mantissa <<= 1;
            --e;
        }
        word |= (e << 23) | ((mantissa & 1023U) << 13);
    } else if (exponent != 0) {
        word |= ((exponent == 31U ? 255U : exponent + 112U) << 23) | (mantissa << 13);
    }
    union {
        uint32_t u;
        float f;
    } value;
    value.u = word;
    return value.f;
}

__aicore__ inline void CompensatedDot(
    const GlobalTensor<uint16_t>& ag, const GlobalTensor<uint16_t>& bg, LocalTensor<uint16_t> rawA,
    LocalTensor<float> av, LocalTensor<float> sum, LocalTensor<float> correction, LocalTensor<float> next,
    const HgemmLayout& t, uint32_t row, uint64_t col, uint32_t count)
{
    const uint32_t aligned = (count + 63U) / 64U * 64U;
    Duplicate(sum, 0.0f, aligned);
    Duplicate(next, 0.0f, aligned);
    Duplicate(correction, 0.0f, aligned);
    PipeBarrier<PIPE_ALL>();
    for (int k = 0; k < t.k; ++k) {
        if (t.transA) {
            for (uint32_t i = 0; i < count; ++i)
                rawA.SetValue(i, ag.GetValue(static_cast<uint64_t>(row + i) * t.lda + k));
        } else {
            Load(rawA, ag[static_cast<uint64_t>(k) * t.lda + row], count);
        }
        const uint64_t bi = t.transB ? uint64_t(k) * t.ldb + col : col * t.ldb + k;
        const float bv = DecodeHalf(bg.GetValue(bi));
        PipeBarrier<PIPE_ALL>();
        Cast(av, rawA.ReinterpretCast<half>(), RoundMode::CAST_NONE, count);
        PipeBarrier<PIPE_V>();
        Muls(av, av, bv, count); // product of two half values is exact in float
        PipeBarrier<PIPE_V>();
        Sub(av, av, correction, count);
        PipeBarrier<PIPE_V>();
        Add(next, sum, av, count);
        PipeBarrier<PIPE_V>();
        Sub(correction, next, sum, count);
        PipeBarrier<PIPE_V>();
        Sub(correction, correction, av, count);
        PipeBarrier<PIPE_V>();
        // Avoid inf - inf in the compensation when an operand is nonfinite.
        auto mask = av.ReinterpretCast<uint8_t>();
        Compare(mask, correction, correction, CMPMODE::EQ, aligned);
        PipeBarrier<PIPE_V>();
        Select(correction, mask, correction, 0.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE, aligned);
        PipeBarrier<PIPE_V>();
        DataCopy(sum, next, (count + 7U) / 8U * 8U);
        PipeBarrier<PIPE_ALL>();
    }
    Muls(sum, sum, t.alpha, count);
}

__aicore__ inline void ReduceProduct(
    LocalTensor<float> value, LocalTensor<float> old, const GlobalTensor<float>& pg, const HgemmLayout& t,
    uint32_t productLd, uint64_t pos, uint32_t count)
{
    Load(value, pg[pos], count);
    PipeBarrier<PIPE_ALL>();
    for (uint32_t part = 1; part < t.parts; ++part) {
        Load(old, pg[(uint64_t(part) * t.n) * productLd + pos], count);
        PipeBarrier<PIPE_ALL>();
        Add(value, value, old, count);
        PipeBarrier<PIPE_ALL>();
    }
    Muls(value, value, t.alpha, count);
}

__aicore__ inline void StoreOutput(
    const GlobalTensor<half>& cg, uint64_t out, LocalTensor<half> halfTile, LocalTensor<float> old,
    LocalTensor<float> value, float beta, uint32_t count)
{
    PipeBarrier<PIPE_ALL>();
    if (beta != 0.0f) {
        Load(halfTile, cg[out], count);
        PipeBarrier<PIPE_ALL>();
        Cast(old, halfTile, RoundMode::CAST_NONE, count);
        PipeBarrier<PIPE_V>();
        Axpy(value, old, beta, count);
        PipeBarrier<PIPE_V>();
    }
    Cast(halfTile, value, RoundMode::CAST_RINT, count);
    PipeBarrier<PIPE_ALL>();
    DataCopyPad(cg[out], halfTile, {1, count * 2U, 0, 0, 0});
    PipeBarrier<PIPE_ALL>();
}

__aicore__ inline uint32_t FinishTileSize(bool packed, uint32_t parts, uint64_t elements)
{
    // Transfer a larger contiguous block when every vector core still gets work.
    constexpr uint32_t LARGE_TILE = 8192;
    return packed && parts == 1 && elements >= uint64_t(GetBlockNum()) * LARGE_TILE ? LARGE_TILE : HGEMM_VECTOR_TILE;
}

template <bool Direct>
__aicore__ inline void Finish(GM_ADDR a, GM_ADDR b, GM_ADDR product, GM_ADDR c, HgemmLayout t, uint32_t productLd)
{
    const bool packed = !Direct && productLd == uint32_t(t.m) && t.ldc == t.m;
    const uint64_t elements = uint64_t(t.n) * t.m;
    const uint32_t tile = FinishTileSize(packed, t.parts, elements);
    TPipe pipe;
    TBuf<TPosition::VECCALC> valueBuf, oldBuf, halfBuf;
    pipe.InitBuffer(valueBuf, tile * sizeof(float));
    pipe.InitBuffer(oldBuf, tile * sizeof(float));
    pipe.InitBuffer(halfBuf, tile * sizeof(half));
    auto value = valueBuf.Get<float>();
    auto old = oldBuf.Get<float>();
    auto halfTile = halfBuf.Get<half>();
    TBuf<TPosition::VECCALC> correctionBuf, nextBuf;
    if constexpr (Direct) {
        pipe.InitBuffer(correctionBuf, tile * sizeof(float));
        pipe.InitBuffer(nextBuf, tile * sizeof(float));
    }
    GlobalTensor<half> cg;
    GlobalTensor<float> pg;
    GlobalTensor<uint16_t> ag, bg;
    cg.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(c));
    if (productLd)
        pg.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(product));
    if constexpr (Direct) {
        ag.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(a));
        bg.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(b));
    }
    const uint32_t chunks = (static_cast<uint32_t>(t.m) + tile - 1) / tile;
    const uint64_t tasks = packed ? (elements + tile - 1) / tile : uint64_t(t.n) * chunks;
    for (uint64_t task = GetBlockIdx(); task < tasks; task += GetBlockNum()) {
        const uint64_t col = task / chunks;
        const uint32_t row = (task % chunks) * tile;
        const uint32_t count =
            packed ? uint32_t(min(uint64_t(tile), elements - task * tile)) : min(tile, uint32_t(t.m) - row);
        const uint64_t out = packed ? task * tile : col * t.ldc + row;
        if constexpr (Direct) {
            CompensatedDot(
                ag, bg, halfTile.ReinterpretCast<uint16_t>(), old, value, correctionBuf.Get<float>(),
                nextBuf.Get<float>(), t, row, col, count);
        } else if (productLd) {
            const uint64_t pos = packed ? out : col * productLd + row;
            ReduceProduct(value, old, pg, t, productLd, pos, count);
        } else {
            Duplicate(value, 0.0f, count);
        }
        StoreOutput(cg, out, halfTile, old, value, t.beta, count);
    }
}
} // namespace

extern "C" __global__ __aicore__ __cube__ void hgemm_arch22_product(
    GM_ADDR a, GM_ADDR b, GM_ADDR product, HgemmLayout t, uint32_t halfOutput)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    AscendCUtils::SetOverflow(1);
    TPipe pipe;
    if (halfOutput && t.cubeTile == HGEMM_WIDE_TILE)
        DispatchCube<half, HGEMM_WIDE_TILE>(a, b, product, t, pipe);
    else if (halfOutput)
        DispatchCube<half>(a, b, product, t, pipe);
    else
        DispatchCube<float>(a, b, product, t, pipe);
}

extern "C" __global__ __aicore__ void hgemm_arch22_finish(GM_ADDR product, GM_ADDR c, HgemmLayout t, uint32_t productLd)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    AscendCUtils::SetOverflow(1);
    Finish<false>(nullptr, nullptr, product, c, t, productLd);
}

extern "C" __global__ __aicore__ void hgemm_arch22_direct(GM_ADDR a, GM_ADDR b, GM_ADDR c, HgemmLayout t)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    AscendCUtils::SetOverflow(1);
    Finish<true>(a, b, nullptr, c, t, 0);
}

void HgemmCube(
    uint32_t blocks, void* stream, GM_ADDR a, GM_ADDR b, GM_ADDR product, HgemmLayout layout, bool halfOutput)
{
    hgemm_arch22_product<<<blocks, nullptr, stream>>>(a, b, product, layout, static_cast<uint32_t>(halfOutput));
}

void HgemmFinish(uint32_t blocks, void* stream, GM_ADDR product, GM_ADDR c, HgemmLayout layout, uint32_t productLd)
{
    hgemm_arch22_finish<<<blocks, nullptr, stream>>>(product, c, layout, productLd);
}

void HgemmDirect(uint32_t blocks, void* stream, GM_ADDR a, GM_ADDR b, GM_ADDR c, HgemmLayout layout)
{
    hgemm_arch22_direct<<<blocks, nullptr, stream>>>(a, b, c, layout);
}

extern "C" __global__ __aicore__ void hgemm_arch22_copy(GM_ADDR src, GM_ADDR dst, HgemmCopyShape p)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    TBuf<TPosition::VECCALC> buffer;
    pipe.InitBuffer(buffer, HGEMM_COPY_ELEMENTS * sizeof(half));
    auto tile = buffer.Get<half>();
    GlobalTensor<half> in, out;
    in.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(src));
    out.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(dst));
    const uint32_t width = (p.rows + 15U) / 16U * 16U;
    const uint32_t group = min(128U, HGEMM_COPY_ELEMENTS / width);
    const uint32_t groups = (p.cols + group - 1) / group;
    for (uint32_t job = GetBlockIdx(); job < groups; job += GetBlockNum()) {
        const uint32_t col = job * group;
        const uint16_t n = min(group, p.cols - col);
        const DataCopyExtParams load{n, p.rows * 2U, (p.srcLd - p.rows) * 2U, 0, 0};
        DataCopyPad(
            tile, in[uint64_t(col) * p.srcLd], load, DataCopyPadExtParams<half>{true, 0, uint8_t(width - p.rows), 0});
        PipeBarrier<PIPE_ALL>();
        const uint32_t written = p.pad ? width : p.rows;
        const DataCopyExtParams store{n, written * 2U, 0, (p.dstLd - written) * 2U, 0};
        DataCopyPad(out[uint64_t(col) * p.dstLd], tile, store);
        PipeBarrier<PIPE_ALL>();
    }
    for (uint32_t col = p.cols + GetBlockIdx(); col < p.dstCols; col += GetBlockNum()) {
        Duplicate(tile, static_cast<half>(0), width);
        PipeBarrier<PIPE_ALL>();
        DataCopy(out[uint64_t(col) * p.dstLd], tile, width);
        PipeBarrier<PIPE_ALL>();
    }
}

void HgemmCopy(uint32_t blocks, void* stream, GM_ADDR src, GM_ADDR dst, HgemmCopyShape shape)
{
    hgemm_arch22_copy<<<blocks, nullptr, stream>>>(src, dst, shape);
}
