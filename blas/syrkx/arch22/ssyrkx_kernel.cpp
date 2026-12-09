/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "ssyrkx_kernel.h"

#include <cstddef>
#include <cstdint>

#include "kernel_operator.h"
#include "lib/matmul_intf.h"

using namespace AscendC;

namespace {

constexpr uint32_t SSYRKX_COMBINE_CHUNK = 4096U;
constexpr uint32_t SSYRKX_COMBINE_SCAN_ROWS = 512U;
constexpr uint32_t SSYRKX_FLOATS_PER_BLOCK = 8U;
constexpr uint32_t SSYRKX_COL_BAND = 8U;
constexpr uint32_t SSYRKX_DIRECT_MAX_AB_FLOATS = 8192U;
constexpr uint32_t SSYRKX_DIRECT_MAX_TILE_FLOATS = 2048U; // 4 cols * 512 rows
constexpr uint32_t SSYRKX_DIRECT_MAX_ROW_TILE = 512U;
constexpr uint32_t SSYRKX_DIRECT_MAX_B_FLOATS = 4096U;
constexpr uint32_t SSYRKX_DIRECT_MAX_BANDS_PER_BATCH = 64U;
constexpr uint32_t SSYRKX_SAFE_SUB_ROWS = 512U;
constexpr uint32_t SSYRKX_SAFE_K_TILE = 16U;
constexpr uint32_t SSYRKX_FLAG_SLOT_U32 = 8U; // 32 bytes per core slot
constexpr float SSYRKX_SCALE_DOWN_F = 2.1175823681357508e-22F; // 2^-72
constexpr float SSYRKX_INPUT_SAFE_THRESH = 1.0e10F;

__aicore__ inline uint32_t AlignUpU32(uint32_t v, uint32_t a)
{
    if (a == 0U) {
        return v;
    }
    return ((v + a - 1U) / a) * a;
}

__aicore__ inline uint32_t FloatToBits(float x)
{
    union {
        float f;
        uint32_t u;
    } v{};
    v.f = x;
    return v.u;
}

__aicore__ inline float BitsToFloat(uint32_t u)
{
    union {
        float f;
        uint32_t u;
    } v{};
    v.u = u;
    return v.f;
}

__aicore__ inline bool FloatAbsLeThresh(float x, float thresh)
{
    if (!(thresh >= 0.0F)) {
        return false;
    }
    const float ax = BitsToFloat(FloatToBits(x) & 0x7FFFFFFFU);
    return (ax <= thresh);
}

// Pure-FP32 extended-exponent double-float (value = (hi + lo) * 2^e, |hi| in [1, 2), ~48-bit
// mantissa) for overflow-free, cancellation-safe rare fallback paths on dav-2201 where hardware
// FP64 is unavailable in __aicore__.
struct ExtF32 {
    float hi;
    float lo;
    int32_t e;
    bool special;
};

__aicore__ inline void TwoSumF32(float a, float b, float& s, float& err)
{
    s = a + b;
    const float v = s - a;
    err = (a - (s - v)) + (b - v);
}

__aicore__ inline void TwoProdNormF32(float a, float b, float& p, float& err)
{
    // Veltkamp split for 24-bit IEEE-754 binary32 (2^12 + 1 = 4097); |a|, |b| in [1, 2).
    const float cA = 4097.0F * a;
    const float aHi = cA - (cA - a);
    const float aLo = a - aHi;
    const float cB = 4097.0F * b;
    const float bHi = cB - (cB - b);
    const float bLo = b - bHi;
    p = a * b;
    err = (((aHi * bHi - p) + aHi * bLo) + aLo * bHi) + aLo * bLo;
}

__aicore__ inline ExtF32 ExtNormalize(float hi, float lo, int32_t e)
{
    float s = 0.0F;
    float err = 0.0F;
    TwoSumF32(hi, lo, s, err);
    if (s == 0.0F) {
        if (err == 0.0F) {
            return ExtF32{s, 0.0F, 0, false};
        }
        s = err;
        err = 0.0F;
    }
    uint32_t u = FloatToBits(s);
    uint32_t expBits = (u >> 23U) & 0xFFU;
    if (expBits == 0xFFU) {
        return ExtF32{s, 0.0F, 0, true};
    }
    if (expBits == 0U) {
        s *= 16777216.0F; // 2^24
        err *= 16777216.0F;
        e -= 24;
        u = FloatToBits(s);
        expBits = (u >> 23U) & 0xFFU;
    }
    const int32_t shift = static_cast<int32_t>(expBits) - 127;
    e += shift;
    const float sNorm = BitsToFloat((u & 0x807FFFFFU) | 0x3F800000U);
    float errNorm = 0.0F;
    if (err != 0.0F) {
        uint32_t eu = FloatToBits(err);
        uint32_t eExp = (eu >> 23U) & 0xFFU;
        if (eExp == 0xFFU) {
            return ExtF32{err, 0.0F, 0, true};
        }
        int32_t eExtra = 0;
        if (eExp == 0U) {
            err *= 16777216.0F;
            eExtra = -24;
            eu = FloatToBits(err);
            eExp = (eu >> 23U) & 0xFFU;
        }
        const int32_t newE = static_cast<int32_t>(eExp) - 127 + eExtra - shift;
        if (newE >= -126 && newE <= 127) {
            errNorm = BitsToFloat((eu & 0x807FFFFFU) | (static_cast<uint32_t>(newE + 127) << 23U));
        }
    }
    return ExtF32{sNorm, errNorm, e, false};
}

__aicore__ inline ExtF32 ExtFromFloat(float x, int32_t extraExp = 0)
{
    return ExtNormalize(x, 0.0F, extraExp);
}

__aicore__ inline ExtF32 ExtMul(const ExtF32& a, const ExtF32& b)
{
    if (a.special || b.special) {
        return ExtFromFloat(a.hi * b.hi);
    }
    if (a.hi == 0.0F || b.hi == 0.0F) {
        return ExtF32{a.hi * b.hi, 0.0F, 0, false};
    }
    float pHi = 0.0F;
    float pLo = 0.0F;
    TwoProdNormF32(a.hi, b.hi, pHi, pLo);
    pLo += a.hi * b.lo + a.lo * b.hi;
    return ExtNormalize(pHi, pLo, a.e + b.e);
}

__aicore__ inline ExtF32 ExtAdd(ExtF32 a, ExtF32 b)
{
    if (a.special || b.special) {
        if (a.special && b.special) {
            return ExtFromFloat(a.hi + b.hi);
        }
        return a.special ? a : b;
    }
    if (a.hi == 0.0F) {
        return b;
    }
    if (b.hi == 0.0F) {
        return a;
    }
    if (a.e < b.e) {
        const ExtF32 tmp = a;
        a = b;
        b = tmp;
    }
    const int32_t diff = a.e - b.e;
    if (diff > 54) {
        return a;
    }
    const float pow2 = BitsToFloat(static_cast<uint32_t>(127 - diff) << 23U);
    const float bHiScaled = b.hi * pow2;
    const float bLoScaled = b.lo * pow2;
    float s1 = 0.0F;
    float e1 = 0.0F;
    TwoSumF32(a.hi, bHiScaled, s1, e1);
    float s2 = 0.0F;
    float e2 = 0.0F;
    TwoSumF32(a.lo, bLoScaled, s2, e2);
    e1 += s2;
    float t1 = 0.0F;
    float t2 = 0.0F;
    TwoSumF32(s1, e1, t1, t2);
    t2 += e2;
    return ExtNormalize(t1, t2, a.e);
}

__aicore__ inline float ExtToFloat(const ExtF32& a)
{
    if (a.special || a.hi == 0.0F) {
        return a.hi;
    }
    if (a.e > 127) {
        return (a.hi < 0.0F) ? BitsToFloat(0xFF800000U) : BitsToFloat(0x7F800000U);
    }
    if (a.e >= -126) {
        const uint32_t u = FloatToBits(a.hi);
        const uint32_t expBits = static_cast<uint32_t>(a.e + 127);
        return BitsToFloat((u & 0x807FFFFFU) | (expBits << 23U));
    }
    if (a.e < -150) {
        return (a.hi < 0.0F) ? -0.0F : 0.0F;
    }
    const uint32_t u = FloatToBits(a.hi);
    const uint32_t expBits = static_cast<uint32_t>(a.e + 24 + 127);
    return BitsToFloat((u & 0x807FFFFFU) | (expBits << 23U)) * 5.9604644775390625e-8F; // 2^-24
}

__aicore__ inline bool CheckMaskAllOnes(const LocalTensor<uint8_t>& maskUb, uint32_t count64)
{
    auto bits = maskUb.ReinterpretCast<uint64_t>();
    const uint32_t words = count64 / 64U;
    uint64_t acc = ~0ULL;
    for (uint32_t w = 0U; w < words; ++w) {
        acc &= bits.GetValue(w);
    }
    return acc == ~0ULL;
}

__aicore__ inline void FillCompareMask(
    const LocalTensor<uint8_t>& maskDst, const LocalTensor<float>& absTmp,
    const LocalTensor<float>& src, uint32_t vecLen, uint32_t count64, float thresh)
{
    Abs(absTmp, src, vecLen);
    if (count64 > vecLen) {
        Duplicate(absTmp[vecLen], 0.0F, count64 - vecLen);
    }
    PipeBarrier<PIPE_V>();
    Compares(maskDst, absTmp, thresh, CMPMODE::LE, count64);
}

__aicore__ inline void AccumulateSafeMask(
    const LocalTensor<uint16_t>& accU16, const LocalTensor<uint8_t>& chunkMask,
    const LocalTensor<float>& absTmp, const LocalTensor<float>& src,
    uint32_t vecLen, float thresh)
{
    const uint32_t count64 = AlignUpU32(vecLen, 64U);
    auto chunkU16 = chunkMask.ReinterpretCast<uint16_t>();
    if (count64 < 4096U) {
        Duplicate(chunkU16, static_cast<uint16_t>(0xFFFFU), 256U);
        PipeBarrier<PIPE_V>();
    }
    FillCompareMask(chunkMask, absTmp, src, vecLen, count64, thresh);
    PipeBarrier<PIPE_V>();
    And(accU16, accU16, chunkU16, 256U);
}

// Check tensor <= thresh in chunks of up to scratchCap (<= 4096) with a single V->S sync.
__aicore__ inline bool CheckTensorSafeChunked(
    const LocalTensor<float>& src, const LocalTensor<float>& absTmp,
    const LocalTensor<uint8_t>& accMask, const LocalTensor<uint8_t>& chunkMask,
    uint32_t totalFloats, uint32_t scratchCap, float thresh)
{
    if (!(thresh >= 0.0F)) {
        return false;
    }
    auto accU16 = accMask.ReinterpretCast<uint16_t>();
    Duplicate(accU16, static_cast<uint16_t>(0xFFFFU), 256U);
    PipeBarrier<PIPE_V>();

    for (uint32_t off = 0U; off < totalFloats; off += scratchCap) {
        const uint32_t len = (off + scratchCap > totalFloats) ? (totalFloats - off) : scratchCap;
        AccumulateSafeMask(accU16, chunkMask, absTmp, src[off], len, thresh);
        PipeBarrier<PIPE_V>();
    }
    SetFlag<HardEvent::V_S>(EVENT_ID0);
    WaitFlag<HardEvent::V_S>(EVENT_ID0);
    const bool ok = CheckMaskAllOnes(accMask, 4096U);
    SetFlag<HardEvent::S_V>(EVENT_ID0);
    WaitFlag<HardEvent::S_V>(EVENT_ID0);
    return ok;
}

// ---------------------------------------------------------------------------
// Phase 0 (optional for unaligned thin-K trans=T/C): Fast AIV transpose of A & B
// from k x n (column-major) into n x k (column-major, dstLd = AlignUp(n, 8)),
// while recording per-core extreme-value risk flags for zero-cost Combine check.
// ---------------------------------------------------------------------------
struct TransposeTaskCtx {
    GlobalTensor<float> srcGm;
    GlobalTensor<float> dstGm;
    LocalTensor<uint32_t> idxU32;
    LocalTensor<float> absUb;
    LocalTensor<uint16_t> accU16;
    LocalTensor<uint8_t> maskChunk;
    uint32_t ld;
    bool compact;
};

__aicore__ inline void RunOneTransposeTask(
    TQue<QuePosition::VECIN, 1>& inQue, TQue<QuePosition::VECOUT, 1>& outQue,
    const TransposeTaskCtx& ctx, uint32_t row0, uint32_t rowLen, const SsyrkxTransposeTilingData& t)
{
    const uint32_t lenPad = AlignUpU32(rowLen, SSYRKX_FLOATS_PER_BLOCK);
    const DataCopyPadExtParams<float> padNoZero{false, 0U, 0U, 0.0F};

    LocalTensor<float> rawIn = inQue.AllocTensor<float>();
    if (ctx.compact) {
        const DataCopyExtParams inParams{1U, rowLen * t.k * static_cast<uint32_t>(sizeof(float)), 0U, 0U, 0U};
        DataCopyPad(rawIn, ctx.srcGm[static_cast<uint64_t>(row0) * ctx.ld], inParams, padNoZero);
    } else {
        // DataCopyPad GM->UB aligns each block to 32B (kPad8 floats); explicit rightPad keeps stride self-evident.
        const uint32_t kPad8 = AlignUpU32(t.k, SSYRKX_FLOATS_PER_BLOCK);
        const uint8_t kRightPad = static_cast<uint8_t>(kPad8 - t.k);
        const DataCopyPadExtParams<float> kPadParams{kRightPad != 0U, 0U, kRightPad, 0.0F};
        const DataCopyExtParams inParams{
            static_cast<uint16_t>(rowLen), t.k * static_cast<uint32_t>(sizeof(float)),
            (ctx.ld - t.k) * static_cast<uint32_t>(sizeof(float)), 0U, 0U};
        DataCopyPad(rawIn, ctx.srcGm[static_cast<uint64_t>(row0) * ctx.ld], inParams, kPadParams);
    }
    inQue.EnQue(rawIn);

    LocalTensor<float> rawLoc = inQue.DeQue<float>();
    LocalTensor<float> outLoc = outQue.AllocTensor<float>();
    if (lenPad > rowLen) {
        Duplicate(outLoc, 0.0F, t.k * lenPad);
        PipeBarrier<PIPE_V>();
    }
    for (uint32_t p = 0U; p < t.k; ++p) {
        Gather(outLoc[p * lenPad], rawLoc, ctx.idxU32, p * static_cast<uint32_t>(sizeof(float)), rowLen);
    }
    PipeBarrier<PIPE_V>();
    inQue.FreeTensor(rawLoc);

    const uint32_t totalOut = t.k * lenPad;
    for (uint32_t off = 0U; off < totalOut; off += 4096U) {
        const uint32_t clen = (off + 4096U > totalOut) ? (totalOut - off) : 4096U;
        AccumulateSafeMask(ctx.accU16, ctx.maskChunk, ctx.absUb, outLoc[off], clen, SSYRKX_INPUT_SAFE_THRESH);
        PipeBarrier<PIPE_V>();
    }

    outQue.EnQue(outLoc);
    LocalTensor<float> outReady = outQue.DeQue<float>();
    const DataCopyExtParams outParams{
        static_cast<uint16_t>(t.k), rowLen * static_cast<uint32_t>(sizeof(float)), 0U,
        (t.dstLd - rowLen) * static_cast<uint32_t>(sizeof(float)), 0U};
    DataCopyPad(ctx.dstGm[row0], outReady, outParams);
    outQue.FreeTensor(outReady);
}

__aicore__ inline void InitTransposeGatherIdx(
    const LocalTensor<int32_t>& idxI32, uint32_t rowTilePad, uint32_t strideFloats)
{
    CreateVecIndex(idxI32, 0, rowTilePad);
    PipeBarrier<PIPE_V>();
    Muls(idxI32, idxI32, static_cast<int32_t>(strideFloats * static_cast<uint32_t>(sizeof(float))), rowTilePad);
    PipeBarrier<PIPE_V>();
}

__aicore__ inline void StoreTransposeRiskFlag(
    const GlobalTensor<uint32_t>& flagGm, const LocalTensor<uint8_t>& maskAcc,
    const LocalTensor<uint32_t>& flagUb, uint32_t coreIdx)
{
    SetFlag<HardEvent::V_S>(EVENT_ID0);
    WaitFlag<HardEvent::V_S>(EVENT_ID0);
    flagUb.SetValue(0U, CheckMaskAllOnes(maskAcc, 4096U) ? 0U : 1U);
    for (uint32_t i = 1U; i < SSYRKX_FLAG_SLOT_U32; ++i) {
        flagUb.SetValue(i, 0U);
    }
    PipeBarrier<PIPE_ALL>();
    const DataCopyExtParams flagParams{
        1U, SSYRKX_FLAG_SLOT_U32 * static_cast<uint32_t>(sizeof(uint32_t)), 0U, 0U, 0U};
    DataCopyPad(flagGm[coreIdx * SSYRKX_FLAG_SLOT_U32], flagUb, flagParams);
    PipeBarrier<PIPE_ALL>();
}

struct TransposePipeState {
    TPipe pipe;
    TQue<QuePosition::VECIN, 1> inQue;
    TQue<QuePosition::VECOUT, 1> outQue;
    TBuf<TPosition::VECCALC> absBuf;
    TBuf<TPosition::VECCALC> idxBufA;
    TBuf<TPosition::VECCALC> idxBufB;
    TBuf<TPosition::VECCALC> maskBuf;
    TBuf<TPosition::VECCALC> flagBuf;

    __aicore__ inline void Init()
    {
        pipe.InitBuffer(inQue, 2, SSYRKX_DIRECT_MAX_AB_FLOATS * sizeof(float));
        pipe.InitBuffer(outQue, 2, SSYRKX_DIRECT_MAX_AB_FLOATS * sizeof(float));
        pipe.InitBuffer(absBuf, 4096U * sizeof(float));
        pipe.InitBuffer(idxBufA, SSYRKX_DIRECT_MAX_ROW_TILE * sizeof(int32_t));
        pipe.InitBuffer(idxBufB, SSYRKX_DIRECT_MAX_ROW_TILE * sizeof(int32_t));
        pipe.InitBuffer(maskBuf, 1024U);
        pipe.InitBuffer(flagBuf, SSYRKX_FLAG_SLOT_U32 * sizeof(uint32_t));
    }
};

__aicore__ inline void RunSsyrkxTransposeABBody(
    GM_ADDR aAddr, GM_ADDR bAddr, GM_ADDR aTAddr, GM_ADDR bTAddr, GM_ADDR flagAddr,
    const SsyrkxTransposeTilingData& t)
{
    const uint32_t coreNum = static_cast<uint32_t>(GetBlockNum());
    if (coreNum == 0U || t.n == 0U || t.k == 0U || t.rowTile == 0U) {
        return;
    }
    const uint32_t coreIdx = static_cast<uint32_t>(GetBlockIdx());
    TransposePipeState st;
    st.Init();

    GlobalTensor<float> aGm;
    GlobalTensor<float> bGm;
    GlobalTensor<float> aTGm;
    GlobalTensor<float> bTGm;
    GlobalTensor<uint32_t> flagGm;
    aGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(aAddr));
    bGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(bAddr));
    aTGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(aTAddr));
    bTGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(bTAddr));
    flagGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(flagAddr));

    LocalTensor<uint8_t> maskAcc = st.maskBuf.Get<uint8_t>();
    auto accU16 = maskAcc.ReinterpretCast<uint16_t>();
    Duplicate(accU16, static_cast<uint16_t>(0xFFFFU), 256U);

    const uint32_t kPad8 = AlignUpU32(t.k, SSYRKX_FLOATS_PER_BLOCK);
    const uint32_t rowTilePad = AlignUpU32(t.rowTile, SSYRKX_FLOATS_PER_BLOCK);
    LocalTensor<int32_t> idxAI32 = st.idxBufA.Get<int32_t>();
    LocalTensor<int32_t> idxBI32 = st.idxBufB.Get<int32_t>();
    InitTransposeGatherIdx(idxAI32, rowTilePad, (t.lda == t.k) ? t.k : kPad8);
    InitTransposeGatherIdx(idxBI32, rowTilePad, (t.ldb == t.k) ? t.k : kPad8);

    TransposeTaskCtx ctxA{
        aGm, aTGm, idxAI32.ReinterpretCast<uint32_t>(), st.absBuf.Get<float>(), accU16, maskAcc[512U],
        t.lda, t.lda == t.k};
    TransposeTaskCtx ctxB{
        bGm, bTGm, idxBI32.ReinterpretCast<uint32_t>(), st.absBuf.Get<float>(), accU16, maskAcc[512U],
        t.ldb, t.ldb == t.k};

    const uint32_t numRowBlocks = (t.n + t.rowTile - 1U) / t.rowTile;
    for (uint32_t task = coreIdx; task < 2U * numRowBlocks; task += coreNum) {
        const bool isB = (task >= numRowBlocks);
        const uint32_t row0 = (isB ? (task - numRowBlocks) : task) * t.rowTile;
        const uint32_t rowLen = (row0 + t.rowTile > t.n) ? (t.n - row0) : t.rowTile;
        RunOneTransposeTask(st.inQue, st.outQue, isB ? ctxB : ctxA, row0, rowLen, t);
    }
    StoreTransposeRiskFlag(flagGm, maskAcc, st.flagBuf.Get<uint32_t>(), coreIdx);
}

// ---------------------------------------------------------------------------
// Phase 1: AIC Cube GEMM kernel (temp_T = op(B) * op(A)^T)
// ---------------------------------------------------------------------------
using MmPlain = MatmulType<TPosition::GM, CubeFormat::ND, float>;
using MmTrans = MatmulType<TPosition::GM, CubeFormat::ND, float, true>;

__aicore__ static constexpr MatmulShapeParams SsyrkxShapeParams()
{
    return MatmulShapeParams{
        SSYRKX_TILE_M, SSYRKX_TILE_N, SSYRKX_SINGLE_K,
        SSYRKX_TILE_M, SSYRKX_TILE_N, SSYRKX_BASE_K};
}

__aicore__ static constexpr MatmulBiasParams SsyrkxBiasParams() { return MatmulBiasParams{false}; }

constexpr MatmulConfig kSsyrkxConfig =
    GetMMConfig<MatmulConfigMode::CONFIG_NORM>(SsyrkxShapeParams(), SsyrkxBiasParams());

constexpr MatmulApiStaticTiling kTilingTransLeft =
    GetMatmulApiTiling<MmTrans, MmPlain, MmPlain, MmPlain>(kSsyrkxConfig);
constexpr MatmulApiStaticTiling kTilingTransRight =
    GetMatmulApiTiling<MmPlain, MmTrans, MmPlain, MmPlain>(kSsyrkxConfig);

using MatmulTransLeft = MatmulImpl<MmTrans, MmPlain, MmPlain, MmPlain, kTilingTransLeft>;
using MatmulTransRight = MatmulImpl<MmPlain, MmTrans, MmPlain, MmPlain, kTilingTransRight>;

struct SsyrkxGemmTile {
    uint32_t rowBase;  // C column index j (row in row-major temp_T = op(B) * op(A)^T)
    uint32_t colBase;  // C row index i (col in row-major temp_T = op(B) * op(A)^T)
    uint32_t rowCount;
    uint32_t colCount;
};

__aicore__ inline SsyrkxGemmTile ResolveSsyrkxTile(const SsyrkxGemmTilingData& t, uint32_t tile)
{
    SsyrkxGemmTile r{};
    const uint32_t mb = tile / t.nBlocks;
    const uint32_t nb = tile % t.nBlocks;
    r.rowBase = mb * SSYRKX_TILE_M;
    r.colBase = nb * SSYRKX_TILE_N;
    r.rowCount = (r.rowBase + SSYRKX_TILE_M > t.n) ? (t.n - r.rowBase) : SSYRKX_TILE_M;
    r.colCount = (r.colBase + SSYRKX_TILE_N > t.n) ? (t.n - r.colBase) : SSYRKX_TILE_N;
    return r;
}

__aicore__ inline bool IsSsyrkxTileNeeded(const SsyrkxGemmTile& r, uint32_t uploMode)
{
    if (uploMode == SSYRKX_UPLO_UPPER) {
        return r.colBase <= (r.rowBase + r.rowCount - 1U);
    }
    return (r.colBase + r.colCount - 1U) >= r.rowBase;
}

template <class MM, bool IS_TRANS>
__aicore__ inline void SetupSsyrkxGemmTile(
    MM& mm, const SsyrkxGemmTile& r, const SsyrkxGemmTilingData& t,
    uint32_t kBase, uint32_t kCount, uint32_t enAtomic,
    __gm__ float* bBase, __gm__ float* aBase, __gm__ float* tempBase)
{
    GlobalTensor<float> leftGlobal;
    GlobalTensor<float> rightGlobal;
    GlobalTensor<float> outGlobal;

    if constexpr (!IS_TRANS) {
        const uint64_t bLen = static_cast<uint64_t>(kCount - 1U) * t.ldb + r.rowCount;
        const uint64_t aLen = static_cast<uint64_t>(kCount - 1U) * t.lda + r.colCount;
        leftGlobal.SetGlobalBuffer(bBase + static_cast<uint64_t>(kBase) * t.ldb + r.rowBase, bLen);
        rightGlobal.SetGlobalBuffer(aBase + static_cast<uint64_t>(kBase) * t.lda + r.colBase, aLen);
    } else {
        const uint64_t bLen = static_cast<uint64_t>(r.rowCount - 1U) * t.ldb + kCount;
        const uint64_t aLen = static_cast<uint64_t>(r.colCount - 1U) * t.lda + kCount;
        leftGlobal.SetGlobalBuffer(bBase + static_cast<uint64_t>(r.rowBase) * t.ldb + kBase, bLen);
        rightGlobal.SetGlobalBuffer(aBase + static_cast<uint64_t>(r.colBase) * t.lda + kBase, aLen);
    }

    outGlobal.SetGlobalBuffer(
        tempBase + static_cast<uint64_t>(r.rowBase) * t.tempLd + r.colBase,
        static_cast<uint64_t>(r.rowCount - 1U) * t.tempLd + r.colCount);

    mm.SetSingleShape(static_cast<int>(r.rowCount), static_cast<int>(r.colCount), static_cast<int>(kCount));
    mm.SetTensorA(leftGlobal, !IS_TRANS);
    mm.SetTensorB(rightGlobal, IS_TRANS);
    mm.IterateAll(outGlobal, static_cast<uint8_t>(enAtomic));
}

template <class MM, bool IS_TRANS>
__aicore__ inline void RunSsyrkxGemmBody(
    GM_ADDR bAddr, GM_ADDR aAddr, GM_ADDR tempAddr, const SsyrkxGemmTilingData& t)
{
    AscendC::SetHF32Mode(AscendC::HF32Mode::DISABLE);
    if (t.nBlocks == 0U || t.mBlocks == 0U || GetBlockNum() == 0) {
        return;
    }
    const uint32_t totalTiles = t.mBlocks * t.nBlocks;
    const uint32_t coreIdx = static_cast<uint32_t>(GetBlockIdx());
    const uint32_t coreNum = static_cast<uint32_t>(GetBlockNum());

    __gm__ float* bBase = reinterpret_cast<__gm__ float*>(bAddr);
    __gm__ float* aBase = reinterpret_cast<__gm__ float*>(aAddr);
    __gm__ float* tempBase = reinterpret_cast<__gm__ float*>(tempAddr);

    TPipe pipe;
    MM mm;
    mm.SetSubBlockIdx(0);
    mm.Init(static_cast<const TCubeTiling*>(nullptr), &pipe);
    mm.DisableBias();
    mm.SetHF32(false);
    if constexpr (!IS_TRANS) {
        mm.SetOrgShape(
            static_cast<int>(t.ldb), static_cast<int>(t.lda),
            static_cast<int>(t.k), static_cast<int>(t.k),
            static_cast<int>(t.tempLd));
    } else {
        mm.SetOrgShape(
            static_cast<int>(t.n), static_cast<int>(t.n),
            static_cast<int>(t.ldb), static_cast<int>(t.lda),
            static_cast<int>(t.tempLd));
    }

    // Inner-kernel K chunking keeps L0C FP32 truncation minimal via IEEE atomicAdd in L2 with 1 single launch.
    const uint32_t innerStepK = (t.n <= 512U && t.k > 512U) ? 64U : t.kCount;

    uint32_t needed = 0U;
    for (uint32_t tile = 0U; tile < totalTiles; ++tile) {
        const SsyrkxGemmTile r = ResolveSsyrkxTile(t, tile);
        if (!IsSsyrkxTileNeeded(r, t.uploMode)) {
            continue;
        }
        if ((needed++ % coreNum) != coreIdx) {
            continue;
        }
        for (uint32_t kOff = 0U; kOff < t.kCount; kOff += innerStepK) {
            const uint32_t curK = (kOff + innerStepK > t.kCount) ? (t.kCount - kOff) : innerStepK;
            const uint32_t curAtomic = (t.enAtomic != 0U || kOff > 0U) ? 1U : 0U;
            SetupSsyrkxGemmTile<MM, IS_TRANS>(
                mm, r, t, t.kBase + kOff, curK, curAtomic, bBase, aBase, tempBase);
        }
    }
    mm.End();
}

// ---------------------------------------------------------------------------
// Phase 2: AIV Combine kernel
// ---------------------------------------------------------------------------
struct CombineSafeWorkspace {
    GlobalTensor<float> aGm;
    GlobalTensor<float> bGm;
    LocalTensor<float> workUb;
    LocalTensor<float> rawUb;
    LocalTensor<float> accAllUb;
    LocalTensor<float> bUb;
    LocalTensor<int32_t> idxI32;
};

__aicore__ inline bool SubRangeNeedsSafeRecompute(
    const LocalTensor<float>& tempLoc, uint32_t subOff, uint32_t rLen, float safeTempThresh)
{
    PipeBarrier<PIPE_ALL>();
    for (uint32_t r = 0U; r < rLen; ++r) {
        if (!FloatAbsLeThresh(tempLoc.GetValue(subOff + r), safeTempThresh)) {
            return true;
        }
    }
    return false;
}

__aicore__ inline void LoadCombineSafeKTile(
    const CombineSafeWorkspace& ws, uint32_t col, uint32_t rGlobal, uint32_t rLen, uint32_t rLenPad,
    uint32_t k0, uint32_t kLen, const SsyrkxCombineTilingData& t)
{
    const DataCopyPadExtParams<float> padZero{false, 0U, 0U, 0.0F};
    const uint32_t kPad8 = AlignUpU32(kLen, SSYRKX_FLOATS_PER_BLOCK);
    if (t.isTrans == 0U) {
        const uint32_t bSrcStride = (t.ldb - 1U) * static_cast<uint32_t>(sizeof(float));
        const DataCopyExtParams bParams{
            static_cast<uint16_t>(kLen), static_cast<uint32_t>(sizeof(float)), bSrcStride, 0U, 0U};
        DataCopyPad(ws.bUb, ws.bGm[static_cast<uint64_t>(k0) * t.ldb + col], bParams, padZero);
        const DataCopyExtParams aParams{
            static_cast<uint16_t>(kLen), rLen * static_cast<uint32_t>(sizeof(float)),
            (t.lda - rLen) * static_cast<uint32_t>(sizeof(float)), 0U, 0U};
        DataCopyPad(ws.workUb, ws.aGm[static_cast<uint64_t>(k0) * t.lda + rGlobal], aParams, padZero);
        PipeBarrier<PIPE_ALL>();
        return;
    }

    const DataCopyExtParams bParams{1U, kLen * static_cast<uint32_t>(sizeof(float)), 0U, 0U, 0U};
    DataCopyPad(ws.bUb, ws.bGm[static_cast<uint64_t>(col) * t.ldb + k0], bParams, padZero);
    const uint8_t kRightPad = static_cast<uint8_t>(kPad8 - kLen);
    const DataCopyPadExtParams<float> aPad{kRightPad != 0U, 0U, kRightPad, 0.0F};
    const DataCopyExtParams aParams{
        static_cast<uint16_t>(rLen), kLen * static_cast<uint32_t>(sizeof(float)),
        (t.lda - kLen) * static_cast<uint32_t>(sizeof(float)), 0U, 0U};
    DataCopyPad(ws.rawUb, ws.aGm[static_cast<uint64_t>(rGlobal) * t.lda + k0], aParams, aPad);
    PipeBarrier<PIPE_ALL>();
    InitTransposeGatherIdx(ws.idxI32, rLenPad, kPad8);
    auto idxU32 = ws.idxI32.ReinterpretCast<uint32_t>();
    for (uint32_t p = 0U; p < kLen; ++p) {
        Gather(ws.workUb[p * rLenPad], ws.rawUb, idxU32, p * static_cast<uint32_t>(sizeof(float)), rLen);
    }
    PipeBarrier<PIPE_ALL>();
}

__aicore__ inline void AccumCombineSafeExactTile(
    const CombineSafeWorkspace& ws, const LocalTensor<float>& tempLoc, ExtF32* extAcc,
    uint32_t subOff, uint32_t rLen, uint32_t rLenPad, uint32_t kLen, const SsyrkxCombineTilingData& t)
{
    for (uint32_t r = 0U; r < rLen; ++r) {
        if (FloatAbsLeThresh(tempLoc.GetValue(subOff + r), t.safeTempThresh)) {
            continue;
        }
        ExtF32 acc = extAcc[r];
        for (uint32_t p = 0U; p < kLen; ++p) {
            const float bRaw = (t.isTrans == 0U) ? ws.bUb.GetValue(p * SSYRKX_FLOATS_PER_BLOCK) : ws.bUb.GetValue(p);
            acc = ExtAdd(acc, ExtMul(ExtFromFloat(ws.workUb.GetValue(p * rLenPad + r)), ExtFromFloat(bRaw)));
        }
        extAcc[r] = acc;
    }
    PipeBarrier<PIPE_ALL>();
}

__aicore__ inline void AccumCombineSafeKahanTile(
    const CombineSafeWorkspace& ws, uint32_t rLenPad, uint32_t kLen, const SsyrkxCombineTilingData& t)
{
    LocalTensor<float> accUb = ws.accAllUb;
    LocalTensor<float> compUb = ws.accAllUb[SSYRKX_SAFE_SUB_ROWS];
    LocalTensor<float> termUb = ws.accAllUb[2U * SSYRKX_SAFE_SUB_ROWS];
    LocalTensor<float> sumTmp = ws.accAllUb[3U * SSYRKX_SAFE_SUB_ROWS];
    Muls(ws.workUb, ws.workUb, SSYRKX_SCALE_DOWN_F, kLen * rLenPad);
    PipeBarrier<PIPE_V>();
    for (uint32_t p = 0U; p < kLen; ++p) {
        const float bRaw = (t.isTrans == 0U) ? ws.bUb.GetValue(p * SSYRKX_FLOATS_PER_BLOCK) : ws.bUb.GetValue(p);
        Muls(termUb, ws.workUb[p * rLenPad], bRaw * SSYRKX_SCALE_DOWN_F, rLenPad);
        PipeBarrier<PIPE_V>();
        Sub(termUb, termUb, compUb, rLenPad);
        PipeBarrier<PIPE_V>();
        Add(sumTmp, accUb, termUb, rLenPad);
        PipeBarrier<PIPE_V>();
        Sub(compUb, sumTmp, accUb, rLenPad);
        PipeBarrier<PIPE_V>();
        Sub(compUb, compUb, termUb, rLenPad);
        PipeBarrier<PIPE_V>();
        DataCopy(accUb, sumTmp, rLenPad);
        PipeBarrier<PIPE_V>();
    }
    PipeBarrier<PIPE_ALL>();
}

__aicore__ inline void StoreCombineSafeSubRange(
    const LocalTensor<float>& tempLoc, const LocalTensor<float>& cLoc, const LocalTensor<float>& outLoc,
    const LocalTensor<float>& accUb, const ExtF32* extAcc, bool useExactExt,
    uint32_t subOff, uint32_t rLen, const SsyrkxCombineTilingData& t)
{
    const ExtF32 alphaE = ExtFromFloat(t.alpha);
    const ExtF32 betaE = ExtFromFloat(t.beta);
    PipeBarrier<PIPE_ALL>();
    for (uint32_t r = 0U; r < rLen; ++r) {
        if (FloatAbsLeThresh(tempLoc.GetValue(subOff + r), t.safeTempThresh)) {
            continue;
        }
        const ExtF32 dotE = useExactExt ? extAcc[r] : ExtFromFloat(accUb.GetValue(r), 144);
        ExtF32 resE = ExtMul(alphaE, dotE);
        if (t.beta != 0.0F) {
            resE = ExtAdd(resE, ExtMul(betaE, ExtFromFloat(cLoc.GetValue(subOff + r))));
        }
        outLoc.SetValue(subOff + r, ExtToFloat(resE));
    }
    PipeBarrier<PIPE_ALL>();
}

__attribute__((noinline)) __aicore__ void RecomputeCombineChunkSafe(
    const CombineSafeWorkspace& ws, const LocalTensor<float>& tempLoc, const LocalTensor<float>& cLoc,
    const LocalTensor<float>& outLoc, uint32_t col, uint32_t rowBase, uint32_t len,
    const SsyrkxCombineTilingData& t)
{
    const bool useExactExt = (t.n <= 256U);
    const uint32_t subStep = useExactExt ? 64U : SSYRKX_SAFE_SUB_ROWS;
    LocalTensor<float> accUb = ws.accAllUb;
    LocalTensor<float> compUb = ws.accAllUb[SSYRKX_SAFE_SUB_ROWS];

    for (uint32_t subOff = 0U; subOff < len; subOff += subStep) {
        const uint32_t rLen = (subOff + subStep > len) ? (len - subOff) : subStep;
        if (!SubRangeNeedsSafeRecompute(tempLoc, subOff, rLen, t.safeTempThresh)) {
            continue;
        }
        const uint32_t rLenPad = AlignUpU32(rLen, SSYRKX_FLOATS_PER_BLOCK);
        ExtF32 extAcc[64];
        if (useExactExt) {
            for (uint32_t r = 0U; r < rLen; ++r) {
                extAcc[r] = ExtF32{0.0F, 0.0F, 0, false};
            }
        } else {
            Duplicate(accUb, 0.0F, rLenPad);
            Duplicate(compUb, 0.0F, rLenPad);
            PipeBarrier<PIPE_ALL>();
        }
        for (uint32_t k0 = 0U; k0 < t.k; k0 += SSYRKX_SAFE_K_TILE) {
            const uint32_t kLen = (k0 + SSYRKX_SAFE_K_TILE > t.k) ? (t.k - k0) : SSYRKX_SAFE_K_TILE;
            LoadCombineSafeKTile(ws, col, rowBase + subOff, rLen, rLenPad, k0, kLen, t);
            if (useExactExt) {
                AccumCombineSafeExactTile(ws, tempLoc, extAcc, subOff, rLen, rLenPad, kLen, t);
            } else {
                AccumCombineSafeKahanTile(ws, rLenPad, kLen, t);
            }
        }
        StoreCombineSafeSubRange(tempLoc, cLoc, outLoc, accUb, extAcc, useExactExt, subOff, rLen, t);
    }
}

struct CombineLoopEnv {
    GlobalTensor<float> tempGm;
    GlobalTensor<float> cGm;
    GlobalTensor<uint32_t> flagGm;
    CombineSafeWorkspace safeWs;
    LocalTensor<uint8_t> maskAcc;
    LocalTensor<uint8_t> maskChunk;
    uint32_t coreIdx;
    uint32_t coreNum;
    uint32_t bandCols;
    uint32_t numBands;
};

__aicore__ inline bool ScanCombineFlagsSafe(
    const CombineLoopEnv& env, uint32_t flagCount)
{
    auto flagUb = env.safeWs.workUb.ReinterpretCast<uint32_t>();
    const uint32_t flagWords = flagCount * SSYRKX_FLAG_SLOT_U32;
    const DataCopyExtParams fParams{1U, flagWords * static_cast<uint32_t>(sizeof(uint32_t)), 0U, 0U, 0U};
    const DataCopyPadExtParams<uint32_t> fPad{false, 0U, 0U, 0U};
    DataCopyPad(flagUb, env.flagGm[0], fParams, fPad);
    PipeBarrier<PIPE_ALL>();
    bool ok = true;
    for (uint32_t c = 0U; c < flagCount; ++c) {
        if (flagUb.GetValue(c * SSYRKX_FLAG_SLOT_U32) != 0U) {
            ok = false;
            break;
        }
    }
    PipeBarrier<PIPE_ALL>();
    return ok;
}

__aicore__ inline bool ScanCombineTempBandsSafe(
    TQue<QuePosition::VECIN, 1>& tempQue, const CombineLoopEnv& env, const SsyrkxCombineTilingData& t)
{
    auto accU16 = env.maskAcc.ReinterpretCast<uint16_t>();
    Duplicate(accU16, static_cast<uint16_t>(0xFFFFU), 256U);
    PipeBarrier<PIPE_V>();

    for (uint32_t band = env.coreIdx; band < env.numBands; band += env.coreNum) {
        const uint32_t colBegin = band * env.bandCols;
        const uint32_t colEnd = (colBegin + env.bandCols > t.n) ? t.n : (colBegin + env.bandCols);
        const uint32_t colLen = colEnd - colBegin;
        const uint32_t rStart = (t.uploMode == SSYRKX_UPLO_UPPER) ? 0U : colBegin;
        const uint32_t rTotal = (t.uploMode == SSYRKX_UPLO_UPPER) ? colEnd : (t.n - colBegin);
        const uint32_t rowChunk = (colLen <= 8U) ? SSYRKX_COMBINE_SCAN_ROWS : (SSYRKX_COMBINE_CHUNK / colLen);

        for (uint32_t off = 0U; off < rTotal; off += rowChunk) {
            const uint32_t rLen = (off + rowChunk > rTotal) ? (rTotal - off) : rowChunk;
            const uint32_t rLenPad = AlignUpU32(rLen, SSYRKX_FLOATS_PER_BLOCK);
            const uint8_t rightPad = static_cast<uint8_t>(rLenPad - rLen);
            const uint64_t tempOff = static_cast<uint64_t>(colBegin) * t.tempLd + static_cast<uint64_t>(rStart + off);
            const DataCopyExtParams copy2d{
                static_cast<uint16_t>(colLen), rLen * static_cast<uint32_t>(sizeof(float)),
                (t.tempLd - rLen) * static_cast<uint32_t>(sizeof(float)), 0U, 0U};
            const DataCopyPadExtParams<float> pad2d{rightPad != 0U, 0U, rightPad, 0.0F};
            LocalTensor<float> tempIn = tempQue.AllocTensor<float>();
            DataCopyPad(tempIn, env.tempGm[tempOff], copy2d, pad2d);
            tempQue.EnQue(tempIn);
            LocalTensor<float> tempLoc = tempQue.DeQue<float>();
            AccumulateSafeMask(accU16, env.maskChunk, env.safeWs.workUb, tempLoc, colLen * rLenPad, t.safeTempThresh);
            PipeBarrier<PIPE_V>();
            tempQue.FreeTensor(tempLoc);
        }
    }
    SetFlag<HardEvent::V_S>(EVENT_ID0);
    WaitFlag<HardEvent::V_S>(EVENT_ID0);
    const bool ok = CheckMaskAllOnes(env.maskAcc, 4096U);
    SetFlag<HardEvent::S_V>(EVENT_ID0);
    WaitFlag<HardEvent::S_V>(EVENT_ID0);
    return ok;
}

__aicore__ inline void CombineFastOneChunk(
    TQue<QuePosition::VECIN, 1>& tempQue, TQue<QuePosition::VECIN, 1>& cInQue,
    TQue<QuePosition::VECOUT, 1>& cOutQue, const CombineLoopEnv& env,
    uint32_t col, uint32_t rowBase, uint32_t len, bool fastUnitAdd, const SsyrkxCombineTilingData& t)
{
    const DataCopyPadExtParams<float> padNoZero{false, 0U, 0U, 0.0F};
    const uint32_t vecLen = AlignUpU32(len, SSYRKX_FLOATS_PER_BLOCK);
    const uint64_t tempOff = static_cast<uint64_t>(col) * t.tempLd + rowBase;
    const uint64_t cOff = static_cast<uint64_t>(col) * t.ldc + rowBase;
    const DataCopyExtParams copyParams{1U, len * static_cast<uint32_t>(sizeof(float)), 0U, 0U, 0U};

    if (t.hasTemp != 0U) {
        LocalTensor<float> tempIn = tempQue.AllocTensor<float>();
        DataCopyPad(tempIn, env.tempGm[tempOff], copyParams, padNoZero);
        tempQue.EnQue(tempIn);
    }
    if (t.beta != 0.0F) {
        LocalTensor<float> cIn = cInQue.AllocTensor<float>();
        DataCopyPad(cIn, env.cGm[cOff], copyParams, padNoZero);
        cInQue.EnQue(cIn);
    }

    LocalTensor<float> outLoc = cOutQue.AllocTensor<float>();
    if (fastUnitAdd) {
        LocalTensor<float> tempLoc = tempQue.DeQue<float>();
        LocalTensor<float> cLoc = cInQue.DeQue<float>();
        Add(outLoc, cLoc, tempLoc, vecLen);
        tempQue.FreeTensor(tempLoc);
        cInQue.FreeTensor(cLoc);
    } else if (t.beta == 0.0F && t.hasTemp == 0U) {
        Duplicate(outLoc, 0.0F, vecLen);
    } else if (t.beta == 0.0F) {
        LocalTensor<float> tempLoc = tempQue.DeQue<float>();
        Muls(outLoc, tempLoc, t.alpha, vecLen);
        tempQue.FreeTensor(tempLoc);
    } else if (t.hasTemp == 0U) {
        LocalTensor<float> cLoc = cInQue.DeQue<float>();
        Muls(outLoc, cLoc, t.beta, vecLen);
        cInQue.FreeTensor(cLoc);
    } else {
        LocalTensor<float> tempLoc = tempQue.DeQue<float>();
        LocalTensor<float> cLoc = cInQue.DeQue<float>();
        Muls(outLoc, cLoc, t.beta, vecLen);
        PipeBarrier<PIPE_V>();
        Axpy(outLoc, tempLoc, t.alpha, vecLen);
        tempQue.FreeTensor(tempLoc);
        cInQue.FreeTensor(cLoc);
    }
    cOutQue.EnQue(outLoc);
    LocalTensor<float> outReady = cOutQue.DeQue<float>();
    DataCopyPad(env.cGm[cOff], outReady, copyParams);
    cOutQue.FreeTensor(outReady);
}

__aicore__ inline void CombineSafeOneChunk(
    TQue<QuePosition::VECIN, 1>& tempQue, TQue<QuePosition::VECIN, 1>& cInQue,
    TQue<QuePosition::VECOUT, 1>& cOutQue, const CombineLoopEnv& env,
    uint32_t col, uint32_t rowBase, uint32_t len, bool deferCheck, bool repairOnly,
    const SsyrkxCombineTilingData& t)
{
    const DataCopyPadExtParams<float> padNoZero{false, 0U, 0U, 0.0F};
    const uint32_t vecLen = AlignUpU32(len, SSYRKX_FLOATS_PER_BLOCK);
    const uint8_t rightPad = static_cast<uint8_t>(vecLen - len);
    const uint64_t tempOff = static_cast<uint64_t>(col) * t.tempLd + rowBase;
    const uint64_t cOff = static_cast<uint64_t>(col) * t.ldc + rowBase;
    const DataCopyExtParams copyParams{1U, len * static_cast<uint32_t>(sizeof(float)), 0U, 0U, 0U};
    const DataCopyPadExtParams<float> padZero{rightPad != 0U, 0U, rightPad, 0.0F};

    if (t.hasTemp != 0U) {
        LocalTensor<float> tempIn = tempQue.AllocTensor<float>();
        DataCopyPad(tempIn, env.tempGm[tempOff], copyParams, deferCheck ? padZero : padNoZero);
        tempQue.EnQue(tempIn);
    }
    if (!repairOnly && t.beta != 0.0F) {
        LocalTensor<float> cIn = cInQue.AllocTensor<float>();
        DataCopyPad(cIn, env.cGm[cOff], copyParams, padNoZero);
        cInQue.EnQue(cIn);
    }

    LocalTensor<float> outLoc = cOutQue.AllocTensor<float>();
    LocalTensor<float> tempLoc = tempQue.DeQue<float>();
    if (repairOnly || t.beta == 0.0F) {
        Muls(outLoc, tempLoc, t.alpha, vecLen);
        if (deferCheck) {
            PipeBarrier<PIPE_V>();
            auto accU16 = env.maskAcc.ReinterpretCast<uint16_t>();
            AccumulateSafeMask(accU16, env.maskChunk, env.safeWs.workUb, tempLoc, vecLen, t.safeTempThresh);
        } else {
            LocalTensor<float> dummyC;
            RecomputeCombineChunkSafe(env.safeWs, tempLoc, dummyC, outLoc, col, rowBase, len, t);
        }
    } else {
        LocalTensor<float> cLoc = cInQue.DeQue<float>();
        Muls(outLoc, cLoc, t.beta, vecLen);
        PipeBarrier<PIPE_V>();
        Axpy(outLoc, tempLoc, t.alpha, vecLen);
        RecomputeCombineChunkSafe(env.safeWs, tempLoc, cLoc, outLoc, col, rowBase, len, t);
        cInQue.FreeTensor(cLoc);
    }
    tempQue.FreeTensor(tempLoc);
    cOutQue.EnQue(outLoc);
    LocalTensor<float> outReady = cOutQue.DeQue<float>();
    DataCopyPad(env.cGm[cOff], outReady, copyParams);
    cOutQue.FreeTensor(outReady);
}

struct CombinePipeState {
    TPipe pipe;
    TQue<QuePosition::VECIN, 1> tempQue;
    TQue<QuePosition::VECIN, 1> cInQue;
    TQue<QuePosition::VECOUT, 1> cOutQue;
    TBuf<TPosition::VECCALC> workBuf;
    TBuf<TPosition::VECCALC> rawBuf;
    TBuf<TPosition::VECCALC> accAllBuf;
    TBuf<TPosition::VECCALC> bBuf;
    TBuf<TPosition::VECCALC> idxBuf;
    TBuf<TPosition::VECCALC> maskBuf;

    __aicore__ inline void Init(
        GM_ADDR aAddr, GM_ADDR bAddr, GM_ADDR tempAddr, GM_ADDR cAddr, GM_ADDR flagAddr,
        uint32_t coreNum, const SsyrkxCombineTilingData& t, CombineLoopEnv& env)
    {
        pipe.InitBuffer(tempQue, 2, SSYRKX_COMBINE_CHUNK * sizeof(float));
        pipe.InitBuffer(cInQue, 2, SSYRKX_COMBINE_CHUNK * sizeof(float));
        pipe.InitBuffer(cOutQue, 2, SSYRKX_COMBINE_CHUNK * sizeof(float));
        pipe.InitBuffer(workBuf, SSYRKX_DIRECT_MAX_AB_FLOATS * sizeof(float));
        pipe.InitBuffer(rawBuf, SSYRKX_DIRECT_MAX_AB_FLOATS * sizeof(float));
        pipe.InitBuffer(accAllBuf, 4U * SSYRKX_SAFE_SUB_ROWS * sizeof(float));
        pipe.InitBuffer(bBuf, SSYRKX_SAFE_K_TILE * SSYRKX_FLOATS_PER_BLOCK * sizeof(float));
        pipe.InitBuffer(idxBuf, SSYRKX_SAFE_SUB_ROWS * sizeof(int32_t));
        pipe.InitBuffer(maskBuf, 1024U);
        if (t.hasTemp != 0U) {
            env.safeWs.aGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(aAddr));
            env.safeWs.bGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(bAddr));
            env.tempGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(tempAddr));
            if (t.flagCount != 0U) {
                env.flagGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(flagAddr));
            }
        }
        env.cGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(cAddr));
        env.safeWs.workUb = workBuf.Get<float>();
        env.safeWs.rawUb = rawBuf.Get<float>();
        env.safeWs.accAllUb = accAllBuf.Get<float>();
        env.safeWs.bUb = bBuf.Get<float>();
        env.safeWs.idxI32 = idxBuf.Get<int32_t>();
        env.maskAcc = maskBuf.Get<uint8_t>();
        env.maskChunk = env.maskAcc[512U];
        env.coreIdx = static_cast<uint32_t>(GetBlockIdx());
        env.coreNum = coreNum;
        env.bandCols = (t.n < 16U) ? t.n : SSYRKX_COL_BAND;
        env.numBands = (t.n + env.bandCols - 1U) / env.bandCols;
    }
};

__aicore__ inline void RunCombineColumn(
    TQue<QuePosition::VECIN, 1>& tempQue, TQue<QuePosition::VECIN, 1>& cInQue,
    TQue<QuePosition::VECOUT, 1>& cOutQue, const CombineLoopEnv& env,
    uint32_t col, bool fastPath, bool fastUnitAdd, bool deferCheck, bool repairOnly,
    const SsyrkxCombineTilingData& t)
{
    const uint32_t rowStart = (t.uploMode == SSYRKX_UPLO_UPPER) ? 0U : col;
    const uint32_t rowCount = (t.uploMode == SSYRKX_UPLO_UPPER) ? (col + 1U) : (t.n - col);
    for (uint32_t off = 0U; off < rowCount; off += SSYRKX_COMBINE_CHUNK) {
        const uint32_t len = (off + SSYRKX_COMBINE_CHUNK > rowCount) ? (rowCount - off) : SSYRKX_COMBINE_CHUNK;
        if (fastPath) {
            CombineFastOneChunk(tempQue, cInQue, cOutQue, env, col, rowStart + off, len, fastUnitAdd, t);
        } else {
            CombineSafeOneChunk(tempQue, cInQue, cOutQue, env, col, rowStart + off, len, deferCheck, repairOnly, t);
        }
    }
}

__aicore__ inline void RunCombineTrianglePass(
    TQue<QuePosition::VECIN, 1>& tempQue, TQue<QuePosition::VECIN, 1>& cInQue,
    TQue<QuePosition::VECOUT, 1>& cOutQue, const CombineLoopEnv& env,
    bool fastPath, bool deferCheck, bool repairOnly, const SsyrkxCombineTilingData& t)
{
    const bool fastUnitAdd = (t.hasTemp != 0U && t.alpha == 1.0F && t.beta == 1.0F);
    for (uint32_t band = env.coreIdx; band < env.numBands; band += env.coreNum) {
        const uint32_t colBegin = band * env.bandCols;
        const uint32_t colEnd = (colBegin + env.bandCols > t.n) ? t.n : (colBegin + env.bandCols);
        for (uint32_t col = colBegin; col < colEnd; ++col) {
            RunCombineColumn(
                tempQue, cInQue, cOutQue, env, col, fastPath, fastUnitAdd, deferCheck, repairOnly, t);
        }
    }
}

__aicore__ inline void RunSsyrkxCombineBody(
    GM_ADDR aAddr, GM_ADDR bAddr, GM_ADDR tempAddr, GM_ADDR cAddr, GM_ADDR flagAddr,
    const SsyrkxCombineTilingData& t)
{
    const uint32_t coreNum = static_cast<uint32_t>(GetBlockNum());
    if (coreNum == 0U || t.n == 0U) {
        return;
    }
    CombinePipeState st;
    CombineLoopEnv env{};
    st.Init(aAddr, bAddr, tempAddr, cAddr, flagAddr, coreNum, t, env);

    bool coreTempSafe = true;
    bool deferCheck = false;
    if (t.hasTemp != 0U) {
        if (!(t.safeTempThresh >= 0.0F)) {
            coreTempSafe = false;
        } else if (t.flagCount != 0U) {
            coreTempSafe = ScanCombineFlagsSafe(env, t.flagCount);
        } else if (t.beta == 0.0F) {
            deferCheck = true;
        } else {
            coreTempSafe = ScanCombineTempBandsSafe(st.tempQue, env, t);
        }
    }
    if (coreTempSafe && !deferCheck) {
        RunCombineTrianglePass(st.tempQue, st.cInQue, st.cOutQue, env, true, false, false, t);
        return;
    }
    if (deferCheck) {
        Duplicate(env.maskAcc.ReinterpretCast<uint16_t>(), static_cast<uint16_t>(0xFFFFU), 256U);
        PipeBarrier<PIPE_V>();
    }
    RunCombineTrianglePass(st.tempQue, st.cInQue, st.cOutQue, env, false, deferCheck, false, t);
    if (!deferCheck) {
        return;
    }
    SetFlag<HardEvent::V_S>(EVENT_ID0);
    WaitFlag<HardEvent::V_S>(EVENT_ID0);
    const bool allSafe = CheckMaskAllOnes(env.maskAcc, 4096U);
    SetFlag<HardEvent::S_V>(EVENT_ID0);
    WaitFlag<HardEvent::S_V>(EVENT_ID0);
    if (!allSafe) {
        RunCombineTrianglePass(st.tempQue, st.cInQue, st.cOutQue, env, false, false, true, t);
    }
}

// ---------------------------------------------------------------------------
// Direct AIV fast path (small matrices n <= 128, k <= 64)
// ---------------------------------------------------------------------------
__aicore__ inline bool DirectTileIntersectsUplo(
    uint32_t row0, uint32_t rowLen, uint32_t col0, uint32_t colLen, uint32_t uploMode)
{
    if (uploMode == SSYRKX_UPLO_UPPER) {
        return row0 <= (col0 + colLen - 1U);
    }
    return (row0 + rowLen - 1U) >= col0;
}

__aicore__ inline bool DirectTileStrictlyInterior(
    uint32_t row0, uint32_t rowLen, uint32_t col0, uint32_t colLen, uint32_t uploMode)
{
    if (uploMode == SSYRKX_UPLO_UPPER) {
        return (row0 + rowLen - 1U) <= col0;
    }
    return row0 >= (col0 + colLen - 1U);
}

template <bool IS_TRANS>
__aicore__ inline float ReadBValSlot(
    const LocalTensor<float>& bUb, uint32_t bSlotOff, uint32_t p, uint32_t g,
    uint32_t bRowStride, uint32_t bColStride)
{
    if constexpr (!IS_TRANS) {
        return bUb.GetValue(bSlotOff + p * bRowStride + g);
    } else {
        return bUb.GetValue(bSlotOff + g * bColStride + p);
    }
}

template <bool IS_TRANS>
__aicore__ inline void ComputeTileRankKSlot(
    const LocalTensor<float>& dstUb, const LocalTensor<float>& aUb, const LocalTensor<float>& bUb,
    uint32_t bSlotOff, uint32_t k, uint32_t colLen, uint32_t lenPad,
    uint32_t bRowStride, uint32_t bColStride)
{
    Duplicate(dstUb, 0.0F, colLen * lenPad);
    PipeBarrier<PIPE_V>();
    for (uint32_t p = 0U; p < k; ++p) {
        LocalTensor<float> aCol = aUb[p * lenPad];
        for (uint32_t g = 0U; g < colLen; ++g) {
            const float bVal = ReadBValSlot<IS_TRANS>(bUb, bSlotOff, p, g, bRowStride, bColStride);
            Axpy(dstUb[g * lenPad], aCol, bVal, lenPad);
        }
        PipeBarrier<PIPE_V>();
    }
}

// Netlib-ordered ExtF32 accumulation: res = beta * C; for p: res += alpha * A[i,p] * B[j,p].
template <bool IS_TRANS>
__attribute__((noinline)) __aicore__ void RecomputeDirectInteriorSafe(
    const LocalTensor<float>& outLoc, const LocalTensor<float>& aUb, const LocalTensor<float>& bUb,
    uint32_t bSlotOff, const LocalTensor<float>& cLoc, uint32_t rowLen, uint32_t colLen, uint32_t lenPad,
    uint32_t bRowStride, uint32_t bColStride, const SsyrkxDirectTilingData& t)
{
    PipeBarrier<PIPE_ALL>();
    const ExtF32 alphaE = ExtFromFloat(t.alpha);
    const ExtF32 betaE = ExtFromFloat(t.beta);
    for (uint32_t g = 0U; g < colLen; ++g) {
        const uint32_t base = g * lenPad;
        for (uint32_t r = 0U; r < rowLen; ++r) {
            ExtF32 dot{0.0F, 0.0F, 0, false};
            for (uint32_t p = 0U; p < t.k; ++p) {
                const float bVal = ReadBValSlot<IS_TRANS>(bUb, bSlotOff, p, g, bRowStride, bColStride);
                const ExtF32 prod = ExtMul(ExtFromFloat(aUb.GetValue(p * lenPad + r)), ExtFromFloat(bVal));
                dot = ExtAdd(dot, prod);
            }
            ExtF32 res = ExtMul(alphaE, dot);
            if (t.beta != 0.0F) {
                res = ExtAdd(res, ExtMul(betaE, ExtFromFloat(cLoc.GetValue(base + r))));
            }
            outLoc.SetValue(base + r, ExtToFloat(res));
        }
    }
    PipeBarrier<PIPE_ALL>();
}

template <bool IS_TRANS>
__attribute__((noinline)) __aicore__ void RecomputeDirectColSafe(
    const LocalTensor<float>& outLoc, const LocalTensor<float>& aUb, const LocalTensor<float>& bUb,
    uint32_t bSlotOff, const LocalTensor<float>& cLoc, uint32_t g, uint32_t rOff, uint32_t validLen,
    uint32_t lenPad, uint32_t bRowStride, uint32_t bColStride, const SsyrkxDirectTilingData& t)
{
    PipeBarrier<PIPE_ALL>();
    const ExtF32 alphaE = ExtFromFloat(t.alpha);
    const ExtF32 betaE = ExtFromFloat(t.beta);
    for (uint32_t r = 0U; r < validLen; ++r) {
        ExtF32 dot{0.0F, 0.0F, 0, false};
        for (uint32_t p = 0U; p < t.k; ++p) {
            const float bVal = ReadBValSlot<IS_TRANS>(bUb, bSlotOff, p, g, bRowStride, bColStride);
            const ExtF32 prod = ExtMul(ExtFromFloat(aUb.GetValue(p * lenPad + rOff + r)), ExtFromFloat(bVal));
            dot = ExtAdd(dot, prod);
        }
        ExtF32 res = ExtMul(alphaE, dot);
        if (t.beta != 0.0F) {
            res = ExtAdd(res, ExtMul(betaE, ExtFromFloat(cLoc.GetValue(r))));
        }
        outLoc.SetValue(r, ExtToFloat(res));
    }
    PipeBarrier<PIPE_ALL>();
}

struct DirectExecCtx {
    GlobalTensor<float> aGm;
    GlobalTensor<float> bGm;
    GlobalTensor<float> cGm;
    LocalTensor<float> tmpUb;
    LocalTensor<float> bUb;
    LocalTensor<float> aTransUb;
    LocalTensor<uint32_t> idxU32;
    LocalTensor<uint32_t> shiftU32;
    LocalTensor<uint8_t> maskAcc;
    LocalTensor<uint8_t> maskChunk;
    uint32_t coreIdx;
    uint32_t coreNum;
    uint32_t kPad8;
    uint32_t bColStride;
    uint32_t bSlotFloats;
    bool aCompact;
    bool bCompact;
    bool scalarSafe;
};

template <bool IS_TRANS>
__aicore__ inline bool LoadDirectBBatch(
    const DirectExecCtx& ctx, uint32_t bStart, uint32_t batchCount, const SsyrkxDirectTilingData& t)
{
    const uint32_t bBatchFloats = batchCount * ctx.bSlotFloats;
    const DataCopyPadExtParams<float> padNoZero{false, 0U, 0U, 0.0F};
    Duplicate(ctx.bUb, 0.0F, bBatchFloats);
    PipeBarrier<PIPE_ALL>();
    for (uint32_t bi = 0U; bi < batchCount; ++bi) {
        const uint32_t col0 = (ctx.coreIdx + (bStart + bi) * ctx.coreNum) * t.colBand;
        const uint32_t colLen = (col0 + t.colBand > t.n) ? (t.n - col0) : t.colBand;
        const uint32_t slotOff = bi * ctx.bSlotFloats;
        if constexpr (!IS_TRANS) {
            const uint32_t bRowStride = AlignUpU32(colLen, SSYRKX_FLOATS_PER_BLOCK);
            const uint8_t bRightPad = static_cast<uint8_t>(bRowStride - colLen);
            const DataCopyPadExtParams<float> bPad{bRightPad != 0U, 0U, bRightPad, 0.0F};
            const DataCopyExtParams bParams{
                static_cast<uint16_t>(t.k), colLen * static_cast<uint32_t>(sizeof(float)),
                (t.ldb - colLen) * static_cast<uint32_t>(sizeof(float)), 0U, 0U};
            DataCopyPad(ctx.bUb[slotOff], ctx.bGm[col0], bParams, bPad);
        } else if (ctx.bCompact) {
            const DataCopyExtParams bParams{1U, colLen * t.k * static_cast<uint32_t>(sizeof(float)), 0U, 0U, 0U};
            DataCopyPad(ctx.bUb[slotOff], ctx.bGm[static_cast<uint64_t>(col0) * t.ldb], bParams, padNoZero);
        } else {
            const uint8_t kRightPad = static_cast<uint8_t>(ctx.kPad8 - t.k);
            const DataCopyPadExtParams<float> bPad{kRightPad != 0U, 0U, kRightPad, 0.0F};
            const DataCopyExtParams bParams{
                static_cast<uint16_t>(colLen), t.k * static_cast<uint32_t>(sizeof(float)),
                (t.ldb - t.k) * static_cast<uint32_t>(sizeof(float)), 0U, 0U};
            DataCopyPad(ctx.bUb[slotOff], ctx.bGm[static_cast<uint64_t>(col0) * t.ldb], bParams, bPad);
        }
    }
    PipeBarrier<PIPE_ALL>();
    return ctx.scalarSafe && CheckTensorSafeChunked(
        ctx.bUb, ctx.tmpUb, ctx.maskAcc, ctx.maskChunk, bBatchFloats,
        SSYRKX_DIRECT_MAX_TILE_FLOATS, SSYRKX_INPUT_SAFE_THRESH);
}

__aicore__ inline bool BatchIntersectsRowBlock(
    const DirectExecCtx& ctx, uint32_t bStart, uint32_t batchCount,
    uint32_t row0, uint32_t rowLen, const SsyrkxDirectTilingData& t)
{
    for (uint32_t bi = 0U; bi < batchCount; ++bi) {
        const uint32_t col0 = (ctx.coreIdx + (bStart + bi) * ctx.coreNum) * t.colBand;
        const uint32_t colLen = (col0 + t.colBand > t.n) ? (t.n - col0) : t.colBand;
        if (DirectTileIntersectsUplo(row0, rowLen, col0, colLen, t.uploMode)) {
            return true;
        }
    }
    return false;
}

template <bool IS_TRANS>
__aicore__ inline LocalTensor<float> LoadDirectATile(
    TQue<QuePosition::VECIN, 1>& aQue, const DirectExecCtx& ctx,
    uint32_t row0, uint32_t rowLen, uint32_t lenPad, LocalTensor<float>& aQueued,
    const SsyrkxDirectTilingData& t)
{
    const uint8_t rowRightPad = static_cast<uint8_t>(lenPad - rowLen);
    const DataCopyPadExtParams<float> padNoZero{false, 0U, 0U, 0.0F};
    if constexpr (!IS_TRANS) {
        const DataCopyPadExtParams<float> rowPadZero{rowRightPad != 0U, 0U, rowRightPad, 0.0F};
        LocalTensor<float> aIn = aQue.AllocTensor<float>();
        const DataCopyExtParams aParams{
            static_cast<uint16_t>(t.k), rowLen * static_cast<uint32_t>(sizeof(float)),
            (t.lda - rowLen) * static_cast<uint32_t>(sizeof(float)), 0U, 0U};
        DataCopyPad(aIn, ctx.aGm[row0], aParams, rowPadZero);
        aQue.EnQue(aIn);
        aQueued = aQue.DeQue<float>();
        return aQueued;
    }

    LocalTensor<float> aRawIn = aQue.AllocTensor<float>();
    if (ctx.aCompact) {
        const DataCopyExtParams aParams{1U, rowLen * t.k * static_cast<uint32_t>(sizeof(float)), 0U, 0U, 0U};
        DataCopyPad(aRawIn, ctx.aGm[static_cast<uint64_t>(row0) * t.lda], aParams, padNoZero);
    } else {
        const uint8_t kRightPad = static_cast<uint8_t>(ctx.kPad8 - t.k);
        const DataCopyPadExtParams<float> aPad{kRightPad != 0U, 0U, kRightPad, 0.0F};
        const DataCopyExtParams aParams{
            static_cast<uint16_t>(rowLen), t.k * static_cast<uint32_t>(sizeof(float)),
            (t.lda - t.k) * static_cast<uint32_t>(sizeof(float)), 0U, 0U};
        DataCopyPad(aRawIn, ctx.aGm[static_cast<uint64_t>(row0) * t.lda], aParams, aPad);
    }
    aQue.EnQue(aRawIn);
    LocalTensor<float> aRaw = aQue.DeQue<float>();
    if (rowRightPad != 0U) {
        Duplicate(ctx.aTransUb, 0.0F, t.k * lenPad);
        PipeBarrier<PIPE_V>();
    }
    for (uint32_t p = 0U; p < t.k; ++p) {
        Gather(ctx.aTransUb[p * lenPad], aRaw, ctx.idxU32, p * static_cast<uint32_t>(sizeof(float)), rowLen);
    }
    PipeBarrier<PIPE_V>();
    aQue.FreeTensor(aRaw);
    return ctx.aTransUb;
}

template <bool IS_TRANS>
__aicore__ inline void RunDirectInteriorTile(
    TQue<QuePosition::VECIN, 1>& cInQue, TQue<QuePosition::VECOUT, 1>& cOutQue,
    const DirectExecCtx& ctx, const LocalTensor<float>& aUb, bool tileFastSafe,
    uint32_t slotOff, uint32_t row0, uint32_t rowLen, uint32_t col0, uint32_t colLen,
    uint32_t lenPad, const SsyrkxDirectTilingData& t)
{
    const DataCopyPadExtParams<float> padNoZero{false, 0U, 0U, 0.0F};
    const uint32_t cBytes = rowLen * static_cast<uint32_t>(sizeof(float));
    const uint32_t cGmStride = (t.ldc - rowLen) * static_cast<uint32_t>(sizeof(float));
    const uint64_t cBaseOff = static_cast<uint64_t>(col0) * t.ldc + row0;
    const DataCopyExtParams cInParams{static_cast<uint16_t>(colLen), cBytes, cGmStride, 0U, 0U};
    const DataCopyExtParams cOutParams{static_cast<uint16_t>(colLen), cBytes, 0U, cGmStride, 0U};
    const uint32_t bRowStride = AlignUpU32(colLen, SSYRKX_FLOATS_PER_BLOCK);
    const uint32_t totalFloats = colLen * lenPad;

    if (t.beta != 0.0F) {
        LocalTensor<float> cIn = cInQue.AllocTensor<float>();
        DataCopyPad(cIn, ctx.cGm[cBaseOff], cInParams, padNoZero);
        cInQue.EnQue(cIn);
    }
    LocalTensor<float> outLoc = cOutQue.AllocTensor<float>();
    if (tileFastSafe) {
        ComputeTileRankKSlot<IS_TRANS>(outLoc, aUb, ctx.bUb, slotOff, t.k, colLen, lenPad, bRowStride, ctx.bColStride);
        Muls(outLoc, outLoc, t.alpha, totalFloats);
        if (t.beta != 0.0F) {
            LocalTensor<float> cLoc = cInQue.DeQue<float>();
            Muls(cLoc, cLoc, t.beta, totalFloats);
            PipeBarrier<PIPE_V>();
            Add(outLoc, outLoc, cLoc, totalFloats);
            cInQue.FreeTensor(cLoc);
        }
    } else if (t.beta == 0.0F) {
        LocalTensor<float> dummyC;
        RecomputeDirectInteriorSafe<IS_TRANS>(
            outLoc, aUb, ctx.bUb, slotOff, dummyC, rowLen, colLen, lenPad, bRowStride, ctx.bColStride, t);
    } else {
        LocalTensor<float> cLoc = cInQue.DeQue<float>();
        RecomputeDirectInteriorSafe<IS_TRANS>(
            outLoc, aUb, ctx.bUb, slotOff, cLoc, rowLen, colLen, lenPad, bRowStride, ctx.bColStride, t);
        cInQue.FreeTensor(cLoc);
    }
    cOutQue.EnQue(outLoc);
    LocalTensor<float> outReady = cOutQue.DeQue<float>();
    DataCopyPad(ctx.cGm[cBaseOff], outReady, cOutParams);
    cOutQue.FreeTensor(outReady);
}

__aicore__ inline void BlendDirectCornerFast(
    TQue<QuePosition::VECIN, 1>& cInQue, const DirectExecCtx& ctx, const LocalTensor<float>& outLoc,
    uint32_t g, uint32_t rOff, uint32_t validLen, uint32_t validPad, uint32_t lenPad,
    const SsyrkxDirectTilingData& t)
{
    LocalTensor<float> accCol = ctx.tmpUb[g * lenPad];
    if ((rOff % SSYRKX_FLOATS_PER_BLOCK) == 0U) {
        Muls(outLoc, accCol[rOff], t.alpha, validPad);
    } else {
        Gather(outLoc, accCol, ctx.shiftU32, rOff * static_cast<uint32_t>(sizeof(float)), validLen);
        PipeBarrier<PIPE_V>();
        Muls(outLoc, outLoc, t.alpha, validPad);
    }
    if (t.beta != 0.0F) {
        LocalTensor<float> cLoc = cInQue.DeQue<float>();
        Muls(cLoc, cLoc, t.beta, validPad);
        PipeBarrier<PIPE_V>();
        Add(outLoc, outLoc, cLoc, validPad);
        cInQue.FreeTensor(cLoc);
    }
}

template <bool IS_TRANS>
__aicore__ inline void RunDirectCornerColumn(
    TQue<QuePosition::VECIN, 1>& cInQue, TQue<QuePosition::VECOUT, 1>& cOutQue,
    const DirectExecCtx& ctx, const LocalTensor<float>& aUb, bool tileFastSafe,
    uint32_t slotOff, uint32_t g, uint32_t col, uint32_t row0, uint32_t rowLen,
    uint32_t lenPad, uint32_t bRowStride, const SsyrkxDirectTilingData& t)
{
    const uint32_t rLo = (t.uploMode == SSYRKX_UPLO_UPPER) ? row0 : ((col > row0) ? col : row0);
    const uint32_t rHi = (t.uploMode == SSYRKX_UPLO_UPPER)
                             ? (((col + 1U) < (row0 + rowLen)) ? (col + 1U) : (row0 + rowLen))
                             : (row0 + rowLen);
    if (rLo >= rHi) {
        return;
    }
    const DataCopyPadExtParams<float> padNoZero{false, 0U, 0U, 0.0F};
    const uint32_t rOff = rLo - row0;
    const uint32_t validLen = rHi - rLo;
    const uint32_t validPad = AlignUpU32(validLen, SSYRKX_FLOATS_PER_BLOCK);
    const uint64_t cGmOff = static_cast<uint64_t>(col) * t.ldc + rLo;
    const DataCopyExtParams cParams{1U, validLen * static_cast<uint32_t>(sizeof(float)), 0U, 0U, 0U};

    if (t.beta != 0.0F) {
        LocalTensor<float> cIn = cInQue.AllocTensor<float>();
        DataCopyPad(cIn, ctx.cGm[cGmOff], cParams, padNoZero);
        cInQue.EnQue(cIn);
    }
    LocalTensor<float> outLoc = cOutQue.AllocTensor<float>();
    if (tileFastSafe) {
        BlendDirectCornerFast(cInQue, ctx, outLoc, g, rOff, validLen, validPad, lenPad, t);
    } else if (t.beta == 0.0F) {
        LocalTensor<float> dummyC;
        RecomputeDirectColSafe<IS_TRANS>(
            outLoc, aUb, ctx.bUb, slotOff, dummyC, g, rOff, validLen, lenPad, bRowStride, ctx.bColStride, t);
    } else {
        LocalTensor<float> cLoc = cInQue.DeQue<float>();
        RecomputeDirectColSafe<IS_TRANS>(
            outLoc, aUb, ctx.bUb, slotOff, cLoc, g, rOff, validLen, lenPad, bRowStride, ctx.bColStride, t);
        cInQue.FreeTensor(cLoc);
    }
    cOutQue.EnQue(outLoc);
    LocalTensor<float> outReady = cOutQue.DeQue<float>();
    DataCopyPad(ctx.cGm[cGmOff], outReady, cParams);
    cOutQue.FreeTensor(outReady);
}

template <bool IS_TRANS>
__aicore__ inline void RunDirectRowBlockBatch(
    TQue<QuePosition::VECIN, 1>& aQue, TQue<QuePosition::VECIN, 1>& cInQue,
    TQue<QuePosition::VECOUT, 1>& cOutQue, const DirectExecCtx& ctx,
    uint32_t bStart, uint32_t batchCount, bool bBatchSafe,
    uint32_t row0, uint32_t rowLen, const SsyrkxDirectTilingData& t)
{
    if (!BatchIntersectsRowBlock(ctx, bStart, batchCount, row0, rowLen, t)) {
        return;
    }
    const uint32_t lenPad = AlignUpU32(rowLen, SSYRKX_FLOATS_PER_BLOCK);
    LocalTensor<float> aQueued;
    LocalTensor<float> aUb = LoadDirectATile<IS_TRANS>(aQue, ctx, row0, rowLen, lenPad, aQueued, t);
    const bool tileFastSafe = bBatchSafe && CheckTensorSafeChunked(
        aUb, ctx.tmpUb, ctx.maskAcc, ctx.maskChunk, t.k * lenPad,
        SSYRKX_DIRECT_MAX_TILE_FLOATS, SSYRKX_INPUT_SAFE_THRESH);

    for (uint32_t bi = 0U; bi < batchCount; ++bi) {
        const uint32_t col0 = (ctx.coreIdx + (bStart + bi) * ctx.coreNum) * t.colBand;
        const uint32_t colLen = (col0 + t.colBand > t.n) ? (t.n - col0) : t.colBand;
        if (!DirectTileIntersectsUplo(row0, rowLen, col0, colLen, t.uploMode)) {
            continue;
        }
        const uint32_t slotOff = bi * ctx.bSlotFloats;
        if (DirectTileStrictlyInterior(row0, rowLen, col0, colLen, t.uploMode)) {
            RunDirectInteriorTile<IS_TRANS>(
                cInQue, cOutQue, ctx, aUb, tileFastSafe, slotOff, row0, rowLen, col0, colLen, lenPad, t);
            continue;
        }
        const uint32_t bRowStride = AlignUpU32(colLen, SSYRKX_FLOATS_PER_BLOCK);
        if (tileFastSafe) {
            ComputeTileRankKSlot<IS_TRANS>(
                ctx.tmpUb, aUb, ctx.bUb, slotOff, t.k, colLen, lenPad, bRowStride, ctx.bColStride);
        }
        for (uint32_t g = 0U; g < colLen; ++g) {
            RunDirectCornerColumn<IS_TRANS>(
                cInQue, cOutQue, ctx, aUb, tileFastSafe, slotOff, g, col0 + g, row0, rowLen, lenPad, bRowStride, t);
        }
    }
    if constexpr (!IS_TRANS) {
        aQue.FreeTensor(aQueued);
    }
}

template <bool IS_TRANS>
struct DirectPipeState {
    TPipe pipe;
    TQue<QuePosition::VECIN, 1> aQue;
    TQue<QuePosition::VECIN, 1> cInQue;
    TQue<QuePosition::VECOUT, 1> cOutQue;
    TBuf<TPosition::VECCALC> aTransBuf;
    TBuf<TPosition::VECCALC> tmpBuf;
    TBuf<TPosition::VECCALC> bBuf;
    TBuf<TPosition::VECCALC> idxBuf;
    TBuf<TPosition::VECCALC> shiftIdxBuf;
    TBuf<TPosition::VECCALC> maskBuf;

    __aicore__ inline void Init(
        GM_ADDR aAddr, GM_ADDR bAddr, GM_ADDR cAddr, uint32_t coreIdx, uint32_t coreNum,
        const SsyrkxDirectTilingData& t, DirectExecCtx& ctx)
    {
        pipe.InitBuffer(aQue, 1, SSYRKX_DIRECT_MAX_AB_FLOATS * sizeof(float));
        pipe.InitBuffer(cInQue, 2, SSYRKX_DIRECT_MAX_TILE_FLOATS * sizeof(float));
        pipe.InitBuffer(cOutQue, 2, SSYRKX_DIRECT_MAX_TILE_FLOATS * sizeof(float));
        if constexpr (IS_TRANS) {
            pipe.InitBuffer(aTransBuf, SSYRKX_DIRECT_MAX_AB_FLOATS * sizeof(float));
            pipe.InitBuffer(idxBuf, SSYRKX_DIRECT_MAX_ROW_TILE * sizeof(int32_t));
        }
        pipe.InitBuffer(tmpBuf, SSYRKX_DIRECT_MAX_TILE_FLOATS * sizeof(float));
        pipe.InitBuffer(bBuf, SSYRKX_DIRECT_MAX_B_FLOATS * sizeof(float));
        pipe.InitBuffer(shiftIdxBuf, SSYRKX_DIRECT_MAX_ROW_TILE * sizeof(int32_t));
        pipe.InitBuffer(maskBuf, 1024U);

        ctx.aGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(aAddr));
        ctx.bGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(bAddr));
        ctx.cGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(cAddr));
        ctx.tmpUb = tmpBuf.Get<float>();
        ctx.bUb = bBuf.Get<float>();
        ctx.maskAcc = maskBuf.Get<uint8_t>();
        ctx.maskChunk = ctx.maskAcc[512U];
        ctx.coreIdx = coreIdx;
        ctx.coreNum = coreNum;
        ctx.kPad8 = AlignUpU32(t.k, SSYRKX_FLOATS_PER_BLOCK);
        ctx.aCompact = (t.lda == t.k);
        ctx.bCompact = (t.ldb == t.k);
        ctx.bColStride = ctx.bCompact ? t.k : ctx.kPad8;
        ctx.scalarSafe = (t.safeAccThresh >= 0.0F) && (t.safeCThresh >= 0.0F);

        const uint32_t rowTilePad = AlignUpU32(t.rowTile, SSYRKX_FLOATS_PER_BLOCK);
        LocalTensor<int32_t> shiftI32 = shiftIdxBuf.Get<int32_t>();
        InitTransposeGatherIdx(shiftI32, rowTilePad, 1U);
        ctx.shiftU32 = shiftI32.ReinterpretCast<uint32_t>();
        if constexpr (IS_TRANS) {
            ctx.aTransUb = aTransBuf.Get<float>();
            LocalTensor<int32_t> idxI32 = idxBuf.Get<int32_t>();
            InitTransposeGatherIdx(idxI32, rowTilePad, ctx.aCompact ? t.k : ctx.kPad8);
            ctx.idxU32 = idxI32.ReinterpretCast<uint32_t>();
        }
        const uint32_t bRowStrideFull = AlignUpU32(t.colBand, SSYRKX_FLOATS_PER_BLOCK);
        ctx.bSlotFloats = (!IS_TRANS) ? (t.k * bRowStrideFull)
                                      : AlignUpU32(t.colBand * ctx.bColStride, SSYRKX_FLOATS_PER_BLOCK);
    }
};

template <bool IS_TRANS>
__aicore__ inline void RunSsyrkxDirectBody(
    GM_ADDR aAddr, GM_ADDR bAddr, GM_ADDR cAddr, const SsyrkxDirectTilingData& t)
{
    const uint32_t coreNum = static_cast<uint32_t>(GetBlockNum());
    if (coreNum == 0U || t.n == 0U || t.k == 0U || t.rowTile == 0U || t.colBand == 0U) {
        return;
    }
    const uint32_t coreIdx = static_cast<uint32_t>(GetBlockIdx());
    const uint32_t numRowBlocks = (t.n + t.rowTile - 1U) / t.rowTile;
    const uint32_t numColBands = (t.n + t.colBand - 1U) / t.colBand;
    if (coreIdx >= numColBands) {
        return;
    }

    DirectPipeState<IS_TRANS> st;
    DirectExecCtx ctx{};
    st.Init(aAddr, bAddr, cAddr, coreIdx, coreNum, t, ctx);

    const uint32_t safeSlot = (ctx.bSlotFloats > 0U) ? ctx.bSlotFloats : 1U;
    uint32_t maxBandsPerBatch = SSYRKX_DIRECT_MAX_B_FLOATS / safeSlot;
    maxBandsPerBatch = (maxBandsPerBatch == 0U) ? 1U : maxBandsPerBatch;
    if (maxBandsPerBatch > SSYRKX_DIRECT_MAX_BANDS_PER_BATCH) {
        maxBandsPerBatch = SSYRKX_DIRECT_MAX_BANDS_PER_BATCH;
    }

    const uint32_t totalMyBands = (numColBands - 1U - coreIdx) / coreNum + 1U;
    for (uint32_t bStart = 0U; bStart < totalMyBands; bStart += maxBandsPerBatch) {
        const uint32_t batchCount =
            (bStart + maxBandsPerBatch > totalMyBands) ? (totalMyBands - bStart) : maxBandsPerBatch;
        const bool bBatchSafe = LoadDirectBBatch<IS_TRANS>(ctx, bStart, batchCount, t);
        for (uint32_t rb = 0U; rb < numRowBlocks; ++rb) {
            const uint32_t row0 = rb * t.rowTile;
            const uint32_t rowLen = (row0 + t.rowTile > t.n) ? (t.n - row0) : t.rowTile;
            RunDirectRowBlockBatch<IS_TRANS>(
                st.aQue, st.cInQue, st.cOutQue, ctx, bStart, batchCount, bBatchSafe, row0, rowLen, t);
        }
    }
}

} // namespace

extern "C" __global__ __aicore__ void ssyrkx_gemm_n(
    GM_ADDR bAddr, GM_ADDR aAddr, GM_ADDR tempAddr, const SsyrkxGemmTilingData tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    RunSsyrkxGemmBody<MatmulTransLeft, false>(bAddr, aAddr, tempAddr, tiling);
}

extern "C" __global__ __aicore__ void ssyrkx_gemm_t(
    GM_ADDR bAddr, GM_ADDR aAddr, GM_ADDR tempAddr, const SsyrkxGemmTilingData tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    RunSsyrkxGemmBody<MatmulTransRight, true>(bAddr, aAddr, tempAddr, tiling);
}

extern "C" __global__ __aicore__ void ssyrkx_transpose_ab_kernel(
    GM_ADDR aAddr, GM_ADDR bAddr, GM_ADDR aTAddr, GM_ADDR bTAddr, GM_ADDR flagAddr,
    const SsyrkxTransposeTilingData tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    RunSsyrkxTransposeABBody(aAddr, bAddr, aTAddr, bTAddr, flagAddr, tiling);
}

extern "C" __global__ __aicore__ void ssyrkx_combine_kernel(
    GM_ADDR aAddr, GM_ADDR bAddr, GM_ADDR tempAddr, GM_ADDR cAddr, GM_ADDR flagAddr,
    const SsyrkxCombineTilingData tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    RunSsyrkxCombineBody(aAddr, bAddr, tempAddr, cAddr, flagAddr, tiling);
}

extern "C" __global__ __aicore__ void ssyrkx_direct_n(
    GM_ADDR aAddr, GM_ADDR bAddr, GM_ADDR cAddr, const SsyrkxDirectTilingData tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    RunSsyrkxDirectBody<false>(aAddr, bAddr, cAddr, tiling);
}

extern "C" __global__ __aicore__ void ssyrkx_direct_t(
    GM_ADDR aAddr, GM_ADDR bAddr, GM_ADDR cAddr, const SsyrkxDirectTilingData tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    RunSsyrkxDirectBody<true>(aAddr, bAddr, cAddr, tiling);
}


aclError ssyrkx_gemm_launch(
    uint32_t blockDim, void* stream, uint8_t* b, uint8_t* a, uint8_t* temp,
    const SsyrkxGemmTilingData& tiling, bool isTrans)
{
    // issue #1804: pre-clear stale thread error (also clears prior unchecked ACL errors on this thread)
    static_cast<void>(aclrtGetLastError(ACL_RT_THREAD_LEVEL));
    if (!isTrans) {
        ssyrkx_gemm_n<<<blockDim, nullptr, stream>>>(b, a, temp, tiling);
    } else {
        ssyrkx_gemm_t<<<blockDim, nullptr, stream>>>(b, a, temp, tiling);
    }
    return aclrtGetLastError(ACL_RT_THREAD_LEVEL);
}

aclError ssyrkx_transpose_ab_launch(
    uint32_t blockDim, void* stream, uint8_t* a, uint8_t* b, uint8_t* aT, uint8_t* bT,
    uint8_t* flags, const SsyrkxTransposeTilingData& tiling)
{
    // issue #1804: pre-clear stale thread error before launch and return this launch status
    static_cast<void>(aclrtGetLastError(ACL_RT_THREAD_LEVEL));
    ssyrkx_transpose_ab_kernel<<<blockDim, nullptr, stream>>>(a, b, aT, bT, flags, tiling);
    return aclrtGetLastError(ACL_RT_THREAD_LEVEL);
}

aclError ssyrkx_combine_launch(
    uint32_t blockDim, void* stream, uint8_t* a, uint8_t* b, uint8_t* temp, uint8_t* c,
    uint8_t* flags, const SsyrkxCombineTilingData& tiling)
{
    // issue #1804: pre-clear stale thread error before launch and return this launch status
    static_cast<void>(aclrtGetLastError(ACL_RT_THREAD_LEVEL));
    ssyrkx_combine_kernel<<<blockDim, nullptr, stream>>>(a, b, temp, c, flags, tiling);
    return aclrtGetLastError(ACL_RT_THREAD_LEVEL);
}

aclError ssyrkx_direct_launch(
    uint32_t blockDim, void* stream, uint8_t* a, uint8_t* b, uint8_t* c,
    const SsyrkxDirectTilingData& tiling, bool isTrans)
{
    // issue #1804: pre-clear stale thread error before launch and return this launch status
    static_cast<void>(aclrtGetLastError(ACL_RT_THREAD_LEVEL));
    if (!isTrans) {
        ssyrkx_direct_n<<<blockDim, nullptr, stream>>>(a, b, c, tiling);
    } else {
        ssyrkx_direct_t<<<blockDim, nullptr, stream>>>(a, b, c, tiling);
    }
    return aclrtGetLastError(ACL_RT_THREAD_LEVEL);
}

