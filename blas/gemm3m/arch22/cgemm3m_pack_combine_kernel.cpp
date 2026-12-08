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
#include "common/helper/complex_blas3_arch22.h"
#include "cgemm3m_kernel.h"

using namespace AscendC;

namespace {
// Complex elements handled by one Phase 2 inner iteration. A whole multiple of a
// 256B fp32 repeat so the GatherMask repeat count is exact. The buffer set below
// totals roughly 60KB, well inside the 192KB AIV UB.
constexpr uint32_t COMBINE_CHUNK = 1024;
constexpr uint32_t THREE_PRODUCT_CHUNK = 2048;
constexpr uint32_t THREE_PRODUCT_WIDE_CHUNK = 4096;
static_assert(COMBINE_CHUNK % cblas3::ELENUM_REPEAT_FP32 == 0, "COMBINE_CHUNK must be a whole number of fp32 repeats");

// Everything the combine chunk loop needs. TPipe is deliberately NOT a member:
// rule R3 requires it to stay a local of the kernel entry.
struct CgemmCombineCtx {
    GlobalTensor<float> reGm;
    GlobalTensor<float> imGm;
    GlobalTensor<float> thirdGm;
    GlobalTensor<float> cGm;
    LocalTensor<float> crci; // [re | im] halves, interleaved by Gather
    LocalTensor<float> cr;
    LocalTensor<float> ci;
    LocalTensor<float> re;
    LocalTensor<float> im;
    LocalTensor<float> tmpA;
    LocalTensor<float> tmpB;
    LocalTensor<float> stage; // interleaved C_old in / C_new out
    LocalTensor<uint32_t> idxU;
    LocalTensor<float> reductionScratch;
    bool applyAlpha;
    bool applyBeta;
    bool threeProducts;
};

// The UB scratch buffers backing a CgemmCombineCtx. Declared in the caller's
// frame so their lifetime spans every CombineOneChunk call: the LocalTensors
// handed to ctx below stay in use for the whole column loop, so the TBufs they
// come from must outlive this function.
struct CgemmCombineBuffers {
    TBuf<TPosition::VECCALC> crci;
    TBuf<TPosition::VECCALC> re;
    TBuf<TPosition::VECCALC> im;
    TBuf<TPosition::VECCALC> tmpA;
    TBuf<TPosition::VECCALC> tmpB;
    TBuf<TPosition::VECCALC> stage;
    TBuf<TPosition::VECCALC> idx;
    TBuf<TPosition::VECCALC> aux0;
    TBuf<TPosition::VECCALC> aux1;
    TBuf<TPosition::VECCALC> reductionScratch;
};

__aicore__ inline void InitCombineCtx(
    TPipe& pipe, CgemmCombineBuffers& bufs, CgemmCombineCtx& ctx, GM_ADDR re, GM_ADDR im, GM_ADDR third, GM_ADDR c,
    const Cgemm3mCombineTilingData& tiling, uint32_t chunk)
{
    // alpha = (0,0) or k = 0 makes the host skip the whole product allocation, so
    // the two product planes come in null. The alpha term is not evaluated in that
    // case either (applyAlpha gates it below), so leave those tensors unbound
    // instead of handing a null address to SetGlobalBuffer. beta may still be
    // anything, and C is always bound.
    if (tiling.hasTemp != 0U) {
        ctx.reGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(re));
        ctx.imGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(im));
    }
    ctx.threeProducts = third != nullptr;
    if (ctx.threeProducts) {
        ctx.thirdGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(third));
    }
    ctx.cGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(c));

    const uint32_t pairElems = chunk * cblas3::COMPLEX_ELENUM;

    pipe.InitBuffer(bufs.crci, pairElems * sizeof(float));
    pipe.InitBuffer(bufs.re, chunk * sizeof(float));
    pipe.InitBuffer(bufs.im, chunk * sizeof(float));
    pipe.InitBuffer(bufs.tmpA, chunk * sizeof(float));
    pipe.InitBuffer(bufs.tmpB, chunk * sizeof(float));
    pipe.InitBuffer(bufs.stage, pairElems * sizeof(float));
    pipe.InitBuffer(bufs.idx, pairElems * sizeof(int32_t));
    const bool wide = chunk == THREE_PRODUCT_WIDE_CHUNK;
    if (!wide) {
        pipe.InitBuffer(bufs.aux0, pairElems * sizeof(int32_t));
        pipe.InitBuffer(bufs.aux1, pairElems * sizeof(int32_t));
    }

    ctx.crci = bufs.crci.Get<float>();
    ctx.cr = ctx.crci;
    ctx.ci = ctx.crci[chunk];
    ctx.re = bufs.re.Get<float>();
    ctx.im = bufs.im.Get<float>();
    ctx.tmpA = bufs.tmpA.Get<float>();
    ctx.tmpB = bufs.tmpB.Get<float>();
    ctx.stage = bufs.stage.Get<float>();

    LocalTensor<int32_t> idx = bufs.idx.Get<int32_t>();
    if (wide) {
        // The wide beta-zero path reuses the output buffers while building the table.
        cblas3::BuildInterleaveIndex(
            idx, ctx.stage.ReinterpretCast<int32_t>(), ctx.crci.ReinterpretCast<int32_t>(), chunk, chunk);
    } else {
        cblas3::BuildInterleaveIndex(idx, bufs.aux0.Get<int32_t>(), bufs.aux1.Get<int32_t>(), chunk, chunk);
    }
    ctx.idxU = idx.ReinterpretCast<uint32_t>();

    if (tiling.reductionParts > 1U) {
        pipe.InitBuffer(bufs.reductionScratch, 3U * (tiling.reductionParts - 1U) * chunk * sizeof(float));
        ctx.reductionScratch = bufs.reductionScratch.Get<float>();
    }
    ctx.applyAlpha = (tiling.hasTemp != 0U);
    ctx.applyBeta = (tiling.betaRe != 0.0F || tiling.betaIm != 0.0F);
}

// The third Cube product uses (Ar + Ai)/2 and (Br + Bi)/2.
constexpr float PACKED_SUM_SCALE = 0.5F;
constexpr float PACKED_PRODUCT_SCALE = PACKED_SUM_SCALE * PACKED_SUM_SCALE;

__aicore__ inline void ReconstructProducts(
    LocalTensor<float> realOut, LocalTensor<float> imagOut, LocalTensor<float> p0, LocalTensor<float> p1,
    LocalTensor<float> p2, uint32_t len)
{
    const auto count = static_cast<int32_t>(len);
    Axpy(p2, p0, -PACKED_PRODUCT_SCALE, count);
    PipeBarrier<PIPE_V>();
    Axpy(p2, p1, -PACKED_PRODUCT_SCALE, count);
    PipeBarrier<PIPE_V>();
    Sub(realOut, p0, p1, len);
    Muls(imagOut, p2, 1.0F / PACKED_PRODUCT_SCALE, len);
    PipeBarrier<PIPE_V>();
}

__aicore__ inline void ScaleProducts(CgemmCombineCtx& ctx, const Cgemm3mCombineTilingData& tiling, uint32_t len)
{
    if (ctx.threeProducts) {
        if (tiling.alphaRe == 1.0F && tiling.alphaIm == 0.0F) {
            ReconstructProducts(ctx.cr, ctx.ci, ctx.re, ctx.im, ctx.tmpA, len);
            return;
        }
        ReconstructProducts(ctx.re, ctx.im, ctx.re, ctx.im, ctx.tmpA, len);
    }

    if (tiling.alphaRe != 0.0F) {
        Muls(ctx.cr, ctx.re, tiling.alphaRe, len);
        Muls(ctx.ci, ctx.im, tiling.alphaRe, len);
    } else {
        Duplicate(ctx.cr, 0.0F, len);
        Duplicate(ctx.ci, 0.0F, len);
    }
    if (tiling.alphaIm != 0.0F) {
        Muls(ctx.tmpA, ctx.im, tiling.alphaIm, len);
        Muls(ctx.tmpB, ctx.re, tiling.alphaIm, len);
        PipeBarrier<PIPE_V>();
        Sub(ctx.cr, ctx.cr, ctx.tmpA, len);
        Add(ctx.ci, ctx.ci, ctx.tmpB, len);
    }
    PipeBarrier<PIPE_V>();
}

// accRe = ar*re - ai*im, accIm = ar*im + ai*re.
// A zero component of alpha is skipped rather than multiplied through. Either
// product plane can reach the fp32 range limit on its own, and multiplying such
// an Inf by an alpha component of 0 yields NaN, which would carry into a part
// that is otherwise exact. Skipping matches the BLAS convention that a zero
// scalar leaves its operand unreferenced.
__aicore__ inline void AccumulateReductionParts(
    CgemmCombineCtx& ctx, const Cgemm3mCombineTilingData& t, uint64_t offset, uint32_t len)
{
    const uint32_t plane = t.reductionStride;
    const uint32_t parts = t.reductionParts - 1U;
    const uint32_t lenBytes = len * static_cast<uint32_t>(sizeof(float));
    const uint32_t ubStep = (len + 7U) / 8U * 8U;
    const uint32_t ubSpan = ubStep * parts;
    const uint64_t source = plane + offset;
    const DataCopyExtParams copy{
        static_cast<uint16_t>(parts), lenBytes, (plane - len) * static_cast<uint32_t>(sizeof(float)), 0U, 0U};
    const DataCopyPadExtParams<float> pad{false, 0U, 0U, 0.0F};
    DataCopyPad(ctx.reductionScratch, ctx.reGm[source], copy, pad);
    DataCopyPad(ctx.reductionScratch[ubSpan], ctx.imGm[source], copy, pad);
    DataCopyPad(ctx.reductionScratch[2U * ubSpan], ctx.thirdGm[source], copy, pad);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    for (uint32_t part = 0; part < parts; ++part) {
        const uint32_t local = part * ubStep;
        Add(ctx.re, ctx.re, ctx.reductionScratch[local], len);
        Add(ctx.im, ctx.im, ctx.reductionScratch[ubSpan + local], len);
        Add(ctx.tmpA, ctx.tmpA, ctx.reductionScratch[2U * ubSpan + local], len);
        PipeBarrier<PIPE_V>();
    }
}

__aicore__ inline void ApplyAlphaScale(
    CgemmCombineCtx& ctx, const Cgemm3mCombineTilingData& tiling, uint32_t col, uint32_t row, uint32_t len)
{
    DataCopyExtParams realParams{1U, len * static_cast<uint32_t>(sizeof(float)), 0U, 0U, 0U};
    DataCopyPadExtParams<float> padParams{false, 0U, 0U, 0.0F};
    const uint64_t planeOffset = static_cast<uint64_t>(col) * tiling.ldRe + row;

    DataCopyPad(ctx.re, ctx.reGm[planeOffset], realParams, padParams);
    DataCopyPad(ctx.im, ctx.imGm[planeOffset], realParams, padParams);
    if (ctx.threeProducts) {
        DataCopyPad(ctx.tmpA, ctx.thirdGm[planeOffset], realParams, padParams);
    }
    if (tiling.reductionParts > 1U) {
        AccumulateReductionParts(ctx, tiling, planeOffset, len);
    } else {
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    }
    ScaleProducts(ctx, tiling, len);
}

// accRe += br*Cr_old - bi*Ci_old, accIm += br*Ci_old + bi*Cr_old. The two product
// planes are free to reuse here, the alpha term having already been folded into
// cr/ci. A zero component of beta is skipped for the same reason as in
// ApplyAlphaScale: the incoming C may itself carry a non-finite value, and
// 0 * Inf is NaN.
__aicore__ inline void ApplyBetaScale(
    CgemmCombineCtx& ctx, const Cgemm3mCombineTilingData& tiling, uint64_t cOffset, uint32_t len)
{
    uint64_t rsvdCnt = 0;
    DataCopyPadExtParams<float> padParams{false, 0U, 0U, 0.0F};
    DataCopyExtParams cParams{1U, len * cblas3::COMPLEX_ELENUM * static_cast<uint32_t>(sizeof(float)), 0U, 0U, 0U};
    DataCopyPad(ctx.stage, ctx.cGm[cOffset], cParams, padParams);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);

    const uint16_t repeats = static_cast<uint16_t>(
        cblas3::CeilDivU(len * cblas3::COMPLEX_ELENUM * static_cast<uint32_t>(sizeof(float)), cblas3::BYTENUM_REPEAT));
    GatherMask(ctx.tmpA, ctx.stage, 1, false, 0, {1, repeats, 8, 8}, rsvdCnt);
    GatherMask(ctx.tmpB, ctx.stage, 2, false, 0, {1, repeats, 8, 8}, rsvdCnt);
    PipeBarrier<PIPE_V>();

    if (tiling.betaRe != 0.0F) {
        Muls(ctx.re, ctx.tmpA, tiling.betaRe, len);
        Muls(ctx.im, ctx.tmpB, tiling.betaRe, len);
        PipeBarrier<PIPE_V>();
        Add(ctx.cr, ctx.cr, ctx.re, len);
        Add(ctx.ci, ctx.ci, ctx.im, len);
        PipeBarrier<PIPE_V>();
    }
    if (tiling.betaIm != 0.0F) {
        Muls(ctx.re, ctx.tmpB, tiling.betaIm, len);
        Muls(ctx.im, ctx.tmpA, tiling.betaIm, len);
        PipeBarrier<PIPE_V>();
        Sub(ctx.cr, ctx.cr, ctx.re, len);
        Add(ctx.ci, ctx.ci, ctx.im, len);
        PipeBarrier<PIPE_V>();
    }
}

__aicore__ inline void WriteCombineResult(
    CgemmCombineCtx& ctx, const Cgemm3mCombineTilingData& tiling, uint64_t cOffset, uint32_t len)
{
    if (ctx.applyBeta) {
        ApplyBetaScale(ctx, tiling, cOffset, len);
    }

    Gather(ctx.stage, ctx.crci, ctx.idxU, 0U, len * cblas3::COMPLEX_ELENUM);
    PipeBarrier<PIPE_V>();
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);

    DataCopyExtParams outParams{1U, len * cblas3::COMPLEX_ELENUM * static_cast<uint32_t>(sizeof(float)), 0U, 0U, 0U};
    DataCopyPad(ctx.cGm[cOffset], ctx.stage, outParams);

    // Both queues must wait on MTE3 before the next iteration reuses `stage`:
    // MTE3_V covers the Gather that writes it, MTE3_MTE2 the DataCopyPad that
    // reads C_old into it. Relying on MTE2_V transitivity would break on the path
    // where neither alpha nor beta is applied, which issues no MTE2 at all.
    SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
}

// One contiguous run of `len` rows inside column `col`, starting at `row`.
__aicore__ inline void CombineOneChunk(
    CgemmCombineCtx& ctx, const Cgemm3mCombineTilingData& tiling, uint32_t col, uint32_t row, uint32_t len)
{
    if (ctx.applyAlpha) {
        ApplyAlphaScale(ctx, tiling, col, row, len);
    } else {
        Duplicate(ctx.cr, 0.0F, len);
        Duplicate(ctx.ci, 0.0F, len);
        PipeBarrier<PIPE_V>();
    }

    const uint64_t cOffset = (static_cast<uint64_t>(col) * tiling.ldc + row) * cblas3::COMPLEX_ELENUM;
    WriteCombineResult(ctx, tiling, cOffset, len);
}
} // namespace

// ===========================================================================
//  Kernel entries
// ===========================================================================
namespace {
constexpr uint32_t PACK_MIN_TILE_COLUMNS = 8U;
constexpr uint32_t PACK_MAX_TILE_ROWS = 256U;
constexpr uint32_t PACK_MAX_TILE_ELEMENTS = 4096U;
constexpr uint32_t PACK_MIN_BATCH_COLUMNS = 512U;
constexpr uint32_t PACK_COMPLEX_BYTES = 2U * sizeof(float);
constexpr uint32_t PACK_COMPLEX_PER_REPEAT = cblas3::BYTENUM_REPEAT / PACK_COMPLEX_BYTES;

struct PackedOperandGm {
    GlobalTensor<float> source;
    GlobalTensor<float> real;
    GlobalTensor<float> imag;
    GlobalTensor<float> sum;
};

struct PackedOperandUb {
    LocalTensor<float> stage;
    LocalTensor<float> real;
    LocalTensor<float> imag;
    LocalTensor<float> sum;
};

__aicore__ inline void InitPackedOperandGm(PackedOperandGm& gm, GM_ADDR input, GM_ADDR real, GM_ADDR imag, GM_ADDR sum)
{
    gm.source.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(input));
    gm.real.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(real));
    gm.imag.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(imag));
    gm.sum.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(sum));
}

__aicore__ inline void ScaleSplitChunk(
    LocalTensor<float> real, LocalTensor<float> imag, uint32_t len, const CBlas3SplitTilingData& t)
{
    if (t.scaleEnabled != 0U) {
        Muls(real, real, t.scaleFactor, len);
        Muls(imag, imag, t.negateImag != 0U ? -t.scaleFactor : t.scaleFactor, len);
        PipeBarrier<PIPE_V>();
    } else if (t.negateImag != 0U) {
        Muls(imag, imag, -1.0F, len);
        PipeBarrier<PIPE_V>();
    }
}

__aicore__ inline void FormPackedSum(
    LocalTensor<float> sum, LocalTensor<float> real, LocalTensor<float> imag, uint32_t len)
{
    // Scale each component before adding so that any finite pair has a finite sum plane.
    Muls(sum, real, PACKED_SUM_SCALE, len);
    PipeBarrier<PIPE_V>();
    Axpy(sum, imag, PACKED_SUM_SCALE, static_cast<int32_t>(len));
}

__aicore__ inline void StoreThreePlaneChunk(
    const PackedOperandGm& gm, LocalTensor<float> stage, LocalTensor<float> real, LocalTensor<float> imag,
    uint64_t offset, uint32_t len)
{
    FormPackedSum(stage, real, imag, len);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);

    const DataCopyExtParams copy{1U, len * static_cast<uint32_t>(sizeof(float)), 0U, 0U, 0U};
    DataCopyPad(gm.real[offset], real, copy);
    DataCopyPad(gm.imag[offset], imag, copy);
    DataCopyPad(gm.sum[offset], stage, copy);
    cblas3::SyncAfterChunkStore();
}

// Pack tall columns in UB-sized chunks while forming the third Cgemm3m plane.
__aicore__ inline void SplitThreePlanes(
    GM_ADDR input, GM_ADDR real, GM_ADDR imag, GM_ADDR sum, const CBlas3SplitTilingData& t)
{
    const auto cores = static_cast<uint32_t>(GetBlockNum());
    if (cores == 0U) {
        return;
    }
    PackedOperandGm gm;
    InitPackedOperandGm(gm, input, real, imag, sum);
    TPipe pipe;
    TBuf<TPosition::VECCALC> stageBuffer;
    TBuf<TPosition::VECCALC> realBuffer;
    TBuf<TPosition::VECCALC> imagBuffer;
    constexpr uint32_t chunk = cblas3::SPLIT_CHUNK;
    pipe.InitBuffer(stageBuffer, chunk * PACK_COMPLEX_BYTES);
    pipe.InitBuffer(realBuffer, chunk * sizeof(float));
    pipe.InitBuffer(imagBuffer, chunk * sizeof(float));
    const auto stage = stageBuffer.Get<float>();
    const auto re = realBuffer.Get<float>();
    const auto im = imagBuffer.Get<float>();

    for (uint32_t col = GetBlockIdx(); col < t.cols; col += cores) {
        const uint64_t src = static_cast<uint64_t>(col) * t.lda * 2U;
        const uint64_t dst = static_cast<uint64_t>(col) * t.packedLd;
        for (uint32_t base = 0; base < t.rows; base += chunk) {
            const uint32_t len = cblas3::SplitChunkLen(base, t.rows);
            cblas3::LoadChunkDeinterleaved(gm.source, src, base, len, stage, re, im);
            ScaleSplitChunk(re, im, len, t);
            StoreThreePlaneChunk(gm, stage, re, im, dst + base, len);
        }
    }
}

__aicore__ inline void ZeroPackedRows(GM_ADDR real, GM_ADDR imag, GM_ADDR sum, const CBlas3SplitTilingData& t)
{
    TPipe pipe;
    TBuf<TPosition::VECCALC> zerosBuffer;
    pipe.InitBuffer(zerosBuffer, 16U * sizeof(float));
    const auto zeros = zerosBuffer.Get<float>();
    Duplicate(zeros, 0.0F, 16U);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    GlobalTensor<float> r;
    GlobalTensor<float> i;
    GlobalTensor<float> s;
    r.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(real));
    i.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(imag));
    s.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(sum));
    const DataCopyExtParams copy{1U, (t.packedLd - t.rows) * static_cast<uint32_t>(sizeof(float)), 0U, 0U, 0U};
    for (uint64_t col = GetBlockIdx(); col < t.cols; col += GetBlockNum()) {
        const uint64_t dst = col * t.packedLd + t.rows;
        DataCopyPad(r[dst], zeros, copy);
        DataCopyPad(i[dst], zeros, copy);
        DataCopyPad(s[dst], zeros, copy);
    }
    PipeBarrier<PIPE_ALL>();
}

__aicore__ inline uint32_t GetPackTileColumns(
    const CBlas3SplitTilingData& t, uint32_t cores, bool longColumns, bool forceGrouped, bool grouped)
{
    constexpr uint32_t maxTileColumns = 32U;
    // A wide column fits one UB chunk. Keep individual DMA and vector
    // setup outside the short-column loops.
    const uint32_t targetColumns =
        longColumns ? 1U :
                      (forceGrouped && t.cols < PACK_MIN_BATCH_COLUMNS ?
                           cblas3::CeilDivU(t.cols, cores) :
                           (t.rows == t.packedLd ?
                                (grouped ? 16U : PACK_MIN_TILE_COLUMNS) :
                                cblas3::CeilDivU(t.cols, 2U * cores * PACK_MIN_TILE_COLUMNS) * PACK_MIN_TILE_COLUMNS));
    // A dedicated wide-column team can use fewer, larger DMA batches.
    const bool widePack = grouped && t.cols >= 2048U && t.packedLd <= 64U;
    uint32_t width = min(targetColumns, maxTileColumns);
    if (widePack) {
        const uint32_t maxWidth = t.rows == t.packedLd ? 32U : 64U;
        const uint32_t waves = cblas3::CeilDivU(t.cols, cores * maxWidth);
        width = cblas3::CeilDivU(t.cols, cores * waves);
    }
    // One DMA group per core for mid-size, tall packed operands. Five
    // float planes at this tile size occupy at most 120 KiB of UB.
    const bool mediumTall = t.packedLd >= 768U && t.packedLd <= 1024U && t.cols >= 192U && t.cols < 256U;
    constexpr uint32_t mediumTallTile = 6144U;
    const uint32_t maxElements = mediumTall ? mediumTallTile : PACK_MAX_TILE_ELEMENTS;
    if (t.packedLd == 0U) {
        return 0U;
    }
    return min(width, maxElements / t.packedLd);
}

__aicore__ inline void PackOperandTile(
    const PackedOperandGm& gm, const PackedOperandUb& ub, const CBlas3SplitTilingData& t, uint64_t first,
    uint32_t columns, uint32_t extra, uint32_t count, uint32_t gmStride, uint32_t ubStride,
    const DataCopyPadExtParams<float>& pad)
{
    if (ubStride != 0U) {
        Duplicate(ub.stage, 0.0F, count * 2U);
    } else if (extra != 0U) {
        Duplicate(ub.stage[columns * t.packedLd * 2U], 0.0F, extra * t.packedLd * 2U);
    }
    if (ubStride != 0U || extra != 0U) {
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
    }
    const DataCopyExtParams copy{static_cast<uint16_t>(columns), t.rows * PACK_COMPLEX_BYTES, gmStride, ubStride, 0U};
    DataCopyPad(ub.stage, gm.source[first * t.lda * 2U], copy, pad);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    const auto repeats = static_cast<uint16_t>(cblas3::CeilDivU(count, PACK_COMPLEX_PER_REPEAT));
    const uint32_t tail = repeats * PACK_COMPLEX_PER_REPEAT - count;
    if (tail != 0U) {
        Duplicate(ub.stage[count * 2U], 0.0F, tail * 2U);
        PipeBarrier<PIPE_V>();
    }
    uint64_t unused = 0;
    GatherMask(ub.real, ub.stage, 1, false, 0, {1, repeats, 8, 8}, unused);
    GatherMask(ub.imag, ub.stage, 2, false, 0, {1, repeats, 8, 8}, unused);
    PipeBarrier<PIPE_V>();
    if (t.negateImag != 0U) {
        Muls(ub.imag, ub.imag, -1.0F, count);
        PipeBarrier<PIPE_V>();
    }
    FormPackedSum(ub.sum, ub.real, ub.imag, count);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    const uint64_t out = first * t.packedLd;
    DataCopy(gm.real[out], ub.real, count);
    DataCopy(gm.imag[out], ub.imag, count);
    DataCopy(gm.sum[out], ub.sum, count);
    cblas3::SyncAfterChunkStore();
}

__aicore__ inline bool PackOperandTiles(
    GM_ADDR input, GM_ADDR real, GM_ADDR imag, GM_ADDR sum, const CBlas3SplitTilingData& t, uint32_t paddedColumns,
    uint32_t firstCore, uint32_t cores, uint32_t tileColumns)
{
    if (tileColumns == 0U) {
        return false;
    }
    PackedOperandGm gm;
    InitPackedOperandGm(gm, input, real, imag, sum);
    TPipe pipe;
    TBuf<TPosition::VECCALC> stageBuffer;
    TBuf<TPosition::VECCALC> realBuffer;
    TBuf<TPosition::VECCALC> imagBuffer;
    TBuf<TPosition::VECCALC> sumBuffer;
    const uint32_t elements = tileColumns * t.packedLd;
    // Normal-mode GatherMask reads and writes complete repeats, including the tail.
    const uint32_t repeatElements = cblas3::CeilDivU(elements, PACK_COMPLEX_PER_REPEAT) * PACK_COMPLEX_PER_REPEAT;
    pipe.InitBuffer(stageBuffer, repeatElements * PACK_COMPLEX_BYTES);
    pipe.InitBuffer(realBuffer, repeatElements * sizeof(float));
    pipe.InitBuffer(imagBuffer, repeatElements * sizeof(float));
    pipe.InitBuffer(sumBuffer, elements * sizeof(float));
    const PackedOperandUb ub{
        stageBuffer.Get<float>(), realBuffer.Get<float>(), imagBuffer.Get<float>(), sumBuffer.Get<float>()};
    const uint32_t dmaRows = (t.rows + 3U) / 4U * 4U;
    const uint32_t gmStride = (t.lda - t.rows) * PACK_COMPLEX_BYTES;
    const uint32_t ubStride = (t.packedLd - dmaRows) / 4U;
    const uint8_t padRight = static_cast<uint8_t>((dmaRows - t.rows) * 2U);
    const DataCopyPadExtParams<float> pad{padRight != 0U, 0U, padRight, 0.0F};
    const uint32_t lastColumns = t.cols % tileColumns;
    const bool packTrailingColumns =
        paddedColumns != 0U && lastColumns != 0U && paddedColumns <= tileColumns - lastColumns;
    const uint64_t step = static_cast<uint64_t>(cores) * tileColumns;
    for (uint64_t first = static_cast<uint64_t>(GetBlockIdx() - firstCore) * tileColumns; first < t.cols;
         first += step) {
        const uint32_t columns = min(tileColumns, static_cast<uint32_t>(t.cols - first));
        const uint32_t extra = packTrailingColumns && first + columns == t.cols ? paddedColumns : 0U;
        const uint32_t count = (columns + extra) * t.packedLd;
        PackOperandTile(gm, ub, t, first, columns, extra, count, gmStride, ubStride, pad);
    }
    return packTrailingColumns;
}

template <bool PadRows>
__aicore__ inline bool SplitPackedOperand(
    GM_ADDR input, GM_ADDR real, GM_ADDR imag, GM_ADDR sum, const CBlas3SplitTilingData& t, bool padRows,
    uint32_t paddedColumns = 0, uint32_t firstCore = 0, uint32_t groupCores = 0)
{
    const uint32_t cores = groupCores == 0U ? static_cast<uint32_t>(GetBlockNum()) : groupCores;
    if (cores == 0U || t.packedLd == 0U) {
        return false;
    }
    const bool forceGrouped = PadRows && (padRows || groupCores != 0U);
    const bool longColumns = t.packedLd > PACK_MAX_TILE_ROWS && t.packedLd <= PACK_MAX_TILE_ELEMENTS && t.cols <= 128U;
    const bool mediumMatrix = t.packedLd >= 256U && t.packedLd <= 1024U && t.cols >= 192U && t.cols <= 1024U;
    const bool shortColumns = t.packedLd <= PACK_MAX_TILE_ROWS && (forceGrouped || t.cols >= PACK_MIN_BATCH_COLUMNS);
    if ((!longColumns && !mediumMatrix && !shortColumns) || t.lda > 0xffffffffU / PACK_COMPLEX_BYTES) {
        SplitThreePlanes(input, real, imag, sum, t);
        if (PadRows && padRows) {
            ZeroPackedRows(real, imag, sum, t);
        }
        return false;
    }
    const uint32_t tileColumns = GetPackTileColumns(t, cores, longColumns, forceGrouped, groupCores != 0U);
    return PackOperandTiles(input, real, imag, sum, t, PadRows ? paddedColumns : 0U, firstCore, cores, tileColumns);
}

__aicore__ inline void ZeroPackedColumns(
    GM_ADDR real, GM_ADDR imag, GM_ADDR sum, const CBlas3SplitTilingData& t, uint32_t paddedColumns,
    uint32_t firstCore = 0, uint32_t groupCores = 0)
{
    if (paddedColumns == 0U) {
        return;
    }
    constexpr uint32_t chunk = 1024U;
    const uint64_t start = static_cast<uint64_t>(t.cols) * t.packedLd;
    const uint64_t length = static_cast<uint64_t>(paddedColumns) * t.packedLd;
    const uint32_t cores = groupCores == 0U ? static_cast<uint32_t>(GetBlockNum()) : groupCores;
    const uint64_t step = static_cast<uint64_t>(cores) * chunk;
    uint64_t offset = static_cast<uint64_t>(GetBlockIdx() - firstCore) * chunk;
    if (offset >= length) {
        return;
    }
    TPipe pipe;
    TBuf<TPosition::VECCALC> zeroBuffer;
    pipe.InitBuffer(zeroBuffer, chunk * sizeof(float));
    const auto zeros = zeroBuffer.Get<float>();
    Duplicate(zeros, 0.0F, chunk);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    GlobalTensor<float> r;
    GlobalTensor<float> i;
    GlobalTensor<float> s;
    r.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(real));
    i.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(imag));
    s.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(sum));
    for (; offset < length; offset += step) {
        const uint32_t count = static_cast<uint32_t>(min(length - offset, static_cast<uint64_t>(chunk)));
        DataCopy(r[start + offset], zeros, count);
        DataCopy(i[start + offset], zeros, count);
        DataCopy(s[start + offset], zeros, count);
    }
    PipeBarrier<PIPE_ALL>();
}
} // namespace

extern "C" __global__ __aicore__ void cgemm3m_split_kernel(
    GM_ADDR a, GM_ADDR ar, GM_ADDR ai, GM_ADDR aSum, GM_ADDR b, GM_ADDR br, GM_ADDR bi, GM_ADDR bSum,
    CBlas3SplitTilingData splitA, CBlas3SplitTilingData splitB, uint32_t paddedColumnsA, uint32_t paddedColumnsB)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    SplitPackedOperand<false>(a, ar, ai, aSum, splitA, false);
    SplitPackedOperand<false>(b, br, bi, bSum, splitB, false);
    ZeroPackedColumns(ar, ai, aSum, splitA, paddedColumnsA);
    ZeroPackedColumns(br, bi, bSum, splitB, paddedColumnsB);
}

extern "C" __global__ __aicore__ void cgemm3m_padded_split_kernel(
    GM_ADDR a, GM_ADDR ar, GM_ADDR ai, GM_ADDR aSum, GM_ADDR b, GM_ADDR br, GM_ADDR bi, GM_ADDR bSum,
    CBlas3SplitTilingData splitA, CBlas3SplitTilingData splitB, uint32_t paddedColumnsA, uint32_t paddedColumnsB,
    bool padRowsA, bool padRowsB)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const uint32_t cores = GetBlockNum();
    // Wide output reuses a small A across many B columns. Pack A and B on
    // independent AIV blocks when both fit the grouped DMA path.
    const bool wideB = splitA.cols <= 128U && splitB.cols >= 2048U;
    const bool balanced = splitA.cols == splitB.cols && splitA.cols >= 64U && splitA.cols <= 128U;
    const bool tallA = splitA.packedLd >= 1024U && splitA.packedLd <= 4096U && splitB.packedLd <= 128U &&
                       splitA.cols <= 128U && splitB.cols <= 128U;
    const bool tallB = splitB.packedLd >= 1024U && splitB.packedLd <= 4096U && splitA.packedLd >= 256U &&
                       splitA.packedLd <= 512U && splitA.cols <= 128U && splitB.cols <= 128U;
    const bool compact = splitA.packedLd <= 128U && splitB.packedLd <= 128U && (wideB || balanced);
    if (cores >= 16U && (tallA || tallB || compact) && splitA.lda <= 0x1fffffffU && splitB.lda <= 0x1fffffffU) {
        const bool narrowWidePack =
            wideB && splitA.packedLd <= 64U && splitB.packedLd <= 64U && splitB.rows != splitB.packedLd;
        // The short A input fits in a small team. Shift the other cores to
        // equally sized DMA groups along B's long dimension.
        const uint32_t aCores =
            narrowWidePack ? cores / 10U : (tallA ? cores - cores / 5U : ((wideB || tallB) ? cores / 5U : cores / 2U));
        if (static_cast<uint32_t>(GetBlockIdx()) < aCores) {
            if (!SplitPackedOperand<true>(a, ar, ai, aSum, splitA, padRowsA, paddedColumnsA, 0U, aCores)) {
                ZeroPackedColumns(ar, ai, aSum, splitA, paddedColumnsA, 0U, aCores);
            }
        } else {
            const uint32_t bCores = cores - aCores;
            if (!SplitPackedOperand<true>(b, br, bi, bSum, splitB, padRowsB, paddedColumnsB, aCores, bCores)) {
                ZeroPackedColumns(br, bi, bSum, splitB, paddedColumnsB, aCores, bCores);
            }
        }
        return;
    }
    const bool packedA = SplitPackedOperand<true>(a, ar, ai, aSum, splitA, padRowsA, paddedColumnsA);
    const bool packedB = SplitPackedOperand<true>(b, br, bi, bSum, splitB, padRowsB, paddedColumnsB);
    if (!packedA) {
        ZeroPackedColumns(ar, ai, aSum, splitA, paddedColumnsA);
    }
    if (!packedB) {
        ZeroPackedColumns(br, bi, bSum, splitB, paddedColumnsB);
    }
}

namespace {
__aicore__ inline void AddColumnPaddingOffsets(
    const LocalTensor<int32_t>& offsets, const LocalTensor<int32_t>& column, const LocalTensor<float>& quotient,
    const Cgemm3mCombineTilingData& t, uint32_t lanes)
{
    // Extend the interleave table with the padding skipped after each logical column.
    CreateVecIndex(column, 0, lanes);
    PipeBarrier<PIPE_V>();
    ShiftRight(column, column, 1, lanes);
    PipeBarrier<PIPE_V>();
    Cast(quotient, column, RoundMode::CAST_NONE, lanes);
    PipeBarrier<PIPE_V>();
    // The half-element offset keeps floor((i + 0.5) / m) away from integer boundaries.
    Adds(quotient, quotient, 0.5F, lanes);
    PipeBarrier<PIPE_V>();
    Muls(quotient, quotient, 1.0F / t.m, lanes);
    PipeBarrier<PIPE_V>();
    Cast(column, quotient, RoundMode::CAST_FLOOR, lanes);
    PipeBarrier<PIPE_V>();
    Muls(column, column, static_cast<int32_t>((t.ldRe - t.m) * sizeof(float)), lanes);
    PipeBarrier<PIPE_V>();
    Add(offsets, offsets, column, lanes);
    PipeBarrier<PIPE_V>();
}

__aicore__ inline void CombineShortColumns(
    CgemmCombineCtx& ctx, const Cgemm3mCombineTilingData& t, uint32_t coreIdx, uint32_t coreNum, uint32_t chunk)
{
    constexpr uint32_t columnsMax = 32U;
    const uint32_t maxColumns = min(columnsMax, chunk / t.ldRe);
    const uint32_t columnsPerTile = maxColumns / 4U * 4U;
    const uint32_t lanes = columnsPerTile * t.m * cblas3::COMPLEX_ELENUM;
    AddColumnPaddingOffsets(
        ctx.idxU.ReinterpretCast<int32_t>(), ctx.stage.ReinterpretCast<int32_t>(), ctx.crci, t, lanes);

    const uint64_t stride = static_cast<uint64_t>(coreNum) * columnsPerTile;
    for (uint64_t first = static_cast<uint64_t>(coreIdx) * columnsPerTile; first < t.n; first += stride) {
        const uint32_t columns = min(columnsPerTile, static_cast<uint32_t>(t.n - first));
        const uint32_t paddedCount = columns * t.ldRe;
        const uint64_t source = first * t.ldRe;
        DataCopy(ctx.re, ctx.reGm[source], paddedCount);
        DataCopy(ctx.im, ctx.imGm[source], paddedCount);
        DataCopy(ctx.tmpA, ctx.thirdGm[source], paddedCount);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        ScaleProducts(ctx, t, paddedCount);
        WriteCombineResult(ctx, t, first * t.ldc * cblas3::COMPLEX_ELENUM, columns * t.m);
    }
}

// Overlap the product-plane reads and interleaved stores in the wide beta-zero path.
constexpr uint32_t STREAM_TILE = 2048U;

struct CgemmStreamTile {
    uint64_t input;
    uint64_t output;
    uint32_t len;
    uint16_t columns;
};

__aicore__ inline CgemmStreamTile GetStreamTile(
    const Cgemm3mCombineTilingData& t, uint64_t task, uint32_t tilesPerColumn, bool contiguous, uint32_t groupedColumns,
    uint32_t tileSize)
{
    if (groupedColumns != 0U) {
        const uint64_t firstCol = task * groupedColumns;
        const uint32_t cols = min(groupedColumns, static_cast<uint32_t>(t.n - firstCol));
        return {firstCol * t.ldRe, firstCol * t.ldc * 2U, cols * t.ldRe, static_cast<uint16_t>(cols)};
    }
    if (contiguous) {
        const uint64_t first = task * tileSize;
        const uint64_t end = static_cast<uint64_t>(t.m) * t.n;
        const auto len = static_cast<uint32_t>(min(end - first, static_cast<uint64_t>(tileSize)));
        return {first, first * 2U, len, 1U};
    }
    if (tilesPerColumn == 0U) {
        return {};
    }
    const uint64_t col = task / tilesPerColumn;
    const uint32_t row = (task % tilesPerColumn) * tileSize;
    const uint32_t len = min(t.m - row, tileSize);
    return {col * t.ldRe + row, (col * t.ldc + row) * 2U, len, 1U};
}

template <bool aligned, bool realBeta, uint32_t tileSize, uint32_t queueDepth>
__aicore__ inline void PrefetchStreamTile(
    TQue<TPosition::VECIN, queueDepth>& queue, const GlobalTensor<float>& a, const GlobalTensor<float>& b,
    const GlobalTensor<float>& c, const GlobalTensor<float>& oldC, const CgemmStreamTile& tile,
    const Cgemm3mCombineTilingData& t)
{
    auto input = queue.template AllocTensor<float>();
    if constexpr (aligned) {
        DataCopy(input, a[tile.input], tile.len);
        DataCopy(input[tileSize], b[tile.input], tile.len);
        DataCopy(input[2U * tileSize], c[tile.input], tile.len);
    } else {
        const DataCopyExtParams copy{1U, tile.len * static_cast<uint32_t>(sizeof(float)), 0U, 0U, 0U};
        const DataCopyPadExtParams<float> pad{false, 0U, 0U, 0.0F};
        DataCopyPad(input, a[tile.input], copy, pad);
        DataCopyPad(input[tileSize], b[tile.input], copy, pad);
        DataCopyPad(input[2U * tileSize], c[tile.input], copy, pad);
    }
    if constexpr (realBeta) {
        constexpr uint32_t complexBytes = 2U * sizeof(float);
        const uint32_t rowBytes = t.m * complexBytes;
        const uint32_t ubGap = aligned ? t.ldRe * complexBytes / 32U - (rowBytes + 31U) / 32U : 0U;
        const DataCopyExtParams copy{tile.columns, aligned ? rowBytes : tile.len * complexBytes, 0U, ubGap, 0U};
        const DataCopyPadExtParams<float> pad{false, 0U, 0U, 0.0F};
        DataCopyPad(input[3U * tileSize], oldC[tile.output], copy, pad);
    }
    queue.EnQue(input);
}

struct StreamLayout {
    bool contiguous;
    uint32_t groupedColumns;
    uint32_t tilesPerColumn;
    uint64_t tasks;
};

struct StreamPlanes {
    GlobalTensor<float> ag;
    GlobalTensor<float> bg;
    GlobalTensor<float> cg;
    GlobalTensor<float> outGm;
};

template <bool compactColumns, uint32_t tileSize>
__aicore__ inline StreamLayout GetStreamLayout(const Cgemm3mCombineTilingData& t, uint32_t coreNum)
{
    if (t.ldRe == 0U || coreNum == 0U) {
        return {};
    }
    const bool contiguous = t.ldRe == t.m && t.ldc == t.m;
    const uint32_t maxGroup = compactColumns ? min(32U, tileSize / t.ldRe) : 1U;
    const uint32_t columnsPerCore = cblas3::CeilDivU(t.n, coreNum);
    const uint32_t waves = cblas3::CeilDivU(columnsPerCore, maxGroup);
    // A larger tile may leave the last wave mostly idle. Keep its number of
    // DMA submissions and distribute the same columns more evenly.
    const uint32_t groupedColumns = compactColumns ? cblas3::CeilDivU(columnsPerCore, waves) : 0U;
    const uint32_t tilesPerColumn = (t.m + tileSize - 1U) / tileSize;
    const uint64_t total = static_cast<uint64_t>(t.m) * t.n;
    const uint64_t tasks = compactColumns ? cblas3::CeilDivU(t.n, groupedColumns) :
                                            (contiguous ? (total + tileSize - 1U) / tileSize :
                                                          static_cast<uint64_t>(tilesPerColumn) * t.n);
    return {contiguous, groupedColumns, tilesPerColumn, tasks};
}

template <bool compactColumns, bool realBeta, uint32_t tileSize, uint32_t queueDepth, bool alignedContiguous>
__aicore__ inline void EmitStreamTile(
    TQue<TPosition::VECIN, queueDepth>& inputQueue, TQue<TPosition::VECOUT, queueDepth>& outputQueue,
    const GlobalTensor<float>& output, LocalTensor<float> result, LocalTensor<int32_t> index,
    const CgemmStreamTile& current, const Cgemm3mCombineTilingData& t)
{
    constexpr uint32_t complexBytes = 2U * sizeof(float);
    constexpr uint32_t dmaBlock = 32U;
    const uint32_t rowBytes = t.m * complexBytes;
    const uint32_t ubColumn = (rowBytes + dmaBlock - 1U) / dmaBlock;
    const uint32_t srcGap = compactColumns ? t.ldRe * complexBytes / dmaBlock - ubColumn : 0U;

    auto planes = inputQueue.template DeQue<float>();
    auto out = outputQueue.template AllocTensor<float>();
    ReconstructProducts(result, result[tileSize], planes, planes[tileSize], planes[2U * tileSize], current.len);
    const uint32_t complexLanes = current.len * 2U;
    Gather(out, result, index.ReinterpretCast<uint32_t>(), 0U, complexLanes);
    if constexpr (realBeta) {
        auto oldC = planes[3U * tileSize];
        PipeBarrier<PIPE_V>();
        if (t.alphaRe == -1.0F && t.betaRe == 1.0F) {
            Sub(out, oldC, out, complexLanes);
        } else {
            if (t.alphaRe != 1.0F) {
                Muls(out, out, t.alphaRe, complexLanes);
            }
            if (t.betaRe != 1.0F) {
                Muls(oldC, oldC, t.betaRe, complexLanes);
            }
            PipeBarrier<PIPE_V>();
            Add(out, out, oldC, complexLanes);
        }
    }
    inputQueue.FreeTensor(planes);
    outputQueue.EnQue(out);
    out = outputQueue.template DeQue<float>();
    // UB columns start at the packed pitch. DMA skips that padding and
    // stores only the user's logical column length.
    if constexpr (alignedContiguous) {
        DataCopy(output[current.output], out, complexLanes);
    } else {
        const DataCopyExtParams copy{
            current.columns, compactColumns ? rowBytes : current.len * complexBytes, srcGap, 0U, 0U};
        DataCopyPad(output[current.output], out, copy);
    }
    outputQueue.FreeTensor(out);
}

template <
    bool compactColumns, bool realBeta, bool alignedLoads, uint32_t tileSize, uint32_t queueDepth,
    bool alignedContiguous>
__aicore__ inline void RunStreamTiles(
    TQue<TPosition::VECIN, queueDepth>& inputQueue, TQue<TPosition::VECOUT, queueDepth>& outputQueue,
    const StreamPlanes& gm, LocalTensor<float> result, LocalTensor<int32_t> index, const Cgemm3mCombineTilingData& t,
    const StreamLayout& layout, uint32_t coreIdx, uint32_t coreNum)
{
    auto current = GetStreamTile(t, coreIdx, layout.tilesPerColumn, layout.contiguous, layout.groupedColumns, tileSize);
    PrefetchStreamTile<alignedLoads, realBeta, tileSize, queueDepth>(
        inputQueue, gm.ag, gm.bg, gm.cg, gm.outGm, current, t);
    for (uint64_t task = coreIdx; task < layout.tasks; task += coreNum) {
        CgemmStreamTile next{};
        const bool hasNext = task + coreNum < layout.tasks;
        if (hasNext) {
            next = GetStreamTile(
                t, task + coreNum, layout.tilesPerColumn, layout.contiguous, layout.groupedColumns, tileSize);
            if constexpr (queueDepth > 1U) {
                PrefetchStreamTile<alignedLoads, realBeta, tileSize, queueDepth>(
                    inputQueue, gm.ag, gm.bg, gm.cg, gm.outGm, next, t);
            }
        }
        EmitStreamTile<compactColumns, realBeta, tileSize, queueDepth, alignedContiguous>(
            inputQueue, outputQueue, gm.outGm, result, index, current, t);
        if constexpr (queueDepth == 1U) {
            if (hasNext) {
                PrefetchStreamTile<alignedLoads, realBeta, tileSize, queueDepth>(
                    inputQueue, gm.ag, gm.bg, gm.cg, gm.outGm, next, t);
            }
        }
        current = next;
    }
    PipeBarrier<PIPE_ALL>();
}

template <
    bool compactColumns, bool realBeta = false, bool useAlignedLoads = true, uint32_t tileSize = STREAM_TILE,
    uint32_t queueDepth = 2U, bool alignedContiguous = false>
__aicore__ inline void CombineStreamTiles(
    GM_ADDR a, GM_ADDR b, GM_ADDR c, GM_ADDR output, const Cgemm3mCombineTilingData& t, uint32_t coreIdx,
    uint32_t coreNum)
{
    const auto layout = GetStreamLayout<compactColumns, tileSize>(t, coreNum);
    if (coreIdx >= layout.tasks) {
        return;
    }

    TPipe pipe;
    TQue<TPosition::VECIN, queueDepth> inputQueue;
    TQue<TPosition::VECOUT, queueDepth> outputQueue;
    TBuf<TPosition::VECCALC> resultBuf;
    TBuf<TPosition::VECCALC> indexBuf;
    TBuf<TPosition::VECCALC> indexTmp0Buf;
    TBuf<TPosition::VECCALC> indexTmp1Buf;
    constexpr uint32_t inputPlanes = realBeta ? 5U : 3U;
    pipe.InitBuffer(inputQueue, queueDepth, inputPlanes * tileSize * sizeof(float));
    pipe.InitBuffer(outputQueue, queueDepth, 2U * tileSize * sizeof(float));
    pipe.InitBuffer(resultBuf, 2U * tileSize * sizeof(float));
    pipe.InitBuffer(indexBuf, 2U * tileSize * sizeof(int32_t));
    pipe.InitBuffer(indexTmp0Buf, 2U * tileSize * sizeof(int32_t));
    pipe.InitBuffer(indexTmp1Buf, 2U * tileSize * sizeof(int32_t));
    auto result = resultBuf.Get<float>();
    auto index = indexBuf.Get<int32_t>();
    const auto indexTmp0 = indexTmp0Buf.Get<int32_t>();
    const auto indexTmp1 = indexTmp1Buf.Get<int32_t>();
    cblas3::BuildInterleaveIndex(index, indexTmp0, indexTmp1, tileSize, tileSize);
    StreamPlanes gm;
    gm.ag.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(a));
    gm.bg.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(b));
    gm.cg.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(c));
    gm.outGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(output));
    constexpr bool alignedLoads = (compactColumns && useAlignedLoads) || alignedContiguous;
    RunStreamTiles<compactColumns, realBeta, alignedLoads, tileSize, queueDepth, alignedContiguous>(
        inputQueue, outputQueue, gm, result, index, t, layout, coreIdx, coreNum);
}

__aicore__ inline bool TryStreamUnitCombine(
    GM_ADDR re, GM_ADDR im, GM_ADDR third, GM_ADDR c, const Cgemm3mCombineTilingData& t, uint32_t coreIdx,
    uint32_t coreNum, bool aligned, bool compactColumns)
{
    if (compactColumns) {
        CombineStreamTiles<true>(re, im, third, c, t, coreIdx, coreNum);
        return true;
    }
    const bool alignedNarrow = aligned && t.n >= 2048U && t.m >= 32U && t.m <= 128U;
    const bool longOutput =
        (t.m > THREE_PRODUCT_CHUNK && t.n > 128U) || alignedNarrow || (t.m >= 512U && t.n >= 256U && t.ldRe != t.m);
    if (longOutput) {
        CombineStreamTiles<false>(re, im, third, c, t, coreIdx, coreNum);
    }
    return longOutput;
}

__aicore__ inline bool TryStreamCombine(
    GM_ADDR re, GM_ADDR im, GM_ADDR third, GM_ADDR c, const Cgemm3mCombineTilingData& t, uint32_t coreIdx,
    uint32_t coreNum)
{
    const bool aligned = t.ldRe == t.m && t.ldc == t.m;
    const bool compactColumns = t.ldc == t.m && t.ldRe != t.m && t.ldRe <= STREAM_TILE / 2U && t.n >= 256U;
    const bool realBeta = t.alphaIm == 0.0F && t.betaIm == 0.0F && t.betaRe != 0.0F;
    if (realBeta && compactColumns) {
        CombineStreamTiles<true, true>(re, im, third, c, t, coreIdx, coreNum);
        return true;
    }
    if (realBeta && t.m >= 2048U && t.n <= 128U && aligned) {
        CombineStreamTiles<false, true>(re, im, third, c, t, coreIdx, coreNum);
        return true;
    }
    const bool unitScalars = t.alphaRe == 1.0F && t.alphaIm == 0.0F && t.betaRe == 0.0F && t.betaIm == 0.0F;
    return unitScalars && TryStreamUnitCombine(re, im, third, c, t, coreIdx, coreNum, aligned, compactColumns);
}

__aicore__ inline void CombineWideColumns(
    CgemmCombineCtx& ctx, const Cgemm3mCombineTilingData& tiling, uint32_t coreIdx, uint32_t coreNum)
{
    // The packed column fits one aligned load. Write only logical C rows.
    for (uint32_t col = coreIdx; col < tiling.n; col += coreNum) {
        const uint64_t source = static_cast<uint64_t>(col) * tiling.ldRe;
        DataCopy(ctx.re, ctx.reGm[source], tiling.ldRe);
        DataCopy(ctx.im, ctx.imGm[source], tiling.ldRe);
        DataCopy(ctx.tmpA, ctx.thirdGm[source], tiling.ldRe);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        ScaleProducts(ctx, tiling, tiling.m);
        WriteCombineResult(ctx, tiling, static_cast<uint64_t>(col) * tiling.ldc * 2U, tiling.m);
    }
    PipeBarrier<PIPE_ALL>();
}

__aicore__ inline void CombineContiguous(
    CgemmCombineCtx& ctx, const Cgemm3mCombineTilingData& tiling, uint32_t coreIdx, uint32_t coreNum, uint32_t chunk)
{
    if (tiling.m == 0U) {
        return;
    }
    const uint64_t total = static_cast<uint64_t>(tiling.m) * tiling.n;
    const uint64_t step = static_cast<uint64_t>(coreNum) * chunk;
    for (uint64_t index = static_cast<uint64_t>(coreIdx) * chunk; index < total; index += step) {
        const uint32_t col = static_cast<uint32_t>(index / tiling.m);
        const uint32_t row = static_cast<uint32_t>(index % tiling.m);
        const uint32_t len = static_cast<uint32_t>(min(total - index, static_cast<uint64_t>(chunk)));
        CombineOneChunk(ctx, tiling, col, row, len);
    }
    PipeBarrier<PIPE_ALL>();
}

__aicore__ inline bool UseShortColumnBatches(const Cgemm3mCombineTilingData& tiling)
{
    return tiling.ldc == tiling.m && tiling.ldRe != tiling.m && tiling.ldRe <= THREE_PRODUCT_CHUNK / 4U &&
           tiling.n >= 256U;
}

__aicore__ inline bool UseWideColumnCombine(const Cgemm3mCombineTilingData& tiling, uint32_t chunk)
{
    return tiling.n <= 128U && tiling.ldRe <= chunk && tiling.alphaRe == 1.0F && tiling.alphaIm == 0.0F;
}

__aicore__ inline void CombineMatrix(
    GM_ADDR re, GM_ADDR im, GM_ADDR third, GM_ADDR c, const Cgemm3mCombineTilingData& tiling)
{
    const uint32_t coreNum = static_cast<uint32_t>(GetBlockNum());
    if (coreNum == 0U) {
        return;
    }
    const uint32_t coreIdx = static_cast<uint32_t>(GetBlockIdx());
    if (third != nullptr && TryStreamCombine(re, im, third, c, tiling, coreIdx, coreNum)) {
        return;
    }

    TPipe pipe;
    CgemmCombineBuffers bufs;
    CgemmCombineCtx ctx;
    const bool betaZero = tiling.betaRe == 0.0F && tiling.betaIm == 0.0F;
    const bool useWide = betaZero && tiling.m > THREE_PRODUCT_CHUNK;
    const uint32_t threeProductChunk = useWide ? THREE_PRODUCT_WIDE_CHUNK : THREE_PRODUCT_CHUNK;
    const uint32_t chunk = third == nullptr ? COMBINE_CHUNK : (tiling.reductionParts > 1U ? 256U : threeProductChunk);
    InitCombineCtx(pipe, bufs, ctx, re, im, third, c, tiling, chunk);
    if (third != nullptr && useWide && UseWideColumnCombine(tiling, chunk)) {
        CombineWideColumns(ctx, tiling, coreIdx, coreNum);
        return;
    }
    if (third != nullptr && betaZero && UseShortColumnBatches(tiling)) {
        CombineShortColumns(ctx, tiling, coreIdx, coreNum, chunk);
        PipeBarrier<PIPE_ALL>();
        return;
    }
    if (third != nullptr && tiling.ldc == tiling.m && tiling.ldRe == tiling.m) {
        CombineContiguous(ctx, tiling, coreIdx, coreNum, chunk);
        return;
    }

    // Every column carries the same amount of work here (no triangle), so a plain
    // round robin balances the cores exactly.
    for (uint32_t col = coreIdx; col < tiling.n; col += coreNum) {
        for (uint32_t off = 0U; off < tiling.m; off += chunk) {
            const uint32_t len = min(chunk, tiling.m - off);
            CombineOneChunk(ctx, tiling, col, off, len);
        }
    }
    PipeBarrier<PIPE_ALL>();
}

} // namespace

extern "C" __global__ __aicore__ void cgemm3m_combine_kernel(
    GM_ADDR p0, GM_ADDR p1, GM_ADDR p2, GM_ADDR c, Cgemm3mCombineTilingData tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    CombineMatrix(p0, p1, p2, c, tiling);
}

namespace {
__aicore__ inline void InterleaveTallProducts(
    LocalTensor<float> p0, LocalTensor<float> p1, LocalTensor<float> p2, LocalTensor<float> result,
    LocalTensor<float> stage, LocalTensor<int32_t> index, uint32_t rows)
{
    ReconstructProducts(result, result[THREE_PRODUCT_WIDE_CHUNK], p0, p1, p2, rows);
    Gather(stage, result, index.ReinterpretCast<uint32_t>(), 0U, rows * 2U);
}

__aicore__ inline void CombineTallColumns(
    GM_ADDR a, GM_ADDR b, GM_ADDR c, GM_ADDR output, const Cgemm3mCombineTilingData& t)
{
    constexpr uint32_t chunk = THREE_PRODUCT_WIDE_CHUNK;
    TPipe pipe;
    TBuf<TPosition::VECCALC> planesBuffer;
    TBuf<TPosition::VECCALC> resultBuffer;
    TBuf<TPosition::VECCALC> indexBuffer;
    TBuf<TPosition::VECCALC> stageBuffer;
    pipe.InitBuffer(planesBuffer, 3U * chunk * sizeof(float));
    pipe.InitBuffer(resultBuffer, 2U * chunk * sizeof(float));
    pipe.InitBuffer(indexBuffer, 2U * chunk * sizeof(int32_t));
    pipe.InitBuffer(stageBuffer, 2U * chunk * sizeof(float));
    const auto p0 = planesBuffer.Get<float>();
    const auto p1 = p0[chunk];
    const auto p2 = p0[2U * chunk];
    const auto result = resultBuffer.Get<float>();
    const auto stage = stageBuffer.Get<float>();
    const auto index = indexBuffer.Get<int32_t>();
    cblas3::BuildInterleaveIndex(
        index, result.ReinterpretCast<int32_t>(), stage.ReinterpretCast<int32_t>(), chunk, chunk);
    GlobalTensor<float> ag;
    GlobalTensor<float> bg;
    GlobalTensor<float> cg;
    GlobalTensor<float> dst;
    ag.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(a));
    bg.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(b));
    cg.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(c));
    dst.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(output));
    const uint32_t m = t.m;
    const DataCopyExtParams store{1U, m * 2U * static_cast<uint32_t>(sizeof(float)), 0U, 0U, 0U};
    for (uint32_t col = GetBlockIdx(); col < t.n; col += GetBlockNum()) {
        const uint64_t offset = static_cast<uint64_t>(col) * t.ldRe;
        DataCopy(p0, ag[offset], t.ldRe);
        DataCopy(p1, bg[offset], t.ldRe);
        DataCopy(p2, cg[offset], t.ldRe);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        InterleaveTallProducts(p0, p1, p2, result, stage, index, m);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopyPad(dst[static_cast<uint64_t>(col) * t.ldc * 2U], stage, store);
        if (col + GetBlockNum() < t.n) {
            cblas3::SyncAfterChunkStore();
        }
    }
    PipeBarrier<PIPE_ALL>();
}
} // namespace

extern "C" __global__ __aicore__ void cgemm3m_skinny_wide_combine_kernel(
    GM_ADDR p0, GM_ADDR p1, GM_ADDR p2, GM_ADDR c, Cgemm3mCombineTilingData t)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    CombineStreamTiles<true, false, false>(p0, p1, p2, c, t, GetBlockIdx(), GetBlockNum());
}

extern "C" __global__ __aicore__ void cgemm3m_skinny_tall_combine_kernel(
    GM_ADDR p0, GM_ADDR p1, GM_ADDR p2, GM_ADDR c, Cgemm3mCombineTilingData t)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    CombineTallColumns(p0, p1, p2, c, t);
}

extern "C" __global__ __aicore__ void cgemm3m_aligned_combine_kernel(
    GM_ADDR p0, GM_ADDR p1, GM_ADDR p2, GM_ADDR out, Cgemm3mCombineTilingData t)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    constexpr uint32_t alignedTile = 2560U;
    CombineStreamTiles<false, false, true, alignedTile, 2U, true>(p0, p1, p2, out, t, GetBlockIdx(), GetBlockNum());
}

extern "C" __global__ __aicore__ void cgemm3m_single_wave_combine_kernel(
    GM_ADDR p0, GM_ADDR p1, GM_ADDR p2, GM_ADDR out, Cgemm3mCombineTilingData t)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    constexpr uint32_t singleWaveTile = 3072U;
    CombineStreamTiles<true, true, true, singleWaveTile, 1U>(p0, p1, p2, out, t, GetBlockIdx(), GetBlockNum());
}

namespace {
constexpr uint32_t REDUCTION_TILE = 256U;

__aicore__ inline void ReduceProductTile(
    const Cgemm3mCombineTilingData& t, const GlobalTensor<float>& a, const GlobalTensor<float>& b,
    const GlobalTensor<float>& c, LocalTensor<float> real, LocalTensor<float> imag, LocalTensor<float> sum,
    LocalTensor<float> result, LocalTensor<float> stage, LocalTensor<int32_t> index, uint64_t offset, uint32_t len)
{
    const DataCopyPadExtParams<float> pad{false, 0U, 0U, 0.0F};
    const DataCopyExtParams copy{
        static_cast<uint16_t>(t.reductionParts), len * static_cast<uint32_t>(sizeof(float)),
        (t.reductionStride - len) * static_cast<uint32_t>(sizeof(float)), 0U, 0U};
    DataCopyPad(real, a[offset], copy, pad);
    DataCopyPad(imag, b[offset], copy, pad);
    DataCopyPad(sum, c[offset], copy, pad);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    for (uint32_t part = 1; part < t.reductionParts; ++part) {
        const uint32_t local = part * len;
        Add(real, real, real[local], len);
        Add(imag, imag, imag[local], len);
        Add(sum, sum, sum[local], len);
        PipeBarrier<PIPE_V>();
    }
    ReconstructProducts(result, result[REDUCTION_TILE], real, imag, sum, len);
    Gather(stage, result, index.ReinterpretCast<uint32_t>(), 0U, len * 2U);
}

__aicore__ inline void StoreReducedColumns(
    const Cgemm3mCombineTilingData& t, const GlobalTensor<float>& dst, LocalTensor<float> stage, uint32_t col,
    uint32_t cols)
{
    constexpr uint32_t complexBytes = 2U * sizeof(float);
    const uint32_t rowBytes = t.m * complexBytes;
    const uint32_t srcGap = t.ldRe * complexBytes / 32U - (rowBytes + 31U) / 32U;
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    const DataCopyExtParams store{static_cast<uint16_t>(cols), rowBytes, srcGap, 0U, 0U};
    DataCopyPad(dst[static_cast<uint64_t>(col) * t.ldc * 2U], stage, store);
    cblas3::SyncAfterChunkStore();
}

} // namespace

extern "C" __global__ __aicore__ void cgemm3m_reduce_combine_kernel(
    GM_ADDR p0, GM_ADDR p1, GM_ADDR p2, GM_ADDR out, Cgemm3mCombineTilingData t)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    constexpr uint32_t colsPerTile = 2U;
    constexpr uint32_t chunk = REDUCTION_TILE;
    const uint32_t span = t.reductionParts * chunk;
    const uint32_t stride = GetBlockNum() * colsPerTile;
    const uint32_t first = GetBlockIdx() * colsPerTile;
    if (first >= t.n) {
        return;
    }

    TPipe pipe;
    TBuf<TPosition::VECCALC> planesBuffer;
    TBuf<TPosition::VECCALC> resultBuffer;
    TBuf<TPosition::VECCALC> stageBuffer;
    TBuf<TPosition::VECCALC> indexBuffer;
    TBuf<TPosition::VECCALC> temp0;
    TBuf<TPosition::VECCALC> temp1;
    pipe.InitBuffer(planesBuffer, 3U * span * sizeof(float));
    pipe.InitBuffer(resultBuffer, 2U * chunk * sizeof(float));
    pipe.InitBuffer(stageBuffer, 2U * chunk * sizeof(float));
    pipe.InitBuffer(indexBuffer, 2U * chunk * sizeof(int32_t));
    pipe.InitBuffer(temp0, 2U * chunk * sizeof(int32_t));
    pipe.InitBuffer(temp1, 2U * chunk * sizeof(int32_t));
    const auto planes = planesBuffer.Get<float>();
    const auto result = resultBuffer.Get<float>();
    const auto stage = stageBuffer.Get<float>();
    const auto index = indexBuffer.Get<int32_t>();
    cblas3::BuildInterleaveIndex(index, temp0.Get<int32_t>(), temp1.Get<int32_t>(), chunk, chunk);

    GlobalTensor<float> a;
    GlobalTensor<float> b;
    GlobalTensor<float> c;
    GlobalTensor<float> dst;
    a.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(p0));
    b.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(p1));
    c.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(p2));
    dst.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(out));
    for (uint32_t col = first; col < t.n; col += stride) {
        const uint32_t cols = min(colsPerTile, t.n - col);
        const uint32_t len = cols * t.ldRe;
        const uint64_t offset = static_cast<uint64_t>(col) * t.ldRe;
        ReduceProductTile(t, a, b, c, planes, planes[span], planes[2U * span], result, stage, index, offset, len);
        StoreReducedColumns(t, dst, stage, col, cols);
    }
}

// ===========================================================================
//  Split-K accumulation
// ===========================================================================
constexpr uint32_t ACCUM_CHUNK_FLOATS = 4096U;

// dst[0, count) += src[0, count), elementwise over the packed real product
// plane. Each block owns a strided set of contiguous chunks so the DMA and
// vector work stays balanced for both short and long reduction tails.
__aicore__ inline void AccumulatePlane(GM_ADDR dst, GM_ADDR src, const Cgemm3mAccumTilingData& t)
{
    const uint32_t cores = static_cast<uint32_t>(GetBlockNum());
    if (cores == 0U || t.count == 0U) {
        return;
    }
    GlobalTensor<float> dstGm;
    GlobalTensor<float> srcGm;
    dstGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(dst));
    srcGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(src));
    TPipe pipe;
    TBuf<TPosition::VECCALC> dstBuffer;
    TBuf<TPosition::VECCALC> srcBuffer;
    pipe.InitBuffer(dstBuffer, ACCUM_CHUNK_FLOATS * sizeof(float));
    pipe.InitBuffer(srcBuffer, ACCUM_CHUNK_FLOATS * sizeof(float));
    const auto acc = dstBuffer.Get<float>();
    const auto addend = srcBuffer.Get<float>();
    const uint64_t chunks = (t.count + ACCUM_CHUNK_FLOATS - 1U) / ACCUM_CHUNK_FLOATS;
    for (uint64_t chunk = GetBlockIdx(); chunk < chunks; chunk += cores) {
        const uint64_t base = chunk * ACCUM_CHUNK_FLOATS;
        const uint64_t remaining = t.count - base;
        const uint32_t len = static_cast<uint32_t>(remaining < ACCUM_CHUNK_FLOATS ? remaining : ACCUM_CHUNK_FLOATS);
        const DataCopyExtParams copy{1U, len * static_cast<uint32_t>(sizeof(float)), 0U, 0U, 0U};
        const DataCopyPadExtParams<float> pad{false, 0U, 0U, 0.0F};
        DataCopyPad(acc, dstGm[base], copy, pad);
        DataCopyPad(addend, srcGm[base], copy, pad);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        Add(acc, acc, addend, len);
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopyPad(dstGm[base], acc, copy);
        cblas3::SyncAfterChunkStore();
    }
}

extern "C" __global__ __aicore__ void cgemm3m_accum_kernel(GM_ADDR dst, GM_ADDR src, Cgemm3mAccumTilingData tiling)
{
    AccumulatePlane(dst, src, tiling);
}

// ===========================================================================
//  Launchers
// ===========================================================================
void cgemm3m_split_kernel_do(
    uint32_t blockDim, void* stream, GM_ADDR a, GM_ADDR ar, GM_ADDR ai, GM_ADDR aSum, GM_ADDR b, GM_ADDR br, GM_ADDR bi,
    GM_ADDR bSum, CBlas3SplitTilingData splitA, CBlas3SplitTilingData splitB, uint32_t paddedColumnsA,
    uint32_t paddedColumnsB)
{
    cgemm3m_split_kernel<<<blockDim, nullptr, stream>>>(
        a, ar, ai, aSum, b, br, bi, bSum, splitA, splitB, paddedColumnsA, paddedColumnsB);
}

void cgemm3m_padded_split_kernel_do(
    uint32_t blockDim, void* stream, GM_ADDR a, GM_ADDR ar, GM_ADDR ai, GM_ADDR aSum, GM_ADDR b, GM_ADDR br, GM_ADDR bi,
    GM_ADDR bSum, CBlas3SplitTilingData splitA, CBlas3SplitTilingData splitB, uint32_t paddedColumnsA,
    uint32_t paddedColumnsB, bool padRowsA, bool padRowsB)
{
    cgemm3m_padded_split_kernel<<<blockDim, nullptr, stream>>>(
        a, ar, ai, aSum, b, br, bi, bSum, splitA, splitB, paddedColumnsA, paddedColumnsB, padRowsA, padRowsB);
}

void cgemm3m_skinny_combine_do(
    uint32_t blockDim, void* stream, GM_ADDR p0, GM_ADDR p1, GM_ADDR p2, GM_ADDR c, Cgemm3mCombineTilingData tiling,
    bool wide)
{
    if (wide) {
        cgemm3m_skinny_wide_combine_kernel<<<blockDim, nullptr, stream>>>(p0, p1, p2, c, tiling);
    } else {
        cgemm3m_skinny_tall_combine_kernel<<<blockDim, nullptr, stream>>>(p0, p1, p2, c, tiling);
    }
}

void cgemm3m_aligned_combine_do(
    uint32_t blockDim, void* stream, GM_ADDR p0, GM_ADDR p1, GM_ADDR p2, GM_ADDR c, Cgemm3mCombineTilingData tiling)
{
    cgemm3m_aligned_combine_kernel<<<blockDim, nullptr, stream>>>(p0, p1, p2, c, tiling);
}

void cgemm3m_single_wave_combine_do(
    uint32_t blockDim, void* stream, GM_ADDR p0, GM_ADDR p1, GM_ADDR p2, GM_ADDR c, Cgemm3mCombineTilingData tiling)
{
    cgemm3m_single_wave_combine_kernel<<<blockDim, nullptr, stream>>>(p0, p1, p2, c, tiling);
}

void cgemm3m_reduce_combine_do(
    uint32_t blockDim, void* stream, GM_ADDR p0, GM_ADDR p1, GM_ADDR p2, GM_ADDR c, Cgemm3mCombineTilingData tiling)
{
    cgemm3m_reduce_combine_kernel<<<blockDim, nullptr, stream>>>(p0, p1, p2, c, tiling);
}

void cgemm3m_combine_kernel_do(
    uint32_t blockDim, void* stream, GM_ADDR p0, GM_ADDR p1, GM_ADDR p2, GM_ADDR c, Cgemm3mCombineTilingData tiling)
{
    cgemm3m_combine_kernel<<<blockDim, nullptr, stream>>>(p0, p1, p2, c, tiling);
}

void cgemm3m_accum_kernel_do(uint32_t blocks, void* stream, GM_ADDR dst, GM_ADDR src, Cgemm3mAccumTilingData tiling)
{
    cgemm3m_accum_kernel<<<blocks, nullptr, stream>>>(dst, src, tiling);
}
