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
#include "cgemm_kernel.h"
#include "cgemm_tiling_data.h"

using namespace AscendC;

namespace {
// Complex elements handled by one Phase 2 inner iteration. A whole multiple of a
// 256B fp32 repeat so the GatherMask repeat count is exact. The buffer set below
// totals roughly 60KB, well inside the 192KB AIV UB.
constexpr uint32_t COMBINE_CHUNK = 1024;
static_assert(COMBINE_CHUNK % cblas3::ELENUM_REPEAT_FP32 == 0, "COMBINE_CHUNK must be a whole number of fp32 repeats");

// Everything the combine chunk loop needs. TPipe is deliberately NOT a member:
// rule R3 requires it to stay a local of the kernel entry.
struct CgemmCombineCtx {
    GlobalTensor<float> products;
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
    bool applyAlpha;
    bool applyBeta;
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
};

__aicore__ inline void InitCombineCtx(
    TPipe& pipe, CgemmCombineBuffers& bufs, CgemmCombineCtx& ctx, GM_ADDR products, GM_ADDR c,
    const CgemmCombineTilingData& tiling)
{
    if (tiling.hasTemp != 0U) {
        ctx.products.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(products));
    }
    ctx.cGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(c));

    constexpr uint32_t chunk = COMBINE_CHUNK;
    constexpr uint32_t pairElems = chunk * cblas3::COMPLEX_ELENUM;

    pipe.InitBuffer(bufs.crci, pairElems * sizeof(float));
    pipe.InitBuffer(bufs.re, chunk * sizeof(float));
    pipe.InitBuffer(bufs.im, chunk * sizeof(float));
    pipe.InitBuffer(bufs.tmpA, chunk * sizeof(float));
    pipe.InitBuffer(bufs.tmpB, chunk * sizeof(float));
    pipe.InitBuffer(bufs.stage, pairElems * sizeof(float));
    pipe.InitBuffer(bufs.idx, pairElems * sizeof(int32_t));

    ctx.crci = bufs.crci.Get<float>();
    ctx.cr = ctx.crci;
    ctx.ci = ctx.crci[chunk];
    ctx.re = bufs.re.Get<float>();
    ctx.im = bufs.im.Get<float>();
    ctx.tmpA = bufs.tmpA.Get<float>();
    ctx.tmpB = bufs.tmpB.Get<float>();
    ctx.stage = bufs.stage.Get<float>();

    LocalTensor<int32_t> idx = bufs.idx.Get<int32_t>();
    constexpr uint32_t lanes = 2 * chunk;
    uint64_t odd[2] = {0xaaaaaaaaaaaaaaaaULL, 0};
    CreateVecIndex(idx, 0, lanes);
    PipeBarrier<PIPE_V>();
    ShiftRight(idx, idx, 1, lanes);
    PipeBarrier<PIPE_V>();
    Adds(idx, idx, static_cast<int32_t>(chunk), odd, lanes / 64, {1, 1, 8, 8});
    PipeBarrier<PIPE_V>();
    ShiftLeft(idx, idx, 2, lanes);
    PipeBarrier<PIPE_V>();
    ctx.idxU = idx.ReinterpretCast<uint32_t>();

    ctx.applyAlpha = (tiling.hasTemp != 0U);
    ctx.applyBeta = (tiling.betaRe != 0.0F || tiling.betaIm != 0.0F);
}

// accRe = ar*re - ai*im, accIm = ar*im + ai*re.
// A zero component of alpha is skipped rather than multiplied through. Either
// product plane can reach the fp32 range limit on its own, and multiplying such
// an Inf by an alpha component of 0 yields NaN, which would carry into a part
// that is otherwise exact. Skipping matches the BLAS convention that a zero
// scalar leaves its operand unreferenced.
__aicore__ inline void LoadProductPlanes(
    CgemmCombineCtx& ctx, const CgemmCombineTilingData& tiling, uint32_t col, uint32_t row, uint32_t len)
{
    DataCopyExtParams realParams{1U, len * static_cast<uint32_t>(sizeof(float)), 0U, 0U, 0U};
    DataCopyPadExtParams<float> padParams{false, 0U, 0U, 0.0F};
    const uint64_t planeSize = static_cast<uint64_t>(tiling.ldProduct) * tiling.productCols;
    const uint64_t offset = static_cast<uint64_t>(col) * tiling.ldProduct + row;
    DataCopyPad(ctx.re, ctx.products[offset], realParams, padParams);
    DataCopyPad(ctx.tmpA, ctx.products[planeSize + offset], realParams, padParams);
    DataCopyPad(ctx.im, ctx.products[2 * planeSize + offset], realParams, padParams);
    DataCopyPad(ctx.tmpB, ctx.products[3 * planeSize + offset], realParams, padParams);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    for (uint32_t part = 1; part < tiling.parts; ++part) {
        const uint64_t start = offset + 4 * part * planeSize;
        DataCopyPad(ctx.cr, ctx.products[start], realParams, padParams);
        DataCopyPad(ctx.ci, ctx.products[start + planeSize], realParams, padParams);
        DataCopyPad(ctx.stage, ctx.products[start + 2 * planeSize], realParams, padParams);
        DataCopyPad(ctx.stage[COMBINE_CHUNK], ctx.products[start + 3 * planeSize], realParams, padParams);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        Add(ctx.re, ctx.re, ctx.cr, len);
        Add(ctx.tmpA, ctx.tmpA, ctx.ci, len);
        Add(ctx.im, ctx.im, ctx.stage, len);
        Add(ctx.tmpB, ctx.tmpB, ctx.stage[COMBINE_CHUNK], len);
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
    }
}

__aicore__ inline void ApplyAlphaScale(
    CgemmCombineCtx& ctx, const CgemmCombineTilingData& tiling, uint32_t col, uint32_t row, uint32_t len)
{
    LoadProductPlanes(ctx, tiling, col, row, len);
    if (tiling.alphaRe == 1.0F && tiling.alphaIm == 0.0F) {
        Sub(ctx.cr, ctx.re, ctx.tmpA, len);
        Add(ctx.ci, ctx.im, ctx.tmpB, len);
        PipeBarrier<PIPE_V>();
        return;
    }
    Sub(ctx.re, ctx.re, ctx.tmpA, len);
    Add(ctx.im, ctx.im, ctx.tmpB, len);
    PipeBarrier<PIPE_V>();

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

// accRe += br*Cr_old - bi*Ci_old, accIm += br*Ci_old + bi*Cr_old. The two product
// planes are free to reuse here, the alpha term having already been folded into
// cr/ci. A zero component of beta is skipped for the same reason as in
// ApplyAlphaScale: the incoming C may itself carry a non-finite value, and
// 0 * Inf is NaN.
__aicore__ inline void ApplyBetaScale(
    CgemmCombineCtx& ctx, const CgemmCombineTilingData& tiling, uint64_t cOffset, uint32_t len)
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

// One contiguous run of `len` rows inside column `col`, starting at `row`.
__aicore__ inline void CombineOneChunk(
    CgemmCombineCtx& ctx, const CgemmCombineTilingData& tiling, uint32_t col, uint32_t row, uint32_t len)
{
    if (ctx.applyAlpha) {
        ApplyAlphaScale(ctx, tiling, col, row, len);
    } else {
        Duplicate(ctx.cr, 0.0F, len);
        Duplicate(ctx.ci, 0.0F, len);
        PipeBarrier<PIPE_V>();
    }

    const uint64_t cOffset = (static_cast<uint64_t>(col) * tiling.ldc + row) * cblas3::COMPLEX_ELENUM;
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
} // namespace

// ===========================================================================
//  Kernel entries
// ===========================================================================
namespace {
// When both strides are compact a chunk can cross physical columns.
// Otherwise each task stays inside one column and preserves its padding.
constexpr uint32_t SPLIT_TILE = 2048;
constexpr uint32_t SPLIT_LARGE = 4096;

template <uint32_t tile>
__aicore__ inline uint64_t SplitTasks(const CBlas3SplitTilingData& t)
{
    static_assert(tile > 0, "split tile must contain at least one element");
    if (!t.packedLd || !t.rows || !t.cols) {
        return 0;
    }
    if (t.rows == t.lda && t.rows == t.packedLd)
        return (static_cast<uint64_t>(t.rows) * t.cols + tile - 1) / tile;
    if (t.packedLd <= tile && t.lda - t.rows <= 0x1fffffffU) {
        const uint32_t group = tile / t.packedLd;
        return (t.cols + group - 1) / group;
    }
    return static_cast<uint64_t>((t.rows + tile - 1) / tile) * t.cols;
}

__aicore__ inline void SplitGroupedColumns(
    const CBlas3SplitTilingData& t, uint32_t tile, uint64_t task, uint64_t plane, GlobalTensor<float>& src,
    GlobalTensor<float>& dst, LocalTensor<float> stage, LocalTensor<float> re, LocalTensor<float> im)
{
    const uint32_t group = tile / t.packedLd;
    const uint32_t col = task * group;
    const uint16_t count = t.cols - col < group ? t.cols - col : group;
    const uint32_t padded = count * t.packedLd;
    const uint32_t gap = (t.packedLd - ((t.rows + 3U) / 4U * 4U)) / 4U;
    DataCopyExtParams read{count, t.rows * 8U, (t.lda - t.rows) * 8U, gap, 0};
    DataCopyPadExtParams<float> pad{false, 0, 0, 0};
    DataCopyPad(stage, src[2ULL * col * t.lda], read, pad);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    uint64_t ignored = 0;
    const uint16_t repeats = (2 * padded + 63) / 64;
    GatherMask(re, stage, 1, false, 0, {1, repeats, 8, 8}, ignored);
    GatherMask(im, stage, 2, false, 0, {1, repeats, 8, 8}, ignored);
    PipeBarrier<PIPE_V>();
    if (t.negateImag)
        Muls(im, im, -1.0F, padded);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    const uint64_t pos = static_cast<uint64_t>(col) * t.packedLd;
    DataCopy(dst[pos], re, padded);
    DataCopy(dst[plane + pos], im, padded);
    cblas3::SyncAfterChunkStore();
}

__aicore__ inline void SplitChunk(
    GlobalTensor<float>& src, GlobalTensor<float>& dst, LocalTensor<float> stage, LocalTensor<float> re,
    LocalTensor<float> im, uint64_t srcOffset, uint64_t dstOffset, uint64_t plane, uint32_t len, bool negateImag)
{
    cblas3::LoadChunkDeinterleaved(src, 2 * srcOffset, 0, len, stage, re, im);
    if (negateImag)
        Muls(im, im, -1.0F, len);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    DataCopyExtParams copy{1, len * static_cast<uint32_t>(sizeof(float)), 0, 0, 0};
    DataCopyPad(dst[dstOffset], re, copy);
    DataCopyPad(dst[plane + dstOffset], im, copy);
    cblas3::SyncAfterChunkStore();
}
} // namespace

extern "C" __global__ __aicore__ __vector__ void cgemm_split_kernel(
    GM_ADDR a, GM_ADDR b, GM_ADDR planesA, GM_ADDR planesB, CgemmSplitPair pair)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    TBuf<TPosition::VECCALC> storage;
    pipe.InitBuffer(storage, 4 * SPLIT_LARGE * sizeof(float));
    const uint32_t tile = (pair.a.rows > 2048 || pair.b.rows > 2048) ? SPLIT_LARGE : SPLIT_TILE;
    auto stage = storage.Get<float>();
    auto re = stage[2 * tile];
    auto im = stage[3 * tile];
    const uint64_t aTasks = tile == SPLIT_LARGE ? SplitTasks<SPLIT_LARGE>(pair.a) : SplitTasks<SPLIT_TILE>(pair.a);
    const uint64_t bTasks = tile == SPLIT_LARGE ? SplitTasks<SPLIT_LARGE>(pair.b) : SplitTasks<SPLIT_TILE>(pair.b);
    const uint64_t tasks = aTasks + bTasks;
    for (uint64_t i = GetBlockIdx(); i < tasks; i += GetBlockNum()) {
        const bool left = i < aTasks;
        const auto& t = left ? pair.a : pair.b;
        const uint64_t task = left ? i : i - aTasks;
        GlobalTensor<float> src;
        GlobalTensor<float> dst;
        src.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(left ? a : b));
        dst.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(left ? planesA : planesB));
        const uint64_t plane = static_cast<uint64_t>(t.packedLd) * (t.cols + (left ? 0 : pair.extraBCols));
        uint64_t srcOffset;
        uint64_t dstOffset;
        uint64_t remain;
        if (t.rows == t.lda && t.rows == t.packedLd) {
            srcOffset = task * tile;
            dstOffset = srcOffset;
            remain = static_cast<uint64_t>(t.rows) * t.cols - srcOffset;
        } else if (t.packedLd <= tile && t.lda - t.rows <= 0x1fffffffU) {
            SplitGroupedColumns(t, tile, task, plane, src, dst, stage, re, im);
            continue;
        } else {
            const uint32_t segments = (t.rows + tile - 1) / tile;
            const uint64_t col = task / segments;
            const uint32_t row = (task % segments) * tile;
            srcOffset = col * t.lda + row;
            dstOffset = col * t.packedLd + row;
            remain = t.rows - row;
        }
        const uint32_t len = remain < tile ? static_cast<uint32_t>(remain) : tile;
        SplitChunk(src, dst, stage, re, im, srcOffset, dstOffset, plane, len, t.negateImag);
    }
}

extern "C" __global__ __aicore__ __vector__ void cgemm_combine_kernel(
    GM_ADDR products, GM_ADDR c, CgemmCombineTilingData tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);

    const uint32_t coreNum = static_cast<uint32_t>(GetBlockNum());
    if (coreNum == 0U) {
        return;
    }
    const uint32_t coreIdx = static_cast<uint32_t>(GetBlockIdx());

    TPipe pipe;
    CgemmCombineBuffers bufs;
    CgemmCombineCtx ctx;
    InitCombineCtx(pipe, bufs, ctx, products, c, tiling);

    if (ctx.applyAlpha && !ctx.applyBeta && tiling.ldProduct != tiling.m && tiling.ldProduct <= COMBINE_CHUNK &&
        tiling.ldc - tiling.m <= 0x1fffffffU) {
        const uint32_t group = COMBINE_CHUNK / tiling.ldProduct;
        const uint32_t gap = (tiling.ldProduct - ((tiling.m + 3) / 4 * 4)) / 4;
        for (uint32_t col = coreIdx * group; col < tiling.n; col += coreNum * group) {
            const uint16_t count = tiling.n - col < group ? tiling.n - col : group;
            const uint32_t elements = count * tiling.ldProduct;
            ApplyAlphaScale(ctx, tiling, col, 0, elements);
            Gather(ctx.stage, ctx.crci, ctx.idxU, 0, 2 * elements);
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            DataCopyExtParams write{count, tiling.m * 8U, gap, (tiling.ldc - tiling.m) * 8U, 0};
            DataCopyPad(ctx.cGm[2ULL * col * tiling.ldc], ctx.stage, write);
            cblas3::SyncAfterChunkStore();
        }
    } else if (tiling.ldc == tiling.m && (!ctx.applyAlpha || tiling.ldProduct == tiling.m)) {
        const uint64_t total = static_cast<uint64_t>(tiling.m) * tiling.n;
        for (uint64_t off = static_cast<uint64_t>(coreIdx) * COMBINE_CHUNK; off < total;
             off += static_cast<uint64_t>(coreNum) * COMBINE_CHUNK) {
            const uint32_t len = total - off < COMBINE_CHUNK ? static_cast<uint32_t>(total - off) : COMBINE_CHUNK;
            CombineOneChunk(ctx, tiling, off / tiling.m, off % tiling.m, len);
        }
    } else {
        for (uint32_t col = coreIdx; col < tiling.n; col += coreNum) {
            for (uint32_t off = 0; off < tiling.m; off += COMBINE_CHUNK) {
                const uint32_t len = tiling.m - off < COMBINE_CHUNK ? tiling.m - off : COMBINE_CHUNK;
                CombineOneChunk(ctx, tiling, col, off, len);
            }
        }
    }
    PipeBarrier<PIPE_ALL>();
}

// ===========================================================================
//  Launchers
// ===========================================================================
void cgemm_split_kernel_do(
    uint32_t blocks, void* stream, GM_ADDR a, GM_ADDR b, GM_ADDR planesA, GM_ADDR planesB, CgemmSplitPair pair)
{
    cgemm_split_kernel<<<blocks, nullptr, stream>>>(a, b, planesA, planesB, pair);
}

void cgemm_combine_kernel_do(
    uint32_t blockDim, void* stream, GM_ADDR products, GM_ADDR c, CgemmCombineTilingData tiling)
{
    cgemm_combine_kernel<<<blockDim, nullptr, stream>>>(products, c, tiling);
}

namespace {
using namespace matmul;
using cblas3::MmPlain;
using cblas3::MmTrans;
constexpr auto kBothTransTiling = GetMatmulApiTiling<MmTrans, MmTrans, MmPlain, MmPlain>(cblas3::kConfig);
using MatmulBothTrans = MatmulImpl<MmTrans, MmTrans, MmPlain, MmPlain, kBothTransTiling>;
static_assert(CGEMM_MAX_CUBE_K <= cblas3::SINGLE_K, "K chunk exceeds static matmul tiling");

// C^T = op(B)^T * op(A)^T lets the Cube read the original column-major
// planes as row-major inputs. Distribute product planes as well as spatial
// tiles so even small outputs can use four Cube cores.
template <bool TransA, bool TransB, class MM>
__aicore__ inline void Products(GM_ADDR a, GM_ADDR b, GM_ADDR products, const CgemmProductTiling& t)
{
    const uint32_t edge = t.spatialTile;
    const uint32_t tilesM = (t.m + edge - 1U) / edge;
    const uint32_t tilesN = (t.n + edge - 1U) / edge;
    const uint64_t tiles = static_cast<uint64_t>(tilesM) * tilesN;
    SetHF32Mode(HF32Mode::DISABLE);
    TPipe pipe;
    MM mm;
    mm.SetSubBlockIdx(0);
    mm.Init(static_cast<const TCubeTiling*>(nullptr), &pipe);
    mm.DisableBias();
    mm.SetOrgShape(
        TransB ? t.ldB : t.n, TransA ? t.m : t.ldA, TransB ? t.kCount : t.ldB, TransA ? t.ldA : t.kCount, t.ldC);
    const uint32_t partDepth = (t.kCount + 16 * t.parts - 1) / (16 * t.parts) * 16;
    for (uint64_t task = GetBlockIdx(); task < tiles * CGEMM_PRODUCTS * t.parts; task += GetBlockNum()) {
        const uint32_t product = task % CGEMM_PRODUCTS;
        const uint32_t part = (task / CGEMM_PRODUCTS) % t.parts;
        const uint64_t tile = task / (CGEMM_PRODUCTS * t.parts);
        const uint32_t partOffset = part * partDepth;
        const uint32_t kBase = t.kBase + partOffset;
        const uint32_t kLen = t.kCount - partOffset < partDepth ? t.kCount - partOffset : partDepth;
        const uint32_t i = (tile % tilesM) * edge;
        const uint32_t j = (tile / tilesM) * edge;
        const uint32_t rows = (t.m - i < edge) ? t.m - i : edge;
        const uint32_t cols = (t.n - j < edge) ? t.n - j : edge;
        const uint64_t aPlane = (product == 1 || product == 3) ? t.planeA : 0;
        const uint64_t bPlane = (product == 1 || product == 2) ? t.planeB : 0;
        const uint64_t aOffset =
            TransA ? static_cast<uint64_t>(i) * t.ldA + kBase : static_cast<uint64_t>(kBase) * t.ldA + i;
        const uint64_t bOffset =
            TransB ? static_cast<uint64_t>(kBase) * t.ldB + j : static_cast<uint64_t>(j) * t.ldB + kBase;
        GlobalTensor<float> left, right, out;
        left.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(b) + bPlane + bOffset);
        right.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(a) + aPlane + aOffset);
        out.SetGlobalBuffer(
            reinterpret_cast<__gm__ float*>(products) + (part * CGEMM_PRODUCTS + product) * t.planeC +
            static_cast<uint64_t>(j) * t.ldC + i);
        mm.SetSingleShape(cols, rows, kLen);
        mm.SetTensorA(left, TransB);
        mm.SetTensorB(right, TransA);
        mm.IterateAll(out, static_cast<uint8_t>(t.kBase != 0));
    }
    mm.End();
}
} // namespace

extern "C" __global__ __aicore__ __cube__ void cgemm_products_nn(GM_ADDR a, GM_ADDR b, GM_ADDR p, CgemmProductTiling t)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    Products<false, false, cblas3::MatmulPlainBoth>(a, b, p, t);
}

extern "C" __global__ __aicore__ __cube__ void cgemm_products_nt(GM_ADDR a, GM_ADDR b, GM_ADDR p, CgemmProductTiling t)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    Products<false, true, cblas3::MatmulTransLeft>(a, b, p, t);
}

extern "C" __global__ __aicore__ __cube__ void cgemm_products_tn(GM_ADDR a, GM_ADDR b, GM_ADDR p, CgemmProductTiling t)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    Products<true, false, cblas3::MatmulTransRight>(a, b, p, t);
}

extern "C" __global__ __aicore__ __cube__ void cgemm_products_tt(GM_ADDR a, GM_ADDR b, GM_ADDR p, CgemmProductTiling t)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    Products<true, true, MatmulBothTrans>(a, b, p, t);
}

void cgemm_products_do(
    uint32_t blocks, void* stream, GM_ADDR a, GM_ADDR b, GM_ADDR products, bool transposeA, bool transposeB,
    CgemmProductTiling t)
{
    if (transposeA && transposeB) {
        cgemm_products_tt<<<blocks, nullptr, stream>>>(a, b, products, t);
    } else if (transposeA) {
        cgemm_products_tn<<<blocks, nullptr, stream>>>(a, b, products, t);
    } else if (transposeB) {
        cgemm_products_nt<<<blocks, nullptr, stream>>>(a, b, products, t);
    } else {
        cgemm_products_nn<<<blocks, nullptr, stream>>>(a, b, products, t);
    }
}

namespace {
// Signed binary mantissa and independent exponent. FP32 inputs have 24
// significand bits: their 48-bit product is exact in int64_t. Aligning the
// products in this wider range also avoids premature FP32 overflow.
union FloatBits {
    uint32_t bits;
    float value;
};

struct Wide {
    int64_t mantissa = 0;
    int exponent = 0;
    float special = 0.0F;

    __aicore__ inline static Wide Decode(float x)
    {
        Wide v;
        FloatBits word;
        word.value = x;
        const uint32_t field = (word.bits >> 23) & 255U;
        if (field == 255U) {
            v.special = x;
        } else {
            v.mantissa = (word.bits & 0x7fffffU) | (field ? 0x800000U : 0U);
            if (word.bits >> 31)
                v.mantissa = -v.mantissa;
            v.exponent = (field ? static_cast<int>(field) : 1) - 150;
        }
        return v;
    }

    __aicore__ inline void Add(int64_t term, int exp)
    {
        if (term == 0)
            return;
        const uint64_t absTerm = term < 0 ? -term : term;
        const int shift = __builtin_clzll(absTerm) - 3;
        // Keep the top bit at bit 60, with two carry bits for addition.
        term *= static_cast<int64_t>(1ULL << shift);
        exp -= shift;
        if (mantissa == 0) {
            mantissa = term;
            exponent = exp;
            return;
        }
        const int diff = exp - exponent;
        if (diff > 0) {
            mantissa = diff < 62 ? mantissa >> diff : 0;
            exponent = exp;
        } else if (diff < 0) {
            term = diff > -62 ? term >> (-diff) : 0;
        }
        mantissa += term;
        if (mantissa != 0) {
            const int normal = __builtin_clzll(static_cast<uint64_t>(mantissa < 0 ? -mantissa : mantissa)) - 3;
            if (normal < 0)
                mantissa >>= 1;
            else
                mantissa *= static_cast<int64_t>(1ULL << normal);
            exponent -= normal;
        }
    }

    __aicore__ inline float ToFloat() const
    {
        if (special != 0.0F)
            return special;
        if (mantissa == 0)
            return 0.0F;
        const uint64_t magnitude = mantissa < 0 ? -mantissa : mantissa;
        int power = 60 + exponent;
        const int drop = power < -126 ? -149 - exponent : 37;
        uint32_t sig = 0;
        if (drop < 63) {
            const uint64_t halfUlp = 1ULL << (drop - 1);
            sig = (magnitude + halfUlp - 1ULL + ((magnitude >> drop) & 1ULL)) >> drop;
        }
        if (sig == 0x1000000U) {
            sig >>= 1;
            ++power;
        }
        uint32_t field = power + 127;
        if (power < -126)
            field = sig >> 23;
        FloatBits word;
        word.bits =
            (mantissa < 0 ? 0x80000000U : 0U) | (power > 127 ? 0x7f800000U : ((field << 23) | (sig & 0x7fffffU)));
        return word.value;
    }

    __aicore__ inline void AddProduct(float x, float y)
    {
        const Wide a = Decode(x);
        const Wide b = Decode(y);
        if (a.special != 0.0F || b.special != 0.0F) {
            special += x * y;
        } else {
            Add(a.mantissa * b.mantissa, a.exponent + b.exponent);
        }
    }

    __aicore__ inline void AddScaled(const Wide& a, float scale)
    {
        if (a.special != 0.0F) {
            special += a.special * scale;
            return;
        }
        const Wide b = Decode(scale);
        // Split before multiplying a 61-bit accumulator by a 24-bit scalar.
        const int64_t hi = a.mantissa >> 30;
        const int64_t lo = a.mantissa - hi * (1LL << 30);
        Add(hi * b.mantissa, a.exponent + b.exponent + 30);
        Add(lo * b.mantissa, a.exponent + b.exponent);
    }
};

__aicore__ inline void DirectElement(
    __gm__ const float* a, __gm__ const float* b, GlobalTensor<float>& c, const CgemmDirectTiling& t, uint32_t i,
    uint32_t j, float& real, float& imag)
{
    Wide re, im;
    for (uint32_t l = 0; l < t.k; ++l) {
        const uint64_t ia =
            2 * (t.transA ? static_cast<uint64_t>(i) * t.lda + l : static_cast<uint64_t>(l) * t.lda + i);
        const uint64_t ib =
            2 * (t.transB ? static_cast<uint64_t>(l) * t.ldb + j : static_cast<uint64_t>(j) * t.ldb + l);
        const float ar = a[ia], ai = t.conjA ? -a[ia + 1] : a[ia + 1];
        const float br = b[ib], bi = t.conjB ? -b[ib + 1] : b[ib + 1];
        re.AddProduct(ar, br);
        re.AddProduct(-ai, bi);
        im.AddProduct(ai, br);
        im.AddProduct(ar, bi);
    }
    Wide cr, ci;
    if (t.ar != 0) {
        cr.AddScaled(re, t.ar);
        ci.AddScaled(im, t.ar);
    }
    if (t.ai != 0) {
        cr.AddScaled(im, -t.ai);
        ci.AddScaled(re, t.ai);
    }
    if (t.br != 0 || t.bi != 0) {
        const uint64_t pos = 2 * (static_cast<uint64_t>(j) * t.ldc + i);
        const float oldRe = c.GetValue(pos), oldIm = c.GetValue(pos + 1);
        if (t.br != 0) {
            cr.AddProduct(t.br, oldRe);
            ci.AddProduct(t.br, oldIm);
        }
        if (t.bi != 0) {
            cr.AddProduct(-t.bi, oldIm);
            ci.AddProduct(t.bi, oldRe);
        }
    }
    real = cr.ToFloat();
    imag = ci.ToFloat();
}
// Neumaier summation retains the low term when large opposite-signed
// partial sums cancel. The main sum and compensation stay separate until
// the component is returned.
__aicore__ inline void AddCompensated(float term, float& sum, float& correction)
{
    const float next = sum + term;
    correction += __builtin_fabsf(sum) >= __builtin_fabsf(term) ? (sum - next) + term : (term - next) + sum;
    sum = next;
}

__aicore__ inline bool FastElement(
    LocalTensor<float> a, LocalTensor<float> b, GlobalTensor<float>& c, const CgemmDirectTiling& t, uint32_t i,
    uint32_t j, float& real, float& imag)
{
    float rr = 0;
    float ii = 0;
    float er = 0;
    float ei = 0;
    float magnitude = 0;
    for (uint32_t l = 0; l < t.k; ++l) {
        const uint32_t ai = 2 * (t.transA ? i * t.lda + l : l * t.lda + i);
        const uint32_t bi = 2 * (t.transB ? l * t.ldb + j : j * t.ldb + l);
        const float ar = a.GetValue(ai);
        const float br = b.GetValue(bi);
        const float av = t.conjA ? -a.GetValue(ai + 1) : a.GetValue(ai + 1);
        const float bv = t.conjB ? -b.GetValue(bi + 1) : b.GetValue(bi + 1);
        magnitude += __builtin_fmaxf(__builtin_fabsf(ar), __builtin_fabsf(av)) *
                     __builtin_fmaxf(__builtin_fabsf(br), __builtin_fabsf(bv));
        AddCompensated(ar * br - av * bv, rr, er);
        AddCompensated(ar * bv + av * br, ii, ei);
    }
    rr += er;
    ii += ei;
    magnitude *= __builtin_fabsf(t.ar) + __builtin_fabsf(t.ai);
    real = t.ar * rr - t.ai * ii;
    imag = t.ar * ii + t.ai * rr;
    if (t.br != 0 || t.bi != 0) {
        const uint64_t ix = 2 * (static_cast<uint64_t>(j) * t.ldc + i);
        const float oldRe = c.GetValue(ix);
        const float oldIm = c.GetValue(ix + 1);
        magnitude += (__builtin_fabsf(t.br) + __builtin_fabsf(t.bi)) *
                     __builtin_fmaxf(__builtin_fabsf(oldRe), __builtin_fabsf(oldIm));
        real += t.br * oldRe - t.bi * oldIm;
        imag += t.br * oldIm + t.bi * oldRe;
    }
    // After compensated addition, rounding of the individual complex
    // products dominates. Replay badly conditioned outputs with the wider
    // product accumulator, which forms each FP32 product exactly.
    return __builtin_isfinite(real) && __builtin_isfinite(imag) &&
           magnitude * 0x1p-8F <= 1.0F + __builtin_fminf(__builtin_fabsf(real), __builtin_fabsf(imag));
}

constexpr uint32_t DIRECT_CACHE_CAPACITY = 8192;

__aicore__ inline bool CacheDirectInputs(
    GM_ADDR a, GM_ADDR b, const CgemmDirectTiling& t, LocalTensor<float> cachedA, LocalTensor<float>& cachedB)
{
    const uint64_t aCount = 2 * (static_cast<uint64_t>((t.transA ? t.m : t.k) - 1) * t.lda + (t.transA ? t.k : t.m));
    const uint64_t bCount = 2 * (static_cast<uint64_t>((t.transB ? t.k : t.n) - 1) * t.ldb + (t.transB ? t.n : t.k));
    const uint64_t bBase = (aCount + 7) / 8 * 8;
    const bool fast = t.ar >= -32 && t.ar <= 32 && t.ai >= -32 && t.ai <= 32 && bBase < DIRECT_CACHE_CAPACITY &&
                      bCount <= DIRECT_CACHE_CAPACITY - bBase;
    cachedB = cachedA[fast ? static_cast<uint32_t>(bBase) : 0];
    if (fast) {
        GlobalTensor<float> ag;
        GlobalTensor<float> bg;
        ag.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(a));
        bg.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(b));
        DataCopyPadExtParams<float> pad{false, 0, 0, 0};
        DataCopyPad(cachedA, ag, {1, static_cast<uint32_t>(aCount) * 4U, 0, 0, 0}, pad);
        DataCopyPad(cachedB, bg, {1, static_cast<uint32_t>(bCount) * 4U, 0, 0, 0}, pad);
        SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
    }
    return fast;
}
} // namespace

extern "C" __global__ __aicore__ __vector__ void cgemm_direct_kernel(
    GM_ADDR a, GM_ADDR b, GM_ADDR c, CgemmDirectTiling t)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    TBuf<TPosition::VECCALC> storage;
    constexpr uint32_t chunk = 64;
    pipe.InitBuffer(storage, chunk * 2 * sizeof(float));
    GlobalTensor<float> cg;
    cg.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(c));
    auto column = storage.Get<float>();
    TBuf<TPosition::VECCALC> cache;
    pipe.InitBuffer(cache, DIRECT_CACHE_CAPACITY * sizeof(float));
    auto cachedA = cache.Get<float>();
    LocalTensor<float> cachedB;
    const bool fast = CacheDirectInputs(a, b, t, cachedA, cachedB);
    const uint32_t blocks = GetBlockNum();
    const uint32_t groups = blocks > t.n ? blocks / t.n : 1;
    const uint32_t width = (t.m + groups - 1) / groups;
    for (uint32_t task = GetBlockIdx(); task < groups * t.n; task += blocks) {
        const uint32_t j = task / groups;
        const uint32_t group = task % groups;
        // Put interior boundaries on a physical 32-byte burst boundary.
        const uint32_t displacement = static_cast<uint64_t>(j) * t.ldc % 4;
        const uint32_t startRow = group ? ((group * width + displacement + 3) / 4) * 4 - displacement : 0;
        const uint32_t nextRow = (((group + 1) * width + displacement + 3) / 4) * 4 - displacement;
        const uint32_t endRow = group + 1 < groups && nextRow < t.m ? nextRow : t.m;
        for (uint32_t start = startRow; start < endRow; start += chunk) {
            const auto len = (endRow - start < chunk) ? endRow - start : chunk;
            for (uint32_t r = 0; r < len; ++r) {
                float re;
                float im;
                if (!fast || !FastElement(cachedA, cachedB, cg, t, start + r, j, re, im)) {
                    DirectElement(
                        reinterpret_cast<__gm__ const float*>(a), reinterpret_cast<__gm__ const float*>(b), cg, t,
                        start + r, j, re, im);
                }
                column.SetValue(2 * r, re);
                column.SetValue(2 * r + 1, im);
            }
            SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
            const uint64_t offset = 2 * (static_cast<uint64_t>(j) * t.ldc + start);
            DataCopyExtParams copy{1, len * 2U * static_cast<uint32_t>(sizeof(float)), 0, 0, 0};
            DataCopyPad(cg[offset], column, copy);
            SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
        }
    }
}

void cgemm_direct_do(uint32_t blocks, void* stream, GM_ADDR a, GM_ADDR b, GM_ADDR c, CgemmDirectTiling t)
{
    cgemm_direct_kernel<<<blocks, nullptr, stream>>>(a, b, c, t);
}

namespace {
constexpr uint32_t PANEL = 2048;
}

namespace {
// Pack or unpack logical complex columns. DataCopyPad inserts 32-byte UB
// alignment between columns while honoring both public GM leading dimensions.
template <uint32_t capacity>
__aicore__ inline void CopyComplexCols(
    GM_ADDR src, GM_ADDR dst, LocalTensor<float> scratch, uint32_t rows, uint32_t cols, uint32_t lds, uint32_t ldd)
{
    static_assert(capacity > 0, "column buffer must contain at least one element");
    if (!rows || !cols) {
        return;
    }
    GlobalTensor<float> source;
    GlobalTensor<float> target;
    source.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(src));
    target.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(dst));
    const uint32_t stride = (rows + 3) / 4 * 4;
    const uint32_t group = stride < capacity ? capacity / stride : 1;
    const uint32_t segments = (rows + capacity - 1) / capacity;
    const uint64_t tasks = static_cast<uint64_t>((cols + group - 1) / group) * segments;
    DataCopyPadExtParams<float> pad{false, 0, 0, 0};
    for (uint64_t task = GetBlockIdx(); task < tasks; task += GetBlockNum()) {
        const uint32_t row = (task % segments) * capacity;
        const uint32_t col = (task / segments) * group;
        const uint32_t len = rows - row < capacity ? rows - row : capacity;
        const uint16_t count = cols - col < group ? cols - col : group;
        DataCopyExtParams from{count, 8U * len, (lds - len) * 8U, 0, 0};
        DataCopyExtParams to{count, 8U * len, 0, (ldd - len) * 8U, 0};
        DataCopyPad(scratch, source[2ULL * (static_cast<uint64_t>(col) * lds + row)], from, pad);
        SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
        DataCopyPad(target[2ULL * (static_cast<uint64_t>(col) * ldd + row)], scratch, to);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    }
}

__aicore__ inline void BuildComponentSwapIndex(LocalTensor<int32_t> index, uint64_t* even, uint64_t* odd)
{
    constexpr uint32_t lanes = 2 * PANEL;
    CreateVecIndex(index, 0, lanes);
    PipeBarrier<PIPE_V>();
    Adds(index, index, 1, even, lanes / 64, {1, 1, 8, 8});
    Adds(index, index, -1, odd, lanes / 64, {1, 1, 8, 8});
    PipeBarrier<PIPE_V>();
    ShiftLeft(index, index, 2, lanes);
    PipeBarrier<PIPE_V>();
}

__aicore__ inline void ExpandPanels(
    GM_ADDR a, GM_ADDR packed, const CgemmDirectTiling& t, LocalTensor<float> primary, LocalTensor<float> rotated,
    LocalTensor<int32_t> index, uint64_t* even, uint64_t* odd)
{
    GlobalTensor<float> src;
    GlobalTensor<float> dst;
    src.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(a));
    dst.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(packed));
    const uint32_t rows = t.transA ? t.k : t.m;
    const uint32_t cols = t.transA ? t.m : t.k;
    const uint32_t rowStride = (rows + 3) / 4 * 4;
    const uint32_t capacity = rows < PANEL && rows == rowStride ? PANEL / rows : 1U;
    const uint32_t segments = (rows + PANEL - 1) / PANEL;
    const uint64_t tasks = static_cast<uint64_t>((cols + capacity - 1) / capacity) * segments;
    for (uint64_t task = GetBlockIdx(); task < tasks; task += GetBlockNum()) {
        const uint32_t row = (task % segments) * PANEL;
        const uint32_t col = (task / segments) * capacity;
        const uint32_t len = rows - row < PANEL ? rows - row : PANEL;
        const uint16_t count = cols - col < capacity ? cols - col : capacity;
        const uint32_t elems = 2 * len * count;
        const uint32_t repeats = (elems + 63U) / 64U;
        const uint64_t outOffset = 4ULL * col * rowStride + 2 * row;
        DataCopyPadExtParams<float> pad{false, 0, 0, 0};
        DataCopyExtParams read{count, 8 * len, (t.lda - len) * 8U, 0, 0};
        DataCopyPad(primary, src[2 * (static_cast<uint64_t>(col) * t.lda + row)], read, pad);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        if (t.transA && !t.conjA) {
            Muls(primary, primary, -1.0F, odd, static_cast<uint8_t>(repeats), {1, 1, 8, 8});
            PipeBarrier<PIPE_V>();
        }
        Gather(rotated, primary, index.ReinterpretCast<uint32_t>(), 0U, elems);
        PipeBarrier<PIPE_V>();
        Muls(rotated, rotated, -1.0F, even, static_cast<uint8_t>(repeats), {1, 1, 8, 8});
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopyExtParams write{count, 8 * len, 0, (2 * rowStride - len) * 8U, 0};
        DataCopyPad(dst[outOffset], primary, write);
        DataCopyPad(dst[outOffset + 2 * rowStride], rotated, write);
        cblas3::SyncAfterChunkStore();
    }
}
} // namespace

extern "C" __global__ __aicore__ __vector__ void cgemm_unpack(GM_ADDR packed, GM_ADDR c, CgemmDirectTiling t)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    TBuf<TPosition::VECCALC> buffer;
    constexpr uint32_t capacity = 4096;
    pipe.InitBuffer(buffer, 2 * capacity * sizeof(float));
    CopyComplexCols<capacity>(packed, c, buffer.Get<float>(), t.m, t.n, (t.m + 3) / 4 * 4, t.ldc);
}

extern "C" __global__ __aicore__ __vector__ void cgemm_expand_a(
    GM_ADDR a, GM_ADDR packed, GM_ADDR b, GM_ADDR packedB, CgemmDirectTiling t)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    TBuf<TPosition::VECCALC> storage;
    pipe.InitBuffer(storage, 6 * PANEL * sizeof(float));
    auto primary = storage.Get<float>();
    auto rotated = primary[2 * PANEL];
    auto index = primary[4 * PANEL].ReinterpretCast<int32_t>();
    uint64_t even[2] = {0x5555555555555555ULL, 0};
    uint64_t odd[2] = {0xaaaaaaaaaaaaaaaaULL, 0};
    BuildComponentSwapIndex(index, even, odd);
    ExpandPanels(a, packed, t, primary, rotated, index, even, odd);
    if (packedB != nullptr) {
        // The packing loop completed all outstanding vector and DMA work.
        CopyComplexCols<PANEL>(b, packedB, primary, t.k, t.n, t.ldb, (t.k + 3) / 4 * 4);
    }
}

namespace {
template <bool transA, class MM>
__aicore__ inline void Interleaved(GM_ADDR a, GM_ADDR b, GM_ADDR c, const CgemmDirectTiling& t)
{
    TPipe pipe;
    MM mm;
    SetHF32Mode(HF32Mode::DISABLE);
    mm.SetSubBlockIdx(0);
    mm.Init(static_cast<const TCubeTiling*>(nullptr), &pipe);
    mm.DisableBias();
    mm.SetOrgShape(t.n, 2 * t.m, 2 * t.ldb, 2 * t.k, 2 * t.ldc);
    const uint64_t area = static_cast<uint64_t>(t.m) * t.n;
    const uint32_t edge = area <= 4096 ? 32 : (area <= 32768 ? 64 : 128);
    const uint32_t mt = (2 * t.m + edge - 1) / edge;
    const uint32_t nt = (t.n + edge - 1) / edge;
    for (uint64_t task = GetBlockIdx(); task < static_cast<uint64_t>(mt) * nt; task += GetBlockNum()) {
        const uint32_t row = (task % mt) * edge, col = (task / mt) * edge;
        const uint32_t rows = 2 * t.m - row < edge ? 2 * t.m - row : edge;
        const uint32_t cols = t.n - col < edge ? t.n - col : edge;
        GlobalTensor<float> left, right, out;
        left.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(b) + 2ULL * col * t.ldb);
        right.SetGlobalBuffer(
            reinterpret_cast<__gm__ float*>(a) + (transA ? static_cast<uint64_t>(row) * 2 * t.k : row));
        out.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(c) + 2ULL * col * t.ldc + row);
        mm.SetSingleShape(cols, rows, 2 * t.k);
        mm.SetTensorA(left);
        mm.SetTensorB(right, transA);
        mm.IterateAll(out, static_cast<uint8_t>(t.br != 0));
    }
    mm.End();
}
} // namespace

extern "C" __global__ __aicore__ __cube__ void cgemm_interleaved_nn(
    GM_ADDR a, GM_ADDR b, GM_ADDR c, CgemmDirectTiling t)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    Interleaved<false, cblas3::MatmulPlainBoth>(a, b, c, t);
}
extern "C" __global__ __aicore__ __cube__ void cgemm_interleaved_tn(
    GM_ADDR a, GM_ADDR b, GM_ADDR c, CgemmDirectTiling t)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    Interleaved<true, cblas3::MatmulTransRight>(a, b, c, t);
}
void cgemm_expand_do(
    uint32_t blocks, void* stream, GM_ADDR a, GM_ADDR packed, GM_ADDR b, GM_ADDR packedB, CgemmDirectTiling t)
{
    cgemm_expand_a<<<blocks, nullptr, stream>>>(a, packed, b, packedB, t);
}

void cgemm_interleaved_do(uint32_t blocks, void* stream, GM_ADDR packed, GM_ADDR b, GM_ADDR c, CgemmDirectTiling t)
{
    if (t.transA)
        cgemm_interleaved_tn<<<blocks, nullptr, stream>>>(packed, b, c, t);
    else
        cgemm_interleaved_nn<<<blocks, nullptr, stream>>>(packed, b, c, t);
}

void cgemm_unpack_do(uint32_t blocks, void* stream, GM_ADDR packed, GM_ADDR c, CgemmDirectTiling t)
{
    cgemm_unpack<<<blocks, nullptr, stream>>>(packed, c, t);
}
