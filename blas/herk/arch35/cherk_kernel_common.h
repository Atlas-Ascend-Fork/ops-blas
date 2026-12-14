/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file cherk_kernel_common.h
 * \brief Shared Phase 0 (deinterleave) and Phase 2 (combine) AIV scaffolding
 *        for the cherk and cherkx arch35 kernels. Both ops drive the same
 *        64x64 tile pipeline, so the per-op copies are deduplicated here and
 *        the op-specific behavior is injected as template parameters while
 *        preserving each op's original instruction stream:
 *        - AllPipeBarrier: cherk instantiates true (full PIPE_ALL barriers
 *          after V-pipe compute stages); cherkx instantiates false (directed
 *          V->MTE3 handshakes, and the ApplyBeta deinterleave sync uses
 *          PIPE_V only).
 *        - ScaleBlock / ElementsPerBlock: per-op tiling constants (CHERK_* vs
 *          CHERKX_*), instantiated per op so an eventual change stays local.
 *        - alphaReal/alphaImag: cherk passes 0.0f for the imaginary part
 *          (real alpha), cherkx forwards the complex-alpha tiling scalars;
 *          ComputeCrCi branches on alphaImag == 0.
 */

#pragma once

#include "kernel_operator.h"
#include "cann_ops_blas_common.h"

#ifndef KERNEL_UTILS_LITE
#define KERNEL_UTILS_LITE
#endif
#include "common/helper/kernel_utils.h"
#include "tensor_api/tensor.h"

namespace cherk_arch35 {

using namespace AscendC;
namespace te = AscendC::Te;

template <typename T>
__aicore__ inline auto MakeUbTensor1D(const LocalTensor<T>& lt, uint32_t offset, uint32_t count)
{
    return te::MakeTensor(
        te::MakeMemPtr<te::Location::UB, T>(lt.GetPhyAddr() + static_cast<uint64_t>(offset) * sizeof(T)),
        te::MakeFrameLayout<te::NDLayoutPtn>(static_cast<uint64_t>(1), static_cast<uint64_t>(count)));
}

// ==========================================================================
//  Phase 0: Deinterleave complex matrix -> real, imag (AIV-only)
//  Reads column-major complex matrix from GM, splits into real/imag float
//  matrices in GM (tightly packed, row stride = rows).
//  Multi-core split by rows; inner 2D tiles of ScaleBlock x ScaleBlock.
//  cherk calls it once (A -> Ar, Ai); cherkx twice (A -> Ar, Ai and
//  B -> Br, Bi).
// ==========================================================================

struct DeintCtx {
    GlobalTensor<float> aGM, arGM, aiGM;
    TBuf<TPosition::VECIN> aInBuf, arOutBuf, aiOutBuf;
    uint32_t rows = 0;
    uint32_t cols = 0;
    uint32_t lda = 0;
    uint32_t rowStart = 0;
    uint32_t rowEnd = 0;
};

// GM->UB: load complex block via te::Copy (2D strided NDExtLayoutPtn)
__aicore__ inline void LoadComplexABlock(
    DeintCtx& ctx, uint32_t iBase, uint32_t jBase, uint32_t blockRows, uint32_t blockCols, uint32_t ubCplxStride)
{
    auto copyGM2UB = te::MakeCopy(te::CopyGM2UB{});
    auto aGm = te::MakeTensor(
        te::MakeMemPtr<te::Location::GM>(const_cast<__gm__ float*>(ctx.aGM.GetPhyAddr())),
        te::MakeFrameLayout<te::NDExtLayoutPtn>(static_cast<uint64_t>(ctx.cols), static_cast<uint64_t>(ctx.lda * 2)));
    auto aBlock = aGm.Slice(
        te::MakeCoord(static_cast<uint64_t>(jBase), static_cast<uint64_t>(iBase * 2)),
        te::MakeShape(static_cast<uint64_t>(blockCols), static_cast<uint64_t>(blockRows * 2)));
    LocalTensor<float> aInUb = ctx.aInBuf.Get<float>();
    auto aUb = te::MakeTensor(
        te::MakeMemPtr<te::Location::UB, float>(aInUb.GetPhyAddr()),
        te::MakeFrameLayout<te::NDExtLayoutPtn>(static_cast<uint64_t>(blockCols), static_cast<uint64_t>(ubCplxStride)));
    te::Copy(copyGM2UB, aUb, aBlock);
}

// UB->GM: store real and imag blocks via te::Copy (2D strided NDExtLayoutPtn)
__aicore__ inline void StoreRealBlocks(
    DeintCtx& ctx, uint32_t iBase, uint32_t jBase, uint32_t blockRows, uint32_t blockCols, uint32_t ubTempStride)
{
    auto copyUB2GM = te::MakeCopy(te::CopyUB2GM{});
    LocalTensor<float> arUb = ctx.arOutBuf.Get<float>();
    LocalTensor<float> aiUb = ctx.aiOutBuf.Get<float>();

    auto gmLayout =
        te::MakeFrameLayout<te::NDExtLayoutPtn>(static_cast<uint64_t>(ctx.cols), static_cast<uint64_t>(ctx.rows));
    auto ubLayout =
        te::MakeFrameLayout<te::NDExtLayoutPtn>(static_cast<uint64_t>(blockCols), static_cast<uint64_t>(ubTempStride));
    auto coord = te::MakeCoord(static_cast<uint64_t>(jBase), static_cast<uint64_t>(iBase));
    auto shape = te::MakeShape(static_cast<uint64_t>(blockCols), static_cast<uint64_t>(blockRows));

    auto arGm =
        te::MakeTensor(te::MakeMemPtr<te::Location::GM>(const_cast<__gm__ float*>(ctx.arGM.GetPhyAddr())), gmLayout);
    auto arUbT = te::MakeTensor(te::MakeMemPtr<te::Location::UB, float>(arUb.GetPhyAddr()), ubLayout);
    te::Copy(copyUB2GM, arGm.Slice(coord, shape), arUbT);

    auto aiGm =
        te::MakeTensor(te::MakeMemPtr<te::Location::GM>(const_cast<__gm__ float*>(ctx.aiGM.GetPhyAddr())), gmLayout);
    auto aiUbT = te::MakeTensor(te::MakeMemPtr<te::Location::UB, float>(aiUb.GetPhyAddr()), ubLayout);
    te::Copy(copyUB2GM, aiGm.Slice(coord, shape), aiUbT);
}

// Process one 2D tile: load -> deinterleave -> store
// [K1 load-side] aInBuf is shared by every tile of this core. The previous
// tile's V-stage deinterleave still reads aInBuf when this tile's MTE2 load is
// issued: MTE2 and V are independent pipes with no implicit ordering, so
// without this V-to-MTE2 handshake the load can overwrite aInBuf first and the
// previous tile then deinterleaves THIS tile's data (mirrors the cherk/cher2k
// arch35 K1 guard).
// AllPipeBarrier=false (cherkx) emits no trailing barrier after the
// deinterleave: the V->MTE3 handshake below fully covers the arUb/aiUb
// read-after-write dependency.
template <bool AllPipeBarrier, uint32_t ElementsPerBlock>
__aicore__ inline void ProcessDeinterleaveTile(
    DeintCtx& ctx, uint32_t iBase, uint32_t jBase, uint32_t blockRows, uint32_t blockCols)
{
    uint32_t ubTempStride = RoundUp<uint32_t>(blockRows, ElementsPerBlock);
    uint32_t ubCplxStride = 2 * ubTempStride;
    uint32_t cplxCnt = ubCplxStride * blockCols;

    SetFlag<HardEvent::V_MTE2>(0);
    WaitFlag<HardEvent::V_MTE2>(0);

    LoadComplexABlock(ctx, iBase, jBase, blockRows, blockCols, ubCplxStride);
    SetFlag<HardEvent::MTE2_V>(0);
    WaitFlag<HardEvent::MTE2_V>(0);

    LocalTensor<float> aInUb = ctx.aInBuf.Get<float>();
    LocalTensor<float> arUb = ctx.arOutBuf.Get<float>();
    LocalTensor<float> aiUb = ctx.aiOutBuf.Get<float>();
    DeInterleave(arUb, aiUb, aInUb, static_cast<int32_t>(cplxCnt));
    if (AllPipeBarrier) {
        PipeBarrier<PIPE_ALL>();
    }

    SetFlag<HardEvent::V_MTE3>(0);
    WaitFlag<HardEvent::V_MTE3>(0);
    StoreRealBlocks(ctx, iBase, jBase, blockRows, blockCols, ubTempStride);

    // [K1 store-side] WAR hazard on arOutBuf/aiOutBuf: StoreRealBlocks issues
    // MTE3 reads of the deinterleaved blocks, while the NEXT tile's
    // deinterleave (V pipe) writes the same buffers; V and MTE3 have no
    // implicit ordering. Without this MTE3-to-V handshake the next tile's
    // compute can retire first and clobber lanes the store burst has not read
    // yet, leaving whole row bands of Ar/Ai stale -- the downstream GEMMs then
    // spread them into error stripes of t1..t4 (mirrors the cherk/cher2k
    // arch35 K1 store-side guard).
    SetFlag<HardEvent::MTE3_V>(0);
    WaitFlag<HardEvent::MTE3_V>(0);
}

// Loop over 2D tiles within core's row range
template <bool AllPipeBarrier, uint32_t ScaleBlock, uint32_t ElementsPerBlock>
__aicore__ inline void ProcessDeinterleaveLoop(DeintCtx& ctx)
{
    for (uint32_t jBase = 0; jBase < ctx.cols; jBase += ScaleBlock) {
        uint32_t blockCols = Min<uint32_t>(ScaleBlock, ctx.cols - jBase);
        for (uint32_t iBase = ctx.rowStart; iBase < ctx.rowEnd; iBase += ScaleBlock) {
            uint32_t blockRows = Min<uint32_t>(ScaleBlock, ctx.rowEnd - iBase);
            ProcessDeinterleaveTile<AllPipeBarrier, ElementsPerBlock>(ctx, iBase, jBase, blockRows, blockCols);
        }
    }
}

// Deinterleave-kernel entry body shared by cherk/cherkx: GM/UB setup and
// per-core row range.
template <uint32_t ScaleBlock, typename Tiling>
__aicore__ inline void SetupDeintCtx(
    DeintCtx& ctx, const Tiling& tiling, TPipe& pipe, GM_ADDR a, GM_ADDR ar, GM_ADDR ai)
{
    ctx.aGM.SetGlobalBuffer((__gm__ float*)a);
    ctx.arGM.SetGlobalBuffer((__gm__ float*)ar);
    ctx.aiGM.SetGlobalBuffer((__gm__ float*)ai);
    ctx.rows = tiling.rows;
    ctx.cols = tiling.cols;
    ctx.lda = tiling.lda;
    ctx.rowStart = GetBlockIdx() * tiling.rowsPerCore;
    ctx.rowEnd = Min<uint32_t>(ctx.rowStart + tiling.rowsPerCore, tiling.rows);
    pipe.InitBuffer(ctx.aInBuf, ScaleBlock * ScaleBlock * 2 * sizeof(float));
    pipe.InitBuffer(ctx.arOutBuf, ScaleBlock * ScaleBlock * sizeof(float));
    pipe.InitBuffer(ctx.aiOutBuf, ScaleBlock * ScaleBlock * sizeof(float));
}

// ==========================================================================
//  Phase 2: Combine/Scale/Hermitian (AIV-only)
// ==========================================================================

__aicore__ inline uint32_t UploCount(bool uploUpper, uint32_t iBase, uint32_t absJ, uint32_t rows)
{
    if (uploUpper) {
        return (absJ >= iBase) ? Min(absJ - iBase + 1, rows) : 0;
    }
    return (absJ < iBase) ? rows : (rows - (absJ - iBase));
}

// GM->UB: load t1..t4 (real GEMM results) via Te::Copy (2D strided NDExtLayoutPtn)
template <uint32_t ElementsPerBlock, typename Ctx>
__aicore__ inline void LoadGemmResults(Ctx& ctx, uint32_t iBase, uint32_t jBase, uint32_t rows, uint32_t cols)
{
    uint32_t tempLdc = ctx.tiling.tempLdc;
    uint32_t ubStride = RoundUp<uint32_t>(rows, ElementsPerBlock);

    LocalTensor<float> t1Ub = ctx.t1Buf.template Get<float>();
    LocalTensor<float> t2Ub = ctx.t2Buf.template Get<float>();
    LocalTensor<float> t3Ub = ctx.t3Buf.template Get<float>();
    LocalTensor<float> t4Ub = ctx.t4Buf.template Get<float>();

    auto copyGM2UB = te::MakeCopy(te::CopyGM2UB{});
    auto gmLayout =
        te::MakeFrameLayout<te::NDExtLayoutPtn>(static_cast<uint64_t>(ctx.tiling.n), static_cast<uint64_t>(tempLdc));
    auto ubLayout =
        te::MakeFrameLayout<te::NDExtLayoutPtn>(static_cast<uint64_t>(cols), static_cast<uint64_t>(ubStride));
    auto coord = te::MakeCoord(static_cast<uint64_t>(jBase), static_cast<uint64_t>(iBase));
    auto shape = te::MakeShape(static_cast<uint64_t>(cols), static_cast<uint64_t>(rows));

    auto t1Gm =
        te::MakeTensor(te::MakeMemPtr<te::Location::GM>(const_cast<__gm__ float*>(ctx.t1GM.GetPhyAddr())), gmLayout);
    auto t2Gm =
        te::MakeTensor(te::MakeMemPtr<te::Location::GM>(const_cast<__gm__ float*>(ctx.t2GM.GetPhyAddr())), gmLayout);
    auto t3Gm =
        te::MakeTensor(te::MakeMemPtr<te::Location::GM>(const_cast<__gm__ float*>(ctx.t3GM.GetPhyAddr())), gmLayout);
    auto t4Gm =
        te::MakeTensor(te::MakeMemPtr<te::Location::GM>(const_cast<__gm__ float*>(ctx.t4GM.GetPhyAddr())), gmLayout);

    te::Copy(
        copyGM2UB, te::MakeTensor(te::MakeMemPtr<te::Location::UB, float>(t1Ub.GetPhyAddr()), ubLayout),
        t1Gm.Slice(coord, shape));
    te::Copy(
        copyGM2UB, te::MakeTensor(te::MakeMemPtr<te::Location::UB, float>(t2Ub.GetPhyAddr()), ubLayout),
        t2Gm.Slice(coord, shape));
    te::Copy(
        copyGM2UB, te::MakeTensor(te::MakeMemPtr<te::Location::UB, float>(t3Ub.GetPhyAddr()), ubLayout),
        t3Gm.Slice(coord, shape));
    te::Copy(
        copyGM2UB, te::MakeTensor(te::MakeMemPtr<te::Location::UB, float>(t4Ub.GetPhyAddr()), ubLayout),
        t4Gm.Slice(coord, shape));
}

// GM->UB: load C_old (interleaved complex) via Te::Copy (2D strided)
// ubCplxStride = 2 * ubTempStride ensures DeInterleave output matches t1Buf/t3Buf layout
template <uint32_t ElementsPerBlock, typename Ctx>
__aicore__ inline void LoadCOld(Ctx& ctx, uint32_t iBase, uint32_t jBase, uint32_t rows, uint32_t cols)
{
    uint32_t ldc = ctx.tiling.ldc;
    uint32_t ubTempStride = RoundUp<uint32_t>(rows, ElementsPerBlock);
    uint32_t ubCplxStride = 2 * ubTempStride;
    LocalTensor<float> cInUb = ctx.cInBuf.template Get<float>();

    auto copyGM2UB = te::MakeCopy(te::CopyGM2UB{});
    auto gmT = te::MakeTensor(
        te::MakeMemPtr<te::Location::GM>(const_cast<__gm__ float*>(ctx.cGM.GetPhyAddr())),
        te::MakeFrameLayout<te::NDExtLayoutPtn>(static_cast<uint64_t>(ctx.tiling.n), static_cast<uint64_t>(ldc * 2)));
    auto gmBlock = gmT.Slice(
        te::MakeCoord(static_cast<uint64_t>(jBase), static_cast<uint64_t>(iBase * 2)),
        te::MakeShape(static_cast<uint64_t>(cols), static_cast<uint64_t>(rows * 2)));
    auto ubT = te::MakeTensor(
        te::MakeMemPtr<te::Location::UB, float>(cInUb.GetPhyAddr()),
        te::MakeFrameLayout<te::NDExtLayoutPtn>(static_cast<uint64_t>(cols), static_cast<uint64_t>(ubCplxStride)));
    te::Copy(copyGM2UB, ubT, gmBlock);
}

// V: compute Cr/Ci from the 4 real GEMM results via Te::Transform.
//   P_r = t1+t2, P_i = t3-t4   (4M decomposition of op(A)*op(B)^H)
// Real alpha (alphaImag == 0.0f — uniform tiling-scalar branch, no divergence;
// cherk always lands here):
//   Cr = αr·P_r, Ci = αr·P_i — the legacy 4-instruction path, bit-identical to
//   the pre-complex-alpha behavior: no 0·P_i term is introduced, so NAN/INF
//   edge semantics of the real-alpha path are preserved exactly.
// True complex alpha (alphaImag != 0.0f, cherkx): full complex cross-scaling
//   Cr = αr·P_r − αi·P_i, Ci = αr·P_i + αi·P_r
// t2/t4 are fully consumed by the P_r/P_i synthesis above and are reused as
// scratch for the αi terms — zero extra UB allocation, same scratch-takeover
// pattern as the cher2k complex-alpha combine.
template <uint32_t ElementsPerBlock, typename Ctx>
__aicore__ inline void ComputeCrCi(Ctx& ctx, uint32_t rows, uint32_t cols, float alphaReal, float alphaImag)
{
    uint32_t ubTempStride = RoundUp<uint32_t>(rows, ElementsPerBlock);
    uint32_t cnt = ubTempStride * cols;

    LocalTensor<float> t1Ub = ctx.t1Buf.template Get<float>();
    LocalTensor<float> t2Ub = ctx.t2Buf.template Get<float>();
    LocalTensor<float> t3Ub = ctx.t3Buf.template Get<float>();
    LocalTensor<float> t4Ub = ctx.t4Buf.template Get<float>();

    auto t1T = MakeUbTensor1D(t1Ub, 0U, cnt);
    auto t2T = MakeUbTensor1D(t2Ub, 0U, cnt);
    auto t3T = MakeUbTensor1D(t3Ub, 0U, cnt);
    auto t4T = MakeUbTensor1D(t4Ub, 0U, cnt);

    Transform<te::Inst::Add>(t1T, t1T, t2T); // t1 = P_r = t1+t2
    Transform<te::Inst::Sub>(t3T, t3T, t4T); // t3 = P_i = t3-t4
    if (alphaImag == 0.0f) {
        // Real alpha: legacy instruction sequence (bit-identical results).
        Transform<te::Inst::MulScalar>(t1T, t1T, alphaReal);
        Transform<te::Inst::MulScalar>(t3T, t3T, alphaReal);
    } else {
        // Complex alpha cross-scaling; t2/t4 take over the scratch role.
        Transform<te::Inst::MulScalar>(t2T, t3T, alphaImag); // t2 = αi·P_i
        Transform<te::Inst::MulScalar>(t4T, t1T, alphaImag); // t4 = αi·P_r
        Transform<te::Inst::MulScalar>(t1T, t1T, alphaReal); // t1 = αr·P_r
        Transform<te::Inst::MulScalar>(t3T, t3T, alphaReal); // t3 = αr·P_i
        Transform<te::Inst::Sub>(t1T, t1T, t2T);             // Cr = αr·P_r − αi·P_i
        Transform<te::Inst::Add>(t3T, t3T, t4T);             // Ci = αr·P_i + αi·P_r
    }
    PipeBarrier<PIPE_ALL>();
}

// V: DeInterleave C_old -> t2(real), t4(imag); then Axpy or MulScalar into Cr/Ci
// AllPipeBarrier=true (cherk) observes the deinterleave with a full PIPE_ALL
// barrier; false (cherkx) with the V-pipe-only barrier.
template <bool AllPipeBarrier, uint32_t ElementsPerBlock, typename Ctx>
__aicore__ inline void ApplyBeta(Ctx& ctx, uint32_t rows, uint32_t cols, float beta, bool skipTemp)
{
    uint32_t ubTempStride = RoundUp<uint32_t>(rows, ElementsPerBlock);
    uint32_t ubCplxStride = 2 * ubTempStride;
    uint32_t cnt = ubTempStride * cols;
    uint32_t srcCnt = ubCplxStride * cols;

    LocalTensor<float> t1Ub = ctx.t1Buf.template Get<float>();
    LocalTensor<float> t2Ub = ctx.t2Buf.template Get<float>();
    LocalTensor<float> t3Ub = ctx.t3Buf.template Get<float>();
    LocalTensor<float> t4Ub = ctx.t4Buf.template Get<float>();
    LocalTensor<float> cInUb = ctx.cInBuf.template Get<float>();

    // DeInterleave entire block: [re0,im0,re1,im1,...] -> [re0,re1,...] and [im0,im1,...]
    DeInterleave(t2Ub, t4Ub, cInUb, static_cast<int32_t>(srcCnt));
    if (AllPipeBarrier) {
        PipeBarrier<PIPE_ALL>();
    } else {
        // V->V ordering only (DeInterleave -> MulScalar/Axpy on the same pipe).
        PipeBarrier<PIPE_V>();
    }

    auto t1T = MakeUbTensor1D(t1Ub, 0U, cnt);
    auto t2T = MakeUbTensor1D(t2Ub, 0U, cnt);
    auto t3T = MakeUbTensor1D(t3Ub, 0U, cnt);
    auto t4T = MakeUbTensor1D(t4Ub, 0U, cnt);

    if (skipTemp) {
        Transform<te::Inst::MulScalar>(t1T, t2T, beta);
        Transform<te::Inst::MulScalar>(t3T, t4T, beta);
    } else {
        Transform<te::Inst::Axpy>(t1T, t2T, beta);
        Transform<te::Inst::Axpy>(t3T, t4T, beta);
    }
    PipeBarrier<PIPE_ALL>();
}

// V: zero diagonal imaginary part (at most cols elements, typically 1 per block)
// Executed on every path that reaches it: cherk zeroes the float error of
// t3[diag]-t4[diag] (two independent GEMMs) or the beta-scaled imaginary part
// (netlib: C(J,J) = BETA*REAL(C(J,J))); cherkx always enforces the Hermitian
// constraint because A != B makes the diagonal imag theoretically non-zero.
template <uint32_t ElementsPerBlock, typename Ctx>
__aicore__ inline void ZeroDiagonal(Ctx& ctx, uint32_t iBase, uint32_t jBase, uint32_t rows, uint32_t cols)
{
    uint32_t ubTempStride = RoundUp<uint32_t>(rows, ElementsPerBlock);
    LocalTensor<float> t3Ub = ctx.t3Buf.template Get<float>();

    for (uint32_t c = 0; c < cols; c++) {
        uint32_t absJ = jBase + c;
        if (absJ >= iBase && absJ < iBase + rows) {
            uint32_t diagIdx = absJ - iBase;
            uint32_t colOffset = c * ubTempStride;
            t3Ub.SetValue(colOffset + diagIdx, 0.0f);
        }
    }
    PipeBarrier<PIPE_ALL>();
}

template <typename CopyOp>
__aicore__ inline void StoreUploColumn(
    LocalTensor<float>& cOutDst0, CopyOp& copyUB2GM, __gm__ float* cGmBase, uint64_t gmOff, uint64_t ubOff,
    uint32_t uploCnt)
{
    if (uploCnt == 0) {
        return;
    }
    uint32_t copyCount = uploCnt * 2;
    auto gmCol = te::MakeTensor(
        te::MakeMemPtr<te::Location::GM>(cGmBase + gmOff),
        te::MakeFrameLayout<te::NDExtLayoutPtn>(static_cast<uint64_t>(1), static_cast<uint64_t>(copyCount)));
    auto ubCol = te::MakeTensor(
        te::MakeMemPtr<te::Location::UB, float>(cOutDst0.GetPhyAddr() + ubOff * sizeof(float)),
        te::MakeFrameLayout<te::NDExtLayoutPtn>(static_cast<uint64_t>(1), static_cast<uint64_t>(copyCount)));
    te::Copy(copyUB2GM, gmCol, ubCol);
}

// LOWER diagonal column, step 1: copy the non-uplo (strictly-upper) segment of
// C_old from cInUb into cOutDst0 (UB-side, no GM traffic) so the final column
// image is built entirely in UB and the store below is single-shot. The
// previous shape stored the whole column and then re-stored the non-uplo
// segment -- two MTE3 bursts targeting the same GM range whose completion
// order is not guaranteed: the full-column burst can land after the restore
// and overwrite non-uplo elements with computed values (the nonuplo exact
// canary failures; mirrors the cherk/cher2k arch35 K3 fix).
__aicore__ inline void RestoreLowerDiagSegment(
    LocalTensor<float>& cOutUb, LocalTensor<float>& cInUb, uint64_t ubOff, uint32_t nonUploCnt)
{
    if (nonUploCnt == 0) {
        return;
    }
    const uint32_t restoreCount = nonUploCnt * 2;
    Copy(cOutUb[static_cast<uint32_t>(ubOff)], cInUb[static_cast<uint32_t>(ubOff)], restoreCount);
}

// LOWER diagonal column, final step: send the whole column image as ONE
// full-column MTE3 burst (computed uplo part + restored strictly-upper
// segment). The caller must have completed RestoreLowerDiagSegment for this
// column and crossed a barrier, so the UB image is complete and settled.
template <typename CopyOp>
__aicore__ inline void StoreLowerDiagColumn(
    LocalTensor<float>& cOutUb, CopyOp& copyUB2GM, __gm__ float* cGmBase, uint64_t gmOff, uint64_t ubOff, uint32_t rows)
{
    auto gmFull = te::MakeTensor(
        te::MakeMemPtr<te::Location::GM>(cGmBase + gmOff),
        te::MakeFrameLayout<te::NDExtLayoutPtn>(static_cast<uint64_t>(1), static_cast<uint64_t>(rows * 2)));
    auto ubFull = te::MakeTensor(
        te::MakeMemPtr<te::Location::UB, float>(cOutUb.GetPhyAddr() + ubOff * sizeof(float)),
        te::MakeFrameLayout<te::NDExtLayoutPtn>(static_cast<uint64_t>(1), static_cast<uint64_t>(rows * 2)));
    te::Copy(copyUB2GM, gmFull, ubFull);
}

// UB->GM: store non-diagonal block (fully in uplo triangle) via single 2D te::Copy.
// Symmetric to LoadCOld's 2D GM->UB copy but reversed direction.
template <typename CopyOp>
__aicore__ inline void StoreNonDiagBlock(
    LocalTensor<float>& cOutDst0, CopyOp& copyUB2GM, __gm__ float* cGmBase, uint32_t n, uint32_t ldc, uint32_t iBase,
    uint32_t jBase, uint32_t rows, uint32_t cols, uint32_t ubCplxStride)
{
    auto gmT = te::MakeTensor(
        te::MakeMemPtr<te::Location::GM>(cGmBase),
        te::MakeFrameLayout<te::NDExtLayoutPtn>(static_cast<uint64_t>(n), static_cast<uint64_t>(ldc * 2)));
    auto gmBlock = gmT.Slice(
        te::MakeCoord(static_cast<uint64_t>(jBase), static_cast<uint64_t>(iBase * 2)),
        te::MakeShape(static_cast<uint64_t>(cols), static_cast<uint64_t>(rows * 2)));
    auto ubT = te::MakeTensor(
        te::MakeMemPtr<te::Location::UB, float>(cOutDst0.GetPhyAddr()),
        te::MakeFrameLayout<te::NDExtLayoutPtn>(static_cast<uint64_t>(cols), static_cast<uint64_t>(ubCplxStride)));
    te::Copy(copyUB2GM, gmBlock, ubT);
}

// Diagonal-block store (uploCnt varies per column), shared by cherk and
// cherkx. Two passes instead of one: the LOWER diagonal columns need a
// UB-side restore of their strictly-upper segment before the store, and that
// restore is a V-pipe op whose result the MTE3 store must observe. Every
// column's restore targets a disjoint UB span, so all of them can be issued
// first and observed with a SINGLE barrier, then all the stores go out --
// each column's UB image and GM write are identical to the one-pass inline
// shape (mirrors the cherk/cher2k arch35 K3 two-pass fix).
// AllPipeBarrier=true (cherk) observes the restores with PIPE_ALL; false
// (cherkx) with the directed V->MTE3 handshake.
template <bool AllPipeBarrier, typename CopyOp>
__aicore__ inline void StoreDiagonalBlock(
    LocalTensor<float>& cOutDst0, LocalTensor<float>& cInUb, CopyOp& copyUB2GM, __gm__ float* cGmBase, bool uploUpper,
    uint32_t ldc, uint32_t ubCplxStride, uint32_t iBase, uint32_t jBase, uint32_t rows, uint32_t cols)
{
    for (uint32_t c = 0; c < cols; c++) {
        uint32_t absJ = jBase + c;
        uint64_t ubOff = static_cast<uint64_t>(c) * ubCplxStride;
        bool isDiagonal = (absJ >= iBase && absJ < iBase + rows);
        if (isDiagonal && !uploUpper) {
            RestoreLowerDiagSegment(cOutDst0, cInUb, ubOff, absJ - iBase);
        }
    }
    if (AllPipeBarrier) {
        PipeBarrier<PIPE_ALL>();
    } else {
        // V->MTE3 handshake: the pass-1 restores (V-pipe Copy writes into
        // cOutUb) must be observed by the pass-2 MTE3 stores that read the
        // same buffer. A directed event pair is sufficient (no full-pipe
        // stall needed).
        SetFlag<HardEvent::V_MTE3>(0);
        WaitFlag<HardEvent::V_MTE3>(0);
    }
    for (uint32_t c = 0; c < cols; c++) {
        uint32_t absJ = jBase + c;
        uint64_t gmOff = static_cast<uint64_t>(absJ) * ldc * 2 + iBase * 2;
        uint64_t ubOff = static_cast<uint64_t>(c) * ubCplxStride;
        bool isDiagonal = (absJ >= iBase && absJ < iBase + rows);

        if (!isDiagonal || uploUpper) {
            uint32_t uploCnt = UploCount(uploUpper, iBase, absJ, rows);
            StoreUploColumn(cOutDst0, copyUB2GM, cGmBase, gmOff, ubOff, uploCnt);
        } else {
            StoreLowerDiagColumn(cOutDst0, copyUB2GM, cGmBase, gmOff, ubOff, rows);
        }
    }
}

// V->MTE3: Interleave Cr,Ci -> cOutBuf; store uplo to GM
template <bool AllPipeBarrier, uint32_t ElementsPerBlock, typename Ctx>
__aicore__ inline void InterleaveAndStore(Ctx& ctx, uint32_t iBase, uint32_t jBase, uint32_t rows, uint32_t cols)
{
    bool uploUpper = (ctx.tiling.uploMode == ACLBLAS_UPPER);
    uint32_t ldc = ctx.tiling.ldc;
    uint32_t ubTempStride = RoundUp<uint32_t>(rows, ElementsPerBlock);
    uint32_t ubCplxStride = 2 * ubTempStride;
    uint32_t cnt = ubTempStride * cols;

    LocalTensor<float> t1Ub = ctx.t1Buf.template Get<float>();
    LocalTensor<float> t3Ub = ctx.t3Buf.template Get<float>();
    LocalTensor<float> cInUb = ctx.cInBuf.template Get<float>();
    LocalTensor<float> cOutDst0 = ctx.cOutBuf.template Get<float>();
    LocalTensor<float> cOutDst1 = ctx.cOutBuf.template GetWithOffset<float>(cnt, cnt * sizeof(float));

    Interleave(cOutDst0, cOutDst1, t1Ub, t3Ub, static_cast<int32_t>(cnt));
    if (AllPipeBarrier) {
        // cherk: full-pipe barrier before the MTE3 handshake below.
        PipeBarrier<PIPE_ALL>();
    }
    // The V->MTE3 handshake covers the cOutBuf read-after-write dependency of
    // the subsequent stores.
    SetFlag<HardEvent::V_MTE3>(0);
    WaitFlag<HardEvent::V_MTE3>(0);

    auto copyUB2GM = te::MakeCopy(te::CopyUB2GM{});
    auto cGmBase = const_cast<__gm__ float*>(ctx.cGM.GetPhyAddr());

    // Non-diagonal block: every column is fully in the uplo triangle (uploCnt = rows),
    // so a single 2D strided te::Copy replaces cols per-column DMAs.
    bool fullyUplo = uploUpper ? (jBase >= iBase + rows) : (jBase + cols <= iBase);

    if (fullyUplo) {
        StoreNonDiagBlock(cOutDst0, copyUB2GM, cGmBase, ctx.tiling.n, ldc, iBase, jBase, rows, cols, ubCplxStride);
    } else {
        StoreDiagonalBlock<AllPipeBarrier>(
            cOutDst0, cInUb, copyUB2GM, cGmBase, uploUpper, ldc, ubCplxStride, iBase, jBase, rows, cols);
    }

    // Cross-block sync: ensure this block's MTE3 store finishes before the next
    // block reuses the same UB buffers:
    //   MTE3_V  — cOutBuf: MTE3 read -> next V (Interleave/restore) write
    //   MTE3_MTE2 — next MTE2 (LoadGemmResults/LoadCOld write t1..t4/cIn) waits
    //     for this block's MTE3 stores; chained with the V_MTE3 handshake above,
    //     this also orders it after this block's V reads of t1..t4/cIn
    //     (including the LOWER diag UB-side restore Copy).
    SetFlag<HardEvent::MTE3_V>(0);
    WaitFlag<HardEvent::MTE3_V>(0);
    SetFlag<HardEvent::MTE3_MTE2>(0);
    WaitFlag<HardEvent::MTE3_MTE2>(0);
}

template <bool AllPipeBarrier, uint32_t ElementsPerBlock, typename Ctx>
__aicore__ inline void ProcessBlock(
    Ctx& ctx, uint32_t iBase, uint32_t jBase, uint32_t rows, uint32_t cols, float alphaReal, float alphaImag)
{
    float beta = ctx.tiling.betaVal;
    bool skipTemp = (ctx.tiling.isAlphaZero || ctx.tiling.isKZero);
    bool isBetaZero = ctx.tiling.isBetaZero;

    // alpha==0 or k==0 with beta==0: C = 0 in uplo, non-uplo restored from C_old.
    // GEMM results are unused; zero t1/t3 so InterleaveAndStore writes (0,0) to
    // the uplo triangle. C_old is still needed for LOWER diagonal block restore.
    if (skipTemp && isBetaZero) {
        uint32_t ubTempStride = RoundUp<uint32_t>(rows, ElementsPerBlock);
        uint32_t cnt = ubTempStride * cols;
        LocalTensor<float> t1Ub = ctx.t1Buf.template Get<float>();
        LocalTensor<float> t3Ub = ctx.t3Buf.template Get<float>();
        Duplicate(t1Ub, 0.0f, cnt);
        Duplicate(t3Ub, 0.0f, cnt);
        LoadCOld<ElementsPerBlock>(ctx, iBase, jBase, rows, cols);
        SetFlag<HardEvent::MTE2_V>(0);
        WaitFlag<HardEvent::MTE2_V>(0);
        InterleaveAndStore<AllPipeBarrier, ElementsPerBlock>(ctx, iBase, jBase, rows, cols);
        return;
    }

    if (!skipTemp) {
        LoadGemmResults<ElementsPerBlock>(ctx, iBase, jBase, rows, cols);
        SetFlag<HardEvent::MTE2_V>(0);
        WaitFlag<HardEvent::MTE2_V>(0);
        ComputeCrCi<ElementsPerBlock>(ctx, rows, cols, alphaReal, alphaImag);
    }

    // Always load C_old: for beta scaling when !isBetaZero, for non-uplo restore when isBetaZero
    LoadCOld<ElementsPerBlock>(ctx, iBase, jBase, rows, cols);
    SetFlag<HardEvent::MTE2_V>(0);
    WaitFlag<HardEvent::MTE2_V>(0);

    if (!isBetaZero) {
        ApplyBeta<AllPipeBarrier, ElementsPerBlock>(ctx, rows, cols, beta, skipTemp);
    }

    ZeroDiagonal<ElementsPerBlock>(ctx, iBase, jBase, rows, cols);
    InterleaveAndStore<AllPipeBarrier, ElementsPerBlock>(ctx, iBase, jBase, rows, cols);
}

template <bool AllPipeBarrier, uint32_t ScaleBlock, uint32_t ElementsPerBlock, typename Ctx>
__aicore__ inline void ProcessLoop(Ctx& ctx, float alphaReal, float alphaImag)
{
    bool uploUpper = (ctx.tiling.uploMode == ACLBLAS_UPPER);
    for (uint32_t iBase = ctx.rowStart; iBase < ctx.rowEnd; iBase += ScaleBlock) {
        uint32_t rows = Min<uint32_t>(ScaleBlock, ctx.rowEnd - iBase);
        uint32_t jStart = uploUpper ? iBase : 0;
        uint32_t jLimit = uploUpper ? ctx.tiling.n : Min<uint32_t>(iBase + rows, ctx.tiling.n);
        for (uint32_t jBase = jStart; jBase < jLimit; jBase += ScaleBlock) {
            uint32_t cols = Min<uint32_t>(ScaleBlock, jLimit - jBase);
            ProcessBlock<AllPipeBarrier, ElementsPerBlock>(ctx, iBase, jBase, rows, cols, alphaReal, alphaImag);
        }
    }
}

// Combine-kernel entry body shared by cherk/cherkx: GM/UB setup and per-core
// row range.
template <uint32_t ScaleBlock, typename Ctx, typename Tiling>
__aicore__ inline void SetupCombineCtx(
    Ctx& ctx, const Tiling& tiling, TPipe& pipe, GM_ADDR t1, GM_ADDR t2, GM_ADDR t3, GM_ADDR t4, GM_ADDR c)
{
    ctx.t1GM.SetGlobalBuffer((__gm__ float*)t1);
    ctx.t2GM.SetGlobalBuffer((__gm__ float*)t2);
    ctx.t3GM.SetGlobalBuffer((__gm__ float*)t3);
    ctx.t4GM.SetGlobalBuffer((__gm__ float*)t4);
    ctx.cGM.SetGlobalBuffer((__gm__ float*)c);
    pipe.InitBuffer(ctx.t1Buf, ScaleBlock * ScaleBlock * sizeof(float));
    pipe.InitBuffer(ctx.t2Buf, ScaleBlock * ScaleBlock * sizeof(float));
    pipe.InitBuffer(ctx.t3Buf, ScaleBlock * ScaleBlock * sizeof(float));
    pipe.InitBuffer(ctx.t4Buf, ScaleBlock * ScaleBlock * sizeof(float));
    pipe.InitBuffer(ctx.cInBuf, ScaleBlock * ScaleBlock * 2 * sizeof(float));
    pipe.InitBuffer(ctx.cOutBuf, ScaleBlock * ScaleBlock * 2 * sizeof(float));
    uint32_t blockIdx = GetBlockIdx();
    ctx.rowStart = blockIdx * tiling.rowsPerCore;
    ctx.rowEnd = Min<uint32_t>(ctx.rowStart + tiling.rowsPerCore, tiling.n);
}

} // namespace cherk_arch35
