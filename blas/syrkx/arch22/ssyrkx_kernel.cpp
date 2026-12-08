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

#include "common/helper/complex_blas3_arch22.h"
#include "kernel_operator.h"

using namespace AscendC;

namespace {

constexpr uint32_t SSYRKX_COMBINE_CHUNK = 4096U;
constexpr uint32_t SSYRKX_BYTES_PER_BLOCK = 32U;

struct SsyrkxGemmTile {
    uint32_t rowBase;
    uint32_t colBase;
    uint32_t rowCount;
    uint32_t colCount;
};

__aicore__ inline SsyrkxGemmTile ResolveSsyrkxTile(const SsyrkxGemmTilingData& t, uint32_t tile)
{
    SsyrkxGemmTile r{};
    const uint32_t mb = tile / t.nBlocks;
    const uint32_t nb = tile % t.nBlocks;
    r.rowBase = mb * SYRKX_TILE_M;
    r.colBase = nb * SYRKX_TILE_N;
    r.rowCount = (r.rowBase + SYRKX_TILE_M > t.n) ? (t.n - r.rowBase) : SYRKX_TILE_M;
    r.colCount = (r.colBase + SYRKX_TILE_N > t.n) ? (t.n - r.colBase) : SYRKX_TILE_N;
    return r;
}

__aicore__ inline bool IsSsyrkxTileNeeded(const SsyrkxGemmTile& r, uint32_t uploMode)
{
    if (uploMode == SYRKX_UPLO_UPPER) {
        return r.colBase <= (r.rowBase + r.rowCount - 1U);
    }
    return (r.colBase + r.colCount - 1U) >= r.rowBase;
}

// Matmul writes its output tile row-major (row stride tempLd), while the combine
// pass walks temp column-major: one contiguous run of rows per column, addressed
// as temp[j * tempLd + i]. temp as the combine sees it is therefore the transpose
// of the Matmul output, so the GEMM is asked for op(B) * op(A)^T instead of
// op(A) * op(B)^T. Keeping the same tile base then makes temp[j * tempLd + i]
// hold sum_p op(A)[i][p] * op(B)[j][p], which is exactly C[i][j].
//
// Consequence: the left operand is always B and the right operand always A, and
// the two leading dimensions follow them. For syrk (A == B) this is invisible,
// which is why the shared ssyrk kernel can reuse the same shape and base logic.
template <class MM, bool IS_TRANS>
__aicore__ inline void SetupSsyrkxGemmTile(
    MM& mm, const SsyrkxGemmTile& r, const SsyrkxGemmTilingData& t, __gm__ float* aBase, __gm__ float* bBase,
    __gm__ float* tempBase)
{
    GlobalTensor<float> leftGlobal;
    GlobalTensor<float> rightGlobal;
    GlobalTensor<float> cGlobal;
    if constexpr (!IS_TRANS) {
        const uint64_t leftLen = static_cast<uint64_t>(t.kCount - 1U) * t.ldb + r.rowCount;
        const uint64_t rightLen = static_cast<uint64_t>(t.kCount - 1U) * t.lda + r.colCount;
        leftGlobal.SetGlobalBuffer(bBase + static_cast<uint64_t>(t.kBase) * t.ldb + r.rowBase, leftLen);
        rightGlobal.SetGlobalBuffer(aBase + static_cast<uint64_t>(t.kBase) * t.lda + r.colBase, rightLen);
    } else {
        const uint64_t leftLen = static_cast<uint64_t>(r.rowCount - 1U) * t.ldb + t.kCount;
        const uint64_t rightLen = static_cast<uint64_t>(r.colCount - 1U) * t.lda + t.kCount;
        leftGlobal.SetGlobalBuffer(bBase + static_cast<uint64_t>(r.rowBase) * t.ldb + t.kBase, leftLen);
        rightGlobal.SetGlobalBuffer(aBase + static_cast<uint64_t>(r.colBase) * t.lda + t.kBase, rightLen);
    }
    cGlobal.SetGlobalBuffer(
        tempBase + static_cast<uint64_t>(r.rowBase) * t.tempLd + r.colBase,
        static_cast<uint64_t>(r.rowCount - 1U) * t.tempLd + r.colCount);

    mm.SetSingleShape(static_cast<int>(r.rowCount), static_cast<int>(r.colCount), static_cast<int>(t.kCount));
    mm.SetTensorA(leftGlobal, !IS_TRANS);
    mm.SetTensorB(rightGlobal, IS_TRANS);
    mm.IterateAll(cGlobal, static_cast<uint8_t>(t.enAtomic));
}

template <class MM, bool IS_TRANS>
__aicore__ inline void RunSsyrkxGemmBody(GM_ADDR aAddr, GM_ADDR bAddr, GM_ADDR tempAddr, const SsyrkxGemmTilingData& t)
{
    if (t.nBlocks == 0U || t.mBlocks == 0U || GetBlockNum() == 0) {
        return;
    }
    const uint32_t totalTiles = t.mBlocks * t.nBlocks;
    const uint32_t coreIdx = static_cast<uint32_t>(GetBlockIdx());
    const uint32_t coreNum = static_cast<uint32_t>(GetBlockNum());

    __gm__ float* aBase = reinterpret_cast<__gm__ float*>(aAddr);
    __gm__ float* bBase = reinterpret_cast<__gm__ float*>(bAddr);
    __gm__ float* tempBase = reinterpret_cast<__gm__ float*>(tempAddr);

    TPipe pipe;
    MM mm;
    mm.SetSubBlockIdx(0);
    mm.Init(static_cast<const TCubeTiling*>(nullptr), &pipe);
    mm.DisableBias();
    // SetOrgShape(orgM, orgN, orgKa, orgKb, orgKc): the copy-in stage takes the GM
    // row stride of a transposed operand from orgM (left) / orgKb (right) and of a
    // plain one from orgKa (left) / orgN (right). Here left is B and right is A.
    if constexpr (!IS_TRANS) {
        mm.SetOrgShape(
            static_cast<int>(t.ldb), static_cast<int>(t.lda), static_cast<int>(t.k), static_cast<int>(t.k),
            static_cast<int>(t.tempLd));
    } else {
        mm.SetOrgShape(
            static_cast<int>(t.n), static_cast<int>(t.n), static_cast<int>(t.ldb), static_cast<int>(t.lda),
            static_cast<int>(t.tempLd));
    }

    // Deal out only the tiles that cross the uplo triangle, so the cores holding
    // the skipped half stay idle for less time than a full-tile round robin.
    uint32_t needed = 0U;
    for (uint32_t tile = 0U; tile < totalTiles; ++tile) {
        const SsyrkxGemmTile r = ResolveSsyrkxTile(t, tile);
        if (!IsSsyrkxTileNeeded(r, t.uploMode)) {
            continue;
        }
        if ((needed++ % coreNum) != coreIdx) {
            continue;
        }
        SetupSsyrkxGemmTile<MM, IS_TRANS>(mm, r, t, aBase, bBase, tempBase);
    }
    mm.End();
}

__aicore__ inline void ProcessCombineChunk(
    const GlobalTensor<float>& tempGm, const GlobalTensor<float>& cGm, uint64_t tempOff, uint64_t cOff, uint32_t len,
    const LocalTensor<float>& tempLoc, const LocalTensor<float>& cLoc, const SsyrkxCombineTilingData& t)
{
    const uint32_t bytes = len * static_cast<uint32_t>(sizeof(float));
    const DataCopyExtParams copyParams{1U, bytes, 0U, 0U, 0U};
    const DataCopyPadExtParams<float> padParams{false, 0U, 0U, 0.0F};

    if (t.hasTemp != 0U) {
        DataCopyPad(tempLoc, tempGm[tempOff], copyParams, padParams);
    }
    if (t.beta != 0.0F) {
        DataCopyPad(cLoc, cGm[cOff], copyParams, padParams);
    }
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

    const uint32_t vecLen = ((bytes + SSYRKX_BYTES_PER_BLOCK - 1U) / SSYRKX_BYTES_PER_BLOCK) *
                            (SSYRKX_BYTES_PER_BLOCK / static_cast<uint32_t>(sizeof(float)));
    if (t.beta == 0.0F && t.hasTemp == 0U) {
        Duplicate(cLoc, 0.0F, vecLen);
    } else if (t.beta == 0.0F) {
        Muls(cLoc, tempLoc, t.alpha, vecLen);
    } else if (t.hasTemp == 0U) {
        Muls(cLoc, cLoc, t.beta, vecLen);
    } else {
        Muls(cLoc, cLoc, t.beta, vecLen);
        PipeBarrier<PIPE_V>();
        Axpy(cLoc, tempLoc, t.alpha, vecLen);
    }
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);

    DataCopyPad(cGm[cOff], cLoc, copyParams);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
}

__aicore__ inline void RunSsyrkxCombineBody(GM_ADDR tempAddr, GM_ADDR cAddr, const SsyrkxCombineTilingData& t)
{
    const uint32_t coreNum = static_cast<uint32_t>(GetBlockNum());
    if (coreNum == 0U) {
        return;
    }
    const uint32_t coreIdx = static_cast<uint32_t>(GetBlockIdx());

    GlobalTensor<float> tempGm;
    GlobalTensor<float> cGm;
    tempGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(tempAddr));
    cGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(cAddr));

    TPipe pipe;
    TBuf<TPosition::VECCALC> tempBuf;
    TBuf<TPosition::VECCALC> cBuf;
    pipe.InitBuffer(tempBuf, SSYRKX_COMBINE_CHUNK * sizeof(float));
    pipe.InitBuffer(cBuf, SSYRKX_COMBINE_CHUNK * sizeof(float));
    LocalTensor<float> tempLoc = tempBuf.Get<float>();
    LocalTensor<float> cLoc = cBuf.Get<float>();

    // One core owns a whole column, so the run of rows inside the uplo triangle is
    // contiguous and the other triangle is never addressed.
    for (uint32_t col = coreIdx; col < t.n; col += coreNum) {
        const uint32_t rowStart = (t.uploMode == SYRKX_UPLO_UPPER) ? 0U : col;
        const uint32_t rowCount = (t.uploMode == SYRKX_UPLO_UPPER) ? (col + 1U) : (t.n - col);
        for (uint32_t off = 0U; off < rowCount; off += SSYRKX_COMBINE_CHUNK) {
            const uint32_t len = (off + SSYRKX_COMBINE_CHUNK > rowCount) ? (rowCount - off) : SSYRKX_COMBINE_CHUNK;
            const uint64_t row = static_cast<uint64_t>(rowStart + off);
            const uint64_t tempOff = static_cast<uint64_t>(col) * t.tempLd + row;
            const uint64_t cOff = static_cast<uint64_t>(col) * t.ldc + row;
            ProcessCombineChunk(tempGm, cGm, tempOff, cOff, len, tempLoc, cLoc, t);
        }
    }
}

} // namespace

extern "C" __global__ __aicore__ void ssyrkx_gemm_trans_left(
    GM_ADDR aAddr, GM_ADDR bAddr, GM_ADDR tempAddr, SsyrkxGemmTilingData tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    RunSsyrkxGemmBody<cblas3::MatmulTransLeft, false>(aAddr, bAddr, tempAddr, tiling);
}

extern "C" __global__ __aicore__ void ssyrkx_gemm_trans_right(
    GM_ADDR aAddr, GM_ADDR bAddr, GM_ADDR tempAddr, SsyrkxGemmTilingData tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    RunSsyrkxGemmBody<cblas3::MatmulTransRight, true>(aAddr, bAddr, tempAddr, tiling);
}

extern "C" __global__ __aicore__ void ssyrkx_combine(GM_ADDR tempAddr, GM_ADDR cAddr, SsyrkxCombineTilingData tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    RunSsyrkxCombineBody(tempAddr, cAddr, tiling);
}

aclError ssyrkx_gemm_launch(
    uint32_t blockDim, void* stream, uint8_t* a, uint8_t* b, uint8_t* temp, const SsyrkxGemmTilingData& tiling,
    bool isTrans)
{
    // issue #1804: 预清线程残留错误并返回本次发射状态，host 逐块检查，失败立即返回
    (void)aclrtGetLastError(ACL_RT_THREAD_LEVEL);
    if (isTrans) {
        ssyrkx_gemm_trans_right<<<blockDim, nullptr, stream>>>(a, b, temp, tiling);
    } else {
        ssyrkx_gemm_trans_left<<<blockDim, nullptr, stream>>>(a, b, temp, tiling);
    }
    return aclrtGetLastError(ACL_RT_THREAD_LEVEL);
}

aclError ssyrkx_combine_launch(
    uint32_t blockDim, void* stream, uint8_t* temp, uint8_t* c, const SsyrkxCombineTilingData& tiling)
{
    // issue #1804: 预清线程残留错误并返回本次发射状态，host 据此判定发射成败。
    // 预清会连带清掉本线程中用户先前其他 ACL 调用未自查的错误（防误归属 vs 吞外部错误的权衡）。
    (void)aclrtGetLastError(ACL_RT_THREAD_LEVEL);
    ssyrkx_combine<<<blockDim, nullptr, stream>>>(temp, c, tiling);
    return aclrtGetLastError(ACL_RT_THREAD_LEVEL);
}
