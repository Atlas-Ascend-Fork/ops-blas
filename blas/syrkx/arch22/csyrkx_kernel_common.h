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
 * \file csyrkx_kernel_common.h
 * \brief Shared Cube GEMM tiling, Phase 0 pack, and scalar store helpers for aclblasCsyrkx arch22 kernels.
 */

#pragma once

#include "csyrkx_combine_common.h"

namespace csyrkx_arch22 {
// ============================================================================
//  64x64 Cube Matmul static tiling for small-to-medium N (n <= 384)
// ============================================================================
__aicore__ static constexpr MatmulShapeParams SmallCubeShapeParams()
{
    return MatmulShapeParams{
        CSYRKX_SMALL_CUBE_TILE, CSYRKX_SMALL_CUBE_TILE, cblas3::SINGLE_K,
        CSYRKX_SMALL_CUBE_TILE, CSYRKX_SMALL_CUBE_TILE, CBLAS3_BASE_K};
}

constexpr MatmulConfig kSmallCubeConfig =
    GetMMConfig<MatmulConfigMode::CONFIG_NORM>(SmallCubeShapeParams(), cblas3::BiasParams());
constexpr MatmulApiStaticTiling kSmallTilingTL =
    GetMatmulApiTiling<cblas3::MmTrans, cblas3::MmPlain, cblas3::MmPlain, cblas3::MmPlain>(kSmallCubeConfig);
constexpr MatmulApiStaticTiling kSmallTilingTR =
    GetMatmulApiTiling<cblas3::MmPlain, cblas3::MmTrans, cblas3::MmPlain, cblas3::MmPlain>(kSmallCubeConfig);

using MatmulSmallTL =
    MatmulImpl<cblas3::MmTrans, cblas3::MmPlain, cblas3::MmPlain, cblas3::MmPlain, kSmallTilingTL>;
using MatmulSmallTR =
    MatmulImpl<cblas3::MmPlain, cblas3::MmTrans, cblas3::MmPlain, cblas3::MmPlain, kSmallTilingTR>;

// ============================================================================
//  Shared Cube Tile & Scheduling Helpers
// ============================================================================
template <uint32_t TILE_M, uint32_t TILE_N>
__aicore__ inline cblas3::GemmTile ResolveGemmTileSized(const CBlas3GemmTilingData& t, uint32_t tile)
{
    cblas3::GemmTile r;
    const uint32_t mb = tile / t.nBlocks;
    const uint32_t nb = tile % t.nBlocks;
    r.rowBase = mb * TILE_M;
    r.colBase = nb * TILE_N;
    r.rowCount = (r.rowBase + TILE_M > t.m) ? (t.m - r.rowBase) : TILE_M;
    r.colCount = (r.colBase + TILE_N > t.n) ? (t.n - r.colBase) : TILE_N;
    return r;
}

// Deterministic triangular tile mapping shared identically by AIC and AIV in MIX mode.
// Order: (1) edge off-diagonal tiles (smallest -> fastest tile 0, minimizes AIV startup wait),
// (2) diagonal tiles (half work), (3) interior full off-diagonal tiles -> balances partial tiles
// onto units receiving +1 tile.
__aicore__ inline void ResolveMixTriTile(
    uint32_t triIdx, uint32_t mBlocks, bool isUpper, uint32_t& mb, uint32_t& nb)
{
    const uint32_t edgeCount = (mBlocks > 0U) ? (mBlocks - 1U) : 0U;
    if (triIdx < edgeCount) {
        if (isUpper) {
            mb = mBlocks - 1U;
            nb = triIdx;
        } else {
            mb = triIdx;
            nb = mBlocks - 1U;
        }
        return;
    }
    if (triIdx < edgeCount + mBlocks) {
        const uint32_t d = triIdx - edgeCount;
        mb = d;
        nb = d;
        return;
    }
    uint32_t rem = triIdx - edgeCount - mBlocks;
    if (isUpper) {
        // Interior UPPER off-diagonal: mb in [1..mBlocks-2], nb in [0..mb-1].
        for (uint32_t row = 1U; row + 1U < mBlocks; ++row) {
            if (rem < row) {
                mb = row;
                nb = rem;
                return;
            }
            rem -= row;
        }
    } else {
        // Interior LOWER off-diagonal: mb in [0..mBlocks-3], nb in [mb+1..mBlocks-2].
        for (uint32_t row = 0U; row + 2U < mBlocks; ++row) {
            const uint32_t cnt = mBlocks - 2U - row;
            if (rem < cnt) {
                mb = row;
                nb = row + 1U + rem;
                return;
            }
            rem -= cnt;
        }
    }
    mb = 0U;
    nb = 0U;
}

template <class MM, uint32_t TRANS_MODE, uint32_t TILE_M, uint32_t TILE_N>
__aicore__ inline void GemmPairBody(
    GM_ADDR pa, GM_ADDR qb, GM_ADDR rb, GM_ADDR outR, GM_ADDR outI, const CBlas3GemmTilingData& t)
{
    SetHF32Mode(false);
    if (t.nBlocks == 0U || t.mBlocks == 0U || GetBlockNum() == 0) {
        return;
    }
    const uint32_t totalTiles = t.mBlocks * t.nBlocks;
    const uint32_t coreIdx = static_cast<uint32_t>(GetBlockIdx());
    const uint32_t coreNum = static_cast<uint32_t>(GetBlockNum());

    __gm__ float* paBase = reinterpret_cast<__gm__ float*>(pa);
    __gm__ float* qbBase = reinterpret_cast<__gm__ float*>(qb);
    __gm__ float* rbBase = reinterpret_cast<__gm__ float*>(rb);
    __gm__ float* outRBase = reinterpret_cast<__gm__ float*>(outR);
    __gm__ float* outIBase = reinterpret_cast<__gm__ float*>(outI);

    TPipe pipe;
    MM mm;
    mm.SetSubBlockIdx(0);
    mm.Init(static_cast<const TCubeTiling*>(nullptr), &pipe);
    mm.DisableBias();
    cblas3::SetGemmOrgShape<MM, TRANS_MODE>(mm, t);

    uint32_t taskIdx = 0U;
    for (uint32_t tile = 0U; tile < totalTiles; ++tile) {
        const cblas3::GemmTile r = ResolveGemmTileSized<TILE_M, TILE_N>(t, tile);
        if (!cblas3::GemmTileIsNeeded(r, t.uploMode)) {
            continue;
        }
        for (uint32_t which = 0U; which < 2U; ++which) {
            if ((taskIdx++ % coreNum) != coreIdx) {
                continue;
            }
            __gm__ float* leftBase = (which == 0U) ? qbBase : rbBase;
            __gm__ float* outBase = (which == 0U) ? outRBase : outIBase;

            GlobalTensor<float> aGlobal;
            GlobalTensor<float> bGlobal;
            GlobalTensor<float> cGlobal;
            cblas3::ResolveGemmOperands<MM, TRANS_MODE>(
                r, t, leftBase, paBase, outBase, aGlobal, bGlobal, cGlobal);

            mm.SetSingleShape(
                static_cast<int>(r.rowCount), static_cast<int>(r.colCount), static_cast<int>(t.kCount));
            mm.SetTensorA(aGlobal, TRANS_MODE == CBLAS3_GEMM_TRANS_LEFT);
            mm.SetTensorB(bGlobal, TRANS_MODE == CBLAS3_GEMM_TRANS_RIGHT);
            mm.IterateAll(cGlobal, t.enAtomic);
        }
    }

    mm.End();
}


// ============================================================================
//  Skinny-N Long-K Helpers
// ============================================================================
__aicore__ inline void MapPairIdxToRowCol(uint32_t pairIdx, uint32_t n, bool isUpper, uint32_t& row, uint32_t& col)
{
    uint32_t rem = pairIdx;
    col = 0U;
    while (col < n) {
        const uint32_t colLen = isUpper ? (col + 1U) : (n - col);
        if (rem < colLen) {
            break;
        }
        rem -= colLen;
        ++col;
    }
    row = isUpper ? rem : (col + rem);
}

__aicore__ inline void StoreSingleComplexScalar(
    const GlobalTensor<float>& cGm, uint64_t cOff, const LocalTensor<float>& cScalarBuf, float pr, float pi,
    const CsyrkxDirectTilingData& t)
{
    float outRe = 0.0F;
    float outIm = 0.0F;
    if (t.alphaRe != 0.0F) {
        outRe += t.alphaRe * pr;
        outIm += t.alphaRe * pi;
    }
    if (t.alphaIm != 0.0F) {
        outRe -= t.alphaIm * pi;
        outIm += t.alphaIm * pr;
    }

    if (t.isBetaZero == 0U) {
        DataCopyPadExtParams<float> padParams{false, 0U, 0U, 0.0F};
        DataCopyExtParams cParams{1U, cblas3::COMPLEX_ELENUM * static_cast<uint32_t>(sizeof(float)), 0U, 0U, 0U};
        DataCopyPad(cScalarBuf, cGm[cOff], cParams, padParams);
        SetFlag<HardEvent::MTE2_S>(EVENT_ID1);
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID1);

        const float oldRe = cScalarBuf.GetValue(0U);
        const float oldIm = cScalarBuf.GetValue(1U);
        if (t.betaRe != 0.0F) {
            outRe += t.betaRe * oldRe;
            outIm += t.betaRe * oldIm;
        }
        if (t.betaIm != 0.0F) {
            outRe -= t.betaIm * oldIm;
            outIm += t.betaIm * oldRe;
        }
    }

    cScalarBuf.SetValue(0U, outRe);
    cScalarBuf.SetValue(1U, outIm);
    SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);

    DataCopyExtParams outParams{1U, cblas3::COMPLEX_ELENUM * static_cast<uint32_t>(sizeof(float)), 0U, 0U, 0U};
    DataCopyPad(cGm[cOff], cScalarBuf, outParams);
    SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
}

struct Phase0GmHandles {
    GlobalTensor<float> aGm;
    GlobalTensor<float> bGm;
    GlobalTensor<float> paGm;
    GlobalTensor<float> qbGm;
    GlobalTensor<float> rbGm;
};

__aicore__ inline void BindPhase0Gm(
    Phase0GmHandles& gm, GM_ADDR a, GM_ADDR b, GM_ADDR pa, GM_ADDR qb, GM_ADDR rb)
{
    gm.aGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(a));
    gm.bGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(b));
    gm.paGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(pa));
    gm.qbGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(qb));
    gm.rbGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(rb));
}

__aicore__ inline void DrainCombineSlots(bool (&vWaitMte3)[2], bool (&vUsedForMte2)[2])
{
    for (uint32_t s = 0U; s < 2U; ++s) {
        if (vWaitMte3[s]) {
            WaitFlag<HardEvent::MTE3_V>(s == 0U ? EVENT_ID0 : EVENT_ID1);
        }
        if (vUsedForMte2[s]) {
            WaitFlag<HardEvent::V_MTE2>(s == 0U ? EVENT_ID0 : EVENT_ID1);
        }
    }
}

__aicore__ inline void LoadTransPackRawTile(
    const LocalTensor<float>& raw, const GlobalTensor<float>& inGm, uint32_t col0, uint32_t validCols,
    uint32_t padCols, uint32_t k0, uint32_t kLen, uint32_t ld, uint32_t rawStride)
{
    if (validCols < padCols) {
        Duplicate(raw[validCols * rawStride], 0.0F, (padCols - validCols) * rawStride);
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
    }
    if (validCols == 0U) {
        return;
    }
    const uint32_t rightPad = rawStride - kLen * cblas3::COMPLEX_ELENUM;
    DataCopyPadExtParams<float> padP{rightPad > 0U, 0U, static_cast<uint8_t>(rightPad), 0.0F};
    const uint32_t blockBytes = kLen * cblas3::COMPLEX_ELENUM * static_cast<uint32_t>(sizeof(float));
    const uint64_t gapBytes = static_cast<uint64_t>(ld - kLen) * cblas3::COMPLEX_ELENUM * sizeof(float);
    const uint64_t baseOff = (static_cast<uint64_t>(col0) * ld + k0) * cblas3::COMPLEX_ELENUM;
    if (validCols > 1U && gapBytes <= MAX_2D_SRC_STRIDE) {
        DataCopyExtParams inP{
            static_cast<uint16_t>(validCols), blockBytes, static_cast<uint32_t>(gapBytes), 0U, 0U};
        DataCopyPad(raw, inGm[baseOff], inP, padP);
    } else {
        DataCopyExtParams inP{1U, blockBytes, 0U, 0U, 0U};
        for (uint32_t c = 0U; c < validCols; ++c) {
            const uint64_t off = (static_cast<uint64_t>(col0 + c) * ld + k0) * cblas3::COMPLEX_ELENUM;
            DataCopyPad(raw[c * rawStride], inGm[off], inP, padP);
        }
    }
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
}
} // namespace csyrkx_arch22
