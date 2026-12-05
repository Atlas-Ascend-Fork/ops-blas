/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "common/helper/devkit_version_compat.h"
#include "acl/acl.h"
#if ASC_DEVKIT_GE_9_1
#include "gemm/arch35/cgemm_kernel_common.h"

namespace csyrk_ex_onchip {
using namespace AscendC;

constexpr uint16_t SYRK_SYNC_MODE = 4;
constexpr uint16_t SYRK_FREE_FLAG = 6;
constexpr uint16_t SYRK_READY_FLAG = SYRK_FREE_FLAG + CGEMM_OUTPUT_STAGES;
constexpr uint16_t SYRK_PEER_OFFSET = 16;
constexpr uint32_t TILE = CGEMM_FUSED_TILE;
constexpr uint32_t CUBE_FRAC = CGEMM_CUBE_FRACTAL;
constexpr uint32_t HALF_TILE = TILE / 2U;
constexpr uint32_t PLANE = HALF_TILE * TILE;
constexpr uint32_t PLANE_BYTES = PLANE * sizeof(float);
constexpr uint32_t UB_STAGE_BYTES = 6U * PLANE_BYTES;
constexpr uint32_t STAGES =
    (CGEMM_UB_WORKSPACE_BYTES / UB_STAGE_BYTES >= CGEMM_OUTPUT_STAGES) ? CGEMM_OUTPUT_STAGES : 1U;
constexpr uint32_t INNER_K = CGEMM_HALF_L0_FLOAT_ELEMENTS / TILE;
constexpr uint32_t INPUT_PLANES = 6U;
constexpr uint32_t PANEL_K =
    (CGEMM_L1_BYTES / (CGEMM_L1_PING_PONG_STAGES * INPUT_PLANES * TILE * sizeof(float))) / INNER_K * INNER_K;
constexpr uint32_t LANES = CGEMM_VECTOR_BYTES / sizeof(float);
constexpr uint32_t PACK_SIZE = 512U;
constexpr FixpipeConfig UB_ROW_MAJOR = {CO2Layout::ROW_MAJOR, true};

struct SyrkTile {
    uint32_t row;
    uint32_t col;
    uint32_t rows;
    uint32_t cols;
    uint32_t padRows;
};

__aicore__ inline uint32_t SyrkTriTileIdx(uint32_t task, uint32_t side, bool upper)
{
    uint32_t lo = 0U;
    uint32_t hi = side;
    while (lo + 1U < hi) {
        const uint32_t mid = (lo + hi) >> 1U;
        if (static_cast<uint64_t>(mid) * (mid + 1U) / 2ULL <= task) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    const uint32_t rem = task - static_cast<uint32_t>(static_cast<uint64_t>(lo) * (lo + 1U) / 2ULL);
    return upper ? (lo * side + rem) : (rem * side + lo);
}

__aicore__ inline SyrkTile MakeSyrkTile(uint32_t n, uint32_t tileIdx)
{
    const uint32_t colsPerRow = CeilDiv<uint32_t>(n, TILE);
    const uint32_t r0 = (tileIdx / colsPerRow) * TILE;
    const uint32_t c0 = (tileIdx % colsPerRow) * TILE;
    const uint32_t rCnt = Min<uint32_t>(TILE, n - r0);
    const uint32_t cCnt = Min<uint32_t>(TILE, n - c0);
    return SyrkTile{r0, c0, rCnt, cCnt, RoundUp<uint32_t>(rCnt, CUBE_FRAC)};
}

__aicore__ inline void CopyNdToL1(
    const GlobalTensor<float>& gm, const LocalTensor<float>& l1, uint64_t off, uint32_t nVal, uint32_t dVal,
    uint32_t ld)
{
    Nd2NzParams p{};
    p.ndNum = 1U;
    p.nValue = nVal;
    p.dValue = dVal;
    p.srcNdMatrixStride = 1U;
    p.srcDValue = ld;
    p.dstNzC0Stride = RoundUp<uint32_t>(nVal, CUBE_FRAC);
    p.dstNzNStride = 1U;
    p.dstNzMatrixStride = 1U;
    DataCopy(l1, gm[off], p);
}

template <bool TransLeft>
__aicore__ inline void LoadSyrkL1Panel(
    GM_ADDR packed, uint32_t planeBytes, uint32_t ld, const SyrkTile& s, uint32_t kStart, uint32_t kLen, uint32_t stage)
{
    constexpr uint32_t ELEMS = TILE * PANEL_K;
    constexpr uint32_t PBYTES = ELEMS * sizeof(float);
    const uint32_t l1Base = stage * INPUT_PLANES * PBYTES;
    WaitFlag<HardEvent::MTE1_MTE2>(stage);
    const uint64_t leftOff =
        TransLeft ? (s.row + static_cast<uint64_t>(kStart) * ld) : (static_cast<uint64_t>(s.row) * ld + kStart);
    const uint64_t rightOff =
        (!TransLeft) ? (static_cast<uint64_t>(s.col) * ld + kStart) : (s.col + static_cast<uint64_t>(kStart) * ld);
    for (uint32_t p = 0U; p < 3U; ++p) {
        GlobalTensor<float> gPlane;
        gPlane.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(packed + p * planeBytes));
        LocalTensor<float> lLeft(TPosition::A1, l1Base + p * PBYTES, ELEMS);
        LocalTensor<float> lRight(TPosition::A1, l1Base + (p + 3U) * PBYTES, ELEMS);
        if constexpr (TransLeft) {
            CopyNdToL1(gPlane, lLeft, leftOff, kLen, s.rows, ld);
            CopyNdToL1(gPlane, lRight, rightOff, kLen, s.cols, ld);
        } else {
            CopyNdToL1(gPlane, lLeft, leftOff, s.rows, kLen, ld);
            CopyNdToL1(gPlane, lRight, rightOff, s.cols, kLen, ld);
        }
    }
    SetFlag<HardEvent::MTE2_MTE1>(stage);
}

template <bool TransLeft>
__aicore__ inline void LoadSyrkL0(
    const LocalTensor<float>& a2, const LocalTensor<float>& b2, const LocalTensor<float>& a1,
    const LocalTensor<float>& b1, const SyrkTile& s, uint32_t kLen, uint32_t kCnt)
{
    LoadData2DParamsV2 pa{};
    LoadData2DParamsV2 pb{};
    if constexpr (TransLeft) {
        pa.mStep = CeilDiv<uint32_t>(kCnt, CUBE_FRAC);
        pa.kStep = RoundUp<uint32_t>(CeilDiv<uint32_t>(s.rows, GEMM_FP32_C0), 2U);
        pa.srcStride = CeilDiv<uint32_t>(kLen, CUBE_FRAC);
        pa.dstStride = CeilDiv<uint32_t>(s.rows, CUBE_FRAC);
        pa.ifTranspose = true;
        pb.mStep = CeilDiv<uint32_t>(kCnt, CUBE_FRAC);
        pb.kStep = CeilDiv<uint32_t>(s.cols, CUBE_FRAC) * 2U;
        pb.srcStride = CeilDiv<uint32_t>(kLen, CUBE_FRAC);
        pb.dstStride = pb.kStep >> 1U;
        pb.ifTranspose = true;
    } else {
        pa.mStep = CeilDiv<uint32_t>(s.rows, CUBE_FRAC);
        pa.kStep = CeilDiv<uint32_t>(kCnt, GEMM_FP32_C0);
        pa.srcStride = pa.mStep;
        pa.dstStride = pa.mStep;
        pa.ifTranspose = false;
        pb.mStep = CeilDiv<uint32_t>(s.cols, CUBE_FRAC);
        pb.kStep = CeilDiv<uint32_t>(kCnt, GEMM_FP32_C0);
        pb.srcStride = pb.mStep;
        pb.dstStride = pb.mStep;
        pb.ifTranspose = false;
    }
    LoadData<float>(a2, a1, pa);
    LoadData<float>(b2, b1, pb);
}

template <bool TransLeft>
__aicore__ inline void MultiplySyrkL1Panel(
    const SyrkTile& s, uint32_t kLen, bool isFirst, uint32_t& seq, uint32_t stage)
{
    constexpr uint32_t ELEMS = TILE * PANEL_K;
    const uint32_t l1Base = stage * INPUT_PLANES * ELEMS * sizeof(float);
    for (uint32_t inner = 0U; inner < kLen; inner += INNER_K) {
        const uint32_t kCnt = Min<uint32_t>(INNER_K, kLen - inner);
        const uint32_t offA = TransLeft ? (inner * GEMM_FP32_C0) : (inner * s.padRows);
        const uint32_t offB = (!TransLeft) ? (inner * RoundUp<uint32_t>(s.cols, CUBE_FRAC)) : (inner * GEMM_FP32_C0);
        for (uint32_t p = 0U; p < 3U; ++p, ++seq) {
            LocalTensor<float> a1(TPosition::A1, l1Base + p * ELEMS * sizeof(float), ELEMS);
            LocalTensor<float> b1(TPosition::A1, l1Base + (p + 3U) * ELEMS * sizeof(float), ELEMS);
            const uint32_t slot = seq % CGEMM_OUTPUT_STAGES;
            const uint32_t l0Base = slot * CGEMM_HALF_L0_FLOAT_ELEMENTS * sizeof(float);
            WaitFlag<HardEvent::M_MTE1>(slot);
            LocalTensor<float> a2(TPosition::A2, l0Base, TILE * INNER_K);
            LocalTensor<float> b2(TPosition::B2, l0Base, TILE * INNER_K);
            LoadSyrkL0<TransLeft>(a2, b2, a1[offA], b1[offB], s, kLen, kCnt);
            SetFlag<HardEvent::MTE1_M>(slot);
            WaitFlag<HardEvent::MTE1_M>(slot);
            LocalTensor<float> acc(TPosition::CO1, p * TILE * TILE * sizeof(float), TILE * TILE);
            if (isFirst && inner == 0U && p == 0U) {
                WaitFlag<HardEvent::FIX_M>(0);
            }
            MmadParams mp{};
            mp.m = s.padRows;
            mp.n = s.cols;
            mp.k = kCnt;
            mp.cmatrixInitVal = (isFirst && inner == 0U);
            mp.disableGemv = true;
            Mmad(acc, a2, b2, mp);
            SetFlag<HardEvent::M_MTE1>(slot);
        }
    }
    SetFlag<HardEvent::MTE1_MTE2>(stage);
}

__aicore__ inline void PublishSyrkTile(const SyrkTile& s, uint32_t outStage)
{
    SetFlag<HardEvent::M_FIX>(0);
    WaitFlag<HardEvent::M_FIX>(0);
    CrossCoreWaitFlag<SYRK_SYNC_MODE, PIPE_FIX>(SYRK_FREE_FLAG + outStage);
    CrossCoreWaitFlag<SYRK_SYNC_MODE, PIPE_FIX>(SYRK_FREE_FLAG + outStage + SYRK_PEER_OFFSET);
    FixpipeParamsC310<CO2Layout::ROW_MAJOR> fp{};
    fp.nSize = RoundUp<uint32_t>(s.cols, CUBE_FRAC);
    fp.mSize = s.padRows;
    fp.dstStride = TILE;
    fp.srcStride = s.padRows;
    fp.quantPre = QuantMode_t::NoQuant;
    fp.dualDstCtl = 1U;
    for (uint32_t p = 0U; p < 3U; ++p) {
        LocalTensor<float> acc(TPosition::CO1, p * TILE * TILE * sizeof(float), TILE * TILE);
        LocalTensor<float> out(TPosition::VECCALC, outStage * UB_STAGE_BYTES + p * PLANE_BYTES, PLANE);
        Fixpipe<float, float, UB_ROW_MAJOR>(out, acc, fp);
    }
    SetFlag<HardEvent::FIX_M>(0);
    CrossCoreSetFlag<SYRK_SYNC_MODE, PIPE_FIX>(SYRK_READY_FLAG + outStage);
    CrossCoreSetFlag<SYRK_SYNC_MODE, PIPE_FIX>(SYRK_READY_FLAG + outStage + SYRK_PEER_OFFSET);
}

template <bool TransLeft>
__aicore__ inline void ComputeSyrkTile(
    GM_ADDR packed, uint32_t planeBytes, uint32_t kTotal, uint32_t ld, const SyrkTile& s, uint32_t outStage)
{
    SetFlag<HardEvent::M_MTE1>(0);
    SetFlag<HardEvent::M_MTE1>(1);
    SetFlag<HardEvent::MTE1_MTE2>(0);
    SetFlag<HardEvent::MTE1_MTE2>(1);
    uint32_t seq = 0U;
    LoadSyrkL1Panel<TransLeft>(packed, planeBytes, ld, s, 0U, Min<uint32_t>(PANEL_K, kTotal), 0U);
    for (uint32_t k = 0U, st = 0U; k < kTotal; k += PANEL_K, st ^= 1U) {
        WaitFlag<HardEvent::MTE2_MTE1>(st);
        const uint32_t nextK = k + PANEL_K;
        if (nextK < kTotal) {
            const uint32_t nextLen = Min<uint32_t>(PANEL_K, kTotal - nextK);
            LoadSyrkL1Panel<TransLeft>(packed, planeBytes, ld, s, nextK, nextLen, st ^ 1U);
        }
        MultiplySyrkL1Panel<TransLeft>(s, Min<uint32_t>(PANEL_K, kTotal - k), k == 0U, seq, st);
    }
    WaitFlag<HardEvent::M_MTE1>(0);
    WaitFlag<HardEvent::M_MTE1>(1);
    WaitFlag<HardEvent::MTE1_MTE2>(0);
    WaitFlag<HardEvent::MTE1_MTE2>(1);
    PublishSyrkTile(s, outStage);
}

// Symmetric 3M combine:
//   P0 = R*R^T, P1 = I*I^T, P2 = (R+I)*(R+I)^T
//   re = P0 - P1, im = P2 - P0 - P1  (diagonal imag preserved, NOT zeroed!)
__simd_vf__ inline void Combine(__ubuf__ float* planes, uint32_t rows)
{
    namespace V = AscendC::MicroAPI;
    auto all = V::CreateMask<float, V::MaskPattern::ALL>();
    for (uint32_t i = 0U; i < rows * TILE; i += LANES) {
        V::RegTensor<float> x, y, z, re, im, lo, hi;
        V::LoadAlign(x, planes + i);
        V::LoadAlign(y, planes + PLANE + i);
        V::LoadAlign(z, planes + 2U * PLANE + i);
        V::Sub(re, x, y, all);
        V::Sub(im, z, x, all);
        V::Sub(im, im, y, all);
        V::Interleave(lo, hi, re, im);
        V::StoreAlign(planes + 4U * PLANE + 2U * i, lo, all);
        V::StoreAlign(planes + 4U * PLANE + 2U * i + LANES, hi, all);
    }
}

__simd_vf__ inline void AlignLower(__ubuf__ float* ub, uint32_t first, uint32_t rows, uint32_t cols)
{
    namespace V = AscendC::MicroAPI;
    V::RegTensor<uint32_t> index;
    V::Arange(reinterpret_cast<V::RegTensor<int32_t>&>(index), int32_t(0));
    for (uint32_t r = 0U; r < rows; ++r) {
        const uint32_t diag = first + r;
        if (diag >= cols) {
            continue;
        }
        uint32_t count = 2U * (cols - diag);
        for (uint32_t i = 0U; i < 2U * (cols - diag); i += LANES) {
            auto mask = V::UpdateMask<float>(count);
            V::RegTensor<float> values;
            V::Gather(values, ub + 4U * PLANE + 2U * (r * TILE + diag) + i, index, mask);
            V::StoreAlign(ub + 2U * r * TILE + i, values, mask);
        }
    }
}

__aicore__ inline void StoreFullTile(
    GM_ADDR cAddr, uint32_t ldc, const SyrkTile& s, const LocalTensor<float>& ub, uint32_t first, uint32_t rows)
{
    GlobalTensor<float> out;
    out.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(cAddr));
    const uint32_t rowBytes = 2U * TILE * sizeof(float);
    const uint32_t copyBytes = 2U * s.cols * sizeof(float);
    const uint32_t srcGap = (rowBytes - RoundUp<uint32_t>(copyBytes, CGEMM_DATA_BLOCK_BYTES)) / CGEMM_DATA_BLOCK_BYTES;
    const uint32_t dstGap = 2U * (ldc - s.cols) * sizeof(float);
    const uint64_t off = 2ULL * (static_cast<uint64_t>(s.row + first) * ldc + s.col);
    const DataCopyExtParams ext{static_cast<uint16_t>(rows), copyBytes, srcGap, dstGap, 0U};
    DataCopyPad(out[off], ub[4U * PLANE], ext);
}

__aicore__ inline void ConsumeSyrkTile(GM_ADDR c, uint32_t ldc, const SyrkTile& s, uint32_t stage, bool upper)
{
    CrossCoreWaitFlag<SYRK_SYNC_MODE, PIPE_MTE3>(SYRK_READY_FLAG + stage);
    SetFlag<HardEvent::MTE3_V>(0);
    WaitFlag<HardEvent::MTE3_V>(0);
    LocalTensor<float> ub(TPosition::VECCALC, stage * UB_STAGE_BYTES, 6U * PLANE);
    auto* ptr = reinterpret_cast<__ubuf__ float*>(ub.GetPhyAddr());
    const uint32_t half = s.padRows / 2U;
    const uint32_t first = GetSubBlockIdx() * half;
    const uint32_t rows = (first < s.rows) ? Min<uint32_t>(half, s.rows - first) : 0U;
    asc_vf_call<Combine>(ptr, half);
    SetFlag<HardEvent::V_MTE3>(0);
    WaitFlag<HardEvent::V_MTE3>(0);
    if (s.row == s.col && rows > 0U) {
        if (!upper) {
            asc_vf_call<AlignLower>(ptr, first, rows, s.cols);
            SetFlag<HardEvent::V_MTE3>(0);
            WaitFlag<HardEvent::V_MTE3>(0);
        }
        GlobalTensor<float> output;
        output.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(c));
        for (uint32_t j = 0U; j < rows; ++j) {
            const uint32_t col = s.row + first + j;
            const uint32_t skip = upper ? 0U : (first + j);
            const uint32_t count = upper ? Min<uint32_t>(s.cols, first + j + 1U) : (s.cols - skip);
            DataCopyPad(
                output[2ULL * (static_cast<uint64_t>(col) * ldc + s.col + skip)],
                ub[(upper ? 4U * PLANE : 0U) + 2U * j * TILE], DataCopyExtParams{1U, 8U * count, 0U, 0U, 0U});
        }
    } else if (rows > 0U) {
        StoreFullTile(c, ldc, s, ub, first, rows);
    }
    CrossCoreSetFlag<SYRK_SYNC_MODE, PIPE_MTE3>(SYRK_FREE_FLAG + stage);
}

template <bool TransLeft>
__aicore__ inline void Run(GM_ADDR c, GM_ADDR packed, const CgemmOnchipTilingData& orig, bool upper)
{
    const uint32_t ld = orig.transA ? orig.k : orig.n;
    const uint32_t usedCores = GetBlockNum();
    uint32_t block = GetBlockIdx();
    if ASCEND_IS_AIC {
        SetFlag<HardEvent::FIX_M>(0);
    }
    if ASCEND_IS_AIV {
        block /= GetTaskRation();
        for (uint32_t st = 0U; st < STAGES; ++st) {
            CrossCoreSetFlag<SYRK_SYNC_MODE, PIPE_MTE3>(SYRK_FREE_FLAG + st);
        }
    }
    const uint32_t side = CeilDiv<uint32_t>(orig.n, TILE);
    const uint32_t tiles = side * (side + 1U) / 2U;
    const uint32_t planeBytes = RoundUp<uint32_t>(orig.n * orig.k, 128U) * sizeof(float);
    for (uint32_t task = block, iter = 0U; task < tiles; task += usedCores, ++iter) {
        const uint32_t tileIdx = SyrkTriTileIdx(task, side, upper);
        const SyrkTile s = MakeSyrkTile(orig.n, tileIdx);
        const uint32_t stage = iter % STAGES;
        if ASCEND_IS_AIC {
            ComputeSyrkTile<TransLeft>(packed, planeBytes, orig.k, ld, s, stage);
        }
        if ASCEND_IS_AIV {
            ConsumeSyrkTile(c, orig.ldc, s, stage, upper);
        }
    }
    if ASCEND_IS_AIC {
        WaitFlag<HardEvent::FIX_M>(0);
        for (uint32_t st = 0U; st < STAGES; ++st) {
            CrossCoreWaitFlag<SYRK_SYNC_MODE, PIPE_FIX>(SYRK_FREE_FLAG + st);
            CrossCoreWaitFlag<SYRK_SYNC_MODE, PIPE_FIX>(SYRK_FREE_FLAG + st + SYRK_PEER_OFFSET);
        }
    }
}

__simd_vf__ inline void PackVector(__ubuf__ float* ub, uint32_t count)
{
    namespace V = AscendC::MicroAPI;
    auto all = V::CreateMask<float, V::MaskPattern::ALL>();
    for (uint32_t i = 0U; i < count; i += LANES) {
        V::RegTensor<float> r, im, plus;
        V::LoadAlign<float, V::LoadDist::DIST_DINTLV_B32>(r, im, ub + 2U * i);
        V::Add(plus, r, im, all);
        V::StoreAlign(ub + 2U * PACK_SIZE + i, r, all);
        V::StoreAlign(ub + 3U * PACK_SIZE + i, im, all);
        V::StoreAlign(ub + 4U * PACK_SIZE + i, plus, all);
    }
}

__aicore__ inline void PackAndSynchronize(GM_ADDR a, GM_ADDR w, const CgemmOnchipTilingData& t)
{
    constexpr uint16_t done = 3U;
    constexpr uint16_t paired = 4U;
    if ASCEND_IS_AIV {
        GlobalTensor<float> src, dst;
        src.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(a));
        dst.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(w));
        LocalTensor<float> ub(TPosition::VECCALC, 0U, 5U * PACK_SIZE);
        const uint32_t total = t.n * t.k;
        const uint32_t plane = RoundUp<uint32_t>(total, 128U);
        const uint32_t cores = GetTaskRation() * GetBlockNum();
        const uint32_t chunk = Min<uint32_t>(PACK_SIZE, RoundUp<uint32_t>(CeilDiv<uint32_t>(total, cores), LANES));
        for (uint32_t base = chunk * GetBlockIdx(); base < total; base += chunk * cores) {
            uint32_t cnt = Min<uint32_t>(chunk, total - base);
            DataCopyPad(
                ub, src[2U * base], DataCopyExtParams{1U, 8U * cnt, 0U, 0U, 0U},
                DataCopyPadExtParams<float>{false, 0U, 0U, 0U});
            SetFlag<HardEvent::MTE2_V>(0);
            WaitFlag<HardEvent::MTE2_V>(0);
            asc_vf_call<PackVector>(reinterpret_cast<__ubuf__ float*>(ub.GetPhyAddr()), cnt);
            SetFlag<HardEvent::V_MTE3>(0);
            WaitFlag<HardEvent::V_MTE3>(0);
            for (uint32_t j = 0U; j < 3U; ++j) {
                const DataCopyExtParams outExt{1U, cnt * 4U, 0U, 0U, 0U};
                DataCopyPad(dst[j * plane + base], ub[(2U + j) * PACK_SIZE], outExt);
            }
            PipeBarrier<PIPE_ALL>();
        }
        CrossCoreSetFlag<0, PIPE_MTE3>(done);
        CrossCoreWaitFlag<0>(done);
        CrossCoreSetFlag<SYRK_SYNC_MODE, PIPE_MTE3>(paired);
    }
    if ASCEND_IS_AIC {
        CrossCoreWaitFlag<SYRK_SYNC_MODE, PIPE_MTE2>(paired);
        CrossCoreWaitFlag<SYRK_SYNC_MODE, PIPE_MTE2>(paired + SYRK_PEER_OFFSET);
    }
}

extern "C" __global__ __aicore__ void csyrk_ex_onchip_kernel(
    GM_ADDR a, GM_ADDR c, GM_ADDR packed, CgemmOnchipTilingData t, bool upper)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    InitSocState();
    if (t.k <= 16U) {
        PackAndSynchronize(a, packed, t);
    }
    if ASCEND_IS_AIC {
        SetHF32Mode(HF32Mode::DISABLE);
    }
    if (t.transB) {
        Run<true>(c, packed, t, upper);
    } else {
        Run<false>(c, packed, t, upper);
    }
}

} // namespace csyrk_ex_onchip

// issue #1788: 发射前预清线程残留错误并返回本次发射状态，host 据此判别
aclError CsyrkExOnchip(
    uint32_t blocks, void* stream, GM_ADDR a, GM_ADDR c, GM_ADDR packed, const CgemmOnchipTilingData& t, bool upper)
{
    (void)aclrtGetLastError(ACL_RT_THREAD_LEVEL);
    csyrk_ex_onchip::csyrk_ex_onchip_kernel<<<blocks, nullptr, stream>>>(a, c, packed, t, upper);
    return aclrtGetLastError(ACL_RT_THREAD_LEVEL);
}
#endif
