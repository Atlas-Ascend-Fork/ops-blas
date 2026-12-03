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
namespace cherk_onchip {
using namespace AscendC;
constexpr uint32_t TILE = CGEMM_FUSED_TILE;
constexpr uint32_t PLANE = cgemm_fused::Storage<TILE>::PLANE;
constexpr uint32_t LANES = CGEMM_VECTOR_BYTES / sizeof(float);
__simd_vf__ inline void Combine(__ubuf__ float* planes, uint32_t rows, bool inspect)
{
    namespace V = AscendC::MicroAPI;
    auto all = V::CreateMask<float, V::MaskPattern::ALL>();
    V::RegTensor<uint32_t> largest, bits, exponent;
    V::Duplicate(largest, uint32_t(0));
    V::Duplicate(exponent, uint32_t(0x7f800000));
    for (uint32_t i = 0; i < rows * TILE; i += LANES) {
        V::RegTensor<float> x, y, z, re, im, lo, hi;
        V::LoadAlign(x, planes + i);
        V::LoadAlign(y, planes + PLANE + i);
        V::LoadAlign(z, planes + 2 * PLANE + i);
        V::Add(re, x, y, all);
        V::Sub(im, z, x, all);
        V::Add(im, im, y, all);
        if (inspect) {
            V::And(bits, reinterpret_cast<V::RegTensor<uint32_t>&>(im), exponent, all);
            V::Max(largest, largest, bits, all);
        }
        V::Interleave(lo, hi, re, im);
        V::StoreAlign(planes + 4 * PLANE + 2 * i, lo, all);
        V::StoreAlign(planes + 4 * PLANE + 2 * i + LANES, hi, all);
    }
    if (inspect) {
        V::Reduce<V::ReduceType::MAX>(largest, largest, all);
        V::StoreAlign(reinterpret_cast<__ubuf__ uint32_t*>(planes + 3 * PLANE), largest, all);
    }
}
// Pack each lower diagonal row at an aligned UB address before the ragged DMA.
__simd_vf__ inline void AlignLower(__ubuf__ float* ub, uint32_t first, uint32_t rows, uint32_t cols)
{
    namespace V = AscendC::MicroAPI;
    V::RegTensor<uint32_t> index;
    V::Arange(reinterpret_cast<V::RegTensor<int32_t>&>(index), int32_t(0));
    for (uint32_t r = 0; r < rows; ++r) {
        const uint32_t diag = first + r;
        if (diag >= cols)
            continue;
        uint32_t count = 2 * (cols - diag);
        for (uint32_t i = 0; i < 2 * (cols - diag); i += LANES) {
            auto mask = V::UpdateMask<float>(count);
            V::RegTensor<float> values;
            V::Gather(values, ub + 4 * PLANE + 2 * (r * TILE + diag) + i, index, mask);
            V::StoreAlign(ub + 2 * r * TILE + i, values, mask);
        }
    }
}
__aicore__ inline void RepairImaginary(
    GM_ADDR a, const CgemmOnchipTilingData& orig, const GemmTilingData& t, const cgemm_fused::TileShape& s,
    LocalTensor<float>& ub, uint32_t first, uint32_t rows)
{
    GlobalTensor<float> data;
    data.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(a));
    for (uint32_t j = 0; j < rows; ++j)
        for (uint32_t i = 0; i < s.cols; ++i) {
            // C is column-major: i advances the logical row.
            const uint32_t row = s.col + i;
            const uint32_t col = s.row + first + j;
            const uint32_t cell = 4 * PLANE + 2 * (j * TILE + i) + 1;
            if (row == col || __builtin_isfinite(ub.GetValue(cell)))
                continue;
            float im = 0;
            for (uint32_t l = 0; l < t.k; ++l) {
                const uint32_t x = 2 * (l * orig.lda + row);
                const uint32_t y = 2 * (l * orig.lda + col);
                volatile float ir = data.GetValue(x + 1) * data.GetValue(y);
                volatile float ri = data.GetValue(x) * data.GetValue(y + 1);
                im += ir - ri;
            }
            ub.SetValue(cell, im);
        }
}

__aicore__ inline void Consume(
    GM_ADDR a, GM_ADDR c, const CgemmOnchipTilingData& orig, const GemmTilingData& t, const cgemm_fused::TileShape& s,
    uint32_t stage, bool upper)
{
    CrossCoreWaitFlag<cgemm_fused::SYNC_MODE, PIPE_MTE3>(cgemm_fused::READY_FLAG + stage);
    SetFlag<HardEvent::MTE3_V>(0);
    WaitFlag<HardEvent::MTE3_V>(0);
    LocalTensor<float> ub(TPosition::VECCALC, stage * cgemm_fused::Storage<TILE>::UB_STAGE_BYTES, 6 * PLANE);
    auto ptr = reinterpret_cast<__ubuf__ float*>(ub.GetPhyAddr());
    const uint32_t half = s.paddedRows / 2;
    const uint32_t first = GetSubBlockIdx() * half;
    uint32_t rows = first < s.rows ? Min<uint32_t>(half, s.rows - first) : 0;
    asc_vf_call<Combine>(ptr, half, !orig.transA);
    if (!orig.transA && cgemm_fused::OutputNeedsRepair<TILE>(ub, rows)) {
        RepairImaginary(a, orig, t, s, ub, first, rows);
        PipeBarrier<PIPE_ALL>();
    }
    SetFlag<HardEvent::V_MTE3>(0);
    WaitFlag<HardEvent::V_MTE3>(0);
    if (s.row == s.col && rows) {
        if (!upper)
            asc_vf_call<AlignLower>(ptr, first, rows, s.cols);
        SetFlag<HardEvent::V_S>(0);
        WaitFlag<HardEvent::V_S>(0);
        for (uint32_t j = 0; j < rows; ++j)
            ub.SetValue((upper ? 4 * PLANE + 2 * (j * TILE + first + j) : 2 * j * TILE) + 1, 0.0f);
        SetFlag<HardEvent::S_MTE3>(0);
        WaitFlag<HardEvent::S_MTE3>(0);
        GlobalTensor<float> output;
        output.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(c));
        for (uint32_t j = 0; j < rows; ++j) {
            const uint32_t col = s.row + first + j;
            const uint32_t skip = upper ? 0 : first + j;
            const uint32_t count = upper ? Min<uint32_t>(s.cols, first + j + 1) : s.cols - skip;
            DataCopyPad(
                output[2 * (col * t.ldc + s.col + skip)], ub[(upper ? 4 * PLANE : 0) + 2 * j * TILE],
                DataCopyExtParams{1, 8 * count, 0, 0, 0});
        }
    } else if (rows)
        cgemm_fused::StoreConsumedPart<TILE, false>(c, t, s, ub, true, first, rows, nullptr);
    CrossCoreSetFlag<cgemm_fused::SYNC_MODE, PIPE_MTE3>(cgemm_fused::FREE_FLAG + stage);
}
__aicore__ inline uint32_t OutputTile(uint32_t task, uint32_t tiles, uint32_t side, const GemmTilingData& t, bool upper)
{
    uint32_t tile;
    if (t.k <= 16 && side > 1) {
        // Distribute expensive diagonal stores across distinct cores, starting
        // with cores that have one fewer tile in the final wave.
        const uint32_t shift = tiles % t.usedCoreNum;
        const uint32_t rank = task >= shift ? task - shift : task + tiles - shift;
        if (rank < side)
            tile = rank * (side + 1);
        else {
            const uint32_t strict = CgemmTriangularProductTile(rank - side, side - 1, upper ? 2 : 1);
            tile = (strict / (side - 1) + uint32_t(upper)) * side + strict % (side - 1) + uint32_t(!upper);
        }
    } else {
        tile = CgemmTriangularProductTile(task, side, upper ? 2 : 1);
    }
    return tile;
}
template <bool Left, bool Right>
__aicore__ inline void Run(GM_ADDR a, GM_ADDR c, GM_ADDR w, const CgemmOnchipTilingData& orig, bool upper)
{
    GemmTilingData t{};
    t.m = t.n = orig.n;
    t.k = orig.k;
    t.ldc = orig.ldc;
    t.lda = t.ldb = orig.transA ? orig.k : orig.n;
    t.usedCoreNum = GetBlockNum();
    uint32_t block = GetBlockIdx();
    if ASCEND_IS_AIC {
        SetFlag<HardEvent::FIX_M>(0);
    }
    if ASCEND_IS_AIV {
        block /= GetTaskRation();
        for (uint32_t stage = 0; stage < cgemm_fused::Storage<TILE>::STAGES; ++stage)
            CrossCoreSetFlag<cgemm_fused::SYNC_MODE, PIPE_MTE3>(cgemm_fused::FREE_FLAG + stage);
    }
    const uint32_t side = CeilDiv<uint32_t>(t.n, TILE), tiles = side * (side + 1) / 2;
    const uint32_t bytes = RoundUp<uint32_t>(t.n * t.k, 128) * sizeof(float);
    for (uint32_t task = block, iter = 0; task < tiles; task += t.usedCoreNum, ++iter) {
        const uint32_t tile = OutputTile(task, tiles, side, t, upper);
        auto s = cgemm_fused::Shape<TILE>(t, tile);
        uint32_t stage = iter % cgemm_fused::Storage<TILE>::STAGES;
        if ASCEND_IS_AIC {
            cgemm_fused::ComputePart<TILE, Left, Right>(
                w, w + bytes, w, w + bytes, w + 2 * bytes, w + 3 * bytes, t, s, 0, t.k, stage);
        }
        if ASCEND_IS_AIV {
            Consume(a, c, orig, t, s, stage, upper);
        }
    }
    if ASCEND_IS_AIC {
        WaitFlag<HardEvent::FIX_M>(0);
        for (uint32_t stage = 0; stage < cgemm_fused::Storage<TILE>::STAGES; ++stage) {
            CrossCoreWaitFlag<cgemm_fused::SYNC_MODE, PIPE_FIX>(cgemm_fused::FREE_FLAG + stage);
            CrossCoreWaitFlag<cgemm_fused::SYNC_MODE, PIPE_FIX>(
                cgemm_fused::FREE_FLAG + stage + cgemm_fused::PEER_OFFSET);
        }
    }
}
constexpr uint32_t PACK_SIZE = 512;
__simd_vf__ inline void PackVector(__ubuf__ float* ub, uint32_t count, float sign)
{
    namespace V = AscendC::MicroAPI;
    auto all = V::CreateMask<float, V::MaskPattern::ALL>();
    for (uint32_t i = 0; i < count; i += LANES) {
        V::RegTensor<float> r, im, plus, minus;
        V::LoadAlign<float, V::LoadDist::DIST_DINTLV_B32>(r, im, ub + 2 * i);
        V::Muls(im, im, sign, all);
        V::Add(plus, r, im, all);
        V::Sub(minus, r, im, all);
        V::StoreAlign(ub + 2 * PACK_SIZE + i, r, all);
        V::StoreAlign(ub + 3 * PACK_SIZE + i, im, all);
        V::StoreAlign(ub + 4 * PACK_SIZE + i, plus, all);
        V::StoreAlign(ub + 5 * PACK_SIZE + i, minus, all);
    }
}
__aicore__ inline void PackAndSynchronize(GM_ADDR a, GM_ADDR w, const CgemmOnchipTilingData& t)
{
    constexpr uint16_t done = 3;
    constexpr uint16_t paired = 4;
    if ASCEND_IS_AIV {
        GlobalTensor<float> src, dst;
        src.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(a));
        dst.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(w));
        LocalTensor<float> ub(TPosition::VECCALC, 0, 6 * PACK_SIZE);
        const uint32_t total = t.n * t.k, plane = RoundUp<uint32_t>(total, 128),
                       cores = GetTaskRation() * GetBlockNum();
        const uint32_t chunk = Min<uint32_t>(PACK_SIZE, RoundUp<uint32_t>(CeilDiv<uint32_t>(total, cores), LANES));
        for (uint32_t base = chunk * GetBlockIdx(); base < total; base += chunk * cores) {
            uint32_t n = Min<uint32_t>(chunk, total - base);
            DataCopyPad(
                ub, src[2 * base], DataCopyExtParams{1, 8 * n, 0, 0, 0}, DataCopyPadExtParams<float>{false, 0, 0, 0});
            SetFlag<HardEvent::MTE2_V>(0);
            WaitFlag<HardEvent::MTE2_V>(0);
            asc_vf_call<PackVector>(reinterpret_cast<__ubuf__ float*>(ub.GetPhyAddr()), n, t.transA ? -1.f : 1.f);
            SetFlag<HardEvent::V_MTE3>(0);
            WaitFlag<HardEvent::V_MTE3>(0);
            for (uint32_t j = 0; j < 4; ++j)
                DataCopyPad(dst[j * plane + base], ub[(2 + j) * PACK_SIZE], DataCopyExtParams{1, n * 4, 0, 0, 0});
            PipeBarrier<PIPE_ALL>();
        }
        CrossCoreSetFlag<0, PIPE_MTE3>(done);
        CrossCoreWaitFlag<0>(done);
        CrossCoreSetFlag<cgemm_fused::SYNC_MODE, PIPE_MTE3>(paired);
    }
    if ASCEND_IS_AIC {
        CrossCoreWaitFlag<cgemm_fused::SYNC_MODE, PIPE_MTE2>(paired);
        CrossCoreWaitFlag<cgemm_fused::SYNC_MODE, PIPE_MTE2>(paired + cgemm_fused::PEER_OFFSET);
    }
}

extern "C" __global__ __aicore__ void cherk3m_onchip_kernel(
    GM_ADDR a, GM_ADDR c, GM_ADDR packed, CgemmOnchipTilingData t, bool upper)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    InitSocState();
    if (t.k <= 16)
        PackAndSynchronize(a, packed, t);
    if ASCEND_IS_AIC {
        SetHF32Mode(HF32Mode::DISABLE);
    }
    if (t.transB)
        Run<true, false>(a, c, packed, t, upper);
    else
        Run<false, true>(a, c, packed, t, upper);
}
} // namespace cherk_onchip
void Cherk3mOnchip(
    uint32_t blocks, void* stream, GM_ADDR a, GM_ADDR c, GM_ADDR packed, const CgemmOnchipTilingData& t, bool upper)
{
    cherk_onchip::cherk3m_onchip_kernel<<<blocks, nullptr, stream>>>(a, c, packed, t, upper);
}
