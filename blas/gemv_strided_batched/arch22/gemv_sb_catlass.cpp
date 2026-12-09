/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef K_MAX_SHAPE_DIM
#define K_MAX_SHAPE_DIM 0
#endif
#include "kernel_operator.h"
#include "catlass/catlass.hpp"
#include "catlass/arch/arch.hpp"
#include "catlass/gemm/block/block_mmad.hpp"
#include "catlass/gemm/dispatch_policy.hpp"
#include "catlass/gemm/gemm_type.hpp"
#include "catlass/layout/layout.hpp"
#include "catlass/gemv_coord.hpp"
#include "catlass/gemv/helper.hpp"
#include "catlass/gemv/tile/tile_copy.hpp"
#include "catlass/gemv/block/block_gemv.hpp"
#include "gemv_strided_batched_kernel.h"

namespace {
template <typename I, typename O, uint32_t rows>
__aicore__ inline void LongColumnMatrix(GM_ADDR a, GM_ADDR x, GM_ADDR y, const GemvStridedBatchedTilingData& t)
{
    using Row = Catlass::layout::RowMajor;
    using Col = Catlass::layout::ColumnMajor;
    using Policy = Catlass::Gemm::MmadAtlasA2Pingpong<true>;
    using Block = Catlass::Gemm::Block::BlockMmad<
        Policy, Catlass::GemmShape<16, rows, 288>, Catlass::GemmShape<16, rows, 96>, Catlass::Gemm::GemmType<I, Row>,
        Catlass::Gemm::GemmType<I, Col>, Catlass::Gemm::GemmType<O, Row>>;
    AscendC::SetHF32Mode(AscendC::HF32Mode::DISABLE);
    Catlass::Arch::Resource<Catlass::Arch::AtlasA2> resource;
    Block block(resource);
    const uint32_t groups = (t.n + rows - 1) / rows;
    const Row lhs(1, t.m, t.m);
    const Row dest(1, t.n, t.n);
    const Col rhs(t.m, t.n, t.lda);
    AscendC::GlobalTensor<I> left;
    AscendC::GlobalTensor<I> right;
    AscendC::GlobalTensor<O> out;
    left.SetGlobalBuffer(reinterpret_cast<__gm__ I*>(a));
    right.SetGlobalBuffer(reinterpret_cast<__gm__ I*>(x));
    out.SetGlobalBuffer(reinterpret_cast<__gm__ O*>(y));
    for (uint64_t job = AscendC::GetBlockIdx(); job < uint64_t(groups) * t.batchCount; job += AscendC::GetBlockNum()) {
        const uint32_t first = job % groups * rows;
        const uint32_t count = t.n - first < rows ? t.n - first : rows;
        const uint64_t b = job / groups;
        block(
            right[b * (t.vectorPitch ? t.vectorPitch : t.stridex)], lhs, left[b * t.strideA + uint64_t(first) * t.lda],
            rhs, out[b * t.stridey + first], dest, Catlass::GemmCoord(1, count, t.m));
    }
    AscendC::PipeBarrier<PIPE_ALL>();
}
} // namespace
extern "C" __global__ __aicore__ __cube__ void gemv_sb_catlass(
    GM_ADDR a, GM_ADDR x, GM_ADDR y, GemvStridedBatchedTilingData t)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    if (t.dtype == 0)
        LongColumnMatrix<half, half, 144>(a, x, y, t);
    else if (t.dtype == 2)
        LongColumnMatrix<half, float, 144>(a, x, y, t);
    else if (t.dtype == 3)
        LongColumnMatrix<bfloat16_t, bfloat16_t, 144>(a, x, y, t);
    else
        LongColumnMatrix<bfloat16_t, float, 144>(a, x, y, t);
}
void LaunchCatlassGemv(uint32_t blocks, void* stream, GM_ADDR a, GM_ADDR x, GM_ADDR y, GemvStridedBatchedTilingData t)
{
    gemv_sb_catlass<<<blocks, nullptr, stream>>>(a, x, y, t);
}

namespace {
struct BatchedTilesLayout {
    uint32_t micro;
    uint64_t lower;
    uint64_t upper;
};

static __aicore__ inline BatchedTilesLayout MakeBatchedTilesLayout(
    const GemvStridedBatchedTilingData& t, const uint32_t cols)
{
    const uint32_t micro = (cols + 15) / 16;
    const uint64_t units = uint64_t(micro) * t.batchCount;
    const uint64_t lower = units * AscendC::GetBlockIdx() / AscendC::GetBlockNum();
    const uint64_t upper = units * (AscendC::GetBlockIdx() + 1) / AscendC::GetBlockNum();
    return {micro, lower, upper};
}

struct BatchedTileWindow {
    uint64_t batch;
    uint32_t col;
    uint32_t count;
    uint32_t width;
};

static __aicore__ inline BatchedTileWindow MakeBatchedTileWindow(const BatchedTilesLayout& tile, uint64_t pos,
    uint32_t cols)
{
    const uint32_t group = pos % tile.micro;
    const uint32_t col = 16 * group;
    uint32_t count = tile.micro - group < 7 ? tile.micro - group : 7;
    if (tile.upper - pos < count) {
        count = tile.upper - pos;
    }
    const uint32_t width = cols - col < count * 16 ? cols - col : count * 16;
    return {pos / tile.micro, col, count, width};
}

template <typename I, typename O, typename Layout>
__aicore__ inline void BatchedTiles(GM_ADDR a, GM_ADDR x, GM_ADDR y, const GemvStridedBatchedTilingData& t)
{
    using namespace Catlass;
    using ArchTag = Arch::AtlasA2;
    using P = Gemm::MmadAtlasA2Preload<true, true>;
    using A = Gemm::GemmType<I, Layout>;
    using X = Gemm::GemmType<I, layout::VectorLayout>;
    using C = Gemm::GemmType<O, layout::RowMajor>;
    using Copy = Gemv::Tile::TileCopyGemvAic<ArchTag, A, X, C, void>;
    using Mmad = Gemm::Tile::TileMmad<ArchTag, X, A, void>;
    using Blk = Gemv::Block::BlockGemv<
        P, GemvShape<112, (sizeof(I) == 4 ? 512 : 1024)>, GemvShape<112, (sizeof(I) == 4 ? 64 : 128)>, A, X, C, void,
        Copy, Mmad>;
    AscendC::SetHF32Mode(AscendC::HF32Mode::DISABLE);
    Arch::Resource<ArchTag> resource;
    Blk blk(resource);
    const uint32_t k = t.trans ? t.m : t.n;
    const uint32_t cols = t.trans ? t.n : t.m;
    const Layout matrix(cols, k, t.lda);
    const layout::RowMajor dest(1, cols, cols);
    const layout::VectorLayout vec(k);
    AscendC::GlobalTensor<I> left;
    AscendC::GlobalTensor<I> right;
    AscendC::GlobalTensor<O> out;
    left.SetGlobalBuffer(reinterpret_cast<__gm__ I*>(x));
    right.SetGlobalBuffer(reinterpret_cast<__gm__ I*>(a));
    out.SetGlobalBuffer(reinterpret_cast<__gm__ O*>(y));
    const auto tileLayout = MakeBatchedTilesLayout(t, cols);
    uint32_t sequence = 0;
    for (uint32_t i = 0; i < Blk::L0C_TILE_NUM; ++i)
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>((event_t)i);
    for (uint64_t pos = tileLayout.lower; pos < tileLayout.upper; ++sequence) {
        const auto current = MakeBatchedTileWindow(tileLayout, pos, cols);
        const bool more = pos + current.count < tileLayout.upper;
        const auto next = more ? MakeBatchedTileWindow(tileLayout, pos + current.count, cols) : current;
        const uint64_t sx = t.vectorPitch ? t.vectorPitch : t.stridex;
        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>((event_t)(sequence % Blk::L0C_TILE_NUM));
        blk(left[current.batch * sx], vec,
            right[current.batch * t.strideA + matrix.GetOffset(MatrixCoord(current.col, 0))], matrix,
            out[current.batch * (t.tempPitch ? t.tempPitch : t.stridey) + current.col], dest, left[next.batch * sx],
            right[next.batch * t.strideA + matrix.GetOffset(MatrixCoord(next.col, 0))], GemvCoord(current.width, k),
            GemvCoord(next.width, k), sequence == 0, more, sequence);
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>((event_t)(sequence % Blk::L0C_TILE_NUM));
        pos += current.count;
    }
    for (uint32_t i = 0; i < Blk::L0C_TILE_NUM; ++i)
        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>((event_t)i);
    AscendC::PipeBarrier<PIPE_ALL>();
}

} // namespace
extern "C" __global__ __aicore__ __cube__ void gemv_sb_widesquare_cube(
    GM_ADDR a, GM_ADDR x, GM_ADDR y, GemvStridedBatchedTilingData t)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    using Layout = Catlass::layout::RowMajor;
    if (t.dtype == 1)
        BatchedTiles<float, float, Layout>(a, x, y, t);
    else if (t.dtype == 0 && !t.tempPitch)
        BatchedTiles<half, half, Layout>(a, x, y, t);
    else if (t.dtype == 0 || t.dtype == 2)
        BatchedTiles<half, float, Layout>(a, x, y, t);
    else if (t.dtype == 3 && !t.tempPitch)
        BatchedTiles<bfloat16_t, bfloat16_t, Layout>(a, x, y, t);
    else
        BatchedTiles<bfloat16_t, float, Layout>(a, x, y, t);
}
aclError gemv_strided_batched_widesquare_do(
    uint8_t* a, uint8_t* x, uint8_t* y, const GemvStridedBatchedTilingData& t, uint32_t blocks, void* stream)
{
    gemv_sb_widesquare_cube<<<blocks, nullptr, stream>>>(a, x, y, t);
    return aclrtGetLastError(ACL_RT_THREAD_LEVEL);
}
