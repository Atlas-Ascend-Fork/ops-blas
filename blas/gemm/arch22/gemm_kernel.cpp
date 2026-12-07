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
#include "gemm_kernel.h"

using namespace AscendC;
using namespace matmul;
namespace {
// The public BLAS operands are column-major. Their byte order is row-major
// for the transposed operands consumed by C^T = op(B)^T * op(A)^T.
using DenseFp32 = MatmulType<TPosition::GM, CubeFormat::ND, float, true>;
using DenseNoTransFp32 = MatmulType<TPosition::GM, CubeFormat::ND, float>;
constexpr MatmulFuncParams kFunc{false, false, false, false, 0, IterateOrder::UNDEF, ScheduleType::INNER_PRODUCT,
                                 true,  true};
constexpr MatmulBiasParams kBias{false};

constexpr int32_t kRowsMatmulMaxRows = 64;
// Partition internal output rows into whole waves of the runtime Cube-core
// count; rowsPerBlock stays within the proven single-core envelope.
constexpr MatmulShapeParams kRowsShape{kRowsMatmulMaxRows, 1024, 1024, 64, 256, 64};
constexpr MatmulConfig kRowsConfig = GetMMConfig<MatmulConfigMode::CONFIG_NORM>(kRowsShape, kFunc, kBias);
constexpr MatmulApiStaticTiling kRowsStaticTiling =
    GetMatmulApiTiling<DenseNoTransFp32, DenseNoTransFp32, DenseNoTransFp32, DenseNoTransFp32>(kRowsConfig);
using RowsMatmul =
    MatmulImpl<DenseNoTransFp32, DenseNoTransFp32, DenseNoTransFp32, DenseNoTransFp32, kRowsStaticTiling>;
constexpr MatmulApiStaticTiling kRowsRightTransStaticTiling =
    GetMatmulApiTiling<DenseNoTransFp32, DenseFp32, DenseNoTransFp32, DenseNoTransFp32>(kRowsConfig);
using RowsRightTransMatmul =
    MatmulImpl<DenseNoTransFp32, DenseFp32, DenseNoTransFp32, DenseNoTransFp32, kRowsRightTransStaticTiling>;
constexpr MatmulApiStaticTiling kRowsLeftTransStaticTiling =
    GetMatmulApiTiling<DenseFp32, DenseNoTransFp32, DenseNoTransFp32, DenseNoTransFp32>(kRowsConfig);
using RowsLeftTransMatmul =
    MatmulImpl<DenseFp32, DenseNoTransFp32, DenseNoTransFp32, DenseNoTransFp32, kRowsLeftTransStaticTiling>;
constexpr MatmulApiStaticTiling kRowsBothTransStaticTiling =
    GetMatmulApiTiling<DenseFp32, DenseFp32, DenseNoTransFp32, DenseNoTransFp32>(kRowsConfig);
using RowsBothTransMatmul =
    MatmulImpl<DenseFp32, DenseFp32, DenseNoTransFp32, DenseNoTransFp32, kRowsBothTransStaticTiling>;

uint32_t GetRowsMatmulBlocks(int32_t pn, uint32_t coreBlocks)
{
    // Fewest blocks at the proven 64-row envelope, padded up to whole waves
    // of the runtime Cube-core count. The kernel derives its slice width from
    // GetBlockNum(), so host and device always agree on ownership.
    const uint32_t minBlocks = (static_cast<uint32_t>(pn) + kRowsMatmulMaxRows - 1) / kRowsMatmulMaxRows;
    if (coreBlocks == 0)
        return 0;
    const uint32_t waves = (minBlocks + coreBlocks - 1) / coreBlocks;
    const uint32_t blocks = waves * coreBlocks;
    const uint32_t rowsPerBlock = (static_cast<uint32_t>(pn) + 16 * blocks - 1) / (16 * blocks) * 16;
    return (static_cast<uint32_t>(pn) + rowsPerBlock - 1) / rowsPerBlock;
}

// Computes the contiguous row slice owned by the current Cube block. Returns
// false when the block index exceeds pn (no output rows to cover).
__aicore__ __inline__ bool GetRowsWindow(int32_t pn, int32_t& rowBase, int32_t& rows)
{
    const int32_t blockNum = static_cast<int32_t>(GetBlockNum());
    // A transposed left operand starts at B + base, so each base must be Cube aligned.
    const int32_t rowsPerBlock = (pn + 16 * blockNum - 1) / (16 * blockNum) * 16;
    const int32_t base = static_cast<int32_t>(GetBlockIdx()) * rowsPerBlock;
    if (base >= pn) {
        return false;
    }
    rowBase = base;
    rows = pn - base < rowsPerBlock ? pn - base : rowsPerBlock;
    return true;
}

// Bind the GM tensors for the row kernels whose left operand stays in its raw
// compact [N][K] layout (public transB = N).
__aicore__ __inline__ void BindRowsDenseLeft(
    const GemmArch22Tiling& tiling, int32_t rowBase, int32_t rows, GM_ADDR bGm, GM_ADDR aGm, GM_ADDR outputGm,
    GlobalTensor<float>& left, GlobalTensor<float>& right, GlobalTensor<float>& output)
{
    left.SetGlobalBuffer(
        reinterpret_cast<__gm__ float*>(bGm) + static_cast<uint64_t>(rowBase) * tiling.pk,
        static_cast<uint64_t>(rows) * tiling.pk);
    right.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(aGm), static_cast<uint64_t>(tiling.pk) * tiling.pm);
    output.SetGlobalBuffer(
        reinterpret_cast<__gm__ float*>(outputGm) + tiling.productOffset + static_cast<uint64_t>(rowBase) * tiling.pm,
        static_cast<uint64_t>(rows) * tiling.pm);
}

// Bind the GM tensors for the row kernels whose left operand keeps its raw
// transposed [K][N] layout (public transB = T).
__aicore__ __inline__ void BindRowsTransposedLeft(
    const GemmArch22Tiling& tiling, int32_t rowBase, int32_t rows, GM_ADDR bGm, GM_ADDR aGm, GM_ADDR outputGm,
    GlobalTensor<float>& left, GlobalTensor<float>& right, GlobalTensor<float>& output)
{
    left.SetGlobalBuffer(
        reinterpret_cast<__gm__ float*>(bGm) + rowBase, static_cast<uint64_t>(tiling.pk) * tiling.pn - rowBase);
    right.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(aGm), static_cast<uint64_t>(tiling.pk) * tiling.pm);
    output.SetGlobalBuffer(
        reinterpret_cast<__gm__ float*>(outputGm) + tiling.productOffset + static_cast<uint64_t>(rowBase) * tiling.pm,
        static_cast<uint64_t>(rows) * tiling.pm);
}

// Left/right refer to the internal C^T = op(B)^T * op(A)^T operands.
// Keep the raw transposed left operand's full row stride in SetOrgShape,
// while SetSingleShape describes only this block's output rows.
template <bool LeftTrans, bool RightTrans, class MatmulT>
__aicore__ inline void RunRows(GM_ADDR aGm, GM_ADDR bGm, GM_ADDR outputGm, const GemmArch22Tiling& tiling)
{
    // FP32 Cube defaults to HF32 on some CANN/SOC combinations, which truncates the
    // mantissa and drifts against the FP32 CPU golden over long K reductions.
    AscendC::SetHF32Mode(AscendC::HF32Mode::DISABLE);
    int32_t rowBase = 0;
    int32_t rows = 0;
    if (!GetRowsWindow(tiling.pn, rowBase, rows))
        return;

    GlobalTensor<float> left, right, output;
    if constexpr (LeftTrans) {
        BindRowsTransposedLeft(tiling, rowBase, rows, bGm, aGm, outputGm, left, right, output);
    } else {
        BindRowsDenseLeft(tiling, rowBase, rows, bGm, aGm, outputGm, left, right, output);
    }

    TPipe pipe;
    MatmulT matmul;
    matmul.SetSubBlockIdx(0);
    matmul.Init(static_cast<const TCubeTiling*>(nullptr), &pipe);
    matmul.DisableBias();
    matmul.SetOrgShape(LeftTrans ? tiling.pn : rows, tiling.pm, tiling.pk);
    matmul.SetSingleShape(rows, tiling.pm, tiling.pk);
    matmul.SetTensorA(left, LeftTrans);
    matmul.SetTensorB(right, RightTrans);
    matmul.IterateAll(output, 0);
    matmul.End();
}
} // namespace

// For public transB=N, raw compact B is already the row-major [N][K]
// internal left operand. Each Cube block owns a contiguous row slice of
// internal C^T=[N][M], while public A is shared read-only.
extern "C" __global__ __aicore__ __cube__ void sgemm_arch22_matmul_rows_kernel(
    GM_ADDR aGm, GM_ADDR bGm, GM_ADDR outputGm, GemmArch22Tiling tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    RunRows<false, false, RowsMatmul>(aGm, bGm, outputGm, tiling);
}

extern "C" __global__ __aicore__ __cube__ void sgemm_arch22_matmul_rows_right_trans_kernel(
    GM_ADDR aGm, GM_ADDR bGm, GM_ADDR outputGm, GemmArch22Tiling tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    RunRows<false, true, RowsRightTransMatmul>(aGm, bGm, outputGm, tiling);
}

extern "C" __global__ __aicore__ __cube__ void sgemm_arch22_matmul_rows_left_trans_kernel(
    GM_ADDR aGm, GM_ADDR bGm, GM_ADDR outputGm, GemmArch22Tiling tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    RunRows<true, false, RowsLeftTransMatmul>(aGm, bGm, outputGm, tiling);
}

extern "C" __global__ __aicore__ __cube__ void sgemm_arch22_matmul_rows_both_trans_kernel(
    GM_ADDR aGm, GM_ADDR bGm, GM_ADDR outputGm, GemmArch22Tiling tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    RunRows<true, true, RowsBothTransMatmul>(aGm, bGm, outputGm, tiling);
}

void sgemm_arch22_matmul_rows_do(void* stream, GM_ADDR a, GM_ADDR b, GM_ADDR output, const GemmArch22Tiling& tiling)
{
    const uint32_t blocks = GetRowsMatmulBlocks(tiling.pn, tiling.cubeBlocks);
    if (blocks == 0)
        return;
    sgemm_arch22_matmul_rows_kernel<<<blocks, nullptr, stream>>>(a, b, output, tiling);
}

void sgemm_arch22_matmul_rows_right_trans_do(
    void* stream, GM_ADDR a, GM_ADDR b, GM_ADDR output, const GemmArch22Tiling& tiling)
{
    const uint32_t blocks = GetRowsMatmulBlocks(tiling.pn, tiling.cubeBlocks);
    sgemm_arch22_matmul_rows_right_trans_kernel<<<blocks, nullptr, stream>>>(a, b, output, tiling);
}

void sgemm_arch22_matmul_rows_left_trans_do(
    void* stream, GM_ADDR a, GM_ADDR b, GM_ADDR output, const GemmArch22Tiling& tiling)
{
    const uint32_t blocks = GetRowsMatmulBlocks(tiling.pn, tiling.cubeBlocks);
    sgemm_arch22_matmul_rows_left_trans_kernel<<<blocks, nullptr, stream>>>(a, b, output, tiling);
}

void sgemm_arch22_matmul_rows_both_trans_do(
    void* stream, GM_ADDR a, GM_ADDR b, GM_ADDR output, const GemmArch22Tiling& tiling)
{
    const uint32_t blocks = GetRowsMatmulBlocks(tiling.pn, tiling.cubeBlocks);
    sgemm_arch22_matmul_rows_both_trans_kernel<<<blocks, nullptr, stream>>>(a, b, output, tiling);
}

// ---- Merged from gemm_tiles_kernel.cpp ----

// 2D-tiled multi-Cube path. Each of the 20 logical AIC blocks owns one
// [rows][cols] tile of the internal row-major
// product [pn][pm], reading only its left row slab and right column slab.
// This cuts per-block L2 reads from (rows*pk + pk*pm) to
// (rows*pk + pk*cols): the right operand is replicated across row slabs
// (4x) and the left across column slabs (5x) instead of the right being
// replicated across all 20 blocks. Tiles land packed in workspace; a
// scatter kernel merges them into the destination.
//
// This path handles compact no-transpose operands with one K contribution.
// Other layouts and multi-contribution reductions use the rows kernels.

using namespace AscendC;
using namespace matmul;
namespace {
using DenseNoTransFp32 = MatmulType<TPosition::GM, CubeFormat::ND, float>;

constexpr int32_t kTileMaxRows = 256; // ceil(1024 / 4 row slabs)
constexpr int32_t kTileMaxCols = 208; // align8(ceil(1024 / 5 col slabs))
constexpr int32_t kTileRowSlabs = 4;
constexpr int32_t kTileColSlabs = 5;
constexpr MatmulShapeParams kTilesShape{kTileMaxRows, kTileMaxCols, 1024, 64, 208, 64};
constexpr MatmulFuncParams kTilesFunc{false, false, false, false, 0, IterateOrder::UNDEF, ScheduleType::INNER_PRODUCT,
                                      true,  true};
constexpr MatmulBiasParams kTilesBias{false};
constexpr MatmulConfig kTilesConfig = GetMMConfig<MatmulConfigMode::CONFIG_NORM>(kTilesShape, kTilesFunc, kTilesBias);
constexpr MatmulApiStaticTiling kTilesStaticTiling =
    GetMatmulApiTiling<DenseNoTransFp32, DenseNoTransFp32, DenseNoTransFp32, DenseNoTransFp32>(kTilesConfig);
using TilesMatmul =
    MatmulImpl<DenseNoTransFp32, DenseNoTransFp32, DenseNoTransFp32, DenseNoTransFp32, kTilesStaticTiling>;

constexpr int32_t kScatterTileFloats = 1024;
} // namespace

// Scatter one (tile,row) segment of the internal product into public C with
// the alpha/beta epilogue. Internal tile row r of block b covers public
// column (nBase + rowBase_b + r), elements [mBase + colBase_b, +cols_b).
__aicore__ __inline__ void ScatterTileSegment(
    const GemmArch22Tiling* t, const GlobalTensor<float>& tiles, const GlobalTensor<float>& c, int32_t tile,
    int32_t row, int32_t rowsPerSlab, int32_t colsPerSlab, TQue<QuePosition::VECIN, 2>& inQueue,
    TQue<QuePosition::VECIN, 2>& cQueue, TQue<QuePosition::VECOUT, 2>& outQueue)
{
    const int32_t rowSlab = tile / kTileColSlabs;
    const int32_t colSlab = tile % kTileColSlabs;
    const int32_t rowBase = rowSlab * rowsPerSlab;
    const int32_t colBase = colSlab * colsPerSlab;
    const int32_t globalRow = rowBase + row;
    if (globalRow >= t->pn || colBase >= t->pm)
        return;
    const int32_t cols = t->pm - colBase < colsPerSlab ? t->pm - colBase : colsPerSlab;
    const uint64_t srcOffset =
        static_cast<uint64_t>(tile) * kTileMaxRows * kTileMaxCols + static_cast<uint64_t>(row) * kTileMaxCols;
    // Public C column index: internal product [pn][pm] is C^T, so
    // internal row globalRow = public column (nBase + globalRow).
    const uint64_t ci =
        static_cast<uint64_t>(t->mBase + colBase) + (static_cast<uint64_t>(t->nBase) + globalRow) * t->ldc;

    const uint32_t aligned = (static_cast<uint32_t>(cols) + 7) / 8 * 8;
    const uint8_t padding = static_cast<uint8_t>(aligned - static_cast<uint32_t>(cols));
    DataCopyExtParams copyParams{1, static_cast<uint32_t>(cols * sizeof(float)), 0, 0, 0};
    DataCopyPadExtParams<float> padParams{true, 0, padding, 0.0f};

    LocalTensor<float> in = inQueue.AllocTensor<float>();
    DataCopyPad(in, tiles[srcOffset], copyParams, padParams);
    inQueue.EnQue(in);
    LocalTensor<float> vin = inQueue.DeQue<float>();
    LocalTensor<float> out = outQueue.AllocTensor<float>();
    Muls(out, vin, t->alpha, aligned);
    inQueue.FreeTensor(vin);
    if (t->beta != 0.0f) {
        LocalTensor<float> cLocal = cQueue.AllocTensor<float>();
        DataCopyPad(cLocal, c[ci], copyParams, padParams);
        cQueue.EnQue(cLocal);
        LocalTensor<float> vc = cQueue.DeQue<float>();
        Muls(vc, vc, t->beta, aligned);
        Add(out, out, vc, aligned);
        cQueue.FreeTensor(vc);
    }
    outQueue.EnQue(out);
    LocalTensor<float> vout = outQueue.DeQue<float>();
    DataCopyPad(c[ci], vout, copyParams);
    outQueue.FreeTensor(vout);
}

// tiling.pm/pn/pk describe the full internal product. Tiles are written
// packed at outputGm + productOffset, block b at
// b * kTileMaxRows * kTileMaxCols, row-major [rows_b][cols_b].
extern "C" __global__ __aicore__ __cube__ void sgemm_arch22_matmul_tiles_kernel(
    GM_ADDR aGm, GM_ADDR bGm, GM_ADDR outputGm, GemmArch22Tiling tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    // FP32 Cube defaults to HF32 on some CANN/SOC combinations, which truncates the
    // mantissa and drifts against the FP32 CPU golden over long K reductions.
    AscendC::SetHF32Mode(AscendC::HF32Mode::DISABLE);
    const int32_t block = static_cast<int32_t>(GetBlockIdx());
    const int32_t rowSlab = block / kTileColSlabs;
    const int32_t colSlab = block % kTileColSlabs;
    const int32_t rowsPerSlab = (tiling.pn + kTileRowSlabs - 1) / kTileRowSlabs;
    const int32_t colsPerSlab = ((tiling.pm + kTileColSlabs - 1) / kTileColSlabs + 7) / 8 * 8;
    const int32_t rowBase = rowSlab * rowsPerSlab;
    const int32_t colBase = colSlab * colsPerSlab;
    if (rowBase >= tiling.pn || colBase >= tiling.pm)
        return;
    const int32_t rows = tiling.pn - rowBase < rowsPerSlab ? tiling.pn - rowBase : rowsPerSlab;
    const int32_t cols = tiling.pm - colBase < colsPerSlab ? tiling.pm - colBase : colsPerSlab;

    GlobalTensor<float> left, right, output;
    left.SetGlobalBuffer(
        reinterpret_cast<__gm__ float*>(bGm) + static_cast<uint64_t>(rowBase) * tiling.pk,
        static_cast<uint64_t>(rows) * tiling.pk);
    // Column slab of the row-major [pk][pm] right operand: element base
    // colBase, full row stride pm preserved through SetOrgShape.
    right.SetGlobalBuffer(
        reinterpret_cast<__gm__ float*>(aGm) + colBase, static_cast<uint64_t>(tiling.pk) * tiling.pm - colBase);
    output.SetGlobalBuffer(
        reinterpret_cast<__gm__ float*>(outputGm) + tiling.productOffset +
            static_cast<uint64_t>(block) * kTileMaxRows * kTileMaxCols,
        static_cast<uint64_t>(rows) * kTileMaxCols);

    TPipe pipe;
    TilesMatmul matmul;
    matmul.SetSubBlockIdx(0);
    matmul.Init(static_cast<const TCubeTiling*>(nullptr), &pipe);
    matmul.DisableBias();
    // Preserve the full input strides (orgN controls the non-transposed
    // right operand) while making each workspace tile's C row stride fixed.
    matmul.SetOrgShape(tiling.pn, tiling.pm, tiling.pk, tiling.pk, kTileMaxCols);
    matmul.SetSingleShape(rows, cols, tiling.pk);
    matmul.SetTensorA(left, false);
    matmul.SetTensorB(right, false);
    matmul.IterateAll(output, 0);
    matmul.End();
}

// Fused scatter + epilogue: tiles -> public C (column-major, ldc stride)
// applying alpha/beta. Internal tile row r of block b covers public column
// (nBase + rowBase_b + r), elements [mBase + colBase_b, +cols_b) of that
// column. Replaces the generic epilogue for the 2D-tiled path.
extern "C" __global__ __aicore__ __vector__ void sgemm_arch22_scatter_tiles_kernel(
    GM_ADDR workspaceGm, GM_ADDR cGm, GemmArch22Tiling tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const auto* t = &tiling;
    GlobalTensor<float> tiles, c;
    tiles.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(workspaceGm) + t->productOffset);
    c.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(cGm));

    TPipe pipe;
    TQue<QuePosition::VECIN, 2> inQueue;
    TQue<QuePosition::VECIN, 2> cQueue;
    TQue<QuePosition::VECOUT, 2> outQueue;
    pipe.InitBuffer(inQueue, 2, kScatterTileFloats * sizeof(float));
    pipe.InitBuffer(cQueue, 2, kScatterTileFloats * sizeof(float));
    pipe.InitBuffer(outQueue, 2, kScatterTileFloats * sizeof(float));

    const int32_t rowsPerSlab = (t->pn + kTileRowSlabs - 1) / kTileRowSlabs;
    const int32_t colsPerSlab = ((t->pm + kTileColSlabs - 1) / kTileColSlabs + 7) / 8 * 8;

    // Each AIV block strides over tile-row segments of all 20 tiles.
    const uint32_t block = GetBlockIdx();
    const uint32_t stride = GetBlockNum();
    // Enumerate all (tile, row) segments with nonzero extent.
    // segment index s -> tile = s / rowsPerSlab, row = s % rowsPerSlab
    const int32_t totalSegments = kTileRowSlabs * kTileColSlabs * rowsPerSlab;
    for (int32_t s = static_cast<int32_t>(block); s < totalSegments; s += static_cast<int32_t>(stride)) {
        ScatterTileSegment(
            t, tiles, c, s / rowsPerSlab, s % rowsPerSlab, rowsPerSlab, colsPerSlab, inQueue, cQueue, outQueue);
    }
}

void sgemm_arch22_matmul_tiles_do(void* stream, GM_ADDR a, GM_ADDR b, GM_ADDR output, const GemmArch22Tiling& tiling)
{
    sgemm_arch22_matmul_tiles_kernel<<<kTileRowSlabs * kTileColSlabs, nullptr, stream>>>(a, b, output, tiling);
}

void sgemm_arch22_scatter_tiles_do(
    uint32_t blocks, void* stream, GM_ADDR workspace, GM_ADDR c, const GemmArch22Tiling& tiling)
{
    sgemm_arch22_scatter_tiles_kernel<<<blocks, nullptr, stream>>>(workspace, c, tiling);
}

// ---- Merged from gemm_vector_kernel.cpp ----

// The rows Matmul section above is Cube-only. The following pack and
// post-processing kernels require the full AscendC Vector interface.
#undef ASCENDC_CUBE_ONLY

using namespace AscendC;
namespace {
constexpr uint32_t kPackTileElements = 1024;
constexpr uint32_t kAccumulateTileElements = 4096;
constexpr uint32_t kEpilogueTileElements = 1024;
constexpr uint32_t kFp32PerDataBlock = 8;
} // namespace

// Copy contiguous spans of the physical column-major layout. Each block writes
// complete packed 32-byte blocks. DataCopyPad reads only logical source bytes.
struct PackPlane {
    uint64_t offset;
    uint32_t ld, width, height, packedWidth, packedHeight;
};

__aicore__ inline void PackPlaneRows(
    const GlobalTensor<float>& src, const GlobalTensor<float>& dst, const PackPlane& shape,
    const LocalTensor<float>& zeros, TQueBind<QuePosition::VECIN, QuePosition::VECOUT, 1>& queue)
{
    // The hardware pads each GM->UB row to a DMA block. For the common
    // single-block tail a whole column batch can be packed with one 2D DMA.
    constexpr uint32_t kBulk = 8192;
    const uint32_t aligned = (shape.width + 7) / 8 * 8;
    if (shape.packedWidth == aligned && aligned <= kBulk) {
        const uint32_t batch =
            min(32U, min(kBulk / aligned, (shape.height + static_cast<uint32_t>(GetBlockNum()) - 1) /
                                              static_cast<uint32_t>(GetBlockNum())));
        for (uint32_t col = GetBlockIdx() * batch; col < shape.height; col += GetBlockNum() * batch) {
            uint32_t count = min(batch, shape.height - col);
            const DataCopyExtParams copy{
                static_cast<uint16_t>(count), shape.width * 4U, (shape.ld - shape.width) * 4U, 0, 0};
            auto local = queue.AllocTensor<float>();
            DataCopyPad(
                local, src[shape.offset + uint64_t(col) * shape.ld], copy,
                DataCopyPadExtParams<float>{true, 0, static_cast<uint8_t>(aligned - shape.width), 0.0f});
            queue.EnQue(local);
            local = queue.DeQue<float>();
            DataCopy(dst[uint64_t(col) * aligned], local, count * aligned);
            queue.FreeTensor(local);
        }
        const uint64_t tail = static_cast<uint64_t>(shape.packedHeight - shape.height) * aligned;
        const uint64_t first = uint64_t(shape.height) * aligned;
        for (uint64_t off = GetBlockIdx() * kPackTileElements; off < tail; off += GetBlockNum() * kPackTileElements)
            DataCopy(dst[first + off], zeros, min(uint64_t(kPackTileElements), tail - off));
        return;
    }
    const uint32_t chunks = (shape.packedWidth + kPackTileElements - 1) / kPackTileElements;
    for (uint64_t task = GetBlockIdx(); task < static_cast<uint64_t>(shape.packedHeight) * chunks;
         task += GetBlockNum()) {
        const uint32_t col = static_cast<uint32_t>(task / chunks);
        const uint32_t row = static_cast<uint32_t>(task % chunks) * kPackTileElements;
        const uint32_t span = min(kPackTileElements, shape.packedWidth - row);
        const uint32_t valid = col < shape.height && row < shape.width ? min(span, shape.width - row) : 0;
        const uint64_t dest = static_cast<uint64_t>(col) * shape.packedWidth + row;
        const uint32_t aligned = (valid + kFp32PerDataBlock - 1) / kFp32PerDataBlock * kFp32PerDataBlock;
        if (valid > 0) {
            LocalTensor<float> local = queue.AllocTensor<float>();
            const DataCopyExtParams copy{1, static_cast<uint32_t>(valid * sizeof(float)), 0, 0, 0};
            const DataCopyPadExtParams<float> pad{true, 0, static_cast<uint8_t>(aligned - valid), 0.0f};
            DataCopyPad(local, src[shape.offset + static_cast<uint64_t>(col) * shape.ld + row], copy, pad);
            queue.EnQue(local);
            local = queue.DeQue<float>();
            DataCopy(dst[dest], local, aligned);
            queue.FreeTensor(local);
        }
        if (aligned < span)
            DataCopy(dst[dest + aligned], zeros, span - aligned);
    }
}

__aicore__ inline void PackOperands(GM_ADDR aGm, GM_ADDR bGm, GM_ADDR workspaceGm, const GemmArch22Tiling& t)
{
    GlobalTensor<float> a;
    GlobalTensor<float> b;
    GlobalTensor<float> packA;
    GlobalTensor<float> packB;
    a.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(aGm));
    b.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(bGm));
    auto* w = reinterpret_cast<__gm__ float*>(workspaceGm);
    packA.SetGlobalBuffer(w + t.packAOffset);
    packB.SetGlobalBuffer(w + t.packBOffset);
    const uint32_t m = t.m;
    const uint32_t n = t.n;
    const uint32_t k = t.k;
    const uint32_t pm = t.pm;
    const uint32_t pn = t.pn;
    const uint32_t pk = t.pk;
    const uint32_t lda = t.lda;
    const uint32_t ldb = t.ldb;
    const uint64_t mBase = t.mBase;
    const uint64_t nBase = t.nBase;
    const uint64_t kBase = t.kBase;
    const PackPlane aShape = t.transA ? PackPlane{kBase + mBase * lda, lda, k, m, pk, pm} :
                                        PackPlane{mBase + kBase * lda, lda, m, k, pm, pk};
    const PackPlane bShape = t.transB ? PackPlane{nBase + kBase * ldb, ldb, n, k, pn, pk} :
                                        PackPlane{kBase + nBase * ldb, ldb, k, n, pk, pn};
    TPipe pipe;
    TQueBind<QuePosition::VECIN, QuePosition::VECOUT, 1> queue;
    TBuf<TPosition::VECCALC> zeroBuf;
    pipe.InitBuffer(queue, 1, 8192 * sizeof(float));
    pipe.InitBuffer(zeroBuf, kPackTileElements * sizeof(float));
    LocalTensor<float> zeros = zeroBuf.Get<float>();
    Duplicate(zeros, 0.0f, kPackTileElements);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    PackPlaneRows(a, packA, aShape, zeros, queue);
    PackPlaneRows(b, packB, bShape, zeros, queue);
}

extern "C" __global__ __aicore__ __vector__ void sgemm_arch22_pack_kernel(
    GM_ADDR aGm, GM_ADDR bGm, GM_ADDR workspaceGm, GemmArch22Tiling tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    PackOperands(aGm, bGm, workspaceGm, tiling);
}

__aicore__ __inline__ void AccumulateStage0(
    const GemmArch22Tiling* t, const GlobalTensor<float>& product, const GlobalTensor<float>& accum, uint64_t offset,
    TQue<QuePosition::VECIN, 2>& productQueue, TQue<QuePosition::VECIN, 2>& accumInQueue)
{
    const uint64_t count = static_cast<uint64_t>(t->pn) * t->pm;
    const uint32_t current =
        static_cast<uint32_t>(count - offset < kAccumulateTileElements ? count - offset : kAccumulateTileElements);
    LocalTensor<float> productLocal = productQueue.AllocTensor<float>();
    DataCopy(productLocal, product[offset], current);
    productQueue.EnQue(productLocal);
    if (t->firstK == 0) {
        LocalTensor<float> accumLocal = accumInQueue.AllocTensor<float>();
        DataCopy(accumLocal, accum[offset], current);
        accumInQueue.EnQue(accumLocal);
    }
}

__aicore__ __inline__ void AccumulateStage1(
    const GemmArch22Tiling* t, const GlobalTensor<float>& product, const GlobalTensor<float>& accum, uint64_t offset,
    TQue<QuePosition::VECIN, 2>& productQueue, TQue<QuePosition::VECIN, 2>& accumInQueue,
    TQue<QuePosition::VECOUT, 2>& accumOutQueue)
{
    const uint64_t count = static_cast<uint64_t>(t->pn) * t->pm;
    const uint32_t current =
        static_cast<uint32_t>(count - offset < kAccumulateTileElements ? count - offset : kAccumulateTileElements);
    LocalTensor<float> productLocal = productQueue.DeQue<float>();
    LocalTensor<float> outLocal = accumOutQueue.AllocTensor<float>();
    if (t->firstK != 0) {
        Adds(outLocal, productLocal, 0.0f, current);
    } else {
        LocalTensor<float> accumLocal = accumInQueue.DeQue<float>();
        Add(outLocal, accumLocal, productLocal, current);
        accumInQueue.FreeTensor(accumLocal);
    }
    productQueue.FreeTensor(productLocal);
    accumOutQueue.EnQue(outLocal);
}

__aicore__ __inline__ void AccumulateStage2(
    const GemmArch22Tiling* t, const GlobalTensor<float>& accum, uint64_t offset,
    TQue<QuePosition::VECOUT, 2>& accumOutQueue)
{
    const uint64_t count = static_cast<uint64_t>(t->pn) * t->pm;
    const uint32_t current =
        static_cast<uint32_t>(count - offset < kAccumulateTileElements ? count - offset : kAccumulateTileElements);
    LocalTensor<float> outLocal = accumOutQueue.DeQue<float>();
    DataCopy(accum[offset], outLocal, current);
    accumOutQueue.FreeTensor(outLocal);
}

extern "C" __global__ __aicore__ void sgemm_arch22_accumulate_kernel(GM_ADDR workspaceGm, GemmArch22Tiling tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const auto* t = &tiling;
    auto* w = reinterpret_cast<__gm__ float*>(workspaceGm);
    GlobalTensor<float> product, accum;
    product.SetGlobalBuffer(w + t->productOffset);
    accum.SetGlobalBuffer(w + t->accumOffset);
    const uint64_t count = static_cast<uint64_t>(t->pn) * t->pm;
    TPipe pipe;
    TQue<QuePosition::VECIN, 2> productQueue;
    TQue<QuePosition::VECIN, 2> accumInQueue;
    TQue<QuePosition::VECOUT, 2> accumOutQueue;
    pipe.InitBuffer(productQueue, 2, kAccumulateTileElements * sizeof(float));
    pipe.InitBuffer(accumInQueue, 2, kAccumulateTileElements * sizeof(float));
    pipe.InitBuffer(accumOutQueue, 2, kAccumulateTileElements * sizeof(float));
    const uint64_t tileCount = (count + kAccumulateTileElements - 1) / kAccumulateTileElements;
    const uint64_t block = GetBlockIdx();
    const uint64_t stride = GetBlockNum();
    const uint64_t iterations = block < tileCount ? (tileCount - block + stride - 1) / stride : 0;
    // Three-stage software pipeline:
    //   stage 0: GM -> UB reads for tile i (product, and accum when adding)
    //   stage 1: vector add/copy for tile i-1
    //   stage 2: UB -> GM write for tile i-2
    for (uint64_t step = 0; step < iterations + 2; ++step) {
        if (step < iterations) {
            AccumulateStage0(
                t, product, accum, (block + step * stride) * kAccumulateTileElements, productQueue, accumInQueue);
        }
        if (step >= 1 && step - 1 < iterations) {
            AccumulateStage1(
                t, product, accum, (block + (step - 1) * stride) * kAccumulateTileElements, productQueue, accumInQueue,
                accumOutQueue);
        }
        if (step >= 2) {
            AccumulateStage2(t, accum, (block + (step - 2) * stride) * kAccumulateTileElements, accumOutQueue);
        }
    }
}
__aicore__ __inline__ void EpilogueStage0(
    const GemmArch22Tiling* t, const GlobalTensor<float>& accum, const GlobalTensor<float>& c, uint32_t j,
    const DataCopyExtParams& copyParams, const DataCopyPadExtParams<float>& padParams, float beta,
    TQue<QuePosition::VECIN, 2>& accumQueue, TQue<QuePosition::VECIN, 2>& cQueue)
{
    const uint64_t ci = static_cast<uint64_t>(t->mBase) + (static_cast<uint64_t>(t->nBase) + j) * t->ldc;
    LocalTensor<float> accumLocal = accumQueue.AllocTensor<float>();
    DataCopyPad(accumLocal, accum[uint64_t(j) * t->pm], copyParams, padParams);
    accumQueue.EnQue(accumLocal);
    if (beta != 0.0f) {
        LocalTensor<float> cLocal = cQueue.AllocTensor<float>();
        DataCopyPad(cLocal, c[ci], copyParams, padParams);
        cQueue.EnQue(cLocal);
    }
}

__aicore__ __inline__ void EpilogueStage1(
    const GemmArch22Tiling* t, uint32_t aligned, float alpha, float beta, TQue<QuePosition::VECIN, 2>& accumQueue,
    TQue<QuePosition::VECIN, 2>& cQueue, TQue<QuePosition::VECOUT, 2>& outQueue)
{
    LocalTensor<float> accumLocal = accumQueue.DeQue<float>();
    LocalTensor<float> outLocal = outQueue.AllocTensor<float>();
    Muls(outLocal, accumLocal, alpha, aligned);
    if (beta != 0.0f) {
        LocalTensor<float> cLocal = cQueue.DeQue<float>();
        Muls(cLocal, cLocal, beta, aligned);
        Add(outLocal, outLocal, cLocal, aligned);
        cQueue.FreeTensor(cLocal);
    }
    accumQueue.FreeTensor(accumLocal);
    outQueue.EnQue(outLocal);
}

__aicore__ __inline__ void EpilogueStage2(
    const GemmArch22Tiling* t, const GlobalTensor<float>& c, uint32_t j, const DataCopyExtParams& copyParams,
    TQue<QuePosition::VECOUT, 2>& outQueue)
{
    const uint64_t ci = static_cast<uint64_t>(t->mBase) + (static_cast<uint64_t>(t->nBase) + j) * t->ldc;
    LocalTensor<float> outLocal = outQueue.DeQue<float>();
    DataCopyPad(c[ci], outLocal, copyParams);
    outQueue.FreeTensor(outLocal);
}

extern "C" __global__ __aicore__ void sgemm_arch22_epilogue_kernel(
    GM_ADDR workspaceGm, GM_ADDR cGm, GemmArch22Tiling tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const auto* t = &tiling;
    GlobalTensor<float> accum, c;
    accum.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(workspaceGm) + t->accumOffset);
    c.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(cGm));

    TPipe pipe;
    TQue<QuePosition::VECIN, 2> accumQueue;
    TQue<QuePosition::VECIN, 2> cQueue;
    TQue<QuePosition::VECOUT, 2> outQueue;
    pipe.InitBuffer(accumQueue, 2, kEpilogueTileElements * sizeof(float));
    pipe.InitBuffer(cQueue, 2, kEpilogueTileElements * sizeof(float));
    pipe.InitBuffer(outQueue, 2, kEpilogueTileElements * sizeof(float));

    const float alpha = t->alpha;
    const float beta = t->beta;
    const uint32_t logical = static_cast<uint32_t>(t->m);
    const uint32_t aligned = (logical + kFp32PerDataBlock - 1) / kFp32PerDataBlock * kFp32PerDataBlock;
    const uint8_t padding = static_cast<uint8_t>(aligned - logical);
    DataCopyExtParams copyParams{1, static_cast<uint32_t>(logical * sizeof(float)), 0, 0, 0};
    DataCopyPadExtParams<float> padParams{true, 0, padding, 0.0f};
    const uint32_t block = GetBlockIdx();
    const uint32_t stride = GetBlockNum();
    const uint32_t iterations =
        block < static_cast<uint32_t>(t->n) ? (static_cast<uint32_t>(t->n) - block + stride - 1) / stride : 0;

    // Three-stage software pipeline:
    //   stage 0: GM -> UB for row i
    //   stage 1: alpha/beta vector epilogue for row i-1
    //   stage 2: UB -> GM for row i-2
    for (uint32_t step = 0; step < iterations + 2; ++step) {
        if (step < iterations) {
            EpilogueStage0(t, accum, c, block + step * stride, copyParams, padParams, beta, accumQueue, cQueue);
        }
        if (step >= 1 && step - 1 < iterations) {
            EpilogueStage1(t, aligned, alpha, beta, accumQueue, cQueue, outQueue);
        }
        if (step >= 2) {
            EpilogueStage2(t, c, block + (step - 2) * stride, copyParams, outQueue);
        }
    }
}
extern "C" __global__ __aicore__ __vector__ void sgemm_arch22_scale_kernel(GM_ADDR cGm, GemmArch22Tiling t)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GlobalTensor<float> c;
    c.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(cGm));
    TPipe pipe;
    TQue<QuePosition::VECIN, 1> input;
    TQue<QuePosition::VECOUT, 1> output;
    pipe.InitBuffer(input, 1, kEpilogueTileElements * sizeof(float));
    pipe.InitBuffer(output, 1, kEpilogueTileElements * sizeof(float));
    const uint32_t chunks = (static_cast<uint32_t>(t.m) + kEpilogueTileElements - 1) / kEpilogueTileElements;
    for (uint64_t task = GetBlockIdx(); task < static_cast<uint64_t>(t.n) * chunks; task += GetBlockNum()) {
        const uint32_t row = static_cast<uint32_t>(task % chunks) * kEpilogueTileElements;
        const uint32_t count = min(kEpilogueTileElements, static_cast<uint32_t>(t.m) - row);
        const uint64_t offset = (task / chunks) * t.ldc + row;
        const DataCopyExtParams copy{1, static_cast<uint32_t>(count * sizeof(float)), 0, 0, 0};
        LocalTensor<float> out = output.AllocTensor<float>();
        if (t.beta == 0.0f) {
            Duplicate(out, 0.0f, count);
        } else {
            LocalTensor<float> in = input.AllocTensor<float>();
            DataCopyPad(in, c[offset], copy, DataCopyPadExtParams<float>{false, 0, 0, 0});
            input.EnQue(in);
            in = input.DeQue<float>();
            Muls(out, in, t.beta, count);
            input.FreeTensor(in);
        }
        output.EnQue(out);
        out = output.DeQue<float>();
        DataCopyPad(c[offset], out, copy);
        output.FreeTensor(out);
    }
}

// A signed fixed-point accumulator with a movable binary exponent. FP32
// products have at most 48 significant bits; reserving eight more avoids the
// destructive rounding of single-precision multiply-add under cancellation.
struct FloatParts {
    int32_t significand;
    int exponent;
    bool inf, nan;
    __aicore__ explicit FloatParts(uint32_t bits)
    {
        uint32_t field = (bits >> 23) & 255U;
        uint32_t frac = bits & 0x7fffffU;
        inf = field == 255 && frac == 0;
        nan = field == 255 && frac != 0;
        const int32_t magnitude = static_cast<int32_t>(frac | (field ? 0x800000U : 0U));
        significand = bits >> 31 ? -magnitude : magnitude;
        exponent = (field ? static_cast<int>(field) : 1) - 150;
    }
};

struct WideSum {
    int64_t value = 0;
    int exponent = 0;
    int infinity = 0;
    bool nan = false;

    __aicore__ inline void AddTerm(int64_t term, int power)
    {
        if (!term)
            return;
        if (!value || power > exponent + 8) {
            const int newExponent = power - 8;
            const int shift = newExponent - exponent;
            if (value)
                value = shift >= 63 ? 0 : value / (int64_t(1) << shift);
            exponent = newExponent;
        }
        const int shift = exponent - power;
        if (shift < 0)
            value += term * (int64_t(1) << -shift);
        else if (shift < 63)
            value += term / (int64_t(1) << shift);
        if (value >= (int64_t(1) << 60) || value <= -(int64_t(1) << 60)) {
            value /= 2;
            ++exponent;
        }
    }

    __aicore__ inline void AddProduct(const FloatParts& a, const FloatParts& b)
    {
        if (a.inf || a.nan || b.inf || b.nan) {
            nan |= a.nan || b.nan || !a.significand || !b.significand;
            const int sign = (a.significand < 0) == (b.significand < 0) ? 1 : -1;
            nan |= infinity && infinity != sign;
            infinity = sign;
        } else {
            AddTerm(static_cast<int64_t>(a.significand) * b.significand, a.exponent + b.exponent);
        }
    }

    __aicore__ inline void Scale(const FloatParts& a)
    {
        if (a.significand < 0)
            infinity = -infinity;
        if (!value)
            return;
        const uint64_t mag = static_cast<uint64_t>(value < 0 ? -value : value);
        const int shift = max(0, (64 - static_cast<int>(__builtin_clzll(mag))) - 34);
        value = (value / (int64_t(1) << shift)) * a.significand;
        exponent += shift + a.exponent;
    }

    __aicore__ inline uint32_t Bits() const
    {
        if (nan)
            return 0x7fc00000U;
        if (infinity)
            return infinity < 0 ? 0xff800000U : 0x7f800000U;
        if (!value)
            return 0;
        const uint32_t sign = value < 0 ? 0x80000000U : 0;
        const uint64_t mag = static_cast<uint64_t>(value < 0 ? -value : value);
        const int top = 63 - static_cast<int>(__builtin_clzll(mag));
        int power = max(-126, top + exponent);
        const int shift = power - 23 - exponent;
        if (shift >= 64)
            return sign;
        uint64_t sig = mag;
        if (shift > 0) {
            sig = mag >> shift;
            const uint64_t tail = mag - (sig << shift);
            const uint64_t halfUlp = uint64_t(1) << (shift - 1);
            sig += tail > halfUlp || (tail == halfUlp && (sig & 1));
        } else {
            sig <<= -shift;
        }
        if (sig == (1U << 24)) {
            sig >>= 1;
            ++power;
        }
        if (power > 127)
            return sign | 0x7f800000U;
        const uint32_t field = sig < (1U << 23) ? 0 : static_cast<uint32_t>(power + 127);
        return sign | (field << 23) | (static_cast<uint32_t>(sig) & 0x7fffffU);
    }
};

union FloatWord {
    float f;
    uint32_t bits;
};

__aicore__ inline float ShortEntry(
    const GemmArch22Tiling& t, LocalTensor<uint32_t> ta, LocalTensor<uint32_t> tb, const GlobalTensor<uint32_t>& c,
    int row, uint32_t col, uint64_t cBase)
{
    auto af = ta.ReinterpretCast<float>();
    auto bf = tb.ReinterpretCast<float>();
    float sum = 0;
    for (int k = 0; k < t.k; ++k) {
        sum += af.GetValue(t.transA ? row * t.lda + k : k * t.lda + row) *
               bf.GetValue(t.transB ? k * t.ldb + col : col * t.ldb + k);
    }
    FloatWord old{};
    if (t.beta != 0.0f)
        old.bits = c.GetValue(cBase + row);
    FloatWord v{t.alpha * sum + t.beta * old.f};
    if ((v.bits & 0x7fffffffU) >= 0x7f800000U) {
        const FloatWord alpha{t.alpha};
        const FloatWord beta{t.beta};
        WideSum exact;
        for (int k = 0; k < t.k; ++k) {
            exact.AddProduct(
                FloatParts(ta.GetValue(t.transA ? row * t.lda + k : k * t.lda + row)),
                FloatParts(tb.GetValue(t.transB ? k * t.ldb + col : col * t.ldb + k)));
        }
        exact.Scale(FloatParts(alpha.bits));
        if (t.beta != 0.0f)
            exact.AddProduct(FloatParts(old.bits), FloatParts(beta.bits));
        v.bits = exact.Bits();
    }
    return v.f;
}

// Compact short inputs fit together in UB. Use native FP32 for ordinary
// magnitudes and recompute very large products with the wider accumulator.
__aicore__ inline void ShortColumns(
    const GemmArch22Tiling& t, const GlobalTensor<uint32_t>& a, const GlobalTensor<uint32_t>& b,
    const GlobalTensor<uint32_t>& c)
{
    TPipe pipe;
    TBuf<TPosition::VECCALC> local;
    pipe.InitBuffer(local, (2 * 256 + 16) * sizeof(uint32_t));
    auto tile = local.Get<uint32_t>();
    auto ta = tile;
    auto tb = tile[256];
    auto out = tile[512];
    DataCopyPadExtParams<uint32_t> pad{false, 0, 0, 0};
    DataCopyPad(ta, a, {1, static_cast<uint32_t>(t.m * t.k * sizeof(float)), 0, 0, 0}, pad);
    DataCopyPad(tb, b, {1, static_cast<uint32_t>(t.k * t.n * sizeof(float)), 0, 0, 0}, pad);
    SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
    auto output = out.ReinterpretCast<float>();
    for (uint32_t col = GetBlockIdx(); col < static_cast<uint32_t>(t.n); col += GetBlockNum()) {
        const uint64_t cBase = static_cast<uint64_t>(col) * t.ldc;
        for (int row = 0; row < t.m; ++row) {
            output.SetValue(row, ShortEntry(t, ta, tb, c, row, col, cBase));
        }
        SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
        DataCopyPad(c[cBase], out, {1, static_cast<uint32_t>(t.m * sizeof(float)), 0, 0, 0});
        SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
    }
}

extern "C" __global__ __aicore__ __vector__ void sgemm_arch22_small_kernel(
    GM_ADDR aGm, GM_ADDR bGm, GM_ADDR cGm, GemmArch22Tiling t)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GlobalTensor<uint32_t> a, b, c;
    a.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(aGm));
    b.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(bGm));
    c.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(cGm));
    if (t.m <= 16 && t.n <= 16 && t.k <= 16 && t.lda == (t.transA ? t.k : t.m) && t.ldb == (t.transB ? t.n : t.k) &&
        t.alpha >= -64.0f && t.alpha <= 64.0f) {
        ShortColumns(t, a, b, c);
        return;
    }
    TPipe pipe;
    TBuf<TPosition::VECCALC> result;
    pipe.InitBuffer(result, 8 * sizeof(uint32_t));
    LocalTensor<uint32_t> out = result.Get<uint32_t>();
    union {
        float f;
        uint32_t bits;
    } av{t.alpha}, bv{t.beta};
    const FloatParts alpha(av.bits), beta(bv.bits);
    const uint32_t chunks = (static_cast<uint32_t>(t.m) + 7) / 8;
    for (uint64_t task = GetBlockIdx(); task < static_cast<uint64_t>(t.n) * chunks; task += GetBlockNum()) {
        const uint64_t col = task / chunks;
        const uint32_t first = (task % chunks) * 8;
        const uint32_t count = min(8U, static_cast<uint32_t>(t.m) - first);
        const uint64_t cBase = col * t.ldc + first;
        WideSum sums[8]{};
        for (uint32_t k = 0; k < static_cast<uint32_t>(t.k); ++k) {
            const uint64_t bi = t.transB ? col + uint64_t(k) * t.ldb : k + col * t.ldb;
            const FloatParts bValue(b.GetValue(bi));
            for (uint32_t i = 0; i < count; ++i) {
                const uint64_t row = first + i;
                const uint64_t ai = t.transA ? k + row * t.lda : row + uint64_t(k) * t.lda;
                sums[i].AddProduct(FloatParts(a.GetValue(ai)), bValue);
            }
        }
        for (uint32_t i = 0; i < count; ++i) {
            sums[i].Scale(alpha);
            if (t.beta != 0.0f)
                sums[i].AddProduct(FloatParts(c.GetValue(cBase + i)), beta);
            out.SetValue(i, sums[i].Bits());
        }
        SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
        DataCopyPad(c[cBase], out, {1, static_cast<uint32_t>(count * sizeof(uint32_t)), 0, 0, 0});
        SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
    }
}

void sgemm_arch22_small_do(uint32_t blocks, void* stream, GM_ADDR a, GM_ADDR b, GM_ADDR c, const GemmArch22Tiling& t)
{
    sgemm_arch22_small_kernel<<<blocks, nullptr, stream>>>(a, b, c, t);
}

void sgemm_arch22_pack_do(uint32_t b, void* s, GM_ADDR a, GM_ADDR d, GM_ADDR w, const GemmArch22Tiling& t)
{
    sgemm_arch22_pack_kernel<<<b, nullptr, s>>>(a, d, w, t);
}

void sgemm_arch22_accumulate_do(uint32_t b, void* s, GM_ADDR w, const GemmArch22Tiling& t)
{
    sgemm_arch22_accumulate_kernel<<<b, nullptr, s>>>(w, t);
}
void sgemm_arch22_epilogue_do(uint32_t b, void* s, GM_ADDR w, GM_ADDR c, const GemmArch22Tiling& t)
{
    sgemm_arch22_epilogue_kernel<<<b, nullptr, s>>>(w, c, t);
}
void sgemm_arch22_scale_do(uint32_t b, void* s, GM_ADDR c, const GemmArch22Tiling& t)
{
    sgemm_arch22_scale_kernel<<<b, nullptr, s>>>(c, t);
}

// ---- Merged from gemm_wholegrid_adapter_kernel.cpp ----

using namespace AscendC;
namespace {
constexpr uint32_t kAdapterElements = 1024;
}

__aicore__ __inline__ void WholeGridEpilogueRead(
    const GemmArch22Tiling& tiling, const GlobalTensor<float>& product, const GlobalTensor<float>& c, uint64_t task,
    uint32_t segments, TQue<QuePosition::VECIN, 2>& productQueue, TQue<QuePosition::VECIN, 2>& cQueue)
{
    if (segments == 0)
        return;
    const uint32_t j = static_cast<uint32_t>(task / segments);
    const uint32_t segment = static_cast<uint32_t>(task % segments);
    const uint32_t mBase = segment * kAdapterElements;
    const uint32_t count = min(kAdapterElements, static_cast<uint32_t>(tiling.m) - mBase);
    LocalTensor<float> productLocal = productQueue.AllocTensor<float>();
    const DataCopyExtParams copy{1, static_cast<uint32_t>(count * sizeof(float)), 0, 0, 0};
    const DataCopyPadExtParams<float> pad{false, 0, 0, 0};
    DataCopyPad(productLocal, product[static_cast<uint64_t>(j) * tiling.pm + mBase], copy, pad);
    productQueue.EnQue(productLocal);
    if (tiling.beta != 0.0f) {
        LocalTensor<float> cLocal = cQueue.AllocTensor<float>();
        DataCopyPad(cLocal, c[static_cast<uint64_t>(j) * tiling.ldc + mBase], copy, pad);
        cQueue.EnQue(cLocal);
    }
}

__aicore__ __inline__ void WholeGridEpilogueCompute(
    const GemmArch22Tiling& tiling, uint64_t task, uint32_t segments, TQue<QuePosition::VECIN, 2>& productQueue,
    TQue<QuePosition::VECIN, 2>& cQueue, TQue<QuePosition::VECOUT, 2>& outQueue)
{
    if (segments == 0)
        return;
    const uint32_t segment = static_cast<uint32_t>(task % segments);
    const uint32_t mBase = segment * kAdapterElements;
    const uint32_t count = min(kAdapterElements, static_cast<uint32_t>(tiling.m) - mBase);
    LocalTensor<float> productLocal = productQueue.DeQue<float>();
    LocalTensor<float> outLocal = outQueue.AllocTensor<float>();
    Muls(outLocal, productLocal, tiling.alpha, count);
    productQueue.FreeTensor(productLocal);
    if (tiling.beta != 0.0f) {
        LocalTensor<float> cLocal = cQueue.DeQue<float>();
        Muls(cLocal, cLocal, tiling.beta, count);
        Add(outLocal, outLocal, cLocal, count);
        cQueue.FreeTensor(cLocal);
    }
    outQueue.EnQue(outLocal);
}

__aicore__ __inline__ void WholeGridEpilogueWrite(
    const GemmArch22Tiling& tiling, const GlobalTensor<float>& c, uint64_t task, uint32_t segments,
    TQue<QuePosition::VECOUT, 2>& outQueue)
{
    if (segments == 0)
        return;
    const uint32_t j = static_cast<uint32_t>(task / segments);
    const uint32_t segment = static_cast<uint32_t>(task % segments);
    const uint32_t mBase = segment * kAdapterElements;
    const uint32_t count = min(kAdapterElements, static_cast<uint32_t>(tiling.m) - mBase);
    LocalTensor<float> outLocal = outQueue.DeQue<float>();
    DataCopyPad(
        c[static_cast<uint64_t>(j) * tiling.ldc + mBase], outLocal,
        {1, static_cast<uint32_t>(count * sizeof(float)), 0, 0, 0});
    outQueue.FreeTensor(outLocal);
}

// Three-stage product/C read -> alpha/beta vector work -> C write pipeline.
extern "C" __global__ __aicore__ __vector__ void sgemm_arch22_wholegrid_epilogue_kernel(
    GM_ADDR workspaceGm, GM_ADDR cGm, GemmArch22Tiling t)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GlobalTensor<float> product, c;
    product.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(workspaceGm) + t.productOffset);
    c.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(cGm));
    constexpr uint32_t capacity = 8192;
    TPipe pipe;
    TBuf<TPosition::VECCALC> buf;
    pipe.InitBuffer(buf, 2 * capacity * sizeof(float));
    auto value = buf.Get<float>();
    auto old = value[capacity];
    const bool flat = t.m == t.pm && t.m == t.ldc;
    const uint64_t elements = uint64_t(t.m) * t.n;
    const uint32_t step = (t.m + 7) / 8 * 8;
    const uint32_t batch =
        min(capacity / step, (uint32_t(t.n) + uint32_t(GetBlockNum()) - 1) / uint32_t(GetBlockNum()));
    const uint64_t tasks = flat ? (elements + capacity - 1) / capacity : (t.n + batch - 1) / batch;
    for (uint64_t idx = GetBlockIdx(); idx < tasks; idx += GetBlockNum()) {
        const uint32_t col = static_cast<uint32_t>(idx) * batch;
        const uint64_t off = idx * capacity;
        const uint32_t len = flat ? min(uint64_t(capacity), elements - off) : uint32_t(t.m);
        const uint16_t rows = flat ? 1 : min(batch, uint32_t(t.n) - col);
        const uint64_t src = flat ? off : uint64_t(col) * t.pm;
        const uint64_t dst = flat ? off : uint64_t(col) * t.ldc;
        const uint32_t n = flat ? len : rows * step;
        const uint32_t srcGap = flat ? 0 : (t.pm - t.m) * 4U;
        const uint32_t dstGap = flat ? 0 : (t.ldc - t.m) * 4U;
        DataCopyPadExtParams<float> pad{false, 0, 0, 0};
        DataCopyPad(value, product[src], {rows, len * 4U, srcGap, 0, 0}, pad);
        if (t.beta != 0.0f)
            DataCopyPad(old, c[dst], {rows, len * 4U, dstGap, 0, 0}, pad);
        PipeBarrier<PIPE_ALL>();
        if (t.alpha != 1.0f)
            Muls(value, value, t.alpha, n);
        if (t.beta != 0.0f) {
            Muls(old, old, t.beta, n);
            PipeBarrier<PIPE_V>();
            Add(value, value, old, n);
        }
        PipeBarrier<PIPE_ALL>();
        DataCopyPad(c[dst], value, {rows, len * 4U, 0, dstGap, 0});
        PipeBarrier<PIPE_ALL>();
    }
}

void sgemm_arch22_wholegrid_pack_do(
    uint32_t blocks, void* stream, GM_ADDR a, GM_ADDR b, GM_ADDR workspace, const GemmArch22Tiling& tiling)
{
    GemmArch22Tiling packed = tiling;
    packed.pk = tiling.computeK;
    sgemm_arch22_pack_kernel<<<blocks, nullptr, stream>>>(a, b, workspace, packed);
}

extern "C" __global__ __aicore__ __vector__ void sgemm_arch22_reduce_kernel(GM_ADDR w, GM_ADDR cGm, GemmArch22Tiling t)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GlobalTensor<float> parts, c;
    parts.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(w) + t.productOffset);
    c.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(cGm));
    TPipe pipe;
    TBuf<TPosition::VECCALC> buf;
    constexpr uint32_t kReductionWidth = 128;
    const uint32_t step = (t.m + 7) / 8 * 8;
    pipe.InitBuffer(buf, (t.parts + 1) * kReductionWidth * sizeof(float));
    auto tmp = buf.Get<float>();
    auto old = tmp[t.parts * step];
    const uint32_t bytes = static_cast<uint32_t>(t.m * sizeof(float));
    const uint32_t stride = static_cast<uint32_t>(t.partialStride - t.m) * sizeof(float);
    DataCopyExtParams cp{static_cast<uint16_t>(t.parts), bytes, stride, 0, 0};
    DataCopyExtParams one{1, bytes, 0, 0, 0};
    DataCopyPadExtParams<float> pad{false, 0, 0, 0};
    for (uint32_t col = GetBlockIdx(); col < static_cast<uint32_t>(t.n); col += GetBlockNum()) {
        DataCopyPad(tmp, parts[static_cast<uint64_t>(col) * t.pm], cp, pad);
        if (t.beta != 0.0f)
            DataCopyPad(old, c[static_cast<uint64_t>(col) * t.ldc], one, pad);
        PipeBarrier<PIPE_ALL>();
        for (int i = 1; i < t.parts; ++i) {
            Add(tmp, tmp, tmp[i * step], t.m);
            PipeBarrier<PIPE_V>();
        }
        if (t.alpha != 1.0f)
            Muls(tmp, tmp, t.alpha, t.m);
        if (t.beta != 0.0f) {
            Muls(old, old, t.beta, t.m);
            PipeBarrier<PIPE_V>();
            Add(tmp, tmp, old, t.m);
        }
        PipeBarrier<PIPE_ALL>();
        DataCopyPad(c[static_cast<uint64_t>(col) * t.ldc], tmp, one);
        PipeBarrier<PIPE_ALL>();
    }
}

void sgemm_arch22_wholegrid_epilogue_do(
    uint32_t blocks, void* stream, GM_ADDR workspace, GM_ADDR c, const GemmArch22Tiling& tiling)
{
    if (tiling.parts > 1)
        sgemm_arch22_reduce_kernel<<<blocks, nullptr, stream>>>(workspace, c, tiling);
    else
        sgemm_arch22_wholegrid_epilogue_kernel<<<blocks, nullptr, stream>>>(workspace, c, tiling);
}

// ---- Merged from gemm_wholegrid_nosplit_kernel.cpp ----

// Full-K square output ownership. Public transpose/layout handling is kept in
// the input adapter; each fixed specialization consumes one compact raw
// orientation and produces the same compact [N][M] product.

using namespace AscendC;
using namespace matmul;
namespace {
constexpr int32_t kRows = 256;
constexpr int32_t kCols = 256;
constexpr int32_t kMaxK = 8192;
using Fp32NoTrans = MatmulType<TPosition::GM, CubeFormat::ND, float>;
using Fp32Trans = MatmulType<TPosition::GM, CubeFormat::ND, float, true>;
// NN/NT/TT use baseK=32. TN keeps baseK=64 because aligned TN cases regress with baseK=32.
// baseM x baseN is capped at 64x256 so the fp32 accumulator occupies 64KB of L0C.
// A 128x256 base tile needs the full 128KB and leaves no headroom, which corrupts a
// subset of output tiles on the 2048-and-larger square shapes.
constexpr MatmulShapeParams kShape{kRows, kCols, kMaxK, 64, 256, 32};
constexpr MatmulShapeParams kTnShape{kRows, kCols, kMaxK, 64, 256, 64};
constexpr MatmulFuncParams kWholeGridFunc{
    false, false, false, false, 0, IterateOrder::UNDEF, ScheduleType::INNER_PRODUCT, true, true};
constexpr MatmulBiasParams kWholeGridBias{false};
constexpr MatmulConfig kConfig = GetMMConfig<MatmulConfigMode::CONFIG_NORM>(kShape, kWholeGridFunc, kWholeGridBias);
constexpr MatmulConfig kTnConfig = GetMMConfig<MatmulConfigMode::CONFIG_NORM>(kTnShape, kWholeGridFunc, kWholeGridBias);

constexpr MatmulApiStaticTiling kNnTiling =
    GetMatmulApiTiling<Fp32NoTrans, Fp32NoTrans, Fp32NoTrans, Fp32NoTrans>(kConfig);
constexpr MatmulApiStaticTiling kNtTiling =
    GetMatmulApiTiling<Fp32Trans, Fp32NoTrans, Fp32NoTrans, Fp32NoTrans>(kConfig);
constexpr MatmulApiStaticTiling kTnTiling =
    GetMatmulApiTiling<Fp32NoTrans, Fp32Trans, Fp32NoTrans, Fp32NoTrans>(kTnConfig);
constexpr MatmulApiStaticTiling kTtTiling = GetMatmulApiTiling<Fp32Trans, Fp32Trans, Fp32NoTrans, Fp32NoTrans>(kConfig);
// Small outputs with long reductions benefit from fewer K traversal steps.
constexpr MatmulShapeParams kThinShape{16, 16, kMaxK, 16, 16, 512};
constexpr MatmulConfig kThinConfig =
    GetMMConfig<MatmulConfigMode::CONFIG_NORM>(kThinShape, kWholeGridFunc, kWholeGridBias);
constexpr MatmulApiStaticTiling kThinTiling =
    GetMatmulApiTiling<Fp32NoTrans, Fp32NoTrans, Fp32NoTrans, Fp32NoTrans>(kThinConfig);
using ThinNnMatmul = MatmulImpl<Fp32NoTrans, Fp32NoTrans, Fp32NoTrans, Fp32NoTrans, kThinTiling>;
constexpr MatmulShapeParams kShortShape{kRows, kCols, 128, 128, 128, 64};
constexpr MatmulConfig kShortConfig =
    GetMMConfig<MatmulConfigMode::CONFIG_NORM>(kShortShape, kWholeGridFunc, kWholeGridBias);
constexpr MatmulApiStaticTiling kShortTiling =
    GetMatmulApiTiling<Fp32NoTrans, Fp32NoTrans, Fp32NoTrans, Fp32NoTrans>(kShortConfig);
using ShortNnMatmul = MatmulImpl<Fp32NoTrans, Fp32NoTrans, Fp32NoTrans, Fp32NoTrans, kShortTiling>;
using NnMatmul = MatmulImpl<Fp32NoTrans, Fp32NoTrans, Fp32NoTrans, Fp32NoTrans, kNnTiling>;
using NtMatmul = MatmulImpl<Fp32Trans, Fp32NoTrans, Fp32NoTrans, Fp32NoTrans, kNtTiling>;
using TnMatmul = MatmulImpl<Fp32NoTrans, Fp32Trans, Fp32NoTrans, Fp32NoTrans, kTnTiling>;
using TtMatmul = MatmulImpl<Fp32Trans, Fp32Trans, Fp32NoTrans, Fp32NoTrans, kTtTiling>;

template <bool LeftTrans, bool RightTrans, class MatmulT>
__aicore__ inline void RunSquare(GM_ADDR aGm, GM_ADDR bGm, GM_ADDR cGm, GemmArch22Tiling tiling)
{
    const int32_t nTiles = (tiling.n + tiling.gridRows - 1) / tiling.gridRows;
    const int32_t nTile = static_cast<int32_t>(GetBlockIdx()) % nTiles;
    const int32_t mTiles = (tiling.m + tiling.gridCols - 1) / tiling.gridCols;
    const int32_t mTile = (static_cast<int32_t>(GetBlockIdx()) / nTiles) % mTiles;
    const int32_t part = static_cast<int32_t>(GetBlockIdx()) / (nTiles * mTiles);
    const int32_t kStart = part * tiling.splitDepth;
    const int32_t nBase = nTile * tiling.gridRows;
    const int32_t mBase = mTile * tiling.gridCols;
    const int32_t rows = min(tiling.gridRows, tiling.n - nBase);
    const int32_t cols = min(tiling.gridCols, tiling.m - mBase);
    const int32_t computeK = tiling.computeK;

    GlobalTensor<float> left, right, output;
    auto* b = reinterpret_cast<__gm__ float*>(bGm);
    auto* a = reinterpret_cast<__gm__ float*>(aGm);
    a += RightTrans ? kStart : static_cast<uint64_t>(kStart) * tiling.m;
    b += LeftTrans ? static_cast<uint64_t>(kStart) * tiling.n : kStart;
    if constexpr (LeftTrans) {
        left.SetGlobalBuffer(b + nBase, static_cast<uint64_t>(computeK) * tiling.n - nBase);
    } else {
        left.SetGlobalBuffer(b + static_cast<uint64_t>(nBase) * computeK, static_cast<uint64_t>(rows) * computeK);
    }
    if constexpr (RightTrans) {
        right.SetGlobalBuffer(a + static_cast<uint64_t>(mBase) * computeK, static_cast<uint64_t>(cols) * computeK);
    } else {
        right.SetGlobalBuffer(a + mBase, static_cast<uint64_t>(computeK) * tiling.m - mBase);
    }
    output.SetGlobalBuffer(
        reinterpret_cast<__gm__ float*>(cGm) + part * tiling.partialStride + static_cast<uint64_t>(nBase) * tiling.m +
            mBase,
        static_cast<uint64_t>(rows) * tiling.m);

    TPipe pipe;
    MatmulT matmul;
    matmul.SetSubBlockIdx(0);
    matmul.Init(static_cast<const TCubeTiling*>(nullptr), &pipe);
    matmul.DisableBias();
    matmul.SetOrgShape(LeftTrans ? tiling.n : rows, tiling.m, computeK, computeK, tiling.m);
    matmul.SetSingleShape(rows, cols, min(tiling.splitDepth, computeK - kStart));
    matmul.SetTensorA(left, LeftTrans);
    matmul.SetTensorB(right, RightTrans);
    matmul.IterateAll(output, 0);
    matmul.End();
}
} // namespace

extern "C" __global__ __aicore__ __cube__ void sgemm_arch22_wholegrid_square_nn_kernel(
    GM_ADDR a, GM_ADDR b, GM_ADDR c, GemmArch22Tiling tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    // FP32 Cube defaults to HF32 on some CANN/SOC combinations, which truncates the
    // mantissa and drifts against the FP32 CPU golden over long K reductions.
    AscendC::SetHF32Mode(AscendC::HF32Mode::DISABLE);
    if (tiling.gridRows == 16 && tiling.gridCols == 16 && tiling.computeK >= 512)
        RunSquare<false, false, ThinNnMatmul>(a, b, c, tiling);
    else if (tiling.computeK <= 128)
        RunSquare<false, false, ShortNnMatmul>(a, b, c, tiling);
    else
        RunSquare<false, false, NnMatmul>(a, b, c, tiling);
}
extern "C" __global__ __aicore__ __cube__ void sgemm_arch22_wholegrid_square_nt_kernel(
    GM_ADDR a, GM_ADDR b, GM_ADDR c, GemmArch22Tiling tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    // FP32 Cube defaults to HF32 on some CANN/SOC combinations, which truncates the
    // mantissa and drifts against the FP32 CPU golden over long K reductions.
    AscendC::SetHF32Mode(AscendC::HF32Mode::DISABLE);
    RunSquare<true, false, NtMatmul>(a, b, c, tiling);
}
extern "C" __global__ __aicore__ __cube__ void sgemm_arch22_wholegrid_square_tn_kernel(
    GM_ADDR a, GM_ADDR b, GM_ADDR c, GemmArch22Tiling tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    // FP32 Cube defaults to HF32 on some CANN/SOC combinations, which truncates the
    // mantissa and drifts against the FP32 CPU golden over long K reductions.
    AscendC::SetHF32Mode(AscendC::HF32Mode::DISABLE);
    RunSquare<false, true, TnMatmul>(a, b, c, tiling);
}
extern "C" __global__ __aicore__ __cube__ void sgemm_arch22_wholegrid_square_tt_kernel(
    GM_ADDR a, GM_ADDR b, GM_ADDR c, GemmArch22Tiling tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    // FP32 Cube defaults to HF32 on some CANN/SOC combinations, which truncates the
    // mantissa and drifts against the FP32 CPU golden over long K reductions.
    AscendC::SetHF32Mode(AscendC::HF32Mode::DISABLE);
    RunSquare<true, true, TtMatmul>(a, b, c, tiling);
}

void sgemm_arch22_wholegrid_nosplit_do(
    uint32_t blocks, void* stream, GM_ADDR a, GM_ADDR b, GM_ADDR c, const GemmArch22Tiling& tiling)
{
    if (tiling.transB == 0) {
        if (tiling.transA == 0) {
            sgemm_arch22_wholegrid_square_nn_kernel<<<blocks, nullptr, stream>>>(a, b, c, tiling);
        } else {
            sgemm_arch22_wholegrid_square_tn_kernel<<<blocks, nullptr, stream>>>(a, b, c, tiling);
        }
    } else if (tiling.transA == 0) {
        sgemm_arch22_wholegrid_square_nt_kernel<<<blocks, nullptr, stream>>>(a, b, c, tiling);
    } else {
        sgemm_arch22_wholegrid_square_tt_kernel<<<blocks, nullptr, stream>>>(a, b, c, tiling);
    }
}
