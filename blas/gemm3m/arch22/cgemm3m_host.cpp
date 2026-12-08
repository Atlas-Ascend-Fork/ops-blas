/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <algorithm>
#include <array>
#include <cstdint>

#include "cann_ops_blas.h"
#include "common/arch/hardware.h"
#include "common/helper/aclblas_handle_internal.h"
#include "common/helper/host_utils.h"
#include "log/log.h"
#include "gemm/arch22/cgemm_kernel.h"
#include "cgemm3m_kernel.h"
#include "gemm_strided_batched/arch22/gemm_strided_batched_tiling.h"

namespace {
constexpr const char* OP_TAG = "aclblasCgemm3m";
constexpr uint32_t PLANE_ALIGNMENT = 16U;
constexpr uint32_t MAX_K_PER_GEMM = 1024U;
constexpr uint32_t MAX_K_FOR_SCALED_PRODUCT = 128U;
constexpr uint32_t DIRECT_DIM_LIMIT = 32U;
constexpr uint64_t DIRECT_INPUT_BYTES = 32ULL * 1024ULL;
constexpr uint64_t SCRATCH_MARGIN = 4ULL * 1024ULL * 1024ULL;
constexpr uint32_t PRODUCT_COUNT = 3U;

struct Cgemm3mWorkspace {
    CBlas3SplitTilingData splitA{};
    CBlas3SplitTilingData splitB{};
    std::array<GM_ADDR, PRODUCT_COUNT> a{};
    std::array<GM_ADDR, PRODUCT_COUNT> b{};
    std::array<GM_ADDR, PRODUCT_COUNT> product{};
    GM_ADDR partial = nullptr;
    GM_ADDR scratch = nullptr;
    size_t scratchBytes = 0;
    uint64_t outputFloats = 0;
    uint64_t planeStride = 0;
    uint32_t outputLd = 0;
    uint32_t reductionParts = 1U;
    uint32_t paddedColumnsA = 0;
    uint32_t paddedColumnsB = 0;
};

bool ValidTranspose(aclblasOperation_t op) { return op == ACLBLAS_OP_N || op == ACLBLAS_OP_T || op == ACLBLAS_OP_C; }

uint32_t AlignPlane(uint32_t rows) { return (rows + PLANE_ALIGNMENT - 1U) / PLANE_ALIGNMENT * PLANE_ALIGNMENT; }

CBlas3SplitTilingData MakeSplit(aclblasOperation_t trans, int rows, int cols, int ld)
{
    CBlas3SplitTilingData split{};
    split.rows = trans == ACLBLAS_OP_N ? rows : cols;
    split.cols = trans == ACLBLAS_OP_N ? cols : rows;
    split.lda = ld;
    split.packedLd = AlignPlane(split.rows);
    split.negateImag = trans == ACLBLAS_OP_C;
    return split;
}

aclblasStatus_t PlanWorkspace(_aclblas_handle* handle, Cgemm3mWorkspace& ws, int m, int n, bool splitK, bool useBatch)
{
    constexpr uint64_t maxFloats = ACLBLAS_MAX_WORKSPACE_SIZE / sizeof(float);
    ws.outputLd = AlignPlane(m);
    const uint64_t aFloats = static_cast<uint64_t>(ws.splitA.packedLd) * (ws.splitA.cols + ws.paddedColumnsA);
    const uint64_t bFloats = static_cast<uint64_t>(ws.splitB.packedLd) * (ws.splitB.cols + ws.paddedColumnsB);
    ws.outputFloats = static_cast<uint64_t>(ws.outputLd) * n;
    if (aFloats > maxFloats || bFloats > maxFloats || ws.outputFloats > maxFloats) {
        OP_LOGE(OP_TAG, "packed plane exceeds the workspace limit: m=%d n=%d", m, n);
        return ACLBLAS_STATUS_ALLOC_FAILED;
    }

    // The sub-handle confines the real GEMM workspace to a separate slice.
    const uint64_t scratchFloats = useBatch ? 0U : 2U * (aFloats + bFloats + 4U * ws.outputFloats) + SCRATCH_MARGIN;
    const uint64_t productFloats = ws.outputFloats * ws.reductionParts;
    ws.planeStride = aFloats + bFloats + productFloats;
    const uint64_t totalFloats = PRODUCT_COUNT * ws.planeStride + (splitK ? ws.outputFloats : 0U) + scratchFloats;
    if (totalFloats > maxFloats) {
        OP_LOGE(OP_TAG, "temporary product planes exceed the workspace limit: m=%d n=%d", m, n);
        return ACLBLAS_STATUS_ALLOC_FAILED;
    }
    const auto status = EnsureDefaultWorkspace(handle, totalFloats * sizeof(float));
    if (status != ACLBLAS_STATUS_SUCCESS) {
        return status;
    }
    auto* next = static_cast<GM_ADDR>(GetEffectiveWorkspace(handle));
    if (next == nullptr) {
        return ACLBLAS_STATUS_INTERNAL_ERROR;
    }
    const auto take = [&next](uint64_t count) {
        auto* begin = next;
        next += count * sizeof(float);
        return begin;
    };
    for (uint32_t i = 0; i < PRODUCT_COUNT; ++i) {
        ws.a[i] = take(aFloats);
        ws.b[i] = take(bFloats);
        ws.product[i] = take(productFloats);
    }
    if (splitK) {
        ws.partial = take(ws.outputFloats);
    }
    ws.scratch = next;
    ws.scratchBytes = scratchFloats * sizeof(float);
    return ACLBLAS_STATUS_SUCCESS;
}

GM_ADDR DeviceAddress(const aclblasComplex* ptr) { return reinterpret_cast<GM_ADDR>(const_cast<aclblasComplex*>(ptr)); }

uint32_t KBlock(uint32_t length, uint32_t limit, bool avoidTransposedDirect)
{
    const uint32_t count = std::min(limit, length);
    // The shared real GEMM's aligned left-transpose route can use unaligned
    // input offsets. Keep the same guard as the arch22 complex GEMM.
    return avoidTransposedDirect && count % 8U == 0U ? count - 4U : count;
}

struct ProductPlan {
    aclblasOperation_t ta;
    aclblasOperation_t tb;
    uint32_t kLimit = MAX_K_PER_GEMM;
    bool avoidTransposedDirect = false;
    bool useBatch = false;
    bool splitK = false;
    int cubeM = 0;
    int cubeN = 0;
    int cubeK = 0;
    bool paddedDmaSupported = false;
    bool padOutput = false;
    bool padRowsA = false;
    bool padRowsB = false;
    bool compactSquare = false;
    bool narrowOutput = false;
    bool narrowOutputTile = false;
    bool shortM = false;
    bool shortN = false;
    bool mediumGrid = false;
    bool useCube = false;
};

bool UseSquareCube(const ProductPlan& plan, int m, int n, int k)
{
    // A 2-by-2 grid of 128-by-128 tiles per product fits all three products in one Cube wave.
    return m == 256 && m == n && n == k && plan.ta == ACLBLAS_OP_N && plan.tb == ACLBLAS_OP_N;
}

void ChooseReduction(ProductPlan& plan, int m, int n, int k, const aclblasComplex& alpha)
{
    plan.avoidTransposedDirect = plan.tb == ACLBLAS_OP_T && m % 16 == 0 && n % 16 == 0;
    // Shorter reductions limit the rounding error before an amplifying complex scale.
    const bool largeAlpha = alpha.real > 16.0F || alpha.real < -16.0F || alpha.imag > 16.0F || alpha.imag < -16.0F;
    constexpr int longReduction = 768;
    plan.kLimit = largeAlpha && k >= longReduction ? MAX_K_FOR_SCALED_PRODUCT : MAX_K_PER_GEMM;
    const auto order = static_cast<uint32_t>(k);
    const bool alignedSquare = m == n && n == k && order >= 256U && (order & (order - 1U)) == 0U;
    const auto count = KBlock(order, plan.kLimit, plan.avoidTransposedDirect);
    const bool singleReduction =
        alignedSquare && order <= MAX_K_PER_GEMM && count == order && !UseSquareCube(plan, m, n, k);
    plan.useBatch = !largeAlpha && k <= 4096 && !singleReduction;
    plan.splitK = !plan.useBatch && count < order;
}

bool PadShortOutput(const ProductPlan& plan, int m, int n, int k)
{
    const int shortSide = std::min(m, n);
    const int longSide = std::max(m, n);
    return plan.useBatch && plan.paddedDmaSupported && shortSide >= 32 && shortSide <= 128 && longSide >= 256 &&
           longSide <= 4096 && k <= 128;
}

bool PadLongOutput(const ProductPlan& plan, int m, int n, int k)
{
    return plan.useBatch && plan.paddedDmaSupported && m >= 16 && n >= 16 && m <= 128 && n <= 128 && k >= 1024 &&
           AlignPlane(m) - m <= 2U && AlignPlane(n) - n <= 2U;
}

bool PadShortReduction(const ProductPlan& plan, const Cgemm3mWorkspace& ws, int m, int n, int k)
{
    // Short-K multi-column packing already clears padded rows. Physical columns need explicit zeros.
    const bool aReductionPadding = plan.ta == ACLBLAS_OP_N || ws.splitA.cols >= 512U;
    const bool bReductionPadding = plan.tb == ACLBLAS_OP_T || ws.splitB.cols >= 512U;
    return plan.useBatch && m >= 32 && n >= 32 && std::max(m, n) >= 512 && k <= 128 && aReductionPadding &&
           bReductionPadding && plan.paddedDmaSupported;
}

bool CompactTransposeGrid(const ProductPlan& plan, bool padLong, int k)
{
    return padLong && plan.ta == ACLBLAS_OP_N && plan.tb == ACLBLAS_OP_T && plan.cubeM <= 32 && plan.cubeN >= 80 &&
           plan.cubeN <= 96 && k <= 2048;
}

void SetPlanePadding(ProductPlan& plan, Cgemm3mWorkspace& ws, int m, int n, int k)
{
    const auto extraK = static_cast<uint32_t>(plan.cubeK - k);
    const bool normalA = plan.ta == ACLBLAS_OP_N;
    const bool transposedB = plan.tb == ACLBLAS_OP_T;
    ws.paddedColumnsA = normalA ? extraK : static_cast<uint32_t>(plan.cubeM - m);
    ws.paddedColumnsB = transposedB ? extraK : static_cast<uint32_t>(plan.cubeN - n);
    plan.padRowsA = normalA ? plan.cubeM != m : plan.cubeK != k;
    plan.padRowsB = transposedB ? plan.cubeN != n : plan.cubeK != k;
}

void SetReductionParts(ProductPlan& plan, Cgemm3mWorkspace& ws, int m, int n, bool padLong, bool compactTranspose)
{
    const bool parallelReduction = plan.useBatch && plan.narrowOutput && m >= 16 && n >= 16;
    const bool padSmallGrid = padLong && (plan.cubeM != m || plan.cubeN != n);
    ws.reductionParts = parallelReduction ? (padSmallGrid ? 6U : 4U) : 1U;
    if (compactTranspose) {
        ws.reductionParts = 3U;
    }
    plan.narrowOutputTile = (plan.narrowOutput && !parallelReduction) || compactTranspose;
}

void SetPackedDimensions(ProductPlan& plan, Cgemm3mWorkspace& ws, int m, int n, int k)
{
    constexpr uint32_t maxDmaLd = 0xffffffffU / sizeof(aclblasComplex);
    plan.paddedDmaSupported = ws.splitA.lda <= maxDmaLd && ws.splitB.lda <= maxDmaLd;
    const bool padShort = PadShortOutput(plan, m, n, k);
    const bool padLong = PadLongOutput(plan, m, n, k);
    plan.padOutput = padShort || padLong;
    plan.cubeM = plan.padOutput ? static_cast<int>(AlignPlane(m)) : m;
    plan.cubeN = plan.padOutput ? static_cast<int>(AlignPlane(n)) : n;
    const bool compactTranspose = CompactTransposeGrid(plan, padLong, k);
    const bool alignLongK = padLong && (AlignPlane(k) - k <= 2U || compactTranspose);
    const bool padReduction = padShort || alignLongK || PadShortReduction(plan, ws, m, n, k);
    plan.cubeK = padReduction ? static_cast<int>(AlignPlane(k)) : k;

    SetPlanePadding(plan, ws, m, n, k);

    plan.narrowOutput = m <= 128 && n <= 128 && k >= 1024;
    SetReductionParts(plan, ws, m, n, padLong, compactTranspose);
}

bool UseMediumCubeGrid(const ProductPlan& plan)
{
    return plan.cubeM >= 128 && plan.cubeM <= 256 && plan.cubeN >= 128 && plan.cubeN <= 256 && plan.cubeK >= 512 &&
           plan.cubeK <= 2048 && plan.ta == ACLBLAS_OP_N && plan.tb == ACLBLAS_OP_N;
}

void ChooseCube(ProductPlan& plan, int m, int n, int k)
{
    const bool padChanged = plan.cubeM != m || plan.cubeN != n || plan.cubeK != k;
    const bool narrowSide = (padChanged && plan.cubeK <= 128) || plan.cubeK >= 1024;
    plan.shortM = narrowSide && plan.cubeM <= 64 && plan.cubeN >= 256;
    plan.shortN = narrowSide && plan.cubeN <= 64 && plan.cubeM >= 256;
    plan.mediumGrid = UseMediumCubeGrid(plan);
    const bool cubeShape = plan.narrowOutput || plan.shortM || plan.shortN || plan.mediumGrid || plan.cubeK <= 128 ||
                           UseSquareCube(plan, m, n, k);
    // The shared batched backend chooses Cube above this work threshold.
    if (plan.cubeK > 0) {
        plan.useCube = plan.useBatch && cubeShape && static_cast<int64_t>(plan.cubeM) * plan.cubeN > 4096 / plan.cubeK;
    }
}

bool UseCompactSquare(const ProductPlan& plan, int m, int n, int k)
{
    return plan.useBatch && m == n && n == k && m >= 64 && m <= 128 && (m % 16) == 0;
}

bool UseTallBPack(const Cgemm3mWorkspace& ws, const ProductPlan& plan, uint32_t packBlocks)
{
    return plan.useBatch && plan.cubeK <= 128 && plan.paddedDmaSupported && packBlocks >= 16U &&
           ws.splitA.packedLd >= 320U && ws.splitA.packedLd <= 512U && ws.splitA.cols <= 128U &&
           ws.splitB.packedLd >= 1024U && ws.splitB.packedLd <= 4096U && ws.splitB.cols <= 128U;
}

void PackOperands(
    _aclblas_handle* handle, const aclblasComplex* a, const aclblasComplex* b, const Cgemm3mWorkspace& ws,
    const ProductPlan& plan, uint32_t cores)
{
    const uint32_t packBlocks = std::min(cores, std::max(ws.splitA.cols, ws.splitB.cols));
    const bool parallelPack = packBlocks >= 16U && ws.splitA.packedLd <= 128U && ws.splitB.packedLd <= 128U &&
                              ws.splitA.cols <= 128U && ws.splitB.cols >= 2048U;
    const bool tallBPack = UseTallBPack(ws, plan, packBlocks);
    if ((plan.padOutput && (plan.padRowsA || plan.padRowsB || parallelPack)) ||
        (plan.compactSquare && plan.paddedDmaSupported) || tallBPack) {
        cgemm3m_padded_split_kernel_do(
            packBlocks, handle->stream, DeviceAddress(a), ws.a[0], ws.a[1], ws.a[2], DeviceAddress(b), ws.b[0], ws.b[1],
            ws.b[2], ws.splitA, ws.splitB, ws.paddedColumnsA, ws.paddedColumnsB, plan.padRowsA, plan.padRowsB);
    } else {
        cgemm3m_split_kernel_do(
            packBlocks, handle->stream, DeviceAddress(a), ws.a[0], ws.a[1], ws.a[2], DeviceAddress(b), ws.b[0], ws.b[1],
            ws.b[2], ws.splitA, ws.splitB, ws.paddedColumnsA, ws.paddedColumnsB);
    }
}

Cgemm3mCubeTile SelectCubeTile(const ProductPlan& plan)
{
    if (plan.shortM || plan.shortN) {
        return plan.shortM ? Cgemm3mCubeTile::ShortM : Cgemm3mCubeTile::ShortN;
    }
    if (plan.mediumGrid) {
        // A 128-column strip keeps this output grid within one Cube wave.
        const bool useStrip = plan.cubeM > 128 && plan.cubeM <= 160 && plan.cubeN > 192;
        return useStrip ? Cgemm3mCubeTile::ShortM : Cgemm3mCubeTile::Medium;
    }
    return (plan.narrowOutputTile || plan.compactSquare) ? Cgemm3mCubeTile::Narrow : Cgemm3mCubeTile::Standard;
}

void LaunchStandardCubeProducts(void* stream, const Cgemm3mWorkspace& ws, const ProductPlan& plan, uint32_t cubeCores)
{
    const int64_t stride = static_cast<int64_t>(ws.planeStride);
    const GemmSb22Tiling tiling{
        plan.cubeM,
        plan.cubeN,
        plan.cubeK,
        static_cast<int>(ws.splitA.packedLd),
        static_cast<int>(ws.splitB.packedLd),
        static_cast<int>(ws.outputLd),
        plan.ta != ACLBLAS_OP_N,
        plan.tb != ACLBLAS_OP_N,
        PRODUCT_COUNT,
        static_cast<int>(ws.outputLd),
        stride,
        stride,
        stride,
        1.0F,
        0.0F};
    GemmSb22Cube(cubeCores, stream, ws.a[0], ws.b[0], ws.product[0], tiling);
}

void LaunchCubeProducts(void* stream, const Cgemm3mWorkspace& ws, const ProductPlan& plan, uint32_t cubeCores)
{
    const auto tile = SelectCubeTile(plan);
    if (tile == Cgemm3mCubeTile::Standard && ws.reductionParts == 1U) {
        LaunchStandardCubeProducts(stream, ws, plan, cubeCores);
        return;
    }
    const Cgemm3mCubeTilingData tiling{
        plan.cubeM,
        plan.cubeN,
        plan.cubeK,
        static_cast<int32_t>(ws.splitA.packedLd),
        static_cast<int32_t>(ws.splitB.packedLd),
        static_cast<int32_t>(ws.outputLd),
        plan.ta != ACLBLAS_OP_N,
        plan.tb != ACLBLAS_OP_N,
        PRODUCT_COUNT,
        ws.reductionParts,
        ws.planeStride};
    cgemm3m_cube_kernel_do(cubeCores, stream, ws.a[0], ws.b[0], ws.product[0], tiling, tile);
}

aclblasStatus_t LaunchBatchProducts(_aclblas_handle* handle, const Cgemm3mWorkspace& ws, const ProductPlan& plan)
{
    constexpr float one = 1.0F;
    constexpr float zero = 0.0F;
    const int64_t stride = static_cast<int64_t>(ws.planeStride);
    return aclblasSgemmStridedBatched(
        handle, plan.ta, plan.tb, plan.cubeM, plan.cubeN, plan.cubeK, &one, reinterpret_cast<float*>(ws.a[0]),
        ws.splitA.packedLd, stride, reinterpret_cast<float*>(ws.b[0]), ws.splitB.packedLd, stride, &zero,
        reinterpret_cast<float*>(ws.product[0]), ws.outputLd, stride, PRODUCT_COUNT);
}

aclblasStatus_t ComputeSplitProducts(
    _aclblas_handle* handle, const Cgemm3mWorkspace& ws, const ProductPlan& plan, int m, int n, int k, uint32_t cores)
{
    constexpr float one = 1.0F;
    constexpr float zero = 0.0F;
    const auto ta = plan.ta;
    const auto tb = plan.tb;
    _aclblas_handle realHandle{};
    realHandle.stream = handle->stream;
    realHandle.workspace = ws.scratch;
    realHandle.workspace_size = ws.scratchBytes;
    realHandle.workspace_owner = AclblasWorkspaceOwner::User;
    const uint64_t aStride = ta == ACLBLAS_OP_N ? ws.splitA.packedLd : 1U;
    const uint64_t bStride = tb == ACLBLAS_OP_N ? 1U : ws.splitB.packedLd;
    constexpr uint64_t accumChunk = 1024U;
    const uint64_t chunks = (ws.outputFloats + accumChunk - 1U) / accumChunk;
    const auto blocks = static_cast<uint32_t>(std::min<uint64_t>(cores, chunks));
    for (uint32_t base = 0; base < static_cast<uint32_t>(k);) {
        const uint32_t count = KBlock(k - base, plan.kLimit, plan.avoidTransposedDirect);
        for (uint32_t i = 0; i < PRODUCT_COUNT; ++i) {
            const auto* aPlane = reinterpret_cast<const float*>(ws.a[i]) + base * aStride;
            const auto* bPlane = reinterpret_cast<const float*>(ws.b[i]) + base * bStride;
            GM_ADDR output = base == 0U ? ws.product[i] : ws.partial;
            const auto status = aclblasSgemmEx(
                &realHandle, ta, tb, m, n, count, &one, aPlane, ACL_FLOAT, ws.splitA.packedLd, bPlane, ACL_FLOAT,
                ws.splitB.packedLd, &zero, output, ACL_FLOAT, ws.outputLd);
            if (status != ACLBLAS_STATUS_SUCCESS) {
                OP_LOGE(OP_TAG, "real GEMM failed: product=%u kOffset=%u status=%d", i, base, static_cast<int>(status));
                return status;
            }
            if (base != 0U) {
                cgemm3m_accum_kernel_do(blocks, handle->stream, ws.product[i], output, {ws.outputFloats});
            }
        }
        base += count;
    }
    return ACLBLAS_STATUS_SUCCESS;
}

aclblasStatus_t ComputeProducts(
    _aclblas_handle* handle, aclblasOperation_t transa, aclblasOperation_t transb, int m, int n, int k,
    const aclblasComplex* a, const aclblasComplex* b, const aclblasComplex& alpha, Cgemm3mWorkspace& ws, uint32_t cores)
{
    ProductPlan plan{
        transa == ACLBLAS_OP_N ? ACLBLAS_OP_N : ACLBLAS_OP_T, transb == ACLBLAS_OP_N ? ACLBLAS_OP_N : ACLBLAS_OP_T};
    ChooseReduction(plan, m, n, k, alpha);
    SetPackedDimensions(plan, ws, m, n, k);
    const auto status = PlanWorkspace(handle, ws, m, plan.cubeN, plan.splitK, plan.useBatch);
    if (status != ACLBLAS_STATUS_SUCCESS) {
        return status;
    }
    ChooseCube(plan, m, n, k);
    plan.compactSquare = UseCompactSquare(plan, m, n, k);
    const uint32_t cubeCores = plan.useCube ? GetAicCoreCount() : 0U;
    if (plan.useCube && cubeCores == 0U) {
        return ACLBLAS_STATUS_INTERNAL_ERROR;
    }
    PackOperands(handle, a, b, ws, plan, cores);
    if (plan.useCube) {
        LaunchCubeProducts(handle->stream, ws, plan, cubeCores);
        return ACLBLAS_STATUS_SUCCESS;
    }
    if (plan.useBatch) {
        return LaunchBatchProducts(handle, ws, plan);
    }
    return ComputeSplitProducts(handle, ws, plan, m, n, k, cores);
}

uint32_t DirectTranspose(aclblasOperation_t trans)
{
    return trans == ACLBLAS_OP_N ? 0U : (trans == ACLBLAS_OP_T ? 1U : 2U);
}

uint64_t AlignUbBytes(uint64_t bytes)
{
    return (bytes + CGEMM3M_UB_BLOCK_BYTES - 1U) / CGEMM3M_UB_BLOCK_BYTES * CGEMM3M_UB_BLOCK_BYTES;
}

bool SetUbBufferSizes(
    Cgemm3mDirectTilingData& t, uint64_t aBytes, uint64_t bBytes, uint64_t cBytes, uint64_t vectorBytes)
{
    constexpr uint64_t ubBytes = HardwareInfo<ArchType::ASCEND_V220>::ubSize;
    if (aBytes + bBytes + cBytes + vectorBytes > ubBytes) {
        return false;
    }
    t.aBufferBytes = static_cast<uint32_t>(aBytes);
    t.bBufferBytes = static_cast<uint32_t>(bBytes);
    t.cBufferBytes = static_cast<uint32_t>(cBytes);
    t.vectorBufferBytes = static_cast<uint32_t>(vectorBytes);
    return true;
}

bool PlanDirectUb(Cgemm3mDirectTilingData& t)
{
    if (t.m > DIRECT_DIM_LIMIT || t.n > DIRECT_DIM_LIMIT || t.k > DIRECT_DIM_LIMIT) {
        return false;
    }
    const uint64_t aBytes = static_cast<uint64_t>(t.lda) * (t.ta == 0U ? t.k : t.m) * sizeof(aclblasComplex);
    const uint64_t bBytes = static_cast<uint64_t>(t.ldb) * (t.tb == 0U ? t.n : t.k) * sizeof(aclblasComplex);
    if (aBytes + bBytes > DIRECT_INPUT_BYTES) {
        return false;
    }
    const uint64_t cBytes = static_cast<uint64_t>(t.m) * sizeof(aclblasComplex);
    const bool useVector = t.ta == 0U && t.lda % 8U == 0U && t.m >= 8U && t.m <= CGEMM3M_VECTOR_ROWS && t.k >= 8U;
    uint64_t aBufferBytes = AlignUbBytes(aBytes);
    uint64_t vectorBytes = 0U;
    if (useVector) {
        constexpr uint64_t repeatBytes = CGEMM3M_DIRECT_REPEAT_BYTES;
        aBufferBytes = (aBytes + repeatBytes - 1U) / repeatBytes * repeatBytes;
        const uint64_t planeBytes = aBufferBytes / 2U;
        vectorBytes = PRODUCT_COUNT * (planeBytes + CGEMM3M_VECTOR_ROWS * sizeof(float));
    }
    if (!SetUbBufferSizes(t, aBufferBytes, AlignUbBytes(bBytes), AlignUbBytes(cBytes), vectorBytes)) {
        return false;
    }
    t.aCopyBytes = static_cast<uint32_t>(aBytes);
    t.bCopyBytes = static_cast<uint32_t>(bBytes);
    t.cCopyBytes = static_cast<uint32_t>(cBytes);
    return true;
}

bool UsePreciseDot(const Cgemm3mDirectTilingData& t)
{
    constexpr uint64_t maxAmplifiedOutput = 16384;
    constexpr uint64_t maxSmallOutput = 256;
    constexpr uint32_t maxReduction = 2048;
    constexpr uint64_t maxDmaLd = 0xffffffffULL / sizeof(aclblasComplex);
    if (t.k > maxReduction || t.lda > maxDmaLd || t.ldb > maxDmaLd) {
        return false;
    }
    const uint64_t outputs = static_cast<uint64_t>(t.m) * t.n;
    const bool amplified = t.alphaRe > 16.0F || t.alphaRe < -16.0F || t.alphaIm > 16.0F || t.alphaIm < -16.0F;
    const bool scaled = t.alphaRe != 1.0F || t.alphaIm != 0.0F || t.betaRe != 0.0F || t.betaIm != 0.0F;
    // The small output makes compensated dot products affordable when the
    // scalar magnifies real-product rounding or beta creates cancellation.
    return (amplified && outputs <= maxAmplifiedOutput) || (scaled && outputs <= maxSmallOutput && t.k >= 64U);
}

bool PlanPreciseDotUb(Cgemm3mDirectTilingData& t)
{
    // Strided DMA stores each complex value in a separate UB block.
    constexpr uint64_t elementBytes = sizeof(aclblasComplex);
    constexpr uint64_t blockBytes = CGEMM3M_UB_BLOCK_BYTES;
    const uint64_t aStride = (t.ta != 0U || t.lda == 1U) ? elementBytes : blockBytes;
    const uint64_t bStride = (t.tb == 0U || t.ldb == 1U) ? elementBytes : blockBytes;
    const uint64_t aBytes = static_cast<uint64_t>(t.k) * aStride;
    const uint64_t bBytes = static_cast<uint64_t>(t.k) * bStride;
    const uint64_t cBytes = CGEMM3M_DOT_ROWS_PER_TILE * elementBytes;
    return SetUbBufferSizes(t, AlignUbBytes(aBytes), AlignUbBytes(bBytes), AlignUbBytes(cBytes), 0U);
}

aclblasStatus_t LaunchStatus()
{
    const auto error = aclrtGetLastError(ACL_RT_THREAD_LEVEL);
    if (error != ACL_SUCCESS) {
        OP_LOGE(OP_TAG, "kernel launch failed: %d", error);
        return ACLBLAS_STATUS_EXECUTION_FAILED;
    }
    return ACLBLAS_STATUS_SUCCESS;
}

aclblasStatus_t ValidateArguments(
    aclblasHandle_t handle, aclblasOperation_t transa, aclblasOperation_t transb, int m, int n, int k,
    const aclblasComplex* alpha, int lda, int ldb, const aclblasComplex* beta, int ldc)
{
    if (handle == nullptr) {
        OP_LOGE(OP_TAG, "handle must not be nullptr");
        return ACLBLAS_STATUS_HANDLE_IS_NULLPTR;
    }
    if (!ValidTranspose(transa) || !ValidTranspose(transb)) {
        OP_LOGE(
            OP_TAG, "transa=%d and transb=%d must each be ACLBLAS_OP_N, ACLBLAS_OP_T or ACLBLAS_OP_C",
            static_cast<int>(transa), static_cast<int>(transb));
        return ACLBLAS_STATUS_INVALID_ENUM;
    }
    if (m < 0 || n < 0 || k < 0) {
        OP_LOGE(OP_TAG, "m, n and k must be non-negative: m=%d n=%d k=%d", m, n, k);
        return ACLBLAS_STATUS_INVALID_VALUE;
    }

    const int ldaMin = std::max(1, transa == ACLBLAS_OP_N ? m : k);
    const int ldbMin = std::max(1, transb == ACLBLAS_OP_N ? k : n);
    const int ldcMin = std::max(1, m);
    if (lda < ldaMin || ldb < ldbMin || ldc < ldcMin) {
        OP_LOGE(
            OP_TAG, "invalid leading dimensions: lda=%d (minimum %d), ldb=%d (minimum %d), ldc=%d (minimum %d)", lda,
            ldaMin, ldb, ldbMin, ldc, ldcMin);
        return ACLBLAS_STATUS_INVALID_VALUE;
    }
    if (alpha == nullptr || beta == nullptr) {
        OP_LOGE(OP_TAG, "%s must not be nullptr", alpha == nullptr ? "alpha" : "beta");
        return ACLBLAS_STATUS_INVALID_VALUE;
    }
    return ACLBLAS_STATUS_SUCCESS;
}

bool UseSingleWaveUpdate(const Cgemm3mCombineTilingData& t, uint32_t blocks)
{
    // Keep the wider buffer out of the general epilogue.
    constexpr uint32_t streamedTile = 2048U;
    constexpr uint32_t singleWaveTile = 3072U;
    if (blocks == 0U || t.reductionParts != 1U || t.ldc != t.m || t.m != t.n || t.m < 256U || t.m > 384U ||
        t.ldRe == t.m || t.alphaRe != -1.0F || t.alphaIm != 0.0F || t.betaRe != 1.0F || t.betaIm != 0.0F) {
        return false;
    }
    const uint32_t columnsPerCore = (t.n + blocks - 1U) / blocks;
    const uint64_t elementsPerCore = static_cast<uint64_t>(columnsPerCore) * t.ldRe;
    return elementsPerCore > streamedTile && elementsPerCore <= singleWaveTile;
}

bool UseAlignedOutput(const Cgemm3mCombineTilingData& t, const Cgemm3mWorkspace& ws, GM_ADDR c, uint32_t k)
{
    constexpr uintptr_t dmaAlignment = 32U;
    return k <= 128U && t.m >= 2048U && t.n >= 2048U && t.ldRe == t.m && t.ldc == t.m &&
           (reinterpret_cast<uintptr_t>(c) % dmaAlignment) == 0U &&
           (reinterpret_cast<uintptr_t>(ws.product[0]) % dmaAlignment) == 0U;
}

bool UseGroupedOutput(const Cgemm3mCombineTilingData& t)
{
    if (t.ldc != t.m || t.ldRe == t.m) {
        return false;
    }
    const bool wideSkinny = t.m >= 32U && t.m <= 64U && t.n >= 2048U;
    // The padded columns fit in one streamed tile per vector core on A2/A3.
    const bool mediumWidth = t.ldRe == 128U && t.n >= 384U && t.n <= 512U;
    return wideSkinny || mediumWidth;
}

bool UseTallSkinnyOutput(const Cgemm3mCombineTilingData& t)
{
    return t.m > 2048U && t.m <= 4096U && t.n >= 32U && t.n <= 128U;
}

void CombineProducts(
    void* stream, const Cgemm3mWorkspace& ws, GM_ADDR c, const Cgemm3mDirectTilingData& d, uint32_t blocks,
    bool hasProduct)
{
    const Cgemm3mCombineTilingData tiling{
        d.m,
        d.n,
        d.ldc,
        ws.outputLd,
        ws.outputLd,
        hasProduct ? 1U : 0U,
        d.alphaRe,
        d.alphaIm,
        d.betaRe,
        d.betaIm,
        ws.reductionParts,
        ws.reductionParts > 1U ? static_cast<uint32_t>(ws.outputFloats) : 0U};
    if (!hasProduct) {
        cgemm3m_combine_kernel_do(blocks, stream, nullptr, nullptr, nullptr, c, tiling);
        return;
    }
    const bool unitScalars = d.alphaRe == 1.0F && d.alphaIm == 0.0F && d.betaRe == 0.0F && d.betaIm == 0.0F;
    const bool groupedColumns = UseGroupedOutput(tiling);
    const bool shortSkinny = d.k <= 128U && (groupedColumns || UseTallSkinnyOutput(tiling));
    if (unitScalars && UseAlignedOutput(tiling, ws, c, d.k)) {
        cgemm3m_aligned_combine_do(blocks, stream, ws.product[0], ws.product[1], ws.product[2], c, tiling);
    } else if (UseSingleWaveUpdate(tiling, blocks)) {
        cgemm3m_single_wave_combine_do(blocks, stream, ws.product[0], ws.product[1], ws.product[2], c, tiling);
    } else if (unitScalars && shortSkinny) {
        cgemm3m_skinny_combine_do(
            blocks, stream, ws.product[0], ws.product[1], ws.product[2], c, tiling, groupedColumns);
    } else if (unitScalars && ws.reductionParts > 1U && d.ldc == d.m) {
        cgemm3m_reduce_combine_do(blocks, stream, ws.product[0], ws.product[1], ws.product[2], c, tiling);
    } else {
        cgemm3m_combine_kernel_do(blocks, stream, ws.product[0], ws.product[1], ws.product[2], c, tiling);
    }
}

bool LaunchDirectProduct(
    void* stream, Cgemm3mDirectTilingData direct, GM_ADDR a, GM_ADDR b, GM_ADDR c, uint32_t cores, uint32_t blocks)
{
    if (UsePreciseDot(direct)) {
        if (!PlanPreciseDotUb(direct)) {
            return false;
        }
        constexpr uint32_t rowsPerTile = CGEMM3M_DOT_ROWS_PER_TILE;
        const uint64_t rowTiles = (static_cast<uint64_t>(direct.m) + rowsPerTile - 1U) / rowsPerTile;
        const uint64_t tiles = rowTiles * direct.n;
        const auto dotBlocks = static_cast<uint32_t>(std::min<uint64_t>(cores, tiles));
        cgemm3m_precise_dot_kernel_do(dotBlocks, stream, a, b, c, direct);
        return true;
    }
    if (PlanDirectUb(direct)) {
        cgemm3m_direct_kernel_do(blocks, stream, a, b, c, direct);
        return true;
    }
    return false;
}

aclblasStatus_t RunCgemm3m(
    _aclblas_handle* internal, aclblasOperation_t transa, aclblasOperation_t transb, int m, int n, int k,
    const aclblasComplex& alpha, const aclblasComplex* A, int lda, const aclblasComplex* B, int ldb,
    const aclblasComplex& beta, aclblasComplex* C, int ldc, bool hasProduct)
{
    const uint32_t cores = GetAivCoreCount();
    if (cores == 0U) {
        return ACLBLAS_STATUS_INTERNAL_ERROR;
    }
    const Cgemm3mDirectTilingData direct{
        static_cast<uint32_t>(m),
        static_cast<uint32_t>(n),
        static_cast<uint32_t>(k),
        static_cast<uint32_t>(lda),
        static_cast<uint32_t>(ldb),
        static_cast<uint32_t>(ldc),
        DirectTranspose(transa),
        DirectTranspose(transb),
        alpha.real,
        alpha.imag,
        beta.real,
        beta.imag};
    const uint32_t blocks = std::min(cores, direct.n);
    if (hasProduct &&
        LaunchDirectProduct(
            internal->stream, direct, DeviceAddress(A), DeviceAddress(B), DeviceAddress(C), cores, blocks)) {
        return LaunchStatus();
    }
    Cgemm3mWorkspace ws{};
    if (hasProduct) {
        ws.splitA = MakeSplit(transa, m, k, lda);
        ws.splitB = MakeSplit(transb, k, n, ldb);
        const auto status = ComputeProducts(internal, transa, transb, m, n, k, A, B, alpha, ws, cores);
        if (status != ACLBLAS_STATUS_SUCCESS) {
            return status;
        }
    }
    CombineProducts(internal->stream, ws, DeviceAddress(C), direct, blocks, hasProduct);
    return LaunchStatus();
}

// issue #1798: alpha/beta 支持 Host/Device 两种位置，解析出 host 副本再使用
// （对齐 cgemm_host.cpp ReadCgemmScalars 口径），Device 标量不再被主机解引用
aclblasStatus_t ReadCgemm3mScalars(
    aclrtStream stream, const aclblasComplex* alpha, const aclblasComplex* beta, aclblasComplex& alphaValue,
    aclblasComplex& betaValue)
{
    const aclblasStatus_t alphaRet = ReadScalarFromHostOrDevice(alpha, stream, alphaValue);
    if (alphaRet != ACLBLAS_STATUS_SUCCESS) {
        OP_LOGE(OP_TAG, "read alpha failed, ret=%d", static_cast<int>(alphaRet));
        return alphaRet;
    }
    const aclblasStatus_t betaRet = ReadScalarFromHostOrDevice(beta, stream, betaValue);
    if (betaRet != ACLBLAS_STATUS_SUCCESS) {
        OP_LOGE(OP_TAG, "read beta failed, ret=%d", static_cast<int>(betaRet));
        return betaRet;
    }
    return ACLBLAS_STATUS_SUCCESS;
}
} // namespace

extern "C" aclblasStatus_t aclblasCgemm3m(
    aclblasHandle_t handle, aclblasOperation_t transa, aclblasOperation_t transb, int m, int n, int k,
    const aclblasComplex* alpha, const aclblasComplex* A, int lda, const aclblasComplex* B, int ldb,
    const aclblasComplex* beta, aclblasComplex* C, int ldc)
{
    const auto validation = ValidateArguments(handle, transa, transb, m, n, k, alpha, lda, ldb, beta, ldc);
    if (validation != ACLBLAS_STATUS_SUCCESS) {
        return validation;
    }
    if (m == 0 || n == 0) {
        return ACLBLAS_STATUS_SUCCESS;
    }
    auto* internal = static_cast<_aclblas_handle*>(handle);
    // issue #1798: alpha/beta 支持 Host/Device 两种位置，解析出 host 副本再使用
    // （对齐 cgemm_host.cpp ReadCgemmScalars 口径），Device 标量不再被主机解引用
    aclblasComplex alphaValue{};
    aclblasComplex betaValue{};
    const aclblasStatus_t scalarStatus = ReadCgemm3mScalars(internal->stream, alpha, beta, alphaValue, betaValue);
    if (scalarStatus != ACLBLAS_STATUS_SUCCESS) {
        return scalarStatus;
    }
    const bool hasProduct = k != 0 && (alphaValue.real != 0.0F || alphaValue.imag != 0.0F);
    if (C == nullptr) {
        OP_LOGE(OP_TAG, "C must not be nullptr for a non-empty output");
        return ACLBLAS_STATUS_INVALID_VALUE;
    }
    if (hasProduct && (A == nullptr || B == nullptr)) {
        OP_LOGE(OP_TAG, "%s must not be nullptr when k > 0 and alpha is nonzero", A == nullptr ? "A" : "B");
        return ACLBLAS_STATUS_INVALID_VALUE;
    }
    if (!hasProduct && betaValue.real == 1.0F && betaValue.imag == 0.0F) {
        return ACLBLAS_STATUS_SUCCESS;
    }
    return RunCgemm3m(internal, transa, transb, m, n, k, alphaValue, A, lda, B, ldb, betaValue, C, ldc, hasProduct);
}
