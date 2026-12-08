/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cstdint>

#include "kernel_operator.h"
#include "cann_ops_blas.h"
#include "csbmv_kernel.h"

using namespace AscendC;

namespace {

__aicore__ inline uint64_t VectorIndex(uint32_t logical, uint32_t n, int64_t inc)
{
    const uint64_t stride = static_cast<uint64_t>(inc < 0 ? -inc : inc);
    const uint64_t index = (inc < 0) ? static_cast<uint64_t>(n - 1U - logical) : logical;
    return index * stride;
}

__aicore__ inline uint64_t BandedIndex(uint32_t row, uint32_t col, uint32_t k, uint32_t lda, uint32_t uplo)
{
    if (uplo == ACLBLAS_UPPER) {
        if (row <= col) {
            return static_cast<uint64_t>(k) + row - col + static_cast<uint64_t>(lda) * col;
        }
        return static_cast<uint64_t>(k) + col - row + static_cast<uint64_t>(lda) * row;
    }
    if (row >= col) {
        return static_cast<uint64_t>(row - col) + static_cast<uint64_t>(lda) * col;
    }
    return static_cast<uint64_t>(col - row) + static_cast<uint64_t>(lda) * row;
}

// Long reductions can lose several low bits when cancellation is strong. A
// compensated FP32 sum guards every multi-term row. Non-finite values fall
// back to ordinary IEEE addition so NaN/Inf propagation remains unchanged.
__aicore__ inline void CompensatedAdd(float value, float& sum, float& correction)
{
    constexpr float kMaxFinite = 3.402823466e+38F;
    if (!(value == value) || value > kMaxFinite || value < -kMaxFinite || !(sum == sum) || sum > kMaxFinite ||
        sum < -kMaxFinite) {
        sum += value;
        correction = 0.0f;
        return;
    }
    const float adjusted = value - correction;
    const float next = sum + adjusted;
    correction = (next - sum) - adjusted;
    sum = next;
}

class CsbmvKernel {
public:
    __aicore__ inline void Init(GM_ADDR a, GM_ADDR x, GM_ADDR y, const CsbmvTilingData& tiling)
    {
        aGm = reinterpret_cast<__gm__ const float*>(a);
        xGm = reinterpret_cast<__gm__ const float*>(x);
        yGm = reinterpret_cast<__gm__ float*>(y);
        yTensor.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(y));
        pipe.InitBuffer(outputQueue, 1, 32);
        n = tiling.n;
        cyclicRows = tiling.cyclicRows != 0U;
        k = tiling.k;
        lda = tiling.lda;
        uplo = tiling.uplo;
        alpha = {tiling.alphaReal, tiling.alphaImag};
        beta = {tiling.betaReal, tiling.betaImag};
        incx = tiling.incx;
        incy = tiling.incy;
        useCoreNum = (tiling.numBlocks == 0U) ? 1U : tiling.numBlocks;
        vecIdx = static_cast<uint32_t>(GetBlockIdx());
    }

    __aicore__ inline void AccumulateSegment(
        uint64_t aIndex, int64_t xIndex, uint32_t count, int64_t aStep, bool useCompensatedSum, float& sumR,
        float& sumI, float& correctionR, float& correctionI)
    {
        for (uint32_t offset = 0; offset < count; ++offset) {
            const float avR = aGm[2U * aIndex];
            const float avI = aGm[2U * aIndex + 1U];
            const uint64_t xAddress = static_cast<uint64_t>(xIndex);
            const float xvR = xGm[2U * xAddress];
            const float xvI = xGm[2U * xAddress + 1U];
            AccumulateProduct(avR, avI, xvR, xvI, useCompensatedSum, sumR, sumI, correctionR, correctionI);
            aIndex = static_cast<uint64_t>(static_cast<int64_t>(aIndex) + aStep);
            xIndex += incx;
        }
    }

    __aicore__ inline void AccumulateProduct(
        float avR, float avI, float xvR, float xvI, bool useCompensatedSum, float& sumR, float& sumI,
        float& correctionR, float& correctionI)
    {
        const float termR = avR * xvR - avI * xvI;
        const float termI = avR * xvI + avI * xvR;
        if (useCompensatedSum) {
            CompensatedAdd(termR, sumR, correctionR);
            CompensatedAdd(termI, sumI, correctionI);
        } else {
            sumR += termR;
            sumI += termI;
        }
    }

    __aicore__ inline void AccumulateDiagonal(
        uint32_t row, bool useCompensatedSum, float& sumR, float& sumI, float& correctionR, float& correctionI)
    {
        const uint64_t aIndex = (uplo == ACLBLAS_UPPER) ? static_cast<uint64_t>(k) + static_cast<uint64_t>(lda) * row :
                                                          static_cast<uint64_t>(lda) * row;
        const uint64_t xIndex = VectorIndex(row, n, incx);
        const float avR = aGm[2U * aIndex];
        const float avI = aGm[2U * aIndex + 1U];
        const float xvR = xGm[2U * xIndex];
        const float xvI = xGm[2U * xIndex + 1U];
        AccumulateProduct(avR, avI, xvR, xvI, useCompensatedSum, sumR, sumI, correctionR, correctionI);
    }

    __aicore__ inline void AccumulateBand(
        uint32_t row, uint32_t kEff, bool useCompensatedSum, float& sumR, float& sumI, float& correctionR,
        float& correctionI)
    {
        const uint32_t colBegin = (row > kEff) ? row - kEff : 0U;
        const uint64_t end64 = static_cast<uint64_t>(row) + kEff + 1ULL;
        const uint32_t colEnd = (end64 < n) ? static_cast<uint32_t>(end64) : n;
        const uint64_t storedColumnStep = static_cast<uint64_t>(lda - 1U);
        const uint32_t split =
            (uplo == ACLBLAS_UPPER) ? ((colEnd < row) ? colEnd : row) : ((colEnd < row + 1U) ? colEnd : row + 1U);
        const uint32_t leftCount = split - colBegin;
        const uint32_t rightBegin = colBegin + leftCount;
        const uint32_t rightCount = colEnd - rightBegin;
        if (leftCount != 0U) {
            const uint64_t leftA = BandedIndex(row, colBegin, k, lda, uplo);
            const int64_t leftX = static_cast<int64_t>(VectorIndex(colBegin, n, incx));
            const int64_t leftAStep = (uplo == ACLBLAS_UPPER) ? 1 : static_cast<int64_t>(storedColumnStep);
            AccumulateSegment(
                leftA, leftX, leftCount, leftAStep, useCompensatedSum, sumR, sumI, correctionR, correctionI);
        }
        if (rightCount != 0U) {
            const uint64_t rightA = BandedIndex(row, rightBegin, k, lda, uplo);
            const int64_t rightX = static_cast<int64_t>(VectorIndex(rightBegin, n, incx));
            const int64_t rightAStep = (uplo == ACLBLAS_UPPER) ? static_cast<int64_t>(storedColumnStep) : 1;
            AccumulateSegment(
                rightA, rightX, rightCount, rightAStep, useCompensatedSum, sumR, sumI, correctionR, correctionI);
        }
    }

    __aicore__ inline void AccumulateRow(
        uint32_t row, uint32_t kEff, bool useCompensatedSum, float& sumR, float& sumI, float& correctionR,
        float& correctionI)
    {
        if (kEff == 0U) {
            AccumulateDiagonal(row, useCompensatedSum, sumR, sumI, correctionR, correctionI);
            return;
        }
        AccumulateBand(row, kEff, useCompensatedSum, sumR, sumI, correctionR, correctionI);
    }

    __aicore__ inline uint32_t RowTermCount(uint32_t row, uint32_t kEff) const
    {
        const uint32_t colBegin = (row > kEff) ? row - kEff : 0U;
        const uint64_t colEnd = static_cast<uint64_t>(row) + kEff + 1ULL;
        const uint32_t boundedColEnd = (colEnd < n) ? static_cast<uint32_t>(colEnd) : n;
        return boundedColEnd - colBegin;
    }

    __aicore__ inline void WriteRow(uint32_t row, float sumR, float sumI, bool betaZero)
    {
        const uint64_t yIndex = VectorIndex(row, n, incy);
        const float oldYR = betaZero ? 0.0f : yGm[2U * yIndex];
        const float oldYI = betaZero ? 0.0f : yGm[2U * yIndex + 1U];
        const float axR = alpha.real * sumR - alpha.imag * sumI;
        const float axI = alpha.real * sumI + alpha.imag * sumR;
        const float resultR = axR + beta.real * oldYR - beta.imag * oldYI;
        const float resultI = axI + beta.real * oldYI + beta.imag * oldYR;
        LocalTensor<float> out = outputQueue.AllocTensor<float>();
        out.SetValue(0, resultR);
        out.SetValue(1, resultI);
        outputQueue.EnQue(out);
        out = outputQueue.DeQue<float>();
        DataCopyExtParams copy{1, 2U * sizeof(float), 0, 0, 0};
        DataCopyPad(yTensor[2U * yIndex], out, copy);
        outputQueue.FreeTensor(out);
    }

    __aicore__ inline void ProcessRow(uint32_t row, uint32_t kEff, bool alphaZero, bool betaZero)
    {
        float sumR = 0.0f;
        float sumI = 0.0f;
        float correctionR = 0.0f;
        float correctionI = 0.0f;
        if (!alphaZero) {
            // kEff is one-sided bandwidth; multi-term rows always use Kahan.
            // The FP64 golden accumulates without per-term rounding loss, so
            // medium bands (cancellation to near-zero results) also need the
            // compensated sum to hold maxRelErr below 10*threshold.
            const bool useCompensatedSum = RowTermCount(row, kEff) > 1U;
            AccumulateRow(row, kEff, useCompensatedSum, sumR, sumI, correctionR, correctionI);
        }
        WriteRow(row, sumR, sumI, betaZero);
    }

    __aicore__ inline void Process()
    {
        if (vecIdx >= useCoreNum) {
            return;
        }
        const uint32_t kEff = (k < n - 1U) ? k : n - 1U;
        const bool alphaZero = (alpha.real == 0.0f && alpha.imag == 0.0f);
        const bool betaZero = (beta.real == 0.0f && beta.imag == 0.0f);
        const uint32_t rowsPerBlock = (n + useCoreNum - 1U) / useCoreNum;
        const uint32_t rowBegin = vecIdx * rowsPerBlock;
        const uint32_t rowEnd = (rowBegin + rowsPerBlock < n) ? rowBegin + rowsPerBlock : n;
        // For wide bands, edge rows and interior rows have very different
        // work, so interleave ownership across AIVs. Narrow bands retain
        // contiguous rows to preserve sequential GM/cache locality.
        for (uint32_t row = cyclicRows ? vecIdx : rowBegin; cyclicRows ? row < n : row < rowEnd;
             row += cyclicRows ? useCoreNum : 1U) {
            ProcessRow(row, kEff, alphaZero, betaZero);
        }
    }

private:
    __gm__ const float* aGm = nullptr;
    __gm__ const float* xGm = nullptr;
    __gm__ float* yGm = nullptr;
    TPipe pipe;
    TQue<QuePosition::VECOUT, 1> outputQueue;
    GlobalTensor<float> yTensor;
    uint32_t vecIdx = 0;
    uint32_t useCoreNum = 1;
    uint32_t n = 0;
    bool cyclicRows = false;
    uint32_t k = 0;
    uint32_t lda = 0;
    uint32_t uplo = 0;
    aclblasComplex alpha{0.0f, 0.0f};
    aclblasComplex beta{0.0f, 0.0f};
    int64_t incx = 1;
    int64_t incy = 1;
};

} // namespace

__global__ __aicore__ void csbmv_kernel(GM_ADDR a, GM_ADDR x, GM_ADDR y, GM_ADDR workSpace, CsbmvTilingData tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    (void)workSpace;
    CsbmvKernel op;
    op.Init(a, x, y, tiling);
    op.Process();
}

aclError csbmv_kernel_do(
    uint8_t* a, uint8_t* x, uint8_t* y, const CsbmvTilingData& tiling, uint32_t numBlocks, void* stream)
{
    // issue #1802: 预清线程残留错误并返回本次发射状态，host 据此判定发射成败。
    // 预清会连带清掉本线程中用户先前其他 ACL 调用未自查的错误（防误归属 vs 吞外部错误的权衡）。
    // （对齐同族 ssbmv/chbmv kernel_do 返回 aclError 口径）
    (void)aclrtGetLastError(ACL_RT_THREAD_LEVEL);
    csbmv_kernel<<<numBlocks, nullptr, stream>>>(a, x, y, nullptr, tiling);
    return aclrtGetLastError(ACL_RT_THREAD_LEVEL);
}
