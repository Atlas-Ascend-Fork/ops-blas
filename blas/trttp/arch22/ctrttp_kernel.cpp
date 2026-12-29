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
 * \file ctrttp_kernel.cpp
 * \brief Device-side Ascend C kernel for aclblasCtrttp (arch22 / dav-2201).
 *
 * The full column-major matrix is packed into AP one column at a time: the uplo
 * triangle of column j is a contiguous run inside that column and the packed
 * column is a contiguous run of AP, so the operator is a sequence of independent
 * DataCopyPad bursts that never touch the other triangle or the lda padding rows.
 * A complex64 element is copied as a pair of uint32 words, so no floating point
 * instruction ever touches the payload and NaN/Inf/signed-zero bit patterns are
 * preserved bit-exactly.
 */

#include <cstdint>
#include "acl/acl.h"
#include "kernel_operator.h"
#include "ctrttp_tiling_data.h"
#include "ctrttp_kernel.h"

using namespace AscendC;

namespace {

constexpr uint32_t CTRTTP_WORDS_PER_COMPLEX = 2U; // complex64 = 2 x uint32
constexpr uint32_t CTRTTP_LANES_PER_BLOCK = 8U;   // 8 x uint32 = 32 B
constexpr uint32_t CTRTTP_TILE_COMPLEX = 8192U;   // 8192 x 8 B = 64 KiB per slot
constexpr uint32_t CTRTTP_TILE_BYTES = CTRTTP_TILE_COMPLEX * CTRTTP_WORDS_PER_COMPLEX * sizeof(uint32_t);
constexpr uint32_t CTRTTP_QUEUE_DEPTH = 2U; // double buffering: MTE2 overlaps MTE3
constexpr uint32_t CTRTTP_UB_BYTES = 192U * 1024U;

static_assert(
    CTRTTP_TILE_BYTES * CTRTTP_QUEUE_DEPTH <= CTRTTP_UB_BYTES,
    "ctrttp staging buffers must fit in the 192 KiB arch22 UB");

class CtrttpKernel {
public:
    __aicore__ inline CtrttpKernel() = default;
    __aicore__ inline void Init(GM_ADDR a, GM_ADDR ap, const CtrttpTilingData& tiling, TPipe* pipe);
    __aicore__ inline void Process();

private:
    __aicore__ inline uint64_t PackedStart(uint32_t col) const;
    __aicore__ inline void CopyColumn(uint32_t col);

    TPipe* pipe_ = nullptr;
    TQueBind<QuePosition::VECIN, QuePosition::VECOUT, CTRTTP_QUEUE_DEPTH> copyQue_;
    GlobalTensor<uint32_t> aGm_;
    GlobalTensor<uint32_t> apGm_;
    CtrttpTilingData tiling_{};
};

__aicore__ inline void CtrttpKernel::Init(GM_ADDR a, GM_ADDR ap, const CtrttpTilingData& tiling, TPipe* pipe)
{
    tiling_ = tiling;
    pipe_ = pipe;
    if (tiling_.n == 0U || tiling_.useCoreNum == 0U) {
        return;
    }
    aGm_.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(a));
    apGm_.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(ap));
    pipe_->InitBuffer(copyQue_, CTRTTP_QUEUE_DEPTH, CTRTTP_TILE_BYTES);
}

// Start of column col inside AP, in complex64 elements.
__aicore__ inline uint64_t CtrttpKernel::PackedStart(uint32_t col) const
{
    const uint64_t c = static_cast<uint64_t>(col);
    if (tiling_.uplo == CTRTTP_UPLO_UPPER) {
        return c * (c + 1ULL) / 2ULL;
    }
    return c * (2ULL * static_cast<uint64_t>(tiling_.n) - c + 1ULL) / 2ULL;
}

__aicore__ inline void CtrttpKernel::CopyColumn(uint32_t col)
{
    const bool upper = (tiling_.uplo == CTRTTP_UPLO_UPPER);
    const uint32_t colLen = upper ? (col + 1U) : (tiling_.n - col);
    // LOWER packs A(j..n-1, j): the first packed element of column j is row j.
    const uint64_t firstRow = upper ? 0ULL : static_cast<uint64_t>(col);
    const uint64_t srcBaseWords =
        CTRTTP_WORDS_PER_COMPLEX * (static_cast<uint64_t>(col) * static_cast<uint64_t>(tiling_.lda) + firstRow);
    const uint64_t dstBaseWords = CTRTTP_WORDS_PER_COMPLEX * PackedStart(col);

    for (uint32_t done = 0U; done < colLen;) {
        uint32_t tileComplex = colLen - done;
        if (tileComplex > CTRTTP_TILE_COMPLEX) {
            tileComplex = CTRTTP_TILE_COMPLEX;
        }
        const uint32_t tileWords = tileComplex * CTRTTP_WORDS_PER_COMPLEX;
        const uint32_t tileBytes = tileWords * static_cast<uint32_t>(sizeof(uint32_t));
        const uint32_t tailWords = tileWords % CTRTTP_LANES_PER_BLOCK;
        const uint8_t rightPad = static_cast<uint8_t>((CTRTTP_LANES_PER_BLOCK - tailWords) % CTRTTP_LANES_PER_BLOCK);
        const uint64_t doneWords = static_cast<uint64_t>(done) * CTRTTP_WORDS_PER_COMPLEX;

        // blockLen is the exact payload size: the UB tail padding never reaches AP.
        const DataCopyExtParams copyIn{1U, tileBytes, 0U, 0U, 0U};
        const DataCopyPadExtParams<uint32_t> padIn{true, 0U, rightPad, 0U};
        LocalTensor<uint32_t> in = copyQue_.AllocTensor<uint32_t>();
        DataCopyPad(in, aGm_[srcBaseWords + doneWords], copyIn, padIn);
        copyQue_.EnQue<uint32_t>(in);

        LocalTensor<uint32_t> out = copyQue_.DeQue<uint32_t>();
        const DataCopyExtParams copyOut{1U, tileBytes, 0U, 0U, 0U};
        DataCopyPad(apGm_[dstBaseWords + doneWords], out, copyOut);
        copyQue_.FreeTensor(out);

        done += tileComplex;
    }
}

__aicore__ inline void CtrttpKernel::Process()
{
    if (tiling_.n == 0U || tiling_.useCoreNum == 0U) {
        return;
    }
    // Round-robin over columns balances both uplo branches: UPPER columns grow with
    // the column index while LOWER columns shrink, so consecutive blocks would
    // otherwise receive very different byte counts.
    const uint32_t stride = tiling_.useCoreNum;
    for (uint32_t col = static_cast<uint32_t>(GetBlockIdx()); col < tiling_.n; col += stride) {
        CopyColumn(col);
    }
}

} // namespace

extern "C" __global__ __aicore__ void ctrttp_kernel_impl(GM_ADDR a, GM_ADDR ap, CtrttpTilingData tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    CtrttpKernel op;
    op.Init(a, ap, tiling, &pipe);
    op.Process();
}

aclError ctrttp_kernel_do(uint8_t* a, uint8_t* ap, const CtrttpTilingData& tiling, uint32_t numBlocks, void* stream)
{
    // Drain any stale thread-level error so the post-launch check only reports
    // this launch's own failure (issue #1181 precedent).
    (void)aclrtGetLastError(ACL_RT_THREAD_LEVEL);
    ctrttp_kernel_impl<<<numBlocks, nullptr, stream>>>(a, ap, tiling);
    return aclrtGetLastError(ACL_RT_THREAD_LEVEL);
}
