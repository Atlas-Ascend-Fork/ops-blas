/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file icamax_kernel.h
 * \brief Device side declaration of aclblasIcamax (arch22, Atlas A2/A3).
 *
 * One AIV core owns a contiguous logical range [start, start + count).  Per tile:
 *   Abs(2n) -> PairReduceSum(n) = |Re| + |Im| -> ReduceMax, strict ">" update.
 * The winning tile is recorded during the scan and its first index is resolved afterwards with
 * CompareScalar(EQ) plus the first set bit of the bit mask, so ties never depend on the
 * reduction API's own index behaviour.  Cores write (value, index) summaries, SyncAll(), and
 * core 0 merges them in core order with the same strict ">".
 */

#pragma once

#include <cstdint>

#include "acl/acl.h"
#include "kernel_operator.h"
#include "icamax_tiling_data.h"

namespace Icamax {
using namespace AscendC;

constexpr uint32_t BYTE_LEN_4 = 4U;
constexpr uint32_t FLOATS_PER_COMPLEX = 2U;
constexpr uint32_t FLOATS_PER_REPEAT = 64U; // 64 * 4 B = 256 B, one vector repeat
constexpr uint32_t MAX_REPEATS = 255U;      // per-call repeat limit of the reducing APIs
constexpr uint32_t BYTES_PER_BLOCK = 32U;
constexpr uint32_t BUFFER_NUM = 2U;
constexpr uint32_t TILE_FLOATS = ICAMAX_TILE_COMPLEX * FLOATS_PER_COMPLEX;
constexpr uint32_t MASK_BYTES = ICAMAX_TILE_COMPLEX / 8U; // one bit per element
constexpr uint32_t WORK_FLOATS = ICAMAX_TILE_COMPLEX / FLOATS_PER_REPEAT + 8U;
// -FLT_MAX: below every reachable |Re| + |Im| (always >= 0), so it is a safe "no candidate"
// sentinel and NaN replacement for a max reduction.
constexpr float NEG_MAX = -3.402823466e+38F;

class IcamaxKernel {
public:
    __aicore__ inline IcamaxKernel() = default;

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR result, GM_ADDR workspace, const IcamaxTilingData& tiling);
    __aicore__ inline void Process();

private:
    __aicore__ inline void ScanRange();
    __aicore__ inline void ScanRemainder();
    __aicore__ inline uint32_t TileLen(uint32_t tile) const;
    __aicore__ inline void ScoreTile(LocalTensor<float>& score, uint32_t floatCount);
    __aicore__ inline void CopyInTile(uint32_t offset, uint32_t count);
    __aicore__ inline void ComputeTile(uint32_t offset, uint32_t count);
    __aicore__ inline void LocateFirstIndex(LocalTensor<float>& score, uint32_t count, uint32_t offset);
    __aicore__ inline void ResolveIndex();
    __aicore__ inline void WriteCoreResult();
    __aicore__ inline void Finalize(bool firstIsNan);
    __aicore__ inline void SyncVectorToScalar();
    __aicore__ inline void SyncScalarToVector();

    TPipe pipe_;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueue_;
    TQue<QuePosition::VECIN, 1> summaryQueue_;
    TQue<QuePosition::VECOUT, 1> outQueue_;
    TQue<QuePosition::VECOUT, 1> resultQueue_;
    TBuf<TPosition::VECCALC> maxBuf_;
    TBuf<TPosition::VECCALC> workBuf_;
    TBuf<TPosition::VECCALC> maskBuf_;
    TBuf<TPosition::VECCALC> offsetBuf_;  // gather offsets (strided path)
    TBuf<TPosition::VECCALC> compactBuf_; // compacted tile (strided path)

    GlobalTensor<float> xGm_;
    GlobalTensor<float> workspaceGm_;
    GlobalTensor<int32_t> resultGm_;

    uint32_t blockIdx_ = 0U;
    uint32_t usedCoreNum_ = 0U;
    uint32_t incx_ = 1U;
    uint32_t start_ = 0U;                     // first logical element of this core
    uint32_t count_ = 0U;                     // logical elements of this core
    uint32_t mainCount_ = 0U;                 // count_ rounded down to a whole group
    uint32_t tileStep_ = ICAMAX_TILE_COMPLEX; // complex elements advanced per tile
    uint32_t strideChunk_ = 0U;               // tile size on the strided path (0: contiguous)
    uint32_t offsetStart_ = 0U;               // workspace float index of the gather offsets
    float bestValue_ = NEG_MAX;
    uint32_t bestIndex_ = ICAMAX_INVALID_INDEX;
    // Winning tile of the scan; its first index is resolved once, after all tiles are seen.
    uint32_t bestTileOffset_ = 0U;
    bool bestFromTile_ = false;
};

} // namespace Icamax

#ifndef GM_ADDR
#define GM_ADDR uint8_t*
#endif

// Launches the aclblasIcamax kernel. The thread-level launch status is returned
// so a failed launch is not reported as success (issue #2002).
aclError icamax_kernel_do(
    GM_ADDR x, GM_ADDR result, GM_ADDR workspace, const IcamaxTilingData& tiling, uint32_t numBlocks, void* stream);
