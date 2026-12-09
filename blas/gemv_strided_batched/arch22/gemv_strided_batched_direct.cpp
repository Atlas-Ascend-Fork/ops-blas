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
 * \file gemv_strided_batched_direct.cpp
 * \brief Direct vector path.  Device-side Ascend C kernel for aclblasGemvStridedBatched (arch22 / dav-2201).
 */

#include <cstdint>
#include <type_traits>
#include <algorithm>
#include "acl/acl.h"
#include "kernel_operator.h"
#include "gemv_sb_device.h"
#include "gemv_strided_batched_tiling_data.h"
#include "gemv_strided_batched_kernel.h"
#include "../../trsv/arch22/ctrsv_kernel_utils.h"
#include "gemv_panel_io.h"
#include "gemv_vector_math.h"
#include "gemv_vector_dispatch.h"

namespace gemv_sb::device {

namespace {
class GemvStridedBatchedDirect : protected GemvPanelIo<GemvStridedBatchedDirect>,
    protected GemvVectorMath<GemvStridedBatchedDirect>,
    protected GemvVectorDispatch<GemvStridedBatchedDirect> {
    friend class GemvPanelIo<GemvStridedBatchedDirect>;
    friend class GemvVectorMath<GemvStridedBatchedDirect>;
    friend class GemvVectorDispatch<GemvStridedBatchedDirect>;

public:
    __aicore__ inline GemvStridedBatchedDirect() = default;

    __aicore__ inline void Init(
        GM_ADDR a, GM_ADDR x, GM_ADDR y, const GemvStridedBatchedTilingData& tiling, TPipe* pipe)
    {
        if (!BindActiveBlock(a, x, y, tiling, pipe)) {
            return;
        }

        shortTrans_ =
            !(tiling.dtype == 1 && tiling.m >= 16 && tiling.n >= 1024 && tiling.incx == -1 && tiling.incy == -1) &&
            tiling.trans && tiling.m <= 32 && tiling.lda <= 64 && tiling.alpha > -64 && tiling.alpha < 64;
        if (shortTrans_) {
            InitShortTransposeBuffers();
            InitStrideWindow();
            return;
        }
        narrowNormal_ = !tiling.trans && tiling.m <= 32 && tiling.lda <= 64 && tiling.n >= 64 &&
                        tiling.alpha > -64.0f && tiling.alpha < 64.0f;
        if (narrowNormal_) {
            InitNarrowRowsBuffers();
            InitStrideWindow();
            return;
        }
        wideTrans_ =
            tiling.trans && gemv_sb::Within(tiling.m, 8U, 4096U) && tiling.alpha > -64.0f && tiling.alpha < 64.0f;
        if (wideTrans_) {
            InitWideTransposeBuffers();
            InitStrideWindow();
            return;
        }

        InitVectorBuffers();
        InitStrideWindow();
    }

    __aicore__ inline void Process()
    {
        DispatchVectorType();
    }

private:
    __aicore__ inline void InitShortTransposeBuffers()
    {
        const uint32_t width = tiling_.dtype == 1 ? 4 : 2;
        pipe_->InitBuffer(bufAIn_, WIDE_ELEMS * width);
        pipe_->InitBuffer(bufA32_, 2048 * sizeof(float));
        pipe_->InitBuffer(bufDot_, 2048 * width);
        pipe_->InitBuffer(bufX32_, 64 * sizeof(float));
        pipe_->InitBuffer(bufXIn_, 2048 * sizeof(float));
        pipe_->InitBuffer(bufYIn_, 2048 * sizeof(float));
        pipe_->InitBuffer(bufAcc_, 2048 * sizeof(float));
        pipe_->InitBuffer(bufScalar_, 2048 * sizeof(float));
        pipe_->InitBuffer(bufRedWork_, 2048 * sizeof(float));
    }

    __aicore__ inline void InitNarrowRowsBuffers()
    {
        const uint32_t width = tiling_.dtype == 1 ? 4 : 2;
        pipe_->InitBuffer(bufAIn_, WIDE_ELEMS * width);
        pipe_->InitBuffer(bufDot_, 2048U * width);
        pipe_->InitBuffer(bufA32_, 2048U * sizeof(float));
        pipe_->InitBuffer(bufXIn_, 2048U * width);
        pipe_->InitBuffer(bufX32_, 2048U * sizeof(float));
        pipe_->InitBuffer(bufRedWork_, 2048U * sizeof(float));
        pipe_->InitBuffer(bufWork_, 2048U * sizeof(float));
        pipe_->InitBuffer(bufRed_, 64U * sizeof(float));
        pipe_->InitBuffer(bufAcc_, 32U * sizeof(float));
        pipe_->InitBuffer(bufYIn_, 32U * sizeof(float));
        pipe_->InitBuffer(bufScalar_, 2048U * sizeof(float));
    }

    __aicore__ inline void InitWideTransposeBuffers()
    {
        const bool single = tiling_.dtype == 1;
        pipe_->InitBuffer(bufAIn_, WIDE_ELEMS * (single ? 4 : 2));
        if (!single)
            pipe_->InitBuffer(bufA32_, WIDE_ELEMS * sizeof(float));
        pipe_->InitBuffer(bufXIn_, 4096U * (single ? 4 : 2));
        pipe_->InitBuffer(bufX32_, 4096U * sizeof(float));
        pipe_->InitBuffer(bufAcc_, 512U * sizeof(float));
        pipe_->InitBuffer(bufYIn_, 512U * sizeof(float));
        pipe_->InitBuffer(bufDot_, 1024U * sizeof(float));
        pipe_->InitBuffer(bufWork_, 1024U * sizeof(float));
        pipe_->InitBuffer(bufRedWork_, 4096U * sizeof(float));
    }

    __aicore__ inline void InitStrideWindow()
    {
        if (tiling_.incx != 1 || tiling_.incy != 1) {
            pipe_->InitBuffer(bufWin_, GEMV_SB_ARCH22_WIN_MAX * sizeof(float));
        }
    }

    template <typename T>
    __aicore__ inline void LoadStridedVec(
        GlobalTensor<T>& gm, int64_t startOff, int64_t inc, uint32_t vecStart, uint32_t count, LocalTensor<T>& ubDst)
    {
        LoadInputVector<true>(gm, startOff, inc, vecStart, count, ubDst, wideTrans_);
    }

    template <typename T>
    __aicore__ inline void StoreStridedVec(
        GlobalTensor<T>& gm, int64_t startOff, int64_t inc, uint32_t vecStart, uint32_t count, LocalTensor<T>& ubSrc)
    {
        if (TryStoreUnitStride(gm, startOff, inc, vecStart, count, ubSrc)) {
            return;
        }
        StoreOutputBlocks(gm, startOff, inc, vecStart, count, ubSrc);
    }

    static constexpr uint32_t maxNarrowChunk = 2048U;

    template <typename I, typename O>
    __aicore__ inline void WideTrans(
        GlobalTensor<I>& a, GlobalTensor<I>& x, GlobalTensor<O>& y, int64_t base, int64_t startX, int64_t startY)
    {
        // Keep the complete x on chip and stream panels of adjacent matrix columns.
        const uint32_t rows = tiling_.m;
        const uint32_t gran = rows <= 512 ? 64 : 512;
        const uint32_t pitch = (rows + gran - 1) / gran * gran;
        const uint32_t colsPerTile = WIDE_ELEMS / pitch;
        auto raw = bufAIn_.Get<I>();
        auto mat = raw.template ReinterpretCast<float>();
        if constexpr (!std::is_same_v<I, float>)
            mat = bufA32_.Get<float>();
        auto vx = bufX32_.Get<float>();
        auto sums = bufWork_.Get<float>();
        auto acc = bufAcc_.Get<float>();
        auto out = bufYIn_.Get<O>();
        if (tiling_.alpha != 0) {
            LoadWideWeights(x, startX, pitch, vx);
        }
        if (rows != pitch) {
            Duplicate(raw.template ReinterpretCast<uint16_t>(), uint16_t(0), WIDE_ELEMS * sizeof(I) / sizeof(uint16_t));
            gemv_sb::WaitPipe<HardEvent::V_MTE2>(*pipe_);
        }
        for (uint32_t col = firstOutput_; col < endOutput_; col += colsPerTile) {
            const uint32_t cols = endOutput_ - col < colsPerTile ? endOutput_ - col : colsPerTile;
            InitYAcc<I, O>(y, startY, col, cols, acc);
            if (tiling_.alpha != 0) {
                CopyPanel(raw, a, base, col, cols, pitch);
                gemv_sb::WaitPipe<HardEvent::MTE2_V>(*pipe_);
                if constexpr (!std::is_same_v<I, float>)
                    CastToFloat(mat, raw, cols * pitch);
                if (rows <= 512) {
                    ReduceShortColumns(mat, vx, sums, rows, pitch, cols);
                } else {
                    ReduceLongColumns(mat, vx, sums, pitch, cols);
                }
                PipeBarrier<PIPE_V>();
                Axpy(acc, sums, tiling_.alpha, cols);
                PipeBarrier<PIPE_V>();
                gemv_sb::WaitPipe<HardEvent::V_MTE2>(*pipe_);
            }
            CastFromFloat(out, acc, cols);
            StoreStridedVec(y, startY, tiling_.incy, col, cols, out);
        }
    }

    template <typename TIn, typename TOut>
    __aicore__ inline void ProcessAssignedSlice(
        GlobalTensor<TIn>& aGm, GlobalTensor<TIn>& xGm, GlobalTensor<TOut>& yGm,
        int64_t baseA, int64_t startOffX, int64_t startOffY)
    {
        ProcessDirectSlice(aGm, xGm, yGm, baseA, startOffX, startOffY);
    }

    template <typename TIn, typename TOut>
    __aicore__ inline void ProcessTyped()
    {
        GlobalTensor<TIn> aGm;
        GlobalTensor<TIn> xGm;
        GlobalTensor<TOut> yGm;
        BindVectorInputs(aGm, xGm, yGm);
        RunVectorSlices(aGm, xGm, yGm);
    }

    GemvStridedBatchedTilingData tiling_{};
    static constexpr uint32_t WIDE_ELEMS = 16384U;
    bool wideTrans_ = false;
    bool shortTrans_ = false;
    bool narrowNormal_ = false;
    TPipe* pipe_ = nullptr;
    GM_ADDR aAddr_ = nullptr;
    GM_ADDR xAddr_ = nullptr;
    GM_ADDR yAddr_ = nullptr;
    uint32_t blockIdx_ = 0U;
    uint32_t firstOutput_ = 0U;
    uint32_t endOutput_ = 0U;
    bool active_ = false;
    TBuf<TPosition::VECCALC> bufAIn_;
    TBuf<TPosition::VECCALC> bufA32_;
    TBuf<TPosition::VECCALC> bufXIn_;
    TBuf<TPosition::VECCALC> bufX32_;
    TBuf<TPosition::VECCALC> bufYIn_;
    TBuf<TPosition::VECCALC> bufAcc_;
    TBuf<TPosition::VECCALC> bufWork_;
    TBuf<TPosition::VECCALC> bufRed_;
    TBuf<TPosition::VECCALC> bufScalar_;
    TBuf<TPosition::VECCALC> bufDot_;
    TBuf<TPosition::VECCALC> bufRedWork_;
    TBuf<TPosition::VECCALC> bufWin_;
};

} // namespace
} // namespace gemv_sb::device

using namespace gemv_sb::device;

extern "C" __global__ __aicore__ void gemv_sb_direct_vector(
    GM_ADDR a, GM_ADDR x, GM_ADDR y, GemvStridedBatchedTilingData tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    GemvStridedBatchedDirect op;
    op.Init(a, x, y, tiling, &pipe);
    op.Process();
}

aclError LaunchDirectVector(
    unsigned cores, void* stream, uint8_t* a, uint8_t* x, uint8_t* y, const GemvStridedBatchedTilingData& t)
{
    const unsigned output = t.trans ? t.n : t.m;
    const bool narrow = !t.trans && t.m <= 32 && t.lda <= 64 && t.n >= 64;
    const unsigned grain = narrow ? 1U : (t.trans ? 8U : 32U);
    if (output == 0 || cores == 0 || t.batchCount == 0) {
        return ACL_ERROR_INVALID_PARAM;
    }
    const unsigned groups = std::min(gemv_sb::TileCount(output, grain), gemv_sb::TileCount(cores, t.batchCount));
    const unsigned chunk = gemv_sb::TileCount(gemv_sb::TileCount(output, groups), grain) * grain;
    const unsigned slices = gemv_sb::TileCount(output, chunk);
    const unsigned blocks = std::min<uint64_t>(cores, uint64_t(slices) * t.batchCount);
    auto launch = t;
    launch.usedCoreNum = blocks;
    launch.outputsPerSlice = chunk;
    launch.slices = slices;
    launch.cubeWidth = 0;
    launch.cubeSplits = 0;
    launch.cubeK = 0;
    launch.tempPitch = 0;
    (void)aclrtGetLastError(ACL_RT_THREAD_LEVEL);
    gemv_sb_direct_vector<<<blocks, nullptr, stream>>>(a, x, y, launch);
    return aclrtGetLastError(ACL_RT_THREAD_LEVEL);
}
