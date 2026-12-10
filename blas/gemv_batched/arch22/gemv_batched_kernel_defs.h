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
 * \file gemv_batched_kernel_defs.h
 * \brief Core Ascend C device constants and vector primitives for arch22 aclblasGemvBatched.
 */

#pragma once

#ifndef L2_CACHE_HINT
#define L2_CACHE_HINT 1
#endif

#include <cstdint>
#include <type_traits>

#include "acl/acl.h"
#include "gemv_batched_kernel.h"
#include "gemv_batched_tiling_data.h"
#include "kernel_operator.h"

namespace gemv_batched_arch22 {

using namespace AscendC;

#define GEMV_INLINE __aicore__ __attribute__((always_inline)) inline
#define GEMV_NPU_ARCH_DAV_2201 2201

// Hardware vector / 32B-block architecture constants (dav-2201 / Atlas A2/A3).
constexpr uint32_t ALIGN_BYTES = 32U;
constexpr uint32_t ALIGN_MASK_BYTES = ALIGN_BYTES - 1U;
constexpr uint64_t ALIGN_MASK_U64 = static_cast<uint64_t>(ALIGN_MASK_BYTES);
constexpr uint32_t F16_BYTES = 2U;
constexpr uint32_t F32_BYTES = 4U;
constexpr uint32_t I32_ROUND_MASK = F32_BYTES - 1U;
constexpr uint32_t BLK_F32_ELEMS = 8U; // 32B / sizeof(float)
constexpr uint32_t BLK_F32_MASK = BLK_F32_ELEMS - 1U;
constexpr uint64_t BLK_F32_MASK_U64 = static_cast<uint64_t>(BLK_F32_MASK);
constexpr uint32_t BLK_F16_ELEMS = 16U; // 32B / sizeof(half)
constexpr uint32_t BLK_F16_MASK = BLK_F16_ELEMS - 1U;
constexpr uint32_t VEC_F32_ELEMS = 64U; // 256B vector width in float32
constexpr uint32_t VEC_F32_MASK = VEC_F32_ELEMS - 1U;
constexpr uint32_t VEC_F32_TWO_REPS = 2U * VEC_F32_ELEMS;
constexpr uint32_t VEC_REPEAT_BLK_STRIDE = 8U; // 256B / 32B repeat stride in blocks
constexpr uint32_t VEC_MASK_WORDS = 2U;
constexpr uint32_t PING_PONG_SLOTS = 2U;
constexpr uint32_t PTR_ARRAY_COUNT = 3U; // Aarray, xarray, yarray
constexpr uint32_t PTR_Y_SLOT = 2U;
constexpr uint32_t PAIR_FACTOR = 2U;
constexpr uint32_t MAX_VEC_REPEAT = 255U;
constexpr uint32_t MAX_DATACOPY_BLOCKS = 4095U;
constexpr uint32_t MAX_DATACOPY_LEN_BLKS = 65535U;
constexpr uint32_t MAX_DATACOPY_STRIDE_BLKS = 65536U;
constexpr uint32_t MAX_COL_TILE_REPEAT_ALIGNED = 248U; // Floor(MAX_VEC_REPEAT, BLK_F32_ELEMS)
constexpr uint32_t INVALID_BATCH_IDX = 0xFFFFFFFFU;
constexpr uint64_t UINT32_MAX_U64 = 0xFFFFFFFFULL;
constexpr uint32_t F32_EXP_MASK = 0x7F800000U;
constexpr uint64_t ODD_LANE_MASK_U64 = 0xAAAAAAAAAAAAAAAAULL;

// Shared I/O and strided-access thresholds.
constexpr uint64_t SMALL_STRIDE_MIN_U64 = 2ULL;
constexpr uint64_t SMALL_STRIDE_MAX_U64 = 16ULL;
constexpr int64_t SMALL_STRIDE_MAX_I64 = 16LL;
constexpr uint32_t SMALL_STRIDE_STEP2 = 2U;
constexpr uint32_t SMALL_STRIDE_MAX_CHUNK = 512U;
constexpr uint32_t NEG_LARGE_STRIDE_CHUNK = 256U;
constexpr uint32_t BIG_IO_MIN_SCRATCH_BYTES = 32768U;
constexpr uint64_t BIG_LOAD_MIN_STRIDE_U64 = 8ULL;
constexpr uint32_t BIG_LOAD_MIN_COUNT = 384U;
constexpr uint64_t BIG_LOAD_1D_MAX_STEP_BYTES = 256ULL;
constexpr uint32_t BIG_LOAD_1D_MIN_CHUNK = 32U;
constexpr uint32_t BIG_LOAD_1D_MIN_COUNT = 512U;
constexpr uint32_t BIG_STORE_MIN_COUNT = 256U;
constexpr uint32_t BIG_STORE_DIRECT_MAX_COUNT = 1024U;
constexpr uint32_t BIG_STORE_PINGPONG_MAX_CHUNK = 512U;
constexpr uint32_t HALF64_STRIDE = 64U;
constexpr int64_t HALF64_STRIDE_I64 = 64LL;
constexpr uint32_t HALF64_RMW_MAX_CHUNK = 240U;
constexpr uint32_t HALF64_COPY_DST_STRIDE_BLKS = 4U; // 64 * 2B = 128B = 4 blocks
constexpr uint32_t HALF64_RMW_MIN_ROWS = 512U;
constexpr uint32_t HALF64_STEP_BYTES = HALF64_STRIDE * F16_BYTES;
constexpr uint32_t REDUCE_CONTIG_BLOCK_ELEMS = 512U;
constexpr uint32_t REDUCE_SUMS_BUF_ELEMS = 2048U;
constexpr uint32_t TILE_PERM_PRIME_STEP = 13U;
constexpr uint32_t TILE_PERM_SPECIAL_TPB = 5U;
constexpr uint32_t TILE_PERM_SPECIAL_BATCH = 16U;
constexpr uint32_t TILE_PERM_SPECIAL_SHIFT = 3U;
constexpr uint64_t L2_BYPASS_MIN_A_BYTES = 167772160ULL; // 160 MiB
constexpr uint64_t L2_BYPASS_MIN_Y_BYTES = 67108864ULL;  // 64 MiB

constexpr uint32_t WIN_BYTES = 12288U;
constexpr uint32_t OFF_MAX_ELEMS = 1024U;
constexpr uint32_t PTR_CHUNK = 32U;
constexpr uint32_t SCALE_TILE_ELEMS = 2048U;

// Trans=N UB parameters (<= 180 KiB peak UB).
constexpr uint32_t N_ROW_TILE = 256U;
constexpr uint32_t N_FULL_MAX_ROWS = 4096U;
constexpr uint32_t N_Y_CHUNK = 512U;
constexpr uint32_t N_X_TILE = 2560U;
constexpr uint32_t N_SLOT_ELEMS_F32 = 12288U;
constexpr uint32_t N_SLOT_ELEMS_F32_FLAT = 8704U;
constexpr uint32_t N_SLOT_ELEMS_F16 = 14336U;
constexpr uint32_t N_SLOT_ELEMS_F16_FLAT = 11456U;

// Split-K Trans=N UB parameters (<= 152 KiB peak UB).
constexpr uint32_t SK_MAX_M = 4096U;
constexpr uint32_t SK_SLOT_ELEMS = 12288U;
constexpr uint32_t SK_X_TILE = 1024U;
constexpr uint32_t SK_RED_TILE = 512U;

// Trans=T UB parameters (<= 185 KiB peak UB).
constexpr uint32_t T_R_TILE = 4096U;
constexpr uint32_t T_SLOT_ELEMS_F32 = 12288U;
constexpr uint32_t T_SLOT_ELEMS_F32_FLAT = 12288U;
constexpr uint32_t T_SLOT_ELEMS_F16 = 16384U;
constexpr uint32_t T_SLOT_ELEMS_F16_FLAT = 12288U;
constexpr uint32_t T_SUMS_COLS = 32U;
constexpr uint32_t T_OUT_BUF = 384U;
constexpr uint32_t T_FLAT_OUT_BUF = 384U;
constexpr uint32_t T_SMALL_OUT_BUF = 2048U;
constexpr uint32_t T_FLUSH_THRESH = 256U;
constexpr uint32_t T_FLAT_FLUSH_THRESH = 256U;

// Gather-Merge RMW layout inside bufWin (elements of T).
constexpr uint32_t GM_WIN_BASE = 512U;
constexpr uint32_t MERGED_OUT_BASE = 1536U;
constexpr uint32_t GM_WIN_MAX_SPAN = 1024U;

__aicore__ inline uint32_t SafeDivU32(uint32_t num, uint32_t den) { return (den == 0U) ? 0U : (num / den); }

__aicore__ inline uint64_t SafeDivU64Common(uint64_t num, uint64_t den) { return (den == 0ULL) ? 0ULL : (num / den); }

__aicore__ inline uint32_t AlignUpU32(uint32_t val, uint32_t align)
{
    if (align == 0U) {
        return val;
    }
    return ((val + align - 1U) / align) * align;
}

__aicore__ inline uint64_t GetL2BypassOffset(bool enable)
{
#if defined(L2_CACHE_HINT) && defined(__NPU_ARCH__) && (__NPU_ARCH__ == GEMV_NPU_ARCH_DAV_2201)
    return enable ? g_opL2CacheHintCfg.l2Cacheoffset : 0ULL;
#else
    (void)enable;
    return 0ULL;
#endif
}

template <typename T>
__aicore__ inline constexpr uint32_t AlignElems()
{
    return (sizeof(T) == F32_BYTES) ? BLK_F32_ELEMS : BLK_F16_ELEMS;
}

template <HardEvent EVT>
__aicore__ inline void SyncHard(event_t eid)
{
    SetFlag<EVT>(eid);
    WaitFlag<EVT>(eid);
}

template <typename T>
__aicore__ inline void VecGatherBase(
    LocalTensor<T> dst, LocalTensor<T> src, LocalTensor<uint32_t> byteOffsets, uint32_t srcBaseBytes, uint32_t count)
{
    if constexpr (std::is_same<T, float>::value) {
        Gather(dst, src, byteOffsets, srcBaseBytes, count);
    } else {
        LocalTensor<uint16_t> dst16 = dst.template ReinterpretCast<uint16_t>();
        LocalTensor<uint16_t> src16 = src.template ReinterpretCast<uint16_t>();
        Gather(dst16, src16, byteOffsets, srcBaseBytes, count);
    }
    PipeBarrier<PIPE_V>();
}

template <typename T>
__aicore__ inline void VecGather(
    LocalTensor<T> dst, LocalTensor<T> src, LocalTensor<uint32_t> byteOffsets, uint32_t count)
{
    VecGatherBase<T>(dst, src, byteOffsets, 0U, count);
}

template <typename T>
__aicore__ inline void BitExactCopyUb(LocalTensor<T> dst, LocalTensor<T> src, uint32_t count)
{
    const uint32_t nI32 = (count * static_cast<uint32_t>(sizeof(T)) + I32_ROUND_MASK) / F32_BYTES;
    Adds(
        dst.template ReinterpretCast<int32_t>(), src.template ReinterpretCast<int32_t>(), 0,
        static_cast<int32_t>(nI32));
    PipeBarrier<PIPE_V>();
}

template <typename T>
__aicore__ inline void VecExpandTo32BBlocks(LocalTensor<T> dst, LocalTensor<T> src, uint32_t count)
{
    const uint8_t repTimes = static_cast<uint8_t>((count + BLK_F32_MASK) / BLK_F32_ELEMS);
    BrcbRepeatParams params(1U, static_cast<uint16_t>(VEC_REPEAT_BLK_STRIDE));
    if constexpr (std::is_same<T, float>::value) {
        Brcb(dst, src, repTimes, params);
    } else {
        LocalTensor<uint16_t> dst16 = dst.template ReinterpretCast<uint16_t>();
        LocalTensor<uint16_t> src16 = src.template ReinterpretCast<uint16_t>();
        Brcb(dst16, src16, repTimes, params);
    }
    PipeBarrier<PIPE_V>();
}

__aicore__ inline void BuildLinearByteOffsets(
    LocalTensor<uint32_t> offU32, int32_t startBytes, int32_t stepBytes, uint32_t count)
{
    LocalTensor<int32_t> offI32 = offU32.ReinterpretCast<int32_t>();
    CreateVecIndex<int32_t>(offI32, 0, count);
    PipeBarrier<PIPE_V>();
    Muls(offI32, offI32, stepBytes, static_cast<int32_t>(count));
    PipeBarrier<PIPE_V>();
    if (startBytes != 0) {
        Adds(offI32, offI32, startBytes, static_cast<int32_t>(count));
        PipeBarrier<PIPE_V>();
    }
}

__aicore__ inline void BlockReduceSumContig(LocalTensor<float> dst, LocalTensor<float> src, uint32_t totalFloats)
{
    const uint32_t fullReps = totalFloats / VEC_F32_ELEMS;
    const uint32_t tail = totalFloats & VEC_F32_MASK;
    uint32_t doneReps = 0U;
    while (doneReps < fullReps) {
        const uint32_t reps = (fullReps - doneReps < MAX_VEC_REPEAT) ? (fullReps - doneReps) : MAX_VEC_REPEAT;
        BlockReduceSum<float>(
            dst[doneReps * BLK_F32_ELEMS], src[doneReps * VEC_F32_ELEMS], static_cast<int32_t>(reps),
            static_cast<int32_t>(VEC_F32_ELEMS), 1, 1, static_cast<int32_t>(VEC_REPEAT_BLK_STRIDE));
        doneReps += reps;
    }
    if (tail != 0U) {
        BlockReduceSum<float>(
            dst[fullReps * BLK_F32_ELEMS], src[fullReps * VEC_F32_ELEMS], 1, static_cast<int32_t>(tail), 1, 1,
            static_cast<int32_t>(VEC_REPEAT_BLK_STRIDE));
    }
    PipeBarrier<PIPE_V>();
}

__aicore__ inline void ZeroTailFloats(LocalTensor<float> vec, uint32_t validElems, uint32_t totalElems)
{
    if (validElems >= totalElems) {
        return;
    }
    const uint32_t firstBlk64 = (validElems / VEC_F32_ELEMS) * VEC_F32_ELEMS;
    const uint32_t rem64 = validElems & VEC_F32_MASK;
    if (rem64 != 0U) {
        uint64_t tailMask[VEC_MASK_WORDS] = {(~0ULL) << rem64, 0ULL};
        Duplicate(vec[firstBlk64], 0.0F, tailMask, 1U, 1U, static_cast<uint8_t>(VEC_REPEAT_BLK_STRIDE));
    }
    const uint32_t nextBlk64 = AlignUpU32(validElems, VEC_F32_ELEMS);
    if (nextBlk64 < totalElems) {
        Duplicate(vec[nextBlk64], 0.0F, static_cast<int32_t>(totalElems - nextBlk64));
    }
    PipeBarrier<PIPE_V>();
}

template <typename T>
__aicore__ inline void CopyFlat1D(LocalTensor<T> dst, GlobalTensor<T> src, uint64_t srcOff, uint32_t elems)
{
    DataCopyExtParams cp{1U, static_cast<uint32_t>(elems * sizeof(T)), 0U, 0U, 0U};
    DataCopyPadExtParams<T> noPad{false, 0U, 0U, static_cast<T>(0.0F)};
    DataCopyPad(dst, src[srcOff], cp, noPad);
}

template <typename T>
__aicore__ inline void CopyMatrixTile2D(
    LocalTensor<T> dst, GlobalTensor<T> src, uint64_t srcOff, uint32_t rows, uint32_t cols, uint64_t lda,
    uint32_t dstStride)
{
    constexpr uint32_t aElems = AlignElems<T>();
    const uint32_t rowsAligned = AlignUpU32(rows, aElems);
    if ((rows % aElems) == 0U && (lda % aElems) == 0ULL && cols <= MAX_DATACOPY_BLOCKS &&
        ((lda - rows) / aElems) < static_cast<uint64_t>(MAX_DATACOPY_STRIDE_BLKS) &&
        ((dstStride - rows) / aElems) < MAX_DATACOPY_STRIDE_BLKS) {
        DataCopyParams cp;
        cp.blockCount = static_cast<uint16_t>(cols);
        cp.blockLen = static_cast<uint16_t>(rows / aElems);
        cp.srcStride = static_cast<uint16_t>((lda - rows) / aElems);
        cp.dstStride = static_cast<uint16_t>((dstStride - rows) / aElems);
        DataCopy(dst, src[srcOff], cp);
        return;
    }
    const uint64_t srcGapBytes = (cols > 1U) ? ((lda - rows) * static_cast<uint64_t>(sizeof(T))) : 0ULL;
    DataCopyExtParams cp;
    cp.blockCount = static_cast<uint16_t>(cols);
    cp.blockLen = static_cast<uint32_t>(rows * sizeof(T));
    cp.srcStride = static_cast<uint32_t>(srcGapBytes);
    cp.dstStride = static_cast<uint32_t>((dstStride - rowsAligned) / aElems);
    cp.rsv = 0U;
    DataCopyPadExtParams<T> noPad{false, 0U, 0U, static_cast<T>(0.0F)};
    DataCopyPad(dst, src[srcOff], cp, noPad);
}

template <typename T>
__aicore__ inline void CastToF32(LocalTensor<float> dst, LocalTensor<T> src, uint32_t count)
{
    if constexpr (!std::is_same<T, float>::value) {
        Cast(dst, src, RoundMode::CAST_NONE, count);
        PipeBarrier<PIPE_V>();
    }
}

template <typename T>
__aicore__ inline void CastFromF32(LocalTensor<T> dst, LocalTensor<float> src, uint32_t count)
{
    if constexpr (!std::is_same<T, float>::value) {
        Cast(dst, src, RoundMode::CAST_RINT, count);
        PipeBarrier<PIPE_V>();
    }
}

__aicore__ inline void FoldVecTo64(LocalTensor<float> dst64, LocalTensor<float> vec, uint32_t cnt)
{
    const uint32_t lastBlk = (cnt / VEC_F32_ELEMS) * VEC_F32_ELEMS;
    const uint32_t rem = cnt & VEC_F32_MASK;
    uint32_t curLen = AlignUpU32(cnt, VEC_F32_ELEMS);
    if (rem != 0U) {
        uint64_t tailMask[VEC_MASK_WORDS] = {(~0ULL) << rem, 0ULL};
        Duplicate(vec[lastBlk], 0.0F, tailMask, 1U, 1U, static_cast<uint8_t>(VEC_REPEAT_BLK_STRIDE));
        PipeBarrier<PIPE_V>();
    }
    if (curLen == VEC_F32_ELEMS) {
        Adds(dst64, vec, 0.0F, static_cast<int32_t>(VEC_F32_ELEMS));
        PipeBarrier<PIPE_V>();
        return;
    }
    while (curLen > VEC_F32_TWO_REPS) {
        const uint32_t halfBlocks = ((curLen / VEC_F32_ELEMS) + 1U) / PAIR_FACTOR;
        const uint32_t halfLen = halfBlocks * VEC_F32_ELEMS;
        const uint32_t foldLen = curLen - halfLen;
        Add(vec, vec, vec[halfLen], static_cast<int32_t>(foldLen));
        PipeBarrier<PIPE_V>();
        curLen = halfLen;
    }
    Add(dst64, vec, vec[VEC_F32_ELEMS], static_cast<int32_t>(VEC_F32_ELEMS));
    PipeBarrier<PIPE_V>();
}

} // namespace gemv_batched_arch22
