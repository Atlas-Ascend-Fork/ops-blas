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
 * \file gemv_batched_kernel_common.h
 * \brief Shared event/pointer-cache utilities, tile bounds, and dispatch macros for arch22 aclblasGemvBatched.
 */

#pragma once

#include "gemv_batched_kernel_big_io.h"

namespace gemv_batched_arch22 {

// ============================================================================
// Shared Kernel Boilerplate Helpers (events, pointer prefetch, tile bounds)
// ============================================================================
struct GemvCoreEvents {
    static constexpr event_t kUnused = static_cast<event_t>(-1);

    event_t mte2V0;
    event_t mte2V1 = kUnused;
    event_t mte2V2;
    event_t mte2V3 = kUnused;
    event_t vMte20;
    event_t vMte21;
    event_t vMte22;
    event_t vMte23;
    event_t mte2S;
    event_t vS;
    event_t sV;
    event_t sMte2;
    event_t vMte30;
    event_t vMte31;
    event_t mte3V0;
    event_t mte3V1 = kUnused;
    event_t mte3Mte20 = kUnused;
    event_t mte3Mte21;
    event_t mte3S;

    GEMV_INLINE ~GemvCoreEvents()
    {
        TPipe* pipe = GetTPipePtr();
        if (mte2V1 != kUnused) {
            pipe->ReleaseEventID<HardEvent::MTE2_V>(mte2V0);
            pipe->ReleaseEventID<HardEvent::MTE2_V>(mte2V1);
            pipe->ReleaseEventID<HardEvent::MTE2_V>(mte2V2);
            pipe->ReleaseEventID<HardEvent::V_MTE2>(vMte20);
            pipe->ReleaseEventID<HardEvent::V_MTE2>(vMte21);
            pipe->ReleaseEventID<HardEvent::V_MTE2>(vMte22);
        }
        if (mte2V3 != kUnused) {
            pipe->ReleaseEventID<HardEvent::MTE2_V>(mte2V3);
            pipe->ReleaseEventID<HardEvent::V_MTE2>(vMte23);
        }
        if (mte3V1 != kUnused) {
            pipe->ReleaseEventID<HardEvent::V_MTE3>(vMte30);
            pipe->ReleaseEventID<HardEvent::V_MTE3>(vMte31);
            pipe->ReleaseEventID<HardEvent::MTE3_V>(mte3V0);
            pipe->ReleaseEventID<HardEvent::MTE3_V>(mte3V1);
        }
        if (mte3Mte20 != kUnused) {
            pipe->ReleaseEventID<HardEvent::MTE3_MTE2>(mte3Mte20);
            pipe->ReleaseEventID<HardEvent::MTE3_MTE2>(mte3Mte21);
        }
    }

    GEMV_INLINE void InitBasic(TPipe* pipe)
    {
        mte2V0 = static_cast<event_t>(pipe->FetchEventID(HardEvent::MTE2_V));
        vMte20 = static_cast<event_t>(pipe->FetchEventID(HardEvent::V_MTE2));
        mte2S = static_cast<event_t>(pipe->FetchEventID(HardEvent::MTE2_S));
        vS = static_cast<event_t>(pipe->FetchEventID(HardEvent::V_S));
        sV = static_cast<event_t>(pipe->FetchEventID(HardEvent::S_V));
        sMte2 = static_cast<event_t>(pipe->FetchEventID(HardEvent::S_MTE2));
        vMte30 = static_cast<event_t>(pipe->FetchEventID(HardEvent::V_MTE3));
        mte3V0 = static_cast<event_t>(pipe->FetchEventID(HardEvent::MTE3_V));
        mte2V2 = mte2V0;
        vMte22 = vMte20;
    }

    GEMV_INLINE void InitPingPongExtra(TPipe* pipe)
    {
        // Reserve separate IDs for live A tiles and auxiliary vector loads.
        mte2V0 = static_cast<event_t>(pipe->AllocEventID<HardEvent::MTE2_V>());
        mte2V1 = static_cast<event_t>(pipe->AllocEventID<HardEvent::MTE2_V>());
        mte2V2 = static_cast<event_t>(pipe->AllocEventID<HardEvent::MTE2_V>());
        vMte20 = static_cast<event_t>(pipe->AllocEventID<HardEvent::V_MTE2>());
        vMte21 = static_cast<event_t>(pipe->AllocEventID<HardEvent::V_MTE2>());
        vMte22 = static_cast<event_t>(pipe->AllocEventID<HardEvent::V_MTE2>());
    }

    GEMV_INLINE void InitPingPong(TPipe* pipe)
    {
        InitBasic(pipe);
        InitPingPongExtra(pipe);
    }

    GEMV_INLINE void InitStreamMte3(TPipe* pipe)
    {
        vMte30 = static_cast<event_t>(pipe->AllocEventID<HardEvent::V_MTE3>());
        vMte31 = static_cast<event_t>(pipe->AllocEventID<HardEvent::V_MTE3>());
        mte3V0 = static_cast<event_t>(pipe->AllocEventID<HardEvent::MTE3_V>());
        mte3V1 = static_cast<event_t>(pipe->AllocEventID<HardEvent::MTE3_V>());
    }

    GEMV_INLINE void InitMte3Mte2(TPipe* pipe)
    {
        mte3Mte20 = static_cast<event_t>(pipe->AllocEventID<HardEvent::MTE3_MTE2>());
        mte3Mte21 = static_cast<event_t>(pipe->AllocEventID<HardEvent::MTE3_MTE2>());
    }

    GEMV_INLINE void InitMte3S(TPipe* pipe) { mte3S = static_cast<event_t>(pipe->FetchEventID(HardEvent::MTE3_S)); }

    GEMV_INLINE void InitPinExtra(TPipe* pipe)
    {
        mte2V3 = static_cast<event_t>(pipe->AllocEventID<HardEvent::MTE2_V>());
        vMte23 = static_cast<event_t>(pipe->AllocEventID<HardEvent::V_MTE2>());
    }

    GEMV_INLINE void Init(TPipe* pipe)
    {
        InitPingPong(pipe);
        InitStreamMte3(pipe);
    }
};

struct GemvPtrCache {
    uint32_t chunkBase = INVALID_BATCH_IDX;
    uint32_t chunkLen = 0U;
    uint32_t cachedBatch = INVALID_BATCH_IDX;
    uint64_t aPtr = 0ULL;
    uint64_t xPtr = 0ULL;
    uint64_t yPtr = 0ULL;

    GEMV_INLINE bool FetchBatchPtrs(
        uint32_t b, uint32_t bEnd, bool batchContig, GlobalTensor<uint64_t> aArrGm, GlobalTensor<uint64_t> xArrGm,
        GlobalTensor<uint64_t> yArrGm, LocalTensor<uint64_t> ptrUb, event_t evtMte2S, event_t evtSMte2)
    {
        if (!batchContig && b == cachedBatch) {
            return false;
        }
        if (!batchContig || chunkBase == INVALID_BATCH_IDX || b < chunkBase || b >= chunkBase + chunkLen) {
            chunkBase = b;
            const uint32_t remB = batchContig ? (bEnd - b) : 1U;
            chunkLen = (remB < PTR_CHUNK) ? remB : PTR_CHUNK;
            DataCopyExtParams cpP{1U, static_cast<uint32_t>(chunkLen * sizeof(uint64_t)), 0U, 0U, 0U};
            DataCopyPadExtParams<uint64_t> noPadP{false, 0U, 0U, 0ULL};
            DataCopyPad(ptrUb[0U], aArrGm[b], cpP, noPadP);
            DataCopyPad(ptrUb[PTR_CHUNK], xArrGm[b], cpP, noPadP);
            DataCopyPad(ptrUb[PTR_Y_SLOT * PTR_CHUNK], yArrGm[b], cpP, noPadP);
            SyncHard<HardEvent::MTE2_S>(evtMte2S);
        }
        const uint32_t localB = b - chunkBase;
        aPtr = ptrUb.GetValue(localB);
        xPtr = ptrUb.GetValue(PTR_CHUNK + localB);
        yPtr = ptrUb.GetValue(PTR_Y_SLOT * PTR_CHUNK + localB);
        if (!batchContig || localB + 1U == chunkLen) {
            SyncHard<HardEvent::S_MTE2>(evtSMte2);
        }
        cachedBatch = b;
        return true;
    }
};

struct GemvBatchGeometry {
    uint64_t uLda;
    int64_t incx64;
    int64_t incy64;
    int64_t startOffX;
    int64_t startOffY;
    uint64_t absIncx;
    uint64_t absIncy;
    uint64_t spanA;
    uint64_t spanX;
    uint64_t spanY;

    GEMV_INLINE void Init(const GemvBatchedTilingData& tiling, bool isOpN)
    {
        const uint32_t xDim = isOpN ? tiling.n : tiling.m;
        const uint32_t yDim = isOpN ? tiling.m : tiling.n;
        uLda = static_cast<uint64_t>(tiling.lda);
        incx64 = static_cast<int64_t>(tiling.incx);
        incy64 = static_cast<int64_t>(tiling.incy);
        startOffX = (incx64 >= 0LL) ? 0LL : (1LL - static_cast<int64_t>(xDim)) * incx64;
        startOffY = (incy64 >= 0LL) ? 0LL : (1LL - static_cast<int64_t>(yDim)) * incy64;
        absIncx = static_cast<uint64_t>(incx64 > 0LL ? incx64 : -incx64);
        absIncy = static_cast<uint64_t>(incy64 > 0LL ? incy64 : -incy64);
        spanA = uLda * static_cast<uint64_t>(tiling.n);
        spanX = 1ULL + static_cast<uint64_t>(xDim - 1U) * absIncx;
        spanY = 1ULL + static_cast<uint64_t>(yDim - 1U) * absIncy;
    }
};

GEMV_INLINE void ComputeGroupTileBounds(
    uint32_t dim, uint32_t align, uint32_t tilesPerBatch, uint32_t tileIdx, uint32_t& beginOut, uint32_t& endOut)
{
    if (tilesPerBatch <= 1U || align == 0U) {
        beginOut = 0U;
        endOut = dim;
        return;
    }
    const uint32_t nGroups = (dim + align - 1U) / align;
    const uint32_t gStart =
        static_cast<uint32_t>(SafeDivU64Common(static_cast<uint64_t>(tileIdx) * nGroups, tilesPerBatch));
    const uint32_t gEnd =
        static_cast<uint32_t>(SafeDivU64Common(static_cast<uint64_t>(tileIdx + 1U) * nGroups, tilesPerBatch));
    beginOut = gStart * align;
    const uint32_t rawEnd = gEnd * align;
    endOut = (rawEnd < dim) ? rawEnd : dim;
}

GEMV_INLINE void ComputeAlignedTileBounds(
    uint32_t dim, uint32_t align, uint32_t tilesPerBatch, uint32_t tileIdx, uint32_t& beginOut, uint32_t& endOut)
{
    if (tilesPerBatch <= 1U || align == 0U) {
        beginOut = 0U;
        endOut = dim;
        return;
    }
    if (dim >= tilesPerBatch * align) {
        ComputeGroupTileBounds(dim, align, tilesPerBatch, tileIdx, beginOut, endOut);
    } else {
        beginOut = static_cast<uint32_t>(SafeDivU64Common(static_cast<uint64_t>(tileIdx) * dim, tilesPerBatch));
        endOut = static_cast<uint32_t>(SafeDivU64Common(static_cast<uint64_t>(tileIdx + 1U) * dim, tilesPerBatch));
    }
}

template <typename TOut>
GEMV_INLINE void ScaleAddBetaAndCast(
    LocalTensor<float> accUb, GlobalTensor<TOut> yGm, int64_t startOffY, int64_t incy64, uint32_t yStart, uint32_t cnt,
    float alpha, float beta, bool betaZero, LocalTensor<TOut> yUb, LocalTensor<float> y32Ub, LocalTensor<TOut> winOut,
    LocalTensor<uint32_t> offUb, event_t evtMte2V, event_t evtVMte2)
{
    if (alpha != 1.0F) {
        Muls(accUb, accUb, alpha, static_cast<int32_t>(cnt));
        PipeBarrier<PIPE_V>();
    }
    if (!betaZero) {
        LoadVecFast<TOut>(yGm, startOffY, incy64, yStart, cnt, yUb, winOut, offUb, evtMte2V, evtVMte2);
        if constexpr (std::is_same<TOut, float>::value) {
            Axpy(accUb, yUb.template ReinterpretCast<float>(), beta, static_cast<int32_t>(cnt));
            PipeBarrier<PIPE_V>();
        } else {
            CastToF32<TOut>(y32Ub, yUb, cnt);
            Axpy(accUb, y32Ub, beta, static_cast<int32_t>(cnt));
            PipeBarrier<PIPE_V>();
        }
        SyncHard<HardEvent::V_MTE2>(evtVMte2);
    }
    if constexpr (!std::is_same<TOut, float>::value) {
        CastFromF32<TOut>(yUb, accUb, cnt);
    }
}

template <typename TIn, typename TOut>
GEMV_INLINE void InitAuxIoBufs(
    TPipe* pipe, TBuf<TPosition::VECCALC>& bWin, TBuf<TPosition::VECCALC>& bOff, TBuf<TPosition::VECCALC>& bStoreOff,
    TBuf<TPosition::VECCALC>& bPtr, LocalTensor<TIn>& winIn, LocalTensor<TOut>& winOut, LocalTensor<uint32_t>& off,
    LocalTensor<uint32_t>& storeOff, LocalTensor<uint64_t>& ptr)
{
    pipe->InitBuffer(bWin, WIN_BYTES);
    pipe->InitBuffer(bOff, OFF_MAX_ELEMS * sizeof(uint32_t));
    pipe->InitBuffer(bStoreOff, GM_WIN_MAX_SPAN * sizeof(uint32_t));
    pipe->InitBuffer(bPtr, PTR_ARRAY_COUNT * PTR_CHUNK * sizeof(uint64_t));
    winIn = bWin.Get<TIn>();
    winOut = bWin.Get<TOut>();
    off = bOff.Get<uint32_t>();
    storeOff = bStoreOff.Get<uint32_t>();
    ptr = bPtr.Get<uint64_t>();
}

} // namespace gemv_batched_arch22

// ============================================================================
// Reusable 5-Variant Kernel Entry & Dispatch Macros (eliminates 5x boilerplate)
// ============================================================================
#define DEFINE_GEMV_BATCHED_5_KERNELS(prefix, KernelClass)                                                         \
    extern "C" __global__ __aicore__ void prefix##_s_kernel(                                                       \
        GM_ADDR aArray, GM_ADDR xArray, GM_ADDR yArray, GemvBatchedTilingData tiling)                              \
    {                                                                                                              \
        KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);                                                            \
        AscendC::TPipe pipe;                                                                                       \
        KernelClass<float, float> op;                                                                              \
        op.Process(aArray, xArray, yArray, tiling, &pipe);                                                         \
    }                                                                                                              \
    extern "C" __global__ __aicore__ void prefix##_hsh_kernel(                                                     \
        GM_ADDR aArray, GM_ADDR xArray, GM_ADDR yArray, GemvBatchedTilingData tiling)                              \
    {                                                                                                              \
        KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);                                                            \
        AscendC::TPipe pipe;                                                                                       \
        KernelClass<half, half> op;                                                                                \
        op.Process(aArray, xArray, yArray, tiling, &pipe);                                                         \
    }                                                                                                              \
    extern "C" __global__ __aicore__ void prefix##_hss_kernel(                                                     \
        GM_ADDR aArray, GM_ADDR xArray, GM_ADDR yArray, GemvBatchedTilingData tiling)                              \
    {                                                                                                              \
        KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);                                                            \
        AscendC::TPipe pipe;                                                                                       \
        KernelClass<half, float> op;                                                                               \
        op.Process(aArray, xArray, yArray, tiling, &pipe);                                                         \
    }                                                                                                              \
    extern "C" __global__ __aicore__ void prefix##_tst_kernel(                                                     \
        GM_ADDR aArray, GM_ADDR xArray, GM_ADDR yArray, GemvBatchedTilingData tiling)                              \
    {                                                                                                              \
        KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);                                                            \
        AscendC::TPipe pipe;                                                                                       \
        KernelClass<bfloat16_t, bfloat16_t> op;                                                                    \
        op.Process(aArray, xArray, yArray, tiling, &pipe);                                                         \
    }                                                                                                              \
    extern "C" __global__ __aicore__ void prefix##_tss_kernel(                                                     \
        GM_ADDR aArray, GM_ADDR xArray, GM_ADDR yArray, GemvBatchedTilingData tiling)                              \
    {                                                                                                              \
        KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);                                                            \
        AscendC::TPipe pipe;                                                                                       \
        KernelClass<bfloat16_t, float> op;                                                                         \
        op.Process(aArray, xArray, yArray, tiling, &pipe);                                                         \
    }                                                                                                              \
    aclError prefix##_kernel_do(                                                                                   \
        uint8_t* aArray, uint8_t* xArray, uint8_t* yArray, const GemvBatchedTilingData& tiling, uint32_t blockDim, \
        void* stream)                                                                                              \
    {                                                                                                              \
        switch (tiling.dtype) {                                                                                    \
            case GEMV_BATCHED_DTYPE_HSH:                                                                           \
                prefix##_hsh_kernel<<<blockDim, nullptr, stream>>>(aArray, xArray, yArray, tiling);                \
                break;                                                                                             \
            case GEMV_BATCHED_DTYPE_HSS:                                                                           \
                prefix##_hss_kernel<<<blockDim, nullptr, stream>>>(aArray, xArray, yArray, tiling);                \
                break;                                                                                             \
            case GEMV_BATCHED_DTYPE_TST:                                                                           \
                prefix##_tst_kernel<<<blockDim, nullptr, stream>>>(aArray, xArray, yArray, tiling);                \
                break;                                                                                             \
            case GEMV_BATCHED_DTYPE_TSS:                                                                           \
                prefix##_tss_kernel<<<blockDim, nullptr, stream>>>(aArray, xArray, yArray, tiling);                \
                break;                                                                                             \
            default:                                                                                               \
                prefix##_s_kernel<<<blockDim, nullptr, stream>>>(aArray, xArray, yArray, tiling);                  \
                break;                                                                                             \
        }                                                                                                          \
        return aclrtGetLastError(ACL_RT_THREAD_LEVEL);                                                             \
    }

#define DEFINE_GEMV_BATCHED_5_SPLITK_KERNELS(prefix, KernelClass)                                                   \
    extern "C" __global__ __aicore__ void prefix##_s_kernel(                                                        \
        GM_ADDR aArray, GM_ADDR xArray, GM_ADDR yArray, GM_ADDR workspace, GemvBatchedTilingData tiling)            \
    {                                                                                                               \
        KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);                                                             \
        AscendC::TPipe pipe;                                                                                        \
        KernelClass<float, float> op;                                                                               \
        op.Process(aArray, xArray, yArray, workspace, tiling, &pipe);                                               \
    }                                                                                                               \
    extern "C" __global__ __aicore__ void prefix##_hsh_kernel(                                                      \
        GM_ADDR aArray, GM_ADDR xArray, GM_ADDR yArray, GM_ADDR workspace, GemvBatchedTilingData tiling)            \
    {                                                                                                               \
        KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);                                                             \
        AscendC::TPipe pipe;                                                                                        \
        KernelClass<half, half> op;                                                                                 \
        op.Process(aArray, xArray, yArray, workspace, tiling, &pipe);                                               \
    }                                                                                                               \
    extern "C" __global__ __aicore__ void prefix##_hss_kernel(                                                      \
        GM_ADDR aArray, GM_ADDR xArray, GM_ADDR yArray, GM_ADDR workspace, GemvBatchedTilingData tiling)            \
    {                                                                                                               \
        KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);                                                             \
        AscendC::TPipe pipe;                                                                                        \
        KernelClass<half, float> op;                                                                                \
        op.Process(aArray, xArray, yArray, workspace, tiling, &pipe);                                               \
    }                                                                                                               \
    extern "C" __global__ __aicore__ void prefix##_tst_kernel(                                                      \
        GM_ADDR aArray, GM_ADDR xArray, GM_ADDR yArray, GM_ADDR workspace, GemvBatchedTilingData tiling)            \
    {                                                                                                               \
        KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);                                                             \
        AscendC::TPipe pipe;                                                                                        \
        KernelClass<bfloat16_t, bfloat16_t> op;                                                                     \
        op.Process(aArray, xArray, yArray, workspace, tiling, &pipe);                                               \
    }                                                                                                               \
    extern "C" __global__ __aicore__ void prefix##_tss_kernel(                                                      \
        GM_ADDR aArray, GM_ADDR xArray, GM_ADDR yArray, GM_ADDR workspace, GemvBatchedTilingData tiling)            \
    {                                                                                                               \
        KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);                                                             \
        AscendC::TPipe pipe;                                                                                        \
        KernelClass<bfloat16_t, float> op;                                                                          \
        op.Process(aArray, xArray, yArray, workspace, tiling, &pipe);                                               \
    }                                                                                                               \
    aclError prefix##_kernel_do(                                                                                    \
        uint8_t* aArray, uint8_t* xArray, uint8_t* yArray, uint8_t* workspace, const GemvBatchedTilingData& tiling, \
        uint32_t blockDim, void* stream)                                                                            \
    {                                                                                                               \
        switch (tiling.dtype) {                                                                                     \
            case GEMV_BATCHED_DTYPE_HSH:                                                                            \
                prefix##_hsh_kernel<<<blockDim, nullptr, stream>>>(aArray, xArray, yArray, workspace, tiling);      \
                break;                                                                                              \
            case GEMV_BATCHED_DTYPE_HSS:                                                                            \
                prefix##_hss_kernel<<<blockDim, nullptr, stream>>>(aArray, xArray, yArray, workspace, tiling);      \
                break;                                                                                              \
            case GEMV_BATCHED_DTYPE_TST:                                                                            \
                prefix##_tst_kernel<<<blockDim, nullptr, stream>>>(aArray, xArray, yArray, workspace, tiling);      \
                break;                                                                                              \
            case GEMV_BATCHED_DTYPE_TSS:                                                                            \
                prefix##_tss_kernel<<<blockDim, nullptr, stream>>>(aArray, xArray, yArray, workspace, tiling);      \
                break;                                                                                              \
            default:                                                                                                \
                prefix##_s_kernel<<<blockDim, nullptr, stream>>>(aArray, xArray, yArray, workspace, tiling);        \
                break;                                                                                              \
        }                                                                                                           \
        return aclrtGetLastError(ACL_RT_THREAD_LEVEL);                                                              \
    }
