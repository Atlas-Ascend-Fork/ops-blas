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
#include "acl/acl.h"
#include "kernel_operator.h"
#include "simt_api/asc_simt.h"
#include "common/helper/index_reduce_arch35.h"
#include "common/helper/kernel_constant.h"
#include "isamax_tiling_data.h"
#include "isamax_kernel.h"

using namespace AscendC;

constexpr uint32_t BYTENUM_PER_FLOAT32 = 4;
constexpr uint32_t UB_BYTENUM_PER_BLOCK = 32;
constexpr uint32_t ELEMENTS_PER_BLOCK = UB_BYTENUM_PER_BLOCK / BYTENUM_PER_FLOAT32;
constexpr uint32_t REDUCE_REPEAT_BYTES = 256;
constexpr uint32_t ELEMENTS_PER_REPEAT = REDUCE_REPEAT_BYTES / BYTENUM_PER_FLOAT32;

class IsamaxAIVBase {
protected:
    TPipe* pipe_;
    TBuf<TPosition::VECIN> inBuf_;
    TBuf<TPosition::VECCALC> outBuf_;
    TBuf<TPosition::VECCALC> workBuf_;
    GlobalTensor<float> inGM;
    int32_t blockIdx;
    uint32_t computeNum;
    uint32_t startOffset;
    uint32_t maxDataCount;
    float bestVal_;
    uint32_t bestIdx_;
    bool hasValue_;

    __aicore__ inline void InitBase(TPipe* pipe, GM_ADDR inDevice, const IsamaxTilingData& tdata)
    {
        pipe_ = pipe;
        blockIdx = GetBlockIdx();
        uint32_t blockId = static_cast<uint32_t>(blockIdx);
        startOffset = blockId * tdata.perCoreN;
        computeNum = (blockId == tdata.useCoreNum - 1) ? tdata.lastCoreN : tdata.perCoreN;

        inGM.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(inDevice), tdata.totalN);
        maxDataCount = tdata.tileSize;

        int elementsPerRepeat = REDUCE_REPEAT_BYTES / sizeof(float);
        int level1RepeatCnt = (maxDataCount + elementsPerRepeat - 1) / elementsPerRepeat;
        int level1AlignEnd = (level1RepeatCnt + ELEMENTS_PER_BLOCK - 1) / ELEMENTS_PER_BLOCK * ELEMENTS_PER_BLOCK;
        uint32_t workBufByteLen = level1AlignEnd * sizeof(float);

        pipe_->InitBuffer(inBuf_, maxDataCount * sizeof(float));
        pipe_->InitBuffer(workBuf_, workBufByteLen + UB_BYTENUM_PER_BLOCK);
        pipe_->InitBuffer(outBuf_, UB_BYTENUM_PER_BLOCK);

        bestVal_ = 0.0f;
        bestIdx_ = 0;
        hasValue_ = false;
    }

    __aicore__ inline void ProcessFullTiles()
    {
        uint32_t repeatTimes = computeNum / maxDataCount;
        uint32_t localStartOffset = startOffset;
        uint32_t localMaxDataCount = maxDataCount;
        float bestVal = bestVal_;
        uint32_t bestIdx = bestIdx_;
        bool hasValue = hasValue_;

        for (uint32_t i = 0; i < repeatTimes; i++) {
            uint32_t currOffset = localStartOffset + i * localMaxDataCount;

            LocalTensor<float> inLocal = inBuf_.Get<float>();
            DataCopy(inLocal, inGM[currOffset], localMaxDataCount);
            SetFlag<HardEvent::MTE2_V>(0);
            WaitFlag<HardEvent::MTE2_V>(0);

            LocalTensor<float> workLocal = workBuf_.Get<float>();
            LocalTensor<float> outLocal = outBuf_.Get<float>();

            Abs(inLocal, inLocal, localMaxDataCount);
            ReduceMax(outLocal, inLocal, workLocal, localMaxDataCount, true);
            SetFlag<HardEvent::V_S>(0);
            WaitFlag<HardEvent::V_S>(0);

            float tileMaxVal = outLocal.GetValue(0);
            float idxFloat = outLocal.GetValue(1);
            uint32_t tileLocalIdx = *reinterpret_cast<uint32_t*>(&idxFloat);
            uint32_t tileGlobalIdx = localStartOffset + i * localMaxDataCount + tileLocalIdx;

            if (!(tileMaxVal != tileMaxVal) &&
                (!hasValue || tileMaxVal > bestVal || (tileMaxVal == bestVal && tileGlobalIdx < bestIdx))) {
                bestVal = tileMaxVal;
                bestIdx = tileGlobalIdx;
                hasValue = true;
            }
            SetFlag<HardEvent::V_MTE2>(0);
            WaitFlag<HardEvent::V_MTE2>(0);
        }

        bestVal_ = bestVal;
        bestIdx_ = bestIdx;
        hasValue_ = hasValue;
    }

    __aicore__ inline void ProcessRemainder()
    {
        uint32_t repeatTimes = computeNum / maxDataCount;
        uint32_t remainNum = computeNum % maxDataCount;
        if (remainNum == 0) {
            return;
        }

        uint32_t currOffset = startOffset + repeatTimes * maxDataCount;

        DataCopyParams copyParams{1, static_cast<uint16_t>(remainNum * sizeof(float)), 0, 0};
        uint8_t paddingNum =
            static_cast<uint8_t>((ELEMENTS_PER_BLOCK - remainNum % ELEMENTS_PER_BLOCK) % ELEMENTS_PER_BLOCK);
        DataCopyPadParams padParams{true, 0, paddingNum, 0};

        LocalTensor<float> inLocal = inBuf_.Get<float>();
        DataCopyPad(inLocal, inGM[currOffset], copyParams, padParams);
        SetFlag<HardEvent::MTE2_V>(0);
        WaitFlag<HardEvent::MTE2_V>(0);

        uint32_t alignedRemain = ((remainNum + ELEMENTS_PER_BLOCK - 1) / ELEMENTS_PER_BLOCK) * ELEMENTS_PER_BLOCK;

        LocalTensor<float> workLocal = workBuf_.Get<float>();
        LocalTensor<float> outLocal = outBuf_.Get<float>();

        Abs(inLocal, inLocal, alignedRemain);
        ReduceMax(outLocal, inLocal, workLocal, alignedRemain, true);
        SetFlag<HardEvent::V_S>(0);
        WaitFlag<HardEvent::V_S>(0);

        float tileMaxVal = outLocal.GetValue(0);
        float idxFloat = outLocal.GetValue(1);
        uint32_t tileLocalIdx = *reinterpret_cast<uint32_t*>(&idxFloat);
        uint32_t tileGlobalIdx = startOffset + repeatTimes * maxDataCount + tileLocalIdx;

        if (!(tileMaxVal != tileMaxVal) &&
            (!hasValue_ || tileMaxVal > bestVal_ || (tileMaxVal == bestVal_ && tileGlobalIdx < bestIdx_))) {
            bestVal_ = tileMaxVal;
            bestIdx_ = tileGlobalIdx;
            hasValue_ = true;
        }
    }
};

class IsamaxAIV : public IsamaxAIVBase {
public:
    __aicore__ inline IsamaxAIV() {}
    __aicore__ inline void Init(TPipe* pipe, GM_ADDR inDevice, GM_ADDR wsDevice, const IsamaxTilingData& tdata);
    __aicore__ inline void Process();

private:
    __aicore__ inline void WriteWorkspace();
    GlobalTensor<float> wsGM;
};

__aicore__ inline void IsamaxAIV::Init(TPipe* pipe, GM_ADDR inDevice, GM_ADDR wsDevice, const IsamaxTilingData& tdata)
{
    InitBase(pipe, inDevice, tdata);
    wsGM.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(wsDevice), tdata.useCoreNum * 2);
}

__aicore__ inline void IsamaxAIV::Process()
{
    if (computeNum == 0) {
        return;
    }
    ProcessFullTiles();
    ProcessRemainder();
    WriteWorkspace();
}

__aicore__ inline void IsamaxAIV::WriteWorkspace()
{
    WriteIndexReduceWorkspace(outBuf_.Get<float>(), wsGM, static_cast<uint32_t>(blockIdx), bestVal_, bestIdx_);
}

class IsamaxAIVSmall : public IsamaxAIVBase {
public:
    __aicore__ inline IsamaxAIVSmall() {}
    __aicore__ inline void Init(TPipe* pipe, GM_ADDR inDevice, GM_ADDR resultDevice, const IsamaxTilingData& tdata);
    __aicore__ inline void Process();

private:
    __aicore__ inline void WriteResult();
    GlobalTensor<int32_t> resultGM;
};

__aicore__ inline void IsamaxAIVSmall::Init(
    TPipe* pipe, GM_ADDR inDevice, GM_ADDR resultDevice, const IsamaxTilingData& tdata)
{
    InitBase(pipe, inDevice, tdata);
    resultGM.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(resultDevice), 1);
}

__aicore__ inline void IsamaxAIVSmall::Process()
{
    if (computeNum == 0) {
        return;
    }
    ProcessFullTiles();
    ProcessRemainder();
    WriteResult();
}

__aicore__ inline void IsamaxAIVSmall::WriteResult()
{
    int32_t result = static_cast<int32_t>(bestIdx_) + 1;

    LocalTensor<int32_t> outLocal = outBuf_.Get<int32_t>();
    Duplicate<int32_t>(outLocal, result, ELEMENTS_PER_BLOCK);
    SetFlag<HardEvent::V_MTE3>(0);
    WaitFlag<HardEvent::V_MTE3>(0);

    DataCopyParams writeParams{1, static_cast<uint16_t>(sizeof(int32_t)), 0, 0};
    DataCopyPad(resultGM[0], outLocal, writeParams);
}

__simt_vf__ __aicore__ LAUNCH_BOUND(SIMT_MAX_THREAD_NUM) inline void IsamaxSimtCompute(
    uint32_t calNum, uint32_t blockStartOffset, uint32_t stride, __gm__ const float* xGm, __gm__ float* wsSlotPtr)
{
    __ubuf__ float ubPartialVals[SIMT_MAX_THREAD_NUM];
    __ubuf__ uint32_t ubPartialIdxs[SIMT_MAX_THREAD_NUM];

    float bestVal = 0.0f;
    uint32_t bestIdx = 0;
    bool hasValue = false;

    if (calNum > 0 && threadIdx.x < calNum) {
        for (uint32_t i = threadIdx.x; i < calNum; i += blockDim.x) {
            float xVal = xGm[(blockStartOffset + i) * stride];
            float absVal = (xVal >= 0.0f) ? xVal : -xVal;
            if (!(absVal != absVal) &&
                (!hasValue || absVal > bestVal || (absVal == bestVal && (blockStartOffset + i) < bestIdx))) {
                bestVal = absVal;
                bestIdx = blockStartOffset + i;
                hasValue = true;
            }
        }
    }

    ubPartialVals[threadIdx.x] = bestVal;
    ubPartialIdxs[threadIdx.x] = bestIdx;
    asc_syncthreads();

    unsigned int blockPow2 = 1;
    while (blockPow2 < blockDim.x)
        blockPow2 <<= 1;

    for (unsigned int s = blockPow2 >> 1; s > 0; s >>= 1) {
        if (threadIdx.x < s && (threadIdx.x + s) < blockDim.x) {
            float otherVal = ubPartialVals[threadIdx.x + s];
            uint32_t otherIdx = ubPartialIdxs[threadIdx.x + s];
            const float myVal = ubPartialVals[threadIdx.x];
            const uint32_t myIdx = ubPartialIdxs[threadIdx.x];
            const bool otherValid = otherVal == otherVal;
            const bool otherBetter = otherVal > myVal || (otherVal == myVal && otherIdx < myIdx);
            if (otherValid && otherBetter) {
                ubPartialVals[threadIdx.x] = otherVal;
                ubPartialIdxs[threadIdx.x] = otherIdx;
            }
        }
        asc_syncthreads();
    }

    if (threadIdx.x == 0) {
        wsSlotPtr[0] = ubPartialVals[0];
        reinterpret_cast<__gm__ uint32_t*>(wsSlotPtr + 1)[0] = ubPartialIdxs[0];
    }
}

extern "C" __global__ __aicore__ void isamax_aiv_kernel(GM_ADDR x, GM_ADDR workSpace, IsamaxTilingData tdata)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    IsamaxAIV op;
    op.Init(&pipe, x, workSpace, tdata);
    op.Process();
}

extern "C" __global__ __aicore__ void isamax_small_kernel(GM_ADDR x, GM_ADDR result, IsamaxTilingData tdata)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    IsamaxAIVSmall op;
    op.Init(&pipe, x, result, tdata);
    op.Process();
}

extern "C" __global__ __aicore__ void isamax_simt_kernel(GM_ADDR x, GM_ADDR workSpace, IsamaxTilingData tdata)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);

    int32_t blockIdx = GetBlockIdx();
    uint32_t blockId = static_cast<uint32_t>(blockIdx);
    uint32_t calNum = (blockId == tdata.useCoreNum - 1) ? tdata.lastCoreN : tdata.perCoreN;
    uint32_t startOffset = blockId * tdata.perCoreN;

    if (calNum > 0) {
        uint32_t wsBase = blockId * 2;
        __gm__ float* wsSlotPtr = reinterpret_cast<__gm__ float*>(workSpace) + wsBase;
        asc_vf_call<IsamaxSimtCompute>(
            dim3{tdata.nthreads, 1, 1}, calNum, startOffset, tdata.incx, reinterpret_cast<__gm__ const float*>(x),
            wsSlotPtr);
    }
}

extern "C" __global__ __aicore__ void isamax_reduce_kernel(GM_ADDR workSpace, GM_ADDR resultGM, IsamaxTilingData tdata)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;

    uint32_t useCoreNum = tdata.useCoreNum;
    uint32_t totalFloats = useCoreNum * 2;
    constexpr uint32_t ALIGN_FLOATS = ELEMENTS_PER_REPEAT;
    uint32_t alignedFloats = ((totalFloats + ALIGN_FLOATS - 1) / ALIGN_FLOATS) * ALIGN_FLOATS;

    TBuf<TPosition::VECCALC> buf;
    pipe.InitBuffer(buf, alignedFloats * sizeof(float));
    LocalTensor<float> wsData = buf.Get<float>();

    GlobalTensor<float> wsGM;
    wsGM.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(workSpace), alignedFloats);
    DataCopy(wsData, wsGM, alignedFloats);
    SetFlag<HardEvent::MTE2_S>(0);
    WaitFlag<HardEvent::MTE2_S>(0);

    float bestVal = 0.0f;
    uint32_t bestIdx = 0;
    bool hasValue = false;

    for (uint32_t i = 0; i < useCoreNum; i++) {
        float val = wsData.GetValue(i * 2);
        float idxFloat = wsData.GetValue(i * 2 + 1);
        uint32_t idx = *reinterpret_cast<uint32_t*>(&idxFloat);

        if (!(val != val) && (!hasValue || val > bestVal || (val == bestVal && idx < bestIdx))) {
            bestVal = val;
            bestIdx = idx;
            hasValue = true;
        }
    }

    if (!hasValue) {
        bestVal = 0.0f;
        bestIdx = 0;
    }

    int32_t result = static_cast<int32_t>(bestIdx) + 1;

    TBuf<TPosition::VECCALC> outBuf;
    pipe.InitBuffer(outBuf, UB_BYTENUM_PER_BLOCK);
    LocalTensor<int32_t> outLocal = outBuf.Get<int32_t>();
    Duplicate<int32_t>(outLocal, result, ELEMENTS_PER_BLOCK);
    SetFlag<HardEvent::V_MTE3>(0);
    WaitFlag<HardEvent::V_MTE3>(0);

    GlobalTensor<int32_t> outGM;
    outGM.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(resultGM), 1);
    DataCopyParams writeParams{1, static_cast<uint16_t>(sizeof(int32_t)), 0, 0};
    DataCopyPad(outGM, outLocal, writeParams);
}

aclError isamax_kernel_do(
    uint8_t* x, uint8_t* result, uint8_t* workSpace, const IsamaxTilingData& tiling, uint32_t numBlocks, void* stream)
{
    auto aclStream = static_cast<aclrtStream>(stream);
    // issue #1781: 预清线程历史残留错误后发射，返回本次发射状态，host 据此返回
    // EXECUTION_FAILED；partial 发射失败不再触发 reduce 阶段（对齐 ctbmv #1181 口径）
    (void)aclrtGetLastError(ACL_RT_THREAD_LEVEL);

    if (tiling.incx == 1) {
        if (numBlocks == 1 && tiling.lastCoreN <= FP32_MAX_DATA_COUNT) {
            isamax_small_kernel<<<1, nullptr, aclStream>>>(x, result, tiling);
            return aclrtGetLastError(ACL_RT_THREAD_LEVEL);
        }
        isamax_aiv_kernel<<<numBlocks, nullptr, aclStream>>>(x, workSpace, tiling);
        const aclError partialLaunch = aclrtGetLastError(ACL_RT_THREAD_LEVEL);
        if (partialLaunch != ACL_SUCCESS) {
            return partialLaunch;
        }
        isamax_reduce_kernel<<<1, nullptr, aclStream>>>(workSpace, result, tiling);
        return aclrtGetLastError(ACL_RT_THREAD_LEVEL);
    }

    isamax_simt_kernel<<<numBlocks, nullptr, aclStream>>>(x, workSpace, tiling);
    const aclError simtLaunch = aclrtGetLastError(ACL_RT_THREAD_LEVEL);
    if (simtLaunch != ACL_SUCCESS) {
        return simtLaunch;
    }
    isamax_reduce_kernel<<<1, nullptr, aclStream>>>(workSpace, result, tiling);
    return aclrtGetLastError(ACL_RT_THREAD_LEVEL);
}
