/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#pragma once

#include "kernel_operator.h"

namespace gemv_sb {
template <typename T>
__aicore__ inline AscendC::GlobalTensor<T> BindGlobalTensor(GM_ADDR address)
{
    AscendC::GlobalTensor<T> tensor;
    tensor.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(address));
    return tensor;
}

template <AscendC::HardEvent Event>
__aicore__ inline void WaitPipe(AscendC::TPipe& pipe)
{
    const auto id = static_cast<event_t>(pipe.FetchEventID(Event));
    AscendC::SetFlag<Event>(id);
    AscendC::WaitFlag<Event>(id);
}

template <class T>
__aicore__ inline T Smaller(T lhs, T rhs)
{
    return lhs < rhs ? lhs : rhs;
}
template <class Value, class Lower, class Upper>
__aicore__ inline bool Within(Value value, Lower lower, Upper upper)
{
    return value >= lower && value <= upper;
}

__aicore__ inline bool SupportsScaledVector(float alpha)
{
    return alpha != 0 && alpha > -64 && alpha < 64;
}

__aicore__ inline int64_t IncrementMagnitude(int32_t increment)
{
    return increment < 0 ? -static_cast<int64_t>(increment) : increment;
}

} // namespace gemv_sb

namespace gemv_sb::device {
using AscendC::Add;
using AscendC::Adds;
using AscendC::Axpy;
using AscendC::BinaryRepeatParams;
using AscendC::BlockReduceSum;
using AscendC::Brcb;
using AscendC::BrcbRepeatParams;
using AscendC::CMPMODE;
using AscendC::CacheMode;
using AscendC::CacheRwMode;
using AscendC::Cast;
using AscendC::CompareScalar;
using AscendC::CreateVecIndex;
using AscendC::CrossCoreSetFlag;
using AscendC::CrossCoreWaitFlag;
using AscendC::DataCopy;
using AscendC::DataCopyExtParams;
using AscendC::DataCopyPad;
using AscendC::DataCopyPadExtParams;
using AscendC::DataCopyParams;
using AscendC::Duplicate;
using AscendC::Fixpipe;
using AscendC::FixpipeParamsV220;
using AscendC::Gather;
using AscendC::GetBlockIdx;
using AscendC::GetBlockNum;
using AscendC::GetSubBlockIdx;
using AscendC::GlobalTensor;
using AscendC::HardEvent;
using AscendC::LoadData;
using AscendC::LoadData2DParams;
using AscendC::LocalTensor;
using AscendC::Maxs;
using AscendC::Mins;
using AscendC::Mmad;
using AscendC::MmadParams;
using AscendC::Mul;
using AscendC::MulAddDst;
using AscendC::Muls;
using AscendC::Nd2NzParams;
using AscendC::PairReduceSum;
using AscendC::PipeBarrier;
using AscendC::ReduceSum;
using AscendC::RoundMode;
using AscendC::SELMODE;
using AscendC::Select;
using AscendC::SetFlag;
using AscendC::ShiftLeft;
using AscendC::ShiftRight;
using AscendC::Sub;
using AscendC::SyncAll;
using AscendC::TBuf;
using AscendC::TPipe;
using AscendC::TPosition;
using AscendC::UnaryRepeatParams;
using AscendC::WaitFlag;
using AscendC::WholeReduceSum;
} // namespace gemv_sb::device
