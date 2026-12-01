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
#include "chpmv_kernel.h"

#pragma clang fp contract(off)
#include "chpmv_vector.h"

// Complete-x paired accumulation has its own module so existing entry bodies
// and their device binary layout do not depend on this specialization.
extern "C" __global__ __aicore__ void chpmv_pair_x_kernel(GM_ADDR ap, GM_ADDR x, GM_ADDR y, ChpmvTilingData t)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    ChpmvVector<false, false, false, true, true> kernel(t);
    kernel.Run(ap, x, y);
}

extern "C" __global__ __aicore__ void chpmv_pair_x_shifted_kernel(GM_ADDR ap, GM_ADDR x, GM_ADDR y, ChpmvTilingData t)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    ChpmvVector<false, false, true, true, true> kernel(t);
    kernel.Run(ap, x, y);
}

extern "C" __global__ __aicore__ void chpmv_pair_window_kernel(GM_ADDR ap, GM_ADDR x, GM_ADDR y, ChpmvTilingData t)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    ChpmvVector<true, false, false, false, true> kernel(t);
    kernel.Run(ap, x, y);
}

extern "C" __global__ __aicore__ void chpmv_pair_window_shifted_kernel(
    GM_ADDR ap, GM_ADDR x, GM_ADDR y, ChpmvTilingData t)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    ChpmvVector<true, false, true, false, true> kernel(t);
    kernel.Run(ap, x, y);
}

const void* chpmv_pair_window_symbol(bool shifted)
{
    return shifted ? reinterpret_cast<const void*>(chpmv_pair_window_shifted_kernel) :
                     reinterpret_cast<const void*>(chpmv_pair_window_kernel);
}

const void* chpmv_pair_x_symbol(bool shifted)
{
    return shifted ? reinterpret_cast<const void*>(chpmv_pair_x_shifted_kernel) :
                     reinterpret_cast<const void*>(chpmv_pair_x_kernel);
}

// Bounded valid-element DMA avoids materializing the holes of a wide x stride.
extern "C" __global__ __aicore__ void chpmv_wide_x_kernel(GM_ADDR ap, GM_ADDR x, GM_ADDR y, ChpmvTilingData t)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    ChpmvVector<false, false, false, false, false, false, true> kernel(t);
    kernel.Run(ap, x, y);
}

extern "C" __global__ __aicore__ void chpmv_wide_x_shifted_kernel(GM_ADDR ap, GM_ADDR x, GM_ADDR y, ChpmvTilingData t)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    ChpmvVector<false, false, true, false, false, false, true> kernel(t);
    kernel.Run(ap, x, y);
}

const void* chpmv_wide_x_symbol(bool shifted)
{
    return shifted ? reinterpret_cast<const void*>(chpmv_wide_x_shifted_kernel) :
                     reinterpret_cast<const void*>(chpmv_wide_x_kernel);
}

extern "C" __global__ __aicore__ void chpmv_paired_strided_x_kernel(GM_ADDR ap, GM_ADDR x, GM_ADDR y, ChpmvTilingData t)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    ChpmvVector<false, false, false, false, true, false, true> kernel(t);
    kernel.Run(ap, x, y);
}

extern "C" __global__ __aicore__ void chpmv_paired_strided_x_shifted_kernel(
    GM_ADDR ap, GM_ADDR x, GM_ADDR y, ChpmvTilingData t)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    ChpmvVector<false, false, true, false, true, false, true> kernel(t);
    kernel.Run(ap, x, y);
}

const void* chpmv_paired_strided_x_symbol(bool shifted)
{
    return shifted ? reinterpret_cast<const void*>(chpmv_paired_strided_x_shifted_kernel) :
                     reinterpret_cast<const void*>(chpmv_paired_strided_x_kernel);
}
