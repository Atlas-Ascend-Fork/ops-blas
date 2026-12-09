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
 * \file gemv_strided_batched_kernel.h
 * \brief Kernel launch declaration for aclblasGemvStridedBatched (arch22 / dav-2201).
 */

#pragma once

#include <cstdint>
#include "acl/acl.h"
#include "gemv_strided_batched_tiling_data.h"

aclError gemv_strided_batched_kernel_do(
    uint8_t* a, uint8_t* x, uint8_t* y, uint8_t* workspace, const GemvStridedBatchedTilingData& tiling,
    uint32_t numBlocks, void* stream);

aclError gemv_strided_batched_long_do(
    uint8_t* a, uint8_t* x, uint8_t* y, const GemvStridedBatchedTilingData& tiling, uint32_t blocks, void* stream,
    uint32_t plain);

void LaunchPackedCubeStage(
    uint32_t blocks, void* stream, uint8_t* a, uint8_t* x, uint8_t* y, uint8_t* workspace,
    const GemvStridedBatchedTilingData& t);

void LaunchDenseCube(
    uint32_t blocks, void* stream, uint8_t* a, uint8_t* x, uint8_t* y, const GemvStridedBatchedTilingData& t);

void LaunchCatlassGemv(
    uint32_t blocks, void* stream, uint8_t* a, uint8_t* x, uint8_t* y, GemvStridedBatchedTilingData tiling);

aclError gemv_strided_batched_longnarrow_do(
    uint8_t* a, uint8_t* x, uint8_t* y, const GemvStridedBatchedTilingData& t, uint32_t blocks, void* stream);

aclError gemv_strided_batched_widesquare_do(
    uint8_t* a, uint8_t* x, uint8_t* y, const GemvStridedBatchedTilingData& t, uint32_t blocks, void* stream);

aclError gemv_strided_batched_fold_do(
    uint8_t* a, uint8_t* x, uint8_t* y, const GemvStridedBatchedTilingData& t, uint32_t blocks, void* stream);

aclError gemv_strided_batched_skew_do(
    uint8_t*, uint8_t*, uint8_t*, const GemvStridedBatchedTilingData&, uint32_t, void*);

aclError gemv_strided_batched_reverse2048_do(
    uint8_t* a, uint8_t* x, uint8_t* y, const GemvStridedBatchedTilingData& t, uint32_t blocks, void* stream);

aclError gemv_strided_batched_widestrided_do(
    uint8_t* a, uint8_t* x, uint8_t* y, uint8_t* workspace, const GemvStridedBatchedTilingData& t, uint32_t vecBlocks,
    uint32_t cubeBlocks, void* stream);

aclError LaunchHalfColumns(
    uint32_t blocks, void* stream, uint8_t* a, uint8_t* x, uint8_t* y, GemvStridedBatchedTilingData t);
aclError LaunchSparse129(
    uint32_t blocks, void* stream, uint8_t* a, uint8_t* x, uint8_t* y, GemvStridedBatchedTilingData t);
aclError LaunchSmallTall(
    uint32_t blocks, void* stream, uint8_t* a, uint8_t* x, uint8_t* y, GemvStridedBatchedTilingData t);
aclError LaunchFiveRows(
    uint32_t blocks, void* stream, uint8_t* a, uint8_t* x, uint8_t* y, GemvStridedBatchedTilingData t);
aclError LaunchHalfPackedLanes(
    uint32_t blocks, void* stream, uint8_t* a, uint8_t* x, uint8_t* y, GemvStridedBatchedTilingData t);
aclError LaunchHalfTallPair(
    void* stream, uint8_t* a, uint8_t* x, uint8_t* y, uint8_t* ws, GemvStridedBatchedTilingData t);
aclError LaunchReverse33(
    uint32_t blocks, void* stream, uint8_t* a, uint8_t* x, uint8_t* y, GemvStridedBatchedTilingData t);
aclError LaunchHalfSparsePair(void* stream, uint8_t* a, uint8_t* x, uint8_t* y, GemvStridedBatchedTilingData t);
aclError LaunchNativeScale(
    unsigned cores, void* stream, uint8_t* a, uint8_t* x, uint8_t* y, const GemvStridedBatchedTilingData& t);
aclError LaunchNarrowF32(
    unsigned cores, void* stream, uint8_t* a, uint8_t* x, uint8_t* y, const GemvStridedBatchedTilingData& t);
aclError LaunchFullColumns(void* stream, uint8_t* a, uint8_t* x, uint8_t* y, const GemvStridedBatchedTilingData& t);
aclError LaunchDirectVector(
    unsigned cores, void* stream, uint8_t* a, uint8_t* x, uint8_t* y, const GemvStridedBatchedTilingData& t);
aclError LaunchInterleaved(
    unsigned cores, void* stream, uint8_t* a, uint8_t* x, uint8_t* y, const GemvStridedBatchedTilingData& t);
aclError LaunchShortColumns(
    unsigned cores, void* stream, uint8_t* a, uint8_t* x, uint8_t* y, const GemvStridedBatchedTilingData& t);
aclError LaunchLongTail4(
    uint32_t blocks, void* stream, uint8_t* a, uint8_t* x, uint8_t* y, GemvStridedBatchedTilingData t);
aclError LaunchHalfScaleSparse(
    uint32_t blocks, void* stream, uint8_t* a, uint8_t* x, uint8_t* y, GemvStridedBatchedTilingData t);
aclError LaunchHalfTailColumns(
    uint32_t blocks, void* stream, uint8_t* a, uint8_t* x, uint8_t* y, GemvStridedBatchedTilingData t);
aclError LaunchSingleColumn(
    uint32_t blocks, void* stream, uint8_t* a, uint8_t* x, uint8_t* y, GemvStridedBatchedTilingData t);
aclError LaunchSparsePair(void* stream, uint8_t* a, uint8_t* x, uint8_t* y, GemvStridedBatchedTilingData t);
aclError LaunchResidentDense(void* stream, uint8_t* a, uint8_t* x, uint8_t* y, GemvStridedBatchedTilingData t);

void LaunchVectorKernel(
    uint32_t blocks, void* stream, uint8_t* a, uint8_t* x, uint8_t* y, const GemvStridedBatchedTilingData& t);

void LaunchPanelKernel(
    uint32_t blocks, void* stream, uint8_t* a, uint8_t* x, uint8_t* buffer, const GemvStridedBatchedTilingData& t,
    uint8_t* output);

void LaunchMixedPanelKernel(
    uint32_t blocks, void* stream, uint8_t* a, uint8_t* x, uint8_t* y, uint8_t* workspace,
    const GemvStridedBatchedTilingData& t);

void LaunchPackKernel(
    uint32_t blocks, void* stream, uint8_t* x, uint8_t* packed, const GemvStridedBatchedTilingData& t);

void LaunchReductionKernel(
    uint32_t blocks, void* stream, uint8_t* partial, uint8_t* y, const GemvStridedBatchedTilingData& t);
