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

#include <cstdint>
#include "gemm_batched_tiling_data.h"

#ifndef GM_ADDR
#define GM_ADDR uint8_t*
#endif

// AIV kernels (gemm_batched_aiv_tiny_kernel.cpp / gemm_batched_aiv_pack_kernel.cpp)
void SgemmBatched22ScaleLaunch(uint32_t blocks, void* stream, GM_ADDR carray, GemmBatched22Tiling t);
void HgemmBatched22ScaleLaunch(uint32_t blocks, void* stream, GM_ADDR carray, GemmBatched22Tiling t);

void SgemmBatched22Tiny1x1Launch(
    uint32_t blocks, void* stream, GM_ADDR aarray, GM_ADDR barray, GM_ADDR carray, GemmBatched22Tiling t);
void HgemmBatched22Tiny1x1Launch(
    uint32_t blocks, void* stream, GM_ADDR aarray, GM_ADDR barray, GM_ADDR carray, GemmBatched22Tiling t);

void SgemmBatched22Rank1Launch(
    uint32_t blocks, void* stream, GM_ADDR aarray, GM_ADDR barray, GM_ADDR carray, GemmBatched22Tiling t);
void HgemmBatched22Rank1Launch(
    uint32_t blocks, void* stream, GM_ADDR aarray, GM_ADDR barray, GM_ADDR carray, GemmBatched22Tiling t);

void SgemmBatched22UltraTinyAivLaunch(
    uint32_t blocks, void* stream, GM_ADDR aarray, GM_ADDR barray, GM_ADDR carray, GemmBatched22Tiling t);
void HgemmBatched22UltraTinyAivLaunch(
    uint32_t blocks, void* stream, GM_ADDR aarray, GM_ADDR barray, GM_ADDR carray, GemmBatched22Tiling t);

void SgemmBatched22Batch8AivLaunch(
    uint32_t blocks, void* stream, GM_ADDR aarray, GM_ADDR barray, GM_ADDR carray, GemmBatched22Tiling t);
void HgemmBatched22Batch8AivLaunch(
    uint32_t blocks, void* stream, GM_ADDR aarray, GM_ADDR barray, GM_ADDR carray, GemmBatched22Tiling t);
void SgemmBatched22PrePackABLaunch(
    uint32_t blocks, void* stream, GM_ADDR aarray, GM_ADDR barray, GM_ADDR ws, GemmBatched22Tiling t);
void HgemmBatched22PrePackABLaunch(
    uint32_t blocks, void* stream, GM_ADDR aarray, GM_ADDR barray, GM_ADDR ws, GemmBatched22Tiling t);
void SgemmBatched22UnpackCLaunch(uint32_t blocks, void* stream, GM_ADDR carray, GM_ADDR ws, GemmBatched22Tiling t);
void HgemmBatched22UnpackCLaunch(uint32_t blocks, void* stream, GM_ADDR carray, GM_ADDR ws, GemmBatched22Tiling t);

void SgemmBatched22TinyAivLaunch(
    uint32_t blocks, void* stream, GM_ADDR aarray, GM_ADDR barray, GM_ADDR carray, GemmBatched22Tiling t);
void HgemmBatched22TinyAivLaunch(
    uint32_t blocks, void* stream, GM_ADDR aarray, GM_ADDR barray, GM_ADDR carray, GemmBatched22Tiling t);

void SgemmBatched22SplitKMergeLaunch(
    uint32_t blocks, void* stream, GM_ADDR carray, GM_ADDR partial, GemmBatched22Tiling t);
void HgemmBatched22SplitKMergeLaunch(
    uint32_t blocks, void* stream, GM_ADDR carray, GM_ADDR partial, GemmBatched22Tiling t);

// SgemmBatched Cube & MIX kernels
void SgemmBatched22SmallCubeLaunch(
    uint32_t blocks, void* stream, GM_ADDR aarray, GM_ADDR barray, GM_ADDR carray, GemmBatched22Tiling t);
void SgemmBatched22SmallCubeMixLaunch(
    uint32_t blocks, void* stream, GM_ADDR aarray, GM_ADDR barray, GM_ADDR carray, GM_ADDR ring, GemmBatched22Tiling t);
void SgemmBatched22SmallPackDirectLaunch(
    uint32_t blocks, void* stream, GM_ADDR aarray, GM_ADDR barray, GM_ADDR carray, GM_ADDR ws, GemmBatched22Tiling t);
void SgemmBatched22SmallPackMixLaunch(
    uint32_t blocks, void* stream, GM_ADDR aarray, GM_ADDR barray, GM_ADDR carray, GM_ADDR ws, GemmBatched22Tiling t);
void SgemmBatched22ShortKCubeLaunch(
    uint32_t blocks, void* stream, GM_ADDR aarray, GM_ADDR barray, GM_ADDR carray, GemmBatched22Tiling t);
void SgemmBatched22CubeLaunch(
    uint32_t blocks, void* stream, GM_ADDR aarray, GM_ADDR barray, GM_ADDR carray, GemmBatched22Tiling t);
void SgemmBatched22SplitKCubeLaunch(
    uint32_t blocks, void* stream, GM_ADDR aarray, GM_ADDR barray, GM_ADDR partial, GemmBatched22Tiling t);
void SgemmBatched22MixLaunch(
    uint32_t blocks, void* stream, GM_ADDR aarray, GM_ADDR barray, GM_ADDR carray, GM_ADDR ring, GemmBatched22Tiling t);
void SgemmBatched22ShortKUnpackMixLaunch(
    uint32_t blocks, void* stream, GM_ADDR aarray, GM_ADDR barray, GM_ADDR carray, GM_ADDR ring, GemmBatched22Tiling t);

// HgemmBatched Cube & MIX kernels
void HgemmBatched22SmallCubeLaunch(
    uint32_t blocks, void* stream, GM_ADDR aarray, GM_ADDR barray, GM_ADDR carray, GemmBatched22Tiling t);
void HgemmBatched22SmallCubeMixLaunch(
    uint32_t blocks, void* stream, GM_ADDR aarray, GM_ADDR barray, GM_ADDR carray, GM_ADDR ring, GemmBatched22Tiling t);
void HgemmBatched22SmallPackDirectLaunch(
    uint32_t blocks, void* stream, GM_ADDR aarray, GM_ADDR barray, GM_ADDR carray, GM_ADDR ws, GemmBatched22Tiling t);
void HgemmBatched22SmallPackMixLaunch(
    uint32_t blocks, void* stream, GM_ADDR aarray, GM_ADDR barray, GM_ADDR carray, GM_ADDR ws, GemmBatched22Tiling t);
void HgemmBatched22ShortKCubeLaunch(
    uint32_t blocks, void* stream, GM_ADDR aarray, GM_ADDR barray, GM_ADDR carray, GemmBatched22Tiling t);
void HgemmBatched22CubeLaunch(
    uint32_t blocks, void* stream, GM_ADDR aarray, GM_ADDR barray, GM_ADDR carray, GemmBatched22Tiling t);
void HgemmBatched22SplitKCubeLaunch(
    uint32_t blocks, void* stream, GM_ADDR aarray, GM_ADDR barray, GM_ADDR partial, GemmBatched22Tiling t);
void HgemmBatched22MixLaunch(
    uint32_t blocks, void* stream, GM_ADDR aarray, GM_ADDR barray, GM_ADDR carray, GM_ADDR ring, GemmBatched22Tiling t);
void HgemmBatched22ShortKUnpackMixLaunch(
    uint32_t blocks, void* stream, GM_ADDR aarray, GM_ADDR barray, GM_ADDR carray, GM_ADDR ring, GemmBatched22Tiling t);
void HgemmBatched22FastCubeLaunch(
    uint32_t blocks, void* stream, GM_ADDR aarray, GM_ADDR barray, GM_ADDR carray, GemmBatched22Tiling t);
void HgemmBatched22FastMixLaunch(
    uint32_t blocks, void* stream, GM_ADDR aarray, GM_ADDR barray, GM_ADDR carray, GM_ADDR ring, GemmBatched22Tiling t);
