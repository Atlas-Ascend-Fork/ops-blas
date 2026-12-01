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

// Included after ChpmvVector; keep row scheduling next to the execution loop.
template <bool Window, bool Small, bool Shifted, bool UnitX, bool Paired, bool Prepared, bool WideX>
__aicore__ inline void ChpmvVector<Window, Small, Shifted, UnitX, Paired, Prepared, WideX>::Run(
    GM_ADDR ap, GM_ADDR x, GM_ADDR y)
{
    AscendC::TPipe pipe;
    Init(ap, x, y, &pipe);
    if (t.alphaReal != 0 || t.alphaImag != 0)
        LoadX();
    const uint32_t block = AscendC::GetBlockIdx();
    if constexpr (Window && Paired) {
        const uint32_t tileCount = (t.n + t.rowBias + t.vectorRows - 1) / t.vectorRows;
        for (uint32_t wave = 0; wave * t.numBlocks < tileCount; ++wave) {
            const uint32_t owner = wave % 2 ? t.numBlocks - 1 - block : block;
            const uint32_t tile = wave * t.numBlocks + owner;
            if (tile >= tileCount)
                continue;
            start = tile == 0 ? 0 : tile * t.vectorRows - t.rowBias;
            const uint32_t end = chpmv::Min(t.n, (tile + 1) * t.vectorRows - t.rowBias);
            rows = end - start;
            ProcessRows();
        }
    } else {
        const uint32_t begin = Shifted ? chpmv::BlockBegin(t, block) : block * t.blockRows;
        const uint32_t end = Shifted ? chpmv::BlockEnd(t, block) : begin + chpmv::Min(t.blockRows, t.n - begin);
        for (start = begin; start < end; start += t.vectorRows) {
            rows = chpmv::Min(t.vectorRows, end - start);
            ProcessRows();
        }
    }
    pipe_ = nullptr;
}
