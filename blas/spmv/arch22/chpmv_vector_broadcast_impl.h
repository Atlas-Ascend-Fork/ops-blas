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
// Included after ChpmvVector so its template definition is available.
template <bool Window, bool Small, bool Shifted, bool UnitX, bool Paired, bool Prepared, bool WideX>
__aicore__ inline void ChpmvVector<Window, Small, Shifted, UnitX, Paired, Prepared, WideX>::PrepareBroadcast(
    uint32_t base, uint32_t count, bool mirror)
{
    auto xr = broadcast;
    auto xi = broadcast[CHPMV_COLS * ROW_REPEATS * 8];
    const uint32_t padded = (count + 7) / 8 * 8;
    uint64_t selected = 0;
    const auto gatherRepeats = static_cast<uint16_t>((count + 31) / 32);
    if constexpr (!Window && Shifted) {
        // Shifted output blocks may begin at unaligned x offsets. Gather
        // from the aligned cache base rather than an unaligned UB view.
        auto xIndex = scratch.Get<uint32_t>()[X_INDEX * ROWS];
        AscendC::Gather(p0, xCache, xIndex, base * 8, padded);
        AscendC::Gather(p1, xCache, xIndex, base * 8 + sizeof(float), padded);
    } else {
        AscendC::GatherMask(p0, xCache[Window ? 0 : 2 * base], 1, false, 0, {1, gatherRepeats, 8, 0}, selected);
        AscendC::GatherMask(p1, xCache[Window ? 0 : 2 * base], 2, false, 0, {1, gatherRepeats, 8, 0}, selected);
    }
    AscendC::PipeBarrier<PIPE_V>();
    if (!mirror) {
        AscendC::Muls(p2, p0, t.alphaReal, padded);
        AscendC::Muls(p3, p1, t.alphaImag, padded);
        AscendC::Muls(vr, p0, t.alphaImag, padded);
        AscendC::Muls(vi, p1, t.alphaReal, padded);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Sub(p0, p2, p3, padded);
        AscendC::Add(p1, vr, vi, padded);
        AscendC::PipeBarrier<PIPE_V>();
    }
    for (uint32_t part = 0; part < ROW_REPEATS; ++part) {
        AscendC::Brcb(xr[part * 8], p0, padded / 8, {ROW_REPEATS, 8 * ROW_REPEATS});
        AscendC::Brcb(xi[part * 8], p1, padded / 8, {ROW_REPEATS, 8 * ROW_REPEATS});
    }
    AscendC::PipeBarrier<PIPE_V>();
}
