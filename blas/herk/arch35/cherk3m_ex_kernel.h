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

struct Cherk3mShape {
    uint32_t n, k, lda, ldc, rows, productLd, parts;
    bool conjugate, upper, int8;
    float alpha, beta;
    uint64_t inputPlane, productPlane; // strides in float elements
    bool netlibOrder;
};
void Cherk3mPack(const void* a, void* work, Cherk3mShape t, uint32_t blocks, void* stream);
void Cherk3mUpdate(const void* a, void* c, const void* products, Cherk3mShape t, uint32_t blocks, void* stream);
void Cherk3mSmallUnit(const void* a, void* c, Cherk3mShape t, uint32_t blocks, void* stream);
void Cherk3mPackContiguous(const void* a, void* w, Cherk3mShape t, uint32_t blocks, void* stream);
void Cherk3mStoreSingle(const void* a, void* c, const void* p, Cherk3mShape t, uint32_t blocks, void* stream);
void CherkExUnitStore(const void* a, void* c, const void* p, Cherk3mShape t, uint32_t blocks, void* stream);
void CherkExOrdered(const void* a, void* c, Cherk3mShape shape, uint32_t blocks, void* stream);
void CherkExSmallUnit(const void* a, void* c, Cherk3mShape shape, uint32_t cores, void* stream);
void CherkExDirectGram(const void* a, void* c, Cherk3mShape t, uint32_t blocks, void* stream);
