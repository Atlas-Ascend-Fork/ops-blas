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

#include <string>
#include <variant>
#include <vector>

#include "blas_test.h"
#include "../gemm_param.h"

namespace arch22_gemm {
using GemmApi = std::variant<decltype(&aclblasSgemm), decltype(&aclblasCgemm), decltype(&aclblasHgemm)>;
struct GemmCase : GemmParam {
    GemmApi api;
};
using Arch22Gemm = BlasTest<GemmCase>;

std::vector<GemmCase> Cases(const std::string& func, GemmApi api, const char* defaultCsv = "gemm_test_acceptance.csv");
} // namespace arch22_gemm
