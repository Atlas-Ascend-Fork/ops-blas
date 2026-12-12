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
#include "csv_loader.h"

struct CtpttrParam : BlasTestParamBase {
    aclblasFillMode_t uplo;
    int n, lda;
    std::string inputFill, outputFill;
    bool nullAP, nullA;
    explicit CtpttrParam(const csv_map& row)
        : BlasTestParamBase(row),
          uplo(parseFillMode(row.at("uplo"))),
          n(std::stoi(row.at("n"))),
          lda(std::stoi(row.at("lda"))),
          inputFill(row.at("ap_fill")),
          outputFill(row.at("a_fill")),
          nullAP(row.at("nullAP") == "1"),
          nullA(row.at("nullA") == "1")
    {}
};
