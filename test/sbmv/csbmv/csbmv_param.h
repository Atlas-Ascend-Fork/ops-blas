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

#include <algorithm>
#include <string>

#include "cann_ops_blas.h"
#include "csv_loader.h"

struct CsbmvParam : public BlasTestParamBase {
    aclblasFillMode_t uplo = ACLBLAS_UPPER;
    int n = 0;
    int k = 0;
    int lda = 1;
    BlasFillMode alphaFill = parseFill("VALUE_NORM_1_0");
    bool nullAlpha = false;
    BlasFillMode aFill = parseFill("RANDOM_NORM_1");
    int incx = 1;
    BlasFillMode xFill = parseFill("RANDOM_NORM_1");
    BlasFillMode betaFill = parseFill("VALUE_NORM_0_0");
    bool nullBeta = false;
    BlasFillMode yFill = parseFill("RANDOM_NORM_1");
    int incy = 1;
    CsbmvParam(const csv_map& map) : BlasTestParamBase(map)
    {
        uplo = parseFillMode(ReadMap(map, "uplo", "UPPER"));
        n = parseInt(ReadMap(map, "n", "0"));
        k = parseInt(ReadMap(map, "k", "0"));
        // lda default = max(1, k+1)，after k
        lda = parseInt(ReadMap(map, "lda", std::to_string(std::max(1, k + 1))));
        // alpha：support NULL
        std::string alphaStr = ReadMap(map, "alpha_fill", "VALUE_NORM_1_0");
        nullAlpha = (alphaStr == "NULL" || alphaStr == "nullptr");
        alphaFill = nullAlpha ? parseFill("VALUE_NORM_0_0") // NULL 时传 0 占位
                                :
                                parseFill(alphaStr);
        aFill = parseFill(ReadMap(map, "a", "RANDOM_NORM_1"));
        incx = parseInt(ReadMap(map, "incx", "1"));
        xFill = parseFill(ReadMap(map, "x", "RANDOM_NORM_1"));
        // beta：support NULL
        std::string betaStr = ReadMap(map, "beta_fill", "VALUE_NORM_0_0");
        nullBeta = (betaStr == "NULL" || betaStr == "nullptr");
        betaFill = nullBeta ? parseFill("VALUE_NORM_0_0") : parseFill(betaStr);
        yFill = parseFill(ReadMap(map, "y", "RANDOM_NORM_1"));
        incy = parseInt(ReadMap(map, "incy", "1"));
    }
};
