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
 * \file ctrttp_param.h
 * \brief CSV case model for aclblasCtrttp arch22 tests.
 *
 * The task package CSV has ten columns:
 *   case_name,description,uplo,n,a_fill,lda,expect_result,nullA,nullAP,random_seed
 * The shared test/trttp/ctrttp/ctrttp_param.h is bound to the eleven-column arch35
 * contract (a / ap / mere_threshold / mare_multiplier), so the arch22 tests carry
 * their own parser. Every projected column is required: a missing or empty column
 * aborts the case instead of silently falling back to a default, so a broken CSV
 * cannot shrink coverage unnoticed.
 * a_fill is validated against the strict arch22 token dialect at construction
 * time: an unknown or malformed token fails visibly instead of degrading to
 * INDEX or uniform random data.
 */

#pragma once

#include <algorithm>
#include <stdexcept>
#include <string>

#include "acl/acl.h"
#include "cann_ops_blas.h"
#include "csv_loader.h"
#include "ctrttp_fill_token.h"

struct CtrttpParam : public BlasTestParamBase {
    aclblasFillMode_t uplo = ACLBLAS_LOWER;
    int n = 0;
    // Raw task-package fill token (RANDOM_NORM_5, RANDOM_GAUSS_0_1, ...). The token
    // dialect is owned by the case pack, so it is interpreted by the arch22 test
    // generator instead of the repo-wide fill.h grammar (which has no GAUSS form).
    std::string aFill = "RANDOM_NORM_5";
    int lda = 1;
    bool nullA = false;
    bool nullAP = false;

    CtrttpParam(const csv_map& map) : BlasTestParamBase(map)
    {
        auto require = [&](const char* key) -> std::string {
            auto value = ReadMap(map, key);
            if (value.empty()) {
                throw std::runtime_error(std::string("missing or empty CSV column: ") + key);
            }
            return value;
        };

        uplo = parseFillMode(require("uplo"));
        n = parseInt(require("n"));
        aFill = require("a_fill");
        ctrttp_test::ValidateComplexFillToken(aFill);
        lda = parseInt(require("lda"));
        nullA = parseInt(require("nullA")) != 0;
        nullAP = parseInt(require("nullAP")) != 0;
    }
};
