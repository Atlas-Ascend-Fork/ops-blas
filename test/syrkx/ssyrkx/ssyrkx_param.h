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
#include <algorithm>
#include "cann_ops_blas.h"
#include "csv_loader.h"

struct SsyrkxParam : public BlasTestParamBase {
    aclblasFillMode_t uplo = ACLBLAS_UPPER;
    aclblasOperation_t trans = ACLBLAS_OP_N;
    int n = 0;
    int k = 0;
    float alpha = 1.0f;
    BlasFillMode a = BlasFillMode("RANDOM_NORM_P1_P1");
    int lda = 0;
    BlasFillMode b = BlasFillMode("RANDOM_NORM_P1_P1");
    int ldb = 0;
    float beta = 0.0f;
    BlasFillMode c = BlasFillMode("RANDOM_NORM_P1_P1");
    int ldc = 0;
    bool nullAlpha = false;
    bool nullA = false;
    bool nullB = false;
    bool nullBeta = false;
    bool nullC = false;

    static std::string NormalizeFillToken(const std::string& raw)
    {
        const std::string prefix = "RANDOM_GAUSS_";
        if (raw.rfind(prefix, 0) == 0) {
            return "GAUSS_NORM_" + raw.substr(prefix.size());
        }
        return raw;
    }

    static void ParseScalarField(
        const csv_map& m, const char* key, const char* nullKey, const char* defVal,
        float defNum, bool& isNull, float& outVal)
    {
        const std::string raw = ReadMap(m, key, defVal);
        const bool strNull = (raw == "null" || raw == "nullptr");
        isNull = strNull || (ReadMap(m, nullKey, "0") == "1");
        outVal = strNull ? defNum : parseFloat(raw, defNum);
    }

    static int ParseLeadingDim(const csv_map& m, const char* key, bool hasFillCols, int autoLd)
    {
        const std::string raw = ReadMap(m, key, "");
        const int val = raw.empty() ? 0 : parseInt(raw, 0);
        if (!hasFillCols) {
            return (val == 0) ? autoLd : val;
        }
        return raw.empty() ? autoLd : val;
    }

    explicit SsyrkxParam(const csv_map& m) : BlasTestParamBase(m)
    {
        uplo = parseFillMode(ReadMap(m, "uplo", "UPPER"));
        trans = parseOpTrans(ReadMap(m, "trans", "N"));
        n = parseInt(ReadMap(m, "n", "0"));
        k = parseInt(ReadMap(m, "k", "0"));

        ParseScalarField(m, "alpha", "nullAlpha", "1.0", 0.0f, nullAlpha, alpha);
        ParseScalarField(m, "beta", "nullBeta", "0.0", 0.0f, nullBeta, beta);

        const bool hasFillCols = (m.find("a_fill") != m.end());
        a = BlasFillMode(NormalizeFillToken(ReadMap(m, hasFillCols ? "a_fill" : "a", "RANDOM_NORM_P1_P1")));
        b = BlasFillMode(NormalizeFillToken(ReadMap(m, hasFillCols ? "b_fill" : "b", "RANDOM_NORM_P1_P1")));
        c = BlasFillMode(NormalizeFillToken(ReadMap(m, hasFillCols ? "c_fill" : "c", "RANDOM_NORM_P1_P1")));

        const int autoAbLd = (trans == ACLBLAS_OP_N) ? std::max(1, n) : std::max(1, k);
        const int autoCLd = std::max(1, n);
        lda = ParseLeadingDim(m, "lda", hasFillCols, autoAbLd);
        ldb = ParseLeadingDim(m, "ldb", hasFillCols, autoAbLd);
        ldc = ParseLeadingDim(m, "ldc", hasFillCols, autoCLd);

        nullA = (ReadMap(m, "nullA", "0") == "1");
        nullB = (ReadMap(m, "nullB", "0") == "1");
        nullC = (ReadMap(m, "nullC", "0") == "1");
    }
};
