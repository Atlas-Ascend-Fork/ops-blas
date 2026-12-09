/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* Independent Csyrkx acceptance tests; see repository LICENSE. */
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>
#include <unistd.h>

#include "csv_loader.h"

namespace csyrkx_test {
struct Param {
    std::string caseName = "supplemental", description;
    aclblasFillMode_t uplo = ACLBLAS_UPPER;
    aclblasOperation_t trans = ACLBLAS_OP_N;
    int n = 7, k = 5, lda = 11, ldb = 13, ldc = 12;
    aclblasComplex alpha{0.5f, -0.75f}, beta{0.25f, 0.5f};
    bool alphaNull = false, betaNull = false;
    bool aNull = false, bNull = false, cNull = false;
    std::string aFill = "RANDOM_NORM_5_5", bFill = "RANDOM_NORM_5_5", cFill = "RANDOM_NORM_5_5";
    aclblasStatus_t expectResult = ACLBLAS_STATUS_SUCCESS;
    uint32_t randomSeed = 20261028U;
    // CSV legacy MERE/MARE are metadata, never substitute for fixed tolerances.
    float mereThreshold = 0.0f, mareMultiplier = 0.0f;

    Param() = default;
    void SetUplo(const std::string& u)
    {
        if (u == "ACLBLAS_UPPER" || u == "UPPER" || u == "U")
            uplo = ACLBLAS_UPPER;
        else if (u == "ACLBLAS_LOWER" || u == "LOWER" || u == "L")
            uplo = ACLBLAS_LOWER;
        else if (u == "999")
            uplo = static_cast<aclblasFillMode_t>(999);
        else
            throw std::runtime_error("unsupported uplo token: " + u);
    }

    static std::string RequiredField(const csv_map& row, const char* key)
    {
        auto it = row.find(key);
        if (it == row.end() || it->second.empty()) {
            throw std::runtime_error(std::string("missing ") + key);
        }
        return it->second;
    }

    static std::string FirstOfFields(const csv_map& row, const char* k1, const char* k2)
    {
        auto it = row.find(k1);
        if (it != row.end() && !it->second.empty()) {
            return it->second;
        }
        it = row.find(k2);
        if (it != row.end() && !it->second.empty()) {
            return it->second;
        }
        throw std::runtime_error(std::string("missing ") + k1 + "/" + k2);
    }

    static bool FlagField(const csv_map& row, const char* key)
    {
        auto it = row.find(key);
        return it != row.end() && (it->second == "1" || it->second == "true" || it->second == "TRUE");
    }

    void SetTrans(const std::string& t)
    {
        if (t == "ACLBLAS_OP_N" || t == "N") {
            trans = ACLBLAS_OP_N;
        } else if (t == "ACLBLAS_OP_T" || t == "T") {
            trans = ACLBLAS_OP_T;
        } else if (t == "ACLBLAS_OP_C" || t == "C") {
            trans = ACLBLAS_OP_C;
        } else if (t == "999") {
            trans = static_cast<aclblasOperation_t>(999);
        } else {
            throw std::runtime_error("unsupported trans token: " + t);
        }
    }

    void SetExpectResult(const std::string& status)
    {
        if (status == "ACLBLAS_STATUS_SUCCESS") {
            expectResult = ACLBLAS_STATUS_SUCCESS;
        } else if (status == "ACLBLAS_STATUS_INVALID_VALUE") {
            expectResult = ACLBLAS_STATUS_INVALID_VALUE;
        } else if (status == "ACLBLAS_STATUS_INVALID_ENUM") {
            expectResult = ACLBLAS_STATUS_INVALID_ENUM;
        } else if (status == "ACLBLAS_STATUS_HANDLE_IS_NULLPTR") {
            expectResult = ACLBLAS_STATUS_HANDLE_IS_NULLPTR;
        } else {
            throw std::runtime_error("unsupported expected status: " + status);
        }
    }

    void ParseScalarsAndFlags(const csv_map& row)
    {
        const auto aReStr = FirstOfFields(row, "alpha_real", "alpha_re");
        const auto aImStr = FirstOfFields(row, "alpha_imag", "alpha_im");
        const auto bReStr = FirstOfFields(row, "beta_real", "beta_re");
        const auto bImStr = FirstOfFields(row, "beta_imag", "beta_im");
        alphaNull = FlagField(row, "nullAlpha") || aReStr == "null" || aImStr == "null";
        betaNull = FlagField(row, "nullBeta") || bReStr == "null" || bImStr == "null";
        aNull = FlagField(row, "nullA");
        bNull = FlagField(row, "nullB");
        cNull = FlagField(row, "nullC");
        if (!alphaNull) {
            alpha = {std::stof(aReStr), std::stof(aImStr)};
        }
        if (!betaNull) {
            beta = {std::stof(bReStr), std::stof(bImStr)};
        }
    }

    explicit Param(const csv_map& row)
    {
        caseName = RequiredField(row, "case_name");
        description = ReadMap(row, "description", caseName);
        SetUplo(RequiredField(row, "uplo"));
        SetTrans(RequiredField(row, "trans"));
        n = ParseIntColumn(row, "n");
        k = ParseIntColumn(row, "k");
        lda = ParseIntColumn(row, "lda");
        ldb = ParseIntColumn(row, "ldb");
        ldc = ParseIntColumn(row, "ldc");
        ParseScalarsAndFlags(row);
        aFill = RequiredField(row, "a_fill");
        bFill = RequiredField(row, "b_fill");
        cFill = RequiredField(row, "c_fill");
        SetExpectResult(RequiredField(row, "expect_result"));
        randomSeed = static_cast<uint32_t>(std::stoul(RequiredField(row, "random_seed")));
        mereThreshold = row.count("mere_threshold") ? ParseFloatColumn(row, "mere_threshold") : 0.0f;
        mareMultiplier = row.count("mare_multiplier") ? ParseFloatColumn(row, "mare_multiplier") : 0.0f;
    }
    bool IsPerformance() const { return caseName.rfind("TC_PF", 0) == 0; }
    bool Selected(int row, int col) const { return uplo == ACLBLAS_UPPER ? row <= col : row >= col; }
};

static_assert(sizeof(aclblasComplex) == 2 * sizeof(float), "CBLAS complex64 ABI required");
inline float Component(const aclblasComplex& z, unsigned component)
{
    float result;
    const auto* bytes = reinterpret_cast<const unsigned char*>(&z) + component * sizeof(float);
    std::copy_n(bytes, sizeof(float), reinterpret_cast<unsigned char*>(&result));
    return result;
}
inline bool Zero(const aclblasComplex& z) { return Component(z, 0) == 0.0f && Component(z, 1) == 0.0f; }
inline bool One(const aclblasComplex& z) { return Component(z, 0) == 1.0f && Component(z, 1) == 0.0f; }

inline std::string CsvPath(const char* source)
{
    if (const char* path = std::getenv("CSYRKX_TEST_CSV"))
        return path;
    char executable[4096];
    const auto len = readlink("/proc/self/exe", executable, sizeof(executable) - 1);
    if (len > 0) {
        executable[len] = '\0';
        std::string path(executable);
        path = path.substr(0, path.find_last_of('/') + 1) + "csyrkx_test.csv";
        if (std::ifstream(path).good())
            return path;
    }
    return ReplaceFileExtension2Csv(source);
}

inline std::vector<Param> LoadCases(const char* source)
{
    auto result = GetCasesFromCsv<Param>(CsvPath(source));
    std::set<std::string> names;
    size_t performance = 0;
    for (const auto& p : result) {
        if (!names.insert(p.caseName).second)
            throw std::runtime_error("duplicate case: " + p.caseName);
        performance += p.IsPerformance() ? 1U : 0U;
    }
    // Fail closed: never silently drop malformed rows or accept a filtered CSV.
    if (result.size() < 1200U || performance != 200U) {
        throw std::runtime_error("Expected >= 1000 correctness + 200 performance CSV rows");
    }
    return result;
}
} // namespace csyrkx_test
