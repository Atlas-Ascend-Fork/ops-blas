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
#include <filesystem>
#include <fstream>
#include <cstddef>
#include <cmath>
#include <cstring>
#include <random>
#include <cblas.h>
#include "blas_test.h"
#include "csv_loader.h"
#include "device.h"
#include "fill.h"

namespace herk_ex_test {
struct Case : BlasTestParamBase {
    int n;
    int k;
    int lda;
    int ldc;
    aclblasFillMode_t uplo;
    aclblasOperation_t trans;
    std::string af;
    std::string cf;
    std::string alphaText;
    std::string betaText;
    aclDataType at;
    aclDataType ct;
    static aclDataType Type(const std::string& token)
    {
        if (token == "ACL_INT8") {
            return ACL_INT8;
        }
        if (token == "ACL_COMPLEX64") {
            return ACL_COMPLEX64;
        }
        if (token == "ACL_FLOAT") {
            return ACL_FLOAT;
        }
        throw std::invalid_argument(token);
    }
    explicit Case(const csv_map& r)
        : BlasTestParamBase(r),
          n(std::stoi(r.at("n"))),
          k(std::stoi(r.at("k"))),
          lda(std::stoi(r.at("lda"))),
          ldc(std::stoi(r.at("ldc"))),
          uplo(parseFillMode(r.at("uplo"))),
          trans(parseOpTrans(r.at("trans"))),
          af(r.at("a_fill")),
          cf(r.at("c_fill")),
          alphaText(r.at("alpha")),
          betaText(r.at("beta")),
          at(Type(r.at("Atype"))),
          ct(Type(r.at("Ctype")))
    {}
};

inline std::vector<aclblasComplex> MakeFloat(int ld, int cols, const std::string& token, uint32_t seed)
{
    if (token != "RANDOM_GAUSS_0_1" && token != "RANDOM_DIAG_IMAG") {
        return makeBlasComplexMatrix(ld, cols, ld, BlasFillMode(token), seed);
    }
    std::vector<aclblasComplex> values(size_t(ld) * cols);
    std::mt19937 engine(seed);
    std::normal_distribution<float> gaussian(0, 1);
    for (auto& z : values) {
        z = {gaussian(engine), gaussian(engine)};
    }
    return values;
}

struct Accuracy {
    uint64_t count = 0;
    uint64_t matched = 0;
    uint64_t outsideCap = 0;
    double maxError = 0;
    void Add(float actual, float expected)
    {
        ++count;
        if (actual == expected || (std::isnan(actual) && std::isnan(expected))) {
            ++matched;
            return;
        }
        if (!std::isfinite(actual) || !std::isfinite(expected)) {
            ++outsideCap;
            return;
        }
        double err = std::abs(double(actual) - expected);
        maxError = std::max(maxError, err);
        if (err <= (1.0 + std::abs(double(expected))) / 8192.0) {
            ++matched;
        }
        double ulp = std::ldexp(
            1.0, std::max(-126, std::ilogb(std::max(std::abs(expected), std::numeric_limits<float>::min()))) - 23);
        if (err > std::max(0.01, 32 * ulp)) {
            ++outsideCap;
        }
    }
};
// Optional export freezes exactly the byte layouts submitted by this fixture.
inline void Freeze(
    const char* freezeEnv, const char* group, const std::string& name, const char* tensor, const void* data,
    size_t bytes)
{
    const char* root = std::getenv(freezeEnv);
    if (!root || !bytes) {
        return;
    }
    std::filesystem::path path(root);
    path.append(group).append(name);
    std::filesystem::create_directories(path);
    path.append(tensor);
    std::ofstream file(path.string() + ".tmp", std::ios::binary);
    file.exceptions(std::ios::failbit | std::ios::badbit);
    file.write(static_cast<const char*>(data), bytes);
    file.close();
    std::filesystem::rename(path.string() + ".tmp", path);
}

struct Events {
    aclrtEvent start = nullptr;
    aclrtEvent end = nullptr;
    ~Events()
    {
        if (end) {
            aclrtDestroyEvent(end);
        }
        if (start) {
            aclrtDestroyEvent(start);
        }
    }
};

inline void LoadInt8(
    const Case& p, size_t ac, DeviceBuffer& da, std::vector<aclblasComplex>& a, bool perf, const char* freezeEnv)
{
    static_assert(sizeof(aclblasComplex8I) == 2 && offsetof(aclblasComplex8I, imag) == 1);
    std::vector<aclblasComplex8I> packed(ac);
    const bool isConst = p.af == "VALUE_NORM_0" || p.af.rfind("VALUE_NORM_", 0) == 0;
    const int8_t constVal =
        isConst ? static_cast<int8_t>(std::clamp(BlasFillMode(p.af).val1, -128.0f, 127.0f)) : 0;
    const bool isExtreme = p.af == "VALUE_INT8_EXTREME";
    std::mt19937 engine(p.randomSeed);
    std::uniform_int_distribution<int> integer(-128, 127);
    if (!perf) {
        a.resize(ac);
    }
    for (size_t i = 0; i < ac; ++i) {
        auto sample = [&]() -> int8_t {
            if (isConst) {
                return constVal;
            }
            return static_cast<int8_t>(isExtreme ? (engine() % 2 ? -128 : 127) : integer(engine));
        };
        packed[i].real = sample();
        packed[i].imag = sample();
        if (!perf) {
            a[i] = {float(packed[i].real), float(packed[i].imag)};
        }
    }
    Freeze(freezeEnv, "inputs", p.caseName, "A.bin", packed.data(), packed.size() * sizeof(aclblasComplex8I));
    da.copyFromHost(packed.data(), packed.size() * sizeof(aclblasComplex8I));
}

inline void LoadInputs(
    const Case& p, bool perf, size_t ac, size_t cc, DeviceBuffer& da, DeviceBuffer& dc, std::vector<aclblasComplex>& a,
    std::vector<aclblasComplex>& c, const char* freezeEnv)
{
    const bool valid = p.expectResult == ACLBLAS_STATUS_SUCCESS;
    const int cols = p.trans == ACLBLAS_OP_N ? p.k : p.n;
    const size_t cb = cc * sizeof(aclblasComplex);
    if (valid && ac && p.af != "NULLPTR") {
        if (p.at == ACL_INT8) {
            LoadInt8(p, ac, da, a, perf, freezeEnv);
        } else {
            a = MakeFloat(p.lda, cols, p.af, p.randomSeed);
            Freeze(freezeEnv, "inputs", p.caseName, "A.bin", a.data(), ac * sizeof(aclblasComplex));
            da.copyFromHost(a.data(), ac * sizeof(aclblasComplex));
        }
    }
    if (valid && cc) {
        c = MakeFloat(p.ldc, p.n, p.cf, p.randomSeed + 1);
        for (int i = 0; i < p.n; ++i) {
            c[size_t(i) * p.ldc + i].imag = p.cf == "RANDOM_DIAG_IMAG" ? 3.0f : 0.0f;
        }
        Freeze(freezeEnv, "inputs", p.caseName, "C.bin", c.data(), cb);
        dc.copyFromHost(c.data(), cb);
    }
}

template <class Invoke>
void MeasurePerformance(const std::string& name, aclrtStream stream, Invoke invoke)
{
    for (int i = 0; i < 5; ++i) {
        ASSERT_EQ(invoke(), ACLBLAS_STATUS_SUCCESS);
    }
    ASSERT_EQ(aclrtSynchronizeStream(stream), ACL_SUCCESS);
    Events events;
    ASSERT_EQ(aclrtCreateEvent(&events.start), ACL_SUCCESS);
    ASSERT_EQ(aclrtCreateEvent(&events.end), ACL_SUCCESS);
    ASSERT_EQ(aclrtRecordEvent(events.start, stream), ACL_SUCCESS);
    for (int i = 0; i < 10; ++i) {
        ASSERT_EQ(invoke(), ACLBLAS_STATUS_SUCCESS);
    }
    ASSERT_EQ(aclrtRecordEvent(events.end, stream), ACL_SUCCESS);
    ASSERT_EQ(aclrtSynchronizeStream(stream), ACL_SUCCESS);
    float ms = 0;
    ASSERT_EQ(aclrtEventElapsedTime(&ms, events.start, events.end), ACL_SUCCESS);
    std::cout << "[PERF] case=" << name << " avg_us=" << ms * 1000 / 10 << std::endl;
}

inline void CheckOutput(
    const Case& p, const std::vector<aclblasComplex>& actual, const std::vector<aclblasComplex>& c)
{
    Accuracy real;
    Accuracy imag;
    for (int j = 0; j < p.n; ++j) {
        for (int i = 0; i < p.ldc; ++i) {
            size_t q = size_t(j) * p.ldc + i;
            if (i >= p.n || (p.uplo == ACLBLAS_UPPER ? i > j : i < j)) {
                ASSERT_EQ(std::memcmp(&actual[q], &c[q], sizeof(actual[q])), 0) << i << "," << j;
            } else {
                const auto before = real.outsideCap + imag.outsideCap;
                real.Add(actual[q].real, c[q].real);
                imag.Add(actual[q].imag, c[q].imag);
                if (before < 3 && real.outsideCap + imag.outsideCap > before) {
                    std::cout << "[ACC] (" << i << "," << j << ") actual=(" << actual[q].real << "," << actual[q].imag
                              << ") reference=(" << c[q].real << "," << c[q].imag << ")" << std::endl;
                }
                if (i == j) {
                    ASSERT_EQ(actual[q].imag, c[q].imag);
                }
            }
        }
    }
    for (const Accuracy* s : {&real, &imag}) {
        ASSERT_GT(s->count, 0u);
        double ratio = s->count > 0 ? double(s->matched) / s->count : 0.0;
        std::cout << "[ACC] " << p.caseName << (s == &real ? " real" : " imag") << " matched_ratio=" << ratio
                  << " max_abs_error=" << s->maxError << " outside_cap=" << s->outsideCap << std::endl;
        EXPECT_GE(ratio, 0.99);
        EXPECT_EQ(s->outsideCap, 0u);
    }
}

template <class Operator>
void ExpectNullHandle(Operator op)
{
    const auto status = op(
        nullptr, ACLBLAS_UPPER, ACLBLAS_OP_N, 0, 0, nullptr, nullptr, ACL_COMPLEX64, 1, nullptr, nullptr,
        ACL_COMPLEX64, 1);
    EXPECT_EQ(status, ACLBLAS_STATUS_HANDLE_IS_NULLPTR);
}

template <class Operator>
void VerifyDeviceScalarsAndUnusedPointers(aclblasHandle_t handle, aclrtStream stream, Operator op)
{
    float zero = 0;
    float two = 2;
    DeviceBuffer da(sizeof(float));
    DeviceBuffer db(sizeof(float));
    DeviceBuffer dc(sizeof(aclblasComplex));
    da.copyFromHost(&zero, sizeof(zero));
    db.copyFromHost(&two, sizeof(two));
    for (bool deviceScalars : {false, true}) {
        aclblasComplex c{3, -8};
        dc.copyFromHost(&c, sizeof(c));
        const float* alpha = deviceScalars ? da.floatPtr() : &zero;
        const float* beta = deviceScalars ? db.floatPtr() : &two;
        auto* dst = static_cast<aclblasComplex*>(dc.ptr());
        const auto status = op(
            handle, ACLBLAS_UPPER, ACLBLAS_OP_N, 1, 4, alpha, nullptr, ACL_INT8, 1, beta, dst, ACL_COMPLEX64, 1);
        ASSERT_EQ(status, ACLBLAS_STATUS_SUCCESS);
        ASSERT_EQ(aclrtSynchronizeStream(stream), ACL_SUCCESS);
        dc.copyToHost(&c, sizeof(c));
        EXPECT_EQ(c.real, 6);
        EXPECT_EQ(c.imag, 0);
    }
    const auto noopStatus = op(
        handle, ACLBLAS_UPPER, ACLBLAS_OP_N, 0, 2, &zero, nullptr, ACL_COMPLEX64, 1, &two, nullptr, ACL_COMPLEX64, 1);
    EXPECT_EQ(noopStatus, ACLBLAS_STATUS_SUCCESS);
}

template <class Operator, class Reference>
void RunCsv(
    const Case& p, aclblasHandle_t handle, aclrtStream stream, Operator op, Reference reference, const char* freezeEnv)
{
    const bool valid = p.expectResult == ACLBLAS_STATUS_SUCCESS;
    const int cols = p.trans == ACLBLAS_OP_N ? p.k : p.n;
    const size_t ac = valid ? size_t(p.lda) * cols : 1;
    const size_t cc = valid ? size_t(p.ldc) * p.n : 1;
    const size_t ab = ac * (p.at == ACL_INT8 ? 2 : sizeof(aclblasComplex));
    const size_t cb = cc * sizeof(aclblasComplex);
    DeviceBuffer da(std::max<size_t>(ab, 32));
    DeviceBuffer dc(std::max<size_t>(cb, 1));
    std::vector<aclblasComplex> a;
    std::vector<aclblasComplex> c;
    float alpha = p.alphaText == "null" ? 0 : std::stof(p.alphaText);
    float beta = p.betaText == "null" ? 0 : std::stof(p.betaText);
    bool perf = p.caseName.find("TC_PF_") == 0;
    LoadInputs(p, perf, ac, cc, da, dc, a, c, freezeEnv);
    const float* ap = p.alphaText == "null" ? nullptr : &alpha;
    const float* bp = p.betaText == "null" ? nullptr : &beta;
    auto invoke = [&] {
        return op(
            handle, p.uplo, p.trans, p.n, p.k, ap, p.af == "NULLPTR" ? nullptr : da.ptr(), p.at, p.lda, bp,
            p.cf == "NULLPTR" ? nullptr : static_cast<aclblasComplex*>(dc.ptr()), p.ct, p.ldc);
    };
    if (perf) {
        MeasurePerformance(p.caseName, stream, invoke);
        return;
    }
    ASSERT_EQ(invoke(), p.expectResult);
    if (valid) {
        ASSERT_EQ(aclrtSynchronizeStream(stream), ACL_SUCCESS);
    }
    if (!valid || !cc) {
        return;
    }
    std::vector<aclblasComplex> actual(cc);
    dc.copyToHost(actual.data(), cb);
    reference(p, alpha, beta, a, c);
    Freeze(freezeEnv, "golden", p.caseName, "C.bin", c.data(), cb);
    CheckOutput(p, actual, c);
}
} // namespace herk_ex_test
