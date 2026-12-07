/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <type_traits>
#include "gemm_test_acceptance.h"
#include "device.h"
#include "cblas_compat.h"
#include "../../../blas/common/helper/dtype_cast.h"

namespace {
using Half = aclblasHalf;
using Complex = aclblasComplex;

float Real(float x) { return x; }
float Real(Half x) { return blas_common::HalfToFloat(x); }
float Real(Complex x) { return x.real; }
template <class T>
float Imag(T)
{
    return 0;
}
float Imag(Complex x) { return x.imag; }

template <class T>
T FromParts(float re, float im);
template <>
float FromParts<float>(float re, float)
{
    return re;
}
template <>
Half FromParts<Half>(float re, float)
{
    return blas_common::FloatToHalf(re);
}
template <>
Complex FromParts<Complex>(float re, float im)
{
    return {re, im};
}

template <class T>
std::vector<T> MakeInput(size_t count, const BlasFillMode& fill, uint32_t seed)
{
    std::mt19937 rng(seed);
    std::normal_distribution<float> gaussian(0, 1);
    auto generator = createGenerator(fill, rng);
    auto next = [&](size_t i) {
        if (fill.method == BlasFillMode::M_GAUSS)
            return gaussian(rng);
        if (std::is_same<T, Half>::value && fill.pattern == BlasFillMode::P_EXTREME) {
            constexpr float extremes[] = {1, 0, -1, 65504, 0x1p-14f, -65504, 0x1p-24f};
            return extremes[i % 7];
        }
        return generator->at(i);
    };
    std::vector<T> v(count);
    for (size_t i = 0; i < count; ++i) {
        const float re = next(i);
        const float im = std::is_same<T, Complex>::value ? next(i + 1) : 0;
        v[i] = FromParts<T>(re, im);
    }
    return v;
}

// The reference accumulates in binary64, then rounds to the
// output type (via binary32 for half). Quantize inputs before widening them.
template <class T>
void Reference(const GemmParam& p, T alpha, const std::vector<T>& a, const std::vector<T>& b, T beta, std::vector<T>& c)
{
    auto widen = [](const std::vector<T>& in) {
        std::vector<double> out(in.size());
        std::transform(in.begin(), in.end(), out.begin(), [](T x) { return Real(x); });
        return out;
    };
    auto wa = widen(a);
    auto wb = widen(b);
    auto wc = widen(c);
    cblas_dgemm(
        CblasColMajor, ToCblasOp(p.transA), ToCblasOp(p.transB), p.m, p.n, p.k, Real(alpha), wa.data(), p.lda,
        wb.data(), p.ldb, Real(beta), wc.data(), p.ldc);
    for (size_t i = 0; i < c.size(); ++i)
        c[i] = FromParts<T>(static_cast<float>(wc[i]), 0);
}

void Reference(
    const GemmParam& p, Complex alpha, const std::vector<Complex>& a, const std::vector<Complex>& b, Complex beta,
    std::vector<Complex>& c)
{
    using Wide = std::complex<double>;
    auto widen = [](const std::vector<Complex>& in) {
        std::vector<Wide> out(in.size());
        std::transform(in.begin(), in.end(), out.begin(), [](Complex x) { return Wide(x.real, x.imag); });
        return out;
    };
    auto wa = widen(a);
    auto wb = widen(b);
    auto wc = widen(c);
    Wide al(alpha.real, alpha.imag);
    Wide be(beta.real, beta.imag);
    cblas_zgemm(
        CblasColMajor, ToCblasOp(p.transA), ToCblasOp(p.transB), p.m, p.n, p.k, &al, wa.data(), p.lda, wb.data(), p.ldb,
        &be, wc.data(), p.ldc);
    for (size_t i = 0; i < c.size(); ++i)
        c[i] = {static_cast<float>(wc[i].real()), static_cast<float>(wc[i].imag())};
}

struct Metrics {
    int64_t matched = 0;
    int64_t outliers = 0;
    double maxError = 0;

    void Add(float actual, float expected, bool half)
    {
        if (actual == expected || (std::isnan(actual) && std::isnan(expected))) {
            ++matched;
            return;
        }
        if (!std::isfinite(actual) || !std::isfinite(expected)) {
            ++outliers;
            maxError = INFINITY;
            return;
        }
        const double err = std::abs(static_cast<double>(actual) - expected);
        const double tolerance = half ? 0x1p-10 : 0x1p-13;
        matched += err <= tolerance * (1 + std::abs(static_cast<double>(expected)));
        const double ulp =
            std::ldexp(1.0, std::max(half ? -14 : -126, std::ilogb(std::abs(expected))) - (half ? 10 : 23));
        outliers += err > std::max(half ? 0.1 : 0.01, 32 * ulp);
        maxError = std::max(maxError, err);
    }
};

template <class T>
void Compare(const GemmParam& p, const std::vector<T>& actual, const std::vector<T>& expected)
{
    Metrics components[2];
    for (int j = 0; j < p.n; ++j) {
        size_t base = static_cast<size_t>(j) * p.ldc;
        for (int i = 0; i < p.m; ++i) {
            auto v = actual[base + i];
            auto ref = expected[base + i];
            components[0].Add(Real(v), Real(ref), std::is_same<T, Half>::value);
            if (p.isComplex())
                components[1].Add(Imag(v), Imag(ref), false);
        }
        ASSERT_EQ(0, std::memcmp(actual.data() + base + p.m, expected.data() + base + p.m, (p.ldc - p.m) * sizeof(T)))
            << "padding column " << j;
    }
    for (int i = 0; i < (p.isComplex() ? 2 : 1); ++i) {
        double ratio = components[i].matched / (static_cast<double>(p.m) * p.n);
        std::cout << "[ACCURACY] " << p.func << " " << p.caseName << " component=" << i << " matched_ratio=" << ratio
                  << " max_error=" << components[i].maxError << '\n';
        EXPECT_GE(ratio, 0.99);
        EXPECT_EQ(components[i].outliers, 0);
    }
}

struct TimingEvent {
    aclrtEvent event = nullptr;
    ~TimingEvent()
    {
        if (event)
            aclrtDestroyEvent(event);
    }
};

template <class Launch>
void Measure(const GemmParam& p, aclrtStream stream, Launch launch)
{
    for (int i = 0; i < 5; ++i)
        ASSERT_EQ(launch(), ACLBLAS_STATUS_SUCCESS);
    ASSERT_EQ(aclrtSynchronizeStream(stream), ACL_SUCCESS);
    TimingEvent start;
    TimingEvent stop;
    ASSERT_EQ(aclrtCreateEvent(&start.event), ACL_SUCCESS);
    ASSERT_EQ(aclrtCreateEvent(&stop.event), ACL_SUCCESS);
    ASSERT_EQ(aclrtRecordEvent(start.event, stream), ACL_SUCCESS);
    for (int i = 0; i < 10; ++i)
        ASSERT_EQ(launch(), ACLBLAS_STATUS_SUCCESS);
    ASSERT_EQ(aclrtRecordEvent(stop.event, stream), ACL_SUCCESS);
    ASSERT_EQ(aclrtSynchronizeStream(stream), ACL_SUCCESS);
    float ms = 0;
    ASSERT_EQ(aclrtEventElapsedTime(&ms, start.event, stop.event), ACL_SUCCESS);
    std::cout << "[PERF] case=" << p.caseName << " func=" << p.func << " avg_us=" << ms * 100 << '\n';
}

// GEMM_FREEZE_DIR must contain inputs/ and golden/ before writing tensor files.
template <class T>
void SaveTensor(const std::string& path, const std::vector<T>& data)
{
    std::ofstream out(path, std::ios::binary);
    out.exceptions(std::ios::failbit | std::ios::badbit);
    out.write(reinterpret_cast<const char*>(data.data()), data.size() * sizeof(T));
}

template <class T>
void LoadTensor(const std::string& path, std::vector<T>& data)
{
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    in.exceptions(std::ios::failbit | std::ios::badbit);
    if (in.tellg() != static_cast<std::streamoff>(data.size() * sizeof(T))) {
        throw std::runtime_error("Unexpected tensor size in " + path);
    }
    in.seekg(0);
    in.read(reinterpret_cast<char*>(data.data()), data.size() * sizeof(T));
}

template <class T>
struct HostMatrices {
    std::vector<T> a;
    std::vector<T> b;
    std::vector<T> c;
};

template <class T>
void ReplayOrFreeze(std::vector<T>& matrix, const std::string& filename)
{
    if (const char* dir = std::getenv("GEMM_REPLAY_DIR")) {
        LoadTensor(std::string(dir) + "/inputs/" + filename, matrix);
    }
    if (const char* dir = std::getenv("GEMM_FREEZE_DIR")) {
        SaveTensor(std::string(dir) + "/inputs/" + filename, matrix);
    }
}

bool HasMatrix(bool nullPointer, const BlasFillMode& fill)
{
    return !nullPointer && fill.method != BlasFillMode::M_NULLPTR;
}

template <class T>
HostMatrices<T> PrepareInputs(const GemmParam& p, T sentinel)
{
    const int aCols = p.transA == ACLBLAS_OP_N ? p.k : p.m;
    const int bCols = p.transB == ACLBLAS_OP_N ? p.n : p.k;
    const auto count = [](int ld, int cols) { return static_cast<size_t>(std::max(ld, 1)) * std::max(cols, 1); };
    HostMatrices<T> host{
        MakeInput<T>(count(p.lda, aCols), p.aFill, p.randomSeed),
        MakeInput<T>(count(p.ldb, bCols), p.bFill, p.randomSeed + 1),
        MakeInput<T>(count(p.ldc, p.n), p.cFill, p.randomSeed + 2)};
    if (p.m >= 0 && p.m < p.ldc) {
        for (int j = 0; j < p.n; ++j) {
            std::fill_n(host.c.begin() + static_cast<size_t>(j) * p.ldc + p.m, p.ldc - p.m, sentinel);
        }
    }
    const std::string stem = p.func + "_" + p.caseName;
    if (HasMatrix(p.aNull, p.aFill)) {
        ReplayOrFreeze(host.a, stem + "_A.bin");
    }
    if (HasMatrix(p.bNull, p.bFill)) {
        ReplayOrFreeze(host.b, stem + "_B.bin");
    }
    if (HasMatrix(p.cNull, p.cFill)) {
        ReplayOrFreeze(host.c, stem + "_C.bin");
    }
    return host;
}

template <class T>
T ScaleElement(T value, T beta)
{
    if (Real(beta) == 0 && Imag(beta) == 0) {
        return FromParts<T>(0, 0);
    }
    if (Imag(beta) == 0) {
        return FromParts<T>(Real(beta) * Real(value), Real(beta) * Imag(value));
    }
    return FromParts<T>(
        Real(beta) * Real(value) - Imag(beta) * Imag(value), Imag(beta) * Real(value) + Real(beta) * Imag(value));
}

template <class T>
void PrepareReference(const GemmParam& p, HostMatrices<T>& host, T alpha, T beta)
{
    const std::string file = "/golden/" + p.func + "_" + p.caseName + ".bin";
    if (const char* dir = std::getenv("GEMM_REPLAY_DIR")) {
        LoadTensor(std::string(dir) + file, host.c);
        return;
    }
    if (!p.k || (Real(alpha) == 0 && Imag(alpha) == 0)) {
        for (int j = 0; j < p.n; ++j) {
            for (int i = 0; i < p.m; ++i) {
                auto& value = host.c[static_cast<size_t>(j) * p.ldc + i];
                value = ScaleElement(value, beta);
            }
        }
    } else {
        Reference(p, alpha, host.a, host.b, beta, host.c);
    }
    if (const char* dir = std::getenv("GEMM_FREEZE_DIR")) {
        SaveTensor(std::string(dir) + file, host.c);
    }
}

constexpr size_t GUARD_ELEMENTS = 256;

template <class T>
void CheckResult(const GemmParam& p, HostMatrices<T>& host, DeviceBuffer& deviceC, T alpha, T beta)
{
    std::vector<T> actual(host.c.size());
    deviceC.copyToHost(actual.data(), deviceC.size());
    const size_t physicalC = host.c.size() - GUARD_ELEMENTS;
    ASSERT_EQ(0, std::memcmp(actual.data() + physicalC, host.c.data() + physicalC, GUARD_ELEMENTS * sizeof(T)))
        << "write beyond physical C";
    if (!p.m || !p.n) {
        ASSERT_EQ(0, std::memcmp(actual.data(), host.c.data(), physicalC * sizeof(T)));
        return;
    }
    actual.resize(physicalC);
    host.c.resize(physicalC);
    PrepareReference(p, host, alpha, beta);
    Compare(p, actual, host.c);
}

template <class T, class Function>
void RunAcceptance(const GemmParam& p, aclblasHandle_t handle, aclrtStream stream, Function gemm)
{
    const T alpha = FromParts<T>(p.alphaReal, p.alphaImag);
    const T beta = FromParts<T>(p.betaReal, p.betaImag);
    const T sentinel = FromParts<T>(-37.5f, 12.25f);
    auto host = PrepareInputs(p, sentinel);
    host.c.resize(host.c.size() + GUARD_ELEMENTS, sentinel);
    DeviceBuffer da(host.a.size() * sizeof(T));
    DeviceBuffer db(host.b.size() * sizeof(T));
    DeviceBuffer dc(host.c.size() * sizeof(T));
    da.copyFromHost(host.a.data(), da.size());
    db.copyFromHost(host.b.data(), db.size());
    dc.copyFromHost(host.c.data(), dc.size());
    const auto launch = [&]() {
        return gemm(
            p.description.find("handle_null") != std::string::npos ? nullptr : handle, p.transA, p.transB, p.m, p.n,
            p.k, p.alphaNull ? nullptr : &alpha, HasMatrix(p.aNull, p.aFill) ? static_cast<T*>(da.ptr()) : nullptr,
            p.lda, HasMatrix(p.bNull, p.bFill) ? static_cast<T*>(db.ptr()) : nullptr, p.ldb,
            p.betaNull ? nullptr : &beta, HasMatrix(p.cNull, p.cFill) ? static_cast<T*>(dc.ptr()) : nullptr, p.ldc);
    };
    if (p.caseName.compare(0, 6, "TC_PF_") == 0) {
        Measure(p, stream, launch);
        return;
    }
    ASSERT_EQ(launch(), p.expectResult);
    if (p.expectResult == ACLBLAS_STATUS_SUCCESS) {
        ASSERT_EQ(aclrtSynchronizeStream(stream), ACL_SUCCESS);
        CheckResult(p, host, dc, alpha, beta);
    }
}

} // namespace

namespace arch22_gemm {

TEST_P(Arch22Gemm, Acceptance)
{
    const auto& p = GetParam();
    if (const auto* api = std::get_if<decltype(&aclblasHgemm)>(&p.api))
        RunAcceptance<Half>(p, handle_, stream_, *api);
    else if (const auto* api = std::get_if<decltype(&aclblasCgemm)>(&p.api))
        RunAcceptance<Complex>(p, handle_, stream_, *api);
    else
        RunAcceptance<float>(p, handle_, stream_, std::get<decltype(&aclblasSgemm)>(p.api));
}

std::vector<GemmCase> Cases(const std::string& func, GemmApi api, const char* defaultCsv)
{
    const std::string path(__FILE__);
    const char* overridePath = std::getenv("GEMM_TEST_CSV");
    const auto cases = GetCasesFromCsv<GemmParam>(
        overridePath && *overridePath ? overridePath : path.substr(0, path.find_last_of("/\\") + 1) + defaultCsv);
    std::vector<GemmCase> selected;
    for (const auto& p : cases)
        if (p.func == func)
            selected.push_back({p, api});
    return selected;
}

} // namespace arch22_gemm
