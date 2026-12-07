/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cstdlib>
#include <cstring>
#include <iostream>
#include <random>
#include <vector>

#include "blas_test.h"
#include "cgemm3m_golden.h"
#include "cgemm3m_verify.h"
#include "../../../gemm/cgemm/arch35/cgemm_npu_wrapper.h"
#include "fill.h"

namespace {
constexpr int WARMUP_COUNT = 5;
constexpr int SAMPLE_COUNT = 10;

csv_map NormalizeArch22Transpose(csv_map row)
{
    for (const auto* key : {"transa", "transb"}) {
        auto entry = row.find(key);
        if (entry != row.end() && (entry->second == "N" || entry->second == "T" || entry->second == "C")) {
            entry->second = "ACLBLAS_OP_" + entry->second;
        }
    }
    return row;
}

struct Arch22Cgemm3mParam : Cgemm3mParam {
    explicit Arch22Cgemm3mParam(const csv_map& row) : Cgemm3mParam(NormalizeArch22Transpose(row)) {}
};

struct DeviceMatrices : CgemmDeviceBuffers {
    ~DeviceMatrices() { FreeCgemmDeviceBuffers(*this); }

    aclblasStatus_t Copy(
        const std::vector<aclblasComplex>& inputA, const std::vector<aclblasComplex>& inputB,
        const std::vector<aclblasComplex>& inputC)
    {
        auto status = CgemmAllocAndCopy(&a, inputA.data(), inputA.size() * sizeof(aclblasComplex));
        if (status == ACLBLAS_STATUS_SUCCESS) {
            status = CgemmAllocAndCopy(&b, inputB.data(), inputB.size() * sizeof(aclblasComplex));
        }
        if (status == ACLBLAS_STATUS_SUCCESS) {
            status = CgemmAllocAndCopy(&c, inputC.data(), inputC.size() * sizeof(aclblasComplex));
        }
        return status;
    }
};

struct EventPair {
    aclrtEvent start = nullptr;
    aclrtEvent stop = nullptr;
    ~EventPair()
    {
        if (start != nullptr) {
            aclrtDestroyEvent(start);
        }
        if (stop != nullptr) {
            aclrtDestroyEvent(stop);
        }
    }
};

std::vector<aclblasComplex> MakeMatrix(int rows, int cols, int ld, const BlasFillMode& fill, uint32_t seed)
{
    if (rows <= 0 || cols <= 0) {
        return {};
    }
    // Keep storage valid when the case passes an intentionally invalid leading dimension.
    ld = std::max(ld, rows);
    if (fill.method == BlasFillMode::M_GAUSS && fill.pattern == BlasFillMode::P_NORM && fill.val1 == 0.0F &&
        fill.val2 == 1.0F) {
        // This task's GAUSS_NORM_0_1 specifies fixed mean and deviation.
        // The general BLAS filler treats the fields as sampling bounds.
        std::mt19937 realRng(seed);
        std::mt19937 imagRng(seed + 1000U);
        std::normal_distribution<float> real(0.0F, 1.0F);
        std::normal_distribution<float> imag(0.0F, 1.0F);
        std::vector<aclblasComplex> data(static_cast<size_t>(ld) * cols, {17.0F, -19.0F});
        for (int col = 0; col < cols; ++col) {
            for (int row = 0; row < rows; ++row) {
                data[static_cast<size_t>(col) * ld + row] = {real(realRng), imag(imagRng)};
            }
        }
        return data;
    }
    return makeBlasComplexMatrix(rows, cols, ld, fill, seed);
}

struct ComplexDouble {
    double real;
    double imag;
};

std::vector<ComplexDouble> Widen(const std::vector<aclblasComplex>& input)
{
    std::vector<ComplexDouble> output;
    output.reserve(input.size());
    for (const auto& value : input) {
        output.push_back({value.real, value.imag});
    }
    return output;
}

void GoldenCgemm3mArch22(
    const Cgemm3mParam& p, const std::vector<aclblasComplex>& a, const std::vector<aclblasComplex>& b,
    std::vector<aclblasComplex>& c)
{
    if (p.k == 0 || (p.alphaReal == 0.0F && p.alphaImag == 0.0F)) {
        GoldenCgemm3m(p, a, b, c);
        return;
    }
    const auto a64 = Widen(a);
    const auto b64 = Widen(b);
    auto c64 = Widen(c);
    const ComplexDouble alpha{p.alphaReal, p.alphaImag};
    const ComplexDouble beta{p.betaReal, p.betaImag};
    cblas_zgemm(
        CblasColMajor, ToCblasOp(p.transA), ToCblasOp(p.transB), p.m, p.n, p.k, &alpha, a64.data(), p.lda, b64.data(),
        p.ldb, &beta, c64.data(), p.ldc);
    for (int col = 0; col < p.n; ++col) {
        for (int row = 0; row < p.m; ++row) {
            const size_t index = static_cast<size_t>(col) * p.ldc + row;
            c[index] = {static_cast<float>(c64[index].real), static_cast<float>(c64[index].imag)};
        }
    }
}

template <class Launch>
void MeasurePerformance(const Launch& launch, aclrtStream stream, const std::string& caseName)
{
    const bool profile = std::getenv("CGEMM3M_PROFILE") != nullptr;
    for (int i = 0; i < WARMUP_COUNT; ++i) {
        ASSERT_EQ(launch(), ACLBLAS_STATUS_SUCCESS);
    }
    ASSERT_EQ(aclrtSynchronizeStream(stream), ACL_SUCCESS);
    EventPair events;
    if (!profile) {
        ASSERT_EQ(aclrtCreateEvent(&events.start), ACL_SUCCESS);
        ASSERT_EQ(aclrtCreateEvent(&events.stop), ACL_SUCCESS);
        ASSERT_EQ(aclrtRecordEvent(events.start, stream), ACL_SUCCESS);
    }
    for (int i = 0; i < SAMPLE_COUNT; ++i) {
        ASSERT_EQ(launch(), ACLBLAS_STATUS_SUCCESS);
    }
    if (!profile) {
        ASSERT_EQ(aclrtRecordEvent(events.stop, stream), ACL_SUCCESS);
    }
    ASSERT_EQ(aclrtSynchronizeStream(stream), ACL_SUCCESS);
    if (profile) {
        std::cout << "CGEMM3M_PROFILE," << caseName << ',' << WARMUP_COUNT << ',' << SAMPLE_COUNT << '\n';
    } else {
        float elapsedMs = 0.0F;
        ASSERT_EQ(aclrtEventElapsedTime(&elapsedMs, events.start, events.stop), ACL_SUCCESS);
        std::cout << "[PERF] case=" << caseName << " avg_us=" << elapsedMs * 1000.0F / SAMPLE_COUNT << '\n';
    }
}

template <class Launch>
void CheckOutput(
    const Launch& launch, aclrtStream stream, const Cgemm3mParam& p, const std::vector<aclblasComplex>& a,
    const std::vector<aclblasComplex>& b, const std::vector<aclblasComplex>& c, const void* deviceC)
{
    ASSERT_EQ(launch(), p.expectResult);
    if (p.expectResult != ACLBLAS_STATUS_SUCCESS) {
        return;
    }
    ASSERT_EQ(aclrtSynchronizeStream(stream), ACL_SUCCESS);
    auto actual = c;
    if (!actual.empty()) {
        const size_t bytes = actual.size() * sizeof(aclblasComplex);
        ASSERT_EQ(aclrtMemcpy(actual.data(), bytes, deviceC, bytes, ACL_MEMCPY_DEVICE_TO_HOST), ACL_SUCCESS);
    }
    if (p.m == 0 || p.n == 0) {
        if (!actual.empty()) {
            EXPECT_EQ(std::memcmp(actual.data(), c.data(), actual.size() * sizeof(aclblasComplex)), 0);
        }
        return;
    }
    auto golden = c;
    GoldenCgemm3mArch22(p, a, b, golden);
    EXPECT_TRUE(VerifyCgemm3m(actual, golden, c, p.m, p.n, p.ldc, p.caseName));
}
} // namespace

class Cgemm3mTest : public BlasTest<Arch22Cgemm3mParam> {
protected:
    void CheckPackedInputs(int m, int n, int k, aclblasComplex valueA, aclblasComplex valueB)
    {
        const Cgemm3mParam p({
            {"case_name", ::testing::UnitTest::GetInstance()->current_test_info()->name()},
            {"expect_result", "ACLBLAS_STATUS_SUCCESS"},
            {"m", std::to_string(m)},
            {"n", std::to_string(n)},
            {"k", std::to_string(k)},
        });
        const std::vector<aclblasComplex> a(static_cast<size_t>(m) * k, valueA);
        const std::vector<aclblasComplex> b(static_cast<size_t>(k) * n, valueB);
        const std::vector<aclblasComplex> c(static_cast<size_t>(m) * n, {17.0F, -19.0F});
        DeviceMatrices buffers{};
        ASSERT_EQ(buffers.Copy(a, b, c), ACLBLAS_STATUS_SUCCESS);
        const aclblasComplex alpha{1.0F, 0.0F};
        const aclblasComplex beta{0.0F, 0.0F};
        const auto launch = [&]() {
            return aclblasCgemm3m(
                handle_, ACLBLAS_OP_N, ACLBLAS_OP_N, m, n, k, &alpha, static_cast<const aclblasComplex*>(buffers.a),
                p.lda, static_cast<const aclblasComplex*>(buffers.b), p.ldb, &beta,
                static_cast<aclblasComplex*>(buffers.c), p.ldc);
        };
        CheckOutput(launch, stream_, p, a, b, c, buffers.c);
    }
};

TEST_F(Cgemm3mTest, PackedGatherPartialRepeat) { CheckPackedInputs(272, 32, 32, {0.5F, 0.25F}, {0.25F, -0.5F}); }

TEST_F(Cgemm3mTest, PackedSumWithLargeFiniteComponents)
{
    const aclblasComplex large{2.0e38F, 2.0e38F};
    const aclblasComplex half{0.5F, 0.5F};
    CheckPackedInputs(33, 33, 1, large, half);
    CheckPackedInputs(272, 33, 1, large, half);
    CheckPackedInputs(272, 33, 1, half, large);
}

TEST_F(Cgemm3mTest, NullHandle)
{
    const aclblasComplex one{1.0F, 0.0F};
    EXPECT_EQ(
        aclblasCgemm3m(nullptr, ACLBLAS_OP_N, ACLBLAS_OP_N, 0, 0, 0, &one, nullptr, 1, nullptr, 1, &one, nullptr, 1),
        ACLBLAS_STATUS_HANDLE_IS_NULLPTR);
}

INSTANTIATE_TEST_SUITE_P(
    Cgemm3m, Cgemm3mTest, ::testing::ValuesIn(GetCasesFromCsv<Arch22Cgemm3mParam>(ReplaceFileExtension2Csv(__FILE__))),
    PrintCaseInfoString<Arch22Cgemm3mParam>);

TEST_P(Cgemm3mTest, CsvDriven)
{
    const auto& p = GetParam();
    const bool aNoTrans = p.transA == ACLBLAS_OP_N;
    const bool bNoTrans = p.transB == ACLBLAS_OP_N;
    const auto a = MakeMatrix(aNoTrans ? p.m : p.k, aNoTrans ? p.k : p.m, p.lda, p.aFill, p.randomSeed);
    const auto b = MakeMatrix(bNoTrans ? p.k : p.n, bNoTrans ? p.n : p.k, p.ldb, p.bFill, p.randomSeed + 1U);
    const auto c = MakeMatrix(p.m, p.n, p.ldc, p.cFill, p.randomSeed + 2U);
    DeviceMatrices buffers{};
    ASSERT_EQ(buffers.Copy(a, b, c), ACLBLAS_STATUS_SUCCESS);
    const aclblasComplex alpha{p.alphaReal, p.alphaImag};
    const aclblasComplex beta{p.betaReal, p.betaImag};
    const auto launch = [&]() {
        return aclblasCgemm3m(
            handle_, p.transA, p.transB, p.m, p.n, p.k, p.alphaNull ? nullptr : &alpha,
            p.aNull ? nullptr : static_cast<const aclblasComplex*>(buffers.a), p.lda,
            p.bNull ? nullptr : static_cast<const aclblasComplex*>(buffers.b), p.ldb, p.betaNull ? nullptr : &beta,
            p.cNull ? nullptr : static_cast<aclblasComplex*>(buffers.c), p.ldc);
    };

    const bool verifyPerfOutput = std::getenv("CGEMM3M_VERIFY_PERF_OUTPUT") != nullptr;
    if (p.caseName.rfind("TC_PF_", 0) == 0 && !verifyPerfOutput) {
        MeasurePerformance(launch, stream_, p.caseName);
        return;
    }

    CheckOutput(launch, stream_, p, a, b, c, buffers.c);
}
