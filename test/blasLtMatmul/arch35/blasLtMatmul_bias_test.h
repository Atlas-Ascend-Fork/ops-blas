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

#include "LtMatmulArch35Test.h"
#include "blasLtMatmul_regular_test.h"

namespace lt_bias_test {

inline void SetBias(lt_regular_test::Resources& r, const void* bias)
{
    const auto epilogue = ACLBLASLT_EPILOGUE_BIAS;
    ASSERT_EQ(
        aclblasLtMatmulDescSetAttribute(r.desc, ACLBLASLT_MATMUL_DESC_EPILOGUE, &epilogue, sizeof(epilogue)),
        ACLBLAS_STATUS_SUCCESS);
    ASSERT_EQ(
        aclblasLtMatmulDescSetAttribute(r.desc, ACLBLASLT_MATMUL_DESC_BIAS_POINTER, &bias, sizeof(const void*)),
        ACLBLAS_STATUS_SUCCESS);
}

inline void CheckWorkspace(
    aclblasLtHandle_t handle, const lt_regular_test::Resources& r, size_t bytes, aclblasLtMatmulAlgo_t& algo)
{
    aclblasLtMatmulHeuristicResult_t result{};
    int count = 0;
    ASSERT_EQ(
        aclblasLtMatmulAlgoGetHeuristic(
            handle, r.desc, r.layouts[0], r.layouts[1], r.layouts[2], r.layouts[3], nullptr, 1, &result, &count),
        ACLBLAS_STATUS_SUCCESS);
    ASSERT_EQ(count, 1);
    EXPECT_EQ(result.workspaceSize, bytes);
    algo = result.algo;
    ASSERT_EQ(
        aclblasLtMatmulAlgoCheck(
            handle, r.desc, r.layouts[0], r.layouts[1], r.layouts[2], r.layouts[3], &algo, &result),
        ACLBLAS_STATUS_SUCCESS);
    EXPECT_EQ(result.workspaceSize, bytes);

    aclblasLtMatmulPreferenceOpaque_t preference{};
    ASSERT_EQ(aclblasLtMatmulPreferenceInit(&preference), ACLBLAS_STATUS_SUCCESS);
    for (size_t budget : {size_t{0}, bytes - 1, bytes}) {
        ASSERT_EQ(
            aclblasLtMatmulPreferenceSetAttribute(
                &preference, ACLBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &budget, sizeof(budget)),
            ACLBLAS_STATUS_SUCCESS);
        EXPECT_EQ(
            aclblasLtMatmulAlgoGetHeuristic(
                handle, r.desc, r.layouts[0], r.layouts[1], r.layouts[2], r.layouts[3], &preference, 1, &result,
                &count),
            budget < bytes ? ACLBLAS_STATUS_NOT_SUPPORTED : ACLBLAS_STATUS_SUCCESS);
        EXPECT_EQ(count, budget < bytes ? 0 : 1);
    }
}

struct BiasCase {
    static constexpr int m = 19;
    static constexpr int n = 17;
    static constexpr int k = 35;
    bool transA;
    bool transB;
    bool alias;
    int ld[4];
    float alpha;
    float beta;
    std::vector<float> a;
    std::vector<float> b;
    std::vector<float> c;
    std::vector<float> actual;
    std::vector<float> bias;

    BiasCase(bool transposeA, bool transposeB, bool inPlace, float alphaValue, float betaValue)
        : transA(transposeA), transB(transposeB), alias(inPlace),
          ld{(transA ? m : k) + 3, (transB ? k : n) + 5, n + 7, n + (alias ? 7 : 9)},
          alpha(alphaValue), beta(betaValue), a((transA ? k : m) * ld[0]),
          b((transB ? n : k) * ld[1]), c(m * ld[2], 1.5f), actual(m * ld[3], -99.0f), bias(m)
    {
        for (size_t i = 0; i < a.size(); ++i) {
            a[i] = (static_cast<int>(i % 7) - 3) * 0.25f;
        }
        for (size_t i = 0; i < b.size(); ++i) {
            b[i] = (static_cast<int>(i % 5) - 2) * 0.5f;
        }
        for (int row = 0; row < m; ++row) {
            bias[row] = row * 0.125f - 0.75f;
        }
    }
};

struct BiasBuffers {
    DeviceBuffer a;
    DeviceBuffer b;
    DeviceBuffer c;
    DeviceBuffer d;
    DeviceBuffer bias;
    DeviceBuffer workspace;

    explicit BiasBuffers(const BiasCase& data)
        : a(data.a.size() * sizeof(float)), b(data.b.size() * sizeof(float)), c(data.c.size() * sizeof(float)),
          d(data.actual.size() * sizeof(float)), bias(data.bias.size() * sizeof(float)),
          workspace(data.m * data.n * sizeof(float))
    {
        a.copyFromHost(data.a.data(), data.a.size() * sizeof(float));
        b.copyFromHost(data.b.data(), data.b.size() * sizeof(float));
        c.copyFromHost(data.c.data(), data.c.size() * sizeof(float));
        d.copyFromHost(data.actual.data(), data.actual.size() * sizeof(float));
        bias.copyFromHost(data.bias.data(), data.bias.size() * sizeof(float));
    }
};

inline void VerifyOutput(const BiasCase& data)
{
    for (int row = 0; row < data.m; ++row) {
        for (int col = 0; col < data.ld[3]; ++col) {
            float expected = data.alias ? 1.5f : -99.0f;
            if (col < data.n) {
                float sum = 0.0f;
                for (int inner = 0; inner < data.k; ++inner) {
                    sum += data.a[data.transA ? inner * data.ld[0] + row : row * data.ld[0] + inner] *
                           data.b[data.transB ? col * data.ld[1] + inner : inner * data.ld[1] + col];
                }
                expected = data.alpha * sum + data.beta * data.c[row * data.ld[2] + col] + data.bias[row];
            }
            EXPECT_FLOAT_EQ(data.actual[row * data.ld[3] + col], expected) << "row=" << row << " col=" << col;
        }
    }
}

inline void RunBiasCase(aclblasLtHandle_t handle, aclrtStream stream, BiasCase data)
{
    SCOPED_TRACE(
        ::testing::Message() << "transA=" << data.transA << " transB=" << data.transB << " alias=" << data.alias);
    lt_regular_test::Resources r;
    lt_regular_test::Init(
        r, ACL_FLOAT, ACL_FLOAT, ACL_FLOAT, data.transA, data.transB, data.m, data.n, data.k, data.ld);
    BiasBuffers buffers(data);
    SetBias(r, buffers.bias.ptr());
    if (data.alias) {
        const aclDataType type = ACL_FLOAT;
        ASSERT_EQ(
            aclblasLtMatmulDescSetAttribute(r.desc, ACLBLASLT_MATMUL_DESC_BIAS_DATA_TYPE, &type, sizeof(type)),
            ACLBLAS_STATUS_SUCCESS);
    }
    aclblasLtMatmulAlgo_t algo{};
    CheckWorkspace(handle, r, buffers.workspace.size(), algo);
    void* output = data.alias ? buffers.c.ptr() : buffers.d.ptr();
    auto launch = [&](const void* cPointer, void* raw, size_t bytes, const aclblasLtMatmulAlgo_t* selected) {
        return aclblasLtMatmul(
            handle, r.desc, &data.alpha, buffers.a.ptr(), r.layouts[0], buffers.b.ptr(), r.layouts[1], &data.beta,
            cPointer, r.layouts[2], output, r.layouts[3], selected, raw, bytes, stream);
    };
    EXPECT_EQ(launch(buffers.c.ptr(), nullptr, buffers.workspace.size(), nullptr), ACLBLAS_STATUS_INVALID_VALUE);
    EXPECT_EQ(
        launch(buffers.c.ptr(), buffers.workspace.ptr(), buffers.workspace.size() - 1, nullptr),
        ACLBLAS_STATUS_INVALID_VALUE);
    if (data.alias) {
        EXPECT_EQ(
            launch(nullptr, buffers.workspace.ptr(), buffers.workspace.size(), nullptr), ACLBLAS_STATUS_INVALID_VALUE);
        const int64_t mismatchedLd = data.ld[3] + 1;
        const int64_t originalLd = data.ld[3];
        ASSERT_EQ(
            aclblasLtMatrixLayoutSetAttribute(r.layouts[3], ACLBLASLT_MATRIX_LAYOUT_LD, &mismatchedLd, sizeof(int64_t)),
            ACLBLAS_STATUS_SUCCESS);
        EXPECT_EQ(
            launch(buffers.c.ptr(), buffers.workspace.ptr(), buffers.workspace.size(), nullptr),
            ACLBLAS_STATUS_INVALID_VALUE);
        ASSERT_EQ(
            aclblasLtMatrixLayoutSetAttribute(r.layouts[3], ACLBLASLT_MATRIX_LAYOUT_LD, &originalLd, sizeof(int64_t)),
            ACLBLAS_STATUS_SUCCESS);
    }
    ASSERT_EQ(
        launch(data.beta == 0.0f ? nullptr : buffers.c.ptr(), buffers.workspace.ptr(), buffers.workspace.size(), &algo),
        ACLBLAS_STATUS_SUCCESS);
    ASSERT_EQ(aclrtSynchronizeStream(stream), ACL_SUCCESS);
    (data.alias ? buffers.c : buffers.d).copyToHost(data.actual.data(), data.actual.size() * sizeof(float));
    VerifyOutput(data);
}

inline void RunBiasCase(aclblasLtHandle_t handle, aclrtStream stream, bool transA, bool transB, bool alias)
{
    RunBiasCase(handle, stream, {transA, transB, alias, alias ? 1.25f : 1.0f, alias ? -0.5f : 0.0f});
}

inline void RunRejections(aclblasLtHandle_t handle, aclrtStream stream)
{
    lt_regular_test::Resources r;
    const int ld[] = {8, 8, 8, 8};
    lt_regular_test::Init(r, ACL_FLOAT, ACL_FLOAT, ACL_FLOAT, false, false, 3, 5, 7, ld);
    float bias[3]{};
    SetBias(r, bias); // Rejection must precede any device access.
    aclblasLtMatmulAlgo_t algo{};
    ASSERT_EQ(
        aclblasLtMatmulAlgoInit(
            handle, ACLBLAS_COMPUTE_32F, ACL_FLOAT, ACL_FLOAT, ACL_FLOAT, ACL_FLOAT, ACL_FLOAT, 0, &algo),
        ACLBLAS_STATUS_SUCCESS);
    SetBias(r, nullptr);
    lt_regular_test::ExpectRejected(handle, stream, r, algo, ACLBLAS_STATUS_NOT_SUPPORTED);
    SetBias(r, bias);
    int32_t mode = ACLBLASLT_POINTER_MODE_DEVICE;
    ASSERT_EQ(
        aclblasLtMatmulDescSetAttribute(r.desc, ACLBLASLT_MATMUL_DESC_POINTER_MODE, &mode, sizeof(mode)),
        ACLBLAS_STATUS_SUCCESS);
    lt_regular_test::ExpectRejected(handle, stream, r, algo, ACLBLAS_STATUS_NOT_SUPPORTED);
    mode = ACLBLASLT_POINTER_MODE_HOST;
    ASSERT_EQ(
        aclblasLtMatmulDescSetAttribute(r.desc, ACLBLASLT_MATMUL_DESC_POINTER_MODE, &mode, sizeof(mode)),
        ACLBLAS_STATUS_SUCCESS);
    for (aclDataType type : {ACL_BF16, ACL_FLOAT}) {
        ASSERT_EQ(
            aclblasLtMatmulDescSetAttribute(r.desc, ACLBLASLT_MATMUL_DESC_BIAS_DATA_TYPE, &type, sizeof(type)),
            ACLBLAS_STATUS_SUCCESS);
        if (type == ACL_BF16) {
            lt_regular_test::ExpectRejected(handle, stream, r, algo, ACLBLAS_STATUS_NOT_SUPPORTED);
        }
    }
    for (auto layout : r.layouts) {
        const aclDataType type = ACL_FLOAT16;
        ASSERT_EQ(
            aclblasLtMatrixLayoutSetAttribute(layout, ACLBLASLT_MATRIX_LAYOUT_TYPE, &type, sizeof(type)),
            ACLBLAS_STATUS_SUCCESS);
    }
    lt_regular_test::ExpectRejected(handle, stream, r, algo, ACLBLAS_STATUS_NOT_SUPPORTED);

    lt_regular_test::Resources emptyK;
    lt_regular_test::Init(emptyK, ACL_FLOAT, ACL_FLOAT, ACL_FLOAT, false, false, 3, 5, 0, ld);
    SetBias(emptyK, bias);
    lt_regular_test::ExpectRejected(handle, stream, emptyK, algo, ACLBLAS_STATUS_INVALID_VALUE);
}

} // namespace lt_bias_test
