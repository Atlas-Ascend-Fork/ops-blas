# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Check the real batched GEMM reference's beta-only path without an NPU."""

import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[2]
ACL_STUB = """#pragma once
using aclrtStream = void*;
// Match the numeric values of CANN's aclDataType.
enum aclDataType {
    ACL_DT_UNDEFINED = -1, ACL_FLOAT = 0, ACL_FLOAT16 = 1, ACL_INT8 = 2,
    ACL_INT32 = 3, ACL_UINT8 = 4, ACL_INT16 = 6, ACL_UINT16 = 7,
    ACL_UINT32 = 8, ACL_INT64 = 9, ACL_UINT64 = 10, ACL_DOUBLE = 11,
    ACL_BOOL = 12, ACL_STRING = 13, ACL_COMPLEX64 = 16, ACL_COMPLEX128 = 17,
    ACL_BF16 = 27, ACL_INT4 = 29, ACL_UINT1 = 30, ACL_COMPLEX32 = 33,
    ACL_HIFLOAT8 = 34, ACL_FLOAT8_E5M2 = 35, ACL_FLOAT8_E4M3FN = 36, ACL_FLOAT8_E8M0 = 37,
    ACL_FLOAT6_E3M2 = 38, ACL_FLOAT6_E2M3 = 39, ACL_FLOAT4_E2M1 = 40, ACL_FLOAT4_E1M2 = 41
};
"""
DRIVER = r'''
#include "gemm_batched_ex_golden.h"
// Its consumer must continue to compile with the existing helper signature.
#include "gemm_strided_batched_ex_golden.h"
#include <array>
#include <iostream>
#include <limits>

bool SameBits(float a, float b) { return std::memcmp(&a, &b, sizeof(float)) == 0; }

bool CheckScale(const char* name, float alpha, int k, float beta, aclDataType inputType,
                aclDataType outputType, float initial, float expected)
{
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float a[] = {nan, nan, nan, nan}, b[] = {nan, nan, nan, nan};
    std::array<std::array<float, 6>, 2> matrices;
    const void* inputsA[] = {a, a};
    const void* inputsB[] = {b, b};
    void* outputs[] = {matrices[0].data(), matrices[1].data()};
    for (auto& matrix : matrices)
        matrix = {initial, initial, -123.0f, initial, initial, -123.0f};
    const auto status = aclblasGemmBatchedEx_cpu(
        reinterpret_cast<aclblasHandle_t>(1), ACLBLAS_OP_N, ACLBLAS_OP_N, 2, 2, k,
        &alpha, inputsA, inputType, 2, inputsB, inputType, 2, &beta,
        outputs, outputType, 3, 2, ACLBLAS_COMPUTE_32F);
    int mismatches = status != ACLBLAS_STATUS_SUCCESS;
    for (const auto& matrix : matrices) {
        for (size_t index : {0U, 1U, 3U, 4U})
            mismatches += !SameBits(matrix[index], expected);
        mismatches += matrix[2] != -123.0f || matrix[5] != -123.0f;
    }
    std::cout << name << " mismatches=" << mismatches << " actual=" << matrices[0][0]
              << " expected=" << expected << '\n';
    return mismatches == 0;
}

bool CheckProduct(const char* name, aclDataType inputType, aclDataType outputType, float beta, float expected)
{
    // The CPU reference takes float storage after quantization to the declared type.
    // All three initial values are exactly representable in both FP8 formats.
    float a = 1.25f, b = 1.5f, c = 1.0f, alpha = 1.0f;
    const void* inputsA[] = {&a};
    const void* inputsB[] = {&b};
    void* outputs[] = {&c};
    const auto status = aclblasGemmBatchedEx_cpu(
        reinterpret_cast<aclblasHandle_t>(1), ACLBLAS_OP_N, ACLBLAS_OP_N, 1, 1, 1,
        &alpha, inputsA, inputType, 1, inputsB, inputType, 1, &beta,
        outputs, outputType, 1, 1, ACLBLAS_COMPUTE_32F);
    std::cout << name << " actual=" << c << " expected=" << expected << '\n';
    return status == ACLBLAS_STATUS_SUCCESS && c == expected;
}

int main()
{
    const float inf = std::numeric_limits<float>::infinity();
    const float nan = std::numeric_limits<float>::quiet_NaN();
    bool ok = CheckScale("alpha_zero", 0, 2, 1, ACL_FLOAT16, ACL_FLOAT16, 3, 3);
    ok &= CheckScale("k_zero_inf_alpha", inf, 0, 1, ACL_FLOAT16, ACL_FLOAT16, 3, 3);
    ok &= CheckScale("k_zero_nan_alpha", nan, 0, 2, ACL_FLOAT16, ACL_FLOAT16, 3, 6);
    ok &= CheckScale("zero_ignores_nan_c", 0, 2, 0, ACL_FLOAT16, ACL_FLOAT16, nan, 0);
    ok &= CheckScale("alpha_zero_beta_zero_negative_zero_c", 0, 2, 0, ACL_FLOAT16, ACL_FLOAT16, -0.0f, 0);
    ok &= CheckScale("k_zero_beta_zero_negative_zero_c", 1, 0, 0, ACL_BF16, ACL_BF16, -0.0f, 0);
    ok &= CheckScale("half_scale_rounding", 0, 2, 0.1f, ACL_FLOAT16, ACL_FLOAT16, 3, 0.300048828125f);
    ok &= CheckScale("bf16_scale_rounding", 0, 2, 0.1f, ACL_BF16, ACL_BF16, 3, 0.30078125f);
    ok &= CheckScale("scale_only_inf_with_fp8_inputs", 0, 2, inf, ACL_FLOAT8_E4M3FN, ACL_FLOAT16, 1, inf);
    ok &= CheckScale("e4m3_scale_rounding", 0, 2, 0.92f, ACL_FLOAT, ACL_FLOAT8_E4M3FN, 1.25f, 1.125f);
    ok &= CheckScale("e5m2_scale_rounding", 0, 2, 0.92f, ACL_FLOAT, ACL_FLOAT8_E5M2, 1.25f, 1.25f);
    ok &= CheckScale("beta_one_signed_zero", 0, 2, 1, ACL_FLOAT16, ACL_FLOAT16, -0.0f, -0.0f);
    const float payloadNaN = blas_common::BitCast<float>(0x7fc12345U);
    ok &= CheckScale("beta_one_nan_payload", 0, 2, 1, ACL_FLOAT16, ACL_FLOAT16, payloadNaN, payloadNaN);

    ok &= CheckProduct("normal_gemm", ACL_FLOAT, ACL_FLOAT16, 0.125f, 2.0f);
    ok &= CheckProduct("e4m3_gemm_rounding", ACL_FLOAT8_E4M3FN, ACL_FLOAT8_E4M3FN, 0.425f, 2.25f);
    ok &= CheckProduct("e5m2_gemm_rounding", ACL_FLOAT8_E5M2, ACL_FLOAT8_E5M2, 0.425f, 2.5f);
    const bool fp8 = std::isnan(ApplyBatchedAlphaBetaAndQuantize(
        inf, 0, 1, 0, ACL_FLOAT8_E4M3FN, ACL_FLOAT8_E4M3FN, ACL_FLOAT16));
    std::cout << "fp8_nonfinite_control=" << fp8 << '\n';
    return ok && fp8 ? 0 : 1;
}
'''


class GemmBatchedGoldenScaleTest(unittest.TestCase):
    def test_beta_only_and_normal_gemm(self):
        compiler = os.environ.get("CXX") or shutil.which("c++") or shutil.which("g++")
        if compiler is None:
            self.skipTest("a C++17 host compiler is required")
        with tempfile.TemporaryDirectory(prefix="batched_golden_") as directory:
            work = Path(directory)
            (work / "acl").mkdir()
            (work / "gtest").mkdir()
            # Stub unavailable SDK and unused GTest/CBLAS declarations;
            # all parameter, fill and dtype conversion code remains real.
            (work / "acl/acl.h").write_text(ACL_STUB, encoding="utf-8")
            (work / "gtest/gtest.h").write_text(
                "#pragma once\n#include <iostream>\n"
                "namespace testing { template<class T> struct TestParamInfo { T param; }; }\n"
                "#define ADD_FAILURE() std::cerr\n", encoding="utf-8")
            (work / "securec.h").write_text(
                "#pragma once\n#include <cstring>\nconstexpr int EOK = 0;\n"
                "inline int memcpy_s(void* dst, size_t size, const void* src, size_t count) {\n"
                "    if (count > size) return 1;\n"
                "    std::memcpy(dst, src, count); return EOK;\n}\n", encoding="utf-8")
            (work / "cblas.h").write_text(
                "#pragma once\nenum CBLAS_ORDER { CblasColMajor };\n"
                "enum CBLAS_TRANSPOSE { CblasNoTrans, CblasTrans, CblasConjTrans };\n"
                "enum CBLAS_UPLO { CblasUpper, CblasLower };\n"
                "enum CBLAS_DIAG { CblasUnit, CblasNonUnit };\n"
                "void cblas_sgemm(CBLAS_ORDER, CBLAS_TRANSPOSE, CBLAS_TRANSPOSE, int, int, int, "
                "float, const float*, int, const float*, int, float, float*, int);\n", encoding="utf-8")
            source = work / "batched_golden.cpp"
            source.write_text(DRIVER, encoding="utf-8")
            binary = work / "batched_golden"
            command = [compiler, "-std=c++17", "-O0", "-fno-fast-math", "-I" + str(work)]
            for include in ("include", "test/frame", "test/utils", "test/gemm_ex",
                            "test/gemm_batched_ex", "test/gemm_strided_batched_ex", "blas/common/helper"):
                command.append("-I" + str(ROOT / include))
            built = subprocess.run(command + [str(source), "-o", str(binary)],
                                   capture_output=True, text=True, timeout=30, check=False)
            self.assertEqual(built.returncode, 0, built.stdout + built.stderr)
            run = subprocess.run([str(binary)], capture_output=True, text=True, timeout=10, check=False)
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)


if __name__ == "__main__":
    unittest.main()
