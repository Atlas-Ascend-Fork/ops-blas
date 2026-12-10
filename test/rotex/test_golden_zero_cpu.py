# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Compile the real RotEx reference and check its empty-vector contract on CPU."""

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
#include "rotex_param.h"
#include "rotex_golden.h"
#include <cstdlib>
#include <iostream>

int main(int argc, char** argv)
{
    auto handle = reinterpret_cast<aclblasHandle_t>(1);
    if (argc > 1) {
        const int stride = std::atoi(argv[1]);
        const auto status = aclblasRotEx_cpu(handle, 0, nullptr, ACL_FLOAT, stride, nullptr,
                                            ACL_FLOAT, stride, nullptr, nullptr, ACL_FLOAT, ACL_FLOAT);
        std::cout << "zero_length_status=" << status << '\n';
        return status == ACLBLAS_STATUS_SUCCESS ? 0 : 1;
    }
    if (aclblasRotEx_cpu(nullptr, 0, nullptr, ACL_FLOAT, 1, nullptr, ACL_FLOAT, 1,
                        nullptr, nullptr, ACL_FLOAT, ACL_FLOAT) != ACLBLAS_STATUS_HANDLE_IS_NULLPTR)
        return 2;
    if (aclblasRotEx_cpu(handle, -1, nullptr, ACL_FLOAT, 1, nullptr, ACL_FLOAT, 1,
                        nullptr, nullptr, ACL_FLOAT, ACL_FLOAT) != ACLBLAS_STATUS_INVALID_VALUE)
        return 3;
    float x = 3, y = 4, c = 0, s = 1;
    const auto status = aclblasRotEx_cpu(handle, 1, &x, ACL_FLOAT, 1, &y, ACL_FLOAT, 1,
                                        &c, &s, ACL_FLOAT, ACL_FLOAT);
    std::cout << "control_status=" << status << " x=" << x << " y=" << y << '\n';
    return status == ACLBLAS_STATUS_SUCCESS && x == 4 && y == -3 ? 0 : 4;
}
'''


class RotExGoldenZeroTest(unittest.TestCase):
    def test_empty_vector_and_existing_controls(self):
        compiler = os.environ.get("CXX") or shutil.which("c++") or shutil.which("g++")
        self.assertTrue(compiler, "a C++17 host compiler is required (set CXX or install c++/g++)")
        with tempfile.TemporaryDirectory(prefix="rotex_golden_") as directory:
            work = Path(directory)
            (work / "acl").mkdir()
            (work / "gtest").mkdir()
            # Stub only unavailable SDK/GTest declarations; compile the full
            # reference, parameter parser, fill and dtype conversion headers.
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
            source = work / "rotex_golden.cpp"
            source.write_text(DRIVER, encoding="utf-8")
            binary = work / "rotex_golden"
            command = [compiler, "-std=c++17", "-O0", "-I" + str(work)]
            for include in ("include", "test/frame", "test/rotex", "blas/common/helper"):
                command.append("-I" + str(ROOT / include))
            try:
                built = subprocess.run(command + [str(source), "-o", str(binary)],
                                       capture_output=True, text=True, timeout=30, check=False)
            except subprocess.TimeoutExpired as exc:
                self.fail(f"compiling the RotEx CPU regression exceeded {exc.timeout} seconds")
            self.assertEqual(built.returncode, 0, built.stdout + built.stderr)
            for args in ([], ["1"], ["0"]):
                with self.subTest(args=args):
                    run = subprocess.run([str(binary), *args], capture_output=True, text=True,
                                         timeout=10, check=False)
                    self.assertEqual(run.returncode, 0, run.stdout + run.stderr)


if __name__ == "__main__":
    unittest.main()
