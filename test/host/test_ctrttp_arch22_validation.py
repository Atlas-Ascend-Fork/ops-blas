# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Host check: aclblasCtrttp parameter validation must match on arch22 and arch35.

Both production host translation units are compiled with a small ACL/log stub so
the status matrix and the "no kernel launch on rejection" rules can be checked
without an NPU.
"""

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
TRTTP = ROOT / "blas/trttp"

STUB_ACL = """#pragma once
typedef int aclError;
#define ACL_SUCCESS 0
typedef void* aclrtStream;
"""

STUB_LOG = """#pragma once
#define OP_LOGE(tag, ...) do { (void)(tag); } while (0)
#define OP_LOGD(tag, ...) do { (void)(tag); } while (0)
#define OP_LOGI(tag, ...) do { (void)(tag); } while (0)
"""

STUB_BLAS = """#pragma once
#include <cstdint>
#include "acl/acl.h"
typedef enum {
    ACLBLAS_STATUS_SUCCESS = 0,
    ACLBLAS_STATUS_INVALID_VALUE = 1,
    ACLBLAS_STATUS_EXECUTION_FAILED = 2,
    ACLBLAS_STATUS_HANDLE_IS_NULLPTR = 3,
    ACLBLAS_STATUS_INVALID_ENUM = 4,
    ACLBLAS_STATUS_INTERNAL_ERROR = 5,
    ACLBLAS_STATUS_NOT_INITIALIZED = 6,
    ACLBLAS_STATUS_INVALID_HANDLE = 7
} aclblasStatus_t;
typedef enum { ACLBLAS_UPPER = 121, ACLBLAS_LOWER = 122 } aclblasFillMode_t;
struct aclblasComplex { float real; float imag; };
struct _aclblas_handle { void* stream; };
typedef _aclblas_handle* aclblasHandle_t;
aclblasStatus_t aclblasCtrttp(
    aclblasHandle_t handle, aclblasFillMode_t uplo, int n, const aclblasComplex* A, int lda, aclblasComplex* AP);
"""

STUB_HOST_UTILS = """#pragma once
#include <cstdint>
uint32_t GetAivCoreCount();
namespace platform_ascendc {
enum class CoreMemType { UB };
class PlatformAscendC {
public:
    void GetCoreMemSize(CoreMemType, uint64_t& size) const { size = 0; }
};
class PlatformAscendCManager {
public:
    static PlatformAscendC* GetInstance() { return nullptr; }
};
}
"""

DRIVER = r"""#include "cann_ops_blas.h"
#include "ctrttp_tiling_data.h"
#include <cstdint>
#include <cstdio>

static int kernelCalls = 0;
static int failures = 0;

uint32_t GetAivCoreCount() { return 24U; }

aclError ctrttp_kernel_do(uint8_t*, uint8_t*, const CtrttpTilingData&, uint32_t, void*)
{
    ++kernelCalls;
    return ACL_SUCCESS;
}

static void Expect(aclblasStatus_t actual, aclblasStatus_t expected, const char* name, int expectedCalls)
{
    if (actual != expected || kernelCalls != expectedCalls) {
        std::printf("FAIL %-32s status=%d expected=%d kernelCalls=%d expectedCalls=%d\n", name,
                    static_cast<int>(actual), static_cast<int>(expected), kernelCalls, expectedCalls);
        ++failures;
    }
}

int main()
{
    _aclblas_handle handle{};
    handle.stream = nullptr;
    aclblasHandle_t h = &handle;
    aclblasComplex A[64] = {};
    aclblasComplex AP[64] = {};
    const aclblasComplex* cA = A;
    aclblasComplex* pAP = AP;
    const aclblasFillMode_t bad = static_cast<aclblasFillMode_t>(255);

    kernelCalls = 0;
    Expect(aclblasCtrttp(nullptr, bad, -1, nullptr, 0, nullptr), ACLBLAS_STATUS_HANDLE_IS_NULLPTR, "null handle", 0);
    Expect(aclblasCtrttp(h, bad, -1, cA, 16, pAP), ACLBLAS_STATUS_INVALID_VALUE, "invalid uplo n=-1", 0);
    Expect(aclblasCtrttp(h, ACLBLAS_UPPER, -1, cA, 16, pAP), ACLBLAS_STATUS_INVALID_VALUE, "n=-1", 0);
    Expect(aclblasCtrttp(h, bad, 16, cA, 16, pAP), ACLBLAS_STATUS_INVALID_VALUE, "invalid uplo", 0);
    Expect(aclblasCtrttp(h, bad, 0, nullptr, 1, nullptr), ACLBLAS_STATUS_INVALID_VALUE, "invalid uplo n=0", 0);
    Expect(aclblasCtrttp(h, ACLBLAS_LOWER, 0, nullptr, 0, nullptr), ACLBLAS_STATUS_INVALID_VALUE, "n=0 lda=0", 0);
    Expect(aclblasCtrttp(h, ACLBLAS_UPPER, 0, nullptr, -3, nullptr), ACLBLAS_STATUS_INVALID_VALUE, "n=0 lda=-3", 0);
    Expect(aclblasCtrttp(h, ACLBLAS_LOWER, 0, nullptr, 1, nullptr), ACLBLAS_STATUS_SUCCESS, "n=0 lda=1 nulls", 0);
    Expect(aclblasCtrttp(h, ACLBLAS_UPPER, 0, cA, 1, pAP), ACLBLAS_STATUS_SUCCESS, "n=0 lda=1 valid", 0);
    Expect(aclblasCtrttp(h, ACLBLAS_UPPER, 4, cA, 3, pAP), ACLBLAS_STATUS_INVALID_VALUE, "lda=3<n=4", 0);
    Expect(aclblasCtrttp(h, ACLBLAS_UPPER, 4, nullptr, 3, pAP), ACLBLAS_STATUS_INVALID_VALUE, "lda=3 A=null", 0);
    Expect(aclblasCtrttp(h, ACLBLAS_UPPER, 4, cA, 4, nullptr), ACLBLAS_STATUS_INVALID_VALUE, "AP=null", 0);
    Expect(aclblasCtrttp(h, ACLBLAS_UPPER, 4, nullptr, 4, pAP), ACLBLAS_STATUS_INVALID_VALUE, "A=null", 0);
    Expect(aclblasCtrttp(h, ACLBLAS_UPPER, 4, nullptr, 4, nullptr), ACLBLAS_STATUS_INVALID_VALUE, "A/AP=null", 0);
    Expect(aclblasCtrttp(h, bad, 4, cA, 4, pAP), ACLBLAS_STATUS_INVALID_VALUE, "invalid uplo valid ptrs", 0);
    Expect(aclblasCtrttp(h, ACLBLAS_UPPER, 4, cA, 4, pAP), ACLBLAS_STATUS_SUCCESS, "valid upper", 1);
    Expect(aclblasCtrttp(h, ACLBLAS_LOWER, 4, cA, 4, pAP), ACLBLAS_STATUS_SUCCESS, "valid lower", 2);
    Expect(aclblasCtrttp(h, ACLBLAS_UPPER, 16, cA, 16, pAP), ACLBLAS_STATUS_SUCCESS, "valid n=16", 3);

    if (failures != 0) {
        std::printf("FAILURES=%d\n", failures);
        return 1;
    }
    std::printf("host validation checks passed\n");
    return 0;
}
"""


def find_compiler():
    for name in (shutil.which("c++"), shutil.which("g++"), shutil.which("clang++")):
        if name:
            return name
    return None


def write_stubs(tmp_path):
    stubs = tmp_path / "stubs"
    (stubs / "acl").mkdir(parents=True)
    (stubs / "log").mkdir(parents=True)
    (stubs / "common/helper").mkdir(parents=True)
    (stubs / "acl/acl.h").write_text(STUB_ACL, encoding="utf-8")
    (stubs / "log/log.h").write_text(STUB_LOG, encoding="utf-8")
    (stubs / "cann_ops_blas.h").write_text(STUB_BLAS, encoding="utf-8")
    (stubs / "common/helper/aclblas_handle_internal.h").write_text("#pragma once\n", encoding="utf-8")
    (stubs / "common/helper/host_utils.h").write_text(STUB_HOST_UTILS, encoding="utf-8")
    return stubs


@pytest.mark.parametrize("optimization", ("-O0", "-O2"))
def test_ctrttp_validation_matches_across_architectures(optimization, tmp_path):
    compiler = find_compiler()
    assert compiler is not None, "a C++17 host compiler is required"

    stubs = write_stubs(tmp_path)
    driver = tmp_path / "ctrttp_validation_test.cpp"
    driver.write_text(DRIVER, encoding="utf-8")
    for arch in ("arch22", "arch35"):
        arch_dir = TRTTP / arch
        binary = tmp_path / ("ctrttp_validation_" + arch + (".exe" if sys.platform == "win32" else ""))
        command = [
            compiler,
            "-std=c++17",
            optimization,
            "-Wall",
            "-Wextra",
            "-Werror",
            "-I",
            str(stubs),
            "-I",
            str(arch_dir),
            str(driver),
            str(arch_dir / "ctrttp_host.cpp"),
            "-o",
            str(binary),
        ]
        compiled = subprocess.run(command, capture_output=True, text=True, check=False)
        assert compiled.returncode == 0, arch + ": " + compiled.stdout + compiled.stderr
        result = subprocess.run([str(binary)], capture_output=True, text=True, check=False)
        assert result.returncode == 0, arch + ": " + result.stdout + result.stderr
        assert "host validation checks passed" in result.stdout
