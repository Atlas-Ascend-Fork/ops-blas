# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Host regression tests for stream ordering and Csyr device-alpha readback."""

from pathlib import Path

import pytest
from cpp_driver import compile_cpp, run_binary

ROOT = Path(__file__).resolve().parents[2]
CSYR = ROOT / "blas/syr/arch35"

HEADERS = {
    "acl/acl.h": """
#pragma once
#include <cstddef>
using aclError = int;
using aclrtStream = void*;
constexpr aclError ACL_SUCCESS = 0;
constexpr int ACL_MEMCPY_DEVICE_TO_HOST = 2;
aclError aclrtMemcpy(void*, std::size_t, const void*, std::size_t, int);
aclError aclrtSynchronizeStream(aclrtStream);
""",
    "cann_ops_blas.h": """
#pragma once
#include "acl/acl.h"
struct aclblasComplex { float real; float imag; };
struct Handle { aclrtStream stream; };
using aclblasHandle_t = Handle*;
enum aclblasFillMode_t { ACLBLAS_UPPER, ACLBLAS_LOWER };
enum aclblasStatus_t {
    ACLBLAS_STATUS_SUCCESS, ACLBLAS_STATUS_INTERNAL_ERROR, ACLBLAS_STATUS_INVALID_ENUM,
    ACLBLAS_STATUS_INVALID_VALUE, ACLBLAS_STATUS_EXECUTION_FAILED, ACLBLAS_STATUS_HANDLE_IS_NULLPTR
};
aclblasStatus_t aclblasCsyr(aclblasHandle_t, aclblasFillMode_t, int, const aclblasComplex*,
                           const aclblasComplex*, int, aclblasComplex*, int);
""",
    "cann_ops_blas_common.h": "",
    "common/helper/aclblas_handle_internal.h": "",
    "common/helper/kernel_constant.h": "",
    "common/helper/host_utils.h": """
inline aclblasStatus_t CheckPtrLocation(const void*, bool* isDevice)
{
    *isDevice = true;
    return ACLBLAS_STATUS_SUCCESS;
}
inline uint32_t GetAivCoreCount() { return 1; }
""",
    "log/log.h": "#define OP_LOGE(...)\n#define OP_LOGD(...)\n",
}

DRIVER = r"""
#include <cassert>
#include <cstring>
#include <string_view>

#include "cann_ops_blas.h"
#include "csyr_kernel.h"

static std::string_view scenario;
static aclblasComplex alpha{1.f, 0.f};
static int copies = 0;
static int syncs = 0;
static int launches = 0;
static int streamTag = 0;

aclError aclrtSynchronizeStream(aclrtStream stream)
{
    assert(stream == &streamTag && copies == 0);
    ++syncs;
    if (scenario == "sync_error") {
        return 1;
    }
    // Model the last write enqueued on the handle's stream.
    alpha = scenario == "nonzero" ? aclblasComplex{0.f, 1.f} : aclblasComplex{0.f, 0.f};
    return ACL_SUCCESS;
}

aclError aclrtMemcpy(void* dst, std::size_t capacity, const void* src, std::size_t size, int kind)
{
    assert(syncs == 1 && src == &alpha && kind == ACL_MEMCPY_DEVICE_TO_HOST);
    assert(capacity == sizeof(alpha) && size == sizeof(alpha));
    ++copies;
    if (scenario == "copy_error") {
        return 1;
    }
    std::memcpy(dst, src, size);
    return ACL_SUCCESS;
}

void csyr_kernel_do(uint8_t* ptr, uint8_t*, uint8_t*, const CsyrTilingData& tiling, uint32_t, void* stream)
{
    assert(stream == &streamTag && ptr == reinterpret_cast<uint8_t*>(&alpha));
    assert(tiling.alphaIsDevice == 1);
    ++launches;
}

int main(int argc, char** argv)
{
    assert(argc == 2);
    scenario = argv[1];
    Handle handle{&streamTag};
    aclblasComplex x{1.f, 0.f};
    aclblasComplex a{};
    if (scenario == "async") {
        assert(aclblasCsyr(&handle, ACLBLAS_UPPER, 1, &alpha, &x, 1, &a, 1) == ACLBLAS_STATUS_SUCCESS);
        assert(launches == 1 && syncs == 0 && copies == 0);
        return 0;
    }
    const int attempts = scenario == "sync_error" ? 32 : 1;
    for (int i = 0; i < attempts; ++i) {
        const auto status = aclblasCsyr(&handle, ACLBLAS_UPPER, 1, &alpha, nullptr, 1, nullptr, 1);
        if (scenario == "zero") {
            assert(status == ACLBLAS_STATUS_SUCCESS);
        } else if (scenario == "nonzero") {
            assert(status == ACLBLAS_STATUS_INVALID_VALUE);
        } else {
            assert(status == ACLBLAS_STATUS_INTERNAL_ERROR);
        }
    }
    assert(launches == 0 && syncs == attempts);
    assert(copies == (scenario == "sync_error" ? 0 : 1));
}
"""


@pytest.fixture(scope="module")
def csyr_driver(tmp_path_factory):
    tmp_path = tmp_path_factory.mktemp("csyr_alpha")
    shim = tmp_path / "shim"
    for name, contents in HEADERS.items():
        path = shim / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(contents, encoding="utf-8")
    driver = tmp_path / "driver.cpp"
    driver.write_text(DRIVER, encoding="utf-8")
    return compile_cpp(
        tmp_path, [driver, CSYR / "csyr_host.cpp"], "csyr_alpha", (CSYR, shim), ("-O0", "-Wall", "-Wextra", "-Werror")
    )


@pytest.mark.parametrize("scenario", ["zero", "nonzero", "sync_error", "copy_error", "async"])
def test_device_alpha_readback(csyr_driver, scenario):
    result = run_binary(csyr_driver, (scenario,))
    assert result.returncode == 0, result.stdout + result.stderr
