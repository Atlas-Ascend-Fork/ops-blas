# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Host C++ regression tests for aclblasLtMatmulAlgoGetIds / AlgoInit L1 budget parity."""

from pathlib import Path

from cpp_driver import compile_cpp, run_binary

ROOT = Path(__file__).resolve().parents[2]

ACL_HEADER = """\
#pragma once
using aclError = int;
using aclrtStream = void*;
using aclrtContext = void*;
enum aclDataType {
    ACL_DT_UNDEFINED = -1, ACL_FLOAT = 0, ACL_FLOAT16 = 1, ACL_INT8 = 2, ACL_INT32 = 3,
    ACL_BF16 = 27, ACL_FLOAT8_E5M2 = 35, ACL_FLOAT8_E4M3FN = 36, ACL_FLOAT4_E2M1 = 41
};
"""

SECUREC_HEADER = """\
#pragma once
#include <cstdarg>
#include <cstdio>
#include <cstring>
#ifndef EOK
#define EOK 0
#endif
#ifndef __MINGW32__
inline int memcpy_s(void* dst, size_t maxBytes, const void* src, size_t count) {
    if (dst == nullptr || src == nullptr || count > maxBytes) return -1;
    std::memcpy(dst, src, count); return EOK;
}
inline int vsnprintf_s(char* dst, size_t maxBytes, size_t count, const char* fmt, va_list args) {
    if (dst == nullptr || fmt == nullptr || maxBytes == 0) return -1;
    return std::vsnprintf(dst, (count + 1 < maxBytes) ? (count + 1) : maxBytes, fmt, args);
}
#endif
inline int memset_s(void* dst, size_t maxBytes, int ch, size_t count) {
    if (dst == nullptr || count > maxBytes) return -1;
    std::memset(dst, ch, count); return EOK;
}
"""

DRIVER = r"""
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <vector>

#include "aclblaslt_algo_heuristic.h"
#include "aclblaslt_handle_impl.h"
#include "aclblaslt_layout_impl.h"
#include "cann_ops_blasLt.h"
#include "matmul_regular_host.h"

bool CanTileRegularMatmulLayouts(
    LtRegularMatmulType, const aclblasLtMatmulDescImpl*, const aclblasLtMatrixLayoutImpl*,
    const aclblasLtMatrixLayoutImpl*, const aclblasLtMatrixLayoutImpl*, const aclblasLtMatrixLayoutImpl*)
{
    return false;
}

size_t RegularMatmulWorkspaceSize(uint64_t, uint64_t) { return 0; }

int main()
{
    _aclblaslt_handle handle{};
    handle.initialized = true;

    std::vector<int> ids(256, -1);
    int numIds = 0;
    const aclblasStatus_t listStatus = aclblasLtMatmulAlgoGetIds(
        &handle, ACLBLAS_COMPUTE_32F, ACL_FLOAT, ACL_FLOAT, ACL_FLOAT, ACL_FLOAT, ACL_FLOAT,
        static_cast<int>(ids.size()), ids.data(), &numIds);
    if (listStatus != ACLBLAS_STATUS_SUCCESS || numIds != 81) {
        std::fprintf(stderr, "AlgoGetIds returned status=%d count=%d (expected 81)\n",
                     static_cast<int>(listStatus), numIds);
        return 1;
    }

    for (int i = 0; i < numIds; ++i) {
        if (i > 0 && ids[static_cast<size_t>(i)] <= ids[static_cast<size_t>(i - 1)]) {
            std::fprintf(stderr, "AlgoGetIds not strictly ascending at %d\n", i);
            return 2;
        }
        aclblasLtMatmulAlgo_t algo{};
        const aclblasStatus_t initStatus = aclblasLtMatmulAlgoInit(
            &handle, ACLBLAS_COMPUTE_32F, ACL_FLOAT, ACL_FLOAT, ACL_FLOAT, ACL_FLOAT, ACL_FLOAT,
            ids[static_cast<size_t>(i)], &algo);
        if (initStatus != ACLBLAS_STATUS_SUCCESS) {
            std::fprintf(stderr, "AlgoInit rejected GetIds[%d]=0x%x with status=%d\n",
                         i, static_cast<unsigned int>(ids[static_cast<size_t>(i)]), static_cast<int>(initStatus));
            return 3;
        }
    }

    const uint32_t overL1[][3] = {{128, 256, 256}, {256, 128, 256}, {256, 256, 256}};
    for (const auto& shape : overL1) {
        const uint32_t badId = GenerateAlgoId(DISPATCH_POLICY_MMAD_SYNC, shape[0], shape[1], shape[2], 1);
        uint8_t pol = 0;
        uint16_t l1m = 0;
        uint16_t l1n = 0;
        uint32_t l1k = 0;
        uint8_t splitK = 0;
        if (DecodeAlgoIdFields(badId, &pol, &l1m, &l1n, &l1k, &splitK)) {
            std::fprintf(stderr, "DecodeAlgoIdFields accepted over-L1 id 0x%x\n", badId);
            return 4;
        }
        aclblasLtMatmulAlgo_t algo{};
        if (aclblasLtMatmulAlgoInit(
                &handle, ACLBLAS_COMPUTE_32F, ACL_FLOAT, ACL_FLOAT, ACL_FLOAT, ACL_FLOAT, ACL_FLOAT,
                static_cast<int>(badId), &algo) != ACLBLAS_STATUS_INVALID_VALUE) {
            std::fprintf(stderr, "AlgoInit accepted over-L1 id 0x%x\n", badId);
            return 5;
        }
    }

    const uint32_t boundary[][3] = {{128, 128, 256}, {256, 256, 128}};
    for (const auto& shape : boundary) {
        const int okId = static_cast<int>(GenerateAlgoId(DISPATCH_POLICY_MMAD_SYNC, shape[0], shape[1], shape[2], 1));
        if (std::find(ids.begin(), ids.begin() + numIds, okId) == ids.begin() + numIds) {
            std::fprintf(stderr, "Boundary 512 KiB id 0x%x missing from GetIds\n", static_cast<unsigned int>(okId));
            return 6;
        }
    }
    return 0;
}
"""


def test_algo_get_ids_all_initialize_and_respect_l1_budget(tmp_path):
    binary = _build_algo_driver(tmp_path)
    result = run_binary(binary)
    assert result.returncode == 0, result.stdout + result.stderr


def _build_algo_driver(tmp_path: Path) -> Path:
    shim_dir = tmp_path / "shim"
    (shim_dir / "acl").mkdir(parents=True)
    (shim_dir / "acl" / "acl.h").write_text(ACL_HEADER, encoding="utf-8")
    (shim_dir / "securec.h").write_text(SECUREC_HEADER, encoding="utf-8")

    driver_cpp = tmp_path / "algo_ids_driver.cpp"
    driver_cpp.write_text(DRIVER, encoding="utf-8")
    return compile_cpp(
        tmp_path,
        [
            ROOT / "blasLt/internal/src/aclblaslt_algo_heuristic.cpp",
            ROOT / "blasLt/api/aclblaslt_matmul_algo.cpp",
            ROOT / "blasLt/internal/src/aclblaslt_logger_impl.cpp",
            driver_cpp,
        ],
        "algo_ids_driver",
        (
            ROOT / "include",
            ROOT / "blasLt/internal/include",
            ROOT / "blasLt/common/helper",
            ROOT / "blasLt/matmul/common",
            ROOT / "blasLt/matmul/fp32/arch35",
            ROOT / "blas",
            shim_dir,
        ),
        ("-O0", "-Wall", "-Wextra"),
    )
