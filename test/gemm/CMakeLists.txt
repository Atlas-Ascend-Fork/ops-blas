# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

if("arch22" IN_LIST SOC_ARCH_DIRS)
    if("gemm" IN_LIST TEST_NAMES)
        ops_blas_add_gtest_tests(${OPS_BLAS} gemm_test)
        target_compile_definitions(gemm_test PRIVATE ARCH22_GEMM_TEST_SGEMM)
        target_sources(gemm_test PRIVATE
            "${CMAKE_CURRENT_SOURCE_DIR}/arch22/sgemm_test_acceptance.cpp"
            "${CMAKE_CURRENT_SOURCE_DIR}/cgemm/arch22/cgemm_test_acceptance.cpp"
            "${CMAKE_CURRENT_SOURCE_DIR}/hgemm/arch22/hgemm_test_acceptance.cpp")
    endif()
    if("sgemm" IN_LIST TEST_NAMES)
        ops_blas_add_gtest_tests(${OPS_BLAS} sgemm_test)
        target_compile_definitions(sgemm_test PRIVATE ARCH22_GEMM_TEST_SGEMM)
        target_sources(sgemm_test PRIVATE
            "${CMAKE_CURRENT_SOURCE_DIR}/arch22/gemm_test.cpp"
            "${CMAKE_CURRENT_SOURCE_DIR}/arch22/gemm_test_acceptance.cpp")
    endif()
else()
    ops_blas_add_gtest_tests(${OPS_BLAS} gemm_test)
endif()
