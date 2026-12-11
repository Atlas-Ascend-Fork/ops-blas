# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

# aclblasCherkEx (arch35) 单算子构建依赖与隔离规则：
# 收敛在算子目录本地，避免在 blas/CMakeLists.txt 中添加单算子特例或改动其他算子配置。
if(DEFINED TEST_NAMES AND NOT "${TEST_NAMES}" STREQUAL "" AND "arch35" IN_LIST SOC_ARCH_DIRS)
    if("cherk_ex" IN_LIST TEST_NAMES AND (NOT DEFINED ENABLE_BLAS_CHERK_EX OR ENABLE_BLAS_CHERK_EX))
        set(_cherk_ex_dep_srcs
            "${CMAKE_CURRENT_LIST_DIR}/arch35/cherk3m_ex_host.cpp"
            "${CMAKE_CURRENT_LIST_DIR}/arch35/cherk3m_ex_kernel.cpp"
            "${CMAKE_CURRENT_LIST_DIR}/arch35/cherk3m_ex_short_kernel.cpp"
            "${CMAKE_CURRENT_SOURCE_DIR}/gemm/arch35/cgemm_compute_kernel.cpp"
        )
        foreach(_dep_src IN LISTS _cherk_ex_dep_srcs)
            if(EXISTS "${_dep_src}" AND NOT "${_dep_src}" IN_LIST ARCH_SRC_FILES)
                list(APPEND ARCH_SRC_FILES "${_dep_src}")
            endif()
        endforeach()
    elseif("cherk" IN_LIST TEST_NAMES)
        # blas/CMakeLists.txt 按 "^${_test_name}_" 前缀过滤时，--ops=cherk 会误匹配 cherk_ex_*；
        # 仅构建 cherk 时排除 cherk_ex_*，保持 cherk 原有编译集合不变。
        list(FILTER ARCH_SRC_FILES EXCLUDE REGEX "/herk/arch35/cherk_ex_")
    endif()
endif()
