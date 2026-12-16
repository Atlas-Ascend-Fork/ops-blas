# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

cmake_minimum_required(VERSION 3.20.0)

# 收集当前目录下的基础源文件
file(GLOB BASE_SRC_FILES ${CMAKE_CURRENT_SOURCE_DIR}/*.cpp)

# 自动收集所有算子目录的源文件（支持子目录中的架构特定目录）
set(OP_SRC_FILES "")
file(GLOB children RELATIVE ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/*)
foreach(child ${children})
    if(IS_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/${child})

        # issue #614: 删除全仓未定义变量 is_excluded 的恒真死守卫（排除机制已删除）
        # 递归收集非架构特定源码，避免与 archXX 目录重复收集
            file(GLOB_RECURSE dir_srcs ${CMAKE_CURRENT_SOURCE_DIR}/${child}/*.cpp)
            foreach(src_file ${dir_srcs})
                set(is_arch_specific FALSE)
                foreach(arch_dir ${ARCH_SPECIFIC_DIRS})
                    if(src_file MATCHES "/${arch_dir}/")
                        set(is_arch_specific TRUE)
                        break()
                    endif()
                endforeach()
                if(NOT is_arch_specific)
                    # 如果目标 SOC 的 arch 目录中存在同名文件，排除根目录版本避免重复符号
                    get_filename_component(_src_fname ${src_file} NAME)
                    get_filename_component(_src_dir ${src_file} DIRECTORY)
                    set(_has_arch_counterpart FALSE)
                    foreach(_arch_dir ${SOC_ARCH_DIRS})
                        if(EXISTS ${_src_dir}/${_arch_dir}/${_src_fname})
                            set(_has_arch_counterpart TRUE)
                            break()
                        endif()
                    endforeach()
                    if(NOT _has_arch_counterpart)
                        list(APPEND OP_SRC_FILES ${src_file})
                    endif()
                endif()
            endforeach()
    endif()
endforeach()

# 收集子目录中的架构特定源文件
set(ARCH_SRC_FILES "")
foreach(arch_dir ${SOC_ARCH_DIRS})
    file(GLOB_RECURSE arch_dir_srcs
        ${CMAKE_CURRENT_SOURCE_DIR}/*/${arch_dir}/*.cpp
    )
    list(APPEND ARCH_SRC_FILES ${arch_dir_srcs})
endforeach()

# lt_matmul is a BLASLt task despite its required source-tree location.
list(FILTER OP_SRC_FILES EXCLUDE REGEX "/lt_matmul/")
list(FILTER ARCH_SRC_FILES EXCLUDE REGEX "/lt_matmul/")

# sgbmv_kernel_vec/l1.cpp 经 sgbmv_kernel.cpp 以单 TU 方式编译（arch22 设备代码不支持跨 TU 链接），
# 不作为独立编译单元收集。
list(FILTER ARCH_SRC_FILES EXCLUDE REGEX "sgbmv_kernel_(l1|vec)\\.cpp$")

# Cher2k implementation fragments are included by cher2k_kernel.cpp as one device TU.
list(FILTER ARCH_SRC_FILES EXCLUDE REGEX "/her2k/arch22/cher2k_kernel_(layout|cube|postprocess|entry)\\.cpp$")

if(DEFINED TEST_NAMES AND NOT "${TEST_NAMES}" STREQUAL "")
    set(_FILTERED_OP_SRC_FILES "")
    set(_FILTERED_ARCH_SRC_FILES "")
    # host 代码直接链接 gemm_kernel_do（定义于 blas/gemm/arch35/gemm_kernel.cpp）的算子：
    # 单算子构建（--ops）时保留该源文件，保证测试可执行文件链接通过。
    # 新增算子复用 gemm_kernel_do 时须同步登记到本表。
    set(_GEMM_KERNEL_DEP_OPS "cherk;cher2k;cherkx")
    set(_KEEP_GEMM_KERNEL FALSE)
    # host 代码复用 gemm_batched 同族 kernel（gemm_batched_kernel.cpp 中的发射函数）的算子：
    # 单算子构建（--ops）时保留该目录下的 kernel 源文件，保证测试可执行文件链接通过。
    # 新增算子复用 gemm_batched_* kernel 时须同步登记到本表。
    set(_GEMM_BATCHED_FAMILY_OPS "hgemmBatched;gemm_batched_ex;gemm_grouped_batched_ex")
    set(_KEEP_GEMM_BATCHED_KERNEL FALSE)
    foreach(_t ${TEST_NAMES})
        if(_t IN_LIST _GEMM_KERNEL_DEP_OPS)
            set(_KEEP_GEMM_KERNEL TRUE)
        endif()
        if(_t IN_LIST _GEMM_BATCHED_FAMILY_OPS)
            set(_KEEP_GEMM_BATCHED_KERNEL TRUE)
        endif()
    endforeach()
    # arch22 的 cgemv_batched host 逐 batch 调用单矩阵 aclblasCgemv（其 host 定义于
    # blas/gemv/arch22/cgemv_host.cpp），单算子构建时同样需要保留该源文件，
    # 以及它链接的两个 kernel launch 函数所在的 cgemv_{no_,}trans_kernel.cpp。
    set(_GEMMV_HOST_DEP_OPS "cgemv_batched" "gemv_batched")
    set(_KEEP_GEMMV_HOST FALSE)
    foreach(_t ${TEST_NAMES})
        if(_t IN_LIST _GEMMV_HOST_DEP_OPS)
            set(_KEEP_GEMMV_HOST TRUE)
        endif()
    endforeach()
    foreach(_src_file ${OP_SRC_FILES} ${ARCH_SRC_FILES})
        set(_keep_src FALSE)
        # --ops=gemm 子集时，文件名前缀规则会保留各目录下 gemm_* 命名的 host 文件
        # （含 blas/gemm_ex/arch22/gemm_ex_host.cpp、gemm_ex_fallback_host.cpp），
        # 这些文件引用的符号定义在 /gemm_ex/ 其余源文件（sgemm_dispatch.cpp、
        # gemmex_short_nn_kernel.cpp、sgemm_ex_direct_kernel.cpp）与
        # blas/scal/arch22（blas/gemm/arch22/gemm_host.cpp beta 回退调用
        # aclblasSscal）中，须一并保留，否则 libops_blas.so 缺符号导致
        # gemm_test / blas_all_test 链接失败（PreSmoke_A2 冒烟子集构建同理）
        if(("gemm" IN_LIST TEST_NAMES OR "gemm_ex" IN_LIST TEST_NAMES OR "sgemm_ex" IN_LIST TEST_NAMES OR "cgemm_ex" IN_LIST TEST_NAMES OR "cgemm" IN_LIST TEST_NAMES OR "sgemm_batched" IN_LIST TEST_NAMES)
           AND _src_file MATCHES "/scal/arch22/")
            set(_keep_src TRUE)
        endif()
        if(("gemm" IN_LIST TEST_NAMES OR "sgemm_ex" IN_LIST TEST_NAMES OR "cgemm_ex" IN_LIST TEST_NAMES)
           AND _src_file MATCHES "/gemm_ex/")
            set(_keep_src TRUE)
        endif()
        if("cherk3m_ex" IN_LIST TEST_NAMES AND _src_file MATCHES "/gemm/arch35/cgemm_compute_kernel[.]cpp$")
            set(_keep_src TRUE)
        endif()
        if(_src_file MATCHES "/common/")
            set(_keep_src TRUE)
        endif()
        if(_KEEP_GEMM_KERNEL AND _src_file MATCHES "/gemm/arch35/gemm_kernel[.]cpp$")
            set(_keep_src TRUE)
        endif()
        # cgemm_strided_batched_host.cpp also calls LaunchCgemm3mOnchipBatches
        # (defined in gemm/arch35/cgemm_host.cpp), so the subset build must keep
        # the same gemm dependency set when the cgemm_strided_batched family is
        # selected (family-level name included).
        if(("cgemm3m_strided_batched" IN_LIST TEST_NAMES OR
            "cgemm_strided_batched" IN_LIST TEST_NAMES OR
            "gemm_strided_batched" IN_LIST TEST_NAMES) AND
           _src_file MATCHES "/gemm/arch35/(cgemm_host|cgemm_kernel|cgemm_compute_kernel|cgemm_epilogue_kernel|cgemm3m_rounding_kernel|gemm_kernel)[.]cpp$")
            set(_keep_src TRUE)
        endif()
        if("cgemm3m_strided_batched" IN_LIST TEST_NAMES AND
           _src_file MATCHES "/gemm_strided_batched/arch35/cgemm_strided_batched_(host|kernel|local)[.]cpp$")
            set(_keep_src TRUE)
        endif()
        if(_KEEP_GEMMV_HOST AND _src_file MATCHES "/gemv/arch22/cgemv_(host|no_trans_kernel|do_trans_kernel)[.]cpp$")
            set(_keep_src TRUE)
        endif()
        if(_KEEP_GEMM_BATCHED_KERNEL AND _src_file MATCHES "/gemm_batched/arch35/gemm_batched_")
            set(_keep_src TRUE)
        endif()
        # Csyrkx reuses only the generic complex GEMM preprocessing/products.
        if("csyrkx" IN_LIST TEST_NAMES AND _src_file MATCHES "/gemm/arch35/cgemm_(kernel|compute_kernel)[.]cpp$")
            set(_keep_src TRUE)
        endif()
        if("csyrk_ex" IN_LIST TEST_NAMES AND _src_file MATCHES "/syrk/arch35/csyrk_(host|kernel|cube_kernel|direct_kernel)[.]cpp$")
            set(_keep_src TRUE)
        endif()
        # arch22 的 cgemm host 通过子句柄把四个实数乘积交给 arch22 aclblasSgemmEx
        # （定义于 blas/gemm_ex/arch22/），单算子构建时须保留该后端源文件。
        if("cgemm" IN_LIST TEST_NAMES AND _src_file MATCHES "/gemm_ex/arch22/")
            set(_keep_src TRUE)
        endif()
        # A2/A3 Cgemm3m uses the existing SgemmEx, strided-batched GEMM and accumulation kernels.
        if("cgemm3m" IN_LIST TEST_NAMES AND
           (_src_file MATCHES "/(gemm_ex|scal)/arch22/" OR
            _src_file MATCHES "/gemm_strided_batched/arch22/gemm_strided_batched_(host|kernel)[.]cpp$" OR
            _src_file MATCHES "/gemm/arch22/cgemm_kernel[.]cpp$"))
            set(_keep_src TRUE)
        endif()
        get_filename_component(_src_name "${_src_file}" NAME)
        foreach(_test_name ${TEST_NAMES})
            if(_src_file MATCHES "/${_test_name}/")
                set(_keep_src TRUE)
            endif()
            # /gemm_ex/ sources are coupled as a unit (and gated on gemm_ex_matmul_kernel.cpp
            # for CATLASS setup); keep them only via the explicit gemm/gemm_ex/sgemm_ex/cgemm_ex
            # rules above so --ops=cgemm or --ops=sgemm does not pull partial gemm_ex sources.
            if(_src_name MATCHES "^${_test_name}_" AND NOT _src_file MATCHES "/gemm_ex/")
                set(_keep_src TRUE)
            endif()
            if(_test_name MATCHES "^[a-zA-Z]")
                string(SUBSTRING "${_test_name}" 1 -1 _stripped_name)
                # fallback: TEST_NAMES like ssyr must also keep family sources under syr/ (syr_host.cpp / syr_kernel.cpp)
                if(_src_file MATCHES "/${_stripped_name}/" AND (_src_name MATCHES "^${_test_name}_" OR _src_name MATCHES "^${_stripped_name}_"))
                    set(_keep_src TRUE)
                endif()
            endif()
        endforeach()
        if(_keep_src)
            if(_src_file IN_LIST OP_SRC_FILES)
                list(APPEND _FILTERED_OP_SRC_FILES ${_src_file})
            else()
                list(APPEND _FILTERED_ARCH_SRC_FILES ${_src_file})
            endif()
        endif()
    endforeach()
    set(OP_SRC_FILES ${_FILTERED_OP_SRC_FILES})
    set(ARCH_SRC_FILES ${_FILTERED_ARCH_SRC_FILES})
endif()

# 加载算子目录下的本地 CMakeLists.txt，由各算子自行维护专属编译规则与单算子依赖
foreach(_op_dir ${children})
    set(_op_cmake "${CMAKE_CURRENT_SOURCE_DIR}/${_op_dir}/CMakeLists.txt")
    if(IS_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/${_op_dir}" AND EXISTS "${_op_cmake}")
        include("${_op_cmake}")
    endif()
endforeach()

# 列表驱动：遍历 TENSOR_API_OPS，低版本时过滤对应算子源文件
# TRSM_BLOCKED 为特例（仅按文件名过滤 ARCH_SRC_FILES），保持单独处理
foreach(entry ${TENSOR_API_OPS})
    string(REPLACE "|" ";" _fields "${entry}")
    list(GET _fields 0 _var_suffix)
    list(GET _fields 1 _regex)
    if(NOT ENABLE_BLAS_${_var_suffix})
        list(FILTER OP_SRC_FILES EXCLUDE REGEX "${_regex}")
        list(FILTER ARCH_SRC_FILES EXCLUDE REGEX "${_regex}")
        message(STATUS "Skipping blas ${_regex} (requires asc-devkit >= 9.1, current ${ASC_DEVKIT_MAJOR}.${ASC_DEVKIT_MINOR})")
    endif()
endforeach()
if(NOT ENABLE_BLAS_TRSM_BLOCKED)
    list(FILTER ARCH_SRC_FILES EXCLUDE REGEX "strsm_blocked_kernel")
    message(STATUS "Skipping blas trsm blocked kernel (requires asc-devkit >= 9.1, current ${ASC_DEVKIT_MAJOR}.${ASC_DEVKIT_MINOR})")
endif()
set(ALL_BLAS_SRC_FILES
    ${BASE_SRC_FILES}
    ${OP_SRC_FILES}
    ${ARCH_SRC_FILES}
    PARENT_SCOPE
)
