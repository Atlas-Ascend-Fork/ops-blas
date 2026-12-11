# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------
ops_blas_add_gtest_tests(${OPS_BLAS} cherk_ex_test)

if(TARGET cherk_ex_test)
    add_executable(cherk_ex_frozen_test EXCLUDE_FROM_ALL frozen/replay.cpp ${CMAKE_SOURCE_DIR}/test/frame/test_main.cpp)
    foreach(property IN ITEMS INCLUDE_DIRECTORIES COMPILE_DEFINITIONS COMPILE_FEATURES LINK_DIRECTORIES LINK_LIBRARIES)
        get_target_property(value cherk_ex_test ${property})
        if(value)
            set_property(TARGET cherk_ex_frozen_test PROPERTY ${property} "${value}")
        endif()
    endforeach()
endif()
