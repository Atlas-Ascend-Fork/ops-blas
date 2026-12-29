# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------
#
# The ctrttp_test target is registered by ../CMakeLists.txt (ops_blas_add_gtest_tests),
# which collects this arch22 directory through SOC_ARCH_DIRS. This file is kept to mirror
# the task book's per-arch test layout and intentionally adds no second target.

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/ctrttp_test.cpp")
    message(STATUS "aclblasCtrttp arch22 tests: ctrttp_test (sources autodiscovered by parent CMakeLists)")
endif()
