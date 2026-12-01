# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

set(MAKESELF_NAME "makeself")
if(FETCHCONTENT_SOURCE_DIR_MAKESELF)
    set(MAKESELF_PATH "${FETCHCONTENT_SOURCE_DIR_MAKESELF}")
else()
    set(MAKESELF_PATH "${CANN_3RD_LIB_PATH}/makeself")
endif()

if (POLICY CMP0135)
    cmake_policy(SET CMP0135 NEW)
endif()

# 默认配置的makeself还是不存在则下载
if (NOT EXISTS "${MAKESELF_PATH}/makeself-header.sh" OR NOT EXISTS "${MAKESELF_PATH}/makeself.sh")
    if(FETCHCONTENT_SOURCE_DIR_MAKESELF)
        message(FATAL_ERROR "Provided makeself source directory must contain makeself.sh and makeself-header.sh: ${MAKESELF_PATH}")
    endif()
    set(MAKESELF_URL "https://gitcode.com/cann-src-third-party/makeself/releases/download/release-2.5.0-patch1.0/makeself-release-2.5.0-patch1.tar.gz")
    message(STATUS "Downloading ${MAKESELF_NAME} from ${MAKESELF_URL}")

    include(FetchContent)
    FetchContent_Declare(
        ${MAKESELF_NAME}
        URL ${MAKESELF_URL}
        URL_HASH SHA256=bfa730a5763cdb267904a130e02b2e48e464986909c0733ff1c96495f620369a
        SOURCE_DIR "${MAKESELF_PATH}"  # 直接解压到此目录
    )
    FetchContent_MakeAvailable(${MAKESELF_NAME})
    # Merge chmod into a single command: chained COMMAND entries run as a
    # pipeline whose RESULT_VARIABLE only reflects the last command, silently
    # dropping makeself.sh failures when makeself-header.sh succeeds.
    execute_process(
        COMMAND chmod 700
            "${MAKESELF_PATH}/makeself.sh"
            "${MAKESELF_PATH}/makeself-header.sh"
        RESULT_VARIABLE CHMOD_RESULT
        ERROR_VARIABLE CHMOD_ERROR
    )
    if(NOT CHMOD_RESULT EQUAL 0)
        message(FATAL_ERROR "makeself chmod failed: ${CHMOD_ERROR}")
    endif()
endif()