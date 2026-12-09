/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#pragma once

#include <cerrno>
#include <climits>
#include <cstdlib>

// Strict integer parsing for environment overrides shared by the test binaries
// (issue #1814): rejects empty strings, non-numeric text, trailing garbage and
// out-of-int values that std::atoi would silently truncate to 0 or clamp.
inline bool ParseEnvIntStrict(const char* text, int& out)
{
    if (text == nullptr || *text == '\0') {
        return false;
    }
    errno = 0;
    char* end = nullptr;
    const long long parsed = std::strtoll(text, &end, 10);
    if (errno != 0 || end == text || *end != '\0' || parsed < static_cast<long long>(INT_MIN) ||
        parsed > static_cast<long long>(INT_MAX)) {
        return false;
    }
    out = static_cast<int>(parsed);
    return true;
}
