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

#include "csv_loader.h"
#include "srotmg_param.h"

// arch22 test param: adds the perf-loop count carried by the "iters" CSV column
// (accuracy cases keep the default 1 and ignore it), plus "null" markers for the
// null-pointer negative cases (TC_ED_*): a literal "null" cell injects nullptr.
struct SrotmgArch22Param : public SrotmgParam {
    int iters = 1;
    bool d1Null = false;
    bool d2Null = false;
    bool x1Null = false;
    bool y1Null = false;
    bool paramNull = false;

    SrotmgArch22Param(const csv_map& map) : SrotmgParam(map)
    {
        iters = parseInt(ReadMap(map, "iters", "1"));
        if (iters < 1) {
            iters = 1;
        }
        d1Null = ReadMap(map, "d1", "") == "null";
        d2Null = ReadMap(map, "d2", "") == "null";
        x1Null = ReadMap(map, "x1", "") == "null";
        y1Null = ReadMap(map, "y1", "") == "null";
        paramNull = ReadMap(map, "param", "") == "null";
    }
};
