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

#include <cstddef>
#include <cstdint>
#include <dlfcn.h>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>

namespace ctpttr_test {
class CtpttrNetlib {
    using Version = void (*)(int*, int*, int*);
    // GNU Fortran appends the length of the CHARACTER argument after INFO.
    using Expand = void (*)(const char*, const int*, const void*, void*, const int*, int*, std::size_t);

public:
    explicit CtpttrNetlib(const char* library) : library_(dlopen(library, RTLD_NOW | RTLD_LOCAL), &dlclose)
    {
        if (!library_) {
            throw std::runtime_error(dlerror());
        }
        const auto version = Load<Version>("ilaver_");
        expand_ = Load<Expand>("ctpttr_");
        int major = 0;
        int minor = 0;
        int patch = 0;
        version(&major, &minor, &patch);
        const auto number = std::to_string(major) + "." + std::to_string(minor) + "." + std::to_string(patch);
        if (number != "3.10.0") {
            throw std::runtime_error("Ctpttr requires Netlib LAPACK 3.10.0, loaded " + number);
        }
        std::cout << "[REFERENCE] Netlib LAPACK " << number << " " << library << std::endl;
    }

    void operator()(char uplo, int n, const uint64_t* packed, uint64_t* full, int lda) const
    {
        int info = 0;
        expand_(&uplo, &n, packed, full, &lda, &info, 1);
        if (info != 0) {
            throw std::runtime_error("Netlib ctpttr failed, INFO=" + std::to_string(info));
        }
    }

private:
    template <typename Function>
    Function Load(const char* name) const
    {
        dlerror();
        const auto address = dlsym(library_.get(), name);
        if (const char* error = dlerror()) {
            throw std::runtime_error(error);
        }
        return reinterpret_cast<Function>(address);
    }

    std::unique_ptr<void, decltype(&dlclose)> library_;
    Expand expand_ = nullptr;
};
} // namespace ctpttr_test
