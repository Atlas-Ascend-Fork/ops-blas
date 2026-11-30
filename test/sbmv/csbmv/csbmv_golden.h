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

#include <algorithm>
#include <cmath>
#include <cerrno>
#include <cstdint>
#include <fstream>
#include <limits>
#include <string>
#include <vector>
#include <sys/stat.h>
#include <sys/types.h>

#include "acl/acl.h"
#include "cann_ops_blas.h"
#include "csbmv_param.h"

namespace csbmv_native {

inline aclblasComplex Add(aclblasComplex lhs, aclblasComplex rhs) { return {lhs.real + rhs.real, lhs.imag + rhs.imag}; }

inline aclblasComplex Mul(aclblasComplex lhs, aclblasComplex rhs)
{
    return {lhs.real * rhs.real - lhs.imag * rhs.imag, lhs.real * rhs.imag + lhs.imag * rhs.real};
}

inline size_t LogicalOffset(int logical, int n, int inc)
{
    const int64_t stride = inc < 0 ? -static_cast<int64_t>(inc) : static_cast<int64_t>(inc);
    const int64_t index = inc < 0 ? static_cast<int64_t>(n - 1 - logical) : logical;
    return static_cast<size_t>(index * stride);
}

// Netlib's column-major band storage.  The mirrored element uses the stored
// triangle directly and never conjugates it: CSBMV is symmetric, not Hermitian.
inline size_t StoredOffset(int row, int col, int k, int lda, aclblasFillMode_t uplo)
{
    if (uplo == ACLBLAS_LOWER) {
        if (row >= col) {
            return static_cast<size_t>(row - col) + static_cast<size_t>(lda) * static_cast<size_t>(col);
        }
        return static_cast<size_t>(col - row) + static_cast<size_t>(lda) * static_cast<size_t>(row);
    }
    if (row <= col) {
        return static_cast<size_t>(k + row - col) + static_cast<size_t>(lda) * static_cast<size_t>(col);
    }
    return static_cast<size_t>(k + col - row) + static_cast<size_t>(lda) * static_cast<size_t>(row);
}

inline std::vector<aclblasComplex> Reference(
    aclblasFillMode_t uplo, int n, int k, int lda, int incx, int incy, aclblasComplex alpha,
    const std::vector<aclblasComplex>& a, const std::vector<aclblasComplex>& x, aclblasComplex beta,
    const std::vector<aclblasComplex>& y)
{
    std::vector<aclblasComplex> result = y;
    if (n <= 0) {
        return result;
    }

    const bool alphaZero = alpha.real == 0.0f && alpha.imag == 0.0f;
    const bool betaZero = beta.real == 0.0f && beta.imag == 0.0f;
    const int kEff = std::min(k, n - 1);
    for (int row = 0; row < n; ++row) {
        // A zero alpha is a BLAS semantic quick path.  Do not read A or x,
        // which permits NaN sentinels in those operands.
        aclblasComplex sum{0.0f, 0.0f};
        if (!alphaZero) {
            const int first = std::max(0, row - kEff);
            const int last = std::min(n - 1, row + kEff);
            double sumReal = 0.0;
            double sumImag = 0.0;
            for (int col = first; col <= last; ++col) {
                const aclblasComplex av = a[StoredOffset(row, col, k, lda, uplo)];
                const aclblasComplex xv = x[LogicalOffset(col, n, incx)];
                sumReal += static_cast<double>(av.real) * xv.real - static_cast<double>(av.imag) * xv.imag;
                sumImag += static_cast<double>(av.real) * xv.imag + static_cast<double>(av.imag) * xv.real;
            }
            sum = {static_cast<float>(sumReal), static_cast<float>(sumImag)};
        }

        const size_t yOffset = LogicalOffset(row, n, incy);
        const aclblasComplex oldY = betaZero ? aclblasComplex{0.0f, 0.0f} : y[yOffset];
        result[yOffset] = Add(Mul(alpha, sum), Mul(beta, oldY));
    }
    return result;
}

} // namespace csbmv_native

// The CSV suite regenerates deterministic host inputs from CsbmvParam.  Cache
// only the CPU result, with a parameter hash and format version.  Bump the
// format version when generator or reference semantics change.
namespace csbmv_golden_cache {

constexpr uint32_t CSBMV_GOLDEN_VERSION = 1;
constexpr uint32_t CSBMV_GOLDEN_MAGIC = 0x56425343; // "CSBV"

inline void ensureDir(const std::string& path)
{
    std::string dir = path;
    if (!dir.empty() && dir.back() == '/') {
        dir.pop_back();
    }
    if (!dir.empty() && mkdir(dir.c_str(), 0755) != 0 && errno != EEXIST) {
        return;
    }
}

struct HashAccum {
    uint64_t h = 14695981039346656037ULL;

    void feed(const void* data, size_t len)
    {
        const auto* bytes = static_cast<const uint8_t*>(data);
        for (size_t i = 0; i < len; ++i) {
            h ^= static_cast<uint64_t>(bytes[i]);
            h *= 1099511628211ULL;
        }
    }

    void feedString(const std::string& value)
    {
        const uint64_t size = static_cast<uint64_t>(value.size());
        feed(&size, sizeof(size));
        if (!value.empty()) {
            feed(value.data(), value.size());
        }
    }
};

inline void feedFill(HashAccum& hash, const BlasFillMode& fill)
{
    hash.feed(&fill.method, sizeof(fill.method));
    hash.feed(&fill.pattern, sizeof(fill.pattern));
    hash.feed(&fill.val1, sizeof(fill.val1));
    hash.feed(&fill.val2, sizeof(fill.val2));
    hash.feed(&fill.bandedKl, sizeof(fill.bandedKl));
    hash.feed(&fill.bandedKu, sizeof(fill.bandedKu));
}

inline uint64_t computeParamHash(const CsbmvParam& p)
{
    HashAccum hash;
    hash.feedString(p.caseName);
    hash.feed(&p.uplo, sizeof(p.uplo));
    hash.feed(&p.n, sizeof(p.n));
    hash.feed(&p.k, sizeof(p.k));
    hash.feed(&p.lda, sizeof(p.lda));
    hash.feed(&p.incx, sizeof(p.incx));
    hash.feed(&p.incy, sizeof(p.incy));
    hash.feed(&p.expectResult, sizeof(p.expectResult));
    hash.feed(&p.randomSeed, sizeof(p.randomSeed));
    feedFill(hash, p.alphaFill);
    feedFill(hash, p.aFill);
    feedFill(hash, p.xFill);
    feedFill(hash, p.betaFill);
    feedFill(hash, p.yFill);
    return hash.h;
}

inline bool loadGolden(const std::string& filepath, std::vector<aclblasComplex>& data, uint64_t paramHash)
{
    std::ifstream input(filepath, std::ios::binary);
    if (!input.is_open()) {
        return false;
    }

    uint32_t magic = 0;
    uint32_t version = 0;
    uint64_t storedHash = 0;
    uint64_t storedCount = 0;
    if (!input.read(reinterpret_cast<char*>(&magic), sizeof(magic)) ||
        !input.read(reinterpret_cast<char*>(&version), sizeof(version)) ||
        !input.read(reinterpret_cast<char*>(&storedHash), sizeof(storedHash)) ||
        !input.read(reinterpret_cast<char*>(&storedCount), sizeof(storedCount))) {
        return false;
    }
    if (magic != CSBMV_GOLDEN_MAGIC || version != CSBMV_GOLDEN_VERSION || storedHash != paramHash ||
        storedCount > std::numeric_limits<size_t>::max() / sizeof(aclblasComplex)) {
        return false;
    }

    data.resize(static_cast<size_t>(storedCount));
    const size_t bytes = data.size() * sizeof(aclblasComplex);
    if (bytes != 0U && !input.read(reinterpret_cast<char*>(data.data()), static_cast<std::streamsize>(bytes))) {
        data.clear();
        return false;
    }
    return true;
}

inline void saveGolden(const std::string& filepath, const std::vector<aclblasComplex>& data, uint64_t paramHash)
{
    const size_t slash = filepath.rfind('/');
    if (slash != std::string::npos) {
        ensureDir(filepath.substr(0, slash));
    }

    const size_t bytes = data.size() * sizeof(aclblasComplex);
    if (data.size() > std::numeric_limits<uint64_t>::max() ||
        bytes > static_cast<size_t>(std::numeric_limits<std::streamsize>::max())) {
        return;
    }

    std::ofstream output(filepath, std::ios::binary | std::ios::trunc);
    if (!output.is_open()) {
        return;
    }
    const uint32_t magic = CSBMV_GOLDEN_MAGIC;
    const uint32_t version = CSBMV_GOLDEN_VERSION;
    const uint64_t count = static_cast<uint64_t>(data.size());
    output.write(reinterpret_cast<const char*>(&magic), sizeof(magic));
    output.write(reinterpret_cast<const char*>(&version), sizeof(version));
    output.write(reinterpret_cast<const char*>(&paramHash), sizeof(paramHash));
    output.write(reinterpret_cast<const char*>(&count), sizeof(count));
    if (bytes != 0U) {
        output.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(bytes));
    }
}

inline std::string goldenDirectory(const std::string& filePath)
{
    const size_t slash = filePath.rfind('/');
    if (slash == std::string::npos) {
        return "golden/";
    }
    return filePath.substr(0, slash + 1) + "golden/";
}

} // namespace csbmv_golden_cache
