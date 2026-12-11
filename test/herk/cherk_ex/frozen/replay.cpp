/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "../../herk_ex_test_common.h"

namespace {
using namespace herk_ex_test;
void ReadTensor(const std::filesystem::path& path, void* storage, size_t bytes)
{
    ASSERT_EQ(std::filesystem::file_size(path), bytes) << path;
    std::ifstream file(path, std::ios::binary);
    ASSERT_TRUE(file.read(static_cast<char*>(storage), bytes)) << path;
}

void Replay(const Case& p, const std::filesystem::path& pack, aclblasHandle_t handle, aclrtStream stream)
{
    const bool valid = p.expectResult == ACLBLAS_STATUS_SUCCESS;
    const int cols = p.trans == ACLBLAS_OP_N ? p.k : p.n;
    const size_t ab = valid ? size_t(p.lda) * cols * (p.at == ACL_INT8 ? 2 : sizeof(aclblasComplex)) : 0;
    const size_t cc = valid ? size_t(p.ldc) * p.n : 0;
    const size_t cb = cc * sizeof(aclblasComplex);
    DeviceBuffer a(std::max<size_t>(ab, 32));
    DeviceBuffer c(std::max<size_t>(cb, 1));
    const auto inputs = pack / "inputs" / p.caseName;
    if (ab && p.af != "NULLPTR") {
        std::vector<uint8_t> bytes(ab);
        ASSERT_NO_FATAL_FAILURE(ReadTensor(inputs / "A.bin", bytes.data(), ab));
        a.copyFromHost(bytes.data(), ab);
    }
    std::vector<aclblasComplex> golden(cc);
    std::vector<aclblasComplex> actual(cc);
    if (cb && p.cf != "NULLPTR") {
        ASSERT_NO_FATAL_FAILURE(ReadTensor(inputs / "C.bin", actual.data(), cb));
        c.copyFromHost(actual.data(), cb);
    }
    const float alpha = p.alphaText == "null" ? 0 : std::stof(p.alphaText);
    const float beta = p.betaText == "null" ? 0 : std::stof(p.betaText);
    ASSERT_EQ(
        aclblasCherkEx(
            handle, p.uplo, p.trans, p.n, p.k, p.alphaText == "null" ? nullptr : &alpha,
            p.af == "NULLPTR" ? nullptr : a.ptr(), p.at, p.lda, p.betaText == "null" ? nullptr : &beta,
            p.cf == "NULLPTR" ? nullptr : static_cast<aclblasComplex*>(c.ptr()), p.ct, p.ldc),
        p.expectResult);
    if (valid) {
        ASSERT_EQ(aclrtSynchronizeStream(stream), ACL_SUCCESS);
    }
    if (cb) {
        c.copyToHost(actual.data(), cb);
        ASSERT_NO_FATAL_FAILURE(ReadTensor(pack / "golden" / p.caseName / "C.bin", golden.data(), cb));
        CheckOutput(p, actual, golden);
    }
}

using FrozenCherkEx = BlasTest<Case>;
TEST_F(FrozenCherkEx, OfficialAccuracyCases)
{
    const char* pack = std::getenv("CHERK_EX_CASEPACK");
    const char* csv = std::getenv("CHERK_EX_CASE_CSV");
    ASSERT_NE(pack, nullptr);
    ASSERT_NE(csv, nullptr);
    size_t tested = 0;
    for (const auto& p : GetCasesFromCsv<Case>(csv)) {
        if (p.caseName.find("TC_PF_") == 0) {
            continue;
        }
        SCOPED_TRACE(p.caseName);
        ASSERT_NO_FATAL_FAILURE(Replay(p, pack, handle_, stream_));
        ++tested;
    }
    ASSERT_EQ(tested, 1000U);
    std::cout << "[FROZEN] Compared " << tested << " official cases against frozen Netlib data" << std::endl;
}
} // namespace
