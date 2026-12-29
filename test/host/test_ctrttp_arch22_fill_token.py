# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Host check for the strict arch22 aclblasCtrttp fill-token dialect."""

import csv
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
CSV_PATH = ROOT / "test/trttp/ctrttp/arch22/ctrttp_test.csv"


def find_compiler():
    for name in (shutil.which("c++"), shutil.which("g++"), shutil.which("clang++")):
        if name:
            return name
    return None


def csv_fill_tokens():
    with CSV_PATH.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    tokens = sorted({row["a_fill"] for row in rows})
    return tokens


@pytest.mark.parametrize("optimization", ("-O0", "-O2"))
def test_ctrttp_arch22_fill_tokens_are_strict(optimization, tmp_path):
    compiler = find_compiler()
    assert compiler is not None, "a C++17 host compiler is required"

    tokens = csv_fill_tokens()
    # Every token used by the shipped arch22 CSV must remain part of the dialect.
    assert tokens == [
        "RANDOM_ALTER",
        "RANDOM_EXTREME",
        "RANDOM_GAUSS_0_1",
        "RANDOM_GAUSS_1E3",
        "RANDOM_NORM_1E3",
        "RANDOM_NORM_1E4",
        "RANDOM_NORM_5",
        "VALUE_NORM_0",
    ]

    source = tmp_path / "ctrttp_fill_token_test.cpp"
    binary = tmp_path / ("ctrttp_fill_token_test.exe" if sys.platform == "win32" else "ctrttp_fill_token_test")
    cpp_tokens = "{" + ", ".join(json.dumps(token) for token in tokens) + "}"
    source.write_text(DRIVER.replace("__CSV_TOKENS__", cpp_tokens), encoding="utf-8")
    command = [
        compiler,
        "-std=c++17",
        optimization,
        "-Wall",
        "-Wextra",
        "-Werror",
        "-I",
        str(ROOT),
        str(source),
        "-o",
        str(binary),
    ]
    compiled = subprocess.run(command, capture_output=True, text=True, check=False)
    assert compiled.returncode == 0, compiled.stdout + compiled.stderr
    result = subprocess.run([str(binary)], capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "ctrttp fill token checks passed" in result.stdout


DRIVER = r"""#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

#include "test/trttp/ctrttp/arch22/ctrttp_fill_token.h"

using namespace ctrttp_test;

namespace {
int failures = 0;

void Expect(bool ok, const std::string& what)
{
    if (!ok) {
        std::cerr << "FAIL: " << what << '\n';
        ++failures;
    }
}

float BitsFloat(uint32_t bits)
{
    float value = 0.0F;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

template <typename Fn>
void ExpectInvalid(Fn fn, const std::string& token)
{
    try {
        fn();
        std::cerr << "FAIL: expected std::invalid_argument for '" << token << "'\n";
        ++failures;
    } catch (const std::invalid_argument&) {
    } catch (...) {
        std::cerr << "FAIL: wrong exception type for '" << token << "'\n";
        ++failures;
    }
}

void CheckCsvTokens()
{
    const std::vector<std::string> tokens = __CSV_TOKENS__;
    for (const auto& token : tokens) {
        try {
            ValidateComplexFillToken(token);
            const std::vector<uint32_t> words = MakeComplexWords(token, 123U, 8U);
            Expect(words.size() == 16U, "word count for CSV token " + token);
        } catch (const std::exception& e) {
            std::cerr << "FAIL: CSV token '" << token << "' rejected: " << e.what() << '\n';
            ++failures;
        }
    }
    // These are part of the documented dialect even though the CSV does not use them.
    for (const char* token : {"NULLPTR", "INDEX", "VALUE_5", "VALUE_NORM_N5", "VALUE_NORM_INF", "VALUE_NORM_NAN",
                              "VALUE_NORM_1EN3", "RANDOM_NORM_5", "RANDOM_GAUSS_1E3", "RANDOM_GAUSS_0_1"}) {
        try {
            ValidateComplexFillToken(token);
            const std::vector<uint32_t> words = MakeComplexWords(token, 7U, 4U);
            Expect(words.size() == 8U, std::string("word count for token ") + token);
        } catch (const std::exception& e) {
            std::cerr << "FAIL: known token '" << token << "' rejected: " << e.what() << '\n';
            ++failures;
        }
    }
}

void CheckUnknownTokensThrow()
{
    const std::vector<std::string> invalid = {
        "", "RANDOM", "RANDOM_", "RANDOM_UNIFORM_5", "RANDOM_NORM", "RANDOM_NORM_", "RANDOM_GAUSS",
        "RANDOM_GAUSS_", "RANDOM_NORM_5_5", "RANDOM_GAUSS_0_1_2", "RANDOM_NORM_1E", "RANDOM_NORM_abc",
        "RANDOM_NORM_N5", "RANDOM_NORM_INF", "RANDOM_GAUSS_N1", "RANDOM_GAUSS_NAN", "VALUE_", "VALUE_NORM_",
        "VALUE_BOGUS", "NOT_A_TOKEN", "INDEX_NORM_1", "random_norm_5", "NULLPTR_X", " RANDOM_NORM_5"};
    for (const auto& token : invalid) {
        ExpectInvalid([&] { (void)ParseComplexFillToken(token); }, token);
        ExpectInvalid([&] { ValidateComplexFillToken(token); }, token);
        ExpectInvalid([&] { (void)MakeComplexWords(token, 11U, 6U); }, token);
        // A zero-length request must still validate the token.
        ExpectInvalid([&] { (void)MakeComplexWords(token, 11U, 0U); }, token);
    }
}

void CheckKnownTokenData()
{
    const std::vector<uint32_t> zero = MakeComplexWords("VALUE_NORM_0", 1U, 3U);
    for (const uint32_t word : zero) {
        Expect(word == 0U, "VALUE_NORM_0 must be all zero bits");
    }

    const std::vector<uint32_t> index = MakeComplexWords("INDEX", 1U, 3U);
    for (size_t i = 0U; i < 3U; ++i) {
        Expect(BitsFloat(index[i * 2U]) == static_cast<float>(i + 1U), "INDEX real part");
        Expect(BitsFloat(index[i * 2U + 1U]) == static_cast<float>(i + 1U), "INDEX imag part");
    }

    const std::vector<uint32_t> alternate = MakeComplexWords("RANDOM_ALTER", 1U, 2U);
    Expect(BitsFloat(alternate[0]) == 1.0F && BitsFloat(alternate[1]) == -1.0F, "RANDOM_ALTER first element");
    Expect(BitsFloat(alternate[2]) == -2.0F && BitsFloat(alternate[3]) == 2.0F, "RANDOM_ALTER second element");

    const std::vector<uint32_t> extreme = MakeComplexWords("RANDOM_EXTREME", 1U, 1U);
    Expect(BitsFloat(extreme[0]) == 1.0F, "RANDOM_EXTREME real part");
    Expect(BitsFloat(extreme[1]) == FLT_MAX, "RANDOM_EXTREME imag part");

    const std::vector<uint32_t> value = MakeComplexWords("VALUE_NORM_N5", 1U, 1U);
    Expect(BitsFloat(value[0]) == -5.0F && BitsFloat(value[1]) == -5.0F, "VALUE_NORM_N5");
    const std::vector<uint32_t> exponent = MakeComplexWords("VALUE_NORM_1E4", 1U, 1U);
    Expect(BitsFloat(exponent[0]) == 10000.0F, "VALUE_NORM_1E4");
    const std::vector<uint32_t> negativeExponent = MakeComplexWords("VALUE_NORM_1EN3", 1U, 1U);
    Expect(std::fabs(BitsFloat(negativeExponent[0]) - 0.001F) < 1.0e-6F, "VALUE_NORM_1EN3");
    const std::vector<uint32_t> infinity = MakeComplexWords("VALUE_NORM_INF", 1U, 1U);
    Expect(std::isinf(BitsFloat(infinity[0])) && BitsFloat(infinity[0]) > 0.0F, "VALUE_NORM_INF");
    const std::vector<uint32_t> nan = MakeComplexWords("VALUE_NORM_NAN", 1U, 1U);
    Expect(std::isnan(BitsFloat(nan[0])), "VALUE_NORM_NAN");

    const std::vector<uint32_t> uniform = MakeComplexWords("RANDOM_NORM_5", 42U, 64U);
    const std::vector<uint32_t> uniformAgain = MakeComplexWords("RANDOM_NORM_5", 42U, 64U);
    Expect(uniform == uniformAgain, "RANDOM_NORM_5 must be reproducible for one seed");
    for (const uint32_t word : uniform) {
        Expect(std::isfinite(BitsFloat(word)) && std::fabs(BitsFloat(word)) <= 5.0F, "RANDOM_NORM_5 range");
    }

    const std::vector<uint32_t> gauss = MakeComplexWords("RANDOM_GAUSS_0_1", 42U, 64U);
    const std::vector<uint32_t> gaussAgain = MakeComplexWords("RANDOM_GAUSS_0_1", 42U, 64U);
    Expect(gauss == gaussAgain, "RANDOM_GAUSS_0_1 must be reproducible for one seed");
    Expect(gauss != uniform, "RANDOM_GAUSS_0_1 must not fall back to uniform data");

    const std::vector<uint32_t> nullPtr = MakeComplexWords("NULLPTR", 42U, 4U);
    for (const uint32_t word : nullPtr) {
        Expect(word == 0U, "NULLPTR data must be zero");
    }
    Expect(MakeComplexWords("RANDOM_NORM_5", 42U, 0U).empty(), "zero-length request returns an empty buffer");
}

} // namespace

int main()
{
    CheckCsvTokens();
    CheckUnknownTokensThrow();
    CheckKnownTokenData();
    if (failures != 0) {
        std::cerr << "ctrttp fill token failures=" << failures << '\n';
        return 1;
    }
    std::cout << "ctrttp fill token checks passed" << '\n';
    return 0;
}
"""
