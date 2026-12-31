#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
KERNEL_DIR = REPO_ROOT / "blas/tpsv/arch22"
KERNEL_SRC = KERNEL_DIR / "stpsv_kernel.cpp"

DRIVER = r"""
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__)
#include <xmmintrin.h>
#include <pmmintrin.h>
#endif

#include "stpsv_diag_div.h"

namespace {

int CheckExactFinite(float num, float diag, const char* name) {
    const float got = StpsvArch22Detail::SafeDiagDiv(num, diag);
    const double ref = static_cast<double>(num) / static_cast<double>(diag);
    const float expected = static_cast<float>(ref);
    if (!std::isfinite(got)) {
        std::fprintf(stderr, "FAIL %s nonfinite: num=%g diag=%g got=%g exp=%g\n",
                     name, num, diag, got, expected);
        return 1;
    }
    if (ref == 0.0) {
        if (got != 0.0f) {
            std::fprintf(stderr, "FAIL %s zero: got=%g\n", name, got);
            return 1;
        }
        return 0;
    }
    const double absRef = std::fabs(ref);
    if (absRef < static_cast<double>(FLT_MIN)) {
        if (got != expected) {
            std::fprintf(stderr, "FAIL %s subnorm: num=%g diag=%g got=%g exp=%g\n",
                         name, num, diag, got, expected);
            return 1;
        }
        return 0;
    }
    if (std::fabs(static_cast<double>(got) - ref) >
        4.0 * std::numeric_limits<float>::epsilon() * absRef) {
        std::fprintf(stderr, "FAIL %s: num=%g diag=%g got=%g exp=%g\n",
                     name, num, diag, got, expected);
        return 1;
    }
    return 0;
}

int RunSuite() {
    int fails = 0;

    // Subnormal diagonals: naive num * (1.0f / diag) overflows 1/diag to Inf,
    // turning 0 / subnormal into NaN and subnormal / subnormal into +Inf.
    fails += CheckExactFinite(1.0e-40f, 1.0e-40f, "subnormal_same");
    fails += CheckExactFinite(2.0e-40f, -1.0e-40f, "subnormal_neg");
    fails += CheckExactFinite(0.0f, 1.0e-40f, "zero_over_subnormal");
    fails += CheckExactFinite(FLT_TRUE_MIN, FLT_TRUE_MIN, "true_min_same");
    fails += CheckExactFinite(0.0f, -FLT_TRUE_MIN, "zero_over_neg_true_min");

    // Huge diagonals: naive 1.0f / diag becomes subnormal (or 0 under FTZ).
    fails += CheckExactFinite(3.0e38f, 3.0e38f, "huge_same");
    fails += CheckExactFinite(-3.0e38f, 1.5e38f, "huge_ratio");
    fails += CheckExactFinite(FLT_MAX, FLT_MAX, "flt_max_same");
    fails += CheckExactFinite(1.0e38f, 3.4e38f, "huge_frac");

    // Normal range & tiny-quotient cases (pure relative tolerance catches false FTZ-to-0)
    fails += CheckExactFinite(7.5f, 2.5f, "normal_pos");
    fails += CheckExactFinite(-9.0f, 3.0f, "normal_neg");
    fails += CheckExactFinite(0.0f, 4.0f, "zero_over_normal");
    fails += CheckExactFinite(1.0e-30f, 1.0e5f, "tiny_normal_quot");
    fails += CheckExactFinite(1.0e-30f, 1.0e10f, "tiny_subnorm_quot");
    fails += CheckExactFinite(1.0e-38f, 1.0e38f, "legit_underflow_zero");

    // Explicit zero-diagonal IEEE-754 parity
    if (!std::isnan(StpsvArch22Detail::SafeDiagDiv(0.0f, 0.0f))) {
        std::fprintf(stderr, "FAIL zero_over_zero\n");
        ++fails;
    }
    if (!std::isnan(StpsvArch22Detail::SafeDiagDiv(std::numeric_limits<float>::quiet_NaN(), 0.0f))) {
        std::fprintf(stderr, "FAIL nan_over_zero\n");
        ++fails;
    }
    {
        const float posInf = StpsvArch22Detail::SafeDiagDiv(1.0f, 0.0f);
        const float negInf = StpsvArch22Detail::SafeDiagDiv(1.0f, -0.0f);
        const float negNeg = StpsvArch22Detail::SafeDiagDiv(-1.0f, -0.0f);
        if (!std::isinf(posInf) || std::signbit(posInf) ||
            !std::isinf(negInf) || !std::signbit(negInf) ||
            !std::isinf(negNeg) || std::signbit(negNeg)) {
            std::fprintf(stderr, "FAIL signed_zero_inf\n");
            ++fails;
        }
    }
    // Non-finite diagonal / numerator parity
    if (!std::isnan(StpsvArch22Detail::SafeDiagDiv(1.0f, std::numeric_limits<float>::quiet_NaN()))) {
        std::fprintf(stderr, "FAIL num_over_nan\n");
        ++fails;
    }
    if (StpsvArch22Detail::SafeDiagDiv(1.0f, std::numeric_limits<float>::infinity()) != 0.0f) {
        std::fprintf(stderr, "FAIL num_over_inf\n");
        ++fails;
    }

    // Randomized wide-exponent sweep
    uint32_t seed = 0x51A51234U;
    auto nextRand = [&seed]() -> uint32_t {
        seed = seed * 1664525U + 1013904223U;
        return seed;
    };
    for (int i = 0; i < 512; ++i) {
        const int expD = -140 + static_cast<int>(nextRand() % 267U);
        const int deltaE = -4 + static_cast<int>(nextRand() % 9U);
        const float mD = 1.0f + static_cast<float>(nextRand() & 0x7FFFFFU) / 8388608.0f;
        const float mN = 1.0f + static_cast<float>(nextRand() & 0x7FFFFFU) / 8388608.0f;
        const float sD = (nextRand() & 1U) ? -1.0f : 1.0f;
        const float sN = (nextRand() & 1U) ? -1.0f : 1.0f;
        const float d = std::ldexp(sD * mD, expD);
        const float n = std::ldexp(sN * mN, expD + deltaE);
        if (d == 0.0f || !std::isfinite(d) || !std::isfinite(n)) {
            continue;
        }
        fails += CheckExactFinite(n, d, "sweep");
    }

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__)
    // Under FTZ+DAZ, huge diagonals (> 2^126) and tiny normal quotients stay exact
    _MM_SET_FLUSH_ZERO_MODE(_MM_FLUSH_ZERO_ON);
    _MM_SET_DENORMALS_ZERO_MODE(_MM_DENORMALS_ZERO_ON);
    fails += CheckExactFinite(3.0e38f, 3.0e38f, "ftz_huge_same");
    fails += CheckExactFinite(-3.0e38f, 1.5e38f, "ftz_huge_ratio");
    fails += CheckExactFinite(FLT_MAX, FLT_MAX, "ftz_flt_max_same");
    fails += CheckExactFinite(1.0e-30f, 1.0e5f, "ftz_tiny_normal_quot");
#endif
    return fails;
}

}  // namespace

int main() {
    const int fails = RunSuite();
    if (fails != 0) {
        std::fprintf(stderr, "TOTAL FAILS=%d\n", fails);
        return 1;
    }
    return 0;
}
"""


class StpsvArch22DiagDivTest(unittest.TestCase):
    def test_diag_div_o0(self):
        self._run_case("-O0")

    def test_diag_div_o2(self):
        self._run_case("-O2")

    def test_kernel_uses_safe_diag_div(self):
        src = KERNEL_SRC.read_text(encoding="utf-8")
        self.assertIn("stpsv_diag_div.h", src)
        self.assertIn("StpsvArch22Detail::SafeDiagDiv", src)
        self.assertNotIn("DiagInv(", src)

    def _run_case(self, optimization):
        compiler = shutil.which("g++")
        if compiler is None:
            self.skipTest("g++ is required for host header tests")
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            src = tmp / "driver.cpp"
            exe = tmp / "driver"
            src.write_text(DRIVER, encoding="utf-8")
            comp = subprocess.run(
                [
                    compiler,
                    "-std=c++17",
                    optimization,
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    f"-I{KERNEL_DIR}",
                    str(src),
                    "-o",
                    str(exe),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(comp.returncode, 0, comp.stdout + comp.stderr)
            run = subprocess.run(
                [str(exe)], capture_output=True, text=True, check=False
            )
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)


if __name__ == "__main__":
    unittest.main()
