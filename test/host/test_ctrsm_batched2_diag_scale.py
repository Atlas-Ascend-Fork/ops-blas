# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCALE_HEADER = (
    ROOT / "experimental/aclblasCtrsmBatched2/op_kernel/ctrsm_batched_diag_scale.h"
)
SOLVER_HEADER = (
    ROOT
    / "experimental/aclblasCtrsmBatched2/op_kernel/ctrsm_batched_kernel_aiv_solver.h"
)

DRIVER = r"""
#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdio>
#include <limits>
#include <random>

#include "ctrsm_batched_diag_scale.h"

static void ApplyDiagPlan(float aRe, float aIm, float bRe, float bIm, float& outRe, float& outIm)
{
    const CtrsmDiagReciprocalPlan plan = CtrsmBuildDiagReciprocalPlan(aRe, aIm);
    if (plan.preScale != 1.0f) {
        bRe *= plan.preScale;
        bIm *= plan.preScale;
    }
    float r = bRe * plan.invRe + bIm * (-plan.invIm);
    float i = bIm * plan.invRe + (-bRe) * (-plan.invIm);
    if (plan.needPostScale) {
        r *= plan.postScale1;
        i *= plan.postScale1;
        if (plan.postScale2 != 1.0f) {
            r *= plan.postScale2;
            i *= plan.postScale2;
        }
    }
    outRe = r;
    outIm = i;
}

static bool CloseEnough(float outR, float outI, float expR, float expI, double rtol, double atol)
{
    if (!std::isfinite(outR) || !std::isfinite(outI)) {
        return false;
    }
    const double err = std::hypot(static_cast<double>(outR) - expR, static_cast<double>(outI) - expI);
    const double mag = std::hypot(static_cast<double>(expR), static_cast<double>(expI));
    return err <= atol + rtol * mag;
}

static int CheckCase(const char* name, float aRe, float aIm, float bRe, float bIm)
{
    float outR = 0.0f;
    float outI = 0.0f;
    ApplyDiagPlan(aRe, aIm, bRe, bIm, outR, outI);
    const std::complex<double> ref = std::complex<double>(bRe, bIm) / std::complex<double>(aRe, aIm);
    const float expR = static_cast<float>(ref.real());
    const float expI = static_cast<float>(ref.imag());
    if (!CloseEnough(outR, outI, expR, expI, 1e-6, 1e-44)) {
        std::fprintf(stderr, "FAIL %s: got=(%g,%g) exp=(%g,%g)\n", name, outR, outI, expR, expI);
        return 1;
    }
    return 0;
}

int main()
{
    int failures = 0;
    failures += CheckCase("basic", 1.0f, 2.0f, 3.0f, -4.0f);
    failures += CheckCase("large_1e25", 1e25f, 2e25f, 5e24f, 1e24f);
    failures += CheckCase("huge_3e38", 3e38f, 3e38f, 3e38f, 0.0f);
    failures += CheckCase("huge_flt_max_pair", 3.4e38f, 1.4e38f, 3.4e38f, 3.4e38f);
    failures += CheckCase("unit_over_3e38", 3e38f, 3e38f, 1.0f, 0.0f);
    failures += CheckCase("small_1e-25", 1e-25f, 2e-25f, 5e-26f, 1e-26f);
    failures += CheckCase("small_1e-35", 2e-35f, -1e-35f, 1e-35f, 2e-35f);
    failures += CheckCase("subnorm_1e-40", 2e-40f, 1e-40f, 1e-40f, 2e-40f);
    failures += CheckCase("subnorm_over_normal", 2.0f, 1.0f, 1e-40f, 2e-40f);
    failures += CheckCase("tiny_over_subnorm", 1e-40f, 2e-40f, 1e-10f, -2e-10f);

    std::mt19937 rng(20261221u);
    std::uniform_real_distribution<float> mant(-2.0f, 2.0f);
    std::uniform_int_distribution<int> expDist(-135, 126);
    for (int k = 0; k < 1024; ++k) {
        const int ea = expDist(rng);
        const int eb = std::max(-135, std::min(126, ea + (k % 7) - 3));
        float aRe = std::ldexp(mant(rng), ea);
        float aIm = std::ldexp(mant(rng), ea);
        if (aRe == 0.0f && aIm == 0.0f) {
            aRe = std::ldexp(1.0f, ea);
        }
        const float bRe = std::ldexp(mant(rng), eb);
        const float bIm = std::ldexp(mant(rng), eb);
        failures += CheckCase("random", aRe, aIm, bRe, bIm);
    }

    float zR = 0.0f;
    float zI = 0.0f;
    ApplyDiagPlan(0.0f, 0.0f, 1.0f, 2.0f, zR, zI);
    if (!std::isnan(zR) || !std::isnan(zI)) {
        std::fprintf(stderr, "FAIL zero_diag: got=(%g,%g)\n", zR, zI);
        ++failures;
    }
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    ApplyDiagPlan(qnan, 1.0f, 1.0f, 2.0f, zR, zI);
    if (!std::isnan(zR) || !std::isnan(zI)) {
        std::fprintf(stderr, "FAIL nan_diag: got=(%g,%g)\n", zR, zI);
        ++failures;
    }
    return failures == 0 ? 0 : 1;
}
"""


@pytest.mark.parametrize("optimization", ["-O0", "-O2"])
def test_ctrsm_batched2_scaled_diag_div(optimization, tmp_path):
    cxx = shutil.which("g++")
    assert cxx is not None, "g++ is required for host unit test"
    src = tmp_path / "driver.cpp"
    exe = tmp_path / "driver"
    src.write_text(DRIVER, encoding="utf-8")
    comp = subprocess.run(
        [
            cxx,
            "-std=c++17",
            optimization,
            "-Wall",
            "-Wextra",
            "-Werror",
            f"-I{SCALE_HEADER.parent}",
            str(src),
            "-o",
            str(exe),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert comp.returncode == 0, comp.stdout + comp.stderr
    run = subprocess.run([str(exe)], capture_output=True, text=True, check=False)
    assert run.returncode == 0, run.stdout + run.stderr


def test_ctrsm_batched2_solver_uses_scaled_diag_plan():
    src = SOLVER_HEADER.read_text(encoding="utf-8")
    assert "ctrsm_batched_diag_scale.h" in src
    assert "CtrsmBuildDiagReciprocalPlan" in src
    assert "float denom = aRe * aRe + aIm * aIm;" not in src
