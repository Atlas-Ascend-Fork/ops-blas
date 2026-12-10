# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""冒烟形状上限（BLAS_SMOKE_MAX_GFLOP）：巨型形状正例剔除、负例保留、env 可调可关。"""

import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]


class TestSmokeShapeCap(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temporary.cleanup)
        cls.root = Path(cls.temporary.name)
        cls.script = cls.root / "scripts/ci/smoke_sample.py"
        cls.script.parent.mkdir(parents=True)
        shutil.copyfile(ROOT / "scripts/ci/smoke_sample.py", cls.script)

    def write_csv(self, rows, sub="gemmlike", soc="arch22"):
        path = self.root / f"test/{sub}/{soc}/{sub}_test.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        header = ["case_name,n,k,batchCount"] if sub == "herklike" else ["case_name,expect_result,m,n,k,batchCount"]
        lines = header + rows
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return path

    def run_sampler(self, op="gemmlike", env_value=None):
        env = dict(os.environ)
        if env_value is None:
            env.pop("BLAS_SMOKE_MAX_GFLOP", None)
        else:
            env["BLAS_SMOKE_MAX_GFLOP"] = env_value
        return subprocess.run(
            [sys.executable, str(self.script), "arch22", op],
            capture_output=True, text=True, timeout=10, env=env,
        )

    def test_oversized_positives_dropped_and_negatives_kept(self):
        self.write_csv([
            "TC_MN_001,SUCCESS,128,128,128,1",            # 2*128^3 = 4.2M FLOP, 保留
            "TC_MN_061,SUCCESS,4095,4095,4095,1",         # ~137 GFLOP, 剔除
            "TC_NEG_001,INVALID_VALUE,4095,4095,4095,1",  # 负例保留
        ])
        result = self.run_sampler()
        self.assertEqual(result.returncode, 0, result.stderr)
        picked = result.stdout.rstrip(";").split(":", 1)[1].split(",")
        self.assertIn("TC_MN_001", picked)
        self.assertIn("TC_NEG_001", picked)
        self.assertNotIn("TC_MN_061", picked)
        self.assertIn("drop gemmlike/TC_MN_061", result.stderr)

    def test_herk_family_nk_columns_estimated(self):
        self.write_csv([
            "TC_SQ_001,256,64,1",     # 4*256^2*64 ≈ 0.017 GFLOP, 保留
            "TC_SQ_054,2048,2048,1",  # 4*2048^3 ≈ 34 GFLOP, 剔除
        ], sub="herklike")
        result = self.run_sampler(op="herklike")
        self.assertEqual(result.returncode, 0, result.stderr)
        picked = result.stdout.rstrip(";").split(":", 1)[1].split(",")
        self.assertIn("TC_SQ_001", picked)
        self.assertNotIn("TC_SQ_054", picked)

    def test_no_shape_columns_untouched(self):
        path = self.root / "test/plain/arch22/plain_test.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            "case_name,expect_result,n\nTC_A_001,SUCCESS,1048576\nTC_B_001,SUCCESS,8\n",
            encoding="utf-8",
        )
        result = self.run_sampler(op="plain")
        self.assertEqual(result.returncode, 0, result.stderr)
        picked = result.stdout.rstrip(";").split(":", 1)[1].split(",")
        self.assertEqual(picked, ["TC_A_001", "TC_B_001"])

    def test_env_zero_disables_cap(self):
        self.write_csv(["TC_MN_061,SUCCESS,4095,4095,4095,1"])
        result = self.run_sampler(env_value="0")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout, "gemmlike:TC_MN_061;")
        self.assertEqual(result.stderr, "")

    def test_env_override_tightens_cap(self):
        self.write_csv([
            "TC_A_001,SUCCESS,512,512,512,1",  # ~0.27 GFLOP
            "TC_B_001,SUCCESS,2048,2048,2048,1",  # ~17 GFLOP
        ])
        result = self.run_sampler(env_value="0.1")
        picked = result.stdout.rstrip(";").split(":", 1)[1].split(",")
        self.assertIn("TC_A_001", picked)
        self.assertNotIn("TC_B_001", picked)

    def test_all_positives_over_cap_keeps_smallest(self):
        self.write_csv([
            "TC_BIG_002,SUCCESS,8192,8192,8192,1",  # ~1.1 TFLOP
            "TC_BIG_001,SUCCESS,4095,4095,4095,1",  # ~137 GFLOP（最小的正例）
        ])
        result = self.run_sampler()
        self.assertEqual(result.returncode, 0, result.stderr)
        picked = result.stdout.rstrip(";").split(":", 1)[1].split(",")
        self.assertEqual(picked, ["TC_BIG_001"])
        self.assertIn("keep smallest gemmlike/TC_BIG_001", result.stderr)

    def test_all_positives_over_cap_with_negatives_still_keeps_smallest(self):
        # picked 非空（含负例）时，"正例全被剔除"的兜底同样要触发，否则该算子
        # 冒烟只剩负例、没有任何正确性用例
        self.write_csv([
            "TC_BIG_001,SUCCESS,4095,4095,4095,1",       # 正例，超上限
            "TC_BIG_002,SUCCESS,8192,8192,8192,1",       # 正例，超上限
            "TC_NEG_001,INVALID_VALUE,8,8,8,1",          # 负例，保留
        ])
        result = self.run_sampler()
        self.assertEqual(result.returncode, 0, result.stderr)
        picked = result.stdout.rstrip(";").split(":", 1)[1].split(",")
        self.assertIn("TC_NEG_001", picked)
        self.assertIn("TC_BIG_001", picked)
        self.assertNotIn("TC_BIG_002", picked)
        self.assertIn("keep smallest gemmlike/TC_BIG_001", result.stderr)


if __name__ == "__main__":
    unittest.main()
