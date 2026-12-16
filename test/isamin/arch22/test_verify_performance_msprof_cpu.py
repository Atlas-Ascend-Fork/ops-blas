#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import verify_performance_msprof as verifier


class BaselineValidationTest(unittest.TestCase):
    def test_accepts_official_baseline(self):
        _, baseline = verifier.load_cases()
        self.assertEqual(len(baseline), verifier.EXPECTED_CASES)

    def test_rejects_nonfinite_gpu_duration_in_microseconds(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        (root / "isamin_test.csv").write_text(
            "case_name,n,incx\nTC_PF_1001,128,1\n", encoding="utf-8"
        )
        with mock.patch.multiple(verifier, HERE=root, EXPECTED_CASES=1):
            for gpu_ms in ("inf", "nan", "1e308"):
                (root / "gpu_baseline.csv").write_text(
                    f"id,n,incx,gpu_ms\nbase-001,128,1,{gpu_ms}\n", encoding="utf-8"
                )
                with self.subTest(gpu_ms=gpu_ms), self.assertRaisesRegex(RuntimeError, "TC_PF_1001"):
                    verifier.load_cases()


class CaseFileTest(unittest.TestCase):
    def test_bom_keeps_requested_order(self):
        rows, baseline = verifier.load_cases()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cases.txt"
            path.write_text(
                f"{rows[1]['case_name']}\n{rows[0]['case_name']}\n", encoding="utf-8-sig"
            )
            selection, start, mode = verifier.select_cases(
                SimpleNamespace(case_file=path), rows, baseline
            )
            self.assertEqual(selection, [(1, rows[1], baseline[1]), (0, rows[0], baseline[0])])
            self.assertEqual((start, mode), (0, "case_file"))

    def test_blank_list_reports_case_file(self):
        rows, baseline = verifier.load_cases()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cases.txt"
            path.write_text(" \n\t\n", encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "Empty --case-file"):
                verifier.select_cases(SimpleNamespace(case_file=path), rows, baseline)


if __name__ == "__main__":
    unittest.main()
