# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Check completion markers in the real CgemvBatched memcheck gate on CPU."""

import importlib.util
from pathlib import Path
import subprocess
import unittest
from unittest.mock import patch


SPEC = importlib.util.spec_from_file_location("cgemv_memcheck_under_test", Path(__file__).with_name("run_memcheck.py"))
MEMCHECK = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MEMCHECK)
GTEST = ("[ RUN      ] CgemvBatched/CgemvBatchedTest.CsvDriven/TC_L0_001\n"
         "[       OK ] CgemvBatched/CgemvBatchedTest.CsvDriven/TC_L0_001 (1 ms)\n")
CLEAN = "No error detected.\n"


class CgemvMemcheckResultTest(unittest.TestCase):
    def test_requires_a_completed_clean_result(self):
        cases = (
            ("missing_marker", 0, GTEST, False),
            ("clean", 0, GTEST + CLEAN, True),
            ("lowercase_clean", 0, GTEST + CLEAN.lower(), True),
            ("error", 0, GTEST + CLEAN + "ERROR: invalid access\n", False),
            ("summary", 0, GTEST + CLEAN + "SUMMARY: memory error\n", False),
            ("no_cases", 0, CLEAN, False),
            ("nonzero_exit", 1, GTEST + CLEAN, False),
        )
        for name, returncode, output, expected in cases:
            with self.subTest(name=name):
                passed, _, result = MEMCHECK.classify_group(returncode, output)
                self.assertEqual(passed, expected, result)

    def test_run_groups_preserves_explicit_skip_tool(self):
        for skip_tool in (False, True):
            with self.subTest(skip_tool=skip_tool):
                completed = subprocess.CompletedProcess([], 0, stdout=GTEST)
                with patch.object(MEMCHECK.common.subprocess, "run", return_value=completed) as run:
                    results, started, passed = MEMCHECK.run_groups(
                        "/build/cgemv_batched_test", ["contract"], "mssanitizer", skip_tool, [])
                self.assertEqual(passed, skip_tool)
                self.assertEqual(started, {"contract"})
                self.assertFalse(results["contract"]["clean_marker_seen"])
                self.assertEqual(run.call_args.args[0][0],
                                 "/build/cgemv_batched_test" if skip_tool else "mssanitizer")


if __name__ == "__main__":
    unittest.main()
