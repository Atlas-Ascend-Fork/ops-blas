# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Exercise CSV case selection against real Git diffs, without device access."""

import os
import subprocess
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(os.environ.get(
    "RUN_EXAMPLE_SCRIPT", Path(__file__).resolve().parents[1] / "run_example.sh"
))


class CsvChangedCaseCommentTests(unittest.TestCase):
    def run_change(self, rows):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            script = root / "scripts/ci/run_example.sh"
            script.parent.mkdir(parents=True)
            script.write_bytes(SCRIPT.read_text(encoding="utf-8").encode("utf-8"))
            csv = root / "test/gemv_batched/arch35/gemv_batched_test.csv"
            csv.parent.mkdir(parents=True)
            csv.write_bytes(b"case_name,value\nold_case,0\n")
            (root / "build.sh").write_bytes(
                b'#!/bin/bash\nprintf "BUILD_ARGS=%s\n" "$*"\n'
                b'printf "BUILD_CASES=%s\n" "${BLAS_TEST_CASES:-}"\n'
            )

            def git(*args):
                subprocess.run(["git", *args], cwd=root, check=True,
                               capture_output=True, text=True, timeout=10)

            git("init", "-q")
            git("config", "user.name", "test")
            git("config", "user.email", "test@example.invalid")
            git("config", "core.autocrlf", "false")
            git("add", ".")
            git("commit", "-qm", "baseline")
            git("update-ref", "refs/remotes/origin/master", "HEAD")
            csv.write_bytes(("case_name,value\n" + rows).encode("utf-8"))
            git("add", "test")
            git("commit", "-qm", "change CSV")
            (root / "files.txt").write_bytes(b"test/gemv_batched/arch35/gemv_batched_test.csv\n")
            result = subprocess.run(
                [os.environ.get("BASH", "bash"), str(script), "files.txt", "ascend950"],
                cwd=root, env={**os.environ, "TARGET_BRANCH": "master",
                               "RUN_FLAGS": "--no-smoke", "RUNNER_NPU_COUNT": "1"},
                capture_output=True, text=True, timeout=30,
            )
            self.assertEqual(result.returncode, 0, result.stderr + result.stdout)
            return result.stdout

    def test_comment_and_whitespace_only_changes_keep_full_operator_fallback(self):
        for added in ("# section,notes\n", " \t# indented comment\n", " \t\n", "\t \r\n"):
            with self.subTest(added=added):
                output = self.run_change("old_case,0\n" + added)
                self.assertIn("BUILD_CASES=\n", output)
                self.assertIn("no changed cases parsed", output)
                self.assertIn("--ops=gemv_batched,blasLtMatmul", output)

    def test_mixed_changes_select_only_real_case_names(self):
        output = self.run_change(
            "# section,notes\n \t# indented comment\n \t\nold_case,1\nnew_case,2\n"
        )
        self.assertIn("BUILD_CASES=gemv_batched:old_case,new_case;\n", output)
        self.assertNotIn("no changed cases parsed", output)


if __name__ == "__main__":
    unittest.main()
