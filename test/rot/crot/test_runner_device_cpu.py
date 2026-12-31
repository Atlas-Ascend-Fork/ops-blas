#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Check runner device selection without a CANN installation or NPU."""

import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import unittest
from unittest import mock


def load_runner(name):
    path = Path(__file__).with_name(name + ".py")
    spec = importlib.util.spec_from_file_location("crot_" + name, path)
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    return runner


run_memcheck = load_runner("run_memcheck")
run_self_test = load_runner("run_self_test")


class RunnerDeviceTest(unittest.TestCase):
    def test_explicit_empty_performance_case_is_rejected(self):
        path = Path(__file__).parent / "arch22/verify_performance.py"
        spec = importlib.util.spec_from_file_location("crot_performance", path)
        perf = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(perf)
        argv = [str(path), "--binary", "unused", "--output", "unused"]
        with mock.patch.object(sys, "argv", argv):
            _, rows = perf.parse_arguments()
            self.assertTrue(rows)
            self.assertEqual(rows, perf.load_baselines())
        result = subprocess.run(
            [sys.executable, *argv, "--case", ""], capture_output=True, text=True, check=False
        )
        self.assertEqual(result.returncode, 2)
        self.assertIn("Unknown performance case", result.stderr)

    def child_environment(self, runner, arguments, inherited):
        result = subprocess.CompletedProcess([], 0, stdout="")
        checked = (0, []) if runner is run_self_test else []
        with mock.patch.object(sys, "argv", [runner.__file__, *arguments]), \
                mock.patch.dict(os.environ, inherited, clear=True), \
                mock.patch.object(runner, "find_binary", return_value=Path("crot_test")), \
                mock.patch.object(run_self_test, "check_csv", return_value=({}, [], [])), \
                mock.patch.object(run_memcheck, "find_tool", return_value=None), \
                mock.patch.object(runner, "check_run", return_value=checked), \
                mock.patch.object(runner, "write_summary"), \
                mock.patch.object(runner, "report"), \
                mock.patch.object(runner, "run_binary", return_value=result) as run:
            self.assertEqual(runner.main(), 0)
        run.assert_called_once()
        return run.call_args.args[2]

    def test_explicit_device_reaches_child(self):
        for runner in (run_self_test, run_memcheck):
            with self.subTest(runner=runner.__name__):
                env = self.child_environment(runner, ["--device", "1"], {})
                self.assertEqual(env.get("BLAS_DEVICE_ID"), "1")

    def test_explicit_device_overrides_inherited_device(self):
        for runner in (run_self_test, run_memcheck):
            with self.subTest(runner=runner.__name__):
                env = self.child_environment(runner, ["--device", "1"], {"BLAS_DEVICE_ID": "2"})
                self.assertEqual(env.get("BLAS_DEVICE_ID"), "1")

    def test_omitted_device_preserves_inherited_device(self):
        for runner in (run_self_test, run_memcheck):
            with self.subTest(runner=runner.__name__):
                env = self.child_environment(runner, [], {"BLAS_DEVICE_ID": "2"})
                self.assertEqual(env.get("BLAS_DEVICE_ID"), "2")

    def test_omitted_device_preserves_compile_time_default(self):
        for runner in (run_self_test, run_memcheck):
            with self.subTest(runner=runner.__name__):
                env = self.child_environment(runner, [], {"ASCEND_DEVICE_ID": "3"})
                self.assertNotIn("BLAS_DEVICE_ID", env)
                self.assertEqual(env["ASCEND_DEVICE_ID"], "3")


if __name__ == "__main__":
    unittest.main()
