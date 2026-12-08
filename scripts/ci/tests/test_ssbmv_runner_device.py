# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Check that the ssbmv gate's --device reaches the BLAS test fixture."""

import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[3]


def load_module(name):
    path = ROOT / "test/sbmv/ssbmv/arch22" / (name + ".py")
    spec = importlib.util.spec_from_file_location("ssbmv_" + name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


SELFTEST = load_module("run_self_test")
MEMCHECK = load_module("run_memcheck")


class SsbmvRunnerDeviceTest(unittest.TestCase):
    def check_environment(self, env, device):
        expected = str(device) if device is not None else "0"
        self.assertEqual(env["BLAS_DEVICE_ID"], expected)
        self.assertEqual(env["ASCEND_DEVICE_ID"], expected)
        self.assertEqual(env["KEEP_ME"], "preserved")

    def test_accuracy_device_selection(self):
        for device in (1, None):
            with self.subTest(device=device):
                inherited = {"BLAS_DEVICE_ID": "0", "ASCEND_DEVICE_ID": "0", "KEEP_ME": "preserved"}
                completed = subprocess.CompletedProcess([], 0, "[  PASSED  ] 1 test.\n", "")
                with patch.dict(os.environ, inherited, clear=True), \
                        patch.object(SELFTEST.subprocess, "run", return_value=completed) as run:
                    SELFTEST.run_accuracy(Path("ssbmv_test"), device)
                self.check_environment(run.call_args.kwargs["env"], device)

    def test_memcheck_device_selection(self):
        for device in (1, None):
            with self.subTest(device=device):
                inherited = {"BLAS_DEVICE_ID": "0", "ASCEND_DEVICE_ID": "0", "KEEP_ME": "preserved"}
                argv = ["run_memcheck.py", "--binary", "ssbmv_test", "--filter", "*OneCase*"]
                if device is not None:
                    argv += ["--device", str(device)]

                def complete_memcheck(command, **kwargs):
                    log_arg = next(arg for arg in command if arg.startswith("--log-file="))
                    Path(log_arg.split("=", 1)[1]).write_text(
                        "Sanitizer finished on kernel\nNo error detected\n", encoding="utf-8")
                    return subprocess.CompletedProcess(command, 0, "[  PASSED  ] 1 test.\n", "")

                with patch.dict(os.environ, inherited, clear=True), patch.object(sys, "argv", argv), \
                        patch.object(Path, "is_file", return_value=True), \
                        patch.object(MEMCHECK, "find_sanitizer", return_value="mssanitizer"), \
                        patch.object(MEMCHECK.subprocess, "run", side_effect=complete_memcheck) as run:
                    self.assertEqual(MEMCHECK.main(), 0)
                self.check_environment(run.call_args.kwargs["env"], device)


if __name__ == "__main__":
    unittest.main()
