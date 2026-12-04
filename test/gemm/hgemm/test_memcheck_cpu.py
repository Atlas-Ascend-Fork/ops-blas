#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Check memcheck verdicts using canned output, without a CANN installation or NPU."""

import importlib.util
from pathlib import Path
import subprocess
import unittest
from unittest import mock

spec = importlib.util.spec_from_file_location("hgemm_memcheck", Path(__file__).with_name("run_memcheck.py"))
run_memcheck = importlib.util.module_from_spec(spec)
spec.loader.exec_module(run_memcheck)

KERNEL = 'hgemm_kernel_fp16'
START = f'Start memcheck sanitizer on kernel {KERNEL}\n'
FINISH = f'Sanitizer finished on kernel {KERNEL}. No error detected.\n'


class MemcheckKernelCountTest(unittest.TestCase):
    def run_output(self, instrumentation, expected_pass=1):
        output = f'[  PASSED  ] {expected_pass} tests.\n' + instrumentation
        result = subprocess.CompletedProcess([], 0, stdout=output, stderr='')
        with mock.patch.object(run_memcheck.subprocess, 'run', return_value=result):
            return run_memcheck.run_pattern('mssanitizer', Path('hgemm_test'), '*', expected_pass, {})

    def test_single_clean_launch_preserves_summary(self):
        result = self.run_output(START + FINISH)
        self.assertEqual(result, dict(passed=True, returncode=0, reported_tests=['1'],
                                      kernels=[KERNEL], diagnostics=[]))

    def test_repeated_clean_launches_pass(self):
        result = self.run_output(START + FINISH + START + FINISH, expected_pass=2)
        self.assertTrue(result['passed'])
        self.assertEqual(result['kernels'], [KERNEL])

    def test_different_kernel_completion_fails(self):
        finish = 'Sanitizer finished on kernel hgemm_scale_kernel_fp16. No error detected.\n'
        self.assertFalse(self.run_output(START + finish)['passed'])

    def test_missing_repeated_completion_fails(self):
        self.assertFalse(self.run_output(START + START + FINISH)['passed'])

    def test_missing_completion_fails(self):
        self.assertFalse(self.run_output(START)['passed'])

    def test_validation_only_cases_need_no_kernel_records(self):
        result = self.run_output('', expected_pass=20)
        self.assertTrue(result['passed'])
        self.assertEqual(result['kernels'], [])


if __name__ == '__main__':
    unittest.main()
