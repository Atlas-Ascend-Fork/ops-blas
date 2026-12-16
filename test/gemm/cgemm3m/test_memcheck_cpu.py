#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Check Cgemm3m memcheck verdicts using canned output, without a CANN installation or NPU."""

import importlib.util
from pathlib import Path
import unittest

spec = importlib.util.spec_from_file_location("cgemm3m_gate", Path(__file__).with_name("test_gate.py"))
test_gate = importlib.util.module_from_spec(spec)
spec.loader.exec_module(test_gate)

PACK = "cgemm3m_pack_kernel"
SELECT = "cgemm3m_select_kernel"
START = f"Start memcheck sanitizer on kernel {PACK}\n"
FINISH = f"Sanitizer finished on kernel {PACK}. No error detected.\n"


class MemcheckKernelPairingTest(unittest.TestCase):
    def audit(self, instrumentation, run_text=""):
        return test_gate.audit_memcheck(instrumentation, run_text)

    def test_single_clean_launch_passes(self):
        result = self.audit(START + FINISH)
        self.assertEqual(result, {"start_checks": 1, "clean_checks": 1})

    def test_repeated_clean_launches_pass(self):
        result = self.audit(START + START + FINISH + FINISH)
        self.assertEqual(result, {"start_checks": 2, "clean_checks": 2})

    def test_multiple_kernel_pairings_pass(self):
        result = self.audit(
            START + FINISH + f"Start memcheck sanitizer on kernel {SELECT}\n"
            + f"Sanitizer finished on kernel {SELECT}. No error detected.\n"
        )
        self.assertEqual(result, {"start_checks": 2, "clean_checks": 2})

    def test_device_log_with_quoted_signature(self):
        # Ascend950PR excerpt in docs/zh/develop/aclblasChemv_memcheck_evidence.md (upper_reg_tail).
        text = (
            '[mssanitizer] Start memcheck sanitizer on kernel "chemv_kernel(unsigned char*, unsigned char*, '
            'unsigned char*, ChemvTilingData)"\n'
            '[mssanitizer] Sanitizer finished on kernel "chemv_kernel(unsigned char*, unsigned char*, '
            'unsigned char*, ChemvTilingData)". No error detected.\n'
        )
        self.assertEqual(self.audit(text), {"start_checks": 1, "clean_checks": 1})

    def test_optional_period_and_spacing(self):
        result = self.audit(START + f"Sanitizer finished on kernel {PACK}   No error detected\n")
        self.assertEqual(result, {"start_checks": 1, "clean_checks": 1})

    def test_unparsed_pair_among_valid_records_fails(self):
        with self.assertRaises(RuntimeError):
            self.audit(START + FINISH + "Start memcheck\nNo error detected.\n")

    def test_different_kernel_completion_fails(self):
        with self.assertRaises(RuntimeError):
            self.audit(START + f"Sanitizer finished on kernel {SELECT}. No error detected.\n")

    def test_mismatched_repeated_completion_fails(self):
        with self.assertRaises(RuntimeError):
            self.audit(START + START + FINISH
                       + f"Sanitizer finished on kernel {SELECT}. No error detected.\n")

    def test_missing_repeated_completion_fails(self):
        with self.assertRaises(RuntimeError):
            self.audit(START + START + FINISH)

    def test_completion_without_start_fails(self):
        with self.assertRaises(RuntimeError):
            self.audit(FINISH)


if __name__ == "__main__":
    unittest.main()
