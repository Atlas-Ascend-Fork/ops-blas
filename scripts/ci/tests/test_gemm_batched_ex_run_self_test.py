# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Regression checks for the GemmBatchedEx self-test XML root-skipped, per-testcase error and env contract."""

import importlib.util
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[3]
SPEC = importlib.util.spec_from_file_location(
    "gemm_batched_ex_run_self_test_regression", ROOT / "test/gemm_batched_ex/arch22/run_self_test.py"
)
SELFTEST = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(SELFTEST)

ROWS = [{"case_name": "CaseA"}]
CONTRACT = ["CsvCaseCount", "SpecialValueComparison"]
EXPECTED_NAMES = ["CsvDriven/CaseA"] + CONTRACT


class GemmBatchedExSelfTestTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix="gemm_batched_ex_selftest_")
        self.xml = Path(self._tmp.name) / "gtest.xml"

    def tearDown(self):
        self._tmp.cleanup()

    def write_xml(self, root_extra=None, case_hook=None):
        attrib = {"tests": "3", "failures": "0", "errors": "0", "disabled": "0"}
        attrib.update(root_extra or {})
        root = ET.Element("testsuites", attrib)
        suite = ET.SubElement(root, "testsuite", name="AllTests")
        for name in EXPECTED_NAMES:
            case = ET.SubElement(
                suite,
                "testcase",
                classname="GemmBatchedExContract",
                name=name,
                status="run",
                result="completed",
            )
            if case_hook is not None:
                case_hook(name, case)
        ET.ElementTree(root).write(self.xml)

    def test_clean_xml_passes(self):
        self.write_xml()
        SELFTEST.validate_xml(self.xml, ROWS)

    def test_root_missing_skipped_passes(self):
        self.write_xml()
        self.assertNotIn("skipped", ET.parse(self.xml).getroot().attrib)
        SELFTEST.validate_xml(self.xml, ROWS)

    def test_case_error_is_rejected(self):
        self.write_xml(case_hook=lambda name, case: ET.SubElement(case, "error", message="boom"))
        with self.assertRaises(ValueError):
            SELFTEST.validate_xml(self.xml, ROWS)

    def test_case_not_run_is_rejected(self):
        self.write_xml(case_hook=lambda name, case: case.set("status", "notrun"))
        with self.assertRaises(ValueError):
            SELFTEST.validate_xml(self.xml, ROWS)

    def test_root_skipped_count_is_rejected(self):
        self.write_xml({"skipped": "1"})
        with self.assertRaises(ValueError):
            SELFTEST.validate_xml(self.xml, ROWS)

    def test_root_error_count_is_rejected(self):
        self.write_xml({"errors": "1"})
        with self.assertRaises(ValueError):
            SELFTEST.validate_xml(self.xml, ROWS)

    def test_root_disabled_count_is_rejected(self):
        self.write_xml({"disabled": "1"})
        with self.assertRaises(ValueError):
            SELFTEST.validate_xml(self.xml, ROWS)

    def test_root_failures_count_is_rejected(self):
        self.write_xml({"failures": "1"})
        with self.assertRaises(ValueError):
            SELFTEST.validate_xml(self.xml, ROWS)

    def test_invalid_root_count_is_rejected(self):
        self.write_xml({"errors": "not-a-number"})
        with self.assertRaises(ValueError):
            SELFTEST.validate_xml(self.xml, ROWS)

    def test_environment_removes_inherited_gtest_vars(self):
        inherited = {
            "GTEST_FILTER": "*GemmBatchedEx*",
            "GTEST_REPEAT": "3",
            "GTEST_TOTAL_SHARDS": "2",
            "GTEST_ALSO_RUN_DISABLED_TESTS": "1",
            "GTEST_OUTPUT": "xml:/tmp/x.xml",
            "GEMM_REFERENCE_CACHE": "1",
            "GEMM_OUTPUT_BLOB_POOL": "1",
            "GEMM_EXPECTED_CASES": "1",
            "KEEP_ME": "1",
        }
        with patch.dict(os.environ, inherited, clear=True):
            env = SELFTEST.build_environment()
        self.assertFalse([key for key in env if key.startswith("GTEST_")])
        self.assertEqual(env["KEEP_ME"], "1")


if __name__ == "__main__":
    unittest.main()
