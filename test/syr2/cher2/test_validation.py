#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Host-only failure-injection tests for CSV and sanitizer-result validation."""

import csv
from pathlib import Path
import tempfile
import unittest
import xml.etree.ElementTree as ET

import run_memcheck
import verify_accuracy


class CsvIntegrityTest(unittest.TestCase):
    def check_rejected(self, mutate):
        rows = verify_accuracy.read_cases()
        fields = list(rows[0])
        mutate(rows)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cases.csv"
            with path.open("w", encoding="utf-8", newline="") as output:
                writer = csv.DictWriter(output, fieldnames=fields)
                writer.writeheader()
                writer.writerows(rows)
            with self.assertRaises(RuntimeError):
                verify_accuracy.expected_cases(path)

    def test_published_counts(self):
        rows = verify_accuracy.read_cases()
        self.assertEqual(len(rows), 1200)
        self.assertEqual(sum(row["case_name"].startswith("TC_PF_") for row in rows), 200)
        self.assertEqual(len(verify_accuracy.expected_cases(verify_accuracy.HERE / "arch35/cher2_test.csv")), 2233)

    def test_missing_accuracy_row(self):
        self.check_rejected(lambda rows: rows.pop(0))

    def test_duplicate_name(self):
        self.check_rejected(lambda rows: rows[1].update(case_name=rows[0]["case_name"]))

    def test_wrong_category_count(self):
        self.check_rejected(lambda rows: rows[0].update(case_name="TC_PF_9999"))

    def test_generated_name_collision(self):
        self.check_rejected(lambda rows: rows[0].update(case_name="TC_DIST_0"))

    def test_short_and_extra_fields(self):
        source = (verify_accuracy.HERE / "arch35/cher2_test.csv").read_text(encoding="utf-8-sig").splitlines()
        for replacement in (source[1].rsplit(",", 1)[0], source[1] + ",unexpected"):
            with self.subTest(row=replacement), tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "cases.csv"
                path.write_text("\n".join([source[0], replacement] + source[2:]) + "\n", encoding="utf-8")
                with self.assertRaises(RuntimeError):
                    verify_accuracy.read_cases(path)


class AccuracyRecordTest(unittest.TestCase):
    metrics = (
        "finite=10 matched=10 ratio=1 max_abs=0 cap=0.01 "
        "nonfinite=0 special_matched=0 mere=0 mare=0"
    )

    def read_log(self, text):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            (output / "accuracy.log").write_text(text, encoding="utf-8")
            return verify_accuracy.read_records(output, {"TC_L0_001", "NullHandle"})

    def read(self, imag):
        return self.read_log(
            "[CASE] case=TC_L0_001 n=4 alpha_real=1 alpha_imag=0 expected=0\n"
            f"[ACCURACY] case=TC_L0_001 part=real {self.metrics}\n"
            f"[ACCURACY] case=TC_L0_001 part=imag {imag}\n"
        )

    def test_missing_component_line(self):
        case = "[CASE] case=TC_L0_001 n=4 alpha_real=1 alpha_imag=0 expected=0\n"
        message = "Missing real/imaginary.*TC_L0_001"
        for present in ("real", "imag"):
            with self.subTest(present=present), self.assertRaisesRegex(RuntimeError, message):
                self.read_log(case + f"[ACCURACY] case=TC_L0_001 part={present} {self.metrics}\n")

    def test_truncated_accuracy_header(self):
        for line in ("[ACCURACY]", "[ACCURACY] part=real", "[ACCURACY] case=TC_L0_001", "[ACCURACY] case=x part="):
            with self.subTest(line=line):
                with self.assertRaises(RuntimeError) as error:
                    self.read_log(line)
                self.assertIn("Missing case or part", str(error.exception))
                self.assertIn(line, str(error.exception))

    def test_unexpected_accuracy_case(self):
        with self.assertRaisesRegex(RuntimeError, "Unexpected accuracy case: unknown"):
            self.read_log(f"[ACCURACY] case=unknown part=real {self.metrics}")

    def test_no_statistics_required_for_no_op_or_error(self):
        for n, alpha, expected in ((0, 1, 0), (4, 0, 0), (4, 1, 9)):
            with self.subTest(n=n, alpha=alpha, expected=expected):
                _, metrics = self.read_log(
                    f"[CASE] case=TC_L0_001 n={n} alpha_real={alpha} alpha_imag=0 expected={expected}\n"
                )
                self.assertEqual(metrics, {})

    def test_complete_component_metrics(self):
        params, metrics = self.read(self.metrics)
        row = verify_accuracy.make_result_row("TC_L0_001", params, metrics)
        self.assertEqual(row["real_ratio"], 1.0)
        self.assertEqual(row["imag_mare"], 0.0)

    def test_truncated_component(self):
        with self.assertRaisesRegex(RuntimeError, "TC_L0_001.*imag"):
            self.read("")

    def test_each_metric_is_required(self):
        fields = self.metrics.split()
        for field in fields:
            key = field.split("=")[0]
            with self.subTest(key=key), self.assertRaisesRegex(RuntimeError, "TC_L0_001.*imag.*" + key):
                self.read(" ".join(item for item in fields if item != field))


class MemcheckValidationTest(unittest.TestCase):
    @staticmethod
    def clean_log():
        lines = ["[  PASSED  ] 2 tests."]
        for kernel in ("cher2_kernel", "cher2_aiv_kernel"):
            lines.extend([
                "Start memcheck sanitizer on kernel " + kernel,
                "Sanitizer finished on kernel " + kernel + ". No error detected.",
            ])
        return "\n".join(lines)

    def check_result(self, text=None, count=2, status=None, returncode=0):
        with tempfile.TemporaryDirectory() as directory:
            xml = Path(directory) / "result.xml"
            suite = ET.Element("testsuite")
            for index in range(count):
                test = ET.SubElement(
                    suite, "testcase", name=str(index), status="run", result="completed"
                )
                if status:
                    ET.SubElement(test, status)
            ET.ElementTree(suite).write(xml)
            # check_group 现在消费 run_group 预先算好的 XML 判定结果（66851036），
            # 测试需按同一契约调用 check_xml，否则把 Path 当布尔值会恒为真。
            xml_clean = run_memcheck.check_xml(xml, 2, {"*"})
            result = run_memcheck.check_group(
                "unit", 2, {"cher2_kernel", "cher2_aiv_kernel"}, returncode,
                self.clean_log() if text is None else text, xml_clean,
            )
        return result["passed"]

    def test_clean_pair(self):
        self.assertTrue(self.check_result())

    def test_quoted_demangled_symbols(self):
        text = self.clean_log()
        for kernel in ("cher2_kernel", "cher2_aiv_kernel"):
            text = text.replace("kernel " + kernel, 'kernel "' + kernel + '(unsigned char*, Cher2TilingData)"')
        self.assertTrue(self.check_result(text=text))

    def test_missing_instrumentation_and_unpaired_records(self):
        clean = self.clean_log()
        cases = [
            "[  PASSED  ] 2 tests.",
            clean.replace("Start memcheck sanitizer on kernel cher2_aiv_kernel", ""),
            clean.replace("Sanitizer finished on kernel cher2_kernel. No error detected.", ""),
            clean.replace("cher2_aiv_kernel", "other_kernel"),
        ]
        for text in cases:
            with self.subTest(text=text):
                self.assertFalse(self.check_result(text=text))

    def test_failed_skipped_missing_and_warning(self):
        for status in ("failure", "skipped"):
            with self.subTest(status=status):
                self.assertFalse(self.check_result(status=status))
        self.assertFalse(self.check_result(count=1))
        self.assertFalse(self.check_result(returncode=1))
        self.assertFalse(self.check_result(text=self.clean_log() + "\nWARNING: memory error"))
        self.assertFalse(self.check_result(text=self.clean_log().replace("2 tests.", "1 tests.")))

    def test_fixed_group_sizes(self):
        groups = run_memcheck.test_groups()
        self.assertEqual([group[2] for group in groups], [27, 4])
        self.assertEqual(len(groups[0][1]), 27)


if __name__ == "__main__":
    unittest.main()
