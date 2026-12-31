#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Host CSV/report regressions using synthetic timings, without running an NPU."""

import csv
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import strict_compare
import verify_performance as verifier


class OutputPathTest(unittest.TestCase):
    def test_offline_comparison_preserves_inputs(self):
        with tempfile.TemporaryDirectory() as folder:
            log = Path(folder) / "timing.log"
            baseline = Path(folder) / "gpu.csv"
            log.write_text("[STRICT_PERF] case=TC_PF_1001 n=8 incx=1 samples=100 average_us=10\n", encoding="utf-8")
            baseline.write_text("gpu_ms\n0.1\n", encoding="utf-8")
            alias = Path(folder) / "alias.csv"
            os.link(baseline, alias)
            for output in (log, baseline, alias):
                with self.subTest(output=output), self.assertRaisesRegex(ValueError, "distinct"):
                    strict_compare.compare_timings(log, baseline, output)

    def test_online_comparison_protects_baseline(self):
        with tempfile.TemporaryDirectory() as folder:
            baseline = Path(folder) / "gpu.csv"
            baseline.touch()
            args = mock.Mock(repo=Path(folder), baseline=baseline, output=baseline)
            parser = mock.Mock()
            parser.error.side_effect = ValueError
            with self.assertRaises(ValueError):
                verifier.validate_paths(parser, args)
            parser.error.assert_called_once_with("--output must be distinct from --baseline")


class DeviceSelectionTest(unittest.TestCase):
    def run_device_check(self, device, inherited, expected):
        with tempfile.TemporaryDirectory() as workspace:
            binary = Path(workspace) / "check_device.sh"
            binary.write_text(
                '#!/bin/sh\n[ "${BLAS_DEVICE_ID-unset}" = "' + expected + '" ]\n',
                encoding="utf-8",
            )
            binary.chmod(0o755)
            env = os.environ.copy()
            env.pop("BLAS_DEVICE_ID", None)
            if inherited is not None:
                env["BLAS_DEVICE_ID"] = inherited
            with mock.patch.dict(os.environ, env, clear=True):
                returncode, _ = verifier.run_gtest(binary, device, timeout=5, strict=True)
            self.assertEqual(returncode, 0)

    def test_explicit_device_reaches_test_process(self):
        self.run_device_check(device=1, inherited=None, expected="1")

    def test_explicit_device_overrides_inherited_device(self):
        self.run_device_check(device=1, inherited="2", expected="1")

    def test_omitted_device_preserves_inherited_device(self):
        self.run_device_check(device=None, inherited="2", expected="2")

    def test_omitted_device_preserves_compile_time_default(self):
        self.run_device_check(device=None, inherited=None, expected="unset")


class BaselineValidationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        repo = Path(__file__).resolve().parents[3]
        cls.cases = verifier.parse_perf_params(repo, "ascend950")

    def setUp(self):
        self.workspace = tempfile.TemporaryDirectory()
        self.addCleanup(self.workspace.cleanup)
        self.path = Path(self.workspace.name) / "gpu_baseline.csv"

    def write_baseline(self, overrides=None, count=None):
        values = overrides or {}
        cases = (
            self.cases
            if count is None
            else (
                self.cases[:count]
                if count <= len(self.cases)
                else self.cases + [self.cases[-1]]
            )
        )
        with self.path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=["case_name", "gpu_ms"])
            writer.writeheader()
            writer.writerows(
                {"case_name": case["case_name"], "gpu_ms": values.get(index, "0.1")}
                for index, case in enumerate(cases)
            )
        return self.path

    def test_pairs_named_baselines_after_reordering(self):
        path = self.write_baseline({0: "0.01", 1: "1.0"})
        lines = path.read_text(encoding="utf-8").splitlines()
        lines[1], lines[2] = lines[2], lines[1]
        for encoding in ("utf-8", "utf-8-sig"):
            path.write_text("\n".join(lines) + "\n", encoding=encoding)
            rows = verifier.load_baseline(path)
            self.assertEqual([row["gpu_ms"] for row in rows[:2]], ["0.01", "1.0"])

        path.write_text("\n".join(lines[:3]) + "\n", encoding="utf-8-sig")
        log = path.with_name("timings.log")
        log.write_text(
            "[STRICT_PERF] case=TC_PF_1001 n=4 incx=1 samples=100 average_us=1000\n"
            "[STRICT_PERF] case=TC_PF_1002 n=8 incx=1 samples=100 average_us=10\n",
            encoding="utf-8",
        )
        result = strict_compare.compare_timings(log, path, path.with_name("report.csv"))
        verdicts = {row["case_name"]: row["verdict"] for row in result}
        self.assertEqual(verdicts, {"TC_PF_1001": "FAIL", "TC_PF_1002": "PASS"})

    def test_rejects_invalid_baseline_names(self):
        for invalid in ("", "TC_PF_1002", "TC_PF_unknown"):
            with self.subTest(name=invalid):
                path = self.write_baseline()
                text = path.read_text(encoding="utf-8").replace("TC_PF_1001", invalid)
                path.write_text(text, encoding="utf-8")
                with self.assertRaises(ValueError):
                    verifier.load_baseline(path)

    def test_preserves_positional_baseline_without_case_name(self):
        self.path.write_text("gpu_ms\n" + "0.1\n" * len(self.cases), encoding="utf-8")
        self.assertEqual(len(verifier.load_baseline(self.path)), len(self.cases))

    def timings(self):
        return {
            case["case_name"]: {
                "n": int(case["n"]),
                "incx": int(case["incx"]),
                "warmup": 20,
                "samples": 100,
                "average_us": 100.0,
            }
            for case in self.cases
        }

    def test_accepts_finite_positive_millisecond_values(self):
        for value in ["0.1", "+0.1", " 0.2 ", "1e-6", "1e-200", "1e305"]:
            with self.subTest(gpu_ms=value):
                rows = verifier.load_baseline(self.write_baseline({0: value}))
                self.assertEqual(len(rows), 200)
                self.assertEqual(rows[0]["gpu_ms"], value)

    def test_complete_valid_csv_and_report(self):
        baseline = verifier.load_baseline(self.write_baseline())
        rows = verifier.collect_rows(self.cases, baseline, self.timings(), True)
        self.assertTrue(all(row["verdict"] == "PASS" for row in rows))
        self.assertTrue(all(row["ratio"] == "1.000000" for row in rows))
        output = Path(self.workspace.name) / "comparison.csv"
        verifier.write_rows(rows, output)
        with output.open(newline="") as stream:
            saved = list(csv.DictReader(stream))
        self.assertEqual(
            saved, [{key: str(value) for key, value in row.items()} for row in rows]
        )
        self.assertEqual(verifier.report(rows, output, 0, []), 0)

    def test_rejects_nonfinite_and_unit_conversion_overflow(self):
        for value in ["nan", "NaN", "inf", "+inf", "-inf", "1e309", "1e307"]:
            with self.subTest(gpu_ms=value):
                with self.assertRaises(ValueError):
                    verifier.load_baseline(self.write_baseline({0: value}))

    def test_rejects_nonpositive_and_underflowed_times(self):
        for value in ["0", "-0", "-1", "-1e-20", "1e-400"]:
            with self.subTest(gpu_ms=value):
                with self.assertRaises(ValueError):
                    verifier.load_baseline(self.write_baseline({0: value}))

    def test_checks_first_middle_and_last_rows(self):
        for index in [0, 99, 199]:
            with self.subTest(index=index):
                with self.assertRaisesRegex(ValueError, "gpu_ms"):
                    verifier.load_baseline(self.write_baseline({index: "nan"}))

    def test_rejects_empty_malformed_and_missing_cells(self):
        for value in ["", " ", "not-a-time"]:
            with self.subTest(gpu_ms=value):
                with self.assertRaises(ValueError):
                    verifier.load_baseline(self.write_baseline({0: value}))
        self.write_baseline()
        lines = self.path.read_text().splitlines()
        lines[-1] = self.cases[-1]["case_name"]
        self.path.write_text("\n".join(lines) + "\n")
        with self.subTest(missing_cell=True):
            with self.assertRaises(ValueError):
                verifier.load_baseline(self.path)
        with self.path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=["case_name"])
            writer.writeheader()
            writer.writerows({"case_name": case["case_name"]} for case in self.cases)
        with self.subTest(missing_column=True):
            with self.assertRaises(ValueError):
                verifier.load_baseline(self.path)

    def test_main_rejects_malformed_baseline_before_build(self):
        baseline = self.write_baseline({0: "not-a-time"})
        repo = Path(__file__).resolve().parents[3]
        argv = ["verify_performance.py", "--repo", str(repo), "--soc", "ascend950",
                "--baseline", str(baseline)]
        with mock.patch("sys.argv", argv), mock.patch.object(verifier, "build") as build, \
                mock.patch.object(verifier, "find_binary") as find_binary:
            self.assertEqual(verifier.main(), 1)
        build.assert_not_called()
        find_binary.assert_not_called()

    def test_preserves_exact_baseline_row_count(self):
        for count in [199, 201]:
            with self.subTest(rows=count):
                with self.assertRaises(ValueError):
                    verifier.load_baseline(self.write_baseline(count=count))

    def test_preserves_performance_threshold(self):
        for gpu_ms, expected in [("0.04", "PASS"), ("0.039", "FAIL")]:
            with self.subTest(gpu_ms=gpu_ms):
                baseline = verifier.load_baseline(
                    self.write_baseline({index: gpu_ms for index in range(200)})
                )
                rows = verifier.collect_rows(self.cases, baseline, self.timings(), True)
                self.assertTrue(all(row["verdict"] == expected for row in rows))
                code = verifier.report(rows, self.path, 0, [])
                self.assertEqual(code, 0 if expected == "PASS" else 1)


class StrictCompareCoverageTest(unittest.TestCase):
    def test_missing_final_baseline(self):
        with tempfile.TemporaryDirectory() as workspace:
            root = Path(workspace)
            log = root / "timings.txt"
            baseline = root / "baseline.csv"
            report = root / "out.csv"
            log.write_text(
                "[STRICT_PERF] case=TC_PF_1001 n=4 incx=1 samples=100 average_us=10\n"
                "[STRICT_PERF] case=TC_PF_1002 n=8 incx=1 samples=100 average_us=1000\n",
                encoding="utf-8",
            )
            baseline.write_text("gpu_ms\n0.1\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "TC_PF_1002"):
                strict_compare.compare_timings(log, baseline, report)
            self.assertFalse(report.exists())


if __name__ == "__main__":
    unittest.main()
