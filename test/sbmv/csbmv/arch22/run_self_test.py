#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Validate the reproducible CSBMV CSV contract and optional test log."""

import argparse
import csv
import json
import logging
import re
import sys
from pathlib import Path


BOUNDARY_SIZES = {255, 256, 257, 511, 512, 513}
REQUIRED_COLUMNS = {
    "case_name",
    "description",
    "uplo",
    "n",
    "k",
    "alpha_fill",
    "a",
    "lda",
    "x",
    "incx",
    "beta_fill",
    "y",
    "incy",
    "expect_result",
    "random_seed",
}
LOGGER = logging.getLogger(__name__)


def read_cases(csv_path: Path):
    with csv_path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        missing = REQUIRED_COLUMNS.difference(reader.fieldnames or [])
        if missing:
            raise ValueError(f"missing CSV columns: {sorted(missing)}")
        return list(reader)


def inspect_log(log_path: Path):
    if log_path is None:
        return {"precision_records": 0, "nonfinite_failures": 0}
    text = log_path.read_text(encoding="utf-8", errors="replace")
    records = len(re.findall(r"matchedRatio\s*=|matchedRatio=", text))
    failures = len(re.findall(r"non-finite|\[\s*FAILED\s*\]", text, re.IGNORECASE))
    return {"precision_records": records, "nonfinite_failures": failures}


def configure_logging():
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=Path(__file__).with_name("csbmv_test.csv"))
    parser.add_argument("--log", type=Path, help="optional gtest log to inspect for precision records")
    parser.add_argument("--summary", type=Path, default=Path(__file__).with_name("summary.json"))
    parser.add_argument("--min-cases", type=int, default=1000)
    return parser.parse_args()


def load_cases(csv_path):
    try:
        return read_cases(csv_path), []
    except (OSError, ValueError, csv.Error) as error:
        return [], [str(error)]


def successful_shape_is_invalid(n, k, lda, incx, incy):
    return any((n < 0, k < 0, lda < k + 1, incx == 0, incy == 0))


def inspect_case(row):
    try:
        n = int(row["n"])
        k = int(row["k"])
        lda = int(row["lda"])
        incx = int(row["incx"])
        incy = int(row["incy"])
    except (KeyError, TypeError, ValueError) as error:
        return {"failures": [f"malformed case {row.get('case_name', '<unknown>')}: {error}"]}

    result = {
        "sizes": {n},
        "large_stride": 0,
        "success": 0,
        "invalid": 0,
        "failures": [],
    }
    status = row["expect_result"]
    if status == "SUCCESS":
        result["success"] = 1
        if successful_shape_is_invalid(n, k, lda, incx, incy):
            result["failures"].append(f"invalid successful shape: {row['case_name']}")
        elif n > 1:
            result["large_stride"] = int(abs(incx) >= 1000 or abs(incy) >= 1000)
    elif status == "INVALID_VALUE":
        result["invalid"] = 1
    else:
        result["failures"].append(f"unknown expected status: {row['case_name']}")
    return result


def inspect_cases(cases):
    metrics = {"sizes": set(), "large_stride": 0, "success": 0, "invalid": 0}
    failures = []
    for row in cases:
        result = inspect_case(row)
        metrics["sizes"].update(result.get("sizes", set()))
        metrics["large_stride"] += result.get("large_stride", 0)
        metrics["success"] += result.get("success", 0)
        metrics["invalid"] += result.get("invalid", 0)
        failures.extend(result.get("failures", []))
    return metrics, failures


def contract_failures(cases, metrics, minimum):
    failures = []
    if len(cases) < minimum:
        failures.append(f"case count {len(cases)} is below minimum {minimum}")
    missing = sorted(BOUNDARY_SIZES.difference(metrics["sizes"]))
    if missing:
        failures.append(f"missing boundary sizes: {missing}")
    if metrics["large_stride"] == 0:
        failures.append("missing successful large-stride cases")
    return failures


def precision_failures(log_path, precision):
    if log_path is None:
        return []
    failures = []
    if precision["precision_records"] == 0:
        failures.append("test log contains no matchedRatio precision records")
    if precision["nonfinite_failures"]:
        failures.append(f"test log contains {precision['nonfinite_failures']} failures/non-finite records")
    return failures


def make_summary(csv_path, cases, metrics, precision, failures):
    return {
        "csv": str(csv_path),
        "case_count": len(cases),
        "success_cases": metrics["success"],
        "invalid_cases": metrics["invalid"],
        "boundary_sizes": sorted(metrics["sizes"].intersection(BOUNDARY_SIZES)),
        "large_stride_cases": metrics["large_stride"],
        **precision,
        "failures": failures,
        "status": "PASS" if not failures else "FAIL",
    }


def write_summary(path, summary):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main():
    configure_logging()
    args = parse_args()
    cases, failures = load_cases(args.csv)
    metrics, case_failures = inspect_cases(cases)
    failures.extend(case_failures)
    failures.extend(contract_failures(cases, metrics, args.min_cases))
    precision = inspect_log(args.log)
    failures.extend(precision_failures(args.log, precision))
    summary = make_summary(args.csv, cases, metrics, precision, failures)
    write_summary(args.summary, summary)
    LOGGER.info("%s", json.dumps(summary, indent=2, sort_keys=True))
    return 0 if summary["status"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
