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

"""Run a CSBMV test under an external memcheck command and write a summary."""

import argparse
import json
import logging
import re
import subprocess
import sys
from pathlib import Path


LOGGER = logging.getLogger(__name__)


def configure_logging():
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log", type=Path, help="inspect an existing memcheck log")
    parser.add_argument("--summary", type=Path, default=Path(__file__).with_name("memcheck_summary.json"))
    parser.add_argument("command", nargs=argparse.REMAINDER, help="command to run after --")
    return parser, parser.parse_args()


def load_output(args):
    if args.log is not None:
        return 0, args.log.read_text(encoding="utf-8", errors="replace")

    command = args.command[1:] if args.command and args.command[0] == "--" else args.command
    completed = subprocess.run(command, check=False, capture_output=True, text=True)
    return completed.returncode, completed.stdout + completed.stderr


def find_diagnostics(text):
    return [line for line in text.splitlines() if re.search(r"\b(?:WARNING|ERROR)\b", line, re.IGNORECASE)]


def make_summary(return_code, findings):
    return {
        "status": "PASS" if return_code == 0 and not findings else "FAIL",
        "command_exit_code": return_code,
        "warning_or_error_count": len(findings),
        "findings": findings,
    }


def write_summary(path, summary):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main():
    configure_logging()
    parser, args = parse_args()

    if args.log is None and not args.command:
        parser.error("provide --log or a command after --")

    return_code, text = load_output(args)
    summary = make_summary(return_code, find_diagnostics(text))
    write_summary(args.summary, summary)
    LOGGER.info("%s", json.dumps(summary, indent=2, sort_keys=True))
    return 0 if summary["status"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
