# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import argparse
import importlib.util
import sys
import unittest
from pathlib import Path
from unittest import mock

SCRIPT = Path(__file__).resolve().parents[1] / "build_reference_blas.py"
SPEC = importlib.util.spec_from_file_location("build_reference_blas", SCRIPT)
BUILDER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(BUILDER)


class ReferenceBlasJobsTest(unittest.TestCase):
    @mock.patch.object(
        BUILDER,
        "executable_path",
        side_effect=AssertionError("unexpected toolchain probe"),
    )
    def test_prepare_toolchain_rejects_nonpositive_jobs_before_probing(self, probe):
        for jobs in (0, -3):
            args = argparse.Namespace(jobs=jobs, cc="gcc", fc="flang")
            with (
                self.subTest(jobs=jobs),
                self.assertRaisesRegex(RuntimeError, "positive --jobs"),
            ):
                BUILDER.prepare_toolchain(args)
        probe.assert_not_called()

    def test_default_jobs_runs_the_argument_validator(self):
        command = [str(SCRIPT), "--archive", "unused.tar.gz"]
        with (
            mock.patch.object(sys, "argv", command),
            mock.patch.object(
                BUILDER, "positive_jobs", wraps=BUILDER.positive_jobs
            ) as validate,
        ):
            args = BUILDER.parse_args()

        validate.assert_called_once()
        self.assertIs(type(args.jobs), int)
        self.assertEqual(args.jobs, 8)
