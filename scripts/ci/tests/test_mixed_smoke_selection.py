# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Exercise CI selection through the real shell scripts and smoke sampler, without CANN."""

import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[3]
OPS = ("ctrsv", "strsv", "blasLtMatmul")
CSV_PATH = "test/trsv/strsv/arch22/strsv_test.csv"
KERNEL_PATH = "blas/trsv/arch22/strsv_kernel.cpp"


class MixedSmokeSelectionTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        for name in ("build.sh", "scripts/ci/run_example.sh", "scripts/ci/smoke_sample.py"):
            target = self.root / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / name, target)
        self.create_build_stubs()
        self.env = {
            **os.environ, "PATH": str(self.root / "bin") + os.pathsep + os.environ["PATH"],
            "ASCEND_HOME_PATH": str(self.root / "cann"), "ASC_DIR": "",
            "CHEMV_NETLIB_CONFIG": "", "BLAS_TEST_CASES": "", "RUNNER_NPU_COUNT": "1",
            "RUN_FLAGS": "", "TARGET_BRANCH": "master",
            "GIT_CONFIG_NOSYSTEM": "1", "GIT_CONFIG_GLOBAL": os.devnull,
        }
        self.create_pr_fixture()

    def create_build_stubs(self):
        # Only device discovery, compilation, and test binaries are replaced.
        # The real git diff, family expansion, and CSV sampling run end to end.
        (self.root / "scripts/select_device.py").write_text("print(0)\n", encoding="utf-8")
        bin_dir = self.root / "bin"
        bin_dir.mkdir()
        cmake = bin_dir / "cmake"
        cmake.write_text('''#!/bin/bash
if [ "$1" = "--build" ]; then
    for op in ctrsv strsv blasLtMatmul; do
        directory="$op"
        [ "$op" = blasLtMatmul ] && directory=lt_matmul
        mkdir -p "$BASE_PATH/build/test/$directory"
        runner="$BASE_PATH/build/test/$directory/${op}_test"
        cat > "$runner" <<'RUNNER'
#!/bin/bash
printf '%s\\n' "${BLAS_TEST_CASES:-}" > "$0.cases"
RUNNER
        chmod +x "$runner"
    done
fi
''', encoding="utf-8")
        cmake.chmod(0o755)

    def create_pr_fixture(self):
        for op in OPS:
            directory = self.root / "test" / (f"trsv/{op}" if op != "blasLtMatmul" else "lt_matmul")
            (directory / "arch22").mkdir(parents=True)
            (directory / "CMakeLists.txt").touch()
            rows = [f"case_{i:03d},SUCCESS,baseline\n" for i in range(16)]
            rows += [f"negative_{i:03d},INVALID_VALUE,boundary\n" for i in range(16)]
            if op == "blasLtMatmul":
                rows += ["matmul_arch22,SUCCESS,arch22 only\n",
                         "TC_PF_001,SUCCESS,large\n", "TC_PF_002,SUCCESS,large\n"]
            (directory / "arch22" / f"{op}_test.csv").write_text(
                "case_name,expect_result,description\n" + "".join(rows), encoding="utf-8"
            )
        other = self.root / "test/blasLtMatmul/arch35/blasLtMatmul_test.csv"
        other.parent.mkdir(parents=True)
        (other.parent.parent / "CMakeLists.txt").touch()
        other.write_text("case_name,expect_result\nmatmul_arch35,SUCCESS\n", encoding="utf-8")
        kernel = self.root / KERNEL_PATH
        kernel.parent.mkdir(parents=True)
        kernel.write_text("// original\n", encoding="utf-8")
        self.run_command("git", "init", "-q")
        self.run_command("git", "config", "user.name", "Test")
        self.run_command("git", "config", "user.email", "test@example.com")
        self.run_command("git", "add", "blas", "test")
        self.run_command("git", "commit", "-qm", "baseline")
        self.run_command("git", "update-ref", "refs/remotes/origin/master", "HEAD")
        csv_path = self.root / CSV_PATH
        csv_path.write_text(csv_path.read_text().replace(
            "case_001,SUCCESS,baseline", "case_001,SUCCESS,changed"
        ), encoding="utf-8")
        kernel.write_text("// changed\n", encoding="utf-8")
        self.run_command("git", "commit", "-qam", "kernel and CSV changes")

    def run_command(self, *args):
        result = subprocess.run(args, cwd=self.root, env=self.env, capture_output=True,
                                text=True, timeout=30, check=False)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        return result

    def selections(self):
        results = {}
        for op in OPS:
            directory = op if op != "blasLtMatmul" else "lt_matmul"
            raw = (self.root / f"build/test/{directory}/{op}_test.cases").read_text()
            results[op] = set()
            for entry in raw.strip().split(";"):
                name, separator, cases = entry.partition(":")
                if separator and name == op:
                    results[op].update(cases.split(","))
        return results

    def run_pr(self, paths):
        (self.root / "files.txt").write_text("\n".join(paths) + "\n", encoding="utf-8")
        self.run_command("bash", "scripts/ci/run_example.sh", "files.txt", "ascend910b3")
        return self.selections()

    def test_mixed_changes_keep_csv_cases_and_sample_companion_operators(self):
        for paths in ([KERNEL_PATH, CSV_PATH], [CSV_PATH, KERNEL_PATH]):
            with self.subTest(paths=paths):
                selected = self.run_pr(paths)
                for op in OPS:
                    positives = {name for name in selected[op] if name.startswith("case_")}
                    self.assertGreaterEqual(len(positives), 4)
                    self.assertLess(len(positives), 16)
                    self.assertTrue({f"negative_{i:03d}" for i in range(16)} <= selected[op])
                # case_001 is deliberately outside the normal smoke sample.
                self.assertIn("case_001", selected["strsv"])
                self.assertNotIn("case_001", selected["ctrsv"])
                self.assert_arch22_matmul_sample(selected["blasLtMatmul"])

    def assert_arch22_matmul_sample(self, selected):
        self.assertIn("matmul_arch22", selected)
        self.assertNotIn("matmul_arch35", selected)
        self.assertNotIn("ALL", selected)
        self.assertFalse(any(name.startswith("TC_PF_") for name in selected))

    def test_matmul_uses_its_built_suite_and_never_falls_back_to_all_on_arch22(self):
        sampler = "scripts/ci/smoke_sample.py"
        result = self.run_command("python3", sampler, "arch35", "blasLtMatmul")
        self.assertEqual(result.stdout, "blasLtMatmul:matmul_arch35;")
        path = self.root / "test/lt_matmul/arch22/blasLtMatmul_test.csv"
        path.write_text("case_name,expect_result\nTC_PF_001,SUCCESS\n", encoding="utf-8")
        for missing in (False, True):
            with self.subTest(missing=missing):
                if missing:
                    path.unlink()
                result = subprocess.run(["bash", "build.sh", "--run", "--smoke", "--soc=ascend910b3",
                                         "--ops=blasLtMatmul"], cwd=self.root, env=self.env,
                                        capture_output=True, text=True, timeout=30)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("No eligible arch22 blasLtMatmul smoke cases", result.stderr)

    def test_no_smoke_preserves_csv_only_filter(self):
        self.env["RUN_FLAGS"] = "--no-smoke"
        selected = self.run_pr([KERNEL_PATH, CSV_PATH])
        self.assertEqual(selected["strsv"], {"case_001"})
        self.assertEqual(selected["ctrsv"], set())
        self.assertEqual(selected["blasLtMatmul"], set())

    def test_build_smoke_unions_explicit_filters_with_or_without_final_separator(self):
        for suffix in ("", ";"):
            with self.subTest(suffix=suffix):
                self.env["BLAS_TEST_CASES"] = "strsv:case_001;ctrsv:ALL" + suffix
                self.run_command("bash", "build.sh", "--run", "--smoke", "--soc=ascend910b3",
                                 "--ops=trsv,blasLtMatmul")
                selected = self.selections()
                self.assertIn("case_001", selected["strsv"])
                self.assertIn("ALL", selected["ctrsv"])
                self.assert_arch22_matmul_sample(selected["blasLtMatmul"])

    def test_explicit_matmul_perf_case_is_preserved(self):
        self.env["BLAS_TEST_CASES"] = "blasLtMatmul:TC_PF_002;"
        self.run_command("bash", "build.sh", "--run", "--smoke", "--soc=ascend910b3",
                         "--ops=trsv,blasLtMatmul")
        selected = self.selections()["blasLtMatmul"]
        self.assertIn("matmul_arch22", selected)
        self.assertEqual({c for c in selected if c.startswith("TC_PF_")}, {"TC_PF_002"})


if __name__ == "__main__":
    unittest.main()
