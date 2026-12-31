#!/usr/bin/env python3
# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------
"""Verify 950PR HERK kernel task durations against the supplied GPU baselines."""
import argparse
import csv
import fcntl
import hashlib
import json
import logging
import math
import os
import re
import statistics
import subprocess
import sys
import threading
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import time_ns


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def is_direct_gram(floating, normal, n, k, lda):
    if not (floating and normal):
        return False
    return 96 <= n <= 192 and n % 32 == 0 and 16 <= k <= 128 and lda == n


def is_onchip_rank8(floating, normal, n, k, lda, ldc):
    if not floating or normal:
        return False
    return k == lda == 8 and 256 <= n <= 1536 and ldc <= 16384


def small_stage(floating, normal, n, k, lda, ldc):
    if not floating or k < 2:
        return ("cherk_ex_ordered",)
    if normal and n == k == lda == ldc and n in (2, 4, 8, 16, 32, 64):
        return (f"compact{n}",)
    for width in (4, 8, 16, 32):
        if k <= width or width == 32:
            return (f"small{width}",)
    return ("small32",)


def stages(row):
    n = int(row["n"])
    k = int(row["k"])
    lda = int(row["lda"])
    ldc = int(row["ldc"])
    normal = row["trans"] == "ACLBLAS_OP_N"
    floating = row["Atype"] == "ACL_COMPLEX64"
    if is_direct_gram(floating, normal, n, k, lda):
        return ("cherk_ex_direct_gram",)
    if is_onchip_rank8(floating, normal, n, k, lda, ldc):
        return ("cherk3m_onchip_kernel",)
    if n <= 64 and k <= 128:
        return small_stage(floating, normal, n, k, lda, ldc)
    expected_lda = n if normal else k
    pack = "cherk3m_pack_contiguous" if floating and lda == expected_lda else "cherk3m_pack"
    return (pack, "gemm_cgemm_products_kernel", "cherk_ex_unit_store")


def kernel_key(name):
    for symbol, key in (("cherk_ex_compact_square", "compact"), ("cherk_ex_small_unit", "small")):
        match = re.search(symbol + r"(?:ILj|<)(\d+)", name)
        if match:
            return key + match.group(1)
    return name


def verify_gtest_log(folder, log, group):
    names = [row["case_name"] for row, _ in group]
    runs = re.findall(r"^\[ RUN\s+\][^\n]*/(TC_PF_\d+)", log, re.M)
    passes = re.findall(r"^\[  PASSED  \] (\d+) tests?\.", log, re.M)
    if not passes or runs != names * len(passes) or any(int(count) != len(group) for count in passes):
        raise ValueError(f"Incomplete GTest replay in {folder}")


def load_kernel_samples(folder, device):
    samples = defaultdict(dict)
    for path in folder.glob("OPPROF_*/*/*/OpBasicInfo*.csv"):
        (record,) = read_csv(path)
        kernel = kernel_key(record["Op Name"])
        index = int(path.parent.name)
        duration = float(record["Task Duration(us)"])
        invalid_device = int(record["Device Id"]) != device
        invalid_duration = not math.isfinite(duration) or duration <= 0
        if invalid_device or invalid_duration or index in samples[kernel]:
            raise ValueError(f"Invalid kernel record in {path}")
        samples[kernel][index] = duration
    return samples


def validate_kernel_samples(folder, expected, samples, samples_per_case):
    if set(samples) != set(expected):
        raise ValueError(f"Unexpected kernels or missing trace in {folder}")
    for key, count in expected.items():
        if sorted(samples[key]) != list(range(count * samples_per_case)):
            raise ValueError(f"Incomplete kernel samples for {key} in {folder}")


def gpu_timing(baseline, case_name):
    try:
        gpu_us = float(baseline["gpu_ms"]) * 1000
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError("Invalid GPU duration for " + case_name) from error
    if isinstance(baseline["gpu_ms"], bool) or gpu_us <= 0 or not math.isfinite(gpu_us):
        raise ValueError("Invalid GPU duration for " + case_name)
    limit_us = 2.5 * gpu_us
    if not math.isfinite(limit_us):
        raise ValueError("GPU duration limit overflow for " + case_name)
    return gpu_us, limit_us


def build_case_result(row, baseline, keys, samples, consumed, device, samples_per_case):
    sample_range = range(samples_per_case - 10, samples_per_case)
    times = {key: [samples[key][consumed[key] + i] for i in sample_range] for key in keys}
    measured = [sum(values) for values in zip(*times.values())]
    average = statistics.mean(measured)
    if not math.isfinite(average) or average <= 0:
        raise ValueError("Invalid NPU duration for " + row["case_name"])
    gpu, limit = gpu_timing(baseline, row["case_name"])
    return dict(
        case=row["case_name"],
        n=int(row["n"]),
        k=int(row["k"]),
        device=device,
        gpu_us=gpu,
        limit_us=limit,
        mean_npu_us=average,
        gpu_over_npu=gpu / average,
        passed=average <= limit,
        samples_us=measured,
        kernels_us=times,
    )


def analyze(folder, log, group, device, samples_per_case):
    verify_gtest_log(folder, log, group)
    expected = Counter()
    for row, _ in group:
        expected.update(stages(row))
    samples = load_kernel_samples(folder, device)
    validate_kernel_samples(folder, expected, samples, samples_per_case)
    consumed = Counter()
    results = []
    for row, baseline in group:
        keys = stages(row)
        results.append(build_case_result(row, baseline, keys, samples, consumed, device, samples_per_case))
        for key in keys:
            consumed[key] += samples_per_case
    return results


def build_msprof_command(group, args, folder):
    names = [row["case_name"] for row, _ in group]
    single = len(group) == 1
    keep = 10 if single else 15
    skip = 5 * len(stages(group[0][0])) if single else 0
    count = keep * sum(len(stages(row)) for row, _ in group)
    cmd = [
        "msprof",
        "op",
        "--aic-metrics=BasicInfo",
        "--warm-up=0",
        "--replay-mode=" + ("kernel" if single else "application"),
        f"--launch-skip-before-match={skip}",
        f"--launch-count={count}",
        "--output=" + str(folder),
        str(args.binary),
        "--gtest_filter=" + ":".join("*/" + name for name in names),
    ]
    return names, keep, cmd


def release_device_lock(lease, device_free):
    if lease and not lease.closed:
        lease.close()
    device_free.set()
    return None


def run_msprof_process(cmd, log_path, names, lease, device_free):
    popen_args = dict(stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
    with log_path.open("w") as out, subprocess.Popen(cmd, **popen_args) as process:
        for line in process.stdout:
            out.write(line)
            if "Profiling running finished. All task success." in line:
                out.flush()
                # The remaining work parses traces on the host.
                lease = release_device_lock(lease, device_free)
        if process.wait() != 0:
            raise RuntimeError(f"msprof op failed for {names}. See {log_path}")
    return lease


def write_batch_result(folder, binary_hash, rows):
    result = dict(binaries=binary_hash, results=rows)
    pending = folder / "result.pending"
    pending.write_text(json.dumps(result, indent=2) + "\n")
    pending.replace(folder / "result.json")


def run_with_device_lock(cmd, log_path, names, lock_path, device_free):
    if not lock_path:
        try:
            run_msprof_process(cmd, log_path, names, None, device_free)
        finally:
            device_free.set()
        return
    with lock_path.open("a") as lease:
        try:
            fcntl.flock(lease, fcntl.LOCK_EX)
            run_msprof_process(cmd, log_path, names, lease, device_free)
        finally:
            release_device_lock(lease, device_free)


def collect(group, args, folder, device_free, binary_hash):
    names, keep, cmd = build_msprof_command(group, args, folder)
    folder.mkdir()
    log_path = folder / "run.log"
    (folder / "command.json").write_text(json.dumps(cmd, indent=2) + "\n")
    run_with_device_lock(cmd, log_path, names, args.device_lock, device_free)
    rows = analyze(folder, log_path.read_text(errors="replace"), group, args.device, keep)
    write_batch_result(folder, binary_hash, rows)
    logging.info("%s: %d/%d passed", names, sum(row["passed"] for row in rows), len(rows))


def parse_args():
    base_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--cases", type=Path, default=base_dir / "arch35/cherk_ex_test.csv")
    parser.add_argument("--baseline", type=Path, default=base_dir / "arch35/gpu_baseline.csv")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--device-lock", type=Path, help="optional shared lock used by other NPU tests")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--select", nargs="+", help="case names in the desired collection order")
    args = parser.parse_args()
    os.environ["BLAS_DEVICE_ID"] = str(args.device)
    args.binary = args.binary.resolve(strict=True)
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    return args


def is_baseline_mismatch(row, base):
    if any(row[key] != base[key] for key in ("n", "k", "Atype", "Ctype")):
        return True
    if any(not row[key].endswith("_" + base[key]) for key in ("uplo", "trans")):
        return True
    return float(row["alpha"]) != 1 or float(row["beta"]) != 0


def load_case_pairs(args):
    cases = [row for row in read_csv(args.cases) if row["case_name"].startswith("TC_PF_")]
    gpu = read_csv(args.baseline)
    if len(cases) != len(gpu) or len(cases) != 200 or not 1 <= args.batch_size <= 16:
        raise ValueError("Expected both 200-row official performance lists and a batch size of 1–16")
    pairs = {}
    for row, base in zip(cases, gpu):
        if row["case_name"] in pairs:
            raise ValueError("Duplicate performance case " + row["case_name"])
        if is_baseline_mismatch(row, base):
            raise ValueError("Mismatched baseline " + row["case_name"])
        gpu_timing(base, row["case_name"])
        pairs[row["case_name"]] = (row, base)
    return pairs


def compute_binary_hashes(args):
    targets = (
        ("test", args.binary),
        ("operator", args.library),
        ("cases", args.cases),
        ("gpu", args.baseline),
    )
    return {key: hashlib.sha256(path.read_bytes()).hexdigest() for key, path in targets}


def load_completed_results(output, hashes):
    completed = {}
    for path in output.glob("*/result.json"):
        record = json.loads(path.read_text())
        if record["binaries"] != hashes:
            raise RuntimeError("Report belongs to different binaries or case data: " + str(path))
        for row in record["results"]:
            if row["case"] in completed:
                raise RuntimeError("Duplicate report for " + row["case"])
            completed[row["case"]] = row
    return completed


def make_batch_folder(output, group):
    folder = output / (group[0][0]["case_name"] + "-" + group[-1][0]["case_name"])
    if folder.exists():
        folder = folder.with_name(folder.name + "-" + str(time_ns()))
    return folder


def check_done_jobs(jobs):
    for job in jobs:
        if job.done():
            job.result()


def run_pending_batches(remaining, args, hashes):
    jobs = []
    with ThreadPoolExecutor(max_workers=2) as pool:
        for index in range(0, len(remaining), args.batch_size):
            batch = remaining[index:index + args.batch_size]
            group = sorted(batch, key=lambda item: item[0]["case_name"])
            folder = make_batch_folder(args.output, group)
            event = threading.Event()
            job = pool.submit(collect, group, args, folder, event, hashes)
            # Startup can fail before the profiler signals that the device is free.
            job.add_done_callback(lambda _, ready=event: ready.set())
            jobs.append(job)
            event.wait()
            check_done_jobs(jobs)
        for job in jobs:
            job.result()


def write_summary(output):
    rows = []
    for path in output.glob("*/result.json"):
        rows.extend(json.loads(path.read_text())["results"])
    fields = ["case", "n", "k", "device", "mean_npu_us", "gpu_us", "limit_us", "gpu_over_npu", "passed"]
    with (output / "performance.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(sorted(rows, key=lambda row: row["case"]))
    mean = statistics.mean(row["gpu_over_npu"] for row in rows)
    passed = sum(row["passed"] for row in rows)
    logging.info("%d/%d passed; mean GPU/NPU = %.8f", passed, len(rows), mean)
    return passed == len(rows) and (len(rows) != 200 or mean >= 0.5)


def main():
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args = parse_args()
    pairs = load_case_pairs(args)
    hashes = compute_binary_hashes(args)
    completed = load_completed_results(args.output, hashes)
    selected = args.select or list(pairs)
    if len(set(selected)) != len(selected) or not set(selected) <= pairs.keys():
        raise ValueError("Duplicate or unknown case selection")
    remaining = [pairs[name] for name in selected if name not in completed]
    run_pending_batches(remaining, args, hashes)
    return write_summary(args.output)


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
