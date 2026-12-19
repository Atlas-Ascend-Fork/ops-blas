#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""冒烟模式用例分级抽样（issue #457 全量耗时优化·方案2）。

背景：全量回归用例规模已超十万（含 TC_PF 性能族）；公共目录变更（如新增算子改
include/cann_ops_blas.h、test/frame）必然触发 run_all，PreSmoke 50 分钟硬超时
（issue #1899 实测全仓冒烟约 53 分钟，超出 50 分钟上限被杀）。本脚本在
BLAS_TEST_MODE=smoke 时把每个算子的 CSV 用例做确定性抽样，
生成 BLAS_TEST_CASES 条目供 test_main.cpp 构造 gtest_filter。

抽样规则（通用，不依赖具体算子/前缀约定）：
  1. CSV 首列 case_name，按前缀分组（case_name 去掉末尾 _NNN 序号）；
  2. 负例（expect_result 列非 SUCCESS 值）全量保留；
  3. 组内按 case_name 排序后等距取样：小组（<=12）全保，
     大组保 max(4, size/8) 上限 24，边界样本（首/尾）必留；
  4. 找不到 CSV 或解析失败的算子回退全量。混合抽样时发出 op:ALL，
     让合并测试运行器也运行该算子；所有算子均未抽样时输出为空。
  5. 形状上限：golden 走参考 BLAS（单线程实现），巨型形状的 CPU golden
     分钟级（如 4095^3 sgemm ≈ 137 GFLOP，CI runner 实测 ~380s/例），全仓
     冒烟因此超时。正例按 2*m*n*k*batch 估算 golden 规模（n/k 齐备而无 m
     的 herk/syrk 族按 4*n*n*k*batch），超过 BLAS_SMOKE_MAX_GFLOP（默认 4，
     0 关闭）的剔除；负例与无形状列的算子不受影响；全量回归
     （RUN_FLAGS=--no-smoke）不受影响。剔除清单输出到 stderr 供 CI 排查。
  6. TC_PF_ 前缀（性能基线族）不进入冒烟抽样（issue #1899）：其 warmup +
     60 次计时属于全量回归职责，曾占全仓冒烟设备时间的 12.2/22.4 分钟；
     PR 显式 CSV 增量名单经 build.sh 并集保留，不受影响。
  7. trsm 族（ctrsm/strsm/ctrsmbatched/strsmbatched）CSV 无 k 列，golden 按
     2*m*n*min(m,n)*batch 估算，纳入形状上限（此前返回 None 使上限对该族
     失效，如 ctrsmbatched 2048x2048xb4 单例 golden 约 128s 滞留冒烟）。

用法：
    python3 smoke_sample.py <soc_arch> <op1> [op2 ...]
输出（stdout）：
    "op:case1,case2;op2:...;" 格式（BLAS_TEST_CASES 协议）。

CSV 与 C++ 读取器一致：接受 UTF-8 BOM，跳过空行和 # 注释，去除表头两端空白。
Host 回归：python3 -m unittest discover -s scripts/ci/tests -p "test_*.py"
"""

import csv
import glob
import os
import sys

# 组内保留上限与下限
SMALL_GROUP_KEEP = 12
LARGE_GROUP_KEEP = 24
LARGE_GROUP_STEP_DIVISOR = 8

# trsm 族：CSV 无 k 列，golden 为三角方程组求解 2*m*n*min(m,n)*batch
SOLVE_FAMILY_OPS = ("ctrsm", "strsm", "ctrsmbatched", "strsmbatched")

# 性能基线族前缀：仅全量回归与显式 CSV 增量执行，不进入冒烟抽样
PERF_CASE_PREFIX = "TC_PF_"

# 冒烟 golden 规模上限（实数等效 GFLOP），env BLAS_SMOKE_MAX_GFLOP 可覆盖，0 关闭
DEFAULT_MAX_GOLDEN_GFLOP = 4.0

SUCCESS_MARKERS = ("SUCCESS", "ACLBLAS_STATUS_SUCCESS")


def smoke_golden_cap():
    raw = os.environ.get("BLAS_SMOKE_MAX_GFLOP", "").strip()
    value = DEFAULT_MAX_GOLDEN_GFLOP
    if raw:
        try:
            value = float(raw)
        except ValueError:
            value = DEFAULT_MAX_GOLDEN_GFLOP
    return max(value, 0.0) * 1e9


def golden_flop_estimate(row, op=""):
    """估算用例的 golden 计算规模（实数等效 FLOP）；无形状列时返回 None。

    gemm 族按 2*m*n*k*batch；无 m 而 n/k 齐备的 herk/syrk 族按
    4*n*n*k*batch（herk 4n^2k 与 her2k 8n^2k 的折中下界）；trsm 族无 k 列，
    按 2*m*n*min(m,n)*batch 估算（issue #1899：此前返回 None 使
    BLAS_SMOKE_MAX_GFLOP 上限对 trsm 族失效，巨型 golden 滞留冒烟）。估算偏低
    （复数算子约 4 倍）只会让个别用例留在冒烟，不影响正确性。
    """
    def number(key):
        try:
            return float((row.get(key) or "").strip())
        except ValueError:
            return None

    m, n, k = number("m"), number("n"), number("k")
    batch = number("batchCount") or 1.0
    if None not in (m, n, k):
        return 2 * m * n * k * batch
    if None not in (m, n) and op in SOLVE_FAMILY_OPS:
        return 2 * m * n * min(m, n) * batch
    if None not in (n, k):
        return 4 * n * n * k * batch
    return None


def positive_by_flop(positive, row_by_name, op=""):
    """全部正例的 (估算 FLOP, 用例名)；无形状列按 0 计（视为规模最小）。"""
    for names in positive.values():
        for name in names:
            flop = golden_flop_estimate(row_by_name.get(name), op)
            yield (flop if flop is not None else 0.0, name)


def is_negative(row):
    expect = (row.get("expect_result") or row.get("ExpectResult") or "").strip().upper()
    if not expect or expect in SUCCESS_MARKERS:
        return False
    try:
        # parseStatus in csv_loader.h also accepts decimal integer status codes.
        return int(expect, 10) != 0
    except ValueError:
        return True


def group_prefix(case_name):
    # TC_EX_001 -> TC_EX；Ssymm_Basic_12 -> Ssymm_Basic
    prefix, _, suffix = case_name.rpartition("_")
    return prefix if prefix and suffix.isascii() and suffix.isdigit() else case_name


def sample_group(names):
    """组内排序后等距取样，首尾必留，输出保持排序序。

    选中数量必须不超过 keep（大组保留上限，issue #501）：旧的
    `size // keep` 向下取整步长 + range(0, size, step) + 补尾的写法会
    多选（如 200 个样本、keep=24 时先选 25 个、补尾后 26 个）。
    """
    size = len(names)
    if size <= SMALL_GROUP_KEEP:
        return list(names)
    keep = max(4, min(LARGE_GROUP_KEEP, size // LARGE_GROUP_STEP_DIVISOR))
    keep = min(keep, size)
    if keep >= size:
        return list(names)
    # 等距取 keep 个下标：i*(size-1)//(keep-1) 严格递增，天然含首（0）与尾（size-1）
    picked_indexes = {i * (size - 1) // (keep - 1) for i in range(keep)}
    return [names[i] for i in sorted(picked_indexes)]


def find_csv(op, soc_arch):
    # Match test/CMakeLists.txt: arch22 builds lt_matmul, arch35 builds blasLtMatmul.
    if op == "blasLtMatmul" and soc_arch in ("arch22", "arch35"):
        suite = "lt_matmul" if soc_arch == "arch22" else "blasLtMatmul"
        path = os.path.join("test", suite, soc_arch, f"{op}_test.csv")
        return path if os.path.isfile(path) else None
    # 优先当前 SOC 的 arch 子目录 CSV；退化到任意 arch/根 CSV
    patterns = [
        os.path.join("test", "**", soc_arch, f"{op}_test.csv"),
        os.path.join("test", "**", f"{op}_test.csv"),
    ]
    for pat in patterns:
        hits = sorted(glob.glob(pat, recursive=True))
        # 家族目录下同名 CSV 可能多个 arch，优先精确 arch 已在上面
        if hits:
            return hits[0]
    return None


def read_csv_rows(csv_path):
    """读取 CSV 全部行；空文件或解析失败返回 None（调用方回退全量）。"""
    try:
        with open(csv_path, encoding="utf-8-sig", newline="") as f:
            lines = (line for line in f if line.strip() and not line.lstrip().startswith("#"))
            reader = csv.DictReader(lines, strict=True)
            if reader.fieldnames:
                reader.fieldnames = [name.strip() for name in reader.fieldnames]
            rows = list(reader)
    except (OSError, UnicodeError, csv.Error):
        return None
    return rows or None


def split_cases(rows):
    """按 expect_result 把用例分为正例组（按前缀分组）与负例全量清单。"""
    positive = {}
    negatives = []
    row_by_name = {}
    for row in rows:
        name = (row.get("case_name") or "").strip()
        if not name:
            continue
        # The TC_PF family is the performance baseline for full runs or
        # explicitly requested CSV deltas; its warmup + 60-iteration timing
        # loop must not run in smoke sampling (issue #1899: it once took
        # 12.2 of 22.4 minutes device time on a full-repo smoke run).
        if name.startswith(PERF_CASE_PREFIX):
            continue
        row_by_name[name] = row
        if is_negative(row):
            negatives.append(name)
        else:
            positive.setdefault(group_prefix(name), []).append(name)
    return positive, negatives, row_by_name


def drop_oversized(op, picked, positive, negatives, row_by_name, cap):
    """按 golden 规模上限剔除正例（负例不受影响）；正例全被剔除时兜底保留最小正例。"""
    if cap <= 0 or not positive:
        return
    oversized = set()
    for name in sorted(picked - set(negatives)):
        flop = golden_flop_estimate(row_by_name.get(name), op)
        if flop is not None and flop > cap:
            print(
                f"smoke_sample: drop {op}/{name} (golden ~{flop / 1e9:.1f} GFLOP > cap {cap / 1e9:.1f})",
                file=sys.stderr,
            )
            oversized.add(name)
    picked -= oversized
    # 极端兜底：算子所有正例均超上限时，保留规模最小的一个正例，
    # 保证该算子在冒烟中仍至少执行一个正确性用例而不是整体缺席
    # （picked 可能仍含负例，必须单独检查正例是否为空）
    if not (picked - set(negatives)) and positive:
        keep_name = min(positive_by_flop(positive, row_by_name, op))[1]
        picked.add(keep_name)
        print(f"smoke_sample: keep smallest {op}/{keep_name} (all positives over cap)", file=sys.stderr)


def sample_op(op, soc_arch):
    csv_path = find_csv(op, soc_arch)
    if not csv_path:
        return None
    rows = read_csv_rows(csv_path)
    if not rows:
        return None

    positive, negatives, row_by_name = split_cases(rows)

    picked = set(negatives)
    for prefix in sorted(positive):
        picked.update(sample_group(sorted(positive[prefix])))

    drop_oversized(op, picked, positive, negatives, row_by_name, smoke_golden_cap())

    if not picked:
        return None
    return f"{op}:{','.join(sorted(picked))};"


def main():
    if len(sys.argv) < 3:
        print("usage: smoke_sample.py <soc_arch> <op> [op...]", file=sys.stderr)
        return 2
    soc_arch = sys.argv[1]
    os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
    ops = sys.argv[2:]
    samples = [sample_op(op, soc_arch) for op in ops]
    if soc_arch == "arch22" and "blasLtMatmul" in ops and not samples[ops.index("blasLtMatmul")]:
        print("No eligible arch22 blasLtMatmul smoke cases in test/lt_matmul/arch22", file=sys.stderr)
        return 1
    if any(samples):
        sys.stdout.write("".join(sample or f"{op}:ALL;" for op, sample in zip(ops, samples)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
