#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""冒烟模式用例分级抽样（issue #457 全量耗时优化·方案2）。

背景：全量回归 6548 用例约 30 分钟；公共目录变更（如新增算子改
include/cann_ops_blas.h）必然触发 run_all，30 分钟硬超时。本脚本在
BLAS_TEST_MODE=smoke 时把每个算子的 CSV 用例做确定性抽样，
生成 BLAS_TEST_CASES 条目供 test_main.cpp 构造 gtest_filter。

抽样规则（通用，不依赖具体算子/前缀约定）：
  1. CSV 首列 case_name，按前缀分组（case_name 去掉末尾 _NNN 序号）；
  2. 负例（expect_result 列非 SUCCESS 值）全量保留；
  3. 组内按 case_name 排序后等距取样：小组（<=12）全保，
     大组保 max(4, size/8) 上限 24，边界样本（首/尾）必留；
  4. 找不到 CSV 或解析失败的算子回退全量。混合抽样时发出 op:ALL，
     让合并测试运行器也运行该算子；所有算子均未抽样时输出为空。

用法：
    python3 smoke_sample.py <soc_arch> <op1> [op2 ...]
输出（stdout）：
    "op:case1,case2;op2:...;" 格式（BLAS_TEST_CASES 协议）。

CSV 与 C++ 读取器一致：接受 UTF-8 BOM，跳过空行和 # 注释，去除表头两端空白。
Host 回归：python3 -m unittest discover -s scripts/ci/tests -p test_csv_input_formats.py
"""

import csv
import glob
import os
import sys

# 组内保留上限与下限
SMALL_GROUP_KEEP = 12
LARGE_GROUP_KEEP = 24
LARGE_GROUP_STEP_DIVISOR = 8

SUCCESS_MARKERS = ("SUCCESS", "ACLBLAS_STATUS_SUCCESS")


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


def sample_op(op, soc_arch):
    csv_path = find_csv(op, soc_arch)
    if not csv_path:
        return None
    try:
        with open(csv_path, encoding="utf-8-sig", newline="") as f:
            lines = (line for line in f if line.strip() and not line.lstrip().startswith("#"))
            reader = csv.DictReader(lines, strict=True)
            if reader.fieldnames:
                reader.fieldnames = [name.strip() for name in reader.fieldnames]
            rows = list(reader)
    except (OSError, UnicodeError, csv.Error):
        return None
    if not rows:
        return None

    positive = {}
    negatives = []
    for row in rows:
        name = (row.get("case_name") or "").strip()
        if not name:
            continue
        # The arch22 TC_PF family is for full runs or explicitly requested CSV deltas.
        if op == "blasLtMatmul" and soc_arch == "arch22" and name.startswith("TC_PF_"):
            continue
        if is_negative(row):
            negatives.append(name)
        else:
            positive.setdefault(group_prefix(name), []).append(name)

    picked = set(negatives)
    for prefix in sorted(positive):
        picked.update(sample_group(sorted(positive[prefix])))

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
