#!/bin/bash
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
# ops-blas 用例执行脚本，根据修改文件触发对应算子的测试用例
#
# 用例级增量（issue #457）：
#   - PR 修改某算子的 *_test.csv        → 只运行该 CSV 中被修改的用例（case_name）
#   - PR 修改算子的 .cpp/.h（内核/tiling/测试代码）→ 对所选算子执行冒烟抽样
#   - 传入 all（或 run_all=true，公共文件变更）→ 全仓冒烟抽样
#   - RUN_FLAGS=--no-smoke 关闭抽样；CSV 增量名单仍优先保留
#
# 用法：
#   相对清单路径以调用目录为准。
#   bash run_example.sh <pr_filelist.txt> [soc_version]           # 增量（默认）
#   RUN_FLAGS=--no-smoke bash run_example.sh all [soc_version]      # 全量回归
ROOT_PATH=$(
    cd "$(dirname "$0")"/../..
    pwd
)
if [ $# -lt 1 ]; then
    echo "Usage: $0 <pr_filelist.txt|all> [soc_version]"
    exit 1
fi

pr_filelist=$1
if [[ "$pr_filelist" != all && "$pr_filelist" != /* ]]; then
    if [[ -f "$pr_filelist" && -f "$ROOT_PATH/$pr_filelist" && ! "$pr_filelist" -ef "$ROOT_PATH/$pr_filelist" ]]; then
        echo "Warning: file list also exists under the repository root; using $PWD/$pr_filelist" >&2
    fi
    pr_filelist="$PWD/$pr_filelist"
fi
cd "${ROOT_PATH}" || exit 1
soc_version=$2

# all 参数：手动执行时运行全仓全量用例（issue #457）
# RUN_FLAGS 支持的值（本脚本消费，不会透传给 build.sh）：
#   --no-smoke  关闭冒烟抽样，执行真正全量用例
#   --blas-all  使用合并 Runner 单进程执行（suite 初始化 80 次 → 1 次）
if [ "$pr_filelist" = "all" ]; then
    echo "Run all tests (manual full regression)."
    extra_flags=""
    if [[ "${RUN_FLAGS:-}" == *"--no-smoke"* ]]; then
        echo "Smoke sampling disabled by RUN_FLAGS, running full cases."
    else
        extra_flags="${extra_flags} --smoke"
    fi
    if [[ "${RUN_FLAGS:-}" == *"--blas-all"* ]]; then
        extra_flags="${extra_flags} --blas-all"
    fi
    if [ -n "$soc_version" ]; then
        bash build.sh --run --soc=$soc_version ${extra_flags}
    else
        bash build.sh --run ${extra_flags}
    fi
    exit $?
fi

if [ ! -f "$pr_filelist" ]; then
    echo "Error: File $pr_filelist not found"
    exit 1
fi

ops=()
# case 选择映射：op -> 该算子被 PR 修改的用例名集合（CSV 驱动用例级增量）
declare -A op_cases
run_all=false
ignore_dirs="common include utils frame"
base_branch=""
# issue #1069：diff 基线不可解析（浅仓 fetch 受服务端 SHA-want 配置约束并非无条件
# 可用）时置 true，下游 git diff 前显式报错并退化为全量，避免静默退化不可定位
diff_base_invalid=false

resolve_diff_base() {
    if [ -n "$base_branch" ]; then
        return
    fi
    base_branch="origin/${TARGET_BRANCH:-master}"
    if git rev-parse --verify --quiet "$base_branch" >/dev/null; then
        return
    fi

    # PreSmoke checks out the pre-merge commit by SHA at depth 1.
    base_branch="HEAD^1"
    if ! git rev-parse --verify --quiet "$base_branch" >/dev/null &&
        [ "$(git rev-parse --is-shallow-repository)" = "true" ]; then
        if ! git fetch --no-tags --deepen=1 origin "$(git rev-parse HEAD)"; then
            echo "Warning: could not fetch the pre-merge commit parent for test selection." >&2
        fi
    fi
    # issue #1069：fetch 失败或 HEAD^1 仍不可解析时，显式输出错误并标记降级，
    # 后续不再依赖该基线做静默 diff（此前失败输出被 2>/dev/null、退出码被 || true 掩盖）
    if ! git rev-parse --verify --quiet "$base_branch" >/dev/null; then
        diff_base_invalid=true
        echo "Error: diff base '$base_branch' is unresolvable; changed-op selection will degrade to full run." >&2
    fi
}

# 公共头文件变更（issue #457）：include/cann_ops_blas.h 等被新增算子 PR 触发时，
# 原策略直接 run_all → 全量用例必然触发 PreSmoke 30 分钟硬超时。改为：
# 1) 编译仍为全量（接口层影响面不可裁剪，build.sh 不带 --ops）；
# 2) 用例执行按 diff 从头文件中提取新增/修改的 API 函数名 → 推导算子名，
#    仅运行这些算子的用例；提取不到（如纯注释/格式化）时保守回退全量。
include_ops=""
while IFS= read -r filepath || [ -n "$filepath" ]; do
    filepath=${filepath%$'\r'}
    [ -z "$filepath" ] && continue
    if [[ "$filepath" == *.md ]]; then
        continue
    fi
    if [[ "$filepath" == include/* ]]; then
        resolve_diff_base
        if [ "$diff_base_invalid" = "true" ]; then
            echo "Warning: diff base is unavailable; fallback to full run."
            run_all=true
            break
        fi
        header_diff=$(git diff "$base_branch" HEAD -- "$filepath" 2>/dev/null || true)
        # Public-header comments document an existing contract but do not alter
        # the compiled API. Do not turn comment-only edits into a long device
        # smoke run; declaration, macro, and other code changes still select
        # the affected operator below.
        header_code_changes=$(printf '%s\n' "$header_diff" \
            | grep -E '^[+-][^+-]' \
            | sed -E 's/^[+-][[:space:]]*//' \
            | grep -Ev '^$|^//|^/\*|^\*') || true
        if [ -z "$header_code_changes" ]; then
            echo "Info: documentation-only public-header change; no operator smoke selected."
            continue
        fi
        header_ops=""
        # 从新增/修改行提取 API 函数名：aclblas<Xxx>( 形态
        # issue #1069：基线不可解析时跳过提取（resolve_diff_base 已显式报错），
        # funcs 为空 → 走下方"no API function extracted"既有回退全量路径
        if [ "$diff_base_invalid" = "true" ]; then
            funcs=""
        else
            funcs=$(printf '%s\n' "$header_diff" \
                    | grep -E '^[+][^+]' \
                    | grep -oE 'aclblas[A-Za-z0-9_]+\(' | sort -u | tr -d '(' || true)
        fi
        for fn in $funcs; do
            # 函数名转算子目录名：aclblasSsymm → ssymm；aclblasCgemmBatched → cgemm_batched
            op_name="${fn#aclblas}"
            # 驼峰转下划线（在每个大写字母前插入 _，再整体转小写）
            snake=$(echo "$op_name" | sed -E 's/([A-Z])/_\1/g; s/^_//' | tr '[:upper:]' '[:lower:]')
            if [ -d "./test/$snake" ]; then
                header_ops="$header_ops,$snake"
            elif [ -f "./test/$snake/CMakeLists.txt" ]; then
                header_ops="$header_ops,$snake"
            else
                # issue #713/#419: 家族嵌套目录（test/symv/csymv、test/ger/cgeru 等
                # 双层布局）在 test/<op> 顶层查不到。build.sh/CMake 支持直接传入
                # 嵌套成员名，并且只有成员名才能命中对应的 *_test.csv smoke 样本；
                # 传父家族名会因找不到 family CSV 而退回全量执行。
                family_dir=$(find ./test -mindepth 2 -maxdepth 2 -type d -name "$snake" 2>/dev/null | head -1)
                if [ -n "$family_dir" ]; then
                    header_ops="$header_ops,$snake"
                else
                    echo "Warning: no test directory matched API '$fn' ('$snake'), fallback to run all."
                    run_all=true
                    break
                fi
            fi
        done
        if [ -z "$header_ops" ]; then
            # 头文件变更但提取不到算子（格式化/注释），保守回退全量
            echo "Warning: include changed but no API function extracted, fallback to run all."
            run_all=true
            break
        fi
        include_ops="${include_ops}${header_ops}"
        continue
    fi
    # BLASLt API、公共头和内核由 Matmul 与 MatrixTransform 两个测试消费。
    # 已知源码子树选择这两个测试；其他 BLASLt 路径仍保守回退全仓。
    case "$filepath" in
        blasLt/api/*|blasLt/common/*|blasLt/internal/*|blasLt/matmul/*|blasLt/matrix_transform/*)
            ops+=("blasLtMatmul" "blasLtMatrixTransform")
            op_cases[blasLtMatmul]="ALL"
            op_cases[blasLtMatrixTransform]="ALL"
            continue
            ;;
        blasLt/*)
            echo "Warning: BLASLt code changed ($filepath), fallback to run all."
            run_all=true
            break
            ;;
    esac
    if [[ "$filepath" == extensions/* ]]; then
        extension_path=${filepath#extensions/}
        extension_op=${extension_path%%/*}
        if [[ -f "./test/extensions/$extension_op/CMakeLists.txt" ]]; then
            ops+=("$extension_op")
            op_cases[$extension_op]="ALL"
            continue
        fi
        echo "Warning: shared or unmapped extension code changed ($filepath), fallback to run all."
        run_all=true
        break
    fi
    # issue #627: 取反符必须与操作数空格分隔（!"$filepath" 会粘成单词 "!<path>"
    # 使取反语义丢失），blas*/test* 为子串正则而非前缀匹配，均按目录前缀锚定修正
    if [[ ! "$filepath" =~ ^blas/ ]] && [[ ! "$filepath" =~ ^test/ ]]; then
        continue
    fi
    paths=($(echo "$filepath" | sed 's/\// /g'))
    second_dir=${paths[2]}
    first_dir=${paths[1]}
    root_dir=${paths[0]}

    if [[ "$root_dir" == "test" ]] && ([[ ! -d "$root_dir/$first_dir" ]] || [[ " $ignore_dirs " =~ " $first_dir " ]]); then
        run_all=true
        break
    fi

    # 家族成员必须有测试构建入口；archXX 是架构目录，即使有 CMakeLists
    # （如 test/isamax/arch22）也不是算子。混合布局仍优先选择具体成员。
    if [[ -n "$second_dir" ]] && [[ ! "$second_dir" =~ ^arch[0-9]+$ ]] && \
        [[ -f "./test/$first_dir/$second_dir/CMakeLists.txt" ]]; then
        op=$second_dir
    elif [[ -n "$first_dir" ]] && [[ -d "./test/$first_dir" ]]; then
        op=$first_dir
    elif [[ "$first_dir" == "common" ]] || [[ "$second_dir" == "common" ]]; then
        # issue #626: blas/common/**（含 blas/common/helper 共享头）与 blas/*/common
        # 是被全部算子消费的共享代码，./test/common 不存在，此前落入 else continue
        # 被整个丢弃，共享 helper 回归零覆盖；此处保守回退全量
        echo "Warning: shared code changed ($filepath), fallback to run all."
        run_all=true
        break
    else
        continue
    fi
    ops+=($op)

    # CSV 变更 → 记录被修改的用例名；非 CSV 变更（代码/配置）→ 该算子跑全量
    case_file="./$filepath"
    if [[ "$filepath" == *_test.csv ]] && [ -f "$case_file" ]; then
        # 该算子已被非 CSV 变更标记 ALL（代码变更覆盖 CSV 增量）时不再追加，
        # 避免往 ALL 哨兵后拼出 "ALL,case1" 破坏 BLAS_TEST_CASES 过滤语义
        if [ "${op_cases[$op]:-}" = "ALL" ]; then
            continue
        fi
        # 与 git 基线比对：新增/修改行的 case_name（删除行无法在本分支取到，不纳入）
        # 管道口径：'^[+][^+]' 取新增数据行（排除 +++ 头），awk 剥离 + 前缀后取
        # 首列 case_name，跳过空白与注释行，排除 header
        # issue #1069：基线不可解析时跳过提取（resolve_diff_base 已显式报错），
        # op_cases 为空 → 走下方"no changed cases parsed"既有按算子全量回退路径
        resolve_diff_base
        if [ "$diff_base_invalid" != "true" ]; then
            while IFS= read -r case_name; do
                [ -z "$case_name" ] && continue
                [[ "$case_name" == "case_name" ]] && continue
                op_cases[$op]="${op_cases[$op]:-},${case_name}"
            done < <(git diff "$base_branch" HEAD -- "$filepath" 2>/dev/null \
                     | grep -E '^[+][^+]' \
                     | awk -F, '!/^[+][[:space:]]*(#|$)/ {s=$1; gsub(/^\+/, "", s); print s}' || true)
        fi
        # git diff 无基线信息（基线不可解析或 filelist 缺失）时退化为全量
        if [ -z "${op_cases[$op]:-}" ]; then
            echo "Warning: no changed cases parsed from $filepath, will run all cases of $op."
        fi
    else
        # 非 CSV 变更（代码/配置）→ 该算子跑全量。
        # 先清空可能已记录的用例清单：同一算子的 CSV 与非 CSV 文件在
        # filelist 中先后出现时，代码变更意味着整算子行为改变，
        # 必须覆盖（ALL 优先），避免 "ALL,case1" 混合哨兵破坏过滤语义
        op_cases[$op]="ALL"
    fi
done < "$pr_filelist"

# include 公共头变更场景（issue #457）：算子来自 API 函数名推导，用例为全量
if [ -n "$include_ops" ]; then
    include_ops="${include_ops#,}"
    echo "Include-derived ops: $include_ops."
    IFS=',' read -ra _inc_ops <<< "$include_ops"
    for _iop in "${_inc_ops[@]}"; do
        ops+=("$_iop")
        # 头文件只保证 API 面变化，用例无法定位到具体 case，跑该算子全量
        op_cases[$_iop]="ALL"
    done
fi

# blasLtMatmul 随每个 PR 的冒烟运行（社区任务 !795 引入 1200 例 TaskCases 套件）。
# 其 CSV 无 classification 列但含 case_name/expect_result，冒烟抽样器可直接消费；
# 若不生成抽样名单，本分支 cases_env 非空时不会追加 --smoke，套件将每次全量执行
# （TC_PF 巨型形状族单例可达数十秒，两轮全量必然击穿 PreSmoke 预算）。
# 因此：该算子未带显式用例清单（非本 PR CSV 增量）时，就地抽样生成名单并剔除
# TC_PF 巨型性能族（全量回归保留），经 BLAS_TEST_CASES 下发由 test_main.cpp 消费。
if [ -z "${op_cases[blasLtMatmul]:-}" ]; then
    # 仓内存在两个 blasLtMatmul_test.csv（test/blasLtMatmul/arch35 旧套件与
    # test/lt_matmul/arch22 社区任务套件），冒烟计算二进制按 build.sh 语义
    # 仅 arch22（lt_matmul），故抽样显式传 arch22 避免全局 glob 选中旧套件
    _blt_sampled=$(python3 "${ROOT_PATH}/scripts/ci/smoke_sample.py" arch22 blasLtMatmul 2>/dev/null || true)
    _blt_cases=${_blt_sampled#blasLtMatmul:}
    _blt_cases=${_blt_cases%;}
    if [ -n "$_blt_cases" ]; then
        _blt_filtered=""
        IFS=',' read -ra _blt_arr <<< "$_blt_cases"
        for _blt_case in "${_blt_arr[@]}"; do
            [[ "$_blt_case" == TC_PF_* ]] && continue
            _blt_filtered="${_blt_filtered:+$_blt_filtered,}$_blt_case"
        done
        if [ -n "$_blt_filtered" ]; then
            op_cases[blasLtMatmul]="$_blt_filtered"
        fi
    fi
fi

ops+=("blasLtMatmul")

declare -A _seen
_unique=()
for _op in "${ops[@]}"; do
    if [[ -z "${_seen[$_op]}" ]]; then
        _seen[$_op]=1
        _unique+=("$_op")
    fi
done
ops=("${_unique[@]}")

echo "Trigger Ops: ${ops[@]}."
echo "Need run all: ${run_all}."

# 多 device 分片（issue #457·方案4）：CI runner 标注 npu=N 时按设备分片并行。
# RUNNER_NPU_COUNT 由 workflow 注入（.gitcode/workflows/ops-blas_action.yml），
# 未注入时单设备串行。
extra_flags=""
if [ -n "${RUNNER_NPU_COUNT:-}" ] && [ "${RUNNER_NPU_COUNT}" -gt 1 ] 2>/dev/null; then
    extra_flags="${extra_flags} --devices=${RUNNER_NPU_COUNT}"
fi

if [ "$run_all" = true ]; then
    # 公共目录变更触发 run_all（issue #457）：全量用例必超 PreSmoke 30 分钟硬限。
    # 自动启用 --smoke 分级抽样（负例/边界全保）；手动要全量时
    # RUN_FLAGS=--no-smoke bash run_example.sh all。
    if [[ "${RUN_FLAGS:-}" != *"--no-smoke"* ]]; then
        extra_flags="${extra_flags} --smoke"
    fi
    if [ -n "$soc_version" ]; then
        cmd="bash build.sh --run --soc=$soc_version ${extra_flags}"
    else
        cmd="bash build.sh --run ${extra_flags}"
    fi
else
    ops_str=""
    cases_env=""
    for op in "${ops[@]}"; do
        if [ -z "$ops_str" ]; then
            ops_str="$op"
        else
            ops_str="$ops_str,$op"
        fi
        # 用例级增量：非 ALL 且非空的算子记录其用例清单；ALL/空 跑全量
        # 环境变量格式（与 test_main.cpp 解析约定一致）："op1:case1,case2;op2:case3;"
        op_case_list="${op_cases[$op]:-}"
        if [ -n "$op_case_list" ] && [ "$op_case_list" != "ALL" ]; then
            # 值内首字符为分隔逗号，op 与用例列表之间以冒号连接
            cases_env="${cases_env}${op}:${op_case_list#,};"
        fi
    done
    export BLAS_TEST_CASES="${cases_env}"
    if [ -n "$cases_env" ]; then
        # build.sh --smoke 会覆盖 BLAS_TEST_CASES，保留显式 CSV 增量名单。
        echo "Case filter: ${cases_env}."
    elif [[ "${RUN_FLAGS:-}" != *"--no-smoke"* ]]; then
        # PreSmoke 的所选算子也需抽样，不能仅在全仓分支启用。
        extra_flags="${extra_flags} --smoke"
        echo "Case filter: smoke sampling (build.sh --smoke)."
    else
        echo "Case filter: <none, run all cases>."
    fi
    if [ -n "$soc_version" ]; then
        cmd="bash build.sh --run --ops=$ops_str --soc=$soc_version ${extra_flags}"
    else
        cmd="bash build.sh --run --ops=$ops_str ${extra_flags}"
    fi
fi

echo "Command: $cmd."
${cmd}
