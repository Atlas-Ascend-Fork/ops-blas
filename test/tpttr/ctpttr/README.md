# aclblasCtpttr 实卡测试

[English](README_en.md)

## Atlas A2/A3

在仓库根目录加载 CANN 环境后编译。以下命令以性能验收使用的 910B3 为例。

```bash
source /usr/local/Ascend/cann-9.1.0/set_env.sh
bash build.sh --ops=ctpttr --soc=ascend910b3
build/test/tpttr/ctpttr/ctpttr_test '--gtest_filter=*-*/TC_PF_*'
```

精度用例位于 `arch22/ctpttr_test.csv`。按任务书 §3.2，CPU 根据三角矩阵的下标公式展开 AP，作为预期结果。测试逐位比较复数实部、虚部，并检查输入、未选三角、列末填充和缓冲区哨兵。这里沿用 cuBLAS `cublasCtpttr` 的数据布局。

设置 `CTPTTR_NETLIB_LIBRARY` 可按任务书 §3.1 交叉验证。变量指向 Netlib LAPACK 3.10.0 的绝对路径，并确保其运行依赖可加载。正式精度仍由 §3.2 的公式判定。对每个有效非空用例，测试用原始输入和输出初值调用 Netlib，逐位对照两份 CPU 答案。每题只调用一次 NPU。空矩阵和非法参数按接口约定检查。

```bash
CTPTTR_NETLIB_LIBRARY=/path/to/liblapack.so.3.10.0 \
  build/test/tpttr/ctpttr/ctpttr_test '--gtest_filter=*-*/TC_PF_*'
```

同批包含特殊值、校验顺序和重叠存储三项附加检查。重叠仅检查是否能调用并同步完成，调用方仍须提供互不重叠的存储。

性能用例见 `arch22/ctpttr_test.csv` 中以 `TC_PF_` 开头的条目，参考耗时位于 `arch22/gpu_baseline.csv`。下面以一条原题演示设备采样。

```bash
msprof op --warm-up=0 --launch-count=15 --aic-metrics=BasicInfo \
  build/test/tpttr/ctpttr/ctpttr_test '--gtest_filter=*/TC_PF_001'
```

每条用例前 5 次调用用于预热，保留后 10 次的 `Task Duration(us)` 并取平均，与题包提供的 A100 `cublasCtpttr` 设备耗时的 1.25 倍比较。程序打印的 `avg_us` 可用于回归检查，验收使用设备采样的 `Task Duration(us)`。

## Ascend 950PR

从 ops-blas 仓库根目录运行，使用 Ascend 950PR 和 CANN 9.1。

```bash
# 将 CANN_HOME 改为本机 set_env.sh 所在的目录。
CANN_HOME=/usr/local/Ascend/cann-9.1.0
source "$CANN_HOME/set_env.sh"
TRIANGULAR_VERIFY_PERF=1 bash build.sh --ops=ctpttr --soc=ascend950 --run
```

用例表和 H100 基线位于 `arch35/`。测试按实部和虚部的位模式比较输出，并检查输入、未选三角区、padding 和尾部哨兵。

使用 `msprof op` 采样时，取消设置 `TRIANGULAR_VERIFY_PERF`，通过 `--gtest_filter` 选择单个性能用例。每个用例发射 10 次算子。

设置 `TRIANGULAR_VERIFY_PERF=1` 时，`PerformanceBaselineCases` 会对 `arch35/gpu_baseline.csv` 全部 200 行做 NPU 计时（预热 10 次、计时 100 次取平均）并打印诊断；其中 `ctpttr-base-*` 四个任务书 shape 断言 NPU 平均用时 ≤ H100 基线 × 2.5（与 ctbmv/cgerc 的阈值口径一致），`ctpttr-perf-*` 行暂不断言，待目标实机按 size class 校准预算后再启用。
