# aclblasChpmv 测试

`chpmv_test` 按 SOC 选择 arch22（A2/A3）或 arch35（950）测试源，使用仓库 CSV/GTest 框架。

## arch22 环境与构建

A2/A3 任务要求 CANN 9.1.0、Netlib BLAS/CBLAS 3.10.0，自验证设备为 Ascend 910B3。以下命令在仓库根目录执行，路径替换为实际安装路径：

```bash
source /path/to/cann/set_env.sh
export LD_LIBRARY_PATH=/path/to/netlib/lib:${LD_LIBRARY_PATH}
export BLAS_DEVICE_ID=0

cmake -S . -B build -DSOC_VERSION=ascend910b3 \
  -DBUILD_TEST=ON -DTEST_NAMES=chpmv -DCMAKE_BUILD_TYPE=Release \
  -DREFBLAS_INCLUDE_DIR=/path/to/netlib/include \
  -DREFBLAS_LIB=/path/to/netlib/lib/libcblas.so.3.10.0 \
  -DREFLAPACK_LIB=/path/to/netlib/lib/liblapack.so.3.10.0
cmake --build build --target chpmv_test -j2
export LD_LIBRARY_PATH="$PWD/build:${LD_LIBRARY_PATH}"
```

## 精度验证

`arch22/chpmv_test.csv` 包含正式任务的 1200 条用例（1000 条精度用例与 200 条性能用例），以及补充的 2 条 stride=8 边界精度用例。输入支持均匀分布 `RANDOM_NORM_5_5`（[-5,5]）、正态分布 `RANDOM_GAUSS_0_1`（N(0,1)）与任务规定的特殊值。`RANDOM_DIAG_IMAG` 保留非零对角虚部，以验证 Hermitian 对角只取实部。

```bash
./build/test/spmv/chpmv/chpmv_test \
  --gtest_filter='Chpmv/ChpmvTest.CsvDriven/*-*TC_PF*' \
  --gtest_output=xml:accuracy.xml > accuracy.log 2>&1
```

Golden 直接调用 Netlib `cblas_chpmv(CblasColMajor, ...)` 的 FP32 复数结果。完整输出的实部、虚部分别执行混合容差比较：rtol=atol=2^-13，匹配率至少 0.99，绝对误差限制为 `max(1e-2,32*ULP)`。非法参数用例检查任务规定的返回码。

`TC_ST_1201`（UPPER、n=128、incx=8、incy=1）和 `TC_ST_1202`（LOWER、n=129、incx=-8、incy=-3）覆盖 `CHPMV_SHORT_X_MAX_STRIDE` 边界及尾块。两例使用非零复数 alpha/beta，执行一次算子后比较 golden 的实部和虚部，并检查输入、保护区与 y 步长空隙。可单独运行：

```bash
./build/test/spmv/chpmv/chpmv_test \
  --gtest_filter='Chpmv/ChpmvTest.CsvDriven/TC_ST_1201:Chpmv/ChpmvTest.CsvDriven/TC_ST_1202'
```

Device 标量与结构参数校验顺序使用以下定向测试：

```bash
./build/test/spmv/chpmv/chpmv_test \
  --gtest_filter='ChpmvTest.ValidationOrder:ChpmvTest.DeviceScalarsFollowStream'
```

Device 标量测试包含同一 stream 上先更新标量再调用算子，覆盖 Host/Device 混合位置、缩放和直接返回。

`PackedBoundaryAndNegativeStride` 和 `DeviceScalarsFollowStream` 包含 n=31/32/33，覆盖 GM 标量兜底的尺寸边界。
GM 标量矩阵读取仅用于 n≤31；更大尺寸在完整 x 缓存无法放入 UB 时使用分块 DMA 向量路径。
该路径按 64 个复数搬运 x，支持正负步长；步长超过 DMA 的 32 位间隔范围时，仅在单个 x 分块内分别搬运有效元素。
Device alpha=0 也保持原有尺寸调度，避免大矩阵绕回标量兜底。

## 性能验证

每条 `TC_PF` 用例预热 5 次，随后执行 10 次。GTest 的 `[PERF]` 行为 aclrtEvent 平均耗时，仅供快速查看调用耗时。

正式验收使用 `msprof op` 的 kernel `Task Duration(us)`：

每组采集 50 条用例，保证同一 kernel 的采样目录数不超过工具单次解析范围：

```bash
python3 - <<'PY'
import csv
import subprocess

with open('test/spmv/chpmv/arch22/chpmv_test.csv') as f:
    cases = [r['case_name'] for r in csv.DictReader(f) if r['case_name'].startswith('TC_PF_')]
for start in range(0, len(cases), 50):
    batch = cases[start:start + 50]
    test_filter = ':'.join('*' + name for name in batch)
    app = './build/test/spmv/chpmv/chpmv_test --gtest_filter=' + test_filter
    subprocess.run(['msprof', 'op', '--replay-mode=application', '--application=' + app,
                    '--aic-metrics=BasicInfo', '--warm-up=0',
                    '--launch-count=' + str(len(batch) * 15),
                    '--output=./prof_chpmv_' + str(start // 50)], check=True)
PY
```

application 模式按 GTest 的原始调用顺序采集。用例代码负责 5 次预热与 10 次采样，工具额外预热设为 0。每例排除前 5 次 kernel 后计算 10 次平均耗时，与正式 `gpu_baseline.csv` 的 `gpu_ms` 比较：`NPU_us <= gpu_ms*1000/0.8`。保留每例采样与平均耗时，报告采用 kernel 时间。

## 其他架构

950 自验步骤见 [算子 README](../../../blas/spmv/README.md#aclblaschpmv)，`run_self_test.py` 与 `run_memcheck.py` 的固定清单面向 arch35。
