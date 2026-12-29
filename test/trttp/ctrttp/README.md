# aclblasCtrttp 实卡测试

[English](README_en.md)

从 ops-blas 仓库根目录运行，目标架构 arch22（Atlas A2/A3，dav-2201）与 arch35（Ascend 950）共用本用例目录。

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
# A2（910B3）
bash build.sh --ops=ctrttp --soc=ascend910b3
# A3
bash build.sh --ops=ctrttp --soc=ascend910_93
```

## 目录

| 路径 | 说明 |
|------|------|
| `arch22/` | A2/A3 测试：`ctrttp_test.cpp`、10 列 CSV、`ctrttp_param.h`（任务包列契约）、`ctrttp_golden.h`（独立 CPU 参考）、`ctrttp_fill_token.h`（严格 fill token 解析与复数数据生成器）、`ctrttp_npu_wrapper.h` |
| `arch35/` | Ascend 950 测试：11 列 CSV 与共享 `../ctrttp_param.h` / `../ctrttp_golden.h`（LAPACK `ctrttp_` golden） |
| `CMakeLists.txt` | 注册 `ctrttp_test` 目标；`cmake/test.cmake` 按 `SOC_ARCH_DIRS` 自动收集当前架构源与 CSV |

## 用例口径

`arch22/ctrttp_test.csv` 由任务用例包提供，10 列：

```text
case_name,description,uplo,n,a_fill,lda,expect_result,nullA,nullAP,random_seed
```

共 1205 条：任务包原始 1200 条中 `TC_ED_022`（`n=0, lda=0`）的期望按跨架构统一契约改为 `ACLBLAS_STATUS_INVALID_VALUE`；另在 `TC_ED` 末尾补充 5 条（`TC_ED_037`～`TC_ED_041`：非法 `uplo`、`n=0` 非法 `uplo`、A/AP 同时为空、`n=0` 负 `lda`、`LOWER n=0 lda=0`）。合计精度 1005 条（`TC_L0` 4、`TC_PW` 960、`TC_ED` 41）+ 性能 200 条（`TC_PF`），覆盖 `UPPER/LOWER`、122 档 n（1…8192 及 2 的幂邻域）、`lda = n / n+1 / n+8 / n+64`、`lda` 下界/0/负值、`n=0`、`n=-1`、空 A/AP 与 8 个 fill token。

`arch22` 的校验语义与错误码已与 arch35/cuBLAS 统一（详见 `include/cann_ops_blas.h` 与 `blas/trttp/README.md`）。校验口径（纯搬运按 bit-exact）：AP 的 n(n+1)/2 个元素逐元素比对实部/虚部位模式；AP 压缩长度后 64 个保护元素保持哨兵；A 的完整物理区域（含另一三角与 lda padding 行，预置 NaN/±Inf 哨兵）调用前后逐位不变。CSV 负面用例按 `nullA`/`nullAP` 列分别给 A/AP 传入有效设备缓冲区或 `nullptr`，`lda` 非法的用例传入有效 A/AP 缓冲区，以确认拒绝只来自 `lda`；并校验拒绝路径不发射 kernel、不修改调用方内存。`a_fill` 由 `ctrttp_fill_token.h` 严格解析，未知或格式错误的 token 在参数构造期抛出，不再静默退化为 `INDEX`/均匀随机数据。性能用例另做 warmup 5 + 10 次 `aclrtEvent` 计时并打印 `[PERF] case=… avg_us=…`（含下发开销，仅供交叉验证）。

## 运行

```bash
# 全量精度（默认排除 TC_PF）
python3 test_cases/verify_accuracy.py --repo <ops-blas> --soc ascend910b3
# 仅安装/替换 CSV 后复用已有产物
python3 test_cases/verify_accuracy.py --repo <ops-blas> --soc ascend910b3 --skip-build --csv ./ctrttp_test.csv
# 性能交叉验证（非正式判据）
python3 test_cases/verify_performance.py --repo <ops-blas> --soc ascend910b3 --skip-build
```

也可直接运行 GTest：

```bash
cd build/test/trttp/ctrttp
./ctrttp_test --gtest_filter='*TC_*:-*TC_PF_*'
./ctrttp_test --gtest_filter='CtrttpTest.*'
```

## 正式性能口径

任务书 §3.3：`msprof op` 采集单 case kernel `Task Duration(us)`，warmup 5 次不计入，取后续 10 个有效样本算术平均，与 `gpu_baseline.csv` 的 GPU kernel-only `gpu_ms` 做 kernel-to-kernel 对比，要求 `ratio = gpu_ms/(npu_us/1000) ≥ 0.8`。`[PERF]` 的 `avg_us` 含宿主下发开销，只作快速回归，不能替代该口径。
