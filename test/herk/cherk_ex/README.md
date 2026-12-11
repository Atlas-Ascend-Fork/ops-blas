# aclblasCherkEx 自测

在仓库根目录加载 CANN 环境，选择 Ascend 950PR。参考库使用 Netlib 3.10.0 的
`libcblas` 与 `libblas`，可用 `ldd` 确认测试程序使用的库路径。
以下示例在第 0 张设备上运行。

```bash
# NETLIB 指向 Netlib BLAS 3.10.0 安装目录，其中含 include/cblas.h 和 lib/libcblas.so。
export LD_LIBRARY_PATH="$NETLIB/lib:$LD_LIBRARY_PATH"
cmake -S . -B build -DSOC_VERSION=ascend950 -DBUILD_TEST=ON -DTEST_NAMES=cherk_ex \
  -DCMAKE_BUILD_TYPE=Release -DASCEND_CANN_PACKAGE_PATH="$ASCEND_HOME_PATH" \
  -DOPS_BLAS_REFBLAS_MODE=system -DREFBLAS_INCLUDE_DIR="$NETLIB/include" \
  -DREFBLAS_LIB="$NETLIB/lib/libcblas.so" -DREFLAPACK_LIB:STRING=
cmake --build build --target cherk_ex_test -j4
export BLAS_DEVICE_ID=0
bin=./build/test/herk/cherk_ex/cherk_ex_test
"$bin" --gtest_filter='*-*TC_PF_*'
"$bin" --gtest_filter='*TC_PF_*'
```

[官方用例](arch35/cherk_ex_test.csv) 包含 1000 条精度及参数用例、200 条性能用例。
精度参考为列主序的 `cblas_cherk`。complex-int8 的两个有符号分量分别转换为
FP32。实部与虚部分别统计混合误差，绝对和相对阈值均为 $2^{-13}$，通过比例
至少为 99%，且每个分量的误差不得超过 $\max(0.01,32\,\mathrm{ULP})$。
测试同时逐字节检查另一三角和列填充。设置 `CHERK_EX_FREEZE_DIR` 可按用例导出输入和参考输出。

性能测试预热 5 次，再执行 10 次。测试程序打印的 `[PERF]` 来自 ACL 事件，供回归使用。
正式性能验收使用 950PR 上 `msprof op` 的 kernel task duration。
若一次调用启动多个 kernel，各 kernel 时长之和为该次调用耗时。

```bash
python3 test/herk/cherk_ex/profile_cases.py --binary "$bin" --library build/libops_blas.so \
  --device 0 --output ./prof_cherk_ex
```

脚本调用 `msprof op --aic-metrics=BasicInfo`。每组保留原始 GTest 日志和
`OpBasicInfo*.csv`，按 kernel 名与启动序号匹配每次调用，再把第 6 至 15 次的
各核耗时相加。结果写入 `performance.csv`。在相同构建上使用原命令可继续上次采集。
单例复核可加 `--select TC_PF_1145`，此时采集器先跳过五次预热，只保存随后十次。

与[官方 GPU 基线](arch35/gpu_baseline.csv)的 `gpu_ms` 统一单位后比较。
每个用例的 NPU 耗时须不超过 GPU 的 2.5 倍，
所有用例的 GPU/NPU 耗时比算术平均须至少为 0.5。

## 冻结数据复验

解压验收包的冻结数据后，`CHERK_EX_CASEPACK` 指向包含 `inputs/` 和 `golden/` 的目录。
以下目标逐例读取冻结的 A、初始 C 和 Netlib 参考 C，并使用与常规精度测试相同的
分量阈值及三角区写保护检查。

```bash
cmake --build build --target cherk_ex_frozen_test -j4
export CHERK_EX_CASEPACK=/path/to/aclblasCherkEx-data
export CHERK_EX_CASE_CSV="$PWD/test/herk/cherk_ex/arch35/cherk_ex_test.csv"
build/test/herk/cherk_ex/cherk_ex_frozen_test
```
