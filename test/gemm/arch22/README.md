# Atlas A2/A3 GEMM 自测

[English](README_en.md)

安装仓库要求的 CANN、GTest 和 CBLAS 后，从仓库根目录运行。示例使用 Ascend 910B3，A3 的 Ascend 910_9382 使用 `--soc=ascend910_9382`。

```bash
bash build.sh --soc=ascend910b3 --ops=sgemm,cgemm,hgemm --run --device=0
```

默认运行仓库自带的 SGEMM、CGEMM 回归和 18 个小型用例。小型用例覆盖三个接口的转置、共轭、非紧凑前导维度、零归约、零输出维度和参数校验。CGEMM 测试覆盖 Host 和 Device 标量。数值用例使用 CBLAS 以双精度累加，再舍入到输出类型，检查实数或复数各分量、列填充和缓冲区边界。

## 回放社区用例

社区附件包含三种类型合计 1,000 条精度用例和 200 条性能用例。以下示例下载并校验公开附件，分别构建三个单算子测试目标，再逐一回放原始 CSV。SGEMM 注册 401 条、CGEMM 400 条、HGEMM 399 条。[昇腾社区任务附件](https://www.hiascend.com/p/resource/202611/65f1c7ed628f416ebbb68e9dc9595ce0.zip)

```bash
set -e
work=$(mktemp -d)
curl -fL https://www.hiascend.com/p/resource/202611/65f1c7ed628f416ebbb68e9dc9595ce0.zip -o "$work/task.zip"
(cd "$work" && echo 'f5d16686313119b782ae059b522e787b6438516159d101936e46fca39acb1d41  task.zip' | sha256sum -c -)
unzip -q "$work/task.zip" -d "$work"
cases=$(find "$work" -type f -name sgemm_test.csv -printf '%h\n')
cases=$(dirname "$cases")
export BLAS_DEVICE_ID=0
for op in sgemm cgemm hgemm; do
    bash build.sh --soc=ascend910b3 --ops="$op"
    bin="build/test/gemm/$op/${op}_test"
    if [ "$op" = sgemm ]; then bin=build/test/gemm/sgemm_test; fi
    GEMM_TEST_CSV="$cases/$op/${op}_test.csv" \
        "$bin" --gtest_filter="$op/Arch22Gemm.Acceptance/*"
done
```

单算子构建按目标类型读取缺少 `func` 列的 CSV。多个算子共用一个测试二进制时，请在混合用例的 `func` 列逐行填写 `sgemm`、`cgemm` 或 `hgemm`；省略该列时使用仓库原有的 `sgemm` 默认值。
