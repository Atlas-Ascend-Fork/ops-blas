# Testing GEMM on Atlas A2/A3

[简体中文](README.md)

Install the CANN, GTest, and CBLAS dependencies required by the repository, then run the following command from its root directory. The example targets an Ascend 910B3. For an Ascend 910_9382 on Atlas A3, use `--soc=ascend910_9382`.

```bash
bash build.sh --soc=ascend910b3 --ops=sgemm,cgemm,hgemm --run --device=0
```

The default run includes the repository's SGEMM and CGEMM regression tests and 18 small cases. These cases cover transposition, conjugation, padded leading dimensions, a zero reduction dimension, zero output dimensions, and argument validation across the three APIs. CGEMM also tests scalars in host and device memory. For numerical checks, CBLAS accumulates the reference result in double precision before rounding to the output type. The tests check real values, both components of complex values, column padding, and buffer boundaries.

## Running the community test cases

The community task archive contains 1,000 accuracy cases and 200 performance cases across the three operators. The commands below download and verify the archive, build each operator's test target separately, and run its original CSV. SGEMM registers 401 cases, CGEMM 400, and HGEMM 399. [Download the community task archive](https://www.hiascend.com/p/resource/202611/65f1c7ed628f416ebbb68e9dc9595ce0.zip)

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

For a single-operator build, a CSV without a `func` column uses the target's operator type. When multiple operators share a test executable, set `func` to `sgemm`, `cgemm`, or `hgemm` on each row of a mixed CSV. If that column is absent, the shared executable defaults to `sgemm`.
