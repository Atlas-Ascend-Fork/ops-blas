# aclblasCtrttp Hardware Tests

[简体中文](README.md)

Run these tests from the root of the ops-blas repository. The arch22 (Atlas A2/A3, dav-2201) and arch35 (Ascend 950) targets share this test directory.

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
# A2 (910B3)
bash build.sh --ops=ctrttp --soc=ascend910b3
# A3
bash build.sh --ops=ctrttp --soc=ascend910_93
```

## Layout

| Path | Description |
|------|------|
| `arch22/` | A2/A3 tests: `ctrttp_test.cpp`, the 10-column CSV, `ctrttp_param.h` (task-package column contract), `ctrttp_golden.h` (independent CPU reference), `ctrttp_fill_token.h` (strict fill-token parser and complex data generator), and `ctrttp_npu_wrapper.h` |
| `arch35/` | Ascend 950 tests: the 11-column CSV and the shared `../ctrttp_param.h` / `../ctrttp_golden.h` (LAPACK `ctrttp_` golden) |
| `CMakeLists.txt` | Registers the `ctrttp_test` target; `cmake/test.cmake` automatically collects the sources and CSV for the active architecture from `SOC_ARCH_DIRS` |

## Test coverage

`arch22/ctrttp_test.csv` comes from the task package and has 10 columns:

```text
case_name,description,uplo,n,a_fill,lda,expect_result,nullA,nullAP,random_seed
```

There are 1205 cases. Of the 1200 original task-package cases, the expectation of `TC_ED_022` (`n=0, lda=0`) is updated to `ACLBLAS_STATUS_INVALID_VALUE` to match the unified cross-architecture contract. Five cases are appended at the end of `TC_ED` (`TC_ED_037` to `TC_ED_041`: invalid `uplo`, invalid `uplo` with `n=0`, both A and AP null, negative `lda` with `n=0`, and `LOWER n=0 lda=0`). In total there are 1005 accuracy cases (`TC_L0` 4, `TC_PW` 960, `TC_ED` 41) and 200 performance cases (`TC_PF`). They cover `UPPER/LOWER`, 122 values of n (1...8192 and neighborhoods of powers of two), `lda = n / n+1 / n+8 / n+64`, `lda` below the lower bound/zero/negative, `n=0`, `n=-1`, null A/AP, and the 8 fill tokens.

The validation semantics and error codes on `arch22` are now unified with arch35/cuBLAS (see `include/cann_ops_blas.h` and `blas/trttp/README.md`). The precision contract (a pure copy, checked bit-exact) is: all n(n+1)/2 elements of AP are compared component-wise by real/imaginary bit pattern; the 64 guard elements after the packed length in AP must keep their sentinels; the entire physical storage of A (including the other triangle and lda padding rows, prefilled with NaN/±Inf sentinels) must be bitwise unchanged before and after the call. CSV negative cases use the `nullA`/`nullAP` columns to pass either a valid device buffer or `nullptr` for A/AP independently, and `lda`-invalid cases pass valid A/AP buffers so the rejection can only come from `lda`; the tests also check that rejected calls launch no kernel and do not modify caller memory. `a_fill` is parsed strictly by `ctrttp_fill_token.h`; an unknown or malformed token throws during parameter construction instead of silently degrading to `INDEX`/uniform random data. Performance cases run 5 warmups followed by 10 `aclrtEvent` timings and print `[PERF] case=… avg_us=…` (including host launch overhead, for cross-checking only).

## Running

```bash
# Full accuracy run (TC_PF excluded by default)
python3 test_cases/verify_accuracy.py --repo <ops-blas> --soc ascend910b3
# Reuse existing build artifacts after installing/replacing only the CSV
python3 test_cases/verify_accuracy.py --repo <ops-blas> --soc ascend910b3 --skip-build --csv ./ctrttp_test.csv
# Performance cross-check (not an official acceptance metric)
python3 test_cases/verify_performance.py --repo <ops-blas> --soc ascend910b3 --skip-build
```

You can also run GTest directly:

```bash
cd build/test/trttp/ctrttp
./ctrttp_test --gtest_filter='*TC_*:-*TC_PF_*'
./ctrttp_test --gtest_filter='CtrttpTest.*'
```

## Official performance methodology

Task book §3.3: use `msprof op` to collect the kernel `Task Duration(us)` of each case. The 5 warmup launches are excluded; the remaining 10 valid samples are averaged and compared kernel-to-kernel with the GPU kernel-only `gpu_ms` from `gpu_baseline.csv`, requiring `ratio = gpu_ms/(npu_us/1000) ≥ 0.8`. The `[PERF]` `avg_us` includes host launch overhead and is only a quick regression indicator, not a substitute for that measurement.
