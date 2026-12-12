# Testing aclblasCtpttr on Ascend hardware

[简体中文](README.md)

## Atlas A2/A3

Load the CANN environment and build from the repository root. The following example targets the Ascend 910B3 used for performance acceptance.

```bash
source /usr/local/Ascend/cann-9.1.0/set_env.sh
bash build.sh --ops=ctpttr --soc=ascend910b3
build/test/tpttr/ctpttr/ctpttr_test '--gtest_filter=*-*/TC_PF_*'
```

The accuracy cases are in [arch22/ctpttr_test.csv](arch22/ctpttr_test.csv). The CPU unpacks `AP` using the triangular index formula in section 3.2 of the task specification to generate expected results.
The test compares both complex components bit for bit and checks the input, the unselected triangle, column padding, and buffer guards. The data layout matches cuBLAS `cublasCtpttr`.

Set `CTPTTR_NETLIB_LIBRARY` to the absolute path of Netlib LAPACK 3.10.0 for the cross-check described in section 3.1. The library's dependencies must be available to the dynamic loader.
The formula in section 3.2 determines the accuracy result. For each valid nonempty case, the test gives Netlib the original input and initial output and compares the two CPU reference results bit for bit.
Each such case calls the NPU once. Empty matrices and invalid arguments are checked against the API requirements.

```bash
CTPTTR_NETLIB_LIBRARY=/path/to/liblapack.so.3.10.0 \
  build/test/tpttr/ctpttr/ctpttr_test '--gtest_filter=*-*/TC_PF_*'
```

The run also covers special values, argument validation order, and overlapping buffers.
The overlap check verifies that the call and stream synchronization complete. Callers must supply disjoint buffers.

Performance cases use the `TC_PF_` prefix in the CSV. Reference timings are in [arch22/gpu_baseline.csv](arch22/gpu_baseline.csv). The following command profiles one task case.

```bash
msprof op --warm-up=0 --launch-count=15 --aic-metrics=BasicInfo \
  build/test/tpttr/ctpttr/ctpttr_test '--gtest_filter=*/TC_PF_001'
```

The first five calls warm up the device. Average the next ten `Task Duration(us)` readings and compare the result with 1.25 times the task's A100 `cublasCtpttr` kernel time.
Use the printed `avg_us` for regression checks and the device profiler's `Task Duration(us)` for acceptance.

## Ascend 950PR

Run the following commands from the ops-blas repository root on an Ascend 950PR with CANN 9.1.

```bash
# Set CANN_HOME to the directory that contains set_env.sh.
CANN_HOME=/usr/local/Ascend/cann-9.1.0
source "$CANN_HOME/set_env.sh"
TRIANGULAR_VERIFY_PERF=1 bash build.sh --ops=ctpttr --soc=ascend950 --run
```

The cases and H100 reference timings are in `arch35/`. The checks compare the bit patterns of both complex components and verify the input, the unselected triangle, column padding, and trailing buffer guards.

When collecting samples with `msprof op`, unset `TRIANGULAR_VERIFY_PERF` and select one performance case with `--gtest_filter`. Each case launches the operator ten times.

With `TRIANGULAR_VERIFY_PERF=1`, `PerformanceBaselineCases` times all 200 rows in [arch35/gpu_baseline.csv](arch35/gpu_baseline.csv) and prints diagnostics. It averages 100 calls after 10 warmups.
The four `ctpttr-base-*` cases assert that the mean NPU time is at most 2.5 times the H100 baseline, consistent with ctbmv and cgerc.
The `ctpttr-perf-*` cases report timings. Thresholds for those cases are pending calibration by size range on the target system.
