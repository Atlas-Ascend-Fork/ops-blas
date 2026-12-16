# aclblasCgemm3m memcheck validation

Run the memory checks with `run_memcheck.py` on Ascend950PR. The [test guide](README.md) gives the build instructions, tool arguments and test groups.

For each run, all requested GTests must complete successfully. Each kernel must have the same number of memcheck start records and clean completion records. A clean completion for one kernel cannot account for a missing completion for another kernel. Missing or unrecognized records and sanitizer diagnostics fail the check.

To run the log-parser regression tests on the host from the repository root, use the following command.

```sh
python3 -m unittest discover -s test/gemm/cgemm3m -p test_memcheck_cpu.py
```
