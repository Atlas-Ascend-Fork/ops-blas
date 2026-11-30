# CSBMV arch22 测试门禁

`csbmv_test.csv` 保存可复现的功能用例，包含块边界规模、负步长和大步长成功路径。运行以下脚本可以在设备测试之后保留机器可读的门禁结果：

```bash
python3 run_self_test.py --log csbmv_test.log
python3 run_memcheck.py --log csbmv_memcheck.log
```

也可以把测试命令交给 memcheck 包装器：

```bash
python3 run_memcheck.py -- mssanitizer --tool=memcheck ./csbmv_test
```

脚本分别生成 `summary.json` 和 `memcheck_summary.json`。前者检查用例数量、边界规模、大步长用例及日志中的精度记录；后者检查外部 memcheck 命令的退出状态和 `WARNING`/`ERROR` 诊断。
