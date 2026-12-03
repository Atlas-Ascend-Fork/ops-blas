# aclblasCherk3mEx 自验

在 950PR 上安装 CANN 9.1 或以上版本、GoogleTest、Netlib BLAS 3.10 和 LAPACK 开发包，从 ops-blas 仓根目录执行：

```bash
source /usr/local/Ascend/cann/set_env.sh
bash build.sh --soc=ascend950 --ops=cherk3m_ex
cmake --build build --target cherk3m_ex_test -j8
b=build/test/herk/cherk3m_ex/cherk3m_ex_test
"$b" --gtest_filter='-*TC_PF_*'
```

精度覆盖附件的 1000 行。GTest 独立校验空句柄。随机种子取自 CSV，int8 输入先逐分量提升，以 Netlib CBLAS HERK 生成 golden。有限普通输入采用 zherk 后收窄，极值溢出按 cherk 的 FP32 语义核对。实部、虚部分别输出混合容差匹配率和最大绝对误差，并检查未引用三角和填充字节。

性能覆盖附件 200 行及两条补充 int8 用例。每条调用预热 5 次、采样 10 次。多阶段路径合计解交错、三乘积和写回的设备耗时。补充 int8 行使用对应 complex64 标杆，单独列出。
