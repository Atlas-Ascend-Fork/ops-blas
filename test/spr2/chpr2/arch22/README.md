# aclblasChpr2 arch22 测试

`chpr2_test.csv` 收录 A2/A3 任务的 1000 个常规精度输入、200 个性能形状以及 6 个 cuBLAS 特殊值输入。保留仓内两个 n=1200 的跨块回归。每个形状均通过公开 API 核对返回码、输入缓冲区和 packed 输出。常规数值的参考结果由 Netlib BLAS 3.10.0 的 C 接口计算。

## 冻结的特殊值参考

任务附件使用 NVIDIA GeForce RTX 3080 Ti、CUDA 13.2、cuBLAS 13.3.0.5 调用 `cublasChpr2` 生成 `TC_SP_000` 至 `TC_SP_005` 的输出。测试按附件的 xorshift32 和 Box-Muller 规则及逐例 seed 生成输入。

六份 packed 输出各自的对角、非对角分量在对应区域内具有相同的参考值。`chpr2_cublas_reference.csv` 的四个数值列由附件的六个二进制 golden 逐元素核对后压缩得到。测试仍检查每个元素的实部和虚部，NaN 仅匹配 NaN，Inf 要求同号；有限分量按附件规定的绝对和相对容差判定。

## 运行

按[仓内 ST 指南](../../../../docs/zh/develop/st_develop_guide.md)为目标 SOC 构建 `chpr2_test` 后，在构建目录执行：

```bash
./test/spr2/chpr2/chpr2_test
./test/spr2/chpr2/chpr2_test --gtest_filter='*TC_SP_*'
```

合并运行器 `blas_all_test` 也可通过同一 GTest 过滤表达式运行六条专项。CSV 中 `TC_PF_*` 在上述命令下执行功能对比；正式性能计时使用 msprof 的 kernel Task Duration。
