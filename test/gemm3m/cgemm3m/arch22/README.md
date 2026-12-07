# Atlas A2/A3 上的 aclblasCgemm3m 自验

本目录保留 A2/A3 自验用例和判定口径。仓库当前的测试发现规则会跳过这里的
`cgemm3m_test`，测试构建接入由后续 PR 处理。

## 验证口径

使用 Atlas 800T A2（910B3）、CANN 9.1.0 和 Netlib BLAS 3.10.0。测试链接 Netlib BLAS 和 LAPACK，精度 golden 使用 `cblas_zgemm` 按 FP64 累加，再收窄至 complex64。比较实部、虚部的混合容差及 `ldc` padding。任务定义的 `GAUSS_NORM_0_1` 使用固定均值 0 和标准差 1。

性能用例预热 5 次，再提交 10 次。GTest 输出事件计时的 `avg_us`。正式比较对每次调用的全部算子 kernel Task Duration 求和，再对 10 次取平均。

修订版 CSV 保留 1000 条精度和 200 条性能用例，对 60 条性能用例中低于列主序下界的前导维补到最小合法值。200 条性能判定沿用原包匹配用例的 GPU 耗时，其中 60 条 GPU 数据对应修正前的前导维。
