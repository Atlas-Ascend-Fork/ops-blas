# `aclblasCsbmv`（arch22）

## 算子概述

`aclblasCsbmv` 用于计算复数单精度对称带状矩阵与向量的乘法：

```text
y = alpha * A * x + beta * y
```

其中 `A` 为 complex64 对称带状矩阵，满足 `A = A^T`。镜像元素直接复制，不执行共轭，因此本算子语义区别于 Hermitian 带状矩阵乘法。

本文件说明 `blas/sbmv/arch22/` 下的 `aclblasCsbmv` arch22（`dav-2201`）实现。

## 产品支持范围

| 产品 | 实现架构 | 是否支持 |
|------|----------|:---:|
| Ascend 950PR | 已有实现 | 支持 |
| Ascend 950DT | — | 暂未验证 |
| Atlas A3 训练系列产品 | arch22 | 支持 |
| Atlas A3 推理系列产品 | arch22 | 支持 |
| Atlas A2 训练系列产品 | arch22 | 支持 |
| Atlas A2 推理系列产品 | arch22 | 支持 |
| Atlas 200I/500 A2 推理产品 | — | 不支持 |
| 其他 Atlas 产品 | — | 不支持 |

本 PR 新增的是 Atlas A2/A3 的 arch22 实现；Ascend 950PR 的支持沿用仓库已有实现。

## 接口

```cpp
aclblasStatus_t aclblasCsbmv(
    aclblasHandle_t handle, aclblasFillMode_t uplo,
    int n, int k,
    const aclblasComplex* alpha,
    const aclblasComplex* A, int lda,
    const aclblasComplex* x, int incx,
    const aclblasComplex* beta,
    aclblasComplex* y, int incy);
```

`aclblasComplex` 使用公共头文件中的 complex64 类型，布局为交错的 `real` 和 `imag` 两个 FP32 分量。标量 `alpha`、`beta` 在 Host 侧传入；矩阵和向量数据位于 Device 内存，调用按照绑定到 handle 的 Stream 异步发起。

## 带状存储与语义

矩阵按列主序存储一个三角带：

- `UPPER`：有效元素使用 `A[k + i - j + lda * j]`，其中 `i <= j`。
- `LOWER`：有效元素使用 `A[i - j + lda * j]`，其中 `i >= j`。
- 未存储的镜像元素按 `A[i][j] = A[j][i]` 读取，不取共轭。
- `lda >= k + 1`；当 `k >= n` 时，UPPER 主对角线仍位于物理第 `k` 行。
- `lda` 大于 `k + 1` 时，padding 区域不会参与计算。

向量支持正、负和非连续步长。`incx` 与 `incy` 不能为零；`INT_MIN` 步长也会被拒绝以避免绝对值计算溢出。

## 实现方案

- Device 采用 AIV-only Kernel，每个 Block 独立负责一组输出行。
- Host 根据运行时 AIV 数量选择最多 `min(n, AIVCoreNum)` 个 Block。
- 窄带场景按连续行分配，保留访问局部性；宽带场景按循环行分配，均衡边缘行和内部行的工作量。
- 每个输出元素只有唯一 Block 写回，不使用原子操作、跨核归约或额外 workspace。
- 对存储三角带内的访问直接按物理带状下标读取；对镜像半区访问交换行列索引后读取同一复数值，不进行虚部取反。
- 宽带长归约启用补偿 FP32 累加；非有限值回退普通 IEEE 加法，以保持 NaN/Inf 传播。
- `alpha=0` 时跳过 A/x 读取，`beta=0` 时跳过旧 y 读取；`alpha=0,beta=1` 直接返回成功。

## 参数校验

Host 侧校验以下条件：

- `handle`、`alpha`、`beta`、`A`、`x`、`y` 不能为空。
- `uplo` 必须为 `ACLBLAS_UPPER` 或 `ACLBLAS_LOWER`。
- `n >= 0`、`k >= 0`、`k != INT_MAX`、`lda >= k + 1`。
- `incx != 0`、`incy != 0`，且二者不能为 `INT_MIN`。
- `n == 0` 在结构参数、指针和地址范围校验完成后返回成功，不启动 Kernel。
- A、x、y 的字节范围计算不能溢出；A 与 x 都是只读输入，可以重叠，y 不得与 A 或 x 重叠。

非法参数返回 `ACLBLAS_STATUS_INVALID_VALUE`；空 handle 返回对应的 handle 错误码；Kernel 启动失败返回 `ACLBLAS_STATUS_EXECUTION_FAILED`。

## 目录结构

```text
blas/sbmv/arch22/
├── README.md
├── csbmv_host.cpp
├── csbmv_kernel.cpp
├── csbmv_kernel.h
└── csbmv_tiling_data.h

test/sbmv/csbmv/
├── CMakeLists.txt
├── csbmv_golden.h
├── csbmv_param.h
└── arch22/
    ├── csbmv_npu_wrapper.h
    ├── csbmv_test.cpp
    ├── csbmv_test.csv
    ├── README.md
    ├── run_memcheck.py
    └── run_self_test.py
```

## 构建与运行

在配置好 CANN 环境并连接 arch22 设备后执行：

```bash
bash build.sh --ops=csbmv --soc=ascend910_93
bash build.sh --ops=csbmv --soc=ascend910_93 --run
```

也可以使用 CMake 显式构建测试：

```bash
cmake -S . -B build \
  -DSOC_VERSION=ascend910_93 \
  -DBUILD_TEST=ON \
  -DTEST_NAMES=csbmv
cmake --build build --parallel
build/test/sbmv/csbmv/csbmv_test
```

测试覆盖 UPPER/LOWER、复数实部和虚部、`k=0`、`k>=n`、padding、正负步长、alpha/beta 快路径、非法参数、NaN/Inf、A/x 只读别名以及 y 相关重叠检查。

## 相关文件

- 公共接口：`include/cann_ops_blas.h`
- 算子族说明：`blas/sbmv/README.md`
- 测试入口：`test/sbmv/csbmv/CMakeLists.txt`
