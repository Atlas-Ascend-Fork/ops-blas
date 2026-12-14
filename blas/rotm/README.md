# Rotm算子

## 算子概述

Modified Givens Rotation 算子，对向量 x 和 y 应用 modified Givens 旋转。

数学表达式：

```
[x[i]; y[i]] := H * [x[i]; y[i]]
```

`param` 的存储顺序为 `[flag, h11, h21, h12, h22]`，`flag` 按下表决定矩阵 `H`：

| flag | 矩阵 `H` | 使用的参数槽位 |
|------|----------|----------------|
| -1 | `[[h11, h12], [h21, h22]]` | `param[1..4]` 分别为 `h11, h21, h12, h22` |
| 0 | `[[1, h12], [h21, 1]]` | `param[2]=h21`, `param[3]=h12` |
| 1 | `[[h11, 1], [-1, h22]]` | `param[1]=h11`, `param[4]=h22` |
| -2 | `[[1, 0], [0, 1]]` | 恒等变换，`param[1..4]` 不参与计算 |

当 `flag=-2` 时，调用成功且 x、y 保持不变。

包含以下接口：

| 接口名 | 功能简述 |
|--------|---------|
| aclblasSrotm | 实数向量 Modified Givens 旋转 |

## 算子执行接口

### aclblasSrotm

#### 产品支持情况

- Ascend 950PR / Ascend 950DT：支持
- Atlas A3 训练系列产品 / Atlas A3 推理系列产品：支持
- Atlas A2 训练系列产品 / Atlas A2 推理系列产品：支持

#### 函数原型

```cpp
aclblasStatus_t aclblasSrotm(aclblasHandle_t handle, int n, float *x, int incx, float *y, int incy, const float *param)
```

#### 参数说明

| 参数名 | 输入/输出 | 参数类型 | 说明 |
|--------|----------|---------|------|
| handle | 输入 | aclblasHandle_t | ops-blas 库上下文句柄，携带 stream，Host 内存 |
| n | 输入 | int | 向量长度，Host 内存 |
| x | 输入/输出 | float*（FP32） | 输入/输出向量 x，Device 内存 |
| incx | 输入 | int | x 的步长（可正可负），Host 内存 |
| y | 输入/输出 | float*（FP32） | 输入/输出向量 y，Device 内存 |
| incy | 输入 | int | y 的步长（可正可负），Host 内存 |
| param | 输入 | const float*（FP32） | 5 个元素的旋转参数数组：[flag, h11, h21, h12, h22]；支持 Host 或 Device 内存，Device 指针会先执行 5 元素 D2H 复制，再由 Host 侧解析 |

#### 约束说明

- n <= 0 时直接返回 ACLBLAS_STATUS_SUCCESS，不读取 x、y、param，也不检查 incx/incy；n > 0 时才执行向量旋转。
- n > 0 时 incx、incy 不能为 0，且不可为 INT32_MIN（步长无合法使用场景，对齐同仓已修口径显式拒绝，issue #1407）。可为正数或负数：逻辑元素 i 的物理下标为 `i * inc`（正步长）或 `(n - 1 - i) * abs(inc)`（负步长）；对应向量至少需要 `1 + (n - 1) * abs(inc)` 个 float 的物理存储空间。n == 1 时无论步长符号，只访问一个元素。
