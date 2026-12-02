# ComplexMatDot算子

## 算子概述

ComplexMatDot（复数矩阵点乘）算子实现了两个复数矩阵的逐元素乘法运算，是 BLAS 基础线性代数库中的扩展算子之一。该算子针对复数运算特性进行了优化，使用 GatherMask 操作高效完成复数矩阵的逐元素乘法。

数学表达式：

```
result[i, j] = matx[i, j] * maty[i, j]
```

包含以下接口：

| 接口名 | 功能简述 |
|--------|---------|
| aclblasComplexMatDot | 复数矩阵逐元素点乘 |

## 算子执行接口

### aclblasComplexMatDot

#### 产品支持情况

- Ascend 950PR / Ascend 950DT：不支持
- Atlas A3 训练系列产品 / Atlas A3 推理系列产品：支持
- Atlas A2 训练系列产品 / Atlas A2 推理系列产品：支持

#### 函数原型

```cpp
aclblasStatus_t aclblasComplexMatDot(
    aclblasHandle_t handle, int m, int n, const aclblasComplex* matx, const aclblasComplex* maty,
    aclblasComplex* result);
```

#### 参数说明

| 参数名 | 输入/输出 | 参数类型 | 说明 |
|--------|----------|---------|------|
| handle | 输入 | aclblasHandle_t | 执行上下文句柄，Host 内存 |
| m | 输入 | int | 矩阵的行数，Host 内存 |
| n | 输入 | int | 矩阵的列数，Host 内存 |
| matx | 输入 | const aclblasComplex* | 复数矩阵，维度为 m x n，Device 内存 |
| maty | 输入 | const aclblasComplex* | 复数矩阵，维度为 m x n，Device 内存 |
| result | 输出 | aclblasComplex* | 复数矩阵，维度为 m x n，Device 内存 |

#### 返回语义

本接口在 `handle` 当前绑定的 stream 中执行，并在函数返回前同步该 stream。返回 `ACLBLAS_STATUS_SUCCESS` 时，`result` 的写入已经完成；stream 同步失败时返回 `ACLBLAS_STATUS_INTERNAL_ERROR`。

#### 约束说明

- `m > 0` 且 `n > 0`，不支持零维度或负维度。
- `m * n` 的结果必须不超过 `0xFFFFFFFF`，乘积按无符号 64 位计算。
- `handle` 不能为 `nullptr`；当 `m`、`n` 均为正数时，`matx`、`maty` 和 `result` 也不能为 `nullptr`。
- `handle` 为空时返回 `ACLBLAS_STATUS_HANDLE_IS_NULLPTR`；其他非法维度、乘积或矩阵指针返回 `ACLBLAS_STATUS_INVALID_VALUE`。
