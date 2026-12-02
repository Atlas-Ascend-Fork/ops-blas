# GemmGroupedBatched算子

## 算子概述

分组批量矩阵乘法（GEMM Grouped Batched），对多个分组内各批次矩阵独立执行 GEMM 运算，是 BLAS Level 3 核心算子之一。每个分组可拥有不同的 (m, n, k, transa, transb, alpha, beta, lda, ldb, ldc) 参数以及 groupSize 个批次。所有矩阵采用列主序（Column-Major）存储。

数学表达式：

```
C[i] = alpha[g] * op(A[i]) * op(B[i]) + beta[g] * C[i]
```

其中 `i` 属于分组 `g`，`op(A)` / `op(B)` 由 transa / transb 决定：`N` 为不转置，`T` 为转置。

包含以下接口：

| 接口名 | 功能简述 |
|--------|---------|
| aclblasSgemmGroupedBatched | 单精度浮点分组批量矩阵乘法 |

## 算子执行接口

### aclblasSgemmGroupedBatched

#### 产品支持情况

- Ascend 950PR / Ascend 950DT：支持
- Atlas A3 训练系列产品 / Atlas A3 推理系列产品：支持
- Atlas A2 训练系列产品 / Atlas A2 推理系列产品：支持

#### 函数原型

```cpp
aclblasStatus_t aclblasSgemmGroupedBatched(aclblasHandle_t handle, int groupCount, const aclblasOperation_t* transaArray, const aclblasOperation_t* transbArray, const int* mArray, const int* nArray, const int* kArray, const float* alphaArray, const float* const* Aarray, const int* ldaArray, const float* const* Barray, const int* ldbArray, const float* betaArray, float* const* Carray, const int* ldcArray, const int* groupSizeArray)
```

#### 参数说明

| 参数名 | 输入/输出 | 参数类型 | 说明 |
|--------|----------|---------|------|
| handle | 输入 | aclblasHandle_t | ops-blas 库上下文句柄，Host 内存 |
| groupCount | 输入 | int | 分组数量，Host 内存 |
| transaArray | 输入 | const aclblasOperation_t* | 每组的 A 矩阵操作类型数组，当前支持 N/T，Host 内存 |
| transbArray | 输入 | const aclblasOperation_t* | 每组的 B 矩阵操作类型数组，当前支持 N/T，Host 内存 |
| mArray | 输入 | const int* | 每组的输出行数数组，Host 内存 |
| nArray | 输入 | const int* | 每组的输出列数数组，Host 内存 |
| kArray | 输入 | const int* | 每组的内积维度数组，Host 内存 |
| alphaArray | 输入 | const float* | 每组的标量乘数数组（float），Host 内存 |
| Aarray | 输入 | const float* const* | A 矩阵指针数组（Host 侧数组，元素为 Device 矩阵地址），长度 = sum(groupSize[g])，Host 内存 |
| ldaArray | 输入 | const int* | 每组的 A 矩阵 leading dimension 数组，Host 内存 |
| Barray | 输入 | const float* const* | B 矩阵指针数组（Host 侧数组，元素为 Device 矩阵地址），长度 = sum(groupSize[g])，Host 内存 |
| ldbArray | 输入 | const int* | 每组的 B 矩阵 leading dimension 数组，Host 内存 |
| betaArray | 输入 | const float* | 每组的标量乘数数组（类型与 alphaArray 一致），Host 内存 |
| Carray | 输入/输出 | float* const* | C 矩阵指针数组（Host 侧数组，元素为 Device 矩阵地址），长度 = sum(groupSize[g])，Host 内存 |
| ldcArray | 输入 | const int* | 每组的 C 矩阵 leading dimension 数组，Host 内存 |
| groupSizeArray | 输入 | const int* | 每组的批次数量数组，Host 内存 |

#### 约束说明

- groupCount >= 0
- m, n, k >= 0（每组）
- groupSize >= 0（每组）
- lda >= max(1, transa=N 时为 m, transa=T 时为 k)
- ldb >= max(1, transb=N 时为 k, transb=T 时为 n)
- ldc >= max(1, m)
- Aarray/Barray/Carray 为 Host 侧指针数组，元素指向 Device 上的矩阵数据；不可传入 Device 侧指针数组
- alpha=0 时跳过矩阵乘法，仅执行 C = beta * C
- k=0 时等效为 C = beta * C
- transa/transb 各支持 N/T，组合为 NN / NT / TN / TT 四种

#### 执行、同步与工作区

- Atlas A2/A3（arch22）在参数校验后将计算任务排入 handle 绑定的 stream，并在入队后返回。成功返回不表示 Device 上的 C 已完成；读取 C 或释放、复用矩阵对应的 Device 内存前，需同步该 stream。该路径将分组参数和矩阵地址封装在 kernel 参数中，不从 handle workspace 申请 grouped metadata scratch。
- Ascend 950（arch35）使用 handle 的有效 workspace 保存 tiling、分组参数以及 A/B/C 指针数组的 Device scratch，所需空间随 groupCount 和所有 groupSize 之和增长。workspace 不足时返回 `ACLBLAS_STATUS_EXECUTION_FAILED`；可通过 `aclblasSetWorkspace` 提供更大的 Device workspace。计算 kernel 仍排入 handle 绑定的 stream，成功返回后读取 C 或释放、复用矩阵对应的 Device 内存前，需同步该 stream。

#### 调用示例

示例代码如下，仅供参考，具体编译和执行过程请参考[编译与运行样例](../../docs/zh/develop/compile_and_run_example.md)。

```cpp
#include "acl/acl.h"
#include "cann_ops_blas.h"

// 初始化 ACL 和 handle
aclInit(nullptr);
aclrtSetDevice(0);
aclblasHandle_t handle = nullptr;
aclblasCreate(&handle);

// 定义 2 个分组
int groupCount = 2;

// 分组 0: 4×4 GEMM, NN, 3 个 batch
// 分组 1: 8×8 GEMM, TN, 2 个 batch
aclblasOperation_t transaArray[] = {ACLBLAS_OP_N, ACLBLAS_OP_T};
aclblasOperation_t transbArray[] = {ACLBLAS_OP_N, ACLBLAS_OP_N};
int mArray[]      = {4, 8};
int nArray[]      = {4, 8};
int kArray[]      = {4, 4};
float alphaArray[] = {1.0f, 1.0f};
float betaArray[]  = {0.0f, 1.0f};
int ldaArray[]     = {4, 4};   // 分组0: trans=N, lda>=m=4; 分组1: trans=T, lda>=k=4
int ldbArray[]     = {4, 4};
int ldcArray[]     = {4, 8};
int groupSizeArray[] = {3, 2};

// 本例最大矩阵为 8×8；Host 指针数组中的每项必须指向有效的 Device 矩阵。示例末尾重置设备以释放这些缓冲区。
constexpr int matrixBufferBytes = 64 * sizeof(float);
void* dA[5] = {nullptr};
void* dB[5] = {nullptr};
void* dC[5] = {nullptr};
const float* Aarray[5] = {nullptr};
const float* Barray[5] = {nullptr};
float*       Carray[5] = {nullptr};
for (int i = 0; i < 5; ++i) {
    aclrtMalloc(&dA[i], matrixBufferBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&dB[i], matrixBufferBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&dC[i], matrixBufferBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMemset(dA[i], matrixBufferBytes, 0, matrixBufferBytes);
    aclrtMemset(dB[i], matrixBufferBytes, 0, matrixBufferBytes);
    aclrtMemset(dC[i], matrixBufferBytes, 0, matrixBufferBytes);
    Aarray[i] = static_cast<const float*>(dA[i]);
    Barray[i] = static_cast<const float*>(dB[i]);
    Carray[i] = static_cast<float*>(dC[i]);
}

aclblasStatus_t ret = aclblasSgemmGroupedBatched(
    handle, groupCount,
    transaArray, transbArray, mArray, nArray, kArray,
    alphaArray, Aarray, ldaArray,
    Barray, ldbArray, betaArray,
    Carray, ldcArray, groupSizeArray);

// 清理
aclblasDestroy(handle);
aclrtResetDevice(0);
aclFinalize();
```

