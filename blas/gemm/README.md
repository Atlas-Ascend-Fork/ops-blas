# Gemm算子

## 算子概述

aclblasSgemm / aclblasCgemm / aclblasCgemmEx / aclblasHgemm 算子实现了通用矩阵乘法，核心运算为 C = alpha * op(A) * op(B) + beta * C。aclblasSgemm 支持单精度（FP32）数据类型，aclblasCgemm 支持复数单精度（COMPLEX64，每个复数由两个 FP32 分量组成）数据类型，aclblasCgemmEx 在此基础上允许 A/B/C 独立选择 FP32 / COMPLEX64 / FP16 / COMPLEX32 元素类型，aclblasHgemm 支持半精度（FLOAT16）数据类型（FLOAT32 累加）。均采用 BLAS 标准列主序存储。

数学表达式：

```
C = alpha * op(A) * op(B) + beta * C
```

其中：
- op(A) = A（transA = ACLBLAS_OP_N）、A^T（transA = ACLBLAS_OP_T）或 A^H（transA = ACLBLAS_OP_C，FP32 实数场景下等价于 A^T）
- op(B) = B（transB = ACLBLAS_OP_N）、B^T（transB = ACLBLAS_OP_T）或 B^H（transB = ACLBLAS_OP_C，FP32 实数场景下等价于 B^T）
- A 为 M×K 矩阵，B 为 K×N 矩阵，C 为 M×N 矩阵

包含以下接口：

| 接口名 | 功能简述 |
|--------|---------|
| aclblasHgemmStridedBatched | 半精度固定步长批量矩阵乘法，FP32累加 |
| aclblasSgemm | 单精度（FP32）通用矩阵乘法，支持矩阵转置和 alpha/beta 缩放 |
| aclblasCgemm | 复数单精度（COMPLEX64）通用矩阵乘法，支持矩阵转置和 alpha/beta 缩放 |
| aclblasCgemm3mStridedBatched | COMPLEX64 固定步长批量 GEMM，使用三次实数乘积 |
| aclblasCgemmEx | 扩展复数通用矩阵乘法，A/B/C 可独立指定元素类型（Ascend 950） |
| aclblasCgemm3m | 复数单精度三乘法通用矩阵乘法（950PR） |
| aclblasHgemm | 半精度（FLOAT16）通用矩阵乘法，支持矩阵转置和 alpha/beta 缩放，FLOAT32 累加 |

## 算子执行接口

### aclblasHgemmStridedBatched

#### 产品支持情况

| 产品 | 支持情况 |
| --- | --- |
| Ascend 950PR | 支持 |

#### 函数原型

```cpp
aclblasStatus_t aclblasHgemmStridedBatched(aclblasHandle_t handle, aclblasOperation_t transa, aclblasOperation_t transb, int m, int n, int k, const aclblasHalf* alpha, const aclblasHalf* A, int lda, int64_t strideA, const aclblasHalf* B, int ldb, int64_t strideB, const aclblasHalf* beta, aclblasHalf* C, int ldc, int64_t strideC, int batchCount)
```

公共头`include/cann_ops_blas.h`中的`aclblasHalf`保存IEEE754 binary16位模式，底层为16位无符号存储类型；例如1.0为`0x3c00`，不能把整数1的位模式当成半精度1.0。alpha/beta指向Host半精度标量，A/B/C指向Device半精度缓冲。

对每个batch b计算`C_b=alpha*op(A_b)*op(B_b)+beta*C_b`，矩阵为列主序，元素地址为`base+b*stride+row+column*ld`。步长单位是元素而非字节，取非负int64_t；N/T/C均支持，实数C等价于T。A物理行数在N时为m、T/C时为k；B物理行数在N时为k、T/C时为n；相应ld至少为max(1,物理行数)，ldc至少为max(1,m)。A/B可共享只读存储，包括零步长；C的逻辑输出批次应互不重叠。

先校验句柄、枚举、非负尺寸/批数、ld、stride和标量指针，再处理m/n/batchCount为零的合法no-op。有效输出且k>0时A/B/C均必须非空，包括alpha为零。k=0不读取A/B，仅缩放C；beta=0时不读取旧C，C为空时按该接口边界约定返回成功，非空时将逻辑输出置零。beta非零时C必须非空。仅覆写逻辑m×n区域，保留padding及batch间隙。

计算使用FP16输入、FP32累加；一般alpha/beta合并保持FP32中间结果，最终RNE到FP16。工作区使用句柄有效工作区，按列条带和batch分组复用；用户注入工作区不足以容纳一个对齐FP32输出列时返回分配失败。操作提交至handle绑定stream，由调用者同步并检查异步错误。

返回码包括SUCCESS、HANDLE_IS_NULLPTR、INVALID_ENUM、INVALID_VALUE及资源/执行失败。构建要求CANN9.1.0及Ascend950PR；完整精度、原始CSV、Netlib参考和复现入口见[测试说明](../../test/gemm/hgemmStridedBatched/README.md)。

示例：已创建的handle绑定有效stream，dA/dB/dC各为至少512个半精度元素的设备缓冲，A/B已初始化。

```cpp
aclblasHalf alpha = 0x3c00; // binary16 1.0
aclblasHalf beta = 0;       // binary16 0.0
auto status = aclblasHgemmStridedBatched(handle, ACLBLAS_OP_N, ACLBLAS_OP_N,
    16, 16, 16, &alpha, dA, 16, 256, dB, 16, 256, &beta, dC, 16, 256, 2);
// 检查status后，以handle绑定的stream同步并检查执行状态。
```

### aclblasSgemm

#### 产品支持情况

- Ascend 950PR / Ascend 950DT：支持
- Atlas A3 训练系列产品 / Atlas A3 推理系列产品：不支持
- Atlas A2 训练系列产品 / Atlas A2 推理系列产品：不支持

#### 函数原型

```cpp
aclblasStatus_t aclblasSgemm(aclblasHandle_t handle, aclblasOperation_t transa, aclblasOperation_t transb, int m, int n, int k, const float* alpha, const float* A, int lda, const float* B, int ldb, const float* beta, float* C, int ldc)
```

#### 参数说明

| 参数名 | 输入/输出 | 参数类型 | 说明 |
|--------|----------|---------|------|
| handle | 输入 | aclblasHandle_t | ops-blas 库上下文句柄，携带 stream，Host 内存 |
| transa | 输入 | aclblasOperation_t | 矩阵 A 的操作类型：ACLBLAS_OP_N（不转置）、ACLBLAS_OP_T（转置）、ACLBLAS_OP_C（共轭转置，FP32 实数等价于转置），Host 内存 |
| transb | 输入 | aclblasOperation_t | 矩阵 B 的操作类型（同 transa），Host 内存 |
| m | 输入 | int | op(A) 和 C 的行数，M >= 0，Host 内存 |
| n | 输入 | int | op(B) 和 C 的列数，N >= 0，Host 内存 |
| k | 输入 | int | op(A) 的列数和 op(B) 的行数，K >= 0，Host 内存 |
| alpha | 输入 | const float*（FP32） | 标量 alpha 指针，指向 FP32 标量，不可为 nullptr，Host 内存 |
| A | 输入 | const float*（FP32） | 矩阵 A 的设备内存指针，FP32，列主序；当 K > 0 时不可为 nullptr，Device 内存 |
| lda | 输入 | int | 矩阵 A 的主维度（列主序），transA=N 时 lda >= max(1, M)，transA=T/C 时 lda >= max(1, K)，Host 内存 |
| B | 输入 | const float*（FP32） | 矩阵 B 的设备内存指针，FP32，列主序；当 K > 0 时不可为 nullptr，Device 内存 |
| ldb | 输入 | int | 矩阵 B 的主维度（列主序），transB=N 时 ldb >= max(1, K)，transB=T/C 时 ldb >= max(1, N)，Host 内存 |
| beta | 输入 | const float*（FP32） | 标量 beta 指针，指向 FP32 标量，不可为 nullptr，Host 内存 |
| C | 输入/输出 | float*（FP32） | 矩阵 C 的设备内存指针，FP32，列主序；当 K > 0 或 beta != 0 时不可为 nullptr，Device 内存 |
| ldc | 输入 | int | 矩阵 C 的主维度（列主序），ldc >= max(1, M)，Host 内存 |

#### 约束说明

- m >= 0
- n >= 0
- k >= 0
- transa 必须为 ACLBLAS_OP_N、ACLBLAS_OP_T 或 ACLBLAS_OP_C
- transb 必须为 ACLBLAS_OP_N、ACLBLAS_OP_T 或 ACLBLAS_OP_C
- transA = N 时 lda >= max(1, m)；transA = T/C 时 lda >= max(1, k)
- transB = N 时 ldb >= max(1, k)；transB = T/C 时 ldb >= max(1, n)
- ldc >= max(1, m)
- alpha 不可为 nullptr
- beta 不可为 nullptr
- k > 0 时 A 不可为 nullptr
- k > 0 时 B 不可为 nullptr
- k > 0 或 beta != 0 时 C 不可为 nullptr

边界情况处理：
- m == 0 或 n == 0 时直接返回 ACLBLAS_STATUS_SUCCESS，不执行计算
- k == 0 或 alpha == 0 时跳过矩阵乘，执行 C = beta * C（beta == 0 时置零，beta == 1 时不变，其他值逐元素缩放）
- beta == 0.0f 时 C 无需在调用前初始化

依赖限制：
- arch35（Ascend 950）的 Cube kernel 使用 tensor_api，需 asc-devkit >= 9.1（ASC_DEVKIT_MAJOR >= 9 且 ASC_DEVKIT_MINOR > 0）

#### 精度验证

采用 `MIXED_TOLERANCE` 混合容差策略（对齐[生态算子开源精度标准](https://gitcode.com/cann/opbase/blob/master/docs/zh/ops_precision_standard/mixed_tolerance_standard.md) §2.1）：

| 数据类型 | rtol | atol | required_matched_ratio | max_abs_error_limit |
|----------|------|------|----------------------|-------------------|
| FLOAT32 | 2^-10 (9.77e-4) | 2^-16 (1.53e-5) | 0.99 | 1e-2 或 32·ULP |

其中，ULP（Unit in the Last Place，末位单位）表示给定浮点数与相邻可表示值之间的间距。
`max_abs_error_limit` 按输出元素逐个计算：第`i`个元素的误差上限为
`max(1e-2, 32 * ULP(abs(golden[i])))`。精度验证需同时满足以下条件：

- 至少 99% 的输出元素满足 `abs(actual[i] - golden[i]) <= atol + rtol * abs(golden[i])`。
- 所有输出元素均满足 `abs(actual[i] - golden[i]) <= max_abs_error_limit[i]`。

因此，即使 `required_matched_ratio` 已达到 0.99 或 1.0，只要任一元素超过对应的
`max_abs_error_limit`，用例仍会校验失败。当 `golden[i]` 接近 0 时，固定上限`1e-2`
起主要作用；设计大倍率`alpha`或`beta`的测试用例时，需同时考虑绝对误差的放大效应。

alpha == 0（且 alpha 非空）时使用 `EXACT` 位精确校验（C = beta * C 结果应位精确）。

#### 调用示例

示例代码如下，仅供参考，具体编译和执行过程请参考[编译与运行样例](../../docs/zh/develop/compile_and_run_example.md)。

```cpp
#include <cstdio>
#include <memory>
#include <vector>

#include "acl/acl.h"
#include "cann_ops_blas.h"

#define CHECK_RET(cond, return_expr) \
    do {                             \
        if (!(cond)) {               \
            return_expr;             \
        }                            \
    } while (0)

#define LOG_PRINT(message, ...)         \
    do {                                \
        printf(message, ##__VA_ARGS__); \
    } while (0)

class AclContext {
public:
    explicit AclContext(int32_t deviceId) : deviceId_(deviceId) {}

    ~AclContext()
    {
        if (stream_ != nullptr) {
            aclrtDestroyStream(stream_);
            stream_ = nullptr;
        }
        if (deviceSet_) {
            aclrtResetDevice(deviceId_);
            deviceSet_ = false;
        }
        if (aclInited_) {
            aclFinalize();
            aclInited_ = false;
        }
    }

    int Init()
    {
        auto ret = aclInit(nullptr);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclInit failed. ERROR: %d\n", ret); return ret);
        aclInited_ = true;

        ret = aclrtSetDevice(deviceId_);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSetDevice failed. ERROR: %d\n", ret); return ret);
        deviceSet_ = true;

        ret = aclrtCreateStream(&stream_);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtCreateStream failed. ERROR: %d\n", ret); return ret);
        return ACL_SUCCESS;
    }

    aclrtStream Stream() const { return stream_; }

private:
    int32_t deviceId_;
    aclrtStream stream_ = nullptr;
    bool aclInited_ = false;
    bool deviceSet_ = false;
};

struct AclMemDeleter {
    void operator()(void* p) const { aclrtFree(p); }
};

struct BlasHandleDeleter {
    void operator()(aclblasHandle_t h) const { aclblasDestroy(h); }
};

int aclblasSgemmTest(AclContext& ctx)
{
    aclrtStream stream = ctx.Stream();

    // 1. 创建 ops-blas 句柄
    aclblasHandle_t rawHandle = nullptr;
    auto blasRet = aclblasCreate(&rawHandle);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, LOG_PRINT("aclblasCreate failed. ERROR: %d\n", blasRet);
              return blasRet);
    std::unique_ptr<std::remove_pointer<aclblasHandle_t>::type, BlasHandleDeleter> handlePtr(rawHandle);

    blasRet = aclblasSetStream(static_cast<aclblasHandle_t>(handlePtr.get()), stream);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, LOG_PRINT("aclblasSetStream failed. ERROR: %d\n", blasRet);
              return blasRet);

    // 2. 准备 Host 数据
    // C = alpha * op(A) * op(B) + beta * C
    // M=2, N=2, K=3, transA=N, transB=N, alpha=1.0, beta=0.0
    int m = 2, n = 2, k = 3;
    int lda = m, ldb = k, ldc = m;
    float alpha = 1.0f;
    float beta = 0.0f;
    aclblasOperation_t transA = ACLBLAS_OP_N;
    aclblasOperation_t transB = ACLBLAS_OP_N;

    // A (M=2, K=3, column-major, lda=2): [[1,2,3],[4,5,6]]
    std::vector<float> hA = {1.0f, 4.0f, 2.0f, 5.0f, 3.0f, 6.0f};
    // B (K=3, N=2, column-major, ldb=3): [[1,0],[0,1],[1,1]]
    std::vector<float> hB = {1.0f, 0.0f, 1.0f, 0.0f, 1.0f, 1.0f};
    // C (M=2, N=2, column-major, ldc=2): expected result [[4,5],[10,11]]
    std::vector<float> hC(static_cast<size_t>(ldc) * n, 0.0f);

    size_t aBytes = hA.size() * sizeof(float);
    size_t bBytes = hB.size() * sizeof(float);
    size_t cBytes = hC.size() * sizeof(float);

    // 3. 申请 Device 内存并拷贝数据
    void* rawA = nullptr;
    auto aclRet = aclrtMalloc(&rawA, aBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc for A failed. ERROR: %d\n", aclRet); return aclRet);
    std::unique_ptr<float, AclMemDeleter> aDevicePtr(static_cast<float*>(rawA));

    void* rawB = nullptr;
    aclRet = aclrtMalloc(&rawB, bBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc for B failed. ERROR: %d\n", aclRet); return aclRet);
    std::unique_ptr<float, AclMemDeleter> bDevicePtr(static_cast<float*>(rawB));

    void* rawC = nullptr;
    aclRet = aclrtMalloc(&rawC, cBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc for C failed. ERROR: %d\n", aclRet); return aclRet);
    std::unique_ptr<float, AclMemDeleter> cDevicePtr(static_cast<float*>(rawC));

    aclRet = aclrtMemcpy(aDevicePtr.get(), aBytes, hA.data(), aBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy for A failed. ERROR: %d\n", aclRet); return aclRet);

    aclRet = aclrtMemcpy(bDevicePtr.get(), bBytes, hB.data(), bBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy for B failed. ERROR: %d\n", aclRet); return aclRet);

    aclRet = aclrtMemcpy(cDevicePtr.get(), cBytes, hC.data(), cBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy for C failed. ERROR: %d\n", aclRet); return aclRet);

    // 4. 调用 aclblasSgemm
    blasRet = aclblasSgemm(static_cast<aclblasHandle_t>(handlePtr.get()),
                           transA, transB, m, n, k, &alpha,
                           aDevicePtr.get(), lda, bDevicePtr.get(), ldb,
                           &beta, cDevicePtr.get(), ldc);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, LOG_PRINT("aclblasSgemm failed. ERROR: %d\n", blasRet);
              return blasRet);

    // 5. 同步等待任务执行结束
    aclRet = aclrtSynchronizeStream(stream);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", aclRet); return aclRet);

    // 6. 将结果从 Device 拷贝回 Host 并打印
    aclRet = aclrtMemcpy(hC.data(), cBytes, cDevicePtr.get(), cBytes, ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", aclRet); return aclRet);

    // 打印结果（列主序存储：hC[col * ldc + row] = C[row][col]）
    LOG_PRINT("result C (column-major):\n");
    for (int col = 0; col < n; col++) {
        for (int row = 0; row < m; row++) {
            LOG_PRINT("  C[%d][%d] = %f\n", row, col, hC[static_cast<size_t>(col) * ldc + row]);
        }
    }

    return ACL_SUCCESS;
}

int main()
{
    AclContext ctx(0);
    auto ret = ctx.Init();
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = aclblasSgemmTest(ctx);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclblasSgemmTest failed. ERROR: %d\n", ret); return ret);
    return 0;
}
```

预期输出：

```
result C (column-major):
  C[0][0] = 4.000000
  C[1][0] = 10.000000
  C[0][1] = 5.000000
  C[1][1] = 11.000000
```

### aclblasCgemm

#### 产品支持情况

- Ascend 950PR / Ascend 950DT：支持（arch35 实现）
- Atlas A2 训练系列产品 / Atlas A2 推理系列产品：支持（arch22 实现）
- Atlas A3 训练系列产品 / Atlas A3 推理系列产品：不支持

#### Ascend 950PR 实现说明

- 实现目录：`blas/gemm/arch35/`
- 调用方式：通过 `aclblasHandle_t` 绑定 stream，直接下发 Ascend C Kernel
- 数据类型：`aclblasComplex`（单精度复数，实部和虚部均为 FP32）
- 存储格式：BLAS 列主序，支持 `N`、`T`、`C` 全部转置组合
- 自测目录：`test/gemm/cgemm/arch35/`
- 精度测试：`./build/test/gemm/cgemm/cgemm_test`

#### Atlas A2/A3 实现说明

- 实现目录：`blas/gemm/arch22/`
- 实现方式：三阶段管线。Phase 0 把 A/B 拆为实部/虚部实数平面；Phase 1 通过子句柄把四个实数乘积交给同目录的 `aclblasSgemm`；Phase 2 做复数 alpha/beta 组装写回 C。
- 共轭由 Phase 1 四个实数乘积的标量符号承载（`s_a`/`s_b` 对共轭操作数取 -1），因此 Phase 0 不需要区分 `OP_T` 与 `OP_C`，四种转置/共轭组合共用同一套拆分与发射表。
- 数据类型与存储格式同 arch35：`aclblasComplex`、BLAS 列主序，支持 `N`、`T`、`C`。
- 自测目录：`test/gemm/cgemm/arch22/`
- 精度测试：`./build/test/gemm/cgemm/cgemm_test`
- 工作区约为 `2*(m*k + k*n + 2*m*n)` 个 float 加 4MiB 余量；超出 `ACLBLAS_MAX_WORKSPACE_SIZE`（2 GiB）时返回 `ACLBLAS_STATUS_ALLOC_FAILED`。
- `alpha=(0,0)` 或 `k=0` 时跳过全部实数乘积，仅按 `beta` 更新 C；`alpha=(0,0)` 且 `beta=(1,0)` 时直接返回，不发射任何 kernel。
- **K 分块**：arch22 实数入口在 `K > 1024` 且 `M/N` 均小于 wholegrid 门限时计算结果错误（[ops-blas#1077](https://gitcode.com/cann/ops-blas/issues/1077)，910B3 实测 512×512×1536 有 262123/262144 个元素错误）。本实现因此把归约长度按 1024 切块后逐块累加到同一实部/虚部平面——累加是精确的 fp32 加法，精度不低于单次长归约。#1077 修复后可移除此分块。

#### 函数原型

```cpp
aclblasStatus_t aclblasCgemm(aclblasHandle_t handle, aclblasOperation_t transa, aclblasOperation_t transb, int m, int n, int k, const aclblasComplex* alpha, const aclblasComplex* A, int lda, const aclblasComplex* B, int ldb, const aclblasComplex* beta, aclblasComplex* C, int ldc)
```

#### 参数说明

| 参数名 | 输入/输出 | 参数类型 | 说明 |
|--------|----------|---------|------|
| handle | 输入 | aclblasHandle_t | ops-blas 库上下文句柄，携带 stream，Host 内存 |
| transa | 输入 | aclblasOperation_t | 矩阵 A 的操作类型：ACLBLAS_OP_N（不转置）、ACLBLAS_OP_T（转置）、ACLBLAS_OP_C（共轭转置），Host 内存 |
| transb | 输入 | aclblasOperation_t | 矩阵 B 的操作类型（同 transa），Host 内存 |
| m | 输入 | int | op(A) 和 C 的行数，M >= 0，Host 内存 |
| n | 输入 | int | op(B) 和 C 的列数，N >= 0，Host 内存 |
| k | 输入 | int | op(A) 的列数和 op(B) 的行数，K >= 0，Host 内存 |
| alpha | 输入 | const aclblasComplex* | 标量 alpha 指针，不可为 nullptr，Host 内存 |
| A | 输入 | const aclblasComplex* | 矩阵 A 的设备内存指针，COMPLEX64，列主序；当 M > 0、N > 0 且 K > 0 时不可为 nullptr，Device 内存 |
| lda | 输入 | int | 矩阵 A 的主维度（列主序），transA=N 时 lda >= max(1, M)，transA=T/C 时 lda >= max(1, K)，Host 内存 |
| B | 输入 | const aclblasComplex* | 矩阵 B 的设备内存指针，COMPLEX64，列主序；当 M > 0、N > 0 且 K > 0 时不可为 nullptr，Device 内存 |
| ldb | 输入 | int | 矩阵 B 的主维度（列主序），transB=N 时 ldb >= max(1, K)，transB=T/C 时 ldb >= max(1, N)，Host 内存 |
| beta | 输入 | const aclblasComplex* | 标量 beta 指针，不可为 nullptr，Host 内存 |
| C | 输入/输出 | aclblasComplex* | 矩阵 C 的设备内存指针，COMPLEX64，列主序；当 M > 0 且 N > 0 时不可为 nullptr，Device 内存 |
| ldc | 输入 | int | 矩阵 C 的主维度（列主序），ldc >= max(1, M)，Host 内存 |

#### 约束说明

- m >= 0
- n >= 0
- k >= 0
- transa 必须为 ACLBLAS_OP_N、ACLBLAS_OP_T 或 ACLBLAS_OP_C
- transb 必须为 ACLBLAS_OP_N、ACLBLAS_OP_T 或 ACLBLAS_OP_C
- transA = N 时 lda >= max(1, m)；transA = T/C 时 lda >= max(1, k)
- transB = N 时 ldb >= max(1, k)；transB = T/C 时 ldb >= max(1, n)
- ldc >= max(1, m)
- alpha 不可为 nullptr
- beta 不可为 nullptr
- m > 0、n > 0 且 k > 0 时 A 不可为 nullptr（alpha == 0 时同样不豁免）
- m > 0、n > 0 且 k > 0 时 B 不可为 nullptr（alpha == 0 时同样不豁免）
- m > 0 且 n > 0 时 C 不可为 nullptr

边界情况处理：
- m == 0 或 n == 0 时直接返回 ACLBLAS_STATUS_SUCCESS，不执行计算，且发生在 A/B/C 指针校验之前
- k == 0 或 alpha == 0 时跳过矩阵乘，执行 C = beta * C（beta == 0 时置零，beta == 1 时不变，其他值逐元素缩放）；alpha == 0 时 A/B 仍须满足上述非空约束
- beta == 0.0f 时 C 无需在调用前初始化

依赖限制：
- arch35（Ascend 950）的 Cube kernel 使用 tensor_api，需 asc-devkit >= 9.1（ASC_DEVKIT_MAJOR >= 9 且 ASC_DEVKIT_MINOR > 0）

#### 精度验证

采用 `MIXED_TOLERANCE` 混合容差策略（对齐[生态算子开源精度标准](https://gitcode.com/cann/opbase/blob/master/docs/zh/ops_precision_standard/mixed_tolerance_standard.md) §2.1）：

| 数据类型 | rtol | atol | required_matched_ratio | max_abs_error_limit |
|----------|------|------|----------------------|-------------------|
| FLOAT32 | 2^-10 (9.77e-4) | 2^-16 (1.53e-5) | 0.99 | 1e-2 或 32·ULP |

其中，ULP（Unit in the Last Place，末位单位）表示给定浮点数与相邻可表示值之间的间距。
`max_abs_error_limit` 按输出元素逐个计算：第`i`个元素的误差上限为
`max(1e-2, 32 * ULP(abs(golden[i])))`。精度验证需同时满足以下条件：

- 至少 99% 的输出元素满足 `abs(actual[i] - golden[i]) <= atol + rtol * abs(golden[i])`。
- 所有输出元素均满足 `abs(actual[i] - golden[i]) <= max_abs_error_limit[i]`。

因此，即使 `required_matched_ratio` 已达到 0.99 或 1.0，只要任一元素超过对应的
`max_abs_error_limit`，用例仍会校验失败。当 `golden[i]` 接近 0 时，固定上限`1e-2`
起主要作用；设计大倍率`alpha`或`beta`的测试用例时，需同时考虑绝对误差的放大效应。

alpha == 0（且 alpha 非空）时使用 `EXACT` 位精确校验（C = beta * C 结果应位精确）。

#### 调用示例

示例代码如下，仅供参考，具体编译和执行过程请参考[编译与运行样例](../../docs/zh/develop/compile_and_run_example.md)。

```cpp
#include <cstdio>
#include <memory>
#include <vector>

#include "acl/acl.h"
#include "cann_ops_blas.h"

#define CHECK_RET(cond, return_expr) \
    do {                             \
        if (!(cond)) {               \
            return_expr;             \
        }                            \
    } while (0)

#define LOG_PRINT(message, ...)         \
    do {                                \
        printf(message, ##__VA_ARGS__); \
    } while (0)

class AclContext {
public:
    explicit AclContext(int32_t deviceId) : deviceId_(deviceId) {}

    ~AclContext()
    {
        if (stream_ != nullptr) {
            aclrtDestroyStream(stream_);
            stream_ = nullptr;
        }
        if (deviceSet_) {
            aclrtResetDevice(deviceId_);
            deviceSet_ = false;
        }
        if (aclInited_) {
            aclFinalize();
            aclInited_ = false;
        }
    }

    int Init()
    {
        auto ret = aclInit(nullptr);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclInit failed. ERROR: %d\n", ret); return ret);
        aclInited_ = true;

        ret = aclrtSetDevice(deviceId_);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSetDevice failed. ERROR: %d\n", ret); return ret);
        deviceSet_ = true;

        ret = aclrtCreateStream(&stream_);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtCreateStream failed. ERROR: %d\n", ret); return ret);
        return ACL_SUCCESS;
    }

    aclrtStream Stream() const { return stream_; }

private:
    int32_t deviceId_;
    aclrtStream stream_ = nullptr;
    bool aclInited_ = false;
    bool deviceSet_ = false;
};

struct AclMemDeleter {
    void operator()(void* p) const { aclrtFree(p); }
};

struct BlasHandleDeleter {
    void operator()(aclblasHandle_t h) const { aclblasDestroy(h); }
};

int aclblasCgemmTest(AclContext& ctx)
{
    aclrtStream stream = ctx.Stream();

    // 1. 创建 ops-blas 句柄
    aclblasHandle_t rawHandle = nullptr;
    auto blasRet = aclblasCreate(&rawHandle);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, LOG_PRINT("aclblasCreate failed. ERROR: %d\n", blasRet);
              return blasRet);
    std::unique_ptr<std::remove_pointer<aclblasHandle_t>::type, BlasHandleDeleter> handlePtr(rawHandle);

    blasRet = aclblasSetStream(static_cast<aclblasHandle_t>(handlePtr.get()), stream);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, LOG_PRINT("aclblasSetStream failed. ERROR: %d\n", blasRet);
              return blasRet);

    // 2. 准备 Host 数据
    // C = alpha * op(A) * op(B) + beta * C
    // M=2, N=2, K=2, transA=N, transB=N, alpha=(1+0i), beta=(0+0i)
    int m = 2, n = 2, k = 2;
    int lda = m, ldb = k, ldc = m;
    aclblasComplex alpha = {1.0f, 0.0f};
    aclblasComplex beta = {0.0f, 0.0f};
    aclblasOperation_t transA = ACLBLAS_OP_N;
    aclblasOperation_t transB = ACLBLAS_OP_N;

    // A (M=2, K=2, column-major): [[1+1i, 3+0i], [2+0i, 4+1i]]
    std::vector<aclblasComplex> hA = {{1.0f, 1.0f}, {2.0f, 0.0f}, {3.0f, 0.0f}, {4.0f, 1.0f}};
    // B (K=2, N=2, column-major): [[1+0i, 0+1i], [1+0i, 1+0i]]
    std::vector<aclblasComplex> hB = {{1.0f, 0.0f}, {1.0f, 0.0f}, {0.0f, 1.0f}, {1.0f, 0.0f}};
    std::vector<aclblasComplex> hC(static_cast<size_t>(ldc) * n, {0.0f, 0.0f});

    size_t aBytes = hA.size() * sizeof(aclblasComplex);
    size_t bBytes = hB.size() * sizeof(aclblasComplex);
    size_t cBytes = hC.size() * sizeof(aclblasComplex);

    // 3. 申请 Device 内存并拷贝数据
    aclblasComplex* rawA = nullptr;
    auto aclRet = aclrtMalloc(reinterpret_cast<void**>(&rawA), aBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc for A failed. ERROR: %d\n", aclRet); return aclRet);
    std::unique_ptr<aclblasComplex, AclMemDeleter> aDevicePtr(rawA);

    aclblasComplex* rawB = nullptr;
    aclRet = aclrtMalloc(reinterpret_cast<void**>(&rawB), bBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc for B failed. ERROR: %d\n", aclRet); return aclRet);
    std::unique_ptr<aclblasComplex, AclMemDeleter> bDevicePtr(rawB);

    aclblasComplex* rawC = nullptr;
    aclRet = aclrtMalloc(reinterpret_cast<void**>(&rawC), cBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc for C failed. ERROR: %d\n", aclRet); return aclRet);
    std::unique_ptr<aclblasComplex, AclMemDeleter> cDevicePtr(rawC);

    aclRet = aclrtMemcpy(aDevicePtr.get(), aBytes, hA.data(), aBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy for A failed. ERROR: %d\n", aclRet); return aclRet);

    aclRet = aclrtMemcpy(bDevicePtr.get(), bBytes, hB.data(), bBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy for B failed. ERROR: %d\n", aclRet); return aclRet);

    aclRet = aclrtMemcpy(cDevicePtr.get(), cBytes, hC.data(), cBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy for C failed. ERROR: %d\n", aclRet); return aclRet);

    // 4. 调用 aclblasCgemm
    blasRet = aclblasCgemm(static_cast<aclblasHandle_t>(handlePtr.get()),
                           transA, transB, m, n, k, &alpha,
                           aDevicePtr.get(), lda, bDevicePtr.get(), ldb,
                           &beta, cDevicePtr.get(), ldc);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, LOG_PRINT("aclblasCgemm failed. ERROR: %d\n", blasRet);
              return blasRet);

    // 5. 同步等待任务执行结束
    aclRet = aclrtSynchronizeStream(stream);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", aclRet); return aclRet);

    // 6. 将结果从 Device 拷贝回 Host 并打印
    aclRet = aclrtMemcpy(hC.data(), cBytes, cDevicePtr.get(), cBytes, ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", aclRet); return aclRet);

    LOG_PRINT("result C (column-major):\n");
    for (int col = 0; col < n; col++) {
        for (int row = 0; row < m; row++) {
            const auto& val = hC[static_cast<size_t>(col) * ldc + row];
            LOG_PRINT("  C[%d][%d] = %f + %fi\n", row, col, val.real, val.imag);
        }
    }

    return ACL_SUCCESS;
}

int main()
{
    AclContext ctx(0);
    auto ret = ctx.Init();
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = aclblasCgemmTest(ctx);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclblasCgemmTest failed. ERROR: %d\n", ret); return ret);
    return 0;
}
```

预期输出：

```
result C (column-major):
  C[0][0] = 4.000000 + 1.000000i
  C[1][0] = 6.000000 + 1.000000i
  C[0][1] = 2.000000 + 1.000000i
  C[1][1] = 4.000000 + 3.000000i
```

### aclblasCgemmEx

#### 产品支持情况

- Ascend 950PR / Ascend 950DT：支持
- Atlas A3 训练系列产品 / Atlas A3 推理系列产品：支持 COMPLEX64
- Atlas A2 训练系列产品 / Atlas A2 推理系列产品：支持 COMPLEX64

#### 函数原型

```cpp
aclblasStatus_t aclblasCgemmEx(aclblasHandle_t handle, aclblasOperation_t transa, aclblasOperation_t transb, int m, int n, int k, const aclblasComplex* alpha, const void* A, aclDataType typeA, int lda, const void* B, aclDataType typeB, int ldb, const aclblasComplex* beta, void* C, aclDataType typeC, int ldc)
```

#### 参数说明

| 参数名 | 输入/输出 | 参数类型 | 说明 |
|--------|----------|---------|------|
| handle | 输入 | aclblasHandle_t | ops-blas 库上下文句柄，携带 stream，Host 内存 |
| transa | 输入 | aclblasOperation_t | 矩阵 A 的操作类型：ACLBLAS_OP_N / ACLBLAS_OP_T / ACLBLAS_OP_C，Host 内存 |
| transb | 输入 | aclblasOperation_t | 矩阵 B 的操作类型（同 transa），Host 内存 |
| m | 输入 | int | op(A) 和 C 的行数，M >= 0，Host 内存 |
| n | 输入 | int | op(B) 和 C 的列数，N >= 0，Host 内存 |
| k | 输入 | int | op(A) 的列数和 op(B) 的行数，K >= 0，Host 内存 |
| alpha | 输入 | const aclblasComplex* | 标量 alpha，不可为 nullptr；arch22 为 Host 标量，arch35 支持 Host 或 Device 标量 |
| A | 输入 | const void* | 矩阵 A，列主序，元素类型由 typeA 指定；当 m,n,k>0 且 alpha!=0 时不可为 nullptr，Device 内存 |
| typeA | 输入 | aclDataType | ACL_FLOAT、ACL_COMPLEX64、ACL_FLOAT16、ACL_COMPLEX32，Host 内存；arch22 仅支持 ACL_COMPLEX64 |
| lda | 输入 | int | 矩阵 A 的主维度（列主序），transA=N 时 lda >= max(1, M)，transA=T/C 时 lda >= max(1, K)，Host 内存 |
| B | 输入 | const void* | 矩阵 B，列主序，元素类型由 typeB 指定；当 m,n,k>0 且 alpha!=0 时不可为 nullptr，Device 内存 |
| typeB | 输入 | aclDataType | B 的元素类型（取值同 typeA），Host 内存 |
| ldb | 输入 | int | 矩阵 B 的主维度（列主序），transB=N 时 ldb >= max(1, K)，transB=T/C 时 ldb >= max(1, N)，Host 内存 |
| beta | 输入 | const aclblasComplex* | 标量 beta，不可为 nullptr；arch22 为 Host 标量，arch35 支持 Host 或 Device 标量 |
| C | 输入/输出 | void* | 矩阵 C，列主序，元素类型由 typeC 指定；arch35：m>0 且 n>0 时不可为 nullptr；arch22：beta != (0,0) 时不可为 nullptr，beta=(0,0) 时允许为空并返回 SUCCESS、不读写 C。Device 内存 |
| typeC | 输入 | aclDataType | C 的元素类型（取值同 typeA），Host 内存 |
| ldc | 输入 | int | 矩阵 C 的主维度（列主序），ldc >= max(1, M)，Host 内存 |

#### 约束说明

下列为 arch35 的既有约束。arch22 的类型、参数校验顺序与 no-op 语义见 [GemmEx 接口说明](../gemm_ex/README.md)。

- handle 不可为 nullptr，否则返回 ACLBLAS_STATUS_HANDLE_IS_NULLPTR
- transa / transb 必须为 ACLBLAS_OP_N、ACLBLAS_OP_T 或 ACLBLAS_OP_C，否则返回 ACLBLAS_STATUS_INVALID_ENUM
- typeA / typeB / typeC 使用公共 aclDataType。原 950 私有枚举 0/1/2/3 分别迁移为 ACL_FLOAT/ACL_COMPLEX64/ACL_FLOAT16/ACL_COMPLEX32；不能原值强转，调用方须重新编译。
- arch35 保留既有混合类型组合；无法映射到上述四种内部存储类型的 dtype 返回 INVALID_ENUM。arch22 的返回码规则见专用接口说明。
- m >= 0，n >= 0，k >= 0，否则返回 ACLBLAS_STATUS_INVALID_VALUE
- transA = N 时 lda >= max(1, m)；transA = T/C 时 lda >= max(1, k)
- transB = N 时 ldb >= max(1, k)；transB = T/C 时 ldb >= max(1, n)
- ldc >= max(1, m)
- alpha、beta 不可为 nullptr；arch22 的 alpha/beta 必须指向 Host 标量，arch35 支持 Host 或 Device 标量，入口会按架构合同解析
- m>0 且 n>0 时 C 不可为 nullptr
- m>0、n>0、k>0 且 alpha!=0 时 A、B 不可为 nullptr
- 矩阵按列主序存储
- 以下边界行为与混合类型路径适用于 Ascend 950PR / 950DT（arch35）

边界情况处理：

- m == 0 或 n == 0 时直接返回 ACLBLAS_STATUS_SUCCESS，不访问矩阵指针、不下发 kernel
- k == 0 或 alpha == 0 时跳过矩阵乘，执行 C = beta * C
- 半精度输入会先转到 FP32/COMPLEX64 计算，再写回 typeC

异步与同步：

- 计算 kernel 下发到 handle 绑定的 stream。读取 C 前，调用方必须对该 stream 调用 `aclrtSynchronizeStream`

#### 精度验证

与 aclblasCgemm 相同，采用 `MIXED_TOLERANCE` 混合容差策略。半精度输出按对应浮点精度校验。

#### 调用示例

示例代码如下，仅供参考，具体编译和执行过程请参考[编译与运行样例](../../docs/zh/develop/compile_and_run_example.md)。

```cpp
#include <cstdio>
#include <memory>
#include <vector>

#include "acl/acl.h"
#include "cann_ops_blas.h"

#define CHECK_RET(cond, return_expr) \
    do {                             \
        if (!(cond)) {               \
            return_expr;             \
        }                            \
    } while (0)

#define LOG_PRINT(message, ...)         \
    do {                                \
        printf(message, ##__VA_ARGS__); \
    } while (0)

class AclContext {
public:
    explicit AclContext(int32_t deviceId) : deviceId_(deviceId) {}

    ~AclContext()
    {
        if (stream_ != nullptr) {
            aclrtDestroyStream(stream_);
            stream_ = nullptr;
        }
        if (deviceSet_) {
            aclrtResetDevice(deviceId_);
            deviceSet_ = false;
        }
        if (aclInited_) {
            aclFinalize();
            aclInited_ = false;
        }
    }

    int Init()
    {
        auto ret = aclInit(nullptr);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclInit failed. ERROR: %d\n", ret); return ret);
        aclInited_ = true;

        ret = aclrtSetDevice(deviceId_);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSetDevice failed. ERROR: %d\n", ret); return ret);
        deviceSet_ = true;

        ret = aclrtCreateStream(&stream_);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtCreateStream failed. ERROR: %d\n", ret); return ret);
        return ACL_SUCCESS;
    }

    aclrtStream Stream() const { return stream_; }

private:
    int32_t deviceId_;
    aclrtStream stream_ = nullptr;
    bool aclInited_ = false;
    bool deviceSet_ = false;
};

struct AclMemDeleter {
    void operator()(void* p) const { aclrtFree(p); }
};

struct BlasHandleDeleter {
    void operator()(aclblasHandle_t h) const { aclblasDestroy(h); }
};

int aclblasCgemmExTest(AclContext& ctx)
{
    aclrtStream stream = ctx.Stream();

    aclblasHandle_t rawHandle = nullptr;
    auto blasRet = aclblasCreate(&rawHandle);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, LOG_PRINT("aclblasCreate failed. ERROR: %d\n", blasRet);
              return blasRet);
    std::unique_ptr<std::remove_pointer<aclblasHandle_t>::type, BlasHandleDeleter> handlePtr(rawHandle);

    blasRet = aclblasSetStream(static_cast<aclblasHandle_t>(handlePtr.get()), stream);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, LOG_PRINT("aclblasSetStream failed. ERROR: %d\n", blasRet);
              return blasRet);

    const int m = 2;
    const int n = 2;
    const int k = 2;
    const int lda = m;
    const int ldb = k;
    const int ldc = m;
    aclblasComplex alpha{1.0f, 0.0f};
    aclblasComplex beta{0.0f, 0.0f};

    // 列主序 2x2：A = I，B = [[1,3],[2,4]]，C = A * B
    std::vector<aclblasComplex> hA = {{1.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}, {1.0f, 0.0f}};
    std::vector<aclblasComplex> hB = {{1.0f, 0.0f}, {2.0f, 0.0f}, {3.0f, 0.0f}, {4.0f, 0.0f}};
    std::vector<aclblasComplex> hC(static_cast<size_t>(ldc) * n, {0.0f, 0.0f});
    const size_t aBytes = hA.size() * sizeof(aclblasComplex);
    const size_t bBytes = hB.size() * sizeof(aclblasComplex);
    const size_t cBytes = hC.size() * sizeof(aclblasComplex);

    void* aDevice = nullptr;
    void* bDevice = nullptr;
    void* cDevice = nullptr;
    auto aclRet = aclrtMalloc(&aDevice, aBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("malloc A failed. ERROR: %d\n", aclRet); return aclRet);
    std::unique_ptr<void, AclMemDeleter> aDevicePtr(aDevice);
    aclRet = aclrtMalloc(&bDevice, bBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("malloc B failed. ERROR: %d\n", aclRet); return aclRet);
    std::unique_ptr<void, AclMemDeleter> bDevicePtr(bDevice);
    aclRet = aclrtMalloc(&cDevice, cBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("malloc C failed. ERROR: %d\n", aclRet); return aclRet);
    std::unique_ptr<void, AclMemDeleter> cDevicePtr(cDevice);

    aclRet = aclrtMemcpy(aDevicePtr.get(), aBytes, hA.data(), aBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("copy A failed. ERROR: %d\n", aclRet); return aclRet);
    aclRet = aclrtMemcpy(bDevicePtr.get(), bBytes, hB.data(), bBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("copy B failed. ERROR: %d\n", aclRet); return aclRet);
    aclRet = aclrtMemcpy(cDevicePtr.get(), cBytes, hC.data(), cBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("copy C failed. ERROR: %d\n", aclRet); return aclRet);

    blasRet = aclblasCgemmEx(static_cast<aclblasHandle_t>(handlePtr.get()),
                           ACLBLAS_OP_N, ACLBLAS_OP_N, m, n, k, &alpha,
                           aDevicePtr.get(), ACL_COMPLEX64, lda,
                           bDevicePtr.get(), ACL_COMPLEX64, ldb,
                           &beta, cDevicePtr.get(), ACL_COMPLEX64, ldc);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, LOG_PRINT("aclblasCgemmEx failed. ERROR: %d\n", blasRet);
              return blasRet);

    aclRet = aclrtSynchronizeStream(stream);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", aclRet); return aclRet);

    aclRet = aclrtMemcpy(hC.data(), cBytes, cDevicePtr.get(), cBytes, ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("copy result failed. ERROR: %d\n", aclRet); return aclRet);

    LOG_PRINT("result C (column-major):\n");
    for (int col = 0; col < n; col++) {
        for (int row = 0; row < m; row++) {
            const auto& val = hC[static_cast<size_t>(col) * ldc + row];
            LOG_PRINT("  C[%d][%d] = %f + %fi\n", row, col, val.real, val.imag);
        }
    }

    return ACL_SUCCESS;
}

int main()
{
    AclContext ctx(0);
    auto ret = ctx.Init();
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = aclblasCgemmExTest(ctx);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclblasCgemmExTest failed. ERROR: %d\n", ret); return ret);
    return 0;
}
```

预期输出：

```
result C (column-major):
  C[0][0] = 1.000000 + 0.000000i
  C[1][0] = 2.000000 + 0.000000i
  C[0][1] = 3.000000 + 0.000000i
  C[1][1] = 4.000000 + 0.000000i
```


### aclblasCgemm3mStridedBatched

#### 产品支持情况

| 产品 | 是否支持 |
|------|----------|
| Atlas 950PR（arch35） | 支持 |
| 其他产品 | 不支持 |

#### 函数原型

```cpp
aclblasStatus_t aclblasCgemm3mStridedBatched(aclblasHandle_t handle, aclblasOperation_t transa, aclblasOperation_t transb, int m, int n, int k, const aclblasComplex* alpha, const aclblasComplex* A, int lda, int64_t strideA, const aclblasComplex* B, int ldb, int64_t strideB, const aclblasComplex* beta, aclblasComplex* C, int ldc, int64_t strideC, int batchCount)
```

#### 参数说明

该接口采用三次实数乘积计算复数矩阵乘法：
`C_i = alpha * op(A_i) * op(B_i) + beta * C_i`。
各批次的基址为 `A_i=A+i*strideA`、`B_i=B+i*strideB`、`C_i=C+i*strideC`。

| 参数 | 说明 |
|------|------|
| handle | BLAS 句柄，使用其绑定的 stream |
| transa、transb | 分别指定 A、B 的操作：N（不转置）、T（转置）、C（共轭转置） |
| m、n、k | op(A) 为 m×k，op(B) 为 k×n，C 为 m×n；均为非负 int |
| alpha、beta | Host 端 aclblasComplex 标量指针 |
| A、B、C | 列主序 COMPLEX64 Device 矩阵；C 为输入输出 |
| lda | A 的前导维，不小于 max(1, transa=N ? m : k) |
| ldb | B 的前导维，不小于 max(1, transb=N ? k : n) |
| ldc | C 的前导维，不小于 max(1, m) |
| strideA、strideB、strideC | int64_t 类型的批次偏移，单位为复数元素，支持零步长和负步长 |
| batchCount | 批次数，非负 int |

#### 约束说明

- 调用方保证各批次地址有效，C 不与 A/B 共用存储。
- 参数校验先于 quick return。m、n 或 batchCount 为零时允许 A/B/C 为空，返回 SUCCESS，不访问矩阵、不下发 kernel。
- k=0 或 alpha=0 时仅逐批次执行 beta 缩放，不读取 A/B；alpha=0 时允许 A/B 为空，遵循附件 TC_ED_313。
- beta=0 时不读取旧 C。strideC=0 或输出批次重叠时，按批次顺序更新 C。
- alpha/beta 必须非空；m、n、batchCount 均大于零时 C 必须非空；执行非空乘积时 A/B 必须非空。
- 空句柄返回 ACLBLAS_STATUS_HANDLE_IS_NULLPTR；非法 transa/transb 返回 ACLBLAS_STATUS_INVALID_ENUM。
- 负维度、非法前导维或必要指针为空返回 ACLBLAS_STATUS_INVALID_VALUE。空矩阵仍校验句柄、枚举、维度、前导维和标量指针。
- 相同输入重复执行要求逐位一致。精度按 FLOAT32 分量判定：atol=rtol=2^-13，匹配比例至少 0.99，逐元素绝对误差满足 max(1e-2, 32*ULP)。Inf/NaN 按任务书单独判定。

#### 调用示例

下面计算两批 2×2 矩阵，A 为单位矩阵，预期每批 C 等于 B。
每个进程仅暴露一张设备，使用逻辑设备 0。

```cpp
#include <cassert>
#include <cstdint>
#include <acl/acl.h>
#include "cann_ops_blas.h"

int main()
{
    assert(aclInit(nullptr) == ACL_SUCCESS);
    assert(aclrtSetDevice(0) == ACL_SUCCESS);
    aclrtStream stream = nullptr;
    assert(aclrtCreateStream(&stream) == ACL_SUCCESS);
    aclblasHandle_t handle = nullptr;
    assert(aclblasCreate(&handle) == ACLBLAS_STATUS_SUCCESS);
    assert(aclblasSetStream(handle, stream) == ACLBLAS_STATUS_SUCCESS);
    const aclblasComplex a[] = {{1, 0}, {0, 0}, {0, 0}, {1, 0},
                               {1, 0}, {0, 0}, {0, 0}, {1, 0}};
    const aclblasComplex b[] = {{1, 0}, {2, 0}, {3, 0}, {4, 0},
                               {5, 0}, {6, 0}, {7, 0}, {8, 0}};
    aclblasComplex result[8]{};
    aclblasComplex *da = nullptr, *db = nullptr, *dc = nullptr;
    const size_t bytes = sizeof(a);
    assert(aclrtMalloc(reinterpret_cast<void**>(&da), bytes, ACL_MEM_MALLOC_HUGE_FIRST) == ACL_SUCCESS);
    assert(aclrtMalloc(reinterpret_cast<void**>(&db), bytes, ACL_MEM_MALLOC_HUGE_FIRST) == ACL_SUCCESS);
    assert(aclrtMalloc(reinterpret_cast<void**>(&dc), bytes, ACL_MEM_MALLOC_HUGE_FIRST) == ACL_SUCCESS);
    assert(aclrtMemcpy(da, bytes, a, bytes, ACL_MEMCPY_HOST_TO_DEVICE) == ACL_SUCCESS);
    assert(aclrtMemcpy(db, bytes, b, bytes, ACL_MEMCPY_HOST_TO_DEVICE) == ACL_SUCCESS);
    const aclblasComplex alpha{1, 0}, beta{0, 0};
    const int64_t stride = 4;
    assert(aclblasCgemm3mStridedBatched(handle, ACLBLAS_OP_N, ACLBLAS_OP_N, 2, 2, 2,
                                     &alpha, da, 2, stride, db, 2, stride,
                                     &beta, dc, 2, stride, 2) == ACLBLAS_STATUS_SUCCESS);
    assert(aclrtSynchronizeStream(stream) == ACL_SUCCESS);
    assert(aclrtMemcpy(result, bytes, dc, bytes, ACL_MEMCPY_DEVICE_TO_HOST) == ACL_SUCCESS);
    for (int i = 0; i < 8; ++i) {
        assert(result[i].real == b[i].real && result[i].imag == b[i].imag);
    }
    assert(aclrtFree(dc) == ACL_SUCCESS);
    assert(aclrtFree(db) == ACL_SUCCESS);
    assert(aclrtFree(da) == ACL_SUCCESS);
    assert(aclblasDestroy(handle) == ACLBLAS_STATUS_SUCCESS);
    assert(aclrtDestroyStream(stream) == ACL_SUCCESS);
    assert(aclrtResetDevice(0) == ACL_SUCCESS);
    assert(aclFinalize() == ACL_SUCCESS);
    return 0;
}
```

构建、精度和性能测试方法见[测试说明](../../test/gemm/cgemm3m_strided_batched/README.md)。

### aclblasCgemm3m

支持 Atlas 950PR / arch35，要求 CANN 9.1.0 对应开发套件。

```cpp
aclblasStatus_t aclblasCgemm3m(
    aclblasHandle_t handle, aclblasOperation_t transa, aclblasOperation_t transb,
    int m, int n, int k, const aclblasComplex* alpha, const aclblasComplex* A,
    int lda, const aclblasComplex* B, int ldb, const aclblasComplex* beta,
    aclblasComplex* C, int ldc);
```

计算 `C = alpha * op(A) * op(B) + beta * C`，complex64 列主序；支持 N/T/C 九种组合。
alpha/beta 位于 Host；A/B/C 位于 Device。前导维约束同 Cgemm。
所有非退化标量场景都采用三次实数矩阵乘法，具体分解随执行路径选择：

- 融合路径（`fusedTile != 0`）及其纠正重算：P0=(Ar+Ai)×Br，P1=Ar×(Bi−Br)，P2=Ai×(Br+Bi)；
  乘积实部=P0−P2，虚部=P0+P1。
- 非融合路径（`fusedTile == 0`）：P0=Ar×Br，P1=Ai×Bi，P2=(Ar+Ai)×(Br+Bi)；
  乘积实部=P0−P1，虚部=P2−P0−P1。

两条路径随后都应用复数 alpha/beta。`fusedTile` 由形状和 UB 容量选择；两种分解代数等价，
但中间项的 FP32 舍入不同，因此不能把一种路径的误差分析套到另一种路径。

空 handle 返回 HANDLE_IS_NULLPTR；非法枚举、负维度、非法前导维、空标量指针返回 INVALID_VALUE。
参数校验后，m=0/n=0 返回 SUCCESS 且不写 C；k=0/alpha=0 只做 beta*C，允许 A/B 为空。
m,n>0 时 C 必须非空。beta=0 不读取旧 C，输出 padding 不被修改。
用户负责 stream 同步及输入输出存储有效性，不支持 C 与 A/B 存储重叠。

当前 Cgemm3m 自验按任务书 §3.2：实部/虚部分别使用 `atol=rtol=2^-13`，
`matched_ratio≥99%`，且 `max_abs_error≤max(0.01,32 ULP)`。非有限值按任务书规则独立判定。
历史通过报告不代表当前版本已经通过。
测试、Netlib 3.10.0 复现及性能采样见 [测试说明](../../test/gemm/cgemm3m/README.md)。

### aclblasHgemm

#### 产品支持情况

- Ascend 950PR / Ascend 950DT：支持
- Atlas A3 训练系列产品 / Atlas A3 推理系列产品：不支持
- Atlas A2 训练系列产品 / Atlas A2 推理系列产品：不支持

#### Ascend 950PR 实现说明

- 实现目录：`blas/gemm/arch35/`
- 调用方式：通过 `aclblasHandle_t` 绑定 stream，直接下发 Ascend C Kernel
- 数据类型：`aclblasHalf`（FLOAT16，IEEE 754 binary16 位模式），Cube 侧以 FLOAT32 累加，输出按就近舍入转回 FLOAT16
- 存储格式：BLAS 列主序，支持 `N`、`T`、`C` 全部转置组合（实数下 `C` 等价于 `T`）
- Kernel 设计：
    - Cube kernel `hgemm_kernel_fp16`：`(GROUP_M x GROUP_N) = (2 x 2)` 个 `128 x 128` tile 组共享 L0A/L0B 操作数，L0C 以 FLOAT32 累加；L1 以 128KB K 分块（K_CHUNK=128）组织为 512KB L1 上的 4 级环形缓冲，L0A/L0B 以 64-K 子块（单条 `(128 x 128 x 64)` Mmad）2 级乒乓装载；Fixpipe 经 `L0C -> GM` 完成 FLOAT32 -> FLOAT16 转换，并与下一 tile 组的装载流水重叠
    - 多核切分按组级代价模型（MAC 与带宽代价取大）选取最优矩形分块，偏好每核保持完整 `2 x 2` tile 组
    - `alpha/beta` 量纲通过 AIV 向量 kernel `hgemm_alpha_beta_kernel` 以 FLOAT32 精度施加（alpha != 1 或 beta != 0 时经 FLOAT32 workspace 中转）
    - `alpha == 0` / `k == 0` 退化路径：`C = beta * C`（beta == 0 时仅对 m*n 逻辑区域置零，保留前导维填充）
- 自测目录：`test/gemm/hgemm/arch35/`
- 精度/性能测试：`./build/test/gemm/hgemm/hgemm_test`

#### 函数原型

```cpp
aclblasStatus_t aclblasHgemm(aclblasHandle_t handle, aclblasOperation_t transa, aclblasOperation_t transb, int m, int n, int k, const aclblasHalf* alpha, const aclblasHalf* A, int lda, const aclblasHalf* B, int ldb, const aclblasHalf* beta, aclblasHalf* C, int ldc)
```

#### 参数说明

| 参数名 | 输入/输出 | 参数类型 | 说明 |
|--------|----------|---------|------|
| handle | 输入 | aclblasHandle_t | ops-blas 库上下文句柄，携带 stream，Host 内存；为 nullptr 时返回 ACLBLAS_STATUS_HANDLE_IS_NULLPTR |
| transa | 输入 | aclblasOperation_t | 矩阵 A 的操作类型：ACLBLAS_OP_N（不转置）、ACLBLAS_OP_T（转置）、ACLBLAS_OP_C（共轭转置，实数等价于转置），Host 内存 |
| transb | 输入 | aclblasOperation_t | 矩阵 B 的操作类型（同 transa），Host 内存 |
| m | 输入 | int | op(A) 和 C 的行数，M >= 0，Host 内存；M = 0 或 N = 0 时不访问矩阵直接返回成功 |
| n | 输入 | int | op(B) 和 C 的列数，N >= 0，Host 内存 |
| k | 输入 | int | op(A) 的列数和 op(B) 的行数（内维），K >= 0，Host 内存；K = 0 时不引用 A/B，仅执行 C = beta * C |
| alpha | 输入 | const aclblasHalf* | FLOAT16 标量 alpha 指针，不可为 nullptr，Host 内存 |
| A | 输入 | const aclblasHalf* | 矩阵 A 的设备内存指针，FLOAT16，列主序；M > 0、N > 0、K > 0 且 alpha != 0 时不可为 nullptr |
| lda | 输入 | int | 矩阵 A 的前导维度（列主序），transA=N 时 lda >= max(1, M)，transA=T/C 时 lda >= max(1, K) |
| B | 输入 | const aclblasHalf* | 矩阵 B 的设备内存指针，FLOAT16，列主序；M > 0、N > 0、K > 0 且 alpha != 0 时不可为 nullptr |
| ldb | 输入 | int | 矩阵 B 的前导维度（列主序），transB=N 时 ldb >= max(1, K)，transB=T/C 时 ldb >= max(1, N) |
| beta | 输入 | const aclblasHalf* | FLOAT16 标量 beta 指针，不可为 nullptr，Host 内存；beta = 0 时 C 不必是有效输入（置零输出） |
| C | 输入/输出 | aclblasHalf* | 矩阵 C 的设备内存指针，FLOAT16，列主序，原地覆写；M > 0、N > 0 且（K > 0 或 beta != 0）时不可为 nullptr |
| ldc | 输入 | int | 矩阵 C 的前导维度（列主序），ldc >= max(1, M) |

#### 约束说明

- 参数校验顺序：handle / transa / transb / m,n,k / lda,ldb,ldc / alpha,beta 判空先于 m,n 短路判定（M = 0 或 N = 0 时 alpha/beta 仍不可为 nullptr）；A/B/C 判空后于短路判定
- 非法枚举返回 `ACLBLAS_STATUS_INVALID_ENUM`；负维度、非法前导维、空指针返回 `ACLBLAS_STATUS_INVALID_VALUE`
- 不支持非连续 Tensor（仅前导维语义）、不支持 broadcast；C 为原地覆写
- FLOAT16 累加在 L0C 中以 FLOAT32 进行；输出按 IEEE 754 就近舍入转回 FLOAT16
- alpha != 1 或 beta != 0 时经 FLOAT32 workspace 中转施加量纲，需 `CeilAlign(M, 16) * N * 4` 字节（见 `aclblasSetWorkspace`）；请求超过 handle workspace 上限（2 GiB）时返回 `ACLBLAS_STATUS_ALLOC_FAILED`

#### 精度验证

- golden 生成：输入量化为 FLOAT16 后以 FLOAT32 精度（Netlib `cblas_sgemm`）计算 `C = alpha*op(A)*op(B) + beta*C`，结果按就近舍入转回 FLOAT16，全矩阵逐元素比对
- 判定标准（FLOAT16 档）：rtol = atol = 2^-10，matched_ratio >= 0.99，max_abs_error <= max(1e-1, 32*ULP)；Inf/NaN 特殊值按任务书规则等效判定

#### 调用示例

```cpp
#include <cstdio>
#include <memory>
#include <vector>

#include "acl/acl.h"
#include "cann_ops_blas.h"

#define CHECK_RET(cond, return_expr) \
    do {                             \
        if (!(cond)) {               \
            return return_expr;      \
        }                            \
    } while (0)

#define LOG_PRINT(message, ...)         \
    do {                                \
        printf(message, ##__VA_ARGS__); \
    } while (0)

struct AclContext {
    int deviceId;
    aclrtStream stream = nullptr;
    aclrtContext context = nullptr;

    AclContext(int id) : deviceId(id) {}

    int Init()
    {
        aclError ret = aclInit(nullptr);
        CHECK_RET(ret == ACL_SUCCESS || ret == ACL_ERROR_REPEAT_INITIALIZE, LOG_PRINT("aclInit failed. ERROR: %d\n", ret); return ret);
        ret = aclrtSetDevice(deviceId);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSetDevice failed. ERROR: %d\n", ret); return ret);
        ret = aclrtCreateStream(&stream);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtCreateStream failed. ERROR: %d\n", ret); return ret);
        return ACL_SUCCESS;
    }
};
```

调用主流程（M=2, N=2, K=2，`aclblasHalf` 以 `blas_common::FloatToHalf` 生成位模式，亦可自行实现等价转换）：

```cpp
    // C = alpha * op(A) * op(B) + beta * C
    int m = 2, n = 2, k = 2;
    int lda = m, ldb = k, ldc = m;
    aclblasHalf alpha = blas_common::FloatToHalf(1.0f);
    aclblasHalf beta = blas_common::FloatToHalf(0.0f);
    aclblasOperation_t transA = ACLBLAS_OP_N;
    aclblasOperation_t transB = ACLBLAS_OP_N;

    // 列主序 A (m x k)、B (k x n)、C (m x n)，元素均为 FLOAT16 位模式
    std::vector<aclblasHalf> hA = {FloatToHalf(1.0f), FloatToHalf(3.0f),
                                   FloatToHalf(2.0f), FloatToHalf(4.0f)};
    std::vector<aclblasHalf> hB = {FloatToHalf(5.0f), FloatToHalf(7.0f),
                                   FloatToHalf(6.0f), FloatToHalf(8.0f)};
    std::vector<aclblasHalf> hC(4, FloatToHalf(0.0f));

    blasRet = aclblasHgemm(handle, transA, transB, m, n, k, &alpha,
                           aDevicePtr.get(), lda, bDevicePtr.get(), ldb,
                           &beta, cDevicePtr.get(), ldc);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, LOG_PRINT("aclblasHgemm failed. ERROR: %d\n", blasRet); return blasRet);
```

预期输出（C = A * B，A = [[1,2],[3,4]]，B = [[5,6],[7,8]]）：

```
result C (column-major):
  C[0][0] = 19.000000
  C[1][0] = 43.000000
  C[0][1] = 22.000000
  C[1][1] = 50.000000
```
