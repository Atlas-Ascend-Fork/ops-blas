# GemvStridedBatched算子

## 算子概述

GemvStridedBatched 算子实现了批量矩阵-向量乘法的跨步批处理运算。对 batchCount 个独立矩阵-向量对执行 GEMV 运算，每个 batch 通过显式 stride 参数定位向量，对齐 cuBLAS 的 `cublasSgemvStridedBatched` 系列接口。支持 FP32、FP16、BF16 及其混合精度变体。

数学表达式：

```
对每个 batch b = 0, 1, ..., batchCount-1:
  若 trans == N:
    对每个 i = 0, ..., m-1:
      y_b[i] = alpha * Σ_{j=0}^{n-1} A_b[i + j*lda] * x_b[j] + beta * y_b[i]
  若 trans == T (或 C):
    对每个 j = 0, ..., n-1:
      y_b[j] = alpha * Σ_{i=0}^{m-1} A_b[i + j*lda] * x_b[i] + beta * y_b[j]

  其中 A_b = A + b * strideA    (strideA 为显式参数)
       x_b = x + b * stridex    (stridex 为显式参数)
       y_b = y + b * stridey    (stridey 为显式参数)
       Lx、Ly 分别为 x、y 的逻辑长度；trans == N 时 Lx=n、Ly=m，trans == T/C 时 Lx=m、Ly=n
       逻辑元素 x_b[k]、y_b[k] 的物理地址分别为：
       x_b[k] 位于 x_b + ((incx > 0) ? k : Lx - 1 - k) * |incx|
       y_b[k] 位于 y_b + ((incy > 0) ? k : Ly - 1 - k) * |incy|
```

输出批次约束：非空调用且 `batchCount > 1` 时，各批 `y_b` 实际访问的输出元素必须两两不重叠。令 `outLen = (trans == N) ? m : n`，单个输出向量的物理跨度为 `1 + (outLen - 1) * abs(incy)`；`stridey` 不小于该跨度是保证不重叠的充分条件。arch22 的非空多批实现会校验 `stridey` 至少覆盖这一物理跨度。arch35 若使用更小的 `stridey`，仍须确认各批实际访问的元素集合互不相交。

矩阵 A 采用列主序（column-major）存储，A(i,j) = A[i + j*lda]。

包含以下接口：

| 接口名 | 功能简述 |
|--------|---------|
| aclblasSgemvStridedBatched | FP32 批量矩阵-向量跨步乘法 |
| aclblasHSHgemvStridedBatched | FP16 输入输出，FP32 计算 |
| aclblasHSSgemvStridedBatched | FP16 输入，FP32 输出 |
| aclblasTSTgemvStridedBatched | BF16 输入输出，FP32 计算 |
| aclblasTSSgemvStridedBatched | BF16 输入，FP32 输出 |

### arch22 转置面板的选择依据

对实数转置，输出的每个元素都是一列矩阵与输入向量的点积。Host 先校验步长和批次跨度，设备按实际步长访问每个 batch。以下路径要求列主序紧密排列（`lda == m`）、`alpha=1`、`beta=0`。

| 面板 | 有效布局和调度 | 缓冲区约束 |
| --- | --- | --- |
| 短列 FP16 输入输出 | 1–16 行、1–128 列；输入步长 2–8，输出连续；batch 数至少为可用向量核数 | 一列补齐到 16 个 FP16 元素，即一个 32 字节 DMA 块。各核轮流领取完整 batch。 |
| 稀疏 BF16 输入、FP32 输出 | 49–64 行，输入步长 32–64、输出步长 32–128；每 16 列分一组，总组数不超过可用向量核数 | 一列补齐到 64 个 BF16 元素，向量核使用 64 路 FP32 归约。输入窗口最多 4,033 个 BF16 元素，写回只更新有效输出。 |
| 反向 BF16 转置点积 | 17–32 行、1–3 列，矩阵列连续且输入、输出步长均为 −1，按可用核数循环分配 batch | 每列占两个 32 字节 DMA 块，按实际行数归约，仅写回有效列。 |
| 长点积折叠归约 | 连续输入的 1,024 行面板使用 8 路点积；反向双步长输入的 2,048 行面板使用 4 路点积 | 两种布局每组均容纳 8,192 个 FP32 乘数。当前分别使用 24 列与 12 列的双缓冲，保留各自的事件调度和启动入口。 |

### arch22 转置 FP32 点积的批次划分

这两条布局均使用 511 行的紧凑矩阵。八列一组，每列有效 511 个 FP32 元素，组末补齐到 4,096 个元素。尾部归约按这一布局收集溢出到相邻 64 元素块的部分和，因此行数受实现约束。

- 当输入步长为 2、输出步长为 3、`alpha=beta=1` 时，每个 UB 槽容纳四组，共处理 25–32 列。输入矩阵起址需 32 字节对齐。活跃核数取可用核数和 batch 数的较小值。每个核负责连续的完整 batch，处理多个 batch 时交替使用两个 UB 槽。矩阵、输入和输出批次可以分别有填充。
- 当矩阵为 31 列、输入步长为 −127、输出步长为 64、`alpha=1, beta=0` 时，每个向量核的两个缓冲槽各处理一个 batch。实际启动核数为 batch 数除以二向上取整，限于设备可用核数；奇数 batch 的末核只读写第一个槽的有效数据。

### arch22 单列 BF16 缩放

非转置、单列、`alpha=1`、`beta=0` 时，每个 batch 的输入向量只有一个标量。513–1,024 行可放入一个 1,024 行本地面板。连续 BF16 输出每个逻辑核处理一个 batch，最多调度两轮。步长为 −3 的 FP32 输出每组处理最多四个 batch，按实际行数计算 DMA 间隔，在写回时保留输出元素之间的值。这一路径要求输入标量逐 batch 连续、批次间隔可由 DMA 表示，最多调度四轮。其他布局继续使用现有分派。

### arch22 面板搬运与核数

分块搬运时，矩阵列间隔按 `(lda - 当前块实际行数) × sizeof(输入元素)` 计算，普通矩阵和转置矩阵共用这项检查。矩阵连续且片上列宽等于行数时，整块面板用一次 DMA 搬入；间隔超过 DMA 描述符的 32 位字节字段时，逐列使用 64 位 GM 地址。单批输入中，矩阵和向量自身占用的范围仍由行列数、前导维和向量增量决定。

FP32 单批大矩阵可使用现有的列分片与归约，长转置点积可沿用长面板内核。原先仅在 40 个向量核上为六组条件挑选的分支已合并到相应布局的分派，核数取自设备。跨核归约仍在各核写完局部结果后同步。

对于 511 行、31 列的稀疏转置面板，FP16 或 BF16 输入可将两个 batch 的矩阵与反向输入窗口放入同一块片上缓冲。每对 batch 占一个逻辑块，只有 batch 数为偶数且块数不超过设备实际可用核数时才使用该路径。输入步长为 −127、输出步长为 64，`alpha=1`、`beta=0`。其他布局按原有分派处理。

## 算子执行接口

### aclblasSgemvStridedBatched

#### 产品支持情况

- Ascend 950PR / Ascend 950DT：支持
- Atlas A3 训练系列产品 / Atlas A3 推理系列产品：支持
- Atlas A2 训练系列产品 / Atlas A2 推理系列产品：支持

#### 函数原型

```cpp
aclblasStatus_t aclblasSgemvStridedBatched(aclblasHandle_t handle, aclblasOperation_t trans, int m, int n, const float *alpha, const float *A, int lda, int64_t strideA, const float *x, int incx, int64_t stridex, const float *beta, float *y, int incy, int64_t stridey, int batchCount)
```

#### 参数说明

| 参数名 | 输入/输出 | 参数类型 | 说明 |
|--------|----------|---------|------|
| handle | 输入 | aclblasHandle_t | ops-blas 库上下文句柄，携带 stream，Host 内存 |
| trans | 输入 | aclblasOperation_t | 矩阵运算类型：ACLBLAS_OP_N / ACLBLAS_OP_T / ACLBLAS_OP_C，Host 内存 |
| m | 输入 | int | 矩阵 A 的行数，m >= 0，Host 内存 |
| n | 输入 | int | 矩阵 A 的列数，n >= 0，Host 内存 |
| alpha | 输入 | const float*（FP32） | 标量缩放因子指针，Host 内存；非空调用时 arch35 上传入 Device 指针在解引用前被拒绝并返回 `ACLBLAS_STATUS_INVALID_VALUE` |
| A | 输入 | const float*（FP32） | 一组列主序矩阵，第 b 个矩阵起始于 A + b * strideA，Device 内存 |
| lda | 输入 | int | 矩阵 A 的前导维度，lda >= max(1, m)，Host 内存 |
| strideA | 输入 | int64_t | batch 间 A 的步长（元素数），strideA > 0，Host 内存 |
| x | 输入 | const float*（FP32） | 一组向量，第 b 个向量起始于 x + b * stridex，Device 内存 |
| incx | 输入 | int | x 向量内元素步长，incx != 0 且 incx != INT_MIN，可正可负，Host 内存 |
| stridex | 输入 | int64_t | batch 间 x 的步长（元素数），stridex > 0，Host 内存 |
| beta | 输入 | const float*（FP32） | 标量缩放因子指针，Host 内存；非空调用时 arch35 上传入 Device 指针在解引用前被拒绝并返回 `ACLBLAS_STATUS_INVALID_VALUE` |
| y | 输入/输出 | float*（FP32） | 一组向量，第 b 个向量起始于 y + b * stridey，被结果覆盖，Device 内存 |
| incy | 输入 | int | y 向量内元素步长，incy != 0 且 incy != INT_MIN，可正可负，Host 内存 |
| stridey | 输入 | int64_t | batch 间 y 的起始偏移（元素数），stridey > 0；批输出向量不得重叠，见输出批次约束，Host 内存 |
| batchCount | 输入 | int | 批量大小，batchCount >= 0，Host 内存 |

#### 约束说明

- m >= 0，n >= 0，batchCount >= 0；m == 0 或 n == 0 或 batchCount == 0 时直接返回成功（空操作）
- lda >= max(1, m)
- strideA > 0
- incx != 0 且 incx != INT_MIN
- incy != 0 且 incy != INT_MIN
- stridex > 0，stridey > 0；非空调用且 batchCount > 1 时还须满足输出批次约束
- 非空调用（m > 0 且 n > 0 且 batchCount > 0）时 alpha、beta 不能为 nullptr，且 arch35 上仅支持 Host 指针，传入 Device 指针返回 `ACLBLAS_STATUS_INVALID_VALUE`；空调用（m == 0 或 n == 0 或 batchCount == 0）不检查 alpha/beta，直接返回成功
- 若 m > 0 且 n > 0，A、x、y 不能为 nullptr
- Atlas A2/A3 的 arch22 实现在 AIV 上分别处理非转置和转置，支持正负向量步长。arch35 使用独立实现。
- 矩阵 A 按列主序存储。在 arch22 上，矩阵非空且 batchCount > 1 时，strideA 至少为 lda × n，stridex 和 stridey 至少覆盖相应逻辑向量的跨度。
- 算子输入 shape：A 为 [batchCount, lda, n]，x 为 [batchCount, *]，输出 shape：y 为 [batchCount, *]
- Host 侧不做流同步，调用方需自行管理同步

#### 调用示例

示例代码如下。在项目根目录执行以下命令编译和运行aclblasSgemvStridedBatched算子示例：

```bash
bash build.sh --pkg --soc=ascend950 --ops=gemv_strided_batched --run
```

具体编译和执行细节请参见[编译与运行示例](https://gitcode.com/cann/ops-blas/blob/master/docs/zh/develop/compile_and_run_example.md)。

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

struct BlasHandleDeleter {
    void operator()(aclblasHandle_t h) const { aclblasDestroy(h); }
};

int aclblasSgemvStridedBatchedTest(AclContext& ctx)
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
    int m = 8, n = 4, batchCount = 2;
    int lda = m, incx = 1, incy = 1;
    // trans=T: A^T is n×m, so x has m elements and y has n elements
    int64_t strideA = static_cast<int64_t>(lda) * n;
    int64_t stridex = m, stridey = n;
    float alpha = 1.0f, beta = 0.0f;

    size_t aBytes = static_cast<size_t>(batchCount) * strideA * sizeof(float);
    size_t xBytes = static_cast<size_t>(batchCount) * stridex * sizeof(float);
    size_t yBytes = static_cast<size_t>(batchCount) * stridey * sizeof(float);

    std::vector<float> hA(aBytes / sizeof(float), 1.0f);
    std::vector<float> hX(xBytes / sizeof(float), 2.0f);
    std::vector<float> hY(yBytes / sizeof(float), 0.0f);

    // 3. 申请 Device 内存并拷贝数据
    void *dA = nullptr, *dx = nullptr, *dy = nullptr;
    auto aclRet = aclrtMalloc(&dA, aBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc dA failed. ERROR: %d\n", aclRet); return aclRet);
    std::unique_ptr<void, aclError (*)(void*)> dAPtr(dA, aclrtFree);

    aclRet = aclrtMalloc(&dx, xBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc dx failed. ERROR: %d\n", aclRet); return aclRet);
    std::unique_ptr<void, aclError (*)(void*)> dxPtr(dx, aclrtFree);

    aclRet = aclrtMalloc(&dy, yBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc dy failed. ERROR: %d\n", aclRet); return aclRet);
    std::unique_ptr<void, aclError (*)(void*)> dyPtr(dy, aclrtFree);

    aclRet = aclrtMemcpy(dA, aBytes, hA.data(), aBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy H2D dA failed. ERROR: %d\n", aclRet); return aclRet);

    aclRet = aclrtMemcpy(dx, xBytes, hX.data(), xBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy H2D dx failed. ERROR: %d\n", aclRet); return aclRet);

    aclRet = aclrtMemcpy(dy, yBytes, hY.data(), yBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy H2D dy failed. ERROR: %d\n", aclRet); return aclRet);

    // 4. 调用 aclblasSgemvStridedBatched
    blasRet = aclblasSgemvStridedBatched(
        static_cast<aclblasHandle_t>(handlePtr.get()),
        ACLBLAS_OP_T, m, n, &alpha,
        static_cast<const float*>(dA), lda, strideA,
        static_cast<const float*>(dx), incx, stridex,
        &beta,
        static_cast<float*>(dy), incy, stridey,
        batchCount);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS,
              LOG_PRINT("aclblasSgemvStridedBatched failed. ERROR: %d\n", blasRet); return blasRet);

    // 5. 同步等待任务执行结束
    aclRet = aclrtSynchronizeStream(stream);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", aclRet); return aclRet);

    // 6. 将结果从 Device 拷贝回 Host 并打印
    std::vector<float> hYOut(static_cast<size_t>(batchCount) * stridey);
    aclRet = aclrtMemcpy(hYOut.data(), yBytes, dy, yBytes, ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy D2H dy failed. ERROR: %d\n", aclRet); return aclRet);

    // trans=T: output y has n elements per batch
    for (int b = 0; b < batchCount; b++) {
        LOG_PRINT("Batch %d:", b);
        for (int i = 0; i < n; i++) {
            LOG_PRINT(" %.4f", static_cast<double>(hYOut[b * stridey + i * incy]));
        }
        LOG_PRINT("\n");
    }

    return ACL_SUCCESS;
}

int main()
{
    AclContext ctx(0);
    auto ret = ctx.Init();
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = aclblasSgemvStridedBatchedTest(ctx);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclblasSgemvStridedBatchedTest failed. ERROR: %d\n", ret); return ret);
    return 0;
}
```

### aclblasHSHgemvStridedBatched

#### 产品支持情况

- Ascend 950PR / Ascend 950DT：支持
- Atlas A3 训练系列产品 / Atlas A3 推理系列产品：支持
- Atlas A2 训练系列产品 / Atlas A2 推理系列产品：支持

#### 函数原型

```cpp
aclblasStatus_t aclblasHSHgemvStridedBatched(aclblasHandle_t handle, aclblasOperation_t trans, int m, int n, const float *alpha, const uint16_t *A, int lda, int64_t strideA, const uint16_t *x, int incx, int64_t stridex, const float *beta, uint16_t *y, int incy, int64_t stridey, int batchCount)
```

#### 参数说明

| 参数名 | 输入/输出 | 参数类型 | 说明 |
|--------|----------|---------|------|
| handle | 输入 | aclblasHandle_t | ops-blas 库上下文句柄，携带 stream，Host 内存 |
| trans | 输入 | aclblasOperation_t | 矩阵运算类型：ACLBLAS_OP_N / ACLBLAS_OP_T / ACLBLAS_OP_C，Host 内存 |
| m | 输入 | int | 矩阵 A 的行数，m >= 0，Host 内存 |
| n | 输入 | int | 矩阵 A 的列数，n >= 0，Host 内存 |
| alpha | 输入 | const float*（FP32） | 标量缩放因子指针，Host 内存；非空调用时 arch35 上传入 Device 指针在解引用前被拒绝并返回 `ACLBLAS_STATUS_INVALID_VALUE` |
| A | 输入 | const uint16_t*（FP16） | 一组列主序矩阵，第 b 个矩阵起始于 A + b * strideA，Device 内存 |
| lda | 输入 | int | 矩阵 A 的前导维度，lda >= max(1, m)，Host 内存 |
| strideA | 输入 | int64_t | batch 间 A 的步长（元素数），strideA > 0，Host 内存 |
| x | 输入 | const uint16_t*（FP16） | 一组向量，第 b 个向量起始于 x + b * stridex，Device 内存 |
| incx | 输入 | int | x 向量内元素步长，incx != 0 且 incx != INT_MIN，Host 内存 |
| stridex | 输入 | int64_t | batch 间 x 的步长（元素数），stridex > 0，Host 内存 |
| beta | 输入 | const float*（FP32） | 标量缩放因子指针，Host 内存；非空调用时 arch35 上传入 Device 指针在解引用前被拒绝并返回 `ACLBLAS_STATUS_INVALID_VALUE` |
| y | 输入/输出 | uint16_t*（FP16） | 一组向量，第 b 个向量起始于 y + b * stridey，被结果覆盖，Device 内存 |
| incy | 输入 | int | y 向量内元素步长，incy != 0 且 incy != INT_MIN，Host 内存 |
| stridey | 输入 | int64_t | batch 间 y 的起始偏移（元素数），stridey > 0；批输出向量不得重叠，见输出批次约束，Host 内存 |
| batchCount | 输入 | int | 批量大小，batchCount >= 0，Host 内存 |

#### 约束说明

与 aclblasSgemvStridedBatched 相同。A 和 x 为 FP16 数据（用 uint16_t 表示），y 为 FP16 输出，alpha/beta 始终为 FP32 标量。内部使用 FP32 精度计算，结果转换为 FP16 输出。

#### 调用示例

调用方式与 aclblasSgemvStridedBatched 类似，仅将 A、x、y 数据类型从 `float` 替换为 `uint16_t`（FP16）。完整示例代码如下：

```cpp
#include <cstdio>
#include <cstring>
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
        if (stream_ != nullptr) { aclrtDestroyStream(stream_); stream_ = nullptr; }
        if (deviceSet_) { aclrtResetDevice(deviceId_); deviceSet_ = false; }
        if (aclInited_) { aclFinalize(); aclInited_ = false; }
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
    bool aclInited_ = false, deviceSet_ = false;
};

static float fp16_to_float(uint16_t h)
{
    uint32_t sign = (uint32_t)(h & 0x8000) << 16;
    uint32_t exp = (h >> 10) & 0x1F;
    uint32_t mant = h & 0x3FF;
    uint32_t bits;
    if (exp == 0) {
        bits = sign;
    } else if (exp == 0x1F) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp - 15 + 127) << 23) | (mant << 13);
    }
    float f;
    memcpy(&f, &bits, 4);
    return f;
}

struct BlasHandleDeleter {
    void operator()(aclblasHandle_t h) const { aclblasDestroy(h); }
};

int aclblasHSHgemvStridedBatchedTest(AclContext& ctx)
{
    // 1. 创建 ops-blas 句柄
    aclrtStream stream = ctx.Stream();
    aclblasHandle_t rawHandle = nullptr;
    auto blasRet = aclblasCreate(&rawHandle);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS,
              LOG_PRINT("aclblasCreate failed. ERROR: %d\n", blasRet); return blasRet);
    std::unique_ptr<std::remove_pointer<aclblasHandle_t>::type, BlasHandleDeleter> handlePtr(rawHandle);
    blasRet = aclblasSetStream(static_cast<aclblasHandle_t>(handlePtr.get()), stream);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS,
              LOG_PRINT("aclblasSetStream failed. ERROR: %d\n", blasRet); return blasRet);

    // 2. 准备 Host 数据
    int m = 8, n = 4, batchCount = 2;
    LOG_PRINT("[INFO] m=%d, n=%d, batchCount=%d, trans=T\n", m, n, batchCount);
    int lda = m, incx = 1, incy = 1;
    int64_t strideA = static_cast<int64_t>(lda) * n;
    int64_t stridex = m, stridey = n;
    float alpha = 1.0f, beta = 0.0f;  // FP16 接口的 alpha/beta 仍为 FP32
    LOG_PRINT("[INFO] alpha=%.1f, beta=%.1f, lda=%d, incx=%d, incy=%d\n", alpha, beta, lda, incx, incy);

    size_t elemSize = sizeof(uint16_t);
    size_t aBytes = static_cast<size_t>(batchCount) * strideA * elemSize;
    size_t xBytes = static_cast<size_t>(batchCount) * stridex * elemSize;
    size_t yBytes = static_cast<size_t>(batchCount) * stridey * elemSize;
    if (batchCount == 0) {
        LOG_PRINT("[INFO] batchCount=0, skip computation\n");
        return ACL_SUCCESS;
    }

    // FP16 数据: 1.0f = 0x3C00, 2.0f = 0x4000
    std::vector<uint16_t> hA(batchCount * strideA, 0x3C00);
    std::vector<uint16_t> hX(batchCount * stridex, 0x4000);
    std::vector<uint16_t> hY(batchCount * stridey, 0);

    // 3. 申请 Device 内存并拷贝数据
    void *dA = nullptr, *dx = nullptr, *dy = nullptr;
    auto aclRet = aclrtMalloc(&dA, aBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc dA failed. ERROR: %d\n", aclRet); return aclRet);
    std::unique_ptr<void, aclError (*)(void*)> dAPtr(dA, aclrtFree);
    aclRet = aclrtMalloc(&dx, xBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc dx failed. ERROR: %d\n", aclRet); return aclRet);
    std::unique_ptr<void, aclError (*)(void*)> dxPtr(dx, aclrtFree);
    aclRet = aclrtMalloc(&dy, yBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc dy failed. ERROR: %d\n", aclRet); return aclRet);
    std::unique_ptr<void, aclError (*)(void*)> dyPtr(dy, aclrtFree);

    aclRet = aclrtMemcpy(dA, aBytes, hA.data(), aBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy H2D dA failed. ERROR: %d\n", aclRet); return aclRet);
    aclRet = aclrtMemcpy(dx, xBytes, hX.data(), xBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy H2D dx failed. ERROR: %d\n", aclRet); return aclRet);

    // 4. 调用 aclblasHSHgemvStridedBatched
    LOG_PRINT("[INFO] Calling aclblasHSHgemvStridedBatched...\n");
    blasRet = aclblasHSHgemvStridedBatched(
        static_cast<aclblasHandle_t>(handlePtr.get()),
        ACLBLAS_OP_T, m, n, &alpha,
        static_cast<const uint16_t*>(dA), lda, strideA,
        static_cast<const uint16_t*>(dx), incx, stridex,
        &beta,
        static_cast<uint16_t*>(dy), incy, stridey,
        batchCount);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS,
              LOG_PRINT("aclblasHSHgemvStridedBatched failed. ERROR: %d\n", blasRet); return blasRet);

    // 5. 同步等待任务执行结束
    aclRet = aclrtSynchronizeStream(stream);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", aclRet); return aclRet);

    // 6. 将结果从 Device 拷贝回 Host 并打印
    std::vector<uint16_t> hYOut(batchCount * stridey);
    aclRet = aclrtMemcpy(hYOut.data(), yBytes, dy, yBytes, ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy D2H dy failed. ERROR: %d\n", aclRet); return aclRet);

    for (int b = 0; b < batchCount; b++) {
        LOG_PRINT("Batch %d:", b);
        for (int i = 0; i < n; i++) {
            LOG_PRINT(" %.4f", static_cast<double>(fp16_to_float(hYOut[b * stridey + i * incy])));
        }
        LOG_PRINT("\n");
    }
    LOG_PRINT("[INFO] aclblasHSHgemvStridedBatched test PASSED\n");
    return ACL_SUCCESS;
}

int main()
{
    AclContext ctx(0);
    auto ret = ctx.Init();
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("AclContext Init failed. ERROR: %d\n", ret); return ret);
    ret = aclblasHSHgemvStridedBatchedTest(ctx);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclblasHSHgemvStridedBatchedTest failed. ERROR: %d\n", ret); return ret);
    return 0;
}
```

### aclblasHSSgemvStridedBatched

#### 产品支持情况

- Ascend 950PR / Ascend 950DT：支持
- Atlas A3 训练系列产品 / Atlas A3 推理系列产品：支持
- Atlas A2 训练系列产品 / Atlas A2 推理系列产品：支持

#### 函数原型

```cpp
aclblasStatus_t aclblasHSSgemvStridedBatched(aclblasHandle_t handle, aclblasOperation_t trans, int m, int n, const float *alpha, const uint16_t *A, int lda, int64_t strideA, const uint16_t *x, int incx, int64_t stridex, const float *beta, float *y, int incy, int64_t stridey, int batchCount)
```

#### 参数说明

| 参数名 | 输入/输出 | 参数类型 | 说明 |
|--------|----------|---------|------|
| handle | 输入 | aclblasHandle_t | ops-blas 库上下文句柄，携带 stream，Host 内存 |
| trans | 输入 | aclblasOperation_t | 矩阵运算类型：ACLBLAS_OP_N / ACLBLAS_OP_T / ACLBLAS_OP_C，Host 内存 |
| m | 输入 | int | 矩阵 A 的行数，m >= 0，Host 内存 |
| n | 输入 | int | 矩阵 A 的列数，n >= 0，Host 内存 |
| alpha | 输入 | const float*（FP32） | 标量缩放因子指针，Host 内存；非空调用时 arch35 上传入 Device 指针在解引用前被拒绝并返回 `ACLBLAS_STATUS_INVALID_VALUE` |
| A | 输入 | const uint16_t*（FP16） | 一组列主序矩阵，第 b 个矩阵起始于 A + b * strideA，Device 内存 |
| lda | 输入 | int | 矩阵 A 的前导维度，lda >= max(1, m)，Host 内存 |
| strideA | 输入 | int64_t | batch 间 A 的步长（元素数），strideA > 0，Host 内存 |
| x | 输入 | const uint16_t*（FP16） | 一组向量，第 b 个向量起始于 x + b * stridex，Device 内存 |
| incx | 输入 | int | x 向量内元素步长，incx != 0 且 incx != INT_MIN，Host 内存 |
| stridex | 输入 | int64_t | batch 间 x 的步长（元素数），stridex > 0，Host 内存 |
| beta | 输入 | const float*（FP32） | 标量缩放因子指针，Host 内存；非空调用时 arch35 上传入 Device 指针在解引用前被拒绝并返回 `ACLBLAS_STATUS_INVALID_VALUE` |
| y | 输入/输出 | float*（FP32） | 一组向量，第 b 个向量起始于 y + b * stridey，被结果覆盖，Device 内存 |
| incy | 输入 | int | y 向量内元素步长，incy != 0 且 incy != INT_MIN，Host 内存 |
| stridey | 输入 | int64_t | batch 间 y 的起始偏移（元素数），stridey > 0；批输出向量不得重叠，见输出批次约束，Host 内存 |
| batchCount | 输入 | int | 批量大小，batchCount >= 0，Host 内存 |

#### 约束说明

与 aclblasSgemvStridedBatched 相同。A 和 x 为 FP16 数据（用 uint16_t 表示），y 为 FP32 输出，alpha/beta 始终为 FP32 标量。内部使用 FP32 精度计算，结果直接以 FP32 输出（无精度损失）。

#### 调用示例

调用方式与 aclblasSgemvStridedBatched 类似，A 和 x 使用 `uint16_t`（FP16），y 使用 `float`（FP32）。完整示例代码如下：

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
        if (stream_ != nullptr) { aclrtDestroyStream(stream_); stream_ = nullptr; }
        if (deviceSet_) { aclrtResetDevice(deviceId_); deviceSet_ = false; }
        if (aclInited_) { aclFinalize(); aclInited_ = false; }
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
    bool aclInited_ = false, deviceSet_ = false;
};

struct BlasHandleDeleter {
    void operator()(aclblasHandle_t h) const { aclblasDestroy(h); }
};

int aclblasHSSgemvStridedBatchedTest(AclContext& ctx)
{
    // 1. 创建 ops-blas 句柄
    aclrtStream stream = ctx.Stream();
    aclblasHandle_t rawHandle = nullptr;
    auto blasRet = aclblasCreate(&rawHandle);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS,
              LOG_PRINT("aclblasCreate failed. ERROR: %d\n", blasRet); return blasRet);
    std::unique_ptr<std::remove_pointer<aclblasHandle_t>::type, BlasHandleDeleter> handlePtr(rawHandle);
    blasRet = aclblasSetStream(static_cast<aclblasHandle_t>(handlePtr.get()), stream);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS,
              LOG_PRINT("aclblasSetStream failed. ERROR: %d\n", blasRet); return blasRet);

    // 2. 准备 Host 数据
    int m = 8, n = 4, batchCount = 2;
    LOG_PRINT("[INFO] m=%d, n=%d, batchCount=%d, trans=T\n", m, n, batchCount);
    int lda = m, incx = 1, incy = 1;
    int64_t strideA = static_cast<int64_t>(lda) * n;
    int64_t stridex = m, stridey = n;
    float alpha = 1.0f, beta = 0.0f;  // alpha/beta 为 FP32
    LOG_PRINT("[INFO] alpha=%.1f, beta=%.1f, lda=%d, incx=%d, incy=%d\n", alpha, beta, lda, incx, incy);

    size_t aBytes = static_cast<size_t>(batchCount) * strideA * sizeof(uint16_t);
    size_t xBytes = static_cast<size_t>(batchCount) * stridex * sizeof(uint16_t);
    size_t yBytes = static_cast<size_t>(batchCount) * stridey * sizeof(float);  // y: FP32
    if (batchCount == 0) {
        LOG_PRINT("[INFO] batchCount=0, skip computation\n");
        return ACL_SUCCESS;
    }

    // FP16 数据: 1.0f = 0x3C00, 2.0f = 0x4000
    std::vector<uint16_t> hA(batchCount * strideA, 0x3C00);
    std::vector<uint16_t> hX(batchCount * stridex, 0x4000);
    std::vector<float> hY(batchCount * stridey, 0.0f);

    // 3. 申请 Device 内存并拷贝数据
    void *dA = nullptr, *dx = nullptr, *dy = nullptr;
    auto aclRet = aclrtMalloc(&dA, aBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc dA failed. ERROR: %d\n", aclRet); return aclRet);
    std::unique_ptr<void, aclError (*)(void*)> dAPtr(dA, aclrtFree);
    aclRet = aclrtMalloc(&dx, xBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc dx failed. ERROR: %d\n", aclRet); return aclRet);
    std::unique_ptr<void, aclError (*)(void*)> dxPtr(dx, aclrtFree);
    aclRet = aclrtMalloc(&dy, yBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc dy failed. ERROR: %d\n", aclRet); return aclRet);
    std::unique_ptr<void, aclError (*)(void*)> dyPtr(dy, aclrtFree);

    aclRet = aclrtMemcpy(dA, aBytes, hA.data(), aBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy H2D dA failed. ERROR: %d\n", aclRet); return aclRet);
    aclRet = aclrtMemcpy(dx, xBytes, hX.data(), xBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy H2D dx failed. ERROR: %d\n", aclRet); return aclRet);

    // 4. 调用 aclblasHSSgemvStridedBatched
    LOG_PRINT("[INFO] Calling aclblasHSSgemvStridedBatched...\n");
    blasRet = aclblasHSSgemvStridedBatched(
        static_cast<aclblasHandle_t>(handlePtr.get()),
        ACLBLAS_OP_T, m, n, &alpha,
        static_cast<const uint16_t*>(dA), lda, strideA,
        static_cast<const uint16_t*>(dx), incx, stridex,
        &beta,
        static_cast<float*>(dy), incy, stridey,
        batchCount);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS,
              LOG_PRINT("aclblasHSSgemvStridedBatched failed. ERROR: %d\n", blasRet); return blasRet);

    // 5. 同步等待任务执行结束
    aclRet = aclrtSynchronizeStream(stream);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", aclRet); return aclRet);

    // 6. 将结果从 Device 拷贝回 Host 并打印（y 为 FP32，直接打印）
    std::vector<float> hYOut(batchCount * stridey);
    aclRet = aclrtMemcpy(hYOut.data(), yBytes, dy, yBytes, ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy D2H dy failed. ERROR: %d\n", aclRet); return aclRet);

    for (int b = 0; b < batchCount; b++) {
        LOG_PRINT("Batch %d:", b);
        for (int i = 0; i < n; i++) {
            LOG_PRINT(" %.4f", static_cast<double>(hYOut[b * stridey + i * incy]));
        }
        LOG_PRINT("\n");
    }
    LOG_PRINT("[INFO] aclblasHSSgemvStridedBatched test PASSED\n");
    return ACL_SUCCESS;
}

int main()
{
    AclContext ctx(0);
    auto ret = ctx.Init();
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("AclContext Init failed. ERROR: %d\n", ret); return ret);
    ret = aclblasHSSgemvStridedBatchedTest(ctx);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclblasHSSgemvStridedBatchedTest failed. ERROR: %d\n", ret); return ret);
    return 0;
}
```

### aclblasTSTgemvStridedBatched

#### 产品支持情况

- Ascend 950PR / Ascend 950DT：支持
- Atlas A3 训练系列产品 / Atlas A3 推理系列产品：支持
- Atlas A2 训练系列产品 / Atlas A2 推理系列产品：支持

#### 函数原型

```cpp
aclblasStatus_t aclblasTSTgemvStridedBatched(aclblasHandle_t handle, aclblasOperation_t trans, int m, int n, const float *alpha, const uint16_t *A, int lda, int64_t strideA, const uint16_t *x, int incx, int64_t stridex, const float *beta, uint16_t *y, int incy, int64_t stridey, int batchCount)
```

#### 参数说明

| 参数名 | 输入/输出 | 参数类型 | 说明 |
|--------|----------|---------|------|
| handle | 输入 | aclblasHandle_t | ops-blas 库上下文句柄，携带 stream，Host 内存 |
| trans | 输入 | aclblasOperation_t | 矩阵运算类型：ACLBLAS_OP_N / ACLBLAS_OP_T / ACLBLAS_OP_C，Host 内存 |
| m | 输入 | int | 矩阵 A 的行数，m >= 0，Host 内存 |
| n | 输入 | int | 矩阵 A 的列数，n >= 0，Host 内存 |
| alpha | 输入 | const float*（FP32） | 标量缩放因子指针，Host 内存；非空调用时 arch35 上传入 Device 指针在解引用前被拒绝并返回 `ACLBLAS_STATUS_INVALID_VALUE` |
| A | 输入 | const uint16_t*（BF16） | 一组列主序矩阵，第 b 个矩阵起始于 A + b * strideA，Device 内存 |
| lda | 输入 | int | 矩阵 A 的前导维度，lda >= max(1, m)，Host 内存 |
| strideA | 输入 | int64_t | batch 间 A 的步长（元素数），strideA > 0，Host 内存 |
| x | 输入 | const uint16_t*（BF16） | 一组向量，第 b 个向量起始于 x + b * stridex，Device 内存 |
| incx | 输入 | int | x 向量内元素步长，incx != 0 且 incx != INT_MIN，Host 内存 |
| stridex | 输入 | int64_t | batch 间 x 的步长（元素数），stridex > 0，Host 内存 |
| beta | 输入 | const float*（FP32） | 标量缩放因子指针，Host 内存；非空调用时 arch35 上传入 Device 指针在解引用前被拒绝并返回 `ACLBLAS_STATUS_INVALID_VALUE` |
| y | 输入/输出 | uint16_t*（BF16） | 一组向量，第 b 个向量起始于 y + b * stridey，被结果覆盖，Device 内存 |
| incy | 输入 | int | y 向量内元素步长，incy != 0 且 incy != INT_MIN，Host 内存 |
| stridey | 输入 | int64_t | batch 间 y 的起始偏移（元素数），stridey > 0；批输出向量不得重叠，见输出批次约束，Host 内存 |
| batchCount | 输入 | int | 批量大小，batchCount >= 0，Host 内存 |

#### 约束说明

与 aclblasSgemvStridedBatched 相同。A 和 x 为 BF16 数据（用 uint16_t 表示），y 为 BF16 输出，alpha/beta 始终为 FP32 标量。内部使用 FP32 精度计算，结果转换为 BF16 输出。

#### 调用示例

调用方式与 aclblasHSHgemvStridedBatched 类似，仅数据类型从 FP16 替换为 BF16（同样用 uint16_t 表示）。完整示例代码如下：

```cpp
#include <cstdio>
#include <cstring>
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
        if (stream_ != nullptr) { aclrtDestroyStream(stream_); stream_ = nullptr; }
        if (deviceSet_) { aclrtResetDevice(deviceId_); deviceSet_ = false; }
        if (aclInited_) { aclFinalize(); aclInited_ = false; }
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
    bool aclInited_ = false, deviceSet_ = false;
};

static float bf16_to_float(uint16_t bf)
{
    uint32_t bits = (uint32_t)bf << 16;
    float f;
    memcpy(&f, &bits, 4);
    return f;
}

struct BlasHandleDeleter {
    void operator()(aclblasHandle_t h) const { aclblasDestroy(h); }
};

int aclblasTSTgemvStridedBatchedTest(AclContext& ctx)
{
    // 1. 创建 ops-blas 句柄
    aclrtStream stream = ctx.Stream();
    aclblasHandle_t rawHandle = nullptr;
    auto blasRet = aclblasCreate(&rawHandle);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS,
              LOG_PRINT("aclblasCreate failed. ERROR: %d\n", blasRet); return blasRet);
    std::unique_ptr<std::remove_pointer<aclblasHandle_t>::type, BlasHandleDeleter> handlePtr(rawHandle);
    blasRet = aclblasSetStream(static_cast<aclblasHandle_t>(handlePtr.get()), stream);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS,
              LOG_PRINT("aclblasSetStream failed. ERROR: %d\n", blasRet); return blasRet);

    // 2. 准备 Host 数据
    int m = 8, n = 4, batchCount = 2;
    LOG_PRINT("[INFO] m=%d, n=%d, batchCount=%d, trans=T\n", m, n, batchCount);
    int lda = m, incx = 1, incy = 1;
    int64_t strideA = static_cast<int64_t>(lda) * n;
    int64_t stridex = m, stridey = n;
    float alpha = 1.0f, beta = 0.0f;  // BF16 接口的 alpha/beta 为 FP32
    LOG_PRINT("[INFO] alpha=%.1f, beta=%.1f, lda=%d, incx=%d, incy=%d\n", alpha, beta, lda, incx, incy);

    size_t elemSize = sizeof(uint16_t);  // BF16 用 uint16_t 表示
    size_t aBytes = static_cast<size_t>(batchCount) * strideA * elemSize;
    size_t xBytes = static_cast<size_t>(batchCount) * stridex * elemSize;
    size_t yBytes = static_cast<size_t>(batchCount) * stridey * elemSize;
    if (batchCount == 0) {
        LOG_PRINT("[INFO] batchCount=0, skip computation\n");
        return ACL_SUCCESS;
    }

    // BF16 数据: 1.0f = 0x3F80, 2.0f = 0x4000
    std::vector<uint16_t> hA(batchCount * strideA, 0x3F80);
    std::vector<uint16_t> hX(batchCount * stridex, 0x4000);
    std::vector<uint16_t> hY(batchCount * stridey, 0);

    // 3. 申请 Device 内存并拷贝数据
    void *dA = nullptr, *dx = nullptr, *dy = nullptr;
    auto aclRet = aclrtMalloc(&dA, aBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc dA failed. ERROR: %d\n", aclRet); return aclRet);
    std::unique_ptr<void, aclError (*)(void*)> dAPtr(dA, aclrtFree);
    aclRet = aclrtMalloc(&dx, xBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc dx failed. ERROR: %d\n", aclRet); return aclRet);
    std::unique_ptr<void, aclError (*)(void*)> dxPtr(dx, aclrtFree);
    aclRet = aclrtMalloc(&dy, yBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc dy failed. ERROR: %d\n", aclRet); return aclRet);
    std::unique_ptr<void, aclError (*)(void*)> dyPtr(dy, aclrtFree);

    aclRet = aclrtMemcpy(dA, aBytes, hA.data(), aBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy H2D dA failed. ERROR: %d\n", aclRet); return aclRet);
    aclRet = aclrtMemcpy(dx, xBytes, hX.data(), xBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy H2D dx failed. ERROR: %d\n", aclRet); return aclRet);

    // 4. 调用 aclblasTSTgemvStridedBatched
    LOG_PRINT("[INFO] Calling aclblasTSTgemvStridedBatched...\n");
    blasRet = aclblasTSTgemvStridedBatched(
        static_cast<aclblasHandle_t>(handlePtr.get()),
        ACLBLAS_OP_T, m, n, &alpha,
        static_cast<const uint16_t*>(dA), lda, strideA,
        static_cast<const uint16_t*>(dx), incx, stridex,
        &beta,
        static_cast<uint16_t*>(dy), incy, stridey,
        batchCount);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS,
              LOG_PRINT("aclblasTSTgemvStridedBatched failed. ERROR: %d\n", blasRet); return blasRet);

    // 5. 同步等待任务执行结束
    aclRet = aclrtSynchronizeStream(stream);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", aclRet); return aclRet);

    // 6. 将结果从 Device 拷贝回 Host 并打印
    std::vector<uint16_t> hYOut(batchCount * stridey);
    aclRet = aclrtMemcpy(hYOut.data(), yBytes, dy, yBytes, ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy D2H dy failed. ERROR: %d\n", aclRet); return aclRet);

    for (int b = 0; b < batchCount; b++) {
        LOG_PRINT("Batch %d:", b);
        for (int i = 0; i < n; i++) {
            LOG_PRINT(" %.4f", static_cast<double>(bf16_to_float(hYOut[b * stridey + i * incy])));
        }
        LOG_PRINT("\n");
    }
    LOG_PRINT("[INFO] aclblasTSTgemvStridedBatched test PASSED\n");
    return ACL_SUCCESS;
}

int main()
{
    AclContext ctx(0);
    auto ret = ctx.Init();
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("AclContext Init failed. ERROR: %d\n", ret); return ret);
    ret = aclblasTSTgemvStridedBatchedTest(ctx);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclblasTSTgemvStridedBatchedTest failed. ERROR: %d\n", ret); return ret);
    return 0;
}
```

### aclblasTSSgemvStridedBatched

#### 产品支持情况

- Ascend 950PR / Ascend 950DT：支持
- Atlas A3 训练系列产品 / Atlas A3 推理系列产品：支持
- Atlas A2 训练系列产品 / Atlas A2 推理系列产品：支持

#### 函数原型

```cpp
aclblasStatus_t aclblasTSSgemvStridedBatched(aclblasHandle_t handle, aclblasOperation_t trans, int m, int n, const float *alpha, const uint16_t *A, int lda, int64_t strideA, const uint16_t *x, int incx, int64_t stridex, const float *beta, float *y, int incy, int64_t stridey, int batchCount)
```

#### 参数说明

| 参数名 | 输入/输出 | 参数类型 | 说明 |
|--------|----------|---------|------|
| handle | 输入 | aclblasHandle_t | ops-blas 库上下文句柄，携带 stream，Host 内存 |
| trans | 输入 | aclblasOperation_t | 矩阵运算类型：ACLBLAS_OP_N / ACLBLAS_OP_T / ACLBLAS_OP_C，Host 内存 |
| m | 输入 | int | 矩阵 A 的行数，m >= 0，Host 内存 |
| n | 输入 | int | 矩阵 A 的列数，n >= 0，Host 内存 |
| alpha | 输入 | const float*（FP32） | 标量缩放因子指针，Host 内存；非空调用时 arch35 上传入 Device 指针在解引用前被拒绝并返回 `ACLBLAS_STATUS_INVALID_VALUE` |
| A | 输入 | const uint16_t*（BF16） | 一组列主序矩阵，第 b 个矩阵起始于 A + b * strideA，Device 内存 |
| lda | 输入 | int | 矩阵 A 的前导维度，lda >= max(1, m)，Host 内存 |
| strideA | 输入 | int64_t | batch 间 A 的步长（元素数），strideA > 0，Host 内存 |
| x | 输入 | const uint16_t*（BF16） | 一组向量，第 b 个向量起始于 x + b * stridex，Device 内存 |
| incx | 输入 | int | x 向量内元素步长，incx != 0 且 incx != INT_MIN，Host 内存 |
| stridex | 输入 | int64_t | batch 间 x 的步长（元素数），stridex > 0，Host 内存 |
| beta | 输入 | const float*（FP32） | 标量缩放因子指针，Host 内存；非空调用时 arch35 上传入 Device 指针在解引用前被拒绝并返回 `ACLBLAS_STATUS_INVALID_VALUE` |
| y | 输入/输出 | float*（FP32） | 一组向量，第 b 个向量起始于 y + b * stridey，被结果覆盖，Device 内存 |
| incy | 输入 | int | y 向量内元素步长，incy != 0 且 incy != INT_MIN，Host 内存 |
| stridey | 输入 | int64_t | batch 间 y 的起始偏移（元素数），stridey > 0；批输出向量不得重叠，见输出批次约束，Host 内存 |
| batchCount | 输入 | int | 批量大小，batchCount >= 0，Host 内存 |

#### 约束说明

与 aclblasSgemvStridedBatched 相同。A 和 x 为 BF16 数据（用 uint16_t 表示），y 为 FP32 输出，alpha/beta 始终为 FP32 标量。内部使用 FP32 精度计算，结果直接以 FP32 输出（无精度损失）。

#### 调用示例

调用方式与 aclblasHSSgemvStridedBatched 类似，A/x 数据类型从 FP16 替换为 BF16（同样用 uint16_t 表示），y 保持 float（FP32）。完整示例代码如下：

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
        if (stream_ != nullptr) { aclrtDestroyStream(stream_); stream_ = nullptr; }
        if (deviceSet_) { aclrtResetDevice(deviceId_); deviceSet_ = false; }
        if (aclInited_) { aclFinalize(); aclInited_ = false; }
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
    bool aclInited_ = false, deviceSet_ = false;
};

struct BlasHandleDeleter {
    void operator()(aclblasHandle_t h) const { aclblasDestroy(h); }
};

int aclblasTSSgemvStridedBatchedTest(AclContext& ctx)
{
    // 1. 创建 ops-blas 句柄
    aclrtStream stream = ctx.Stream();
    aclblasHandle_t rawHandle = nullptr;
    auto blasRet = aclblasCreate(&rawHandle);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS,
              LOG_PRINT("aclblasCreate failed. ERROR: %d\n", blasRet); return blasRet);
    std::unique_ptr<std::remove_pointer<aclblasHandle_t>::type, BlasHandleDeleter> handlePtr(rawHandle);
    blasRet = aclblasSetStream(static_cast<aclblasHandle_t>(handlePtr.get()), stream);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS,
              LOG_PRINT("aclblasSetStream failed. ERROR: %d\n", blasRet); return blasRet);

    // 2. 准备 Host 数据
    int m = 8, n = 4, batchCount = 2;
    LOG_PRINT("[INFO] m=%d, n=%d, batchCount=%d, trans=T\n", m, n, batchCount);
    int lda = m, incx = 1, incy = 1;
    int64_t strideA = static_cast<int64_t>(lda) * n;
    int64_t stridex = m, stridey = n;
    float alpha = 1.0f, beta = 0.0f;
    LOG_PRINT("[INFO] alpha=%.1f, beta=%.1f, lda=%d, incx=%d, incy=%d\n", alpha, beta, lda, incx, incy);

    size_t aBytes = static_cast<size_t>(batchCount) * strideA * sizeof(uint16_t);  // A: BF16
    size_t xBytes = static_cast<size_t>(batchCount) * stridex * sizeof(uint16_t);  // x: BF16
    size_t yBytes = static_cast<size_t>(batchCount) * stridey * sizeof(float);     // y: FP32
    if (batchCount == 0) {
        LOG_PRINT("[INFO] batchCount=0, skip computation\n");
        return ACL_SUCCESS;
    }

    // BF16 数据: 1.0f = 0x3F80, 2.0f = 0x4000
    std::vector<uint16_t> hA(batchCount * strideA, 0x3F80);
    std::vector<uint16_t> hX(batchCount * stridex, 0x4000);
    std::vector<float> hY(batchCount * stridey, 0.0f);

    // 3. 申请 Device 内存并拷贝数据
    void *dA = nullptr, *dx = nullptr, *dy = nullptr;
    auto aclRet = aclrtMalloc(&dA, aBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc dA failed. ERROR: %d\n", aclRet); return aclRet);
    std::unique_ptr<void, aclError (*)(void*)> dAPtr(dA, aclrtFree);
    aclRet = aclrtMalloc(&dx, xBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc dx failed. ERROR: %d\n", aclRet); return aclRet);
    std::unique_ptr<void, aclError (*)(void*)> dxPtr(dx, aclrtFree);
    aclRet = aclrtMalloc(&dy, yBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc dy failed. ERROR: %d\n", aclRet); return aclRet);
    std::unique_ptr<void, aclError (*)(void*)> dyPtr(dy, aclrtFree);

    aclRet = aclrtMemcpy(dA, aBytes, hA.data(), aBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy H2D dA failed. ERROR: %d\n", aclRet); return aclRet);
    aclRet = aclrtMemcpy(dx, xBytes, hX.data(), xBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy H2D dx failed. ERROR: %d\n", aclRet); return aclRet);

    // 4. 调用 aclblasTSSgemvStridedBatched
    LOG_PRINT("[INFO] Calling aclblasTSSgemvStridedBatched...\n");
    blasRet = aclblasTSSgemvStridedBatched(
        static_cast<aclblasHandle_t>(handlePtr.get()),
        ACLBLAS_OP_T, m, n, &alpha,
        static_cast<const uint16_t*>(dA), lda, strideA,
        static_cast<const uint16_t*>(dx), incx, stridex,
        &beta,
        static_cast<float*>(dy), incy, stridey,
        batchCount);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS,
              LOG_PRINT("aclblasTSSgemvStridedBatched failed. ERROR: %d\n", blasRet); return blasRet);

    // 5. 同步等待任务执行结束
    aclRet = aclrtSynchronizeStream(stream);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", aclRet); return aclRet);

    // 6. 将结果从 Device 拷贝回 Host 并打印（y 为 FP32，直接打印）
    std::vector<float> hYOut(batchCount * stridey);
    aclRet = aclrtMemcpy(hYOut.data(), yBytes, dy, yBytes, ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy D2H dy failed. ERROR: %d\n", aclRet); return aclRet);

    for (int b = 0; b < batchCount; b++) {
        LOG_PRINT("Batch %d:", b);
        for (int i = 0; i < n; i++) {
            LOG_PRINT(" %.4f", static_cast<double>(hYOut[b * stridey + i * incy]));
        }
        LOG_PRINT("\n");
    }
    LOG_PRINT("[INFO] aclblasTSSgemvStridedBatched test PASSED\n");
    return ACL_SUCCESS;
}

int main()
{
    AclContext ctx(0);
    auto ret = ctx.Init();
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("AclContext Init failed. ERROR: %d\n", ret); return ret);
    ret = aclblasTSSgemvStridedBatchedTest(ctx);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclblasTSSgemvStridedBatchedTest failed. ERROR: %d\n", ret); return ret);
    return 0;
}
```
