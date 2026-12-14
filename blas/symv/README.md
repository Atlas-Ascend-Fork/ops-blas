# Symv算子

## 算子概述

symv (Symmetric Matrix-Vector Multiplication) 实现对称矩阵与向量的乘法运算。该算子针对对称矩阵的存储特性进行优化，仅存储上三角或下三角部分，通过对称性推断未存储部分，高效完成矩阵与向量的乘加运算。

数学表达式：

```
y = alpha * A * x + beta * y
```

包含以下接口：

| 接口名 | 功能简述 |
|--------|---------|
| aclblasSsymv | 单精度对称矩阵-向量乘法 |
| aclblasCsymv | 单精度复数对称矩阵-向量乘法 |
| aclblasChemv | 单精度复数 Hermitian 矩阵-向量乘法 |

## 算子执行接口

### aclblasSsymv

#### 产品支持情况

- Ascend 950PR / Ascend 950DT：支持
- Atlas A3 训练系列产品 / Atlas A3 推理系列产品：支持
- Atlas A2 训练系列产品 / Atlas A2 推理系列产品：支持

#### 函数原型

```cpp
aclblasStatus_t aclblasSsymv(aclblasHandle_t handle, aclblasFillMode_t uplo, int n, const float* alpha, const float* A, int lda, const float* x, int incx, const float* beta, float* y, int incy)
```

#### 参数说明

| 参数名 | 输入/输出 | 参数类型 | 说明 |
|--------|----------|---------|------|
| handle | 输入 | aclblasHandle_t | ops-blas 库上下文句柄，携带 stream，Host 内存 |
| uplo | 输入 | aclblasFillMode_t | 指定矩阵 A 存储上三角（ACLBLAS_UPPER）或下三角（ACLBLAS_LOWER），Host 内存 |
| n | 输入 | int | 对称矩阵 A 的行数和列数，Host 内存 |
| alpha | 输入 | const float*（FP32） | 用于乘法的 float 标量；Arch22 支持 Host/Device 内存，Arch35 使用 Host 内存 |
| A | 输入 | const float*（FP32） | 对称矩阵 float 数组，维度为 lda x n，仅存储 uplo 指定的三角部分，Device 内存 |
| lda | 输入 | int | 用于存储矩阵 A 的二维数组的主维，lda >= max(1, n)，Host 内存 |
| x | 输入 | const float*（FP32） | float 向量，逻辑长度为 n，Device 内存；n > 0 时，物理存储至少包含 `1 + (n - 1) × abs(incx)` 个元素 |
| incx | 输入 | int | x 中连续元素之间的步长，incx != 0，Host 内存 |
| beta | 输入 | const float*（FP32） | 用于乘法的 float 标量。如果 beta == 0，则 y 不必是有效输入；Arch22 支持 Host/Device 内存，Arch35 使用 Host 内存 |
| y | 输入/输出 | float*（FP32） | float 向量，逻辑长度为 n，输入为初始 y 值，输出为计算结果，Device 内存；n > 0 时，物理存储至少包含 `1 + (n - 1) × abs(incy)` 个元素 |
| incy | 输入 | int | y 中连续元素之间的步长，incy != 0，Host 内存 |

#### 约束说明

- n >= 0
- incx != 0
- incy != 0
- lda >= max(1, n)
- n == 0 时直接返回成功，不访问 alpha、beta、A、x、y，允许这些指针为空；uplo 与 handle 的校验先于 n == 0 早退，uplo 非法时即使 n == 0 也返回 ACLBLAS_STATUS_INVALID_VALUE，两个 arch 在「uplo、handle 校验先于 n == 0 早退」这一语义上口径一致（n < 0 等其余参数校验口径两 arch 仍存在差异）。
- 对 n > 0 的调用，成功返回只表示 beta 缩放与 alpha * A * x 计算已在 handle stream 上入队，不表示 y 已更新完成；读取或复用 y 前需同步该 stream。
- Atlas A2/A3（Arch22）上，alpha 或 beta 位于 Device 时，主机分别在 handle stream 上执行 D2H 标量读取并同步该 stream。该同步只完成标量读取，不代表后续 y 更新已完成。

#### 调用示例

示例代码如下，仅供参考，具体编译和执行过程请参考[编译与运行样例](https://gitcode.com/cann/ops-blas/blob/master/docs/zh/develop/compile_and_run_example.md)。

```cpp
#include <memory>
#include <type_traits>

#include "acl/acl.h"
#include "cann_ops_blas.h"

#define CHECK_RET(cond, return_expr) \
    do {                             \
        if (!(cond)) {               \
            return_expr;             \
        }                            \
    } while (0)

class AclContext {
public:
    explicit AclContext(int deviceId) : deviceId_(deviceId) {}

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
        CHECK_RET(ret == ACL_SUCCESS, return ret);
        aclInited_ = true;

        ret = aclrtSetDevice(deviceId_);
        CHECK_RET(ret == ACL_SUCCESS, return ret);
        deviceSet_ = true;

        ret = aclrtCreateStream(&stream_);
        CHECK_RET(ret == ACL_SUCCESS, return ret);
        return ACL_SUCCESS;
    }

    aclrtStream Stream() const { return stream_; }

private:
    int deviceId_;
    aclrtStream stream_ = nullptr;
    bool aclInited_ = false;
    bool deviceSet_ = false;
};

struct AclrtMemDeleter {
    void operator()(void* ptr) const
    {
        if (ptr != nullptr) {
            aclrtFree(ptr);
        }
    }
};

struct AclblasHandleDeleter {
    using pointer = aclblasHandle_t;

    void operator()(aclblasHandle_t handle) const
    {
        if (handle != nullptr) {
            aclblasDestroy(handle);
        }
    }
};

int aclblasSsymvTest(AclContext& ctx)
{
    constexpr int n = 3;
    constexpr int lda = 3;
    constexpr int incx = 1;
    constexpr int incy = 1;
    constexpr size_t aSize = lda * n * sizeof(float);
    constexpr size_t xSize = n * sizeof(float);
    constexpr size_t ySize = n * sizeof(float);
    float alpha = 1.0f;
    float beta = 1.0f;

    // A 按列主序存储，此处存储上三角部分。
    float hA[lda * n] = {
        1.0f, 0.0f, 0.0f,
        2.0f, 5.0f, 0.0f,
        3.0f, 6.0f, 9.0f
    };
    float hX[n] = {1.0f, 2.0f, 3.0f};
    float hY[n] = {10.0f, 20.0f, 30.0f};

    void *rawA = nullptr;
    auto aclRet = aclrtMalloc(&rawA, aSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);
    std::unique_ptr<void, AclrtMemDeleter> dA(rawA);

    void *rawX = nullptr;
    aclRet = aclrtMalloc(&rawX, xSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);
    std::unique_ptr<void, AclrtMemDeleter> dX(rawX);

    void *rawY = nullptr;
    aclRet = aclrtMalloc(&rawY, ySize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);
    std::unique_ptr<void, AclrtMemDeleter> dY(rawY);

    aclRet = aclrtMemcpy(dA.get(), aSize, hA, aSize, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);
    aclRet = aclrtMemcpy(dX.get(), xSize, hX, xSize, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);
    aclRet = aclrtMemcpy(dY.get(), ySize, hY, ySize, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);

    aclblasHandle_t rawHandle = nullptr;
    auto blasRet = aclblasCreate(&rawHandle);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, return blasRet);
    std::unique_ptr<std::remove_pointer<aclblasHandle_t>::type, AclblasHandleDeleter> handle(rawHandle);

    blasRet = aclblasSetStream(static_cast<aclblasHandle_t>(handle.get()), ctx.Stream());
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, return blasRet);

    blasRet = aclblasSsymv(
        static_cast<aclblasHandle_t>(handle.get()), ACLBLAS_UPPER, n, &alpha,
        static_cast<float*>(dA.get()), lda, static_cast<float*>(dX.get()), incx, &beta,
        static_cast<float*>(dY.get()), incy);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, return blasRet);

    aclRet = aclrtSynchronizeStream(ctx.Stream());
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);

    aclRet = aclrtMemcpy(hY, ySize, dY.get(), ySize, ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);

    return 0;
}

int main()
{
    AclContext ctx(0);
    auto ret = ctx.Init();
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = aclblasSsymvTest(ctx);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    return 0;
}
```

### aclblasCsymv

#### 产品支持情况

- Ascend 950PR / Ascend 950DT：支持
- Atlas A3 训练系列产品 / Atlas A3 推理系列产品：支持
- Atlas A2 训练系列产品 / Atlas A2 推理系列产品：支持

#### 函数原型

```cpp
aclblasStatus_t aclblasCsymv(
    aclblasHandle_t handle, aclblasFillMode_t uplo, int n, const aclblasComplex* alpha,
    const aclblasComplex* A, int lda, const aclblasComplex* x, int incx,
    const aclblasComplex* beta, aclblasComplex* y, int incy);
```

#### 参数说明

| 参数名 | 输入/输出 | 参数类型 | 说明 |
|--------|----------|---------|------|
| handle | 输入 | aclblasHandle_t | ops-blas 上下文句柄，携带执行 stream，Host 内存 |
| uplo | 输入 | aclblasFillMode_t | `ACLBLAS_UPPER` 使用 A 的上三角，`ACLBLAS_LOWER` 使用下三角，Host 内存 |
| n | 输入 | int | A 的行列数以及 x、y 的逻辑长度，`n>=0`，Host 内存 |
| alpha | 输入 | const aclblasComplex* | 复数乘数，不可为空；Host/Device 内存均可。Host 标量由主机读取，Device 标量由 kernel 在句柄 stream 上读取 |
| A | 输入 | const aclblasComplex* | 列主序复数对称矩阵，数组大小 `lda*n`，Device 内存 |
| lda | 输入 | int | A 的前导维度，`lda>=max(1,n)`，Host 内存 |
| x | 输入 | const aclblasComplex* | 逻辑长度为 n 的复数向量，Device 内存 |
| incx | 输入 | int | x 的元素步长，支持正负值，`incx!=0`，Host 内存 |
| beta | 输入 | const aclblasComplex* | 复数乘数，不可为空；Host/Device 内存均可。Host 标量由主机读取，Device 标量由 kernel 在句柄 stream 上读取；beta 为零时不读取 y 的原值 |
| y | 输入/输出 | aclblasComplex* | 逻辑长度为 n 的复数向量，原地写回，Device 内存 |
| incy | 输入 | int | y 的元素步长，支持正负值，`incy!=0`，Host 内存 |

`aclblasComplex` 包含 FP32 的 `real`、`imag` 两个分量，数据类型为 `COMPLEX64`。

#### 计算与存储

计算 `y = alpha * A * x + beta * y`，A 满足 `A=A^T`。只读取 `uplo` 指定的三角，另一半按转置关系使用，保留虚部符号。列主序元素地址为 `A[row+col*lda]`；`lda` 超出 n 的部分不参与计算。

`n>0` 时，向量存储长度至少为 `1+(n-1)*abs(inc)` 个复数。传入指针始终指向存储基址；`inc<0` 时，逻辑第一个元素位于 `(n-1)*abs(inc)`，之后按 inc 遍历。输出仅改写 y 的逻辑元素，步长空隙保持原值。

#### A2/A3 workspace

接口直接使用原始矩阵和向量，内部根据输入布局和尺寸选择执行路径。分块计算使用 handle 的现有 workspace 保存中间结果；空间不足时使用 Owner 路径。

#### 参数校验与标量语义

- `handle` 必须有效。`n=0` 时，在检查 handle 有效且 n 非负后直接返回成功，不检查或访问 uplo、lda、incx、incy、alpha、beta、A、x、y。
- `n>0` 时校验 uplo、lda、incx、incy，alpha 和 beta 均须有效。
- `alpha=(0,0),beta=(1,0)` 时 y 保持不变；Host 标量在主机侧可直接快速返回，Device 标量由 kernel 判定该 no-op。
- `alpha=(0,0)` 时不读取 A/x，二者可为空；需要写结果时 y 必须有效。
- `beta=(0,0)` 时不读取 y 的输入值；`beta=(1,0)` 时直接使用旧 y，保留含 Inf 分量的语义。

#### 标量读取与返回时机

- alpha 或 beta 位于 Device 内存时，正常数据指针均有效的调用把标量地址传给 kernel，由 kernel 在句柄绑定的 stream 上读取。若 A、x 或 y 为空，主机需要先判断标量值以决定 quick return 或空指针是否合法，此时会在同一 stream 上执行 Device 到 Host 的标量拷贝并同步；拷贝或同步失败返回 `ACLBLAS_STATUS_INTERNAL_ERROR`。
- n > 0 的成功调用只表示参数检查完成且任务已提交到句柄 stream，不表示 y 已完成更新。调用方在读取或复用 y 前必须同步该 stream；n = 0 或主机侧 no-op quick return 不提交 kernel。

#### 返回码

| 场景 | 返回码 |
|---|---|
| `handle==nullptr` | `ACLBLAS_STATUS_HANDLE_IS_NULLPTR` |
| uplo 非法 | `ACLBLAS_STATUS_INVALID_ENUM` |
| n、lda 或步长非法；缺少必要指针；标量地址查询失败 | `ACLBLAS_STATUS_INVALID_VALUE` |
| Device 标量读回或同步失败 | `ACLBLAS_STATUS_INTERNAL_ERROR` |
| 获取计算资源或提交 kernel 失败 | `ACLBLAS_STATUS_EXECUTION_FAILED` |
| 参数合法且完成 quick return 或提交计算 | `ACLBLAS_STATUS_SUCCESS` |

#### 调用示例

编译和执行方法见[编译与运行样例](../../docs/zh/develop/compile_and_run_example.md)。

```cpp
#include <memory>
#include <type_traits>

#include "acl/acl.h"
#include "cann_ops_blas.h"

#define CHECK_RET(cond, return_expr) \
    do {                             \
        if (!(cond)) {               \
            return_expr;             \
        }                            \
    } while (0)

class AclContext {
public:
    explicit AclContext(int deviceId) : deviceId_(deviceId) {}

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
        CHECK_RET(ret == ACL_SUCCESS, return ret);
        aclInited_ = true;

        ret = aclrtSetDevice(deviceId_);
        CHECK_RET(ret == ACL_SUCCESS, return ret);
        deviceSet_ = true;

        ret = aclrtCreateStream(&stream_);
        CHECK_RET(ret == ACL_SUCCESS, return ret);
        return ACL_SUCCESS;
    }

    aclrtStream Stream() const { return stream_; }

private:
    int deviceId_;
    aclrtStream stream_ = nullptr;
    bool aclInited_ = false;
    bool deviceSet_ = false;
};

struct AclrtMemDeleter {
    void operator()(void* ptr) const
    {
        if (ptr != nullptr) {
            aclrtFree(ptr);
        }
    }
};

struct AclblasHandleDeleter {
    using pointer = aclblasHandle_t;

    void operator()(aclblasHandle_t handle) const
    {
        if (handle != nullptr) {
            aclblasDestroy(handle);
        }
    }
};

int aclblasCsymvTest(AclContext& ctx)
{
    constexpr int n = 3;
    constexpr int lda = 3;
    constexpr int incx = 1;
    constexpr int incy = 1;
    constexpr size_t aSize = lda * n * sizeof(aclblasComplex);
    constexpr size_t xSize = n * sizeof(aclblasComplex);
    constexpr size_t ySize = n * sizeof(aclblasComplex);
    aclblasComplex alpha = {1.0f, 0.0f};
    aclblasComplex beta = {1.0f, 0.0f};

    // A 按列主序存储，此处存储上三角部分。
    aclblasComplex hA[lda * n] = {
        {1.0f, 1.0f}, {0.0f, 0.0f}, {0.0f, 0.0f},
        {2.0f, 1.0f}, {5.0f, 1.0f}, {0.0f, 0.0f},
        {3.0f, 1.0f}, {6.0f, 1.0f}, {9.0f, 1.0f}
    };
    aclblasComplex hX[n] = {{1.0f, 0.0f}, {2.0f, 0.0f}, {3.0f, 0.0f}};
    aclblasComplex hY[n] = {{10.0f, 0.0f}, {20.0f, 0.0f}, {30.0f, 0.0f}};

    void *rawA = nullptr;
    auto aclRet = aclrtMalloc(&rawA, aSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);
    std::unique_ptr<void, AclrtMemDeleter> dA(rawA);

    void *rawX = nullptr;
    aclRet = aclrtMalloc(&rawX, xSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);
    std::unique_ptr<void, AclrtMemDeleter> dX(rawX);

    void *rawY = nullptr;
    aclRet = aclrtMalloc(&rawY, ySize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);
    std::unique_ptr<void, AclrtMemDeleter> dY(rawY);

    aclRet = aclrtMemcpy(dA.get(), aSize, hA, aSize, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);
    aclRet = aclrtMemcpy(dX.get(), xSize, hX, xSize, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);
    aclRet = aclrtMemcpy(dY.get(), ySize, hY, ySize, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);

    aclblasHandle_t rawHandle = nullptr;
    auto blasRet = aclblasCreate(&rawHandle);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, return blasRet);
    std::unique_ptr<std::remove_pointer_t<aclblasHandle_t>, AclblasHandleDeleter> handle(rawHandle);

    blasRet = aclblasSetStream(handle.get(), ctx.Stream());
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, return blasRet);

    blasRet = aclblasCsymv(
        handle.get(), ACLBLAS_UPPER, n, &alpha,
        static_cast<aclblasComplex*>(dA.get()), lda, static_cast<aclblasComplex*>(dX.get()), incx, &beta,
        static_cast<aclblasComplex*>(dY.get()), incy);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, return blasRet);

    aclRet = aclrtSynchronizeStream(ctx.Stream());
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);

    aclRet = aclrtMemcpy(hY, ySize, dY.get(), ySize, ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);

    return 0;
}

int main()
{
    AclContext ctx(0);
    auto ret = ctx.Init();
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = aclblasCsymvTest(ctx);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    return 0;
}
```

### aclblasChemv

#### 产品支持情况

- Ascend 950PR：支持
- Atlas A3 训练系列产品 / Atlas A3 推理系列产品：支持
- Atlas A2 训练系列产品 / Atlas A2 推理系列产品：支持
- 其他产品：不支持

#### 函数原型

```cpp
aclblasStatus_t aclblasChemv(aclblasHandle_t handle, aclblasFillMode_t uplo, int n, const aclblasComplex* alpha, const aclblasComplex* A, int lda, const aclblasComplex* x, int incx, const aclblasComplex* beta, aclblasComplex* y, int incy)
```

#### 参数说明

| 参数名 | 输入/输出 | 数据类型 | 说明 |
|--------|----------|---------|------|
| handle | 输入 | aclblasHandle_t | 已创建的 ops-blas 句柄，携带执行 stream；Host 内存 |
| uplo | 输入 | aclblasFillMode_t | `ACLBLAS_UPPER` 使用上三角，`ACLBLAS_LOWER` 使用下三角；Host 内存 |
| n | 输入 | int | Hermitian 矩阵阶数及向量逻辑长度，n >= 0；Host 内存 |
| alpha | 输入 | const aclblasComplex* | complex64 标量，n > 0 时须非空；支持 Host 或 Device 内存 |
| A | 输入 | const aclblasComplex* | 按列主序存储的 lda × n 矩阵，仅指定三角有效；Device 内存 |
| lda | 输入 | int | 矩阵列间跨度，n > 0 时 lda >= max(1, n)；Host 内存 |
| x | 输入 | const aclblasComplex* | 逻辑长度为 n，存储跨度至少为 1+(n-1)×abs(incx)；Device 内存 |
| incx | 输入 | int | x 的元素步长，支持正负值，不为 0 或 INT_MIN；Host 内存 |
| beta | 输入 | const aclblasComplex* | complex64 标量，n > 0 时须非空；支持 Host 或 Device 内存 |
| y | 输入/输出 | aclblasComplex* | 原地保存 y，存储跨度至少为 1+(n-1)×abs(incy)；Device 内存 |
| incy | 输入 | int | y 的元素步长，支持正负值，不为 0 或 INT_MIN；Host 内存 |

#### 约束说明

- 计算 `y = alpha * A * x + beta * y`；A 满足 `A = Aᴴ`，未存储三角按共轭关系推导，对角元素只读取实部。
- handle 必须有效。n 为 0 时直接返回成功，不检查其余参数，也不访问数据。
- n > 0 时先校验 uplo、lda、步长及标量指针，再处理标量快捷路径。
- alpha 为 `(0, 0)` 且 beta 为 `(1, 0)` 时直接返回成功，A、x、y 均可为空，y 保持不变。
- alpha 为 `(0, 0)` 时不读取 A 和 x；其他计算路径要求 A、x、y 的必要指针有效。beta 为 `(0, 0)` 时不读取旧 y，但输出缓冲区仍须有效。
- 负步长以完整存储区首地址为基址，首个逻辑元素偏移为 `(1-n)*inc`；x 与 y 使用独立缓冲区。
- alpha、beta 支持 Host 或 Device 内存：Host 标量直接解引用，Device 标量经句柄 stream 异步 D2H 读取并同步后使用。A、x、y 必须在句柄 stream 完成前保持有效；读取结果前须同步该 stream。
- 空句柄返回 `ACLBLAS_STATUS_HANDLE_IS_NULLPTR`，非法 uplo 返回 `ACLBLAS_STATUS_INVALID_ENUM`，非法数值参数或必要指针返回 `ACLBLAS_STATUS_INVALID_VALUE`，没有可用 AIV 核时返回 `ACLBLAS_STATUS_EXECUTION_FAILED`。

#### 调用示例

构建和运行方式参见[编译与运行示例](../../docs/zh/develop/compile_and_run_example.md)。

```cpp
#include <cstdio>
#include <memory>
#include <type_traits>
#include "acl/acl.h"
#include "cann_ops_blas.h"

#define CHECK_CALL(call) \
    do { \
        const auto status = (call); \
        if (status != 0) { return static_cast<int>(status); } \
    } while (false)

class AclContext {
public:
    ~AclContext()
    {
        if (stream_ != nullptr) { aclrtDestroyStream(stream_); }
        if (deviceSet_) { aclrtResetDevice(0); }
        if (initialized_) { aclFinalize(); }
    }
    int Init()
    {
        CHECK_CALL(aclInit(nullptr));
        initialized_ = true;
        CHECK_CALL(aclrtSetDevice(0));
        deviceSet_ = true;
        CHECK_CALL(aclrtCreateStream(&stream_));
        return 0;
    }
    aclrtStream Stream() const { return stream_; }
private:
    aclrtStream stream_ = nullptr;
    bool initialized_ = false;
    bool deviceSet_ = false;
};

struct DeviceDeleter {
    void operator()(void* pointer) const
    {
        if (pointer != nullptr) { aclrtFree(pointer); }
    }
};
using DevicePtr = std::unique_ptr<void, DeviceDeleter>;

int CopyToDevice(const aclblasComplex* data, size_t count, DevicePtr& device)
{
    const size_t bytes = count * sizeof(aclblasComplex);
    void* raw = nullptr;
    CHECK_CALL(aclrtMalloc(&raw, bytes, ACL_MEM_MALLOC_HUGE_FIRST));
    device.reset(raw);
    CHECK_CALL(aclrtMemcpy(device.get(), bytes, data, bytes, ACL_MEMCPY_HOST_TO_DEVICE));
    return 0;
}

int RunChemv(AclContext& context)
{
    aclblasHandle_t rawHandle = nullptr;
    CHECK_CALL(aclblasCreate(&rawHandle));
    using HandlePtr = std::unique_ptr<std::remove_pointer_t<aclblasHandle_t>, decltype(&aclblasDestroy)>;
    HandlePtr handle(rawHandle, aclblasDestroy);
    CHECK_CALL(aclblasSetStream(handle.get(), context.Stream()));

    // A 按列主序存储，上三角有效；下三角由共轭关系推导。
    const aclblasComplex a[] = {{2, 0}, {0, 0}, {1, 1}, {3, 0}};
    const aclblasComplex x[] = {{1, 0}, {2, 0}};
    aclblasComplex y[] = {{1, 0}, {1, 0}};
    const aclblasComplex alpha{1, 0}, beta{1, 0};
    DevicePtr deviceA, deviceX, deviceY;
    CHECK_CALL(CopyToDevice(a, 4, deviceA));
    CHECK_CALL(CopyToDevice(x, 2, deviceX));
    CHECK_CALL(CopyToDevice(y, 2, deviceY));
    CHECK_CALL(aclblasChemv(handle.get(), ACLBLAS_UPPER, 2, &alpha,
        static_cast<const aclblasComplex*>(deviceA.get()), 2,
        static_cast<const aclblasComplex*>(deviceX.get()), 1, &beta,
        static_cast<aclblasComplex*>(deviceY.get()), 1));
    CHECK_CALL(aclrtSynchronizeStream(context.Stream()));
    CHECK_CALL(aclrtMemcpy(y, sizeof(y), deviceY.get(), sizeof(y), ACL_MEMCPY_DEVICE_TO_HOST));
    for (const auto& value : y) {
        std::printf("(%g, %g)\n", value.real, value.imag);
    }
    return 0;
}

int main()
{
    AclContext context;
    CHECK_CALL(context.Init());
    return RunChemv(context);
}
```

实现设计见[设计文档](../../docs/zh/develop/aclblasChemv_design.md)。
