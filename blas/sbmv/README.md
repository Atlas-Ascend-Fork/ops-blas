# Sbmv算子

## 算子概述

Sbmv（Symmetric Banded Matrix-Vector Multiplication）算子实现了对称带状矩阵与向量的乘法运算。

数学表达式：

```
y = alpha * A * x + beta * y
```

### 带状矩阵存储格式

`A` 按列主序带状格式存储，物理数组至少包含 `lda * n` 个元素。令 `i`、`j` 为原矩阵的零基行、列下标：

- `uplo = ACLBLAS_UPPER` 时，对 `max(0, j-k) <= i <= j`，`A(i,j)` 存放在 `A[j * lda + (k + i - j)]`。
- `uplo = ACLBLAS_LOWER` 时，对 `j <= i <= min(n-1, j+k)`，`A(i,j)` 存放在 `A[j * lda + (i - j)]`。

`uplo` 指定存储的三角部分，另一半由对称性确定。每列有 `k+1` 个带状存储行；当 `lda > k+1` 时，额外行是列间填充，不属于矩阵数据。

包含以下接口：

| 接口名 | 功能简述 |
|--------|---------|
| aclblasSsbmv | 单精度浮点对称带状矩阵-向量乘法 |
| aclblasCsbmv | 单精度复数对称带状矩阵-向量乘法 |
| aclblasChbmv | 单精度复数 Hermitian 带状矩阵-向量乘法 |

## 算子执行接口

### aclblasSsbmv

#### 产品支持情况

- Ascend 950PR / Ascend 950DT：支持
- Atlas A3 训练系列产品 / Atlas A3 推理系列产品：支持
- Atlas A2 训练系列产品 / Atlas A2 推理系列产品：支持

#### 函数原型

```cpp
aclblasStatus_t aclblasSsbmv(aclblasHandle_t handle, aclblasFillMode_t uplo, int n, int k, const float *alpha, const float *A, int lda, const float *x, int incx, const float *beta, float *y, int incy)
```

#### 参数说明

| 参数名 | 输入/输出 | 参数类型 | 说明 |
|--------|----------|---------|------|
| handle | 输入 | aclblasHandle_t | ops-blas 库上下文句柄，携带 stream，Host 内存 |
| uplo | 输入 | aclblasFillMode_t | ACLBLAS_UPPER(121) 或 ACLBLAS_LOWER(122)，Host 内存；非法值在 Arch22 返回 `ACLBLAS_STATUS_INVALID_ENUM`，在 Arch35 返回 `ACLBLAS_STATUS_INVALID_VALUE` |
| n | 输入 | int | 方阵阶数，Host 内存 |
| k | 输入 | int | 次对角线/超对角线数量，Host 内存 |
| alpha | 输入 | const float*（FP32） | 标量 alpha 的指针，Host 内存；亦支持 Device 内存（issue #1896：Device 标量经 handle stream 读回解析，引入一次同步） |
| A | 输入 | const float*（FP32） | 带状对称矩阵，列主序存储，数组维度 lda×n；行映射见上文，Device 内存 |
| lda | 输入 | int | A 的主维数，相邻列起始位置之间的元素数，Host 内存 |
| x | 输入 | const float*（FP32） | 输入向量，n 个元素，Device 内存 |
| incx | 输入 | int | x 的步长（可正可负），Host 内存 |
| beta | 输入 | const float*（FP32） | 标量 beta 的指针，Host 内存；亦支持 Device 内存（issue #1896：Device 标量经 handle stream 读回解析，引入一次同步） |
| y | 输入/输出 | float*（FP32） | 输入/输出向量，n 个元素，Device 内存 |
| incy | 输入 | int | y 的步长（可正可负），Host 内存 |

#### 约束说明

- n >= 0, k >= 0
- n > 0 时，lda >= k + 1
- alpha、beta 不可为 nullptr；可为 Host 或 Device 内存指针（issue #1896：Host 指针直接解引用，Device 指针经 handle stream 异步读回并同步后使用，两种架构口径一致；n == 0 的 no-op 仍不触碰标量指针）
- handle 非空且 n == 0 时为合法 no-op，直接返回 `ACLBLAS_STATUS_SUCCESS`；不检查 uplo、k、lda、alpha、beta、A、x、y、incx、incy，y 保持不变。
- incx != 0, incy != 0，且不为 INT32_MIN（步长无合法使用场景，返回 `ACLBLAS_STATUS_INVALID_VALUE`，issue #1370：arch35 对齐 arch22 口径）
- (n-1)*|incx|、(n-1)*|incy| 不超过 UINT32_MAX（跨度超出 uint32 承载域返回 `ACLBLAS_STATUS_INVALID_VALUE`，issue #1370：arch35 对齐 arch22 口径）

### aclblasCsbmv

#### 产品支持情况

| 产品 | 实现架构 | 是否支持 |
|------|----------|:---:|
| Ascend 950PR | 已有实现 | 支持 |
| Ascend 950DT | — | 暂未验证 |
| Atlas A3 训练系列产品 / Atlas A3 推理系列产品 | arch22 | 支持 |
| Atlas A2 训练系列产品 / Atlas A2 推理系列产品 | arch22 | 支持 |
| Atlas 200I/500 A2 推理产品 | — | 不支持 |
| 其他 Atlas 产品 | — | 不支持 |

`aclblasCsbmv` 的 arch22 实现位于 `blas/sbmv/arch22/`，当前在 Atlas A2/A3
系列上使用 AIV kernel；Ascend 950PR 沿用仓库已有实现，Ascend 950DT 尚未验证。
接口声明位于 `include/cann_ops_blas.h`，测试入口位于 `test/sbmv/csbmv/`。

#### 函数原型

```cpp
aclblasStatus_t aclblasCsbmv(
    aclblasHandle_t handle, aclblasFillMode_t uplo, int n, int k,
    const aclblasComplex* alpha, const aclblasComplex* A, int lda,
    const aclblasComplex* x, int incx, const aclblasComplex* beta,
    aclblasComplex* y, int incy);
```

#### 语义和约束

- 计算 `y = alpha * A * x + beta * y`。
- `A` 按列主序存储一个三角带；`UPPER` 存储上三角带，`LOWER` 存储下三角带。
- CSBMV 是复数对称运算，镜像元素按 `A[row][col] = A[col][row]` 读取，不执行共轭。
- `n >= 0`、`k >= 0`、`lda >= k + 1`，`incx` 和 `incy` 不能为零或 `INT_MIN`。
- 支持正、负和非连续向量步长；`n == 0` 在参数校验完成后快速返回，不启动 kernel。
- `A`、`x` 是只读输入，可以使用重叠存储；`y` 不能与 `A` 或 `x` 重叠。

#### 测试与构建

```bash
bash build.sh --ops=csbmv --soc=ascend910b3 --run
```

测试覆盖 UPPER/LOWER、复数 alpha/beta、带宽边界、正负步长、非法参数、NaN/Inf、
只读输入别名和输出重叠检查。完整实现说明见
[`blas/sbmv/arch22/README.md`](arch22/README.md)。

#### 调用示例

示例代码如下，仅供参考，具体编译和执行过程请参考[编译与运行样例](https://gitcode.com/cann/ops-blas/blob/master/docs/zh/develop/compile_and_run_example.md)。

```cpp
#include <memory>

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

int aclblasSsbmvTest(AclContext& ctx)
{
    constexpr int n = 4;
    constexpr int k = 1;
    constexpr int lda = k + 1;
    constexpr int incx = 1;
    constexpr int incy = 1;
    constexpr size_t aSize = lda * n * sizeof(float);
    constexpr size_t xSize = n * sizeof(float);
    constexpr size_t ySize = n * sizeof(float);
    float alpha = 1.0f;
    float beta = 1.0f;

    float hA[lda * n] = {
        4.0f, 1.0f,
        5.0f, 2.0f,
        6.0f, 3.0f,
        7.0f, 0.0f
    };
    float hX[n] = {1.0f, 2.0f, 3.0f, 4.0f};
    float hY[n] = {10.0f, 20.0f, 30.0f, 40.0f};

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
    std::unique_ptr<void, AclblasHandleDeleter> handle(rawHandle);

    blasRet = aclblasSetStream(static_cast<aclblasHandle_t>(handle.get()), ctx.Stream());
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, return blasRet);

    blasRet = aclblasSsbmv(
        static_cast<aclblasHandle_t>(handle.get()), ACLBLAS_LOWER, n, k, &alpha,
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

    ret = aclblasSsbmvTest(ctx);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    return 0;
}
```

### aclblasChbmv

#### 产品支持情况

- Ascend 950PR：支持
- Atlas A2 / A3：支持
- 其他产品：不支持

#### 函数原型

```cpp
aclblasStatus_t aclblasChbmv(aclblasHandle_t handle, aclblasFillMode_t uplo, int n, int k, const aclblasComplex* alpha, const aclblasComplex* A, int lda, const aclblasComplex* x, int incx, const aclblasComplex* beta, aclblasComplex* y, int incy)
```

#### 参数说明

| 参数名 | 输入/输出 | 参数类型 | 说明 |
|--------|----------|---------|------|
| handle | 输入 | aclblasHandle_t | ops-blas 库上下文句柄，携带执行 stream，Host 内存 |
| uplo | 输入 | aclblasFillMode_t | 指定厄米特带状矩阵 A 存储上三角带（`ACLBLAS_UPPER`）或下三角带（`ACLBLAS_LOWER`），Host 内存 |
| n | 输入 | int | 厄米特带状矩阵 A 的行数和列数，n >= 0，Host 内存 |
| k | 输入 | int | 矩阵 A 的超对角线（或次对角线）条数（半带宽），k >= 0，Host 内存 |
| alpha | 输入 | const aclblasComplex*（COMPLEX64） | 复数标量乘数，Host 内存 |
| A | 输入 | const aclblasComplex*（COMPLEX64） | 厄米特带状矩阵，列主序带状紧凑存储，物理维度为 lda x n，对角线元素虚部假定为 0（不参与读取），未存储侧按共轭对称推断，Device 内存 |
| lda | 输入 | int | 用于存储带状矩阵 A 的二维数组的主维，lda >= k + 1，Host 内存 |
| x | 输入 | const aclblasComplex*（COMPLEX64） | 输入复数向量，逻辑长度为 n；n>0 时物理跨度至少为 `1 + (n-1)×|incx|` 个元素。负步长按反向逻辑顺序读取，参数指向物理缓冲区起始地址，Device 内存 |
| incx | 输入 | int | x 中连续元素之间的步长，可为正或负但不能为 0；A2/A3 的额外限制见约束说明，Host 内存 |
| beta | 输入 | const aclblasComplex*（COMPLEX64） | 复数标量乘数；当 beta == (0, 0) 时不读取 y 的输入值，Host 内存 |
| y | 输入/输出 | aclblasComplex*（COMPLEX64） | 输入/输出复数向量，逻辑长度为 n；n>0 时物理跨度至少为 `1 + (n-1)×|incy|` 个元素。负步长按反向逻辑顺序读写，参数指向物理缓冲区起始地址，原地写回计算结果，Device 内存 |
| incy | 输入 | int | y 中连续元素之间的步长，可为正或负但不能为 0；A2/A3 的额外限制见约束说明，Host 内存 |

#### 带状存储格式

`A` 按列主序排列；`lda` 是相邻列起始位置间的复数元素数，因此缓冲区需要 `lda * n` 个 `aclblasComplex` 元素。令 `i`、`j` 为从 0 开始的矩阵行、列索引，仅存储下列范围内的矩阵元素：

- `uplo=ACLBLAS_UPPER`：`max(0, j-k) <= i <= j`，`A(i,j)` 位于 `A[j * lda + (k + i - j)]`。
- `uplo=ACLBLAS_LOWER`：`j <= i <= min(n-1, j+k)`，`A(i,j)` 位于 `A[j * lda + (i-j)]`。

例如 `n=4`、`k=1`、`lda=3` 时，以下按存储行列出四列（`·` 表示边界处没有对应矩阵元素，`pad` 表示 `lda` 的额外填充）：

```text
UPPER
band row 0: ·       A(0,1)  A(1,2)  A(2,3)
band row 1: A(0,0)  A(1,1)  A(2,2)  A(3,3)
pad row 2:  pad     pad     pad     pad

LOWER
band row 0: A(0,0)  A(1,1)  A(2,2)  A(3,3)
band row 1: A(1,0)  A(2,1)  A(3,2)  ·
pad row 2:  pad     pad     pad     pad
```

#### 约束说明

- n >= 0（n == 0 时在校验 handle 非空后直接返回 `ACLBLAS_STATUS_SUCCESS`）
- k >= 0
- lda >= k + 1
- incx != 0，incy != 0，且不为 INT32_MIN（步长无合法使用场景，返回 `ACLBLAS_STATUS_INVALID_VALUE`，issue #1370：arch35 对齐 arch22 口径）
- (n-1)*|incx|、(n-1)*|incy| 不超过 INT32_MAX（跨度超出 int32 索引承载域返回 `ACLBLAS_STATUS_INVALID_VALUE`，issue #1370：arch35 对齐 arch22 口径）
- uplo 仅支持 `ACLBLAS_UPPER` 和 `ACLBLAS_LOWER`
- 对角线元素仅实部参与计算，虚部忽略（按 0 处理）；非对角对称位置自动取复共轭 `conj(A[j, i])`


#### Atlas A2/A3 实现说明

A2/A3 路径采用标量、窄带 Gather 缓存和宽带分块向量计算。Host 查询并按设备缓存
Vector 核数与 UB 容量，中等宽带按 8 行对齐均衡分核；宽带（band > 128）使用 32 组
FP32 部分和，band <= 128 使用 8 组部分和（与 `PartialCount()` 一致），有限输入的
中间溢出相消由独立指数与补偿尾数回算处理。启动接口直接返回本次查询和
下发状态，避免读取先前运行时错误。Ascend 950PR 路径保持独立。
