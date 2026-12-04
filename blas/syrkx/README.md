# Syrkx算子

## 算子概述

Syrkx 算子实现了对称秩k更新，核心运算为 `C = alpha * op(A) * op(B)^T + beta * C`，其中 A 与 B 可为不同矩阵。若要求乘积项保持对称，调用方须保证 `op(A) * op(B)^T` 本身对称；例如 `trans=N` 且 `B=A·D` 时，还要求 D 为对称矩阵，此时乘积项为 `A·D·A^T`。不满足该条件的 A/B 仍按公式更新 uplo 指定的三角，另一三角不会自动镜像；A == B 时等价于 syrk。C 为对称矩阵，仅 uplo 指定的三角部分被更新。

数学表达式：

```
C = alpha * op(A) * op(B)^T + beta * C
```

其中：
- `op(A)` 和 `op(B)` 由 `trans` 参数决定：
  - `trans = ACLBLAS_OP_N`：`op(A) = A`，`op(B) = B`，A 和 B 为 (N, K) 矩阵
  - `trans = ACLBLAS_OP_T`：`op(A) = A^T`，`op(B) = B^T`，A 和 B 为 (K, N) 矩阵
- `C` 为 (N, N) 对称矩阵，仅上三角或下三角部分被更新
- `alpha` 和 `beta` 为标量缩放因子
- `uplo` 参数指定填充上三角 (`ACLBLAS_UPPER`) 或下三角 (`ACLBLAS_LOWER`)
- 存储顺序：列主序（Column-Major）

包含以下接口：

| 接口名 | 功能简述 |
|--------|---------|
| aclblasSsyrkx | 单精度浮点对称秩k更新（A/B 独立矩阵） |
| aclblasCsyrkx | 单精度复数对称秩k更新（A/B 独立矩阵） |

## 算子执行接口

### aclblasSsyrkx

#### 产品支持情况

- Ascend 950PR / Ascend 950DT：支持（arch35）
- Atlas A3 训练系列产品 / Atlas A3 推理系列产品：支持（arch22）
- Atlas A2 训练系列产品 / Atlas A2 推理系列产品：支持（arch22，性能基线 Atlas 800T A2 / 910B3）

#### 函数原型

```cpp
aclblasStatus_t aclblasSsyrkx(
    aclblasHandle_t handle,
    aclblasFillMode_t uplo,
    aclblasOperation_t trans,
    int n,
    int k,
    const float* alpha,
    const float* A,
    int lda,
    const float* B,
    int ldb,
    const float* beta,
    float* C,
    int ldc);
```

#### 参数说明

| 参数名 | 输入/输出 | 参数类型 | 说明 |
|--------|----------|---------|------|
| handle | 输入 | aclblasHandle_t | ops-blas 库上下文句柄，携带 stream，Host 内存 |
| uplo | 输入 | aclblasFillMode_t | 指定 C 的填充模式：ACLBLAS_UPPER("U")=上三角，ACLBLAS_LOWER("L")=下三角，Host 内存 |
| trans | 输入 | aclblasOperation_t | 指定 A/B 是否转置：ACLBLAS_OP_N("N")=不转置，ACLBLAS_OP_T("T")=转置，ACLBLAS_OP_C("C")=共轭转置（实数域等价于 OP_T），Host 内存 |
| n | 输入 | int | 矩阵 C 的行列数，且为 op(A) 的行数和 op(B)^T 的列数，Host 内存 |
| k | 输入 | int | op(A) 的列数和 op(B)^T 的行数，Host 内存 |
| alpha | 输入 | const float*（FP32） | 标量缩放因子，不可为 nullptr，Host 或 Device 内存（按指针位置自动探测，alpha 与 beta 须同为 Host 或同为 Device） |
| A | 输入 | const float*（FP32） | 输入矩阵 A，列主序存储，Device 内存 |
| lda | 输入 | int | A 的 leading dimension，Host 内存 |
| B | 输入 | const float*（FP32） | 输入矩阵 B，列主序存储，Device 内存 |
| ldb | 输入 | int | B 的 leading dimension，Host 内存 |
| beta | 输入 | const float*（FP32） | 标量缩放因子，不可为 nullptr，Host 或 Device 内存（按指针位置自动探测，alpha 与 beta 须同为 Host 或同为 Device） |
| C | 输入/输出 | float*（FP32） | 输入/输出矩阵 C，(N, N) 对称矩阵，列主序存储，仅 uplo 指定的三角部分被更新，Device 内存 |
| ldc | 输入 | int | C 的 leading dimension，Host 内存 |

#### 约束说明

- n >= 0
- k >= 0
- uplo 为 ACLBLAS_UPPER 或 ACLBLAS_LOWER
- trans 为 ACLBLAS_OP_N、ACLBLAS_OP_T 或 ACLBLAS_OP_C（实数域 OP_C 等价于 OP_T）
- handle 有效时，uplo 或 trans 为上述合法枚举范围之外的值，返回 ACLBLAS_STATUS_INVALID_ENUM（枚举校验先于 n/k 非负校验：n<0 或 k<0 且枚举非法时同样返回 INVALID_ENUM，与任务书 §2.5 的校验顺序一致）。该口径在 arch22 与 arch35 上已统一，但与同族 arch22 aclblasSsyrk（历史实现返回 ACLBLAS_STATUS_INVALID_VALUE）不同，属有意差异；cuBLAS 对非法 uplo/trans 返回 CUBLAS_STATUS_INVALID_VALUE，同样与此处不同。
- alpha 不可为 nullptr
- beta 不可为 nullptr
- A 在 n > 0 且 k > 0 时不可为 nullptr
- B 在 n > 0 且 k > 0 时不可为 nullptr
- C 在 n > 0 时不可为 nullptr。该校验为有意严于 cuBLAS 的差异：cuBLAS 仅在 beta != 0 时将 C 为 nullptr 视为错误，本实现为保证错误码口径一致，n > 0 时一律要求非空。差异根因是两代实现都必须持有可写的 C 基址：arch35 对 C 存在无条件读取（beta = 0 时非 uplo 段仍按 C_old 恒等回写，见下方边界情况说明），arch22 的 combine 阶段按列写回 uplo 三角；放行 C == nullptr 会触发空指针访问。同族 herkx 实现在 beta = 0 且 C == nullptr 时直接成功返回（cuBLAS 口径），两入口的该维度差异为各自文档化的有意口径（另见 herkx README）
- trans = ACLBLAS_OP_N 时：lda >= max(1, n)，ldb >= max(1, n)
- trans = ACLBLAS_OP_T 或 ACLBLAS_OP_C 时：lda >= max(1, k)，ldb >= max(1, k)
- ldc >= max(1, n)
- 当 n == 0 时，参数校验（含 alpha/beta 非空、前导维等）仍会执行，校验通过后不启动任何计算，直接返回成功
- 当 k == 0 或 alpha == 0 时，跳过矩阵乘，仅执行 C = beta * C 的缩放更新（A/B 不被引用）

边界情况处理：

- n = 0 时为合法 no-op：参数校验（含 alpha/beta 非空、前导维等）仍会执行，校验通过后不启动任何计算，直接返回 ACLBLAS_STATUS_SUCCESS
- beta = 0 时 C 的取值无需有效（cuBLAS 契约 "If beta == 0 then C does not have to be a valid input"）：uplo 指定三角不读取 C 旧值做缩放、直接写为新值（含全零），其结果不依赖 C 旧值，C 旧值中的 NaN/Inf 不进入 uplo 三角的结果；但 C 指针仍须有效（n > 0 时非空校验不变）。arch35 实现上 C 仍被读取——对角跨越 64×64 块的非 uplo 段按 C_old 原值恒等回写（语义上不修改，该段的 NaN/Inf 原位保留、不扩散到 uplo 三角）；arch22 实现按列写回，beta = 0 时不读取被更新三角的 C 旧值，非 uplo 段与 ldc padding 列不做任何访问

workspace 说明（arch35）：

- arch35 实现在启动矩阵乘（alpha ≠ 0 且 k ≠ 0）时需 n * align(n, 8) * 4 字节（再向上 32 字节对齐）库工作区暂存 op(B)·op(A)^T 中间结果（约为 4·n²，n 非 8 的倍数时略大）；alpha = 0 或 k = 0 的纯缩放路径不申请该工作区。任一情况超出 ACLBLAS_MAX_WORKSPACE_SIZE（2 GiB）时返回 ACLBLAS_STATUS_ALLOC_FAILED

workspace 说明（arch22）：

- arch22 实现在 alpha ≠ 0 且 k ≠ 0 时使用 temp 中转：temp 为 n×n 列主序，行跨度 tempLd = align(n, 128)，占用 tempLd * n * 4 字节并向上按 512 字节对齐（n ≤ 8192 时不超过 256 MiB；n = 10007 时约 386 MiB）；alpha = 0 或 k = 0 的纯缩放路径不申请该工作区，超出 ACLBLAS_MAX_WORKSPACE_SIZE（2 GiB）时返回 ACLBLAS_STATUS_ALLOC_FAILED
- arch22 实现方式：AIC 用 AscendC::Matmul 只计算与 uplo 三角相交的 128×128 tile 得到 temp（A、B 分别使用各自的 lda/ldb 与转置标志），AIV 按列分核完成 C = alpha * temp + beta * C；beta = 0 时不读取 C 旧值，非 uplo 三角与 ldc padding 列不被读写

#### 精度验证

采用 `MIXED_TOLERANCE` 混合容差策略（对齐[生态算子开源精度标准](https://gitcode.com/cann/opbase/blob/master/docs/zh/ops_precision_standard/mixed_tolerance_standard.md) §2.1）：

| 数据类型 | rtol | atol | required_matched_ratio | max_abs_error_limit |
|----------|------|------|----------------------|-------------------|
| FLOAT32 | 2^-13 (1.22e-4) | 2^-13 (1.22e-4) | 0.99 | 1e-2 或 32·ULP |

其中，ULP（Unit in the Last Place，末位单位）表示给定浮点数与相邻可表示值之间的间距。
`max_abs_error_limit` 按输出元素逐个计算：第`i`个元素的误差上限为
`max(1e-2, 32 * ULP(abs(golden[i])))`。精度验证需同时满足以下条件：

- 至少 99% 的输出元素满足 `abs(actual[i] - golden[i]) <= atol + rtol * abs(golden[i])`。
- 所有输出元素均满足 `abs(actual[i] - golden[i]) <= max_abs_error_limit[i]`。

#### 调用示例

示例代码如下，仅供参考，具体编译和执行过程请参考[编译与运行样例](../../docs/zh/develop/compile_and_run_example.md)。

```cpp
#include <cstdio>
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

struct BlasHandleDeleter {
    void operator()(aclblasHandle_t h) const { aclblasDestroy(h); }
};

int aclblasSsyrkxTest(AclContext& ctx)
{
    // 参数设置：trans=N, uplo=U, n=3, k=2
    constexpr int n = 3;
    constexpr int k = 2;
    constexpr int lda = n;  // trans=N: lda >= max(1, n)
    constexpr int ldb = n;  // trans=N: ldb >= max(1, n)
    constexpr int ldc = n;  // ldc >= max(1, n)
    float alpha = 1.0f;
    float beta = 0.0f;

    // 列主序存储矩阵 A (3x2)
    // A = | 1.0  3.0 |
    //     | 2.0  4.0 |
    //     | 5.0  6.0 |
    float hA[lda * k] = {1.0f, 2.0f, 5.0f, 3.0f, 4.0f, 6.0f};

    // 列主序存储矩阵 B (3x2)
    // B = | 1.0  4.0 |
    //     | 2.0  5.0 |
    //     | 3.0  6.0 |
    float hB[ldb * k] = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};

    // 列主序存储矩阵 C (3x3)，beta=0 时初值不影响结果
    float hC[ldc * n] = {0.0f};

    constexpr size_t bytesA = lda * k * sizeof(float);
    constexpr size_t bytesB = ldb * k * sizeof(float);
    constexpr size_t bytesC = ldc * n * sizeof(float);
    constexpr size_t bytesScalar = sizeof(float);

    // 申请 Device 内存
    void *rawA = nullptr;
    auto aclRet = aclrtMalloc(&rawA, bytesA, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);
    std::unique_ptr<void, AclrtMemDeleter> dA(rawA);

    void *rawB = nullptr;
    aclRet = aclrtMalloc(&rawB, bytesB, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);
    std::unique_ptr<void, AclrtMemDeleter> dB(rawB);

    void *rawC = nullptr;
    aclRet = aclrtMalloc(&rawC, bytesC, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);
    std::unique_ptr<void, AclrtMemDeleter> dC(rawC);

    void *rawAlpha = nullptr;
    aclRet = aclrtMalloc(&rawAlpha, bytesScalar, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);
    std::unique_ptr<void, AclrtMemDeleter> dAlpha(rawAlpha);

    void *rawBeta = nullptr;
    aclRet = aclrtMalloc(&rawBeta, bytesScalar, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);
    std::unique_ptr<void, AclrtMemDeleter> dBeta(rawBeta);

    // 拷贝数据到 Device
    aclRet = aclrtMemcpy(dA.get(), bytesA, hA, bytesA, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);
    aclRet = aclrtMemcpy(dB.get(), bytesB, hB, bytesB, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);
    aclRet = aclrtMemcpy(dC.get(), bytesC, hC, bytesC, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);
    aclRet = aclrtMemcpy(dAlpha.get(), bytesScalar, &alpha, bytesScalar, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);
    aclRet = aclrtMemcpy(dBeta.get(), bytesScalar, &beta, bytesScalar, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);

    // 创建 ops-blas 句柄
    aclblasHandle_t rawHandle = nullptr;
    auto blasRet = aclblasCreate(&rawHandle);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, return blasRet);
    std::unique_ptr<std::remove_pointer<aclblasHandle_t>::type, BlasHandleDeleter> handlePtr(rawHandle);

    blasRet = aclblasSetStream(static_cast<aclblasHandle_t>(handlePtr.get()), ctx.Stream());
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, return blasRet);

    // 调用 aclblasSsyrkx: C = alpha * A * B^T + beta * C
    blasRet = aclblasSsyrkx(
        static_cast<aclblasHandle_t>(handlePtr.get()),
        ACLBLAS_UPPER,       // uplo: 上三角
        ACLBLAS_OP_N,        // trans: 不转置
        n, k,
        static_cast<const float*>(dAlpha.get()),
        static_cast<const float*>(dA.get()), lda,
        static_cast<const float*>(dB.get()), ldb,
        static_cast<const float*>(dBeta.get()),
        static_cast<float*>(dC.get()), ldc);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, return blasRet);

    // 同步等待任务执行结束
    aclRet = aclrtSynchronizeStream(ctx.Stream());
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);

    // 将结果从 Device 拷贝回 Host 并打印
    aclRet = aclrtMemcpy(hC, bytesC, dC.get(), bytesC, ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);

    // 打印上三角结果（列主序）
    for (int i = 0; i < n; i++) {
        for (int j = i; j < n; j++) {
            printf("C[%d][%d] = %f\n", i, j, hC[j * ldc + i]);
        }
    }

    return 0;
}

int main()
{
    AclContext ctx(0);
    auto ret = ctx.Init();
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = aclblasSsyrkxTest(ctx);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    return 0;
}
```


### aclblasCsyrkx

#### 产品支持情况

- Ascend 950PR：支持。
- Atlas A2/A3 系列产品：不支持。

#### 函数原型

```cpp
aclblasStatus_t aclblasCsyrkx(
    aclblasHandle_t handle, aclblasFillMode_t uplo, aclblasOperation_t trans, int n, int k,
    const aclblasComplex* alpha, const aclblasComplex* A, int lda,
    const aclblasComplex* B, int ldb, const aclblasComplex* beta, aclblasComplex* C, int ldc);
```

#### 参数与约束

矩阵为列主序复数 FP32，`A`、`B`、`C` 位于 Device；`alpha`、`beta` 是 Host 标量指针，计算在 handle 的 stream 上异步提交。`uplo` 为 `ACLBLAS_UPPER` 或 `ACLBLAS_LOWER`，仅更新 C 的相应三角（包含对角线），另一三角及列填充保持原值。

- `trans=ACLBLAS_OP_N` 时计算 `C = alpha * A * B^T + beta * C`；`A` 和 `B` 为 n×k，`lda`、`ldb` 不小于 `max(1,n)`。
- `trans=ACLBLAS_OP_T` 或 `ACLBLAS_OP_C` 时计算 `C = alpha * A^T * B + beta * C`；`A` 和 `B` 为 k×n，`lda`、`ldb` 不小于 `max(1,k)`。该对称运算中 `OP_C` 等价于 `OP_T`，不取共轭。
- `n`、`k` 非负；`ldc >= max(1,n)`；`alpha`、`beta` 及 handle 必须非空。`n=0` 时校验参数后直接返回。
- `n>0` 时 `C` 必须非空；`k=0` 或 `alpha=0` 时不引用 A/B，仅缩放 C，此时 `beta=1` 为 no-op。其他情况 A/B 必须非空。
- `beta=0` 时不读取被更新三角的 C 原值；实际输入和输出内存仍须由调用方保证充足有效。

#### 实现与工作区

极小矩阵和纯缩放采用直接计算，小规模矩阵采用有序向量计算，其余情况先拆分复数输入，再通过四个实数矩阵乘和向量收尾计算。快速路径对输入幅度进行检查；当输入或原始 C 不满足安全范围时，使用按 K 升序的复数运算，避免重排掩盖中间溢出。工作区按 handle 管理，大小通过受限的整数运算检查；超出工作区上限时返回分配失败。输入矩阵不被修改。

#### 返回值

成功时返回 `ACLBLAS_STATUS_SUCCESS`；空 handle、无效参数、工作区分配失败及设备资源错误分别返回对应状态码。
