# Spr算子

## 算子概述

spr (Symmetric Packed Rank-1 Update) 实现对称矩阵 packed 格式的秩-1更新操作。该算子将 `alpha * x * x^T` 加到 packed 对称矩阵的指定三角区域。

数学表达式：

```
A := alpha * x * x^T + A
```

- `x` 为 n 元素 float32 向量，`alpha` 为 float32 标量，`A` 为 n×n 对称实数矩阵。
- **打包存储（Packed Storage）**：A 以一维数组 `ap` 存储，长度 `n*(n+1)/2`，按**列主序**堆叠 `uplo` 指定三角的各列（含对角），**无前导维 lda、无 beta**。仅 `uplo` 指定三角被引用与更新，另一三角不存于 ap、由对称性 A = A^T 隐含。勿与全存储同族算子 `aclblasSsyr`（含 lda，A 为 n×n 二维数组）混淆。
- 0 基索引映射：UPPER 时 A(i,j)（i ≤ j）→ `ap[j*(j+1)/2 + i]`；LOWER 时 A(i,j)（j ≤ i）→ `ap[j*(2n-j+1)/2 + (i-j)]`。
- `n = 0` 或 `alpha = 0` 为合法 no-op（quick return，ap 不变，alpha=0 时 x 内容不被读取）。
- 支持负步长（按 Netlib `sspr` 语义从 x 尾部反向遍历）；n > 0 时，incx 必须非零且不能为 `INT_MIN`。n = 0 时在 incx 校验前快速返回。

包含以下接口：

| 接口名 | 功能简述 |
|--------|---------|
| aclblasSspr | 单精度对称 packed 秩-1更新 |

## 算子执行接口

### aclblasSspr

#### 产品支持情况

- Ascend 950PR / Ascend 950DT：支持（arch35）
- Atlas A3 训练系列产品 / Atlas A3 推理系列产品：支持（arch22）
- Atlas A2 训练系列产品 / Atlas A2 推理系列产品：支持（arch22）

> arch22 实现依赖 CANN 9.1.0；接口声明位于仓 `include/cann_ops_blas.h`，供各产品线共用，无产品私有平行接口。

#### 函数原型

```cpp
aclblasStatus_t aclblasSspr(aclblasHandle_t handle, aclblasFillMode_t uplo, int n, const float *alpha, const float *x, int incx, float *ap)
```

#### 参数说明

| 参数名 | 输入/输出 | 参数类型 | 说明 |
|--------|----------|---------|------|
| handle | 输入 | aclblasHandle_t | ops-blas 库上下文句柄，携带 stream，Host 内存；为 nullptr 时返回 `ACLBLAS_STATUS_HANDLE_IS_NULLPTR` |
| uplo | 输入 | aclblasFillMode_t | ACLBLAS_UPPER(121) 或 ACLBLAS_LOWER(122)，指定引用/更新的三角区域，Host 内存；Arch22 取值非法时返回 `ACLBLAS_STATUS_INVALID_ENUM`，Arch35 返回 `ACLBLAS_STATUS_INVALID_VALUE` |
| n | 输入 | int | 矩阵阶数，n >= 0，Host 内存；n=0 为合法 no-op（quick return），n<0 返回 `ACLBLAS_STATUS_INVALID_VALUE` |
| alpha | 输入 | const float*（FP32） | 实数标量乘数指针；为 nullptr 时返回 `ACLBLAS_STATUS_INVALID_VALUE`；alpha=0 时为合法 no-op（不读取 x、ap 不变）。内存位置按 arch 区分：arch22 仅支持 Host 内存（直接解引用）；arch35 支持 Host/Device 内存（Host 指针直接读取，Device 指针内部 D2H 回读，与 hpr 口径一致） |
| x | 输入 | const float*（FP32） | 输入向量指针，只读，ND 排布，逻辑长度 n，物理长度至少 1 + (n-1) * abs(incx)，Device 内存；n>0 且 alpha!=0 时为 nullptr 返回 `ACLBLAS_STATUS_INVALID_VALUE`（alpha=0 时不校验或引用 x） |
| incx | 输入 | int | x 的元素间步长，Host 内存；n>0 时 incx 不能为 0 或 `INT_MIN`（否则返回 `ACLBLAS_STATUS_INVALID_VALUE`）；支持其他负步长（反向遍历） |
| ap | 输入/输出 | float*（FP32） | packed 对称矩阵指针，一维数组长度 n*(n+1)/2，列主序堆叠 uplo 三角（含对角），输入旧值、原地覆写输出，Device 内存；n>0 且 alpha!=0 时为 nullptr 返回 `ACLBLAS_STATUS_INVALID_VALUE`（alpha=0 时不校验或引用 ap） |

返回值 `aclblasStatus_t`：`ACLBLAS_STATUS_SUCCESS`（含 n=0 / alpha=0 合法 no-op）、`ACLBLAS_STATUS_INVALID_VALUE`（n<0 / n>0 时 incx=0 或 `INT_MIN` / alpha 为 nullptr / alpha!=0 且 n>0 时 x 或 ap 为 nullptr，以及 Arch35 的 uplo 非法）、`ACLBLAS_STATUS_INVALID_ENUM`（Arch22 的 uplo 非法）、`ACLBLAS_STATUS_HANDLE_IS_NULLPTR`（handle 为 nullptr）。校验序：handle → n<0 → n=0 → uplo 枚举与 incx 校验（含 `INT_MIN`）→ alpha 判空与取值 → alpha=0 快速返回（不校验指针）→ alpha!=0 时校验 x/ap 指针。

#### 约束说明

- n >= 0
- n > 0 时，incx != 0 且 incx != `INT_MIN`；n = 0 时在步长校验前快速返回
- alpha 指针不可为 nullptr；alpha=0 时函数在 x/ap 判空前成功快速返回，不校验或引用 x/ap（有效 ap 保持不变，x 含 NaN/Inf 也不影响结果）；alpha!=0 且 n>0 时 x / ap 指针不可为 nullptr
- 负 incx 语义（Netlib `sspr`）：逻辑元素 x(i)（0 基）取自 `x[(n-1-i)*|incx|]`，x 物理长度 ≥ 1+(n-1)×|incx|
- 数据类型仅支持 FLOAT32；x 与 ap 均为 ND 连续排布；n / incx 为运行时入参（不要求 dynamic shape 编译）
- Arch35 使用 Device `alpha` 时，先在 handle stream 上执行标量 D2H 回读并同步该 stream；Host 调用会等待此前 stream 工作及标量回读完成。非零 alpha 的 SSPR kernel 在这次同步之后异步下发，调用成功返回不表示 `ap` 已更新；读回或释放 `x`、`ap` 前仍须同步 handle stream。Host `alpha` 直接读取，不触发这次标量同步。

#### 调用示例

示例代码如下，仅供参考，具体编译和执行过程请参考[编译与运行样例](https://gitcode.com/cann/ops-blas/blob/master/docs/zh/develop/compile_and_run_example.md)。

```cpp
#include <cmath>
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
    void operator()(void *ptr) const
    {
        if (ptr != nullptr) {
            aclrtFree(ptr);
        }
    }
};

struct AclblasHandleDeleter {
    void operator()(void *handle) const
    {
        if (handle != nullptr) {
            aclblasDestroy(static_cast<aclblasHandle_t>(handle));
        }
    }
};

// packed 索引（0 基）：UPPER：ap[j*(j+1)/2+i]；LOWER：ap[j*(2n-j+1)/2+(i-j)]
static inline size_t PackedIndex(aclblasFillMode_t uplo, int n, int i, int j)
{
    if (uplo == ACLBLAS_UPPER) {
        return static_cast<size_t>(j) * (j + 1) / 2 + i;
    }
    return static_cast<size_t>(j) * (2 * n - j + 1) / 2 + (i - j);
}

// 单用例：设备内存准备 -> aclblasSspr -> 同步 -> 结果校验（CPU golden 对拍）
// 用例覆盖：UPPER / LOWER、正步长 / 负步长 / 单位步长
struct SsprCase {
    const char *name;
    aclblasFillMode_t uplo;
    int n;
    int incx;
    float alpha;
};

int RunSsprCase(AclContext &ctx, aclblasHandle_t handle, const SsprCase &c)
{
    const size_t apLen = static_cast<size_t>(c.n) * (c.n + 1) / 2;
    const size_t apBytes = apLen * sizeof(float);
    const size_t xPhysLen = 1 + static_cast<size_t>(c.n - 1) * static_cast<size_t>(std::abs(c.incx));
    const size_t xBytes = xPhysLen * sizeof(float);

    std::vector<float> hAp(apLen);
    std::vector<float> hX(xPhysLen);
    for (size_t k = 0; k < apLen; ++k) {
        hAp[k] = 0.5f + 0.25f * static_cast<float>(k % 11);
    }
    for (size_t k = 0; k < xPhysLen; ++k) {
        hX[k] = 0.1f * static_cast<float>(k % 7) - 0.3f;
    }

    // CPU golden：ap_out = alpha * xL * xL^T + ap_in
    // 正 incx：xL(i) = x[i*incx]；负 incx（Netlib sspr 语义）：xL(i) = x[(n-1-i)*|incx|]
    const int absInc = std::abs(c.incx);
    std::vector<float> xL(c.n);
    for (int i = 0; i < c.n; ++i) {
        xL[i] = (c.incx > 0) ? hX[static_cast<size_t>(i) * absInc]
                             : hX[static_cast<size_t>(c.n - 1 - i) * absInc];
    }
    std::vector<float> golden = hAp;
    for (int j = 0; j < c.n; ++j) {
        const int iBegin = (c.uplo == ACLBLAS_UPPER) ? 0 : j;      // UPPER: i <= j；LOWER: i >= j
        const int iEnd = (c.uplo == ACLBLAS_UPPER) ? j : c.n - 1;
        for (int i = iBegin; i <= iEnd; ++i) {
            golden[PackedIndex(c.uplo, c.n, i, j)] += c.alpha * xL[i] * xL[j];
        }
    }

    // 设备内存准备
    void *rawAp = nullptr;
    auto aclRet = aclrtMalloc(&rawAp, apBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);
    std::unique_ptr<void, AclrtMemDeleter> dAp(rawAp);

    void *rawX = nullptr;
    aclRet = aclrtMalloc(&rawX, xBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);
    std::unique_ptr<void, AclrtMemDeleter> dX(rawX);

    aclRet = aclrtMemcpy(dAp.get(), apBytes, hAp.data(), apBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);
    aclRet = aclrtMemcpy(dX.get(), xBytes, hX.data(), xBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);

    // 调用 aclblasSspr（alpha 为 Host 指针；x/ap 为 Device 指针）
    float alpha = c.alpha;
    auto blasRet = aclblasSspr(handle, c.uplo, c.n, &alpha, static_cast<const float *>(dX.get()), c.incx,
        static_cast<float *>(dAp.get()));
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, return blasRet);

    // 同步 + 结果读回 + 校验
    aclRet = aclrtSynchronizeStream(ctx.Stream());
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);
    std::vector<float> hOut(apLen);
    aclRet = aclrtMemcpy(hOut.data(), apBytes, dAp.get(), apBytes, ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);

    float maxAbsErr = 0.0f;
    for (size_t k = 0; k < apLen; ++k) {
        maxAbsErr = std::fmaxf(maxAbsErr, std::fabs(hOut[k] - golden[k]));
    }
    const bool pass = std::isfinite(maxAbsErr) && maxAbsErr <= 1e-4f;
    std::printf("[sspr-example] %-16s n=%-3d incx=%-3d maxAbsErr=%.3e %s\n", c.name, c.n, c.incx,
        static_cast<double>(maxAbsErr), pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}

int main()
{
    AclContext ctx(0);
    auto ret = ctx.Init();
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    // handle 创建（aclblasCreate）+ stream 绑定（aclblasSetStream），RAII 释放
    aclblasHandle_t rawHandle = nullptr;
    auto blasRet = aclblasCreate(&rawHandle);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, return blasRet);
    std::unique_ptr<void, AclblasHandleDeleter> handle(rawHandle);

    blasRet = aclblasSetStream(static_cast<aclblasHandle_t>(handle.get()), ctx.Stream());
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, return blasRet);

    const std::vector<SsprCase> cases = {
        {"UPPER_incx_1", ACLBLAS_UPPER, 6, 1, 2.5f},   // 上三角，单位步长
        {"LOWER_incx_2", ACLBLAS_LOWER, 6, 2, -1.5f},  // 下三角，正步长 > 1
        {"UPPER_incx_-2", ACLBLAS_UPPER, 6, -2, 1.0f}, // 上三角，负步长（反向遍历）
        {"LOWER_incx_-3", ACLBLAS_LOWER, 8, -3, 0.0f}, // 下三角，负步长 + alpha=0 quick return
    };
    for (const auto &c : cases) {
        ret = RunSsprCase(ctx, static_cast<aclblasHandle_t>(handle.get()), c);
        CHECK_RET(ret == ACL_SUCCESS, return ret);
    }

    std::printf("[sspr-example] all %zu cases passed\n", cases.size());
    return 0;
}
```
