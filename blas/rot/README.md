# Rot算子

## 算子概述

向量旋转算子，实现对两个等长向量的平面旋转（Givens 旋转），常用于 QR 分解、求解线性方程组和特征值计算等数值算法中。rot 算子族支持实数（FP32）与复数（FP32 complex）两种数据类型的 Givens 旋转。

数学表达式：

```
x[i] = c * x[i] + s * y[i]
y[i] = c * y[i] - s * x[i] (使用原始 x[i])
```

包含以下接口：

| 接口名 | 功能简述 |
|--------|---------|
| aclblasCsrot | 复数（FP32 complex）向量平面旋转 |
| aclblasSrot | 单精度（FP32）实数向量平面旋转 |
| aclblasCrot | 复数（FP32 complex）向量平面旋转，旋转正弦为复数且 y 更新使用其共轭 |

## 算子执行接口

### aclblasCsrot

#### 产品支持情况

- Ascend 950PR / Ascend 950DT：支持
- Atlas A3 训练系列产品 / Atlas A3 推理系列产品：支持
- Atlas A2 训练系列产品 / Atlas A2 推理系列产品：支持

#### 函数原型

```cpp
aclblasStatus_t aclblasCsrot(
    aclblasHandle_t handle, int n, aclblasComplex* x, int incx, aclblasComplex* y,
    int incy, const float* c, const float* s);
```

#### 参数说明

| 参数名 | 输入/输出 | 参数类型 | 说明 |
|--------|----------|---------|------|
| handle | 输入 | aclblasHandle_t | ops-blas 库上下文句柄，携带 stream，Host 内存 |
| n | 输入 | int | 参与旋转的元素个数，Host 内存 |
| x | 输入/输出 | aclblasComplex*（FP32 complex） | 复数向量，in-place 修改，按 incx 步长访问（步长语义见下方 per-arch 差异注），Device 内存 |
| incx | 输入 | int | 向量 x 中连续元素之间的步长，可为正/负/零（零步长的放行/拦截按 arch 而异，见下方注），Host 内存 |
| y | 输入/输出 | aclblasComplex*（FP32 complex） | 复数向量，in-place 修改，按 incy 步长访问（步长语义见下方 per-arch 差异注），Device 内存 |
| incy | 输入 | int | 向量 y 中连续元素之间的步长，可为正/负/零（零步长的放行/拦截按 arch 而异，见下方注），Host 内存 |
| c | 输入 | const float* | 指向 Givens 旋转参数 cos(θ) 的实数标量指针，Host 内存或 Device 内存，不可为 nullptr；算子运行时通过 aclrtPointerGetAttributes 自动判定其内存位置 |
| s | 输入 | const float* | 指向 Givens 旋转参数 sin(θ) 的实数标量指针，Host 内存或 Device 内存，不可为 nullptr；算子运行时通过 aclrtPointerGetAttributes 自动判定其内存位置 |

> **步长说明（issue #827：per-arch 行为差异显式声明）**：incx/incy 的**非零**步长语义（非 1 正步长、负步长尾端起算）两侧 arch 均生效（arch22 侧见 `test/rot/csrot/arch22/csrot_test.cpp` 的 stride 回归用例）；**零步长与 INT_MIN 步长仅在 Ascend 950PR / Ascend 950DT（arch35 实现）放行**——零步长按参考实现语义对同一元素反复旋转；Atlas A2/A3（arch22 既有实现）对零步长与 INT_MIN 步长返回 ACLBLAS_STATUS_INVALID_VALUE。调用方对同一份代码跨 SoC 运行时须按下表分支处理。

**跨 arch 入参返回码对照（aclblasCsrot）：**

| 入参场景 | Ascend 950PR / 950DT（arch35） | Atlas A2 / A3（arch22） |
|----------|-------------------------------|------------------------|
| n < 0 | ACLBLAS_STATUS_SUCCESS（no-op，对齐参考 BLAS `IF (N.LE.0) RETURN`） | ACLBLAS_STATUS_INVALID_VALUE |
| n == 0 | ACLBLAS_STATUS_SUCCESS（no-op，快速返回） | ACLBLAS_STATUS_SUCCESS（no-op，快速返回） |
| incx/incy == 0 | 放行（零步长对同一元素反复旋转） | ACLBLAS_STATUS_INVALID_VALUE |
| incx/incy == INT_MIN | 放行（int32 域守卫范围内执行） | ACLBLAS_STATUS_INVALID_VALUE |
| (n-1)*\|incx\| 或 (n-1)*\|incy\| > INT32_MAX | ACLBLAS_STATUS_INVALID_VALUE | ACLBLAS_STATUS_INVALID_VALUE（issue #1151 同步同族 #866 口径） |
| n > INT32_MAX/2 | 放行（kernel 以 uint32 lane 寻址，2n 不回绕） | ACLBLAS_STATUS_INVALID_VALUE（issue #1151：kernel 元素数为 int32 的 2*n，回绕为负会静默跳过计算） |

两侧测试分别固化各自 arch 的契约：arch22 的负向检查用例（`csrot negative n not rejected` / `csrot zero stride not rejected`）与 arch35 的 `QuickReturnSkipsDataPointerValidation` 用例互为相反预期，**属已声明的 per-arch 差异而非缺陷**；两侧行为的对齐属公共 API 语义决策，需维护者单独评审，不在本仓单侧修改范围内。

#### 约束说明

**Ascend 950PR / Ascend 950DT（arch35）：**

- handle 不能为 nullptr，否则返回 ACLBLAS_STATUS_HANDLE_IS_NULLPTR
- n 为整数；n <= 0 时为 no-op（直接返回 ACLBLAS_STATUS_SUCCESS，不修改 x、y，对齐参考 BLAS 的 `IF (N.LE.0) RETURN` 语义）
- n > 0 时 x、y 不能为 nullptr，否则返回 ACLBLAS_STATUS_INVALID_VALUE
- incx、incy 为整数，可为正、负、零，均不拦截：
  - incx == 1 且 incy == 1 时走连续路径
  - 其余 stride 组合（含正非 1、负、零及其混合）走 stride 路径；零 stride 时按参考实现语义对同一元素反复旋转，负 stride 时从向量尾端起算沿负方向步进
- 当 (n-1) * stride 的乘积超出 int32 表示范围时，返回 ACLBLAS_STATUS_INVALID_VALUE，避免 kernel 侧地址偏移溢出
- c、s 可为 host 内存指针或 device 内存指针，指向 cos/sin 实数标量值，由算子运行时通过 aclrtPointerGetAttributes 自动判定内存位置；c 或 s 为 nullptr 时返回 ACLBLAS_STATUS_INVALID_VALUE
- c、s 指向的标量值可取任意 FP32 值（包括 c == 1 且 s == 0 的单位旋转，不做短路，正常执行旋转公式）
- 实数标量乘以复数的语义为实部、虚部分别乘以该实数（复数 s 属 crot，不在本算子范围）
- 精度标准：FP32 单标杆（MARE ≤ 10·2⁻¹³，MERE ≤ 2⁻¹³），复数按实部/虚部分别判定

**Atlas A2 / Atlas A3 系列产品（arch22）：**

- 支持（arch22 既有实现，行为保持既有语义不变）：n == 0 快速返回 ACLBLAS_STATUS_SUCCESS；n < 0 返回 ACLBLAS_STATUS_INVALID_VALUE；n > 0 时 x、y、c、s 不能为 nullptr，否则返回 ACLBLAS_STATUS_INVALID_VALUE
- 步长语义：非零正/负步长生效（负步长自向量尾端起算，见 stride 回归用例）；incx/incy 为 0 或 INT_MIN 时返回 ACLBLAS_STATUS_INVALID_VALUE（与 arch35 的放行口径不同，属已声明的 per-arch 差异，见上方跨 arch 入参返回码对照表）
- 溢出防护（issue #1151，对齐同族 crot 的 #866 口径）：(n-1)*|incx| 或 (n-1)*|incy| 超出 int32 表示范围时返回 ACLBLAS_STATUS_INVALID_VALUE；n > INT32_MAX/2 时返回 ACLBLAS_STATUS_INVALID_VALUE（kernel 元素数为 int32 的 2*n，回绕为负会导致旋转计算被静默跳过仍返回成功）

#### 调用示例

示例代码如下，仅供参考，具体编译和执行过程请参考[编译与运行样例](../../docs/zh/develop/compile_and_run_example.md)。

```cpp
#include <cstdio>
#include <memory>
#include <vector>
#include <type_traits>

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
    bool deviceSet_ = false;
    bool aclInited_ = false;
};

struct AclMemDeleter {
    void operator()(void* p) const { aclrtFree(p); }
};
struct BlasHandleDeleter {
    void operator()(aclblasHandle_t h) const { aclblasDestroy(h); }
};

int aclblasCsrotTest(AclContext& ctx)
{
    aclrtStream stream = ctx.Stream();

    // 1. 创建 ops-blas 句柄
    aclblasHandle_t rawHandle = nullptr;
    auto blasRet = aclblasCreate(&rawHandle);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, LOG_PRINT("aclblasCreate failed. ERROR: %d\n", blasRet);
              return blasRet);
    std::unique_ptr<std::remove_pointer<aclblasHandle_t>::type, BlasHandleDeleter> handlePtr(rawHandle);

    blasRet = aclblasSetStream(handlePtr.get(), stream);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, LOG_PRINT("aclblasSetStream failed. ERROR: %d\n", blasRet);
              return blasRet);

    // 2. 准备 Host 数据（复数向量）
    int n = 4;
    int incx = 1;
    int incy = 1;
    float c = 0.8f;
    float s = 0.6f;
    std::vector<aclblasComplex> xHostData = {{1.0f, 0.0f}, {2.0f, 1.0f}, {3.0f, 0.0f}, {4.0f, -1.0f}};
    std::vector<aclblasComplex> yHostData = {{5.0f, 0.0f}, {6.0f, -1.0f}, {7.0f, 0.0f}, {8.0f, 1.0f}};
    size_t xBytes = n * sizeof(aclblasComplex);
    size_t yBytes = n * sizeof(aclblasComplex);

    // 3. 申请 Device 内存并拷贝数据
    void* rawXMem = nullptr;
    auto aclRet = aclrtMalloc(&rawXMem, xBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc for x failed. ERROR: %d\n", aclRet); return aclRet);
    std::unique_ptr<aclblasComplex, AclMemDeleter> xDevicePtr(static_cast<aclblasComplex*>(rawXMem));

    void* rawYMem = nullptr;
    aclRet = aclrtMalloc(&rawYMem, yBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc for y failed. ERROR: %d\n", aclRet); return aclRet);
    std::unique_ptr<aclblasComplex, AclMemDeleter> yDevicePtr(static_cast<aclblasComplex*>(rawYMem));

    aclRet = aclrtMemcpy(xDevicePtr.get(), xBytes, xHostData.data(), xBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("copy x to device failed. ERROR: %d\n", aclRet); return aclRet);

    aclRet = aclrtMemcpy(yDevicePtr.get(), yBytes, yHostData.data(), yBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("copy y to device failed. ERROR: %d\n", aclRet); return aclRet);

    // 4. 调用 aclblasCsrot（c、s 为 Host 指针，原地旋转）
    blasRet = aclblasCsrot(handlePtr.get(), n, xDevicePtr.get(), incx, yDevicePtr.get(), incy, &c, &s);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, LOG_PRINT("aclblasCsrot failed. ERROR: %d\n", blasRet);
              return blasRet);

    // 5. 同步等待任务执行结束
    aclRet = aclrtSynchronizeStream(stream);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", aclRet); return aclRet);

    // 6. 将结果从 Device 拷贝回 Host 并打印
    std::vector<aclblasComplex> resultX(n);
    aclRet = aclrtMemcpy(resultX.data(), xBytes, xDevicePtr.get(), xBytes, ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("copy x from device to host failed. ERROR: %d\n", aclRet);
              return aclRet);
    for (int i = 0; i < n; i++) {
        LOG_PRINT("x[%d] is: %f + %fi\n", i, resultX[i].real, resultX[i].imag);
    }

    std::vector<aclblasComplex> resultY(n);
    aclRet = aclrtMemcpy(resultY.data(), yBytes, yDevicePtr.get(), yBytes, ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("copy y from device to host failed. ERROR: %d\n", aclRet);
              return aclRet);
    for (int i = 0; i < n; i++) {
        LOG_PRINT("y[%d] is: %f + %fi\n", i, resultY[i].real, resultY[i].imag);
    }

    return ACL_SUCCESS;
}

int main()
{
    AclContext ctx(0);
    auto ret = ctx.Init();
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = aclblasCsrotTest(ctx);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclblasCsrotTest failed. ERROR: %d\n", ret); return ret);
    return 0;
}
```

### aclblasSrot

#### 产品支持情况

- Ascend 950PR / Ascend 950DT：支持
- Atlas A3 训练系列产品 / Atlas A3 推理系列产品：支持
- Atlas A2 训练系列产品 / Atlas A2 推理系列产品：支持

#### 函数原型

```cpp
aclblasStatus_t aclblasSrot(
    aclblasHandle_t handle, int n, float* x, int incx, float* y, int incy, const float* c, const float* s);
```

#### 参数说明

| 参数名 | 输入/输出 | 参数类型 | 说明 |
|--------|----------|---------|------|
| handle | 输入 | aclblasHandle_t | ops-blas 库上下文句柄，携带 stream，Host 内存 |
| n | 输入 | int | 参与旋转的元素个数，Host 内存 |
| x | 输入/输出 | float*（FP32） | FP32 向量，in-place 修改，按 incx 步长访问，Device 内存 |
| incx | 输入 | int | 向量 x 中连续元素之间的步长，可为正、负、零，Host 内存 |
| y | 输入/输出 | float*（FP32） | FP32 向量，in-place 修改，按 incy 步长访问，Device 内存 |
| incy | 输入 | int | 向量 y 中连续元素之间的步长，可为正、负、零，Host 内存 |
| c | 输入 | const float* | 指向 Givens 旋转参数 cos(θ) 的标量指针，Host 内存或 Device 内存，不可为 nullptr；算子运行时通过 aclrtPointerGetAttributes 自动判定其内存位置 |
| s | 输入 | const float* | 指向 Givens 旋转参数 sin(θ) 的标量指针，Host 内存或 Device 内存，不可为 nullptr；算子运行时通过 aclrtPointerGetAttributes 自动判定其内存位置 |

#### 约束说明

**Ascend 950PR / Ascend 950DT（arch35）：**

- handle 不能为 nullptr，否则返回 ACLBLAS_STATUS_HANDLE_IS_NULLPTR
- n 为整数；n <= 0 时为 no-op（直接返回 ACLBLAS_STATUS_SUCCESS，不修改 x、y，对齐参考 BLAS 的 `IF (N.LE.0) RETURN` 语义）
- n > 0 时 x、y 不能为 nullptr，否则返回 ACLBLAS_STATUS_INVALID_VALUE
- incx、incy 为整数，可为正、负、零，均不拦截：
  - incx == 1 且 incy == 1 时走连续路径
  - 其余 stride 组合（正非 1、负及其混合）走 stride 路径；任一步长为 0 时走独立的零步长串行路径（恒单核），按参考实现语义对同一元素反复旋转；负 stride 时从向量尾端起算沿负方向步进
- 当 (n-1) * stride 的乘积超出 int32 表示范围时，返回 ACLBLAS_STATUS_INVALID_VALUE，避免 kernel 侧地址偏移溢出
- c、s 可为 host 内存指针或 device 内存指针，指向 cos/sin 标量值，由算子运行时通过 aclrtPointerGetAttributes 自动判定内存位置；c 或 s 为 nullptr 时返回 ACLBLAS_STATUS_INVALID_VALUE
- c、s 指向的标量值可取任意 FP32 值（包括 c == 1 且 s == 0 的单位旋转，不做短路，正常执行旋转公式）
- 精度标准：FP32 单标杆（MARE ≤ 10·2⁻¹³，MERE ≤ 2⁻¹³）

**Atlas A2 / Atlas A3 系列产品（arch22）：**

- 空 handle 返回 `ACLBLAS_STATUS_HANDLE_IS_NULLPTR`，优先于其他参数检查。
- n < 0 返回 `ACLBLAS_STATUS_INVALID_VALUE`；n == 0 快速成功返回，不访问数据或启动 kernel。
- n > 0 时 x/y/c/s 不得为空；incx/incy 不得为 INT_MIN；64 位计算的 `(n-1)*abs(inc)` 不得超过 INT32_MAX，非法参数返回 `ACLBLAS_STATUS_INVALID_VALUE`。
- 正负步长均生效，负步长从物理向量尾端起算，间隔元素保持原值。两个输出都使用本次旋转前的 x/y。
- 任一步长为 0 时，与 arch35 一致按 Netlib 顺序逐次更新：该向量反复访问首元素，后一次旋转使用前一次写回的结果；两个步长均为 0 时，对同一对元素连续旋转 n 次。
- c/s 可各自独立为 Host 或 Device 指针。Device 标量直接在 handle stream 上由 kernel 读取，不做 D2H 同步。返回成功表示已提交，读取结果前需要同步 stream。
- 不对标量值做特殊短路，Inf/NaN 按公式自然传播。精度按任务 mixed tolerance：atol=rtol=2^-13、matched ratio >=0.99，最大绝对误差上限为 `max(1e-2, 32 * ULP(golden_at_max_error))`；非有限值单独判定。
- 连续路径（incx == incy == 1）在 n > 4096 时按 4096 元素 tile 多核执行，n <= 4096 时为单核；非零跨步路径（n > 256 时多核）使用精确4字节burst和负步长Gather；任一步长为 0 时走独立串行 kernel，恒单核顺序计算以保持重复更新依赖。尾部不超读写，无GM workspace。
- A2/A3 的负n、INT_MIN返回码与arch35已有行为不同，保持各架构已声明契约。

功能测试位于 `test/rot/srot/arch22/`，通过仓库 GTest 入口运行。`TC_PF_*` 提供性能采集的执行入口，GTest 成功只表示调用成功；社区任务的性能门槛由指定设备上的外部 `msprof op` 验收验证，结果见代码 PR 描述。

#### 调用示例

示例代码如下，仅供参考，具体编译和执行过程请参考[编译与运行样例](../../docs/zh/develop/compile_and_run_example.md)。

```cpp
#include <cstdio>
#include <memory>
#include <vector>
#include <type_traits>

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

int aclblasSrotTest(AclContext& ctx)
{
    aclrtStream stream = ctx.Stream();

    // 1. 创建 ops-blas 句柄
    aclblasHandle_t rawHandle = nullptr;
    auto blasRet = aclblasCreate(&rawHandle);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, LOG_PRINT("aclblasCreate failed. ERROR: %d\n", blasRet);
              return blasRet);
    std::unique_ptr<std::remove_pointer<aclblasHandle_t>::type, BlasHandleDeleter> handlePtr(rawHandle);

    blasRet = aclblasSetStream(handlePtr.get(), stream);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, LOG_PRINT("aclblasSetStream failed. ERROR: %d\n", blasRet);
              return blasRet);

    // 2. 准备 Host 数据
    int n = 4;
    int incx = 1;
    int incy = 1;
    float c = 0.8f;
    float s = 0.6f;
    std::vector<float> xHostData = {1.0f, 2.0f, 3.0f, 4.0f};
    std::vector<float> yHostData = {5.0f, 6.0f, 7.0f, 8.0f};
    size_t xBytes = n * sizeof(float);
    size_t yBytes = n * sizeof(float);

    // 3. 申请 Device 内存并拷贝数据
    void* rawXMem = nullptr;
    auto aclRet = aclrtMalloc(&rawXMem, xBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc for x failed. ERROR: %d\n", aclRet); return aclRet);
    std::unique_ptr<float, AclMemDeleter> xDevicePtr(static_cast<float*>(rawXMem));

    void* rawYMem = nullptr;
    aclRet = aclrtMalloc(&rawYMem, yBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc for y failed. ERROR: %d\n", aclRet); return aclRet);
    std::unique_ptr<float, AclMemDeleter> yDevicePtr(static_cast<float*>(rawYMem));

    aclRet = aclrtMemcpy(xDevicePtr.get(), xBytes, xHostData.data(), xBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy for x failed. ERROR: %d\n", aclRet); return aclRet);

    aclRet = aclrtMemcpy(yDevicePtr.get(), yBytes, yHostData.data(), yBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy for y failed. ERROR: %d\n", aclRet); return aclRet);

    // 4. 调用 aclblasSrot（c、s 为 Host 指针，原地旋转）
    blasRet = aclblasSrot(handlePtr.get(), n, xDevicePtr.get(), incx, yDevicePtr.get(), incy, &c, &s);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, LOG_PRINT("aclblasSrot failed. ERROR: %d\n", blasRet);
              return blasRet);

    // 5. 同步等待任务执行结束
    aclRet = aclrtSynchronizeStream(stream);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", aclRet); return aclRet);

    // 6. 将结果从 Device 拷贝回 Host 并打印
    std::vector<float> resultX(n, 0);
    aclRet = aclrtMemcpy(resultX.data(), xBytes, xDevicePtr.get(), xBytes, ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("copy x from device to host failed. ERROR: %d\n", aclRet);
              return aclRet);
    for (int i = 0; i < n; i++) {
        LOG_PRINT("x[%d] is: %f\n", i, resultX[i]);
    }

    std::vector<float> resultY(n, 0);
    aclRet = aclrtMemcpy(resultY.data(), yBytes, yDevicePtr.get(), yBytes, ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("copy y from device to host failed. ERROR: %d\n", aclRet);
              return aclRet);
    for (int i = 0; i < n; i++) {
        LOG_PRINT("y[%d] is: %f\n", i, resultY[i]);
    }

    return ACL_SUCCESS;
}

int main()
{
    AclContext ctx(0);
    auto ret = ctx.Init();
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = aclblasSrotTest(ctx);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclblasSrotTest failed. ERROR: %d\n", ret); return ret);
    return 0;
}
```

### aclblasCrot

#### 产品支持情况

- Ascend 950PR：支持
- Ascend 950DT：不支持
- Atlas A3 训练系列产品 / Atlas A3 推理系列产品：支持
- Atlas A2 训练系列产品 / Atlas A2 推理系列产品：支持

#### 函数原型

```cpp
aclblasStatus_t aclblasCrot(
    aclblasHandle_t handle, int n, aclblasComplex* x, int incx, aclblasComplex* y, int incy,
    const float* c, const aclblasComplex* s);
```

#### 参数说明

| 参数名 | 输入/输出 | 参数类型 | 说明 |
|--------|----------|---------|------|
| handle | 输入 | aclblasHandle_t | ops-blas 库上下文句柄，携带 stream，Host 内存 |
| n | 输入 | int | 参与旋转的元素个数，Host 内存 |
| x | 输入/输出 | aclblasComplex*（FP32 complex） | 复数向量，in-place 修改为 `c*x + s*y`，按 incx 步长访问，Device 内存 |
| incx | 输入 | int | 向量 x 中连续元素之间的步长，可为正/负/零，Host 内存 |
| y | 输入/输出 | aclblasComplex*（FP32 complex） | 复数向量，in-place 修改为 `c*y - conj(s)*x`，按 incy 步长访问，Device 内存 |
| incy | 输入 | int | 向量 y 中连续元素之间的步长，可为正/负/零，Host 内存 |
| c | 输入 | const float* | 指向旋转余弦 cos(θ) 的实数标量指针，Host 内存或 Device 内存，不可为 nullptr；算子运行时通过 aclrtPointerGetAttributes 自动判定其内存位置 |
| s | 输入 | const aclblasComplex* | 指向旋转正弦 sin(θ) 的复数标量指针（实部/虚部各 FP32），Host 内存或 Device 内存，不可为 nullptr；算子运行时通过 aclrtPointerGetAttributes 自动判定其内存位置，与 c 的位置相互独立（可混合） |

#### 约束说明

**Ascend 950PR（arch35）：**

- handle 不能为 nullptr，否则返回 ACLBLAS_STATUS_HANDLE_IS_NULLPTR
- n 为整数；n <= 0 时为 no-op（直接返回 ACLBLAS_STATUS_SUCCESS，不修改 x、y；该约定来自任务书 §2.4 的 n ≤ 0 说明）
- n > 0 时 x、y、c、s 任一为 nullptr，返回 ACLBLAS_STATUS_INVALID_VALUE
- incx、incy 为整数，可为正、负、零，均不拦截：
  - incx == 1 且 incy == 1 时走连续路径（SIMD）
  - 其余 stride 组合（含正非 1、负、零及其混合）走 stride 路径（SIMT）；负 stride 时从向量尾端起算沿负方向步进
  - 零 stride 时按任务书 §2.1.4 的约定对同一元素反复旋转（每次迭代重读同一地址，N 次串行累加；参考 BLAS 的 csrot 明确要求 INCX 非零，故此约定只能来自任务书）
- 当 (n-1) * |stride| 的乘积超出 int32 表示范围时，返回 ACLBLAS_STATUS_INVALID_VALUE，避免 kernel 侧地址偏移溢出
- c、s 可为 host 内存指针或 device 内存指针，由算子运行时通过 aclrtPointerGetAttributes 自动判定内存位置
- c、s 指向的标量值可取任意 FP32 值（包括 c == 1 且 s == 0 的单位旋转，不做短路，正常执行旋转公式）
- **语义与 aclblasCsrot 的差异**：`aclblasCrot` 的旋转正弦 s 为复数，且 y 的更新使用 s 的共轭：
  ```
  x'[k] = c*x[k] + s*y[j]
  y'[j] = c*y[j] - conj(s)*x[k]        （使用旋转前的 x[k]）
  ```
  而 `aclblasCsrot` 的 s 为实数，y 的更新为 `c*y - s*x`。
- 原地语义：x、y 均原地更新；y' 必须使用旋转前的 x 值，实现侧先将原值读入寄存器/UB 再写回
- **别名输入**：`x == y`（同一基址）且 `incx == incy` 时按元素独立处理，结果确定；`x == y` 且
  `incx != incy` 时 host 侧检测到基址相同，强制走单线程串行路径（`serialOnly`），按逻辑下标顺序
  链式求值，与 golden 一致。仅部分重叠（基址不同但区间相交）的缓冲区不做检测，不在契约内
- **参考出处**：复数 s 与 `conj(s)` 更新是任务书 §2.1.1 规定的扩展语义；§2.1.5 明确参考 BLAS 无
  crot 例程，任务书引用的是 LAPACK 辅助例程存档（`reference/cublas_docs/netlib/crot.f`）。
  不应按 `aclblasCsrot`（实 s、无共轭）类推
- 精度标准：COMPLEX64（实部/虚部分别按 FP32 判定，`atol = rtol = 2^-13`，`required_matched_ratio = 0.99`）
- 性能标准（Ascend 950PR，kernel 平均单次耗时）：n=1048576 ≤ 21.96us，n=2097152 ≤ 43.70us，n=4194304 ≤ 119.52us

**Atlas A2 / Atlas A3 系列产品（arch22）：**

- 按以下顺序校验：handle 为空返回 `ACLBLAS_STATUS_HANDLE_IS_NULLPTR`；n < 0 返回
  `ACLBLAS_STATUS_INVALID_VALUE`；n == 0 返回成功，不访问其他指针或检查步长。
- n > 0 时 x、y、c、s 均须非空；incx/incy 为 0 或 INT32_MIN 时返回
  `ACLBLAS_STATUS_INVALID_VALUE`。Host 用 int64 计算 `(n-1)*abs(inc)`，
  超出 INT32_MAX 同样返回该错误码。这些限制与 arch35 的负 n、零步长语义有区别。
- 支持非零正负步长，负步长从对应物理跨度尾部起算。x/y 分别原地更新，
  两个结果均使用旋转前的输入；步长间隙保持原值。调用方提供互不重叠的 x/y 存储区域。
- c/s 的位置分别通过 `aclrtPointerGetAttributes` 判断，支持 Host、Device 及两种混合组合。
  Host 标量按值下发，Device 标量由 kernel 在 handle 绑定的 stream 上读取。
  API 不分配 workspace、不进行 stream 同步；读取输出和释放 Device 参数前由调用方同步。
- 连续路径以 2048 个复数为 tile，双缓冲搬运，使用向量指令计算；核间按完整 tile 分配。
  每个 tile 以 16×8 FLOAT32 块转置整理实部/虚部，掩码计算后逆转置，UB 共 160 KiB；
  保留独立乘法和加减的 FLOAT32 舍入顺序。
  跨步路径按逻辑索引读取原值并逐元素写回；非对齐基址及跨步场景使用单核避免 DMA 写入粒度重叠。
- 实部、虚部分别使用 FLOAT32 混合容差：atol = rtol = 2^-13、匹配比例至少 0.99，
  且逐元素误差不超过 max(1e-2, 32×ULP)。非有限值单独统计：NaN/NaN、同号 Inf/Inf、
  NaN/Inf 等效；有限/非有限或异号 Inf 不等效。
- 性能验收在 910B3 上使用 msprof op 的 Task Duration(us)，5 次预热后取至少 10 次有效采样均值，
  每条不超过对应 GPU 标杆的 1.25 倍。实现和测试步骤见
  [A2/A3 自验证说明](../../test/rot/crot/arch22/README.md)。910B3 自验证结果为 200/200 条性能用例通过。

#### 调用示例

```cpp
#include "acl/acl.h"
#include "cann_ops_blas.h"

// handle 创建与 stream 绑定
aclblasHandle_t handle = nullptr;
aclrtStream stream = nullptr;
aclrtCreateStream(&stream);
aclblasCreate(&handle);
aclblasSetStream(handle, stream);

// x、y 为 Device 内存中的 complex64 向量，各 n 个元素（按 incx/incy 步长访问）
const float c = 0.6f;                        // 旋转余弦（实数）
aclblasComplex s{0.8f, 0.1f};                // 旋转正弦（复数）

aclblasStatus_t ret = aclblasCrot(handle, n, x, incx, y, incy, &c, &s);
// 读回结果前需同步 stream
aclrtSynchronizeStream(stream);
```

- `c`、`s` 也可以放在 Device 内存：直接把对应的 device 指针传入即可，算子会自动识别（两者位置可不同）。
- 完整可编译工程示例见 [编译与运行样例](../../docs/zh/develop/compile_and_run_example.md)。
