# LtMatmul算子

## 算子概述

LtMatmul 算子实现了 BLAS Lt 通用矩阵乘法，核心运算为 D = alpha * op(A) * op(B) + beta * C。其中 A、B 为输入矩阵，C 为累加矩阵，D 为输出矩阵，alpha 和 beta 为标量。Atlas A2/A3 支持 FP32，op(A)/op(B) 支持 N/T/C，实数共轭转置 C 按 T 执行；Ascend 950PR/950DT 支持 N/T，以及 FP32、FP16、BF16、普通 FP8、INT8 和 MXFP8/MXFP4 路径。

数学表达式：

```
D = alpha * op(A) * op(B) + beta * C
```

包含以下接口：

| 接口名 | 功能简述 |
|--------|---------|
| aclblasLtMatmul | 通用矩阵乘法 |

## 算子执行接口

### aclblasLtMatmul

#### 产品支持情况

- Ascend 950PR / Ascend 950DT：支持
- Atlas A3 系列产品：支持（FP32，arch22）
- Atlas A2 系列产品：支持（FP32，arch22）

> MXFP8/MXFP4 量化路径依赖 CANN asc-devkit >= 9.1（`ASC_DEVKIT_MAJOR >= 9 && ASC_DEVKIT_MINOR >= 1`）。

#### 架构支持域与描述符约定

以下差异按构建架构区分；除"空矩阵"行外，状态码比较针对其他参数合法的非空矩阵调用。
各产品复用 `include/cann_ops_blasLt.h` 中相同的公开接口和描述符结构。

| 项目 | Atlas A2/A3（arch22） | Ascend 950PR/950DT（arch35） |
|---|---|---|
| 输入/输出类型 | A/B/C/D 均为 FP32，`ACLBLAS_COMPUTE_32F` | FP32、下方普通类型表及 MXFP8/MXFP4 组合 |
| 布局与 batch | ROW，单 batch，无 batch stride | ROW，单 batch，无 batch stride |
| 转置 | N/T/C；FP32 实数的 C 按 T 执行 | N/T；C 返回 `ACLBLAS_STATUS_NOT_SUPPORTED` |
| 标量 pointerMode | FP32 HOST；DEVICE 返回 `ACLBLAS_STATUS_INVALID_VALUE` | 原有 FP32/MX 路径支持 HOST/DEVICE；新增普通类型仅支持 HOST |
| 非 FP32 scaleType | `ACLBLAS_STATUS_NOT_SUPPORTED` | INT8 路径使用 INT32；其余路径使用 FP32 |
| 空矩阵（m=0 或 n=0）+ 非法描述符 | 空矩阵 no-op 先于布局/类型/枚举校验短路成功（issue #835 补充声明；见[arch22 算子说明](../blas/lt_matmul/README.md)的校验顺序） | 标量校验（转置/epilogue/scaleType）先于 no-op，非法描述符返回对应错误码 |
| `MatrixLayoutCreate(..., ld=0)` 后读取 LD | 返回原始值 0，执行 ROW 计划时按 `max(1, cols)` 解析 | 返回原始值 0，执行 ROW 计划时按 `max(1, cols)` 解析（issue #1374：arch35 对齐 arch22，创建时保留零值） |

`ld=0` 的布局创建两架构均保留原始值 0（issue #1374：arch35 不再在创建时归一化，与 arch22
语义一致），执行 ROW 计划时按 `max(1, cols)` 解析为紧凑步长。需要按 LD 计算实际 stride 的
调用方应显式传入非零 leading dimension；ROW 布局的非零 LD 必须不小于物理列数。
`aclblasLtMatrixTransform` 校验链要求显式满足主序下界的非零 LD（创建期保留的 ld=0 将返回
`ACLBLAS_STATUS_INVALID_VALUE`），不适用上述零值解析。
Atlas A2/A3 的四路 LD 相互独立，C/D 原地时要求有效布局一致。
详细 workspace 与退化输入语义见[arch22 算子说明](../blas/lt_matmul/README.md)。

#### 函数原型

```cpp
aclblasStatus_t aclblasLtMatmul(aclblasLtHandle_t lightHandle, aclblasLtMatmulDesc_t computeDesc, const void* alpha, const void* A, aclblasLtMatrixLayout_t Adesc, const void* B, aclblasLtMatrixLayout_t Bdesc, const void* beta, const void* C, aclblasLtMatrixLayout_t Cdesc, void* D, aclblasLtMatrixLayout_t Ddesc, const aclblasLtMatmulAlgo_t* algo, void* workspace, size_t workspaceSizeInBytes, aclrtStream stream)
```

#### 参数说明

| 参数名 | 输入/输出 | 参数类型 | 说明 |
|--------|----------|---------|------|
| lightHandle | 输入 | aclblasLtHandle_t | aclBLASLt 库上下文句柄，由 `aclblasLtCreate` 创建，不可为 NULL，否则返回 `ACLBLAS_STATUS_NOT_INITIALIZED`，Host 内存 |
| computeDesc | 输入 | aclblasLtMatmulDesc_t | 矩阵乘法描述符，设置 transA/transB、epilogue、scale 指针等属性，不可为 NULL，Host 内存 |
| alpha | 输入 | const void* | 缩放标量指针，不可为 NULL；INT8 路径为 Host INT32，其他路径为 FP32，pointerMode 支持域见上表 |
| A | 输入 | const void* | 输入矩阵 A，数据类型由 Adesc 指定，m>0 且 n>0 时不可为 NULL，Device 内存 |
| Adesc | 输入 | aclblasLtMatrixLayout_t | 矩阵 A 的 layout 描述符（rows/cols/ld/order/dtype），Host 内存 |
| B | 输入 | const void* | 输入矩阵 B，数据类型由 Bdesc 指定，m>0 且 n>0 时不可为 NULL，Device 内存 |
| Bdesc | 输入 | aclblasLtMatrixLayout_t | 矩阵 B 的 layout 描述符，Host 内存 |
| beta | 输入 | const void* | 类型及存储位置与 alpha 一致，不可为 NULL；beta=0 时 C 可不参与计算 |
| C | 输入 | const void* | 累加矩阵 C，beta=0 时可为 NULL，Device 内存 |
| Cdesc | 输入 | aclblasLtMatrixLayout_t | 矩阵 C 的 layout 描述符，Host 内存 |
| D | 输出 | void* | 输出矩阵 D，维度 m x n，m>0 且 n>0 时不可为 NULL，Device 内存 |
| Ddesc | 输入 | aclblasLtMatrixLayout_t | 矩阵 D 的 layout 描述符，指定输出数据类型，Host 内存 |
| algo | 输入 | const aclblasLtMatmulAlgo_t* | 算法描述符，可为 NULL（使用默认算法），Host 内存 |
| workspace | 输入 | void* | 工作空间内存，可为 NULL，非 NULL 时需 16B 对齐，Device 内存 |
| workspaceSizeInBytes | 输入 | size_t | 工作空间大小（字节），Host 内存 |
| stream | 输入 | aclrtStream | AscendCL 执行流，Host 内存 |

#### 约束说明

- M、N、K 为非负维度；M=0 或 N=0 时直接返回 `ACLBLAS_STATUS_SUCCESS`。
  当 M、N>0 且 K=0 时，Atlas A2/A3（arch22）按 `D=beta*C` 执行且不读取 A/B；
  Ascend 950PR/950DT（arch35）返回 `ACLBLAS_STATUS_INVALID_VALUE`。
- Atlas A2/A3 的 A/B/C/D 均为 FP32；以下 MXFP8/MXFP4 与 BF16 输出约束仅适用于 Ascend 950PR/950DT
- 原有 FP32 路径保持不变。MXFP8 路径仅支持 E4M3FN 输入、BF16 输出；MXFP4 支持 E2M1 输入、FP32/BF16 输出。上述路径的 C 为 FP32/BF16
- transA / transB 支持 `ACLBLAS_OP_N`（不转置）、`ACLBLAS_OP_T`（转置）；Atlas A2/A3 还支持 `ACLBLAS_OP_C`，其 FP32 实数计算与 T 等价
- MXFP8/MXFP4 路径要求 K 为 32 的整数倍，否则返回 `ACLBLAS_STATUS_INVALID_VALUE`
- order 必须显式设为 `ACLBLASLT_ORDER_ROW`（layout 描述符的默认值为 `ACLBLASLT_ORDER_COL`，A/B/C/D 任一未设置为 ROW 均返回 `ACLBLAS_STATUS_NOT_SUPPORTED`，不再静默按行主序解释）；非零 lda / ldb / ldc / ldd 须 >= 矩阵物理列数，零值约定见架构支持表；MXFP4 的 ld 为逻辑元素 leading dim（2 个 FP4 元素打包为 1 字节）
- epilogue 支持 `ACLBLASLT_EPILOGUE_DEFAULT`；Ascend 950PR/950DT 还支持 FP32 A/B/C/D、
  `ACLBLAS_COMPUTE_32F`、Host FP32 alpha/beta 的 `ACLBLASLT_EPILOGUE_BIAS`，计算
  `D[r,c] = alpha * op(A) * op(B)[r,c] + beta * C[r,c] + bias[r]`。bias 指针必须指向
  Device 上的 M 个 FP32 元素，BIAS_DATA_TYPE 为 FP32 或未指定（按 FP32 解析）。此路径始终
  需要 `M*N*sizeof(float)` 字节的 raw 工作区（不含 algo 自身声明的更大需求）；Heuristic/
  AlgoCheck 会报告所需容量。非零 beta 时 C 不可为空；C/D 原地要求有效 leading dimension 相同，
  D 的行 padding 保持不变。K>0 时，即使 alpha=0 也会执行带行偏置的写回；beta=0 时不读取 C。
  此 FP32 Bias 路径在 M、N>0 时要求 K>0；K=0 返回
  `ACLBLAS_STATUS_INVALID_VALUE`。其他 epilogue 或 BIAS 类型组合返回 `ACLBLAS_STATUS_NOT_SUPPORTED`
- MXFP8/MXFP4 路径须通过 computeDesc 设置 scaleA / scaleB（`ACLBLASLT_MATMUL_DESC_A/B_SCALE_POINTER`），E8M0 格式，按 K 方向每 32 元素一组，不可为 NULL
- algo 可为 NULL，使用默认算法
- workspace 非 NULL 时需 16B 对齐；algo 非 NULL 时 workspaceSizeInBytes 须 >= algo->max_workspace_bytes

Ascend 950 普通类型组合（不使用块缩放）：

| A | B | C/D | computeType | alpha/beta |
|---|---|---|---|---|
| FP16 | FP16 | FP16 | ACLBLAS_COMPUTE_32F | Host FP32 |
| BF16 | BF16 | BF16 | ACLBLAS_COMPUTE_32F | Host FP32 |
| E4M3FN / E5M2 | E4M3FN / E5M2（四种组合） | FP16 | ACLBLAS_COMPUTE_32F | Host FP32 |
| INT8 | INT8 | INT32 | ACLBLAS_COMPUTE_32I | Host INT32 |

普通 FP8 通过 FP16 C/D 与 MXFP8 区分，不设置 A/B_SCALE_POINTER；普通类型均要求
这两个指针为空。普通 FP8 支持任意正 K，沿用 N/T、ROW、单 batch 和 DEFAULT
epilogue 约束。C/D 可分开，也可在有效 leading dimension 相同时原地累加；
非零 beta 时 C 不可为空。各矩阵的 padding 保持不变。

普通类型的 M/N/K 和有效 leading dimension 必须能用 int32 表示，输出 tile 总数
不得超过 uint32 范围。INT8 还要求 A/B 地址及 leading dimension 为 4 的倍数、
K <= 131071，以使原始 INT32 点积的最坏情况不溢出。整数系数与输出不经 FP32 转换。
K=0 仍返回 `ACLBLAS_STATUS_INVALID_VALUE`。

普通类型仅提供默认算法：AlgoInit 接受 0 或 AlgoGetIds 返回的唯一 ID，其他 ID 或
修改后的 tiling 配置不能用于该路径。Heuristic/AlgoCheck 校验实际后端可处理的布局，
并报告 `M*N*sizeof(float)` 字节的最坏情况工作区，覆盖非单位 alpha、非零 beta 及 C/D
别名。AlgoInit 不掌握形状，其初始工作区大小为 0，应通过查询获取具体需求。
不传 algo 且 alpha=1、beta=0 时可直接写 D，无需工作区。计算在 stream 上异步执行，
读取 D 或释放矩阵、工作区前须同步该 stream。

#### 调用示例

示例代码如下，仅供参考，具体编译和执行过程请参考[编译与运行样例](../docs/zh/develop/compile_and_run_example.md)。使用 BLASLt 接口时，需在 CMakeLists.txt 中额外链接 `libops_blasLt.so`。

```cpp
#include <cstdio>
#include <memory>
#include <vector>

#include "acl/acl.h"
#include "cann_ops_blasLt.h"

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
struct LtHandleDeleter {
    void operator()(aclblasLtHandle_t h) const { aclblasLtDestroy(h); }
};
struct LtDescDeleter {
    void operator()(aclblasLtMatmulDesc_t d) const { aclblasLtMatmulDescDestroy(d); }
};
struct LtLayoutDeleter {
    void operator()(aclblasLtMatrixLayout_t d) const { aclblasLtMatrixLayoutDestroy(d); }
};

int aclblasLtMatmulTest(AclContext& ctx)
{
    aclrtStream stream = ctx.Stream();

    // 1. 创建 aclBLASLt 句柄与描述符
    aclblasLtHandle_t rawHandle = nullptr;
    auto blasRet = aclblasLtCreate(&rawHandle);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, LOG_PRINT("aclblasLtCreate failed. ERROR: %d\n", blasRet);
              return blasRet);
    std::unique_ptr<std::remove_pointer<aclblasLtHandle_t>::type, LtHandleDeleter> handlePtr(rawHandle);

    aclblasLtMatmulDesc_t rawDesc = nullptr;
    blasRet = aclblasLtMatmulDescCreate(&rawDesc, ACLBLAS_COMPUTE_32F, ACL_FLOAT);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, LOG_PRINT("aclblasLtMatmulDescCreate failed. ERROR: %d\n", blasRet);
              return blasRet);
    std::unique_ptr<std::remove_pointer<aclblasLtMatmulDesc_t>::type, LtDescDeleter> descPtr(rawDesc);

    const uint64_t m = 16, n = 16, k = 16;
    aclblasLtMatrixLayout_t rawAdesc = nullptr;
    aclblasLtMatrixLayout_t rawBdesc = nullptr;
    aclblasLtMatrixLayout_t rawCdesc = nullptr;
    aclblasLtMatrixLayout_t rawDdesc = nullptr;
    int32_t order = ACLBLASLT_ORDER_ROW;

    blasRet = aclblasLtMatrixLayoutCreate(&rawAdesc, ACL_FLOAT, m, k, k);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, LOG_PRINT("MatrixLayoutCreate A failed. ERROR: %d\n", blasRet);
              return blasRet);
    blasRet = aclblasLtMatrixLayoutCreate(&rawBdesc, ACL_FLOAT, k, n, n);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, LOG_PRINT("MatrixLayoutCreate B failed. ERROR: %d\n", blasRet);
              return blasRet);
    blasRet = aclblasLtMatrixLayoutCreate(&rawCdesc, ACL_FLOAT, m, n, n);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, LOG_PRINT("MatrixLayoutCreate C failed. ERROR: %d\n", blasRet);
              return blasRet);
    blasRet = aclblasLtMatrixLayoutCreate(&rawDdesc, ACL_FLOAT, m, n, n);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, LOG_PRINT("MatrixLayoutCreate D failed. ERROR: %d\n", blasRet);
              return blasRet);

    std::unique_ptr<std::remove_pointer<aclblasLtMatrixLayout_t>::type, LtLayoutDeleter> aDescPtr(rawAdesc);
    std::unique_ptr<std::remove_pointer<aclblasLtMatrixLayout_t>::type, LtLayoutDeleter> bDescPtr(rawBdesc);
    std::unique_ptr<std::remove_pointer<aclblasLtMatrixLayout_t>::type, LtLayoutDeleter> cDescPtr(rawCdesc);
    std::unique_ptr<std::remove_pointer<aclblasLtMatrixLayout_t>::type, LtLayoutDeleter> dDescPtr(rawDdesc);

    aclblasLtMatrixLayoutSetAttribute(aDescPtr.get(), ACLBLASLT_MATRIX_LAYOUT_ORDER, &order, sizeof(order));
    aclblasLtMatrixLayoutSetAttribute(bDescPtr.get(), ACLBLASLT_MATRIX_LAYOUT_ORDER, &order, sizeof(order));
    aclblasLtMatrixLayoutSetAttribute(cDescPtr.get(), ACLBLASLT_MATRIX_LAYOUT_ORDER, &order, sizeof(order));
    aclblasLtMatrixLayoutSetAttribute(dDescPtr.get(), ACLBLASLT_MATRIX_LAYOUT_ORDER, &order, sizeof(order));

    // 2. 准备 Host 数据
    float alpha = 1.0f;
    float beta = 0.0f;
    std::vector<float> hA(m * k, 1.0f);
    std::vector<float> hB(k * n, 1.0f);

    // 3. 申请 Device 内存并拷贝数据
    void* rawA = nullptr;
    void* rawB = nullptr;
    void* rawD = nullptr;
    size_t aBytes = hA.size() * sizeof(float);
    size_t bBytes = hB.size() * sizeof(float);
    size_t dBytes = m * n * sizeof(float);

    auto aclRet = aclrtMalloc(&rawA, aBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc for A failed. ERROR: %d\n", aclRet); return aclRet);
    aclRet = aclrtMalloc(&rawB, bBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc for B failed. ERROR: %d\n", aclRet); return aclRet);
    aclRet = aclrtMalloc(&rawD, dBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc for D failed. ERROR: %d\n", aclRet); return aclRet);

    std::unique_ptr<void, AclMemDeleter> aDevicePtr(rawA);
    std::unique_ptr<void, AclMemDeleter> bDevicePtr(rawB);
    std::unique_ptr<void, AclMemDeleter> dDevicePtr(rawD);

    aclRet = aclrtMemcpy(aDevicePtr.get(), aBytes, hA.data(), aBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy for A failed. ERROR: %d\n", aclRet); return aclRet);
    aclRet = aclrtMemcpy(bDevicePtr.get(), bBytes, hB.data(), bBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy for B failed. ERROR: %d\n", aclRet); return aclRet);

    // 4. 调用 aclblasLtMatmul：D = alpha * A * B + beta * C（beta=0，C 可为 nullptr）
    blasRet = aclblasLtMatmul(
        handlePtr.get(), descPtr.get(), &alpha,
        aDevicePtr.get(), aDescPtr.get(), bDevicePtr.get(), bDescPtr.get(),
        &beta, nullptr, cDescPtr.get(),
        dDevicePtr.get(), dDescPtr.get(),
        nullptr, nullptr, 0, stream);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, LOG_PRINT("aclblasLtMatmul failed. ERROR: %d\n", blasRet);
              return blasRet);

    // 5. 同步等待任务执行结束
    aclRet = aclrtSynchronizeStream(stream);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", aclRet); return aclRet);

    // 6. 将结果从 Device 拷贝回 Host 并打印
    std::vector<float> hD(m * n, 0.0f);
    aclRet = aclrtMemcpy(hD.data(), dBytes, dDevicePtr.get(), dBytes, ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", aclRet);
              return aclRet);
    LOG_PRINT("D[0] = %f (expected %f)\n", hD[0], static_cast<float>(k));

    return ACL_SUCCESS;
}

int main()
{
    AclContext ctx(0);
    auto ret = ctx.Init();
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = aclblasLtMatmulTest(ctx);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclblasLtMatmulTest failed. ERROR: %d\n", ret); return ret);
    return 0;
}
```

