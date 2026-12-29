# Trttp

[简体中文](README.md)

## Overview

Trttp (Triangular matrix, Regular storage To Triangular matrix, Packed format) operators compress a regular two-dimensional triangular matrix into packed format. They are LAPACK format conversion operators.

Mathematical expression:

```text
A(lda x n) -> AP(n*(n+1)/2, packed format)
```

The following interfaces are provided:

| Interface | Description |
|--------|---------|
| aclblasStrttp | Packs a single-precision real regular triangular matrix into packed format |
| aclblasCtrttp | Packs a single-precision complex (complex64) regular triangular matrix into packed format |

## Interfaces

### aclblasStrttp

#### Supported products

- Ascend 950PR / Ascend 950DT: supported
- Atlas A3 training products / Atlas A3 inference products: supported
- Atlas A2 training products / Atlas A2 inference products: supported

#### Function prototype

```cpp
aclblasStatus_t aclblasStrttp(aclblasHandle_t handle, aclblasFillMode_t uplo, int n, const float *A, int lda, float *AP)
```

#### Parameters

| Parameter | Direction | Type | Description |
|--------|----------|---------|------|
| handle | Input | aclblasHandle_t | ops-blas library context handle carrying the stream; host memory |
| uplo | Input | aclblasFillMode_t | Triangle storage mode: ACLBLAS_UPPER(121) or ACLBLAS_LOWER(122); host memory |
| n | Input | int | Order of the square matrix; host memory |
| A | Input | const float* (FP32) | Regular triangular matrix of dimensions lda × n; device memory |
| lda | Input | int | Leading dimension of A, lda >= max(1, n); host memory |
| AP | Output | float* (FP32) | Output in packed format, length n*(n+1)/2; device memory |

#### Constraints

- n >= 0
- For n > 0, lda >= max(1, n); for n == 0 the call returns success without accessing A/AP and without validating lda
- uplo must be ACLBLAS_UPPER or ACLBLAS_LOWER; uplo is validated even when n == 0

#### Example

The following example is for reference only. For compilation and execution details, see the [build and run example](../../docs/zh/develop/compile_and_run_example.md).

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

struct AclblasHandleDeleter {
    using pointer = aclblasHandle_t;

    void operator()(aclblasHandle_t handle) const
    {
        if (handle != nullptr) {
            aclblasDestroy(handle);
        }
    }
};

int aclblasStrttpTest(AclContext& ctx)
{
    constexpr int n = 3;
    constexpr int lda = 3;
    constexpr size_t aSize = lda * n * sizeof(float);
    constexpr size_t apSize = n * (n + 1) / 2 * sizeof(float);

    // A stores the upper triangle in column-major order: [[1,2,3],[0,5,6],[0,0,9]]
    float hA[lda * n] = {
        1.0f, 0.0f, 0.0f,
        2.0f, 5.0f, 0.0f,
        3.0f, 6.0f, 9.0f
    };
    float hAP[n * (n + 1) / 2] = {0.0f};

    void *rawA = nullptr;
    auto aclRet = aclrtMalloc(&rawA, aSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);
    std::unique_ptr<void, AclrtMemDeleter> dA(rawA);

    void *rawAP = nullptr;
    aclRet = aclrtMalloc(&rawAP, apSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);
    std::unique_ptr<void, AclrtMemDeleter> dAP(rawAP);

    aclRet = aclrtMemcpy(dA.get(), aSize, hA, aSize, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);

    aclblasHandle_t rawHandle = nullptr;
    auto blasRet = aclblasCreate(&rawHandle);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, return blasRet);
    std::unique_ptr<std::remove_pointer<aclblasHandle_t>::type, AclblasHandleDeleter> handle(rawHandle);

    blasRet = aclblasSetStream(static_cast<aclblasHandle_t>(handle.get()), ctx.Stream());
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, return blasRet);

    blasRet = aclblasStrttp(
        static_cast<aclblasHandle_t>(handle.get()), ACLBLAS_UPPER, n,
        static_cast<const float*>(dA.get()), lda, static_cast<float*>(dAP.get()));
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, return blasRet);

    aclRet = aclrtSynchronizeStream(ctx.Stream());
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);

    aclRet = aclrtMemcpy(hAP, apSize, dAP.get(), apSize, ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);

    // Expected result (upper triangle packed by column): 1 2 5 3 6 9
    for (int i = 0; i < n * (n + 1) / 2; i++) {
        printf("AP[%d] = %f\n", i, hAP[i]);
    }

    return 0;
}

int main()
{
    AclContext ctx(0);
    auto ret = ctx.Init();
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = aclblasStrttpTest(ctx);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    return 0;
}
```

### aclblasCtrttp

#### Supported products

- Ascend 950PR / Ascend 950DT (arch35): supported
- Atlas A3 training products / Atlas A3 inference products (arch22): supported
- Atlas A2 training products / Atlas A2 inference products (arch22): supported

#### Function prototype

```cpp
aclblasStatus_t aclblasCtrttp(aclblasHandle_t handle, aclblasFillMode_t uplo, const int n, const aclblasComplex *A, const int lda, aclblasComplex *AP)
```

#### Parameters

| Parameter | Direction | Type | Description |
|--------|----------|---------|------|
| handle | Input | aclblasHandle_t | ops-blas library context handle carrying the stream; host memory |
| uplo | Input | aclblasFillMode_t | Triangle storage mode: ACLBLAS_UPPER(121) or ACLBLAS_LOWER(122); host memory |
| n | Input | int | Order of the square matrix; host memory |
| A | Input | const aclblasComplex* (COMPLEX64) | Regular triangular matrix of dimensions lda × n, column-major; device memory; only the triangle selected by uplo is referenced |
| lda | Input | int | Leading dimension of A, lda >= max(1, n); host memory |
| AP | Output | aclblasComplex* (COMPLEX64) | Output in packed format, length n*(n+1)/2; device memory; must not alias A |

#### Constraints

- `n >= 0`; `n < 0` returns `ACLBLAS_STATUS_INVALID_VALUE`
- Only the triangle of A selected by uplo is read; the other triangle and the lda padding rows are neither read nor written. AP writes all n(n+1)/2 elements and must not write past the end
- A and AP must not overlap. This operator only moves data; the real and imaginary parts of the output are bitwise identical to the input (including Inf/NaN payloads)
- Packed offsets: for UPPER, `AP[j*(j+1)/2 + i] = A(i,j)` (i <= j); for LOWER, `AP[j*n - j*(j-1)/2 + (i-j)] = A(i,j)` (j <= i)
- Parameter validation semantics and error codes are identical on arch22 (Atlas A2/A3) and arch35 (Ascend 950PR/950DT). The order is handle → n → uplo → lda → n == 0 quick return → A → AP:
  - A null handle returns `ACLBLAS_STATUS_HANDLE_IS_NULLPTR`
  - `n < 0` returns `ACLBLAS_STATUS_INVALID_VALUE`
  - `uplo` must be `ACLBLAS_UPPER` or `ACLBLAS_LOWER`; an invalid enum returns `ACLBLAS_STATUS_INVALID_VALUE` on every architecture (matching cuBLAS `cublasCtrttp`)
  - `lda` must always satisfy `lda >= max(1, n)`: it is validated even when `n = 0` (`n = 0, lda = 0` returns `ACLBLAS_STATUS_INVALID_VALUE`; `lda < 0` is also invalid)
  - `n = 0` with `lda >= 1` is a valid no-op: the A/AP pointer validation is skipped (A/AP may be `nullptr`), neither is accessed, no kernel is launched, and `ACLBLAS_STATUS_SUCCESS` is returned
  - For `n > 0`, a `nullptr` A or AP returns `ACLBLAS_STATUS_INVALID_VALUE`

#### Example

The following example is for reference only. For compilation and execution details, see the [build and run example](../../docs/zh/develop/compile_and_run_example.md).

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

struct AclblasHandleDeleter {
    using pointer = aclblasHandle_t;

    void operator()(aclblasHandle_t handle) const
    {
        if (handle != nullptr) {
            aclblasDestroy(handle);
        }
    }
};

int aclblasCtrttpTest(AclContext& ctx)
{
    constexpr int n = 3;
    constexpr int lda = 3;
    constexpr size_t aSize = static_cast<size_t>(lda) * n * sizeof(aclblasComplex);
    constexpr size_t apSize = static_cast<size_t>(n) * (n + 1) / 2 * sizeof(aclblasComplex);

    // A is stored column-major: column 0 (1+1i, 0, 0), column 1 (2+2i, 5+5i, 0), column 2 (3+3i, 6+6i, 9+9i)
    aclblasComplex hA[lda * n] = {
        {1.0f, 1.0f}, {0.0f, 0.0f}, {0.0f, 0.0f},
        {2.0f, 2.0f}, {5.0f, 5.0f}, {0.0f, 0.0f},
        {3.0f, 3.0f}, {6.0f, 6.0f}, {9.0f, 9.0f}
    };
    aclblasComplex hAP[n * (n + 1) / 2] = {};

    void *rawA = nullptr;
    auto aclRet = aclrtMalloc(&rawA, aSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);
    std::unique_ptr<void, AclrtMemDeleter> dA(rawA);

    void *rawAP = nullptr;
    aclRet = aclrtMalloc(&rawAP, apSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);
    std::unique_ptr<void, AclrtMemDeleter> dAP(rawAP);

    aclRet = aclrtMemcpy(dA.get(), aSize, hA, aSize, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);

    aclblasHandle_t rawHandle = nullptr;
    auto blasRet = aclblasCreate(&rawHandle);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, return blasRet);
    std::unique_ptr<void, AclblasHandleDeleter> handle(rawHandle);

    blasRet = aclblasSetStream(static_cast<aclblasHandle_t>(handle.get()), ctx.Stream());
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, return blasRet);

    blasRet = aclblasCtrttp(
        static_cast<aclblasHandle_t>(handle.get()), ACLBLAS_UPPER, n,
        static_cast<const aclblasComplex*>(dA.get()), lda, static_cast<aclblasComplex*>(dAP.get()));
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, return blasRet);

    aclRet = aclrtSynchronizeStream(ctx.Stream());
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);

    aclRet = aclrtMemcpy(hAP, apSize, dAP.get(), apSize, ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);

    // Expected result (upper triangle packed by column): (1+1i) (2+2i) (5+5i) (3+3i) (6+6i) (9+9i)
    for (int i = 0; i < n * (n + 1) / 2; i++) {
        printf("AP[%d] = %f + %fi\n", i, hAP[i].real, hAP[i].imag);
    }

    return 0;
}

int main()
{
    AclContext ctx(0);
    auto ret = ctx.Init();
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = aclblasCtrttpTest(ctx);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    return 0;
}
```
