# GEMM Operators

[简体中文](README.md)

## Operator Overview

aclblasSgemm, aclblasCgemm, aclblasCgemmEx, and aclblasHgemm perform general matrix multiplication. aclblasSgemm supports single precision (FP32). aclblasCgemm supports single-precision complex numbers (COMPLEX64), with two FP32 components per value. aclblasCgemmEx allows A, B, and C to use independently selected FP32, COMPLEX64, FP16, or COMPLEX32 element types. aclblasHgemm supports half precision (FLOAT16) with FLOAT32 accumulation. All four interfaces use the standard BLAS column-major storage layout.

The operation computes

```
C = alpha * op(A) * op(B) + beta * C
```

The transpose flags determine the operands and their dimensions.

- op(A) is A for transA = ACLBLAS_OP_N, A^T for transA = ACLBLAS_OP_T, or A^H for transA = ACLBLAS_OP_C. For real FP32 values, A^H is equivalent to A^T.
- op(B) is B for transB = ACLBLAS_OP_N, B^T for transB = ACLBLAS_OP_T, or B^H for transB = ACLBLAS_OP_C. For real FP32 values, B^H is equivalent to B^T.
- The effective dimensions are M×K for op(A), K×N for op(B), and M×N for C.

The following interfaces are available.

| Interface | Description |
|--------|---------|
| aclblasHgemmStridedBatched | Half-precision strided batched matrix multiplication with FP32 accumulation |
| aclblasSgemm | Single-precision (FP32) general matrix multiplication with transpose options and alpha/beta scaling |
| aclblasCgemm | Single-precision complex (COMPLEX64) general matrix multiplication with transpose options and alpha/beta scaling |
| aclblasCgemm3mStridedBatched | Strided batched COMPLEX64 GEMM using three real matrix multiplications |
| aclblasCgemmEx | Extended complex general matrix multiplication with independent element types for A, B, and C (Ascend 950) |
| aclblasCgemm3m | Single-precision complex general matrix multiplication using three real matrix multiplications (Atlas A2 / A3, Ascend 950PR supported) |
| aclblasHgemm | Half-precision (FLOAT16) general matrix multiplication with transpose options, alpha/beta scaling, and FLOAT32 accumulation |

For the Atlas A2/A3 test cases and instructions for running `aclblasSgemm`, `aclblasCgemm`, and `aclblasHgemm`, see the [self-test guide](../../test/gemm/arch22/README_en.md).

## Operator APIs

### aclblasHgemmStridedBatched

#### Supported Products

| Product | Support |
| --- | --- |
| Ascend 950PR | Supported |

#### Function Prototype

```cpp
aclblasStatus_t aclblasHgemmStridedBatched(aclblasHandle_t handle, aclblasOperation_t transa, aclblasOperation_t transb, int m, int n, int k, const aclblasHalf* alpha, const aclblasHalf* A, int lda, int64_t strideA, const aclblasHalf* B, int ldb, int64_t strideB, const aclblasHalf* beta, aclblasHalf* C, int ldc, int64_t strideC, int batchCount)
```

The public header `include/cann_ops_blas.h` defines `aclblasHalf` as a 16-bit unsigned storage type for IEEE 754 binary16 bit patterns. For example, the binary16 encoding of 1.0 is `0x3c00`. Passing the integer bit pattern for 1 would give a different value. The alpha and beta pointers refer to half-precision scalars in host memory. The A, B, and C pointers refer to half-precision buffers in device memory.

For each batch index b, the function computes `C_b=alpha*op(A_b)*op(B_b)+beta*C_b`. Matrices use column-major storage, with each element at `base+b*stride+row+column*ld`. Each stride is a nonnegative int64_t measured in elements. N, T, and C are supported. For real values, C is equivalent to T. The physical row count of A is m for N and k for T/C. For B, it is k for N and n for T/C. Each input leading dimension must be at least max(1, physical row count), and ldc must be at least max(1, m). A and B may share read-only storage across batches, including with a zero stride. The logical output regions of C must be disjoint across batches.

The function validates the handle, operation enums, nonnegative dimensions and batch count, leading dimensions, strides, and scalar pointers before treating a zero m, n, or batchCount as a successful no-op. For a nonempty output with k > 0, A, B, and C must all be non-null, even when alpha is zero. When k = 0, the function skips A and B and scales C. In this case, if beta = 0, the function does not read the previous values of C. It returns success for a null C pointer and zeros the logical output if C is non-null. If beta is nonzero, C must be non-null. The function writes only the logical m×n region of each output matrix, preserving padding and gaps between batches.

The computation uses FP16 inputs and FP32 accumulation. In the general case, it retains FP32 intermediates when applying alpha and beta and rounds the final result to FP16 using round-to-nearest, ties-to-even (RNE). The function reuses the workspace available through the handle across column strips and groups of batches. It returns an allocation failure if a user-supplied workspace cannot hold one aligned FP32 output column. The operation runs on the stream bound to the handle. The caller must synchronize the stream and check for asynchronous errors.

Return codes include SUCCESS, HANDLE_IS_NULLPTR, INVALID_ENUM, INVALID_VALUE, and resource or execution failures. Building this operator requires CANN 9.1.0 and Ascend 950PR. For the full accuracy tests, original CSV files, Netlib reference, and instructions for reproducing the results, see the [test guide](../../test/gemm/hgemmStridedBatched/README.md).

In the following example, the handle is bound to a valid stream. The device buffers dA, dB, and dC each hold at least 512 half-precision elements, and dA and dB have been initialized.

```cpp
aclblasHalf alpha = 0x3c00; // binary16 1.0
aclblasHalf beta = 0;       // binary16 0.0
auto status = aclblasHgemmStridedBatched(handle, ACLBLAS_OP_N, ACLBLAS_OP_N,
    16, 16, 16, &alpha, dA, 16, 256, dB, 16, 256, &beta, dC, 16, 256, 2);
// Check status, then synchronize the stream bound to the handle and check the execution status.
```

### aclblasSgemm

#### Supported Products

- Ascend 950PR / Ascend 950DT
- Atlas A3 training and inference series products
- Atlas A2 training and inference series products

#### Function Prototype

```cpp
aclblasStatus_t aclblasSgemm(aclblasHandle_t handle, aclblasOperation_t transa, aclblasOperation_t transb, int m, int n, int k, const float* alpha, const float* A, int lda, const float* B, int ldb, const float* beta, float* C, int ldc)
```

#### Parameters

| Parameter | Input/Output | Type | Description |
|--------|----------|---------|------|
| handle | Input | aclblasHandle_t | Host-side ops-blas library context handle that carries the stream |
| transa | Input | aclblasOperation_t | Operation on A. ACLBLAS_OP_N leaves A unchanged, ACLBLAS_OP_T transposes A, and ACLBLAS_OP_C takes its conjugate transpose. For real FP32, the conjugate transpose is equivalent to the transpose. Passed on the host. |
| transb | Input | aclblasOperation_t | Operation on B, with the same options as transa. Passed on the host. |
| m | Input | int | Number of rows of op(A) and C. M >= 0. Passed on the host. |
| n | Input | int | Number of columns of op(B) and C. N >= 0. Passed on the host. |
| k | Input | int | Number of columns of op(A) and rows of op(B). K >= 0. Passed on the host. |
| alpha | Input | const float* (FP32) | Non-null pointer to the FP32 scalar alpha in host memory |
| A | Input | const float* (FP32) | Device pointer to column-major FP32 matrix A. Must be valid when M, N, and K are all positive and alpha is nonzero. |
| lda | Input | int | Leading dimension of column-major A. For transA=N, lda >= max(1, M). For transA=T/C, lda >= max(1, K). Passed on the host. |
| B | Input | const float* (FP32) | Device pointer to column-major FP32 matrix B. Must be valid when M, N, and K are all positive and alpha is nonzero. |
| ldb | Input | int | Leading dimension of column-major B. For transB=N, ldb >= max(1, K). For transB=T/C, ldb >= max(1, N). Passed on the host. |
| beta | Input | const float* (FP32) | Non-null pointer to the FP32 scalar beta in host memory |
| C | Input/Output | float* (FP32) | Device pointer to column-major FP32 matrix C. Supply a valid output buffer when M and N are both positive. |
| ldc | Input | int | Leading dimension of column-major C. ldc >= max(1, M). Passed on the host. |

#### Constraints

- m >= 0
- n >= 0
- k >= 0
- transa must be ACLBLAS_OP_N, ACLBLAS_OP_T, or ACLBLAS_OP_C.
- transb must be ACLBLAS_OP_N, ACLBLAS_OP_T, or ACLBLAS_OP_C.
- For transA = N, lda >= max(1, m). For transA = T/C, lda >= max(1, k).
- For transB = N, ldb >= max(1, k). For transB = T/C, ldb >= max(1, n).
- ldc >= max(1, m)
- alpha must be non-null.
- beta must be non-null.

The following rules apply to boundary cases.

- If m == 0 or n == 0, the function immediately returns ACLBLAS_STATUS_SUCCESS without performing any computation.
- If k == 0 or alpha == 0, the function skips the matrix multiplication and computes C = beta * C. It zeros C for beta == 0, preserves C for beta == 1, and scales each element for other values.
- If beta == 0.0f, the caller can pass an uninitialized C buffer. Ascend 950PR / 950DT also allow C to be null when both k and beta are zero.

The following dependency applies.

- The arch35 (Ascend 950) Cube kernel uses tensor_api and requires asc-devkit >= 9.1 (ASC_DEVKIT_MAJOR >= 9 and ASC_DEVKIT_MINOR > 0).

#### Accuracy Verification

Accuracy is checked using the `MIXED_TOLERANCE` policy described in §2.1 of the [open-source operator accuracy standard](https://gitcode.com/cann/opbase/blob/master/docs/zh/ops_precision_standard/mixed_tolerance_standard.md).

| Data type | rtol | atol | required_matched_ratio | max_abs_error_limit |
|----------|------|------|----------------------|-------------------|
| FLOAT32 | 2^-10 (9.77e-4) | 2^-16 (1.53e-5) | 0.99 | 1e-2 or 32·ULP |

A unit in the last place (ULP) is the spacing between a floating-point number and an adjacent representable value.
The limit `max_abs_error_limit` is calculated for each output element. For element `i`, it is
`max(1e-2, 32 * ULP(abs(golden[i])))`. Both of the following conditions must hold.

- At least 99% of output elements satisfy `abs(actual[i] - golden[i]) <= atol + rtol * abs(golden[i])`.
- Every output element satisfies `abs(actual[i] - golden[i]) <= max_abs_error_limit[i]`.

Even if `required_matched_ratio` reaches 0.99 or 1.0, the case fails if any element exceeds its own `max_abs_error_limit`. When `golden[i]` is close to 0, the fixed limit `1e-2` dominates. Tests with large `alpha` or `beta` must account for the resulting increase in absolute error.

When alpha == 0 and the alpha pointer is non-null, the `EXACT` check requires the result of C = beta * C to be bit-exact.

#### Example

The code below illustrates the API call. For build and execution instructions, see [Compiling and Running an Example](../../docs/zh/develop/compile_and_run_example.md).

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

    // 1. Create the ops-blas handle.
    aclblasHandle_t rawHandle = nullptr;
    auto blasRet = aclblasCreate(&rawHandle);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, LOG_PRINT("aclblasCreate failed. ERROR: %d\n", blasRet);
              return blasRet);
    std::unique_ptr<std::remove_pointer<aclblasHandle_t>::type, BlasHandleDeleter> handlePtr(rawHandle);

    blasRet = aclblasSetStream(static_cast<aclblasHandle_t>(handlePtr.get()), stream);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, LOG_PRINT("aclblasSetStream failed. ERROR: %d\n", blasRet);
              return blasRet);

    // 2. Prepare the host data.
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

    // 3. Allocate device memory and copy the data.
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

    // 4. Call aclblasSgemm.
    blasRet = aclblasSgemm(static_cast<aclblasHandle_t>(handlePtr.get()),
                           transA, transB, m, n, k, &alpha,
                           aDevicePtr.get(), lda, bDevicePtr.get(), ldb,
                           &beta, cDevicePtr.get(), ldc);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, LOG_PRINT("aclblasSgemm failed. ERROR: %d\n", blasRet);
              return blasRet);

    // 5. Synchronize the stream to wait for the operation to complete.
    aclRet = aclrtSynchronizeStream(stream);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", aclRet); return aclRet);

    // 6. Copy the result from device to host and print it.
    aclRet = aclrtMemcpy(hC.data(), cBytes, cDevicePtr.get(), cBytes, ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", aclRet); return aclRet);

    // Print the result in column-major order, where hC[col * ldc + row] = C[row][col].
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

Expected output

```
result C (column-major):
  C[0][0] = 4.000000
  C[1][0] = 10.000000
  C[0][1] = 5.000000
  C[1][1] = 11.000000
```

### aclblasCgemm

#### Supported Products

- Ascend 950PR / Ascend 950DT: Supported
- Atlas A2 Training Series / Atlas A2 Inference Series: Supported
- Atlas A3 Training Series / Atlas A3 Inference Series: Supported

#### Ascend 950PR Implementation

- Implementation directory: `blas/gemm/arch35/`
- Kernel launch: The implementation launches Ascend C kernels directly on the stream bound to the `aclblasHandle_t` handle.
- Data type: `aclblasComplex` represents a single-precision complex number with FP32 real and imaginary components.
- Storage: BLAS column-major order. All combinations of `N`, `T`, and `C` are supported for the two operands.
- Test directory: `test/gemm/cgemm/arch35/`
- Accuracy test: `./build/test/gemm/cgemm/cgemm_test`

#### Function Prototype

```cpp
aclblasStatus_t aclblasCgemm(aclblasHandle_t handle, aclblasOperation_t transa, aclblasOperation_t transb, int m, int n, int k, const aclblasComplex* alpha, const aclblasComplex* A, int lda, const aclblasComplex* B, int ldb, const aclblasComplex* beta, aclblasComplex* C, int ldc)
```

#### Parameters

| Parameter | Input/Output | Type | Description |
|--------|----------|---------|------|
| handle | Input | aclblasHandle_t | Host-side ops-blas context handle with its associated stream. |
| transa | Input | aclblasOperation_t | Operation on A: ACLBLAS_OP_N (no transpose), ACLBLAS_OP_T (transpose), or ACLBLAS_OP_C (conjugate transpose). Host value. |
| transb | Input | aclblasOperation_t | Operation on B. Accepts the same values as transa. Host value. |
| m | Input | int | Number of rows in op(A) and C. M >= 0. Host value. |
| n | Input | int | Number of columns in op(B) and C. N >= 0. Host value. |
| k | Input | int | Number of columns in op(A) and rows in op(B). K >= 0. Host value. |
| alpha | Input | const aclblasComplex* | Pointer to scalar alpha in host memory. Must be non-null. |
| A | Input | const aclblasComplex* | Device pointer to column-major COMPLEX64 matrix A. Supply a valid pointer when M, N, and K are all positive. |
| lda | Input | int | Leading dimension of column-major A. For transA=N, lda >= max(1, M). For transA=T/C, lda >= max(1, K). Host value. |
| B | Input | const aclblasComplex* | Device pointer to column-major COMPLEX64 matrix B. Supply a valid pointer when M, N, and K are all positive. |
| ldb | Input | int | Leading dimension of column-major B. For transB=N, ldb >= max(1, K). For transB=T/C, ldb >= max(1, N). Host value. |
| beta | Input | const aclblasComplex* | Pointer to scalar beta in host memory. Must be non-null. |
| C | Input/Output | aclblasComplex* | Device pointer to column-major COMPLEX64 matrix C. Must be non-null when M > 0 and N > 0. |
| ldc | Input | int | Leading dimension of column-major C. ldc >= max(1, M). Host value. |

#### Constraints

- m >= 0
- n >= 0
- k >= 0
- transa must be ACLBLAS_OP_N, ACLBLAS_OP_T, or ACLBLAS_OP_C.
- transb must be ACLBLAS_OP_N, ACLBLAS_OP_T, or ACLBLAS_OP_C.
- For transA = N, lda >= max(1, m). For transA = T/C, lda >= max(1, k).
- For transB = N, ldb >= max(1, k). For transB = T/C, ldb >= max(1, n).
- ldc >= max(1, m)
- alpha must be non-null.
- beta must be non-null.
- Atlas A2/A3 also support alpha and beta in device memory. On these products, A and B may be null when alpha is zero.

**Boundary cases**
- If m == 0 or n == 0, the function returns ACLBLAS_STATUS_SUCCESS before checking the A, B, or C pointers. It performs no computation.
- If k == 0 or alpha == 0, the function skips the matrix product and computes `C = beta * C`. It sets C to zero for beta == 0, leaves C unchanged for beta == 1, and otherwise scales each element.
- If beta == 0.0f, C does not need to be initialized before the call.

**Dependencies**
- The arch35 (Ascend 950) Cube kernel uses tensor_api and requires asc-devkit >= 9.1 (ASC_DEVKIT_MAJOR >= 9 and ASC_DEVKIT_MINOR > 0).

#### Accuracy Verification

The tests use `MIXED_TOLERANCE` as defined in section 2.1 of the [open-source operator accuracy standard](https://gitcode.com/cann/opbase/blob/master/docs/zh/ops_precision_standard/mixed_tolerance_standard.md).

| Data type | rtol | atol | required_matched_ratio | max_abs_error_limit |
|----------|------|------|----------------------|-------------------|
| FLOAT32 | 2^-10 (9.77e-4) | 2^-16 (1.53e-5) | 0.99 | 1e-2 or 32·ULP |

A unit in the last place (ULP) is the spacing between a floating-point number and an adjacent representable value.
The test computes `max_abs_error_limit` separately for each output element. For element `i`, the limit is
`max(1e-2, 32 * ULP(abs(golden[i])))`. Both checks must pass.

- At least 99% of output elements must satisfy `abs(actual[i] - golden[i]) <= atol + rtol * abs(golden[i])`.
- Every output element must satisfy `abs(actual[i] - golden[i]) <= max_abs_error_limit[i]`.

A case fails if any element exceeds its `max_abs_error_limit`, even when the matched ratio reaches 0.99 or 1.0 and satisfies `required_matched_ratio`.
When `golden[i]` is close to zero, the fixed limit of `1e-2` dominates.
When designing cases with large `alpha` or `beta`, account for the resulting amplification of absolute error.

When alpha is non-null and its value is zero, the tests use `EXACT` comparison. The result of `C = beta * C` must match the reference bit for bit.

#### Example

For instructions on compiling and running this example, see [Build and Run an Example](../../docs/zh/develop/compile_and_run_example.md).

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

    // 1. Create the ops-blas handle
    aclblasHandle_t rawHandle = nullptr;
    auto blasRet = aclblasCreate(&rawHandle);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, LOG_PRINT("aclblasCreate failed. ERROR: %d\n", blasRet);
              return blasRet);
    std::unique_ptr<std::remove_pointer<aclblasHandle_t>::type, BlasHandleDeleter> handlePtr(rawHandle);

    blasRet = aclblasSetStream(static_cast<aclblasHandle_t>(handlePtr.get()), stream);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, LOG_PRINT("aclblasSetStream failed. ERROR: %d\n", blasRet);
              return blasRet);

    // 2. Prepare the host data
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

    // 3. Allocate device memory and copy the data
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

    // 4. Call aclblasCgemm
    blasRet = aclblasCgemm(static_cast<aclblasHandle_t>(handlePtr.get()),
                           transA, transB, m, n, k, &alpha,
                           aDevicePtr.get(), lda, bDevicePtr.get(), ldb,
                           &beta, cDevicePtr.get(), ldc);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, LOG_PRINT("aclblasCgemm failed. ERROR: %d\n", blasRet);
              return blasRet);

    // 5. Synchronize the stream to wait for completion
    aclRet = aclrtSynchronizeStream(stream);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", aclRet); return aclRet);

    // 6. Copy the result from device to host and print it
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

Expected output:

```
result C (column-major):
  C[0][0] = 4.000000 + 1.000000i
  C[1][0] = 6.000000 + 1.000000i
  C[0][1] = 2.000000 + 1.000000i
  C[1][1] = 4.000000 + 3.000000i
```

### aclblasCgemmEx

#### Supported Products

- Ascend 950PR / Ascend 950DT: Supported
- Atlas A3 Training Series / Atlas A3 Inference Series: COMPLEX64 supported
- Atlas A2 Training Series / Atlas A2 Inference Series: COMPLEX64 supported

#### Function Prototype

```cpp
aclblasStatus_t aclblasCgemmEx(aclblasHandle_t handle, aclblasOperation_t transa, aclblasOperation_t transb, int m, int n, int k, const aclblasComplex* alpha, const void* A, aclDataType typeA, int lda, const void* B, aclDataType typeB, int ldb, const aclblasComplex* beta, void* C, aclDataType typeC, int ldc)
```

#### Parameters

| Parameter | Input/Output | Type | Description |
|--------|----------|---------|------|
| handle | Input | aclblasHandle_t | Host-side ops-blas context handle with its associated stream. |
| transa | Input | aclblasOperation_t | Operation on A. Accepts ACLBLAS_OP_N, ACLBLAS_OP_T, or ACLBLAS_OP_C. Host value. |
| transb | Input | aclblasOperation_t | Operation on B. Accepts the same values as transa. Host value. |
| m | Input | int | Number of rows in op(A) and C. M >= 0. Host value. |
| n | Input | int | Number of columns in op(B) and C. N >= 0. Host value. |
| k | Input | int | Number of columns in op(A) and rows in op(B). K >= 0. Host value. |
| alpha | Input | const aclblasComplex* | Non-null pointer to scalar alpha. arch22 requires a host scalar. arch35 accepts a host or device scalar. |
| A | Input | const void* | Device pointer to column-major matrix A with element type typeA. Must be non-null when m, n, and k are positive and alpha is nonzero. |
| typeA | Input | aclDataType | One of ACL_FLOAT, ACL_COMPLEX64, ACL_FLOAT16, or ACL_COMPLEX32. arch22 supports only ACL_COMPLEX64. Host value. |
| lda | Input | int | Leading dimension of column-major A. For transA=N, lda >= max(1, M). For transA=T/C, lda >= max(1, K). Host value. |
| B | Input | const void* | Device pointer to column-major matrix B with element type typeB. Must be non-null when m, n, and k are positive and alpha is nonzero. |
| typeB | Input | aclDataType | Element type of B. Accepts the same values as typeA. Host value. |
| ldb | Input | int | Leading dimension of column-major B. For transB=N, ldb >= max(1, K). For transB=T/C, ldb >= max(1, N). Host value. |
| beta | Input | const aclblasComplex* | Non-null pointer to scalar beta. arch22 requires a host scalar. arch35 accepts a host or device scalar. |
| C | Input/Output | void* | Device pointer to column-major matrix C with element type typeC. On arch35, C must be non-null when m > 0 and n > 0. On arch22, C must be non-null when beta != (0,0). When beta = (0,0) and C is null, arch22 returns SUCCESS without reading or writing C. |
| typeC | Input | aclDataType | Element type of C. Accepts the same values as typeA. Host value. |
| ldc | Input | int | Leading dimension of column-major C. ldc >= max(1, M). Host value. |

#### Constraints

The following constraints apply to arch35. For arch22 data types, parameter validation order, and no-op behavior, see the [GemmEx API reference](../gemm_ex/README.md).

- If handle is null, the function returns ACLBLAS_STATUS_HANDLE_IS_NULLPTR.
- transa and transb must each be ACLBLAS_OP_N, ACLBLAS_OP_T, or ACLBLAS_OP_C. If either has any other value, the function returns ACLBLAS_STATUS_INVALID_ENUM.
- typeA, typeB, and typeC use the public aclDataType. Replace the former private Ascend 950 enum values 0, 1, 2, and 3 with ACL_FLOAT, ACL_COMPLEX64, ACL_FLOAT16, and ACL_COMPLEX32, respectively. Casting the old numeric values directly is invalid. Recompile code that calls this interface.
- arch35 retains its existing mixed-type combinations. The function returns INVALID_ENUM for a dtype that does not map to one of the four internal storage types above. See the GemmEx API reference for arch22 return codes.
- m >= 0, n >= 0, and k >= 0. If any dimension is negative, the function returns ACLBLAS_STATUS_INVALID_VALUE.
- For transA = N, lda >= max(1, m). For transA = T/C, lda >= max(1, k).
- For transB = N, ldb >= max(1, k). For transB = T/C, ldb >= max(1, n).
- ldc >= max(1, m)
- alpha and beta must be non-null. The entry point reads host scalars on arch22 and accepts host or device scalars on arch35.
- C must be non-null when m > 0 and n > 0.
- A and B must be non-null when m, n, and k are positive and alpha is nonzero.
- Matrices use column-major storage.
- The following boundary cases and mixed-type conversions apply to Ascend 950PR / 950DT (arch35).

**Boundary cases**

- If m == 0 or n == 0, the function returns ACLBLAS_STATUS_SUCCESS without accessing the matrix pointers or launching a kernel.
- If k == 0 or alpha == 0, the function skips the matrix product and computes `C = beta * C`.
- The function converts half-precision inputs to FP32 or COMPLEX64 for computation, then writes the result in typeC.

**Stream synchronization**

- The function launches the compute kernel on the stream bound to the handle. Call `aclrtSynchronizeStream` on that stream before reading C.

#### Accuracy Verification

aclblasCgemmEx uses the same `MIXED_TOLERANCE` checks as aclblasCgemm. Half-precision output is checked at its corresponding floating-point precision.

#### Example

For instructions on compiling and running this example, see [Build and Run an Example](../../docs/zh/develop/compile_and_run_example.md).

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

    // Column-major 2x2 matrices: A = I, B = [[1,3],[2,4]], C = A * B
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

Expected output:

```
result C (column-major):
  C[0][0] = 1.000000 + 0.000000i
  C[1][0] = 2.000000 + 0.000000i
  C[0][1] = 3.000000 + 0.000000i
  C[1][1] = 4.000000 + 0.000000i
```

### aclblasCgemm3mStridedBatched

#### Supported Products

| Product | Supported |
|------|----------|
| Atlas 950PR (arch35) | Yes |
| Other products | No |

#### Function Prototype

```cpp
aclblasStatus_t aclblasCgemm3mStridedBatched(aclblasHandle_t handle, aclblasOperation_t transa, aclblasOperation_t transb, int m, int n, int k, const aclblasComplex* alpha, const aclblasComplex* A, int lda, int64_t strideA, const aclblasComplex* B, int ldb, int64_t strideB, const aclblasComplex* beta, aclblasComplex* C, int ldc, int64_t strideC, int batchCount)
```

#### Parameters

This routine uses three real matrix products to compute the complex matrix product in each batch,
`C_i = alpha * op(A_i) * op(B_i) + beta * C_i`.
The base addresses for batch `i` are `A_i=A+i*strideA`, `B_i=B+i*strideB`, and `C_i=C+i*strideC`.

| Parameter | Description |
|------|------|
| handle | BLAS handle. The routine uses the stream bound to the handle. |
| transa, transb | Operations on A and B, respectively. N leaves the matrix unchanged, T transposes it, and C takes its conjugate transpose. |
| m, n, k | Nonnegative integers. The shapes of `op(A)`, `op(B)`, and `C` are m×k, k×n, and m×n, respectively. |
| alpha, beta | Pointers to `aclblasComplex` scalars in host memory. |
| A, B, C | Column-major COMPLEX64 matrices in device memory. C serves as both input and output. |
| lda | Leading dimension of A, at least `max(1, transa=N ? m : k)`. |
| ldb | Leading dimension of B, at least `max(1, transb=N ? k : n)`. |
| ldc | Leading dimension of C, at least `max(1, m)`. |
| strideA, strideB, strideC | Offsets between batches, expressed as `int64_t` counts of complex elements. Zero and negative strides are supported. |
| batchCount | Number of batches, a nonnegative `int`. |

#### Constraints

- The caller must provide valid addresses for every batch. C must occupy separate storage from A and B.
- Argument validation precedes the quick return. If `m`, `n`, or `batchCount` is zero, A, B, and C may be null. The routine returns `SUCCESS` without accessing the matrices or launching a kernel.
- If `k=0` or `alpha=0`, the routine only scales C by beta for each batch and does not read A or B. When `alpha=0`, A and B may be null, as specified in the accompanying test case `TC_ED_313`.
- If `beta=0`, the routine does not read the previous contents of C. If `strideC=0` or output batches overlap, the routine updates C in batch order.
- The alpha and beta pointers must be non-null. C must be non-null when m, n, and batchCount are all positive. A and B must be non-null when the routine computes a nonempty product.
- A null handle returns `ACLBLAS_STATUS_HANDLE_IS_NULLPTR`. An invalid transa or transb returns `ACLBLAS_STATUS_INVALID_ENUM`.
- A negative dimension, an invalid leading dimension, or a null required pointer returns `ACLBLAS_STATUS_INVALID_VALUE`. For empty matrices, the routine still validates the handle, operation enums, dimensions, leading dimensions, and scalar pointers.
- Repeated calls with identical inputs must produce bitwise-identical results. Accuracy is checked for each FLOAT32 component using `atol=rtol=2^-13`. At least 0.99 of the values must match, and the absolute error for each element must be at most `max(1e-2, 32*ULP)`. Inf and NaN are checked separately according to the task specification.

#### Example

This example multiplies two batches of 2×2 matrices. A is the identity matrix in each batch, so the expected C equals B in both batches.
Each process exposes a single device and uses logical device 0.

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

For build instructions and accuracy and performance tests, see the [test guide](../../test/gemm/cgemm3m_strided_batched/README.md).

### aclblasCgemm3m

#### Supported Products

| Product | Supported |
|------|----------|
| Atlas 950PR (arch35) | Yes |
| Atlas A2 training and inference series products (arch22) | Yes |
| Atlas A3 training and inference series products (arch22) | Yes |
| Other products | No |

arch35 requires the development kit for CANN 9.1.0. For the Atlas A2/A3 (arch22) platform description and
self-test criteria, see the [Atlas A2/A3 self-test guide](../../test/gemm3m/cgemm3m/arch22/README.md).

```cpp
aclblasStatus_t aclblasCgemm3m(
    aclblasHandle_t handle, aclblasOperation_t transa, aclblasOperation_t transb,
    int m, int n, int k, const aclblasComplex* alpha, const aclblasComplex* A,
    int lda, const aclblasComplex* B, int ldb, const aclblasComplex* beta,
    aclblasComplex* C, int ldc);
```

The routine computes `C = alpha * op(A) * op(B) + beta * C` on column-major complex64 matrices. It supports all nine combinations of N, T, and C.
The scalars alpha and beta reside in host memory. A, B, and C reside in device memory. The leading dimensions follow the same rules as for Cgemm.
For all nondegenerate scalar cases, the routine uses three real matrix products. The decomposition depends on the execution path.

- The fused path (`fusedTile != 0`) and its corrective recomputation use `P0=(Ar+Ai)×Br`, `P1=Ar×(Bi−Br)`, and `P2=Ai×(Br+Bi)`.
  The real part of the product is `P0−P2`, and the imaginary part is `P0+P1`.
- The unfused path (`fusedTile == 0`) uses `P0=Ar×Br`, `P1=Ai×Bi`, and `P2=(Ar+Ai)×(Br+Bi)`.
  The real part of the product is `P0−P1`, and the imaginary part is `P2−P0−P1`.

Both paths then apply the complex scalars alpha and beta. The matrix shape and the unified buffer (UB) capacity determine `fusedTile`.
The decompositions are algebraically equivalent, but their intermediate values round differently in FP32. Each path therefore requires its own error analysis.

A null handle returns `HANDLE_IS_NULLPTR`. Invalid transa/transb enums return `INVALID_ENUM`; a negative dimension,
an invalid leading dimension, or a null scalar pointer returns `INVALID_VALUE`.
After validation, if `m=0` or `n=0`, the routine returns `SUCCESS` without writing C. If `k=0` or `alpha=0`, it computes only `beta*C`, and A and B may be null.
C must be non-null when both m and n are positive. If `beta=0`, the routine does not read the previous contents of C. Output padding is preserved.
The caller must synchronize the stream and provide valid input and output storage. C must occupy separate storage from A and B.

Cgemm3m accuracy checks follow §3.2 of the task specification. The real and imaginary components are checked separately using `atol=rtol=2^-13`,
`matched_ratio≥99%`, and `max_abs_error≤max(0.01,32 ULP)`. Nonfinite values are checked separately according to the specification.
A passing report for an earlier version applies only to that version.
For tests, instructions for reproducing the results with Netlib 3.10.0, and performance sampling, see the [test guide](../../test/gemm/cgemm3m/README.md).

### aclblasHgemm

#### Supported Products

- Ascend 950PR / Ascend 950DT are supported.
- Atlas A3 training and inference products are supported.
- Atlas A2 training and inference products are supported.

#### Ascend 950PR Implementation

- The implementation is in `blas/gemm/arch35/`.
- The routine launches the Ascend C kernel directly on the stream bound to the `aclblasHandle_t` handle.
- The `aclblasHalf` type stores FLOAT16 values as IEEE 754 binary16 bit patterns. The Cube unit accumulates in FLOAT32 and rounds the output to the nearest FLOAT16 value.
- Matrices use BLAS column-major storage. All combinations of `N`, `T`, and `C` are supported. For real inputs, `C` is equivalent to `T`.
- Kernel design
    - In the `hgemm_kernel_fp16` Cube kernel, each group of `(GROUP_M x GROUP_N) = (2 x 2)` tiles of size `128 x 128` shares L0A/L0B operands. L0C accumulates in FLOAT32. The 512 KB L1 is organized as a four-stage ring buffer of 128 KB K blocks (`K_CHUNK=128`). L0A and L0B use double buffering to load subblocks of 64 along K, with one `(128 x 128 x 64)` Mmad instruction per subblock. Fixpipe converts FLOAT32 to FLOAT16 during the `L0C -> GM` transfer, overlapping with the load for the next tile group.
    - The multicore partitioner chooses a rectangular partition using the greater of the multiply–accumulate and memory bandwidth costs for each group. It favors keeping complete `2 x 2` tile groups on each core.
    - When the routine computes the matrix product and `alpha != 1 || beta != 0`, the AIV vector kernel `hgemm_alpha_beta_kernel` scales the result in FLOAT32. It requires `CeilAlign(M, 16) * N * 4` bytes of workspace (see `aclblasSetWorkspace`). Library-managed workspace can grow to 2 GiB.
    - When `alpha == 0` or `k == 0`, the routine computes `C = beta * C`. If beta is zero, it clears only the logical m×n region and preserves the leading-dimension padding. C may also be null if both k and beta are zero.
- The tests are in `test/gemm/hgemm/arch35/`.
- Run `./build/test/gemm/hgemm/hgemm_test` for accuracy and performance tests.

#### Function Prototype

```cpp
aclblasStatus_t aclblasHgemm(aclblasHandle_t handle, aclblasOperation_t transa, aclblasOperation_t transb, int m, int n, int k, const aclblasHalf* alpha, const aclblasHalf* A, int lda, const aclblasHalf* B, int ldb, const aclblasHalf* beta, aclblasHalf* C, int ldc)
```

#### Parameters

| Parameter | Input/Output | Type | Description |
|--------|----------|---------|------|
| handle | Input | aclblasHandle_t | ops-blas context handle in host memory. It carries the stream. A null handle returns `ACLBLAS_STATUS_HANDLE_IS_NULLPTR`. |
| transa | Input | aclblasOperation_t | Operation on A, specified in host memory. `ACLBLAS_OP_N` leaves A unchanged, `ACLBLAS_OP_T` transposes A, and `ACLBLAS_OP_C` takes its conjugate transpose (equivalent to the transpose for real values). |
| transb | Input | aclblasOperation_t | Operation on B, specified in host memory. It takes the same values as transa. |
| m | Input | int | Number of rows in op(A) and C, supplied in host memory. M must be nonnegative. If M or N is zero, the routine returns success without accessing the matrices. |
| n | Input | int | Number of columns in op(B) and C, supplied in host memory. N must be nonnegative. |
| k | Input | int | Number of columns in op(A) and rows in op(B) (the inner dimension), supplied in host memory. K must be nonnegative. When K is zero, the routine computes only `C = beta * C` without accessing A or B. |
| alpha | Input | const aclblasHalf* | Pointer to a FLOAT16 scalar in host memory. It must be non-null. |
| A | Input | const aclblasHalf* | Device pointer to the column-major FLOAT16 matrix A. It must be non-null when M, N, and K are positive and alpha is nonzero. |
| lda | Input | int | Leading dimension of column-major A. For `transa=N`, `lda >= max(1, M)`. For `transa=T/C`, `lda >= max(1, K)`. |
| B | Input | const aclblasHalf* | Device pointer to the column-major FLOAT16 matrix B. It must be non-null when M, N, and K are positive and alpha is nonzero. |
| ldb | Input | int | Leading dimension of column-major B. For `transb=N`, `ldb >= max(1, K)`. For `transb=T/C`, `ldb >= max(1, N)`. |
| beta | Input | const aclblasHalf* | Pointer to a FLOAT16 scalar in host memory. It must be non-null. If beta is zero, the beta term is zero and the routine does not read the previous contents of C. |
| C | Input/Output | aclblasHalf* | Device pointer to column-major FLOAT16 matrix C. The routine overwrites C in place. Supply a valid output buffer when both M and N are positive. |
| ldc | Input | int | Leading dimension of column-major C. It must satisfy `ldc >= max(1, M)`. |

#### Constraints

- The routine checks the handle, transa, transb, the dimensions (m, n, k), the leading dimensions (lda, ldb, ldc), and the alpha and beta pointers, in that order, before the quick return for zero m or n. Even when M or N is zero, the alpha and beta pointers must be non-null. It checks the A, B, and C pointers only if execution continues.
- An invalid enum returns `ACLBLAS_STATUS_INVALID_ENUM`. A negative dimension, an invalid leading dimension, or a null required pointer returns `ACLBLAS_STATUS_INVALID_VALUE`.
- Only leading-dimension strides are supported. Other noncontiguous tensor layouts and broadcasting are unsupported. The routine overwrites C in place.
- The routine accumulates FLOAT16 inputs in FLOAT32 and converts the output back to FLOAT16 using IEEE 754 round-to-nearest.

#### Accuracy Verification

- To generate the reference result, quantize the inputs to FLOAT16, compute `C = alpha*op(A)*op(B) + beta*C` in FLOAT32 with Netlib `cblas_sgemm`, and round the result to the nearest FLOAT16 value. Compare every element of the output matrix against the reference.
- The FLOAT16 acceptance criteria are `rtol = atol = 2^-10`, `matched_ratio >= 0.99`, and `max_abs_error <= max(1e-1, 32*ULP)`. Inf and NaN are compared according to the equivalence rules in the task specification.

#### Example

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

The following example uses M=2, N=2, and K=2. It generates the `aclblasHalf` bit patterns with `blas_common::FloatToHalf`. An equivalent conversion can also be used.

```cpp
    // C = alpha * op(A) * op(B) + beta * C
    int m = 2, n = 2, k = 2;
    int lda = m, ldb = k, ldc = m;
    aclblasHalf alpha = blas_common::FloatToHalf(1.0f);
    aclblasHalf beta = blas_common::FloatToHalf(0.0f);
    aclblasOperation_t transA = ACLBLAS_OP_N;
    aclblasOperation_t transB = ACLBLAS_OP_N;

    // Column-major A (m x k), B (k x n), and C (m x n), with FLOAT16 bit patterns as elements.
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

Expected output for `C = A * B` with `A = [[1,2],[3,4]]` and `B = [[5,6],[7,8]]`.

```
result C (column-major):
  C[0][0] = 19.000000
  C[1][0] = 43.000000
  C[0][1] = 22.000000
  C[1][1] = 50.000000
```
