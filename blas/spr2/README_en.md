# Sspr2 Operator

## Operator Overview

The Sspr2 operator implements the rank-2 update of a symmetric matrix in packed format, with the core operation being `A := alpha * x * y^T + alpha * y * x^T + A`, where A is an n×n symmetric matrix, stored in packed column-major format, with only the upper or lower triangular region referenced and updated.

Mathematical expression:

```text
A := alpha * x * y^T + alpha * y * x^T + A
```

The following APIs are included:

| API Name | Brief Description |
|--------|---------|
| aclblasSspr2 | Rank-2 update of a symmetric matrix in packed format, single-precision |
| aclblasChpr2 | Rank-2 update of a Hermitian matrix in packed format, single-precision complex |

## Operator Execution APIs

### aclblasSspr2

#### Product Support

- Ascend 950PR / Ascend 950DT: supported (the existing arch35 implementation, decoupled from the common arch22 algorithm)
- Atlas A3 training products / Atlas A3 inference products: supported (arch22, Ascend 910_93, sharing the same implementation as A2)
- Atlas A2 training products / Atlas A2 inference products: supported (arch22, Ascend 910B3/B4, already verified on the 910B3 real device)

#### Function Prototype

```cpp
aclblasStatus_t aclblasSspr2(aclblasHandle_t handle,
                              aclblasFillMode_t uplo,
                              int n,
                              const float *alpha,
                              const float *x, int incx,
                              const float *y, int incy,
                              float *ap);
```

#### Parameter Description

| Parameter | Input/Output | Type | Description |
|--------|----------|---------|------|
| handle | Input | aclblasHandle_t | Context handle of the ops-blas library, carrying the stream, Host memory |
| uplo | Input | aclblasFillMode_t | Specifies the triangular region to update: ACLBLAS_UPPER(121) or ACLBLAS_LOWER(122), Host memory |
| n | Input | int | Matrix order, n >= 0, Host memory |
| alpha | Input | const float\* (FP32) | Scalar multiplier pointer, Host memory; passing a Device pointer returns ACLBLAS_STATUS_INVALID_VALUE (arch22 and arch35 uniformly reject it before dereference) |
| x | Input | const float\* (FP32) | Of length at least 1 + (n-1)\*\|incx\| when `n > 0` and `*alpha != 0`, Device memory; x is not read when `*alpha == 0`, and it can be `nullptr` |
| incx | Input | int | Element stride within x, incx != 0 and incx != INT_MIN, Host memory |
| y | Input | const float\* (FP32) | Of length at least 1 + (n-1)\*\|incy\| when `n > 0` and `*alpha != 0`, Device memory; y is not read when `*alpha == 0`, and it can be `nullptr` |
| incy | Input | int | Element stride within y, incy != 0 and incy != INT_MIN, Host memory |
| ap | Input/Output | float\* (FP32) | The packed symmetric matrix is of length n*(n+1)/2 when `n > 0` and `*alpha != 0`, Device memory; ap is not read when `*alpha == 0`, and it can be `nullptr`, with its content remaining unchanged |

#### Constraint Description

- Success is returned directly when n == 0. arch22 (Atlas A2/A3) requires n >= 0 and n <= 4096; arch35 (Ascend 950) requires n >= 0 and does not apply the arch22 n <= 4096 restriction. The formal UT of arch35 has covered n=12288 with incx=incy=1.
- When n > 0 and the other parameters are valid, if `*alpha == 0`, the invocation returns successfully without referencing x, y, or ap; the three data pointers can be `nullptr`, and the content of ap remains unchanged
- incx != 0 and incx != INT_MIN
- incy != 0 and incy != INT_MIN
- The upper limit of the x/y vector lengths of arch22 is: 1 + (n-1)*|incx| <= 12288 and 1 + (n-1)*|incy| <= 12288, with ACLBLAS_STATUS_INVALID_VALUE returned when exceeded; the Host implementation of arch35 does not perform this arch22 physical length check.
- The operator input shapes are [n] and [n], and the output shape is [n*(n+1)/2]
- The Host side does not perform stream synchronization, and the caller needs to manage synchronization by itself
- For invocations with a valid handle and n > 0, the invalid uplo return code differs by implementation architecture: Arch22 returns ACLBLAS_STATUS_INVALID_ENUM, and Arch35 returns ACLBLAS_STATUS_INVALID_VALUE

#### Invocation Example

The sample code is for reference only. For the detailed compilation and execution process, refer to [Compilation and Running Example](../../docs/en/develop/compile_and_run_example.md).

```cpp
#include "acl/acl.h"
#include "cann_ops_blas.h"

int main()
{
    aclInit(nullptr);
    aclrtSetDevice(0);

    aclrtStream stream;
    aclrtCreateStream(&stream);

    aclblasHandle_t handle = nullptr;
    aclblasCreate(&handle);
    aclblasSetStream(handle, stream);

    int n = 4;
    float alpha = 1.0f;
    int incx = 1, incy = 1;

    float xHost[] = {1.0f, 2.0f, 3.0f, 4.0f};
    float yHost[] = {1.0f, 1.0f, 1.0f, 1.0f};

    size_t size = n * (n + 1) / 2 * sizeof(float);
    void *xDev = nullptr, *yDev = nullptr, *apDev = nullptr;
    aclrtMalloc(&xDev, n * sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&yDev, n * sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&apDev, size, ACL_MEM_MALLOC_HUGE_FIRST);

    aclrtMemcpy(xDev, n * sizeof(float), xHost, n * sizeof(float), ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(yDev, n * sizeof(float), yHost, n * sizeof(float), ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemsetAsync(apDev, size, 0, size, stream);

    aclblasSspr2(handle, ACLBLAS_UPPER, n, &alpha,
                 static_cast<const float *>(xDev), incx,
                 static_cast<const float *>(yDev), incy,
                 static_cast<float *>(apDev));

    aclrtSynchronizeStream(stream);

    aclrtFree(xDev);
    aclrtFree(yDev);
    aclrtFree(apDev);

    aclblasDestroy(handle);
    aclrtDestroyStream(stream);

    aclrtResetDevice(0);
    aclFinalize();

    return 0;
}
```

### aclblasChpr2

#### Product Support

| Product | Support |
| --- | --- |
| Ascend 950PR | Supported (arch35) |
| Ascend 950DT | Supported (arch35) |
| Atlas A3 training products / Atlas A3 inference products | Supported (arch22) |
| Atlas A2 training products / Atlas A2 inference products | Supported (arch22) |

#### Function Prototype

```cpp
aclblasStatus_t aclblasChpr2(aclblasHandle_t handle, aclblasFillMode_t uplo, const int n, const aclblasComplex* alpha, const aclblasComplex* x, const int incx, const aclblasComplex* y, const int incy, aclblasComplex* ap)
```

Computes `A = A + alpha * x * y^H + conj(alpha) * y * x^H`, where `H` denotes the conjugate transpose.
Both the real and imaginary parts of `aclblasComplex` are float32. Only the packed data of the specified triangle is updated, with the result written into `ap` in place.

#### Parameter Description

| Parameter | Location | Description |
| --- | --- | --- |
| handle | Host | Valid library handle, using its bound stream |
| uplo | Host | `ACLBLAS_UPPER` or `ACLBLAS_LOWER` |
| n | Host | Matrix order, `n >= 0` |
| alpha | Host; arch22 also supports Device | Points to an `aclblasComplex` scalar. The computation kernel of arch22 reads the Device scalar on the stream associated with the handle, and the caller should keep the scalar valid until the computation completes. arch35 supports Host pointers only on non-empty calls (n > 0): a Device pointer is rejected before dereference and returns `ACLBLAS_STATUS_INVALID_VALUE`; n == 0 is a legal no-op that does not inspect alpha |
| x, y | Device | Read-only complex vectors, with allocated lengths of at least `1 + (n-1)*abs(incx)` and `1 + (n-1)*abs(incy)` respectively |
| incx, incy | Host | Strides in units of complex elements, non-zero and not `INT_MIN` |
| ap | Device | Input/output complex packed array, of length at least `n*(n+1)/2` |

#### Constraint Description

- 0-based indices are used, with the packed index of upper-triangle `A(i,j)` being `i+j*(j+1)/2` (`i<=j`) and that of the lower triangle being `i+(2*n-j-1)*j/2` (`i>=j`). There is no `lda` parameter.
- For a negative stride, logical element `k` is read from physical index `(1-n)*inc+k*inc`; for a positive stride, the index is `k*inc`.
- In non-quick-return cases, the input imaginary parts of the diagonal do not participate in the computation, with the output imaginary parts set to zero. `n=0` or a valid zero-alpha invocation does not modify `ap` at all.
- arch22 checks the handle, matrix order, scalar pointer, triangular storage mode, and the strides of the two vectors in sequence. An invalid triangular storage mode returns `ACLBLAS_STATUS_INVALID_ENUM`. x/y/ap can be null when the structural parameters are valid and n=0. When n>0, the three data pointers and buffer byte lengths are checked first, and then alpha is read. A Host zero scalar returns directly; a Device zero scalar returns at the kernel entry, with x, y, and AP all not accessed.
- arch22 tiles according to the stride, column length, and available UB. With unit strides, contiguous packed columns can be merged, and large matrices reuse x/y by row slices; non-unit strides use vector windows, with negative strides starting from the corresponding logical first element.
- The regular numerical cases of arch22 use the C interface of Netlib BLAS 3.10.0 to compute the reference results, and the non-finite value specials are compared component by component against the cuBLAS-measured packed AP provided by the task. For the data and re-test commands, see [arch22 Test Description](../../test/spr2/chpr2/arch22/README_en.md).
- The check order of arch35 is: null handle → negative n → n=0 quick return → null alpha → invalid triangular storage mode → invalid stride of x → invalid stride of y → null x/y/ap → alpha pointer-location check (a Device pointer returns `ACLBLAS_STATUS_INVALID_VALUE`) → zero-alpha quick return. A null handle returns `ACLBLAS_STATUS_HANDLE_IS_NULLPTR`, and other invalid parameters return `ACLBLAS_STATUS_INVALID_VALUE`. In particular, a zero alpha cannot mask null x/y/ap when `n>0`.
- Broadcast is not supported. The caller guarantees that the Device buffer lengths are valid and that `ap` does not have harmful overlap with the input vectors.
- The API is executed asynchronously; the stream bound to the handle must be synchronized before copying the result to the Host or releasing the Device buffers.

#### Invocation Example

The following example uses upper-triangle packed storage. For the compilation and running methods, see [Compilation and Running Example](../../docs/en/develop/compile_and_run_example.md).

```cpp
#include "acl/acl.h"
#include "cann_ops_blas.h"

int main()
{
    aclInit(nullptr);
    aclrtSetDevice(0);
    aclrtStream stream;
    aclrtCreateStream(&stream);
    aclblasHandle_t handle = nullptr;
    aclblasCreate(&handle);
    aclblasSetStream(handle, stream);

    const int n = 2;
    const aclblasComplex alpha = {1.0f, 0.0f};
    aclblasComplex x[] = {{1.0f, 0.0f}, {2.0f, 0.0f}};
    aclblasComplex y[] = {{0.0f, 1.0f}, {1.0f, 0.0f}};
    aclblasComplex ap[] = {{1.0f, 0.0f}, {0.0f, 0.0f}, {1.0f, 0.0f}};
    void *xDev = nullptr, *yDev = nullptr, *apDev = nullptr;
    aclrtMalloc(&xDev, sizeof(x), ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&yDev, sizeof(y), ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&apDev, sizeof(ap), ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMemcpy(xDev, sizeof(x), x, sizeof(x), ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(yDev, sizeof(y), y, sizeof(y), ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(apDev, sizeof(ap), ap, sizeof(ap), ACL_MEMCPY_HOST_TO_DEVICE);
    aclblasChpr2(handle, ACLBLAS_UPPER, n, &alpha, static_cast<const aclblasComplex *>(xDev), 1,
                 static_cast<const aclblasComplex *>(yDev), 1, static_cast<aclblasComplex *>(apDev));
    aclrtSynchronizeStream(stream);
    aclrtMemcpy(ap, sizeof(ap), apDev, sizeof(ap), ACL_MEMCPY_DEVICE_TO_HOST);
    aclrtFree(xDev);
    aclrtFree(yDev);
    aclrtFree(apDev);
    aclblasDestroy(handle);
    aclrtDestroyStream(stream);
    aclrtResetDevice(0);
    aclFinalize();
    return 0;
}
```

#### Implementation and Testing

The implementation is located in `blas/spr2/arch35/chpr2_host.cpp` and `chpr2_kernel.cpp`. Each core processes aligned contiguous packed ranges, and each SIMT thread updates independent complex elements. Integer column positioning and 64-bit offsets support the upper/lower triangles and positive/negative strides; tail blocks use exact element access, without extra reads or writes of data outside the allocated range.

For the compilation and running methods, see `test/spr2/chpr2/arch35/README_en.md`. The accuracy is benchmarked against Netlib `cblas_chpr2`, with the real and imaginary parts judged separately by the task FLOAT32 mixed tolerance; performance is compared with the task GPU baseline by the task duration of msprof op.
