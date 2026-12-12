# Tpttr

[简体中文](README.md)

## Overview

Tpttr expands a triangular matrix from LAPACK packed storage into a full, column-major matrix.
It copies elements as stored, without transposing or conjugating them.
Only the triangle selected by `uplo` is written. The other triangle and column padding retain their original values.

```text
A[triangular] = unpack(AP)
```

| Interface | Operation |
| --- | --- |
| `aclblasStpttr` | Unpacks a single-precision real triangular matrix. |
| `aclblasCtpttr` | Unpacks a single-precision complex triangular matrix. |

## Interfaces

### aclblasStpttr

#### Supported products

- Ascend 950PR and 950DT
- Atlas A3 training and inference products
- Atlas A2 training and inference products

#### Function prototype

```cpp
aclblasStatus_t aclblasStpttr(aclblasHandle_t handle, aclblasFillMode_t uplo, int n, const float* AP, float* A, int lda)
```

#### Parameters

| Parameter | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` | Input | `aclblasHandle_t` | Host-side ops-blas context handle with the execution stream. |
| `uplo` | Input | `aclblasFillMode_t` | Host-side triangle selector. Use `ACLBLAS_UPPER` (121) or `ACLBLAS_LOWER` (122). |
| `n` | Input | `int` | Nonnegative matrix order on the host. For `n = 0`, the call returns success after validating `handle`, `uplo`, and `lda`. |
| `AP` | Input | `const float*` | Packed device array of `n * (n + 1) / 2` elements. |
| `A` | Input/output | `float*` | Device matrix with storage dimensions `lda × n`. The unselected triangle retains its original values. |
| `lda` | Input | `int` | Leading dimension of `A` on the host. It must be at least `max(1, n)`. |

#### Constraints

- `n >= 0`.
- `lda >= max(1, n)`, including when `n = 0`. The combination `n = 0, lda = 0` returns `ACLBLAS_STATUS_INVALID_VALUE`.
- `uplo` must be `ACLBLAS_UPPER` or `ACLBLAS_LOWER`.

#### Example

Use the [aclblasStpttr example](README.md#调用示例) with the [build and run guide](../../docs/zh/develop/compile_and_run_example.md).

### aclblasCtpttr

#### Supported products

| Product | Support |
| --- | --- |
| Atlas A2/A3 | arch22 |
| Ascend 950PR | Supported |
| Ascend 950DT | Supported |

#### Function prototype

```cpp
aclblasStatus_t aclblasCtpttr(
    aclblasHandle_t handle,
    aclblasFillMode_t uplo,
    const int n,
    const aclblasComplex* AP,
    aclblasComplex* A,
    const int lda);
```

The function unpacks the single-precision complex array `AP` by column into the column-major matrix `A` with leading dimension `lda`.

- `ACLBLAS_UPPER` writes from row 0 through the diagonal in each column.
- `ACLBLAS_LOWER` writes from the diagonal through the last row in each column.

The other triangle and column padding retain their original values.

#### Constraints

- `uplo` must be `ACLBLAS_UPPER` or `ACLBLAS_LOWER`.
- The matrix order `n` must be nonnegative. For `n > 0`, `lda >= n`, `AP` must contain at least `n * (n + 1) / 2` complex elements, and `A` must hold at least `lda * n` complex elements.
- `AP` and `A` must occupy disjoint regions of device memory.
- Execution is asynchronous on the stream bound to `handle`. Wait for that stream to complete before reading `A`.

| Architecture | Behavior for `n = 0` | Status for an unsupported `uplo` |
| --- | --- | --- |
| arch22 (Atlas A2/A3) | Returns success after validating `handle` and `uplo`. AP and A may be null, and `lda` has no lower bound. | `ACLBLAS_STATUS_INVALID_ENUM` |
| arch35 (Ascend 950PR/950DT) | Returns success after validating `handle` and `uplo` and checking `lda >= 1`. | `ACLBLAS_STATUS_INVALID_VALUE` |

Accuracy is bitwise exact. Both components of each copied complex value keep their input bit patterns, including NaNs, signed infinities, and signed zeros.
