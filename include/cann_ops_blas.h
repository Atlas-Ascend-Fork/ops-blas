/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#pragma once
#ifdef __cplusplus
#include <cstdint>
#include <cstddef>
#else
#include <stdint.h>
#include <stddef.h>
#endif
#include <acl/acl.h>
#include "cann_ops_blas_common.h"

typedef struct _aclblas_handle* aclblasHandle;
typedef void (*aclblasLogCallback)(const char*);

typedef struct _aclblas_handle* aclblasHandle_t;

/** IEEE 754 binary16 storage. Host scalar pointers contain the half bit pattern. */
typedef uint16_t aclblasHalf;

/** Interleaved signed complex-int8 input for aclblasCherkEx (ACL_INT8). */
typedef struct aclblasComplex8I {
    int8_t real;
    int8_t imag;
} aclblasComplex8I;

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief Creates an ops-blas handle.
 *
 * Allocates a handle on the heap and returns it via @p handle. A 32 MiB default workspace
 * (device memory, managed by the library) is pre-allocated at creation time. The internal
 * structure is opaque to callers.
 *
 * @param handle Output parameter for the created handle (void**). *handle must be nullptr
 *               before the call; a non-null value is treated as an existing handle to
 *               prevent memory leaks.
 * @return ACLBLAS_STATUS_SUCCESS on success.
 *         ACLBLAS_STATUS_HANDLE_IS_NULLPTR if handle is null.
 *         ACLBLAS_STATUS_INVALID_VALUE if *handle is non-null.
 *         ACLBLAS_STATUS_ALLOC_FAILED if memory allocation fails.
 */
aclblasStatus_t aclblasCreate(aclblasHandle_t* handle);

/**
 * @brief Destroys an ops-blas handle.
 *
 * Synchronizes the associated stream, frees the library default workspace and handle
 * resources, and clears user workspace references without freeing user memory.
 *
 * @param handle Handle to destroy (void*).
 * @return ACLBLAS_STATUS_SUCCESS on success.
 *         ACLBLAS_STATUS_HANDLE_IS_NULLPTR if handle is null.
 *         ACLBLAS_STATUS_EXECUTION_FAILED if stream synchronization fails.
 */
aclblasStatus_t aclblasDestroy(aclblasHandle_t handle);

/**
 * @brief Sets the stream bound to a handle.
 *
 * Switching streams automatically resets to the default workspace.
 *
 * @param handle aclblas handle (void*).
 * @param stream Stream to bind; nullptr selects the default stream.
 * @return ACLBLAS_STATUS_SUCCESS on success.
 *         ACLBLAS_STATUS_HANDLE_IS_NULLPTR if handle is null.
 */
aclblasStatus_t aclblasSetStream(aclblasHandle_t handle, aclrtStream stream);

/**
 * @brief Gets the stream bound to a handle.
 * @param handle aclblas handle (void*).
 * @param stream Output parameter for the current stream.
 * @return ACLBLAS_STATUS_SUCCESS on success.
 *         ACLBLAS_STATUS_HANDLE_IS_NULLPTR if handle is null.
 *         ACLBLAS_STATUS_INVALID_VALUE if stream is null.
 */
aclblasStatus_t aclblasGetStream(aclblasHandle_t handle, aclrtStream* stream);

/**
 * @brief Sets the workspace used by a handle.
 *
 * Borrows user device memory for temporary operator storage; the library does not take
 * ownership. Supports grow-only updates: the setting is updated only when the new size is
 * larger than the current user workspace size. Both @p workspace and @p workspaceSize must
 * be valid; use aclblasSetStream() to restore the library default workspace (cuBLAS-compatible).
 *
 * @param handle aclblas handle (void*).
 * @param workspace User-allocated device memory; must not be nullptr.
 * @param workspaceSize Workspace size in bytes; must be greater than 0.
 * @return ACLBLAS_STATUS_SUCCESS on success.
 *         ACLBLAS_STATUS_HANDLE_IS_NULLPTR if handle is null.
 *         ACLBLAS_STATUS_INVALID_VALUE if workspace is null or workspaceSize is 0.
 */
aclblasStatus_t aclblasSetWorkspace(aclblasHandle_t handle, void* workspace, size_t workspaceSize);

/**
 * @brief Gets the ops-blas library version.
 *
 * The version is encoded as MAJOR * 10000 + MINOR * 100 + PATCH, e.g. 10000 for 1.0.0.
 *
 * @param handle Handle pointer; may be null.
 * @param version Output parameter for the version number.
 * @return ACLBLAS_STATUS_SUCCESS on success.
 *         ACLBLAS_STATUS_INVALID_VALUE if an argument is invalid.
 */
aclblasStatus_t aclblasGetVersion(aclblasHandle_t handle, int* version);

/**
 * @brief Configures logging for the ops-blas library.
 * @note Reserved interface: the configuration is stored but currently has no
 *       effect on the library's log output. Library logging is performed by
 *       the external logging framework (log/log.h OP_LOGx), which does not
 *       read this configuration. Do not rely on it to switch, redirect or
 *       suppress logs.
 * @param logIsOn Whether to turn logging on/off completely (non-zero = on, 0 = off).
 * @param logToStdOut Whether to write logs to standard output (non-zero = yes, 0 = no).
 * @param logToStdErr Whether to write logs to standard error (non-zero = yes, 0 = no).
 * @param logFile Log file path; no file output when null. The path string is
 *                copied internally, so the caller may release/reuse the buffer
 *                after this call returns.
 * @return ACLBLAS_STATUS_SUCCESS on success.
 */
aclblasStatus_t aclblasLoggerConfigure(int logIsOn, int logToStdOut, int logToStdErr, const char* logFile);

/**
 * @brief Sets the log callback function.
 * @note Reserved interface: the callback is stored (and readable back via
 *       aclblasGetLoggerCallback) but is currently never invoked. Library
 *       logging is performed by the external logging framework (log/log.h
 *       OP_LOGx), which does not call back into user code.
 * @param userCallback User-defined log callback function. Pass nullptr to clear
 *                     the previously installed callback.
 * @return ACLBLAS_STATUS_SUCCESS on success.
 */
aclblasStatus_t aclblasSetLoggerCallback(aclblasLogCallback userCallback);

/**
 * @brief Gets the log callback function.
 * @param userCallback Output parameter for the user-defined log callback function.
 * @return ACLBLAS_STATUS_SUCCESS on success.
 *         ACLBLAS_STATUS_INVALID_VALUE if userCallback is null.
 */
aclblasStatus_t aclblasGetLoggerCallback(aclblasLogCallback* userCallback);

aclblasStatus_t aclblasScopy_legacy(
    aclblasHandle_t handle, uint8_t* x, uint8_t* y, int64_t n, int64_t incx, int64_t incy);

aclblasStatus_t aclblasScopy(aclblasHandle_t handle, int n, const float* x, int incx, float* y, int incy);

aclblasStatus_t aclblasSspmv(
    aclblasHandle_t handle, aclblasFillMode_t uplo, int n, const float* alpha, const float* AP, const float* x,
    int incx, const float* beta, float* y, int incy);

aclblasStatus_t aclblasChpmv(
    aclblasHandle_t handle, aclblasFillMode_t uplo, int n, const aclblasComplex* alpha, const aclblasComplex* AP,
    const aclblasComplex* x, int incx, const aclblasComplex* beta, aclblasComplex* y, int incy);

aclblasStatus_t aclblasSger(
    aclblasHandle_t handle, int m, int n, const float* alpha, const float* x, int incx, const float* y, int incy,
    float* A, int lda);

aclblasStatus_t aclblasCgeru(
    aclblasHandle_t handle, int m, int n, const aclblasComplex* alpha, const aclblasComplex* x, int incx,
    const aclblasComplex* y, int incy, aclblasComplex* A, int lda);

aclblasStatus_t aclblasStrsv(
    aclblasHandle_t handle, aclblasFillMode_t uplo, aclblasOperation_t trans, aclblasDiagType_t diag, int n,
    const float* A, int lda, float* x, int incx);

aclblasStatus_t aclblasCtrsv(
    aclblasHandle_t handle, aclblasFillMode_t uplo, aclblasOperation_t trans, aclblasDiagType_t diag, int n,
    const aclblasComplex* A, int lda, aclblasComplex* x, int incx);

aclblasStatus_t aclblasSsymv(
    aclblasHandle_t handle, aclblasFillMode_t uplo, int n, const float* alpha, const float* A, int lda, const float* x,
    int incx, const float* beta, float* y, int incy);

/**
 * aclblasCsymv performs a complex symmetric matrix-vector multiply on Ascend
 * 950PR.
 * A, x, and y are Device pointers; alpha and beta may be Host or Device
 * pointers. Device scalars are read by the kernel on the handle stream. When
 * the Host must inspect a Device scalar for null-data validation or a
 * quick-return decision, the implementation copies it to Host and synchronizes
 * that stream. For n > 0, successful return means the task was enqueued; the
 * caller must synchronize the handle stream before reading or reusing y.
 * For n == 0, handle and n are checked, then the call returns success without
 * inspecting the remaining arguments.
 */
aclblasStatus_t aclblasCsymv(
    aclblasHandle_t handle, aclblasFillMode_t uplo, int n, const aclblasComplex* alpha, const aclblasComplex* A,
    int lda, const aclblasComplex* x, int incx, const aclblasComplex* beta, aclblasComplex* y, int incy);

/*! \brief Hermitian matrix-vector product (complex64, column-major).
 * A/x/y are device buffers. Supports signed strides.
 * Alpha/beta are host scalars on Ascend 950PR and host or device scalars on Atlas A2/A3.
 * Only the selected triangle is read; diagonal imaginary components are ignored.
 */
aclblasStatus_t aclblasChemv(
    aclblasHandle_t handle, aclblasFillMode_t uplo, int n, const aclblasComplex* alpha, const aclblasComplex* A,
    int lda, const aclblasComplex* x, int incx, const aclblasComplex* beta, aclblasComplex* y, int incy);

/**
 * Ssbmv computes y = alpha * A * x + beta * y for a symmetric band matrix.
 * A, x, and y are Device pointers; alpha and beta may be Host or Device
 * pointers on both architectures (issue #1896). Device scalars are resolved
 * through a readback over the handle stream before any dereference, so a
 * Device scalar adds one stream synchronization; Host scalars behave exactly
 * as before. For n == 0 the call is a legal no-op that returns success before
 * any other argument is inspected.
 */
aclblasStatus_t aclblasSsbmv(
    aclblasHandle_t handle, aclblasFillMode_t uplo, int n, int k, const float* alpha, const float* A, int lda,
    const float* x, int incx, const float* beta, float* y, int incy);

/**
 * @brief Complex single-precision symmetric band matrix-vector multiply.
 *
 * Computes y = alpha * A * x + beta * y. Mirrored elements of the symmetric
 * matrix are copied without conjugation.
 */
aclblasStatus_t aclblasCsbmv(
    aclblasHandle_t handle, aclblasFillMode_t uplo, int n, int k, const aclblasComplex* alpha, const aclblasComplex* A,
    int lda, const aclblasComplex* x, int incx, const aclblasComplex* beta, aclblasComplex* y, int incy);

aclblasStatus_t aclblasChbmv(
    aclblasHandle_t handle, aclblasFillMode_t uplo, int n, int k, const aclblasComplex* alpha, const aclblasComplex* A,
    int lda, const aclblasComplex* x, int incx, const aclblasComplex* beta, aclblasComplex* y, int incy);

aclblasStatus_t aclblasStpsv(
    aclblasHandle_t handle, aclblasFillMode_t uplo, aclblasOperation_t trans, aclblasDiagType_t diag, int n,
    const float* AP, float* x, int incx);

aclblasStatus_t aclblasCtpsv(
    aclblasHandle_t handle, aclblasFillMode_t uplo, aclblasOperation_t trans, aclblasDiagType_t diag, int n,
    const aclblasComplex* AP, aclblasComplex* x, int incx);

/*
 * Stpmv and Ctpmv use 0-based column-packed AP storage: UPPER A(i,j) is at
 * AP[i + j*(j+1)/2], and LOWER A(i,j) is at AP[i + j*(2*n-j-1)/2].
 * For n > 0, x has n logical elements and a physical span of at least
 * 1+(n-1)*|incx| elements. incx must be nonzero; for incx < 0, logical x[i]
 * is at x[(n-1-i)*|incx|].
 */
aclblasStatus_t aclblasStpmv(
    aclblasHandle_t handle, aclblasFillMode_t uplo, aclblasOperation_t trans, aclblasDiagType_t diag, int n,
    const float* AP, float* x, int incx);

aclblasStatus_t aclblasCtpmv(
    aclblasHandle_t handle, aclblasFillMode_t uplo, aclblasOperation_t trans, aclblasDiagType_t diag, int n,
    const aclblasComplex* AP, aclblasComplex* x, int incx);

// Early arch22 implementation. Prefer aclblasStpmv for new code; this interface may evolve or be removed in future
// releases.
aclblasStatus_t aclblasStpmv_legacy(
    aclblasHandle_t handle, aclblasFillMode_t uplo, aclblasOperation_t trans, aclblasDiagType_t diag, int64_t n,
    const float* aPacked, const float* x, float* y, int64_t incx);

// Early implementation with a non-standard parameter layout. Prefer aclblasStbmv for new code; this interface may
// evolve or be removed in future releases.
aclblasStatus_t aclblasStbmv_legacy(
    aclblasHandle_t handle, aclblasFillMode_t uplo, aclblasOperation_t trans, aclblasDiagType_t diag, const float* a,
    int64_t lda, const float* x, float* y, int64_t n, int64_t k, int64_t incx);

aclblasStatus_t aclblasStbmv(
    aclblasHandle_t handle, aclblasFillMode_t uplo, aclblasOperation_t trans, aclblasDiagType_t diag, int n, int k,
    const float* A, int lda, float* x, int incx);

aclblasStatus_t aclblasCtbmv(
    aclblasHandle_t handle, aclblasFillMode_t uplo, aclblasOperation_t trans, aclblasDiagType_t diag, int n, int k,
    const aclblasComplex* A, int lda, aclblasComplex* x, int incx);

aclblasStatus_t aclblasCdotu(
    aclblasHandle_t handle, int n, const aclblasComplex* x, int incx, const aclblasComplex* y, int incy,
    aclblasComplex* result);

aclblasStatus_t aclblasCdotc(
    aclblasHandle_t handle, int n, const aclblasComplex* x, int incx, const aclblasComplex* y, int incy,
    aclblasComplex* result);

aclblasStatus_t aclblasSasum(aclblasHandle_t handle, int n, const float* x, int incx, float* result);

aclblasStatus_t aclblasScasum(aclblasHandle_t handle, int n, const aclblasComplex* x, int incx, float* result);

aclblasStatus_t aclblasIsamax(aclblasHandle_t handle, int n, const float* x, int incx, int* result);
aclblasStatus_t aclblasIcamax(aclblasHandle_t handle, int n, const aclblasComplex* x, int incx, int* result);
aclblasStatus_t aclblasIsamin(aclblasHandle_t handle, int n, const float* x, int incx, int* result);
aclblasStatus_t aclblasIcamin(aclblasHandle_t handle, int n, const aclblasComplex* x, int incx, int* result);

aclblasStatus_t aclblasCsrot(
    aclblasHandle_t handle, int n, aclblasComplex* x, int incx, aclblasComplex* y, int incy, const float* c,
    const float* s);

aclblasStatus_t aclblasCrot(
    aclblasHandle_t handle, int n, aclblasComplex* x, int incx, aclblasComplex* y, int incy, const float* c,
    const aclblasComplex* s);

aclblasStatus_t aclblasComplexMatDot(
    aclblasHandle_t handle, int m, int n, const aclblasComplex* matx, const aclblasComplex* maty,
    aclblasComplex* result);

aclblasStatus_t aclblasCgemvBatched(
    aclblasHandle_t handle, aclblasOperation_t trans, int m, int n, const aclblasComplex* alpha,
    const aclblasComplex* const Aarray[], int lda, const aclblasComplex* const xarray[], int incx,
    const aclblasComplex* beta, aclblasComplex* const yarray[], int incy, int batchCount);

aclblasStatus_t aclblasCgerc(
    aclblasHandle_t handle, int m, int n, const aclblasComplex* alpha, const aclblasComplex* x, int incx,
    const aclblasComplex* y, int incy, aclblasComplex* A, int lda);

aclblasStatus_t aclblasSgemvBatched(
    aclblasHandle_t handle, aclblasOperation_t trans, int m, int n, const float* alpha, const float* const Aarray[],
    int lda, const float* const xarray[], int incx, const float* beta, float* const yarray[], int incy, int batchCount);

aclblasStatus_t aclblasHSHgemvBatched(
    aclblasHandle_t handle, aclblasOperation_t trans, int m, int n, const float* alpha, const uint16_t* const Aarray[],
    int lda, const uint16_t* const xarray[], int incx, const float* beta, uint16_t* const yarray[], int incy,
    int batchCount);

aclblasStatus_t aclblasHSSgemvBatched(
    aclblasHandle_t handle, aclblasOperation_t trans, int m, int n, const float* alpha, const uint16_t* const Aarray[],
    int lda, const uint16_t* const xarray[], int incx, const float* beta, float* const yarray[], int incy,
    int batchCount);

aclblasStatus_t aclblasTSTgemvBatched(
    aclblasHandle_t handle, aclblasOperation_t trans, int m, int n, const float* alpha, const uint16_t* const Aarray[],
    int lda, const uint16_t* const xarray[], int incx, const float* beta, uint16_t* const yarray[], int incy,
    int batchCount);

aclblasStatus_t aclblasTSSgemvBatched(
    aclblasHandle_t handle, aclblasOperation_t trans, int m, int n, const float* alpha, const uint16_t* const Aarray[],
    int lda, const uint16_t* const xarray[], int incx, const float* beta, float* const yarray[], int incy,
    int batchCount);

/**
 * Strided-batched GEMV alpha and beta are Host-memory pointers on arch35; they
 * are dereferenced on the host side for tiling computation, and a Device
 * scalar pointer is rejected with ACLBLAS_STATUS_INVALID_VALUE by the
 * pointer-location check before any dereference (issue #1993). The FP32,
 * FP16 and BF16 entries below share this contract; m == 0, n == 0 or
 * batchCount == 0 calls are legal no-ops that return success without
 * inspecting the remaining arguments.
 */
aclblasStatus_t aclblasSgemvStridedBatched(
    aclblasHandle_t handle, aclblasOperation_t trans, int m, int n, const float* alpha, const float* A, int lda,
    int64_t strideA, const float* x, int incx, int64_t stridex, const float* beta, float* y, int incy, int64_t stridey,
    int batchCount);

aclblasStatus_t aclblasHSHgemvStridedBatched(
    aclblasHandle_t handle, aclblasOperation_t trans, int m, int n, const float* alpha, const uint16_t* A, int lda,
    int64_t strideA, const uint16_t* x, int incx, int64_t stridex, const float* beta, uint16_t* y, int incy,
    int64_t stridey, int batchCount);

aclblasStatus_t aclblasHSSgemvStridedBatched(
    aclblasHandle_t handle, aclblasOperation_t trans, int m, int n, const float* alpha, const uint16_t* A, int lda,
    int64_t strideA, const uint16_t* x, int incx, int64_t stridex, const float* beta, float* y, int incy,
    int64_t stridey, int batchCount);

aclblasStatus_t aclblasTSTgemvStridedBatched(
    aclblasHandle_t handle, aclblasOperation_t trans, int m, int n, const float* alpha, const uint16_t* A, int lda,
    int64_t strideA, const uint16_t* x, int incx, int64_t stridex, const float* beta, uint16_t* y, int incy,
    int64_t stridey, int batchCount);

aclblasStatus_t aclblasTSSgemvStridedBatched(
    aclblasHandle_t handle, aclblasOperation_t trans, int m, int n, const float* alpha, const uint16_t* A, int lda,
    int64_t strideA, const uint16_t* x, int incx, int64_t stridex, const float* beta, float* y, int incy,
    int64_t stridey, int batchCount);

/**
 * @brief aclblasCcopy(...) complex vector copy on the Ascend 950 path.
 *
 * For n == 0, the call is a valid no-op and returns
 * ACLBLAS_STATUS_SUCCESS without inspecting handle, x, y, incx, or incy.
 * For n > 0, handle, x, and y must be non-null and incx/incy must be non-zero.
 * Successful non-empty calls enqueue the copy on the handle stream; synchronize
 * that stream before reading or reusing y.
 */
aclblasStatus_t aclblasCcopy(
    aclblasHandle_t handle, int n, const aclblasComplex* x, int incx, aclblasComplex* y, int incy);

aclblasStatus_t aclblasSdot(
    aclblasHandle_t handle, int n, const float* x, int incx, const float* y, int incy, float* result);

aclblasStatus_t aclblasDotEx(
    aclblasHandle_t handle, int n, const void* x, aclDataType xType, int incx, const void* y, aclDataType yType,
    int incy, void* result, aclDataType resultType, aclDataType executionType);

aclblasStatus_t aclblasSnrm2(aclblasHandle_t handle, int n, const float* x, int incx, float* result);

aclblasStatus_t aclblasScnrm2(aclblasHandle_t handle, int n, const aclblasComplex* x, int incx, float* result);

aclblasStatus_t aclblasSnrm2Ex(
    aclblasHandle_t handle, aclDataType xtype, const void* x, int64_t n, int64_t incx, void* result);

aclblasStatus_t aclblasSscal(aclblasHandle_t handle, int n, const float* alpha, float* x, int incx);

aclblasStatus_t aclblasScalex(
    aclblasHandle_t handle, int n, const void* alpha, aclDataType alphaType, void* x, aclDataType xType, int incx,
    aclDataType executionType);

aclblasStatus_t aclblasRotEx(
    aclblasHandle_t handle, int n, void* x, aclDataType xType, int incx, void* y, aclDataType yType, int incy,
    const void* c, const void* s, aclDataType csType, aclDataType executionType);
aclblasStatus_t aclblasCsscal(aclblasHandle_t handle, int n, const float* alpha, aclblasComplex* x, int incx);

aclblasStatus_t aclblasCscal(aclblasHandle_t handle, int n, const aclblasComplex* alpha, aclblasComplex* x, int incx);

aclblasStatus_t aclblasSswap(aclblasHandle_t handle, int n, float* x, int incx, float* y, int incy);

aclblasStatus_t aclblasCswap(aclblasHandle_t handle, int n, aclblasComplex* x, int incx, aclblasComplex* y, int incy);

aclblasStatus_t aclblasCaxpy(
    aclblasHandle_t handle, int n, const aclblasComplex* alpha, const aclblasComplex* x, int incx, aclblasComplex* y,
    int incy);

/**
 * Cgemv scalar pointer and completion semantics differ by architecture:
 * arch22 (Atlas A2/A3) accepts Host or Device alpha/beta; Device scalars are
 * read through the handle stream and the stream is synchronized before return.
 * arch35 (Ascend 950PR/950DT) accepts Host alpha/beta and enqueues work on the
 * handle stream; synchronize that stream before reading or reusing Device y.
 */
aclblasStatus_t aclblasCgemv(
    aclblasHandle_t handle, aclblasOperation_t trans, int m, int n, const aclblasComplex* alpha,
    const aclblasComplex* A, int lda, const aclblasComplex* x, int incx, const aclblasComplex* beta, aclblasComplex* y,
    int incy);

aclblasStatus_t aclblasStrmv(
    aclblasHandle_t handle, aclblasFillMode_t uplo, aclblasOperation_t trans, aclblasDiagType_t diag, int n,
    const float* A, int lda, float* x, int incx);

/**
 * @brief Single-precision triangular matrix-matrix multiplication.
 *
 * Computes C = alpha * op(A) * B for side=LEFT or C = alpha * B * op(A) for
 * side=RIGHT. A, B, and C are column-major; side selects the order of A
 * (m for LEFT, n for RIGHT), and uplo selects the stored triangle of A before
 * trans is applied. With diag=UNIT, A's diagonal is treated as one and is not
 * read; diag=NON_UNIT reads the stored diagonal. The result contains only the
 * logical m-by-n elements C[j*ldc+i] (i < m, j < n); padding rows are outside
 * the result.
 * When alpha is zero, A and B are not referenced and the logical output is
 * zeroed.
 */
aclblasStatus_t aclblasStrmm(
    aclblasHandle_t handle, aclblasSideMode_t side, aclblasFillMode_t uplo, aclblasOperation_t trans,
    aclblasDiagType_t diag, int m, int n, const float* alpha, const float* A, int lda, const float* B, int ldb,
    float* C, int ldc);

/**
 * @brief Single-precision complex triangular matrix-matrix multiplication.
 *
 * Computes C = alpha * op(A) * B (side=LEFT) or C = alpha * B * op(A) (side=RIGHT),
 * where op(A) is one of A, A^T or A^H. A, B, and C are column-major; side
 * selects the order of A (m for LEFT, n for RIGHT), and uplo selects the stored
 * triangle of A before trans is applied. With diag=UNIT, A's diagonal is
 * treated as one and is not read; diag=NON_UNIT reads the stored diagonal.
 * The result contains only the logical m-by-n elements C[j*ldc+i] (i < m,
 * j < n); padding rows are outside the result. B may be aliased with C for
 * in-place computation (B == C). For alpha == (0,0), A and B are not
 * referenced and the logical output is zeroed.
 */
aclblasStatus_t aclblasCtrmm(
    aclblasHandle_t handle, aclblasSideMode_t side, aclblasFillMode_t uplo, aclblasOperation_t trans,
    aclblasDiagType_t diag, int m, int n, const aclblasComplex* alpha, const aclblasComplex* A, int lda,
    const aclblasComplex* B, int ldb, aclblasComplex* C, int ldc);

/**
 * @brief Solves a single-precision real triangular matrix equation in place.
 *
 * Solves op(A) * X = alpha * B for ACLBLAS_SIDE_LEFT, or
 * X * op(A) = alpha * B for ACLBLAS_SIDE_RIGHT. side accepts
 * ACLBLAS_SIDE_LEFT or ACLBLAS_SIDE_RIGHT. A and B use column-major Device
 * storage; alpha is a Host pointer. uplo accepts ACLBLAS_UPPER or
 * ACLBLAS_LOWER and selects the stored triangle of A. trans accepts
 * ACLBLAS_OP_N, ACLBLAS_OP_T, or ACLBLAS_OP_C, selecting A, A^T, or A^H;
 * ACLBLAS_OP_C is equivalent to ACLBLAS_OP_T for real data. diag accepts
 * ACLBLAS_NON_UNIT or ACLBLAS_UNIT. With ACLBLAS_UNIT, the diagonal is
 * treated as one and is not read.
 *
 * A is order m for LEFT and order n for RIGHT. lda is the number of elements
 * between columns of A and must be at least max(1, m) for LEFT or max(1, n)
 * for RIGHT. B is an m-by-n matrix; ldb is the number of elements between
 * columns of B and must be at least max(1, m). On success, B is overwritten
 * by X. When alpha is zero, A is not referenced and B is set to zero.
 */
aclblasStatus_t aclblasStrsm(
    aclblasHandle_t handle, aclblasSideMode_t side, aclblasFillMode_t uplo, aclblasOperation_t trans,
    aclblasDiagType_t diag, int m, int n, const float* alpha, const float* A, int lda, float* B, int ldb);

/**
 * @brief Solves a single-precision complex triangular matrix equation in place.
 *
 * Solves op(A) * X = alpha * B for ACLBLAS_SIDE_LEFT, or
 * X * op(A) = alpha * B for ACLBLAS_SIDE_RIGHT. side accepts
 * ACLBLAS_SIDE_LEFT or ACLBLAS_SIDE_RIGHT. A and B use column-major Device
 * storage; alpha is a Host pointer. uplo accepts ACLBLAS_UPPER or
 * ACLBLAS_LOWER and selects the stored triangle of A. trans accepts
 * ACLBLAS_OP_N, ACLBLAS_OP_T, or ACLBLAS_OP_C, selecting A, A^T, or A^H.
 * diag accepts ACLBLAS_NON_UNIT or ACLBLAS_UNIT. With ACLBLAS_UNIT, the
 * diagonal is treated as one and is not read.
 *
 * A is order m for LEFT and order n for RIGHT. lda is the number of elements
 * between columns of A and must be at least max(1, m) for LEFT or max(1, n)
 * for RIGHT. B is an m-by-n matrix; ldb is the number of elements between
 * columns of B and must be at least max(1, m). On success, B is overwritten
 * by X. When alpha is zero, A is not referenced and B is set to zero.
 */
aclblasStatus_t aclblasCtrsm(
    aclblasHandle_t handle, aclblasSideMode_t side, aclblasFillMode_t uplo, aclblasOperation_t trans,
    aclblasDiagType_t diag, int m, int n, const aclblasComplex* alpha, const aclblasComplex* A, int lda,
    aclblasComplex* B, int ldb);

aclblasStatus_t aclblasSsymm(
    aclblasHandle_t handle, aclblasSideMode_t side, aclblasFillMode_t uplo, int m, int n, const float* alpha,
    const float* A, int lda, const float* B, int ldb, const float* beta, float* C, int ldc);

aclblasStatus_t aclblasSsyr(
    aclblasHandle_t handle, aclblasFillMode_t uplo, int n, const float* alpha, const float* x, int incx, float* A,
    int lda);

aclblasStatus_t aclblasCsyr(
    aclblasHandle_t handle, aclblasFillMode_t uplo, int n, const aclblasComplex* alpha, const aclblasComplex* x,
    int incx, aclblasComplex* A, int lda);

aclblasStatus_t aclblasCher(
    aclblasHandle_t handle, aclblasFillMode_t uplo, int n, const float* alpha, const aclblasComplex* x, int incx,
    aclblasComplex* A, int lda);

/** Hermitian rank-2 update. Host alpha; column-major A, selected triangle only.
 * Structural validation precedes n==0 / alpha==0 quick return.
 * Negative strides use the Netlib physical-base-pointer convention.
 */
aclblasStatus_t aclblasCher2(
    aclblasHandle_t handle, aclblasFillMode_t uplo, int n, const aclblasComplex* alpha, const aclblasComplex* x,
    int incx, const aclblasComplex* y, int incy, aclblasComplex* A, int lda);

/**
 * Ssyr2 scalar pointer semantics differ by architecture: arch22 (Atlas A2/A3)
 * accepts Host or Device alpha, and Device alpha is read through the handle
 * stream with a synchronize before return; arch35 (Ascend 950PR/950DT) accepts
 * Host alpha only, and a Device alpha pointer is rejected with
 * ACLBLAS_STATUS_INVALID_VALUE before any dereference.
 */
aclblasStatus_t aclblasSsyr2(
    aclblasHandle_t handle, aclblasFillMode_t uplo, int n, const float* alpha, const float* x, int incx, const float* y,
    int incy, float* A, int lda);

aclblasStatus_t aclblasCsyr2(
    aclblasHandle_t handle, aclblasFillMode_t uplo, int n, const aclblasComplex* alpha, const aclblasComplex* x,
    int incx, const aclblasComplex* y, int incy, aclblasComplex* A, int lda);

aclblasStatus_t aclblasSspr(
    aclblasHandle_t handle, aclblasFillMode_t uplo, int n, const float* alpha, const float* x, int incx, float* ap);

/**
 * Sspr2 alpha is a Host-memory pointer on both architectures; it is
 * dereferenced directly on the host side. A Device alpha pointer is rejected
 * with ACLBLAS_STATUS_INVALID_VALUE by the pointer-location check before any
 * dereference (arch22 Atlas A2/A3 and arch35 Ascend 950PR/950DT alike).
 */
aclblasStatus_t aclblasSspr2(
    aclblasHandle_t handle, aclblasFillMode_t uplo, int n, const float* alpha, const float* x, int incx, const float* y,
    int incy, float* ap);

aclblasStatus_t aclblasChpr(
    aclblasHandle_t handle, aclblasFillMode_t uplo, int n, const float* alpha, const aclblasComplex* x, int incx,
    aclblasComplex* ap);

/**
 * Chpr2 alpha is a Host-memory pointer on arch35; it is dereferenced directly
 * on the host side, and on non-empty calls (n > 0) a Device alpha pointer is
 * rejected with ACLBLAS_STATUS_INVALID_VALUE by the pointer-location check
 * before any dereference (issue #1992). n == 0 is a legal no-op that returns
 * success without inspecting alpha. On arch22 the alpha pointer may be Host or
 * Device memory; a Device scalar is read by the kernel on the handle stream,
 * and the caller should keep the scalar valid until the computation completes.
 */
aclblasStatus_t aclblasChpr2(
    aclblasHandle_t handle, aclblasFillMode_t uplo, int n, const aclblasComplex* alpha, const aclblasComplex* x,
    int incx, const aclblasComplex* y, int incy, aclblasComplex* ap);

aclblasStatus_t aclblasCtrmv(
    aclblasHandle_t handle, aclblasFillMode_t uplo, aclblasOperation_t trans, aclblasDiagType_t diag, int n,
    const aclblasComplex* A, int lda, aclblasComplex* x, int incx);

/**
 * Sgbmv computes y = alpha * op(A) * x + beta * y for a general banded matrix.
 * A, x, and y are Device pointers; alpha and beta may be Host or Device
 * pointers on both architectures (issue #1897). Device scalars are resolved
 * through a readback over the handle stream before any dereference, so a
 * Device scalar adds one stream synchronization; Host scalars behave exactly
 * as before. For m == 0 or n == 0 the call is a legal no-op that returns
 * success without inspecting the remaining arguments.
 */
aclblasStatus_t aclblasSgbmv(
    aclblasHandle_t handle, aclblasOperation_t trans, int m, int n, int kl, int ku, const float* alpha, const float* A,
    int lda, const float* x, int incx, const float* beta, float* y, int incy);

aclblasStatus_t aclblasCgbmv(
    aclblasHandle_t handle, aclblasOperation_t trans, int m, int n, int kl, int ku, const aclblasComplex* alpha,
    const aclblasComplex* A, int lda, const aclblasComplex* x, int incx, const aclblasComplex* beta, aclblasComplex* y,
    int incy);

aclblasStatus_t aclblasStpttr(
    aclblasHandle_t handle, aclblasFillMode_t uplo, int n, const float* AP, float* A, int lda);

aclblasStatus_t aclblasCtpttr(
    aclblasHandle_t handle, aclblasFillMode_t uplo, int n, const aclblasComplex* AP, aclblasComplex* A, int lda);

aclblasStatus_t aclblasStrttp(
    aclblasHandle_t handle, aclblasFillMode_t uplo, int n, const float* A, int lda, float* AP);

/**
 * @brief 将三角矩阵转换为紧凑向量（Triangular matrix to packed format，复数单精度）。
 *
 * 将上三角或下三角矩阵 A 按列主序（column-major）打包到一维数组 AP 中。
 * 该函数为 BLAS 标准例程 CTRTTP 的 CANN 封装。
 *
 * @param[in]  handle   aclBLAS 句柄。
 * @param[in]  uplo     指定使用 A 的上三角（ACLBLAS_UPPER）或下三角（ACLBLAS_LOWER）。
 *                      仅访问对应的三角部分，另一三角部分不被读取。
 * @param[in]  n        矩阵 A 的阶数，n >= 0。
 * @param[in]  A        输入三角矩阵，维度为 lda x n（列主序）。
 *                      当 uplo == ACLBLAS_UPPER 时仅访问 A[i + j*lda] (i <= j)；
 *                      当 uplo == ACLBLAS_LOWER 时仅访问 A[i + j*lda] (i >= j)。
 * @param[in]  lda      矩阵 A 的主维度，lda >= max(1, n)。
 * @param[out] AP       输出打包后的向量，长度为 n*(n+1)/2。
 *                      当 uplo == ACLBLAS_UPPER 时按列依次存放上三角元素；
 *                      当 uplo == ACLBLAS_LOWER 时按列存放下三角元素。
 *
 * @return aclblasStatus_t 状态码：
 *         - ACLBLAS_STATUS_SUCCESS            成功（n == 0 且参数校验通过时不下发 kernel）；
 *         - ACLBLAS_STATUS_HANDLE_IS_NULLPTR  handle 为空；
 *         - ACLBLAS_STATUS_NOT_INITIALIZED    handle 未初始化；
 *         - ACLBLAS_STATUS_INVALID_VALUE      n < 0、uplo 非法、lda < max(1, n)，
 *                                            或 n > 0 时 A/AP 为空；
 *         - ACLBLAS_STATUS_EXECUTION_FAILED   设备端执行失败。
 *
 * @note 参数校验语义与顺序在所有架构（arch22/arch35）上一致：
 *       handle → n → uplo → lda → n == 0 快速返回 → A → AP。
 *       uplo 仅接受 ACLBLAS_UPPER 或 ACLBLAS_LOWER，非法枚举统一返回
 *       ACLBLAS_STATUS_INVALID_VALUE（与 cuBLAS cublasCtrttp 一致）。
 *       lda 始终要求 >= max(1, n)：n == 0 时也要求 lda >= 1，lda == 0 返回
 *       ACLBLAS_STATUS_INVALID_VALUE。n == 0 且 lda >= 1 时为合法 no-op，
 *       不再校验 A/AP（二者可为 nullptr），不访问二者也不下发 kernel。
 *
 * @note 复数类型为 aclblasComplex（与库内其他复数例程保持一致，例如 aclblasCgemm）。
 * @note aclblasCtrttp() 为异步下发接口，调用方须在使用结果前同步绑定的 stream。
 * @see aclblasStrttp
 */

aclblasStatus_t aclblasCtrttp(
    aclblasHandle_t handle, aclblasFillMode_t uplo, int n, const aclblasComplex* A, int lda, aclblasComplex* AP);

aclblasStatus_t aclblasSrotm(aclblasHandle_t handle, int n, float* x, int incx, float* y, int incy, const float* param);

aclblasStatus_t aclblasSrot(
    aclblasHandle_t handle, int n, float* x, int incx, float* y, int incy, const float* c, const float* s);

aclblasStatus_t aclblasCrotg(aclblasHandle_t handle, aclblasComplex* a, aclblasComplex* b, float* c, aclblasComplex* s);

aclblasStatus_t aclblasSrotg(aclblasHandle_t handle, float* a, float* b, float* c, float* s);

aclblasStatus_t aclblasSrotmg(aclblasHandle_t handle, float* d1, float* d2, float* x1, const float* y1, float* param);

aclblasStatus_t aclblasSgemv(
    aclblasHandle_t handle, aclblasOperation_t trans, int m, int n, const float* alpha, const float* A, int lda,
    const float* x, int incx, const float* beta, float* y, int incy);

aclblasStatus_t aclblasSaxpy(aclblasHandle_t handle, int n, const float* alpha, float* x, int incx, float* y, int incy);

aclblasStatus_t aclblasAxpyEx(
    aclblasHandle_t handle, int n, const void* alpha, aclDataType alphaType, const void* x, aclDataType xType, int incx,
    void* y, aclDataType yType, int incy, aclDataType executionType);

aclblasStatus_t aclblasSgeqrfBatched(
    aclblasHandle_t handle, int m, int n, float* const Aarray[], int lda, float* const TauArray[], int* info,
    int batchSize);

aclblasStatus_t aclblasSgetrfBatched(
    aclblasHandle_t handle, int n, float* const Aarray[], int lda, int* PivotArray, int* infoArray, int batchSize);
aclblasStatus_t aclblasCgetrfBatched(
    aclblasHandle_t handle, int n, aclblasComplex* const Aarray[], int lda, int* PivotArray, int* infoArray,
    int batchSize);
aclblasStatus_t aclblasSgelsBatched(
    aclblasHandle_t handle, aclblasOperation_t trans, int m, int n, int nrhs, float* const Aarray[], int lda,
    float* const Carray[], int ldc, int* devInfo, int batchSize);

aclblasStatus_t aclblasSgemm(
    aclblasHandle_t handle, aclblasOperation_t transa, aclblasOperation_t transb, int m, int n, int k,
    const float* alpha, const float* A, int lda, const float* B, int ldb, const float* beta, float* C, int ldc);

aclblasStatus_t aclblasCgemm(
    aclblasHandle_t handle, aclblasOperation_t transa, aclblasOperation_t transb, int m, int n, int k,
    const aclblasComplex* alpha, const aclblasComplex* A, int lda, const aclblasComplex* B, int ldb,
    const aclblasComplex* beta, aclblasComplex* C, int ldc);

aclblasStatus_t aclblasCgemm3m(
    aclblasHandle_t handle, aclblasOperation_t transa, aclblasOperation_t transb, int m, int n, int k,
    const aclblasComplex* alpha, const aclblasComplex* A, int lda, const aclblasComplex* B, int ldb,
    const aclblasComplex* beta, aclblasComplex* C, int ldc);

aclblasStatus_t aclblasHgemm(
    aclblasHandle_t handle, aclblasOperation_t transa, aclblasOperation_t transb, int m, int n, int k,
    const aclblasHalf* alpha, const aclblasHalf* A, int lda, const aclblasHalf* B, int ldb, const aclblasHalf* beta,
    aclblasHalf* C, int ldc);

aclblasStatus_t aclblasChemm(
    aclblasHandle_t handle, aclblasSideMode_t side, aclblasFillMode_t uplo, int64_t m, int64_t n,
    const aclblasComplex* alpha, const aclblasComplex* A, int64_t lda, const aclblasComplex* B, int64_t ldb,
    const aclblasComplex* beta, aclblasComplex* C, int64_t ldc);

aclblasStatus_t aclblasGemmBatchedEx(
    aclblasHandle_t handle, aclblasOperation_t transa, aclblasOperation_t transb, int m, int n, int k,
    const void* alpha, const void* const Aarray[], aclDataType Atype, int lda, const void* const Barray[],
    aclDataType Btype, int ldb, const void* beta, void* const Carray[], aclDataType Ctype, int ldc, int batchCount,
    aclblasComputeType_t computeType, aclblasGemmAlgo_t algo);

aclblasStatus_t aclblasGemmStridedBatchedEx(
    aclblasHandle_t handle, aclblasOperation_t transa, aclblasOperation_t transb, int m, int n, int k,
    const void* alpha, const void* A, aclDataType Atype, int lda, int64_t strideA, const void* B, aclDataType Btype,
    int ldb, int64_t strideB, const void* beta, void* C, aclDataType Ctype, int ldc, int64_t strideC, int batchCount,
    aclblasComputeType_t computeType, aclblasGemmAlgo_t algo);

aclblasStatus_t aclblasSgemmBatched(
    aclblasHandle_t handle, aclblasOperation_t transa, aclblasOperation_t transb, int m, int n, int k,
    const float* alpha, const float* const Aarray[], int lda, const float* const Barray[], int ldb, const float* beta,
    float* const Carray[], int ldc, int batchCount);

aclblasStatus_t aclblasCgemmBatched(
    aclblasHandle_t handle, aclblasOperation_t transa, aclblasOperation_t transb, int m, int n, int k,
    const aclblasComplex* alpha, const aclblasComplex* const Aarray[], int lda, const aclblasComplex* const Barray[],
    int ldb, const aclblasComplex* beta, aclblasComplex* const Carray[], int ldc, int batchCount);

aclblasStatus_t aclblasHgemmBatched(
    aclblasHandle_t handle, aclblasOperation_t transa, aclblasOperation_t transb, int m, int n, int k,
    const aclblasHalf* alpha, const aclblasHalf* const Aarray[], int lda, const aclblasHalf* const Barray[], int ldb,
    const aclblasHalf* beta, aclblasHalf* const Carray[], int ldc, int batchCount);

aclblasStatus_t aclblasSgetriBatched(
    aclblasHandle_t handle, int n, const float* const Aarray[], int lda, const int* PivotArray, float* const Carray[],
    int ldc, int* infoArray, int batchSize);

aclblasStatus_t aclblasCgetriBatched(
    aclblasHandle_t handle, int n, const aclblasComplex* const Aarray[], int lda, const int* PivotArray,
    aclblasComplex* const Carray[], int ldc, int* infoArray, int batchSize);

aclblasStatus_t aclblasSmatinvBatched(
    aclblasHandle_t handle, int n, const float* const A[], int lda, float* const Ainv[], int lda_inv, int* info,
    int batchSize);

aclblasStatus_t aclblasGemmEx(
    aclblasHandle_t handle, aclblasOperation_t transA, aclblasOperation_t transB, int m, int n, int k,
    const void* alpha, const void* A, aclDataType Atype, int lda, const void* B, aclDataType Btype, int ldb,
    const void* beta, void* C, aclDataType Ctype, int ldc, aclblasComputeType_t computeType, aclblasGemmAlgo_t algo);

aclblasStatus_t aclblasSgemmEx(
    aclblasHandle_t handle, aclblasOperation_t transA, aclblasOperation_t transB, int m, int n, int k,
    const float* alpha, const void* A, aclDataType Atype, int lda, const void* B, aclDataType Btype, int ldb,
    const float* beta, void* C, aclDataType Ctype, int ldc);

aclblasStatus_t aclblasCgemmEx(
    aclblasHandle_t handle, aclblasOperation_t transA, aclblasOperation_t transB, int m, int n, int k,
    const aclblasComplex* alpha, const void* A, aclDataType Atype, int lda, const void* B, aclDataType Btype, int ldb,
    const aclblasComplex* beta, void* C, aclDataType Ctype, int ldc);

aclblasStatus_t aclblasSgemmGroupedBatched(
    aclblasHandle_t handle, int groupCount, const aclblasOperation_t* transaArray,
    const aclblasOperation_t* transbArray, const int* mArray, const int* nArray, const int* kArray,
    const float* alphaArray, const float* const* Aarray, const int* ldaArray, const float* const* Barray,
    const int* ldbArray, const float* betaArray, float* const* Carray, const int* ldcArray, const int* groupSizeArray);

aclblasStatus_t aclblasSgetrsBatched(
    aclblasHandle_t handle, aclblasOperation_t trans, int n, int nrhs, const float* const Aarray[], int lda,
    const int* devIpiv, float* const Barray[], int ldb, int* info, int batchCount);

/**
 * @brief Executes grouped batched GEMM with per-group shapes and scaling values.
 *
 * On Atlas A2/A3 (arch22), nonempty work is enqueued asynchronously on the
 * handle stream; callers must synchronize that stream before reading C or
 * releasing the matrix inputs. Device alphaArray and betaArray are supported.
 * On Ascend 950PR/950DT (arch35), the entry point synchronizes the handle
 * stream after kernel submission, so successful return means this call has
 * completed. Alpha and beta arrays are read from Host on arch35.
 */
aclblasStatus_t aclblasGemmGroupedBatchedEx(
    aclblasHandle_t handle, const aclblasOperation_t transaArray[], const aclblasOperation_t transbArray[],
    const int mArray[], const int nArray[], const int kArray[], const void* alphaArray, const void* const Aarray[],
    aclDataType Atype, const int ldaArray[], const void* const Barray[], aclDataType Btype, const int ldbArray[],
    const void* betaArray, void* const Carray[], aclDataType Ctype, const int ldcArray[], int groupCount,
    const int groupSize[], aclblasComputeType_t computeType);

aclblasStatus_t aclblasStbsv(
    aclblasHandle_t handle, aclblasFillMode_t uplo, aclblasOperation_t trans, aclblasDiagType_t diag, int n, int k,
    const float* A, int lda, float* x, int incx);

aclblasStatus_t aclblasCtbsv(
    aclblasHandle_t handle, aclblasFillMode_t uplo, aclblasOperation_t trans, aclblasDiagType_t diag, int n, int k,
    const aclblasComplex* A, int lda, aclblasComplex* x, int incx);

aclblasStatus_t aclblasSdgmm(
    aclblasHandle_t handle, aclblasSideMode_t mode, int m, int n, const float* A, int lda, const float* x, int incx,
    float* C, int ldc);

aclblasStatus_t aclblasCdgmm(
    aclblasHandle_t handle, aclblasSideMode_t mode, int m, int n, const aclblasComplex* A, int lda,
    const aclblasComplex* x, int incx, aclblasComplex* C, int ldc);

aclblasStatus_t aclblasSgeam(
    aclblasHandle_t handle, aclblasOperation_t transa, aclblasOperation_t transb, int m, int n, const float* alpha,
    const float* A, int lda, const float* beta, const float* B, int ldb, float* C, int ldc);

aclblasStatus_t aclblasCgeam(
    aclblasHandle_t handle, aclblasOperation_t transa, aclblasOperation_t transb, int m, int n,
    const aclblasComplex* alpha, const aclblasComplex* A, int lda, const aclblasComplex* beta, const aclblasComplex* B,
    int ldb, aclblasComplex* C, int ldc);

aclblasStatus_t aclblasSgemm3m(
    aclblasHandle_t handle, aclblasOperation_t transA, aclblasOperation_t transB, int m, int n, int k,
    const float* alpha, const float* A, int lda, const float* B, int ldb, const float* beta, float* C, int ldc);

aclblasStatus_t aclblasSsyrk(
    aclblasHandle_t handle, aclblasFillMode_t uplo, aclblasOperation_t trans, int n, int k, const float* alpha,
    const float* A, int lda, const float* beta, float* C, int ldc);

aclblasStatus_t aclblasSsyr2k(
    aclblasHandle_t handle, aclblasFillMode_t uplo, aclblasOperation_t trans, int n, int k, const float* alpha,
    const float* A, int lda, const float* B, int ldb, const float* beta, float* C, int ldc);

aclblasStatus_t aclblasCsyr2k(
    aclblasHandle_t handle, aclblasFillMode_t uplo, aclblasOperation_t trans, int n, int k, const aclblasComplex* alpha,
    const aclblasComplex* A, int lda, const aclblasComplex* B, int ldb, const aclblasComplex* beta, aclblasComplex* C,
    int ldc);

aclblasStatus_t aclblasStrsmBatched(
    aclblasHandle_t handle, aclblasSideMode_t side, aclblasFillMode_t uplo, aclblasOperation_t trans,
    aclblasDiagType_t diag, int m, int n, const float* alpha, const float* const A[], int lda, float* const B[],
    int ldb, int batchCount);

/**
 * @brief Batched complex64 triangular solve, column-major, B overwritten by X.
 * LEFT: op(A) X = alpha B. RIGHT: X op(A) = alpha B.
 * A/B are device pointer arrays. arch35 uses Host alpha; arch22 accepts Host/Device alpha.
 * On arch22, nonempty matrices enqueue a Device alpha D2H copy on the handle
 * stream, then synchronize that stream before reading the scalar on Host.
 * Earlier writes on that stream are ordered; alpha values are not cached.
 * Solve kernels are then enqueued asynchronously on the same stream.
 * The caller must synchronize that stream before accessing matrix results.
 * Only the selected triangle is read. Unit diagonals are never read.
 * A is not accessed for zero alpha. B batches must not overlap.
 * Each B batch is overwritten at its input address; rows m..ldb-1 are unchanged.
 * For nonempty matrices, lda >= max(1, LEFT ? m : n), ldb >= max(1, m).
 * batchCount must be positive. Negative dimensions/leading dimensions are invalid.
 * Zero m/n returns success after checking modes, nonnegative m/n/lda/ldb,
 * positive batchCount and non-null alpha. A/B may be null and nonnegative
 * lda/ldb may be below active bounds. The call does not read alpha values,
 * pointer arrays or matrices, and does not synchronize the stream.
 * For zero alpha, A may be null; logical B is cleared without reading old B.
 * An insufficient user-owned workspace is preserved and uses the vector fallback.
 * Ascend 950PR implementation requires asc-devkit >= 9.1.
 */
aclblasStatus_t aclblasCtrsmBatched(
    aclblasHandle_t handle, aclblasSideMode_t side, aclblasFillMode_t uplo, aclblasOperation_t trans,
    aclblasDiagType_t diag, int m, int n, const aclblasComplex* alpha, const aclblasComplex* const A[], int lda,
    aclblasComplex* const B[], int ldb, int batchCount);

aclblasStatus_t aclblasSgemmStridedBatched(
    aclblasHandle_t handle, aclblasOperation_t transA, aclblasOperation_t transB, int m, int n, int k,
    const float* alpha, const float* A, int lda, int64_t strideA, const float* B, int ldb, int64_t strideB,
    const float* beta, float* C, int ldc, int64_t strideC, int batchCount);

/** Column-major binary16 strided-batch GEMM; host scalars, FP32 accumulation.
 * Strides are nonnegative element offsets. Input batches may share storage;
 * For nonempty outputs with batchCount > 1, strideC must be at least
 * (n - 1) * ldc + m; overlapping output spans return INVALID_VALUE.
 * beta=0 does not read old C.
 */
aclblasStatus_t aclblasHgemmStridedBatched(
    aclblasHandle_t handle, aclblasOperation_t transa, aclblasOperation_t transb, int m, int n, int k,
    const aclblasHalf* alpha, const aclblasHalf* A, int lda, int64_t strideA, const aclblasHalf* B, int ldb,
    int64_t strideB, const aclblasHalf* beta, aclblasHalf* C, int ldc, int64_t strideC, int batchCount);

aclblasStatus_t aclblasCgemm3mStridedBatched(
    aclblasHandle_t handle, aclblasOperation_t transa, aclblasOperation_t transb, int m, int n, int k,
    const aclblasComplex* alpha, const aclblasComplex* A, int lda, int64_t strideA, const aclblasComplex* B, int ldb,
    int64_t strideB, const aclblasComplex* beta, aclblasComplex* C, int ldc, int64_t strideC, int batchCount);

aclblasStatus_t aclblasCgemmStridedBatched(
    aclblasHandle_t handle, aclblasOperation_t transA, aclblasOperation_t transB, int m, int n, int k,
    const aclblasComplex* alpha, const aclblasComplex* A, int lda, int64_t strideA, const aclblasComplex* B, int ldb,
    int64_t strideB, const aclblasComplex* beta, aclblasComplex* C, int ldc, int64_t strideC, int batchCount);

aclblasStatus_t aclblasSsyrkx(
    aclblasHandle_t handle, aclblasFillMode_t uplo, aclblasOperation_t trans, int n, int k, const float* alpha,
    const float* A, int lda, const float* B, int ldb, const float* beta, float* C, int ldc);

/** Column-major complex symmetric rank-k cross update of the selected triangle.
 * OP_C is equivalent to OP_T (no conjugation). The alpha/beta scalars passed to
 * aclblasCsyrkx() may be Host or Device pointers on both Atlas A2/A3 and
 * Ascend 950PR/950DT; the pointer location is auto-detected, and Device
 * scalars are copied to Host with the handle stream synchronized before the
 * call returns.
 */
aclblasStatus_t aclblasCsyrkx(
    aclblasHandle_t handle, aclblasFillMode_t uplo, aclblasOperation_t trans, int n, int k, const aclblasComplex* alpha,
    const aclblasComplex* A, int lda, const aclblasComplex* B, int ldb, const aclblasComplex* beta, aclblasComplex* C,
    int ldc);

aclblasStatus_t aclblasCherk(
    aclblasHandle_t handle, aclblasFillMode_t uplo, aclblasOperation_t trans, int n, int k, const float* alpha,
    const aclblasComplex* A, int lda, const float* beta, aclblasComplex* C, int ldc);

/** Hermitian rank-k update of a complex64 triangle using complex64 or packed complex-int8 A. */
aclblasStatus_t aclblasCherkEx(
    aclblasHandle_t handle, aclblasFillMode_t uplo, aclblasOperation_t trans, int n, int k, const float* alpha,
    const void* A, aclDataType Atype, int lda, const float* beta, aclblasComplex* C, aclDataType Ctype, int ldc);

aclblasStatus_t aclblasCherk3mEx(
    aclblasHandle_t handle, aclblasFillMode_t uplo, aclblasOperation_t trans, int n, int k, const float* alpha,
    const void* A, aclDataType Atype, int lda, const float* beta, aclblasComplex* C, aclDataType Ctype, int ldc);

aclblasStatus_t aclblasCher2k(
    aclblasHandle_t handle, aclblasFillMode_t uplo, aclblasOperation_t trans, int n, int k, const aclblasComplex* alpha,
    const aclblasComplex* A, int lda, const aclblasComplex* B, int ldb, const float* beta, aclblasComplex* C, int ldc);

aclblasStatus_t aclblasCherkx(
    aclblasHandle_t handle, aclblasFillMode_t uplo, aclblasOperation_t trans, int n, int k, const aclblasComplex* alpha,
    const aclblasComplex* A, int lda, const aclblasComplex* B, int ldb, const float* beta, aclblasComplex* C, int ldc);

aclblasStatus_t aclblasCsyrk(
    aclblasHandle_t handle, aclblasFillMode_t uplo, aclblasOperation_t trans, int n, int k, const aclblasComplex* alpha,
    const aclblasComplex* A, int lda, const aclblasComplex* beta, aclblasComplex* C, int ldc);

aclblasStatus_t aclblasCsyrkEx(
    aclblasHandle_t handle, aclblasFillMode_t uplo, aclblasOperation_t trans, int n, int k, const aclblasComplex* alpha,
    const void* A, aclDataType Atype, int lda, const aclblasComplex* beta, aclblasComplex* C, aclDataType Ctype,
    int ldc);

/** Column-major complex symmetric rank-k update using a 3M product.
 * A may be COMPLEX64 or packed complex-int8. OP_C is equivalent to OP_T.
 */
aclblasStatus_t aclblasCsyrk3mEx(
    aclblasHandle_t handle, aclblasFillMode_t uplo, aclblasOperation_t trans, int n, int k, const aclblasComplex* alpha,
    const void* A, aclDataType Atype, int lda, const aclblasComplex* beta, aclblasComplex* C, aclDataType Ctype,
    int ldc);

aclblasStatus_t aclblasCsymm(
    aclblasHandle_t handle, aclblasSideMode_t side, aclblasFillMode_t uplo, int m, int n, const aclblasComplex* alpha,
    const aclblasComplex* A, int lda, const aclblasComplex* B, int ldb, const aclblasComplex* beta, aclblasComplex* C,
    int ldc);

#ifdef __cplusplus
}
#endif
