# GemvStridedBatched

## Operation

Each call computes `y = alpha * op(A) * x + beta * y` for `batchCount` independent matrix-vector pairs. For batch `b`, the starting addresses are `A + b * strideA`, `x + b * stridex` and `y + b * stridey`. All strides are measured in elements of the corresponding array. Matrix element `A(i,j)` is stored at offset `i + j * lda`.

- With `ACLBLAS_OP_N`, each of the `m` outputs is the scaled dot product of a row of A with the `n` elements of x, plus the scaled original output.
- With `ACLBLAS_OP_T` or `ACLBLAS_OP_C`, each of the `n` outputs uses a column of A and the `m` elements of x. The two operations are equivalent for these real-valued interfaces.
- Within a vector of logical length `L`, logical element `k` is at offset `k * inc` for a positive increment, or `(L - 1 - k) * abs(inc)` for a negative increment.

### Interfaces and supported products

| Interface | A and x | y | Computation, alpha and beta |
| --- | --- | --- | --- |
| aclblasSgemvStridedBatched | FP32 | FP32 | FP32 |
| aclblasHSHgemvStridedBatched | FP16 | FP16 | FP32 |
| aclblasHSSgemvStridedBatched | FP16 | FP32 | FP32 |
| aclblasTSTgemvStridedBatched | BF16 | BF16 | FP32 |
| aclblasTSSgemvStridedBatched | BF16 | FP32 | FP32 |

All five interfaces support Ascend 950PR / 950DT and the Atlas A2 and A3 training and inference series. FP16 and BF16 buffers use `uint16_t` storage. Outputs with these types are converted from FP32 after accumulation.

### arch22 transpose panel selection

For a real transpose, each output is the dot product of one matrix column with x. The host validates increments and batch strides. The following paths use a tightly packed column-major matrix (`lda == m`), `alpha = 1` and `beta = 0`.

| Panel | Dispatch conditions | Buffer and scheduling details |
| --- | --- | --- |
| Short FP16 columns, FP16 output | 1–16 rows, 1–128 columns, input increment 2–8, contiguous output, at least as many batches as available vector cores | Each column is padded to 16 FP16 elements (one 32-byte DMA block). Cores take whole batches in round-robin order. |
| Sparse BF16 input, FP32 output | 49–64 rows, input increment 32–64, output increment 32–128. Each group covers up to 16 columns, with at most one group per available vector core. | Columns are padded to 64 BF16 elements for a 64-lane FP32 reduction. The input window holds at most 4,033 BF16 elements. Only valid outputs are written. |
| Reverse BF16 dot product | 17–32 rows, 1–3 contiguous columns, both vector increments equal to −1 | Each column occupies two 32-byte DMA blocks. Cores cycle through batches, reduce the actual rows and write valid columns. |
| Folded long dot product | A contiguous 1,024-row input uses eight dot products per group. A 2,048-row input with increment −2 uses four. | Each group holds 8,192 FP32 multiplicands. The two layouts use double buffers of 24 and 12 columns respectively, with separate event schedules and launch entry points. |

### arch22 batch scheduling for transposed FP32 dot products

Two paths use compact matrices with 511 rows. Eight columns make a group, padded to 4,096 FP32 elements. The tail reduction gathers partial sums that spill into adjacent 64-element blocks.

- With input increment 2, output increment 3 and `alpha = beta = 1`, each unified buffer (UB) slot holds four groups for 25–32 columns. The matrix base must be 32-byte aligned. The number of active cores is the smaller of the available core count and the batch count. A core handles consecutive whole batches, alternating UB slots when it has several batches. Each of the three arrays can have its own inter-batch padding.
- For 31 columns, input increment −127, output increment 64, `alpha = 1` and `beta = 0`, each of a core's two slots handles one batch. The launch uses the smaller of the available core count and half the batch count rounded up. With an odd batch count, the last core accesses only the first slot's valid data.

### arch22 single-column BF16 scaling

For a non-transposed single column with `alpha = 1` and `beta = 0`, x supplies one scalar per batch. A 1,024-row local panel covers 513–1,024 rows. With contiguous BF16 output, each logical core handles one batch per round for up to two rounds. With FP32 output and increment −3, a group handles up to four batches. DMA spacing uses the actual row count and writeback preserves the gaps between output elements. This path requires contiguous input scalars across batches, representable DMA spacing and at most four rounds.

### arch22 panel transfers and core counts

Both matrix orientations calculate the inter-column DMA gap as `(lda - rows in this tile) * sizeof(input element)`. A contiguous matrix panel whose on-chip column extent equals the row count uses one DMA transfer. If the byte gap exceeds the DMA descriptor's 32-bit field, the kernel accesses columns individually using 64-bit global addresses. For one batch, the accessible ranges still depend on the dimensions, leading dimension and vector increments.

Large single-batch FP32 matrices can use column partitioning and reduction. Long transposed dot products can use the long-panel kernel. Six former 40-core special cases now use the corresponding layout dispatch with the device's available core count. Cross-core reduction synchronizes after all partial results have been written.

For a sparse transposed panel of 511 rows and 31 columns with FP16 or BF16 input, the on-chip buffer holds matrices and reverse input windows for two batches. Each pair uses one logical block. This path requires an even batch count, at most as many blocks as available device cores, input increment −127, output increment 64, `alpha = 1` and `beta = 0`.

## API parameters and constraints

The five prototypes and complete examples below share the following parameter semantics.

| Parameter | Direction and location | Meaning |
| --- | --- | --- |
| handle | Input, host | ops-blas context handle carrying the stream. |
| trans | Input, host | Matrix operation, N, T or C. |
| m, n | Input, host | Number of rows and columns of A. Both must be nonnegative. |
| alpha, beta | Input, host | Pointers to FP32 scaling factors. On non-empty calls (m > 0 and n > 0 and batchCount > 0), both must be non-null, and on arch35 Host pointers only: a Device pointer is rejected before dereference and returns `ACLBLAS_STATUS_INVALID_VALUE`. Empty calls (m == 0 or n == 0 or batchCount == 0) do not inspect alpha/beta and return success. |
| A | Input, device | Column-major matrices, with logical storage shape `[batchCount, lda, n]`. |
| lda | Input, host | Leading dimension, at least `max(1, m)`. |
| strideA | Input, host | Positive distance between successive matrix starts. |
| x | Input, device | Input vectors with storage shape `[batchCount, *]`. |
| incx, incy | Input, host | Signed increments within x and y. Each must be nonzero and different from `INT_MIN`. |
| stridex, stridey | Input, host | Positive distances between successive x and y vector starts. |
| y | Input/output, device | Vectors with storage shape `[batchCount, *]`. Results overwrite the selected elements. |
| batchCount | Input, host | Nonnegative number of independent matrix-vector pairs. |

A zero row count, column count or batch count gives an empty operation and returns success. Nonempty operations require valid A, x and y pointers. The caller manages stream synchronization. On Atlas A2/A3, arch22 handles transposed and non-transposed inputs and signed vector increments. Ascend 950 uses a separate arch35 implementation.

For a nonempty multi-batch call the sets of output elements written by different batches must be disjoint. If the output length is `L`, a sufficient condition is `stridey >= 1 + (L - 1) * abs(incy)`. On arch22, the implementation requires this bound, the analogous span bound for x, and `strideA >= lda * n`. On arch35, callers using a smaller output batch stride must ensure the elements actually accessed by the batches are disjoint.

## Build and run the examples

From the repository root, the following command builds and runs the Ascend 950 example. See the [build and run guide](../../docs/zh/develop/compile_and_run_example.md) for the procedure.

```bash
bash build.sh --pkg --soc=ascend950 --ops=gemv_strided_batched --run
```

### aclblasSgemvStridedBatched

#### Prototype

```cpp
aclblasStatus_t aclblasSgemvStridedBatched(aclblasHandle_t handle, aclblasOperation_t trans, int m, int n, const float *alpha, const float *A, int lda, int64_t strideA, const float *x, int incx, int64_t stridex, const float *beta, float *y, int incy, int64_t stridey, int batchCount)
```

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

struct BlasHandleDeleter {
    void operator()(aclblasHandle_t h) const { aclblasDestroy(h); }
};

int aclblasSgemvStridedBatchedTest(AclContext& ctx)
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

    // 2. Prepare host data
    int m = 8, n = 4, batchCount = 2;
    int lda = m, incx = 1, incy = 1;
    // trans=T: A^T is n×m, so x has m elements and y has n elements
    int64_t strideA = static_cast<int64_t>(lda) * n;
    int64_t stridex = m, stridey = n;
    float alpha = 1.0f, beta = 0.0f;

    size_t aBytes = static_cast<size_t>(batchCount) * strideA * sizeof(float);
    size_t xBytes = static_cast<size_t>(batchCount) * stridex * sizeof(float);
    size_t yBytes = static_cast<size_t>(batchCount) * stridey * sizeof(float);

    std::vector<float> hA(aBytes / sizeof(float), 1.0f);
    std::vector<float> hX(xBytes / sizeof(float), 2.0f);
    std::vector<float> hY(yBytes / sizeof(float), 0.0f);

    // 3. Allocate device buffers and copy the inputs
    void *dA = nullptr, *dx = nullptr, *dy = nullptr;
    auto aclRet = aclrtMalloc(&dA, aBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc dA failed. ERROR: %d\n", aclRet); return aclRet);
    std::unique_ptr<void, aclError (*)(void*)> dAPtr(dA, aclrtFree);

    aclRet = aclrtMalloc(&dx, xBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc dx failed. ERROR: %d\n", aclRet); return aclRet);
    std::unique_ptr<void, aclError (*)(void*)> dxPtr(dx, aclrtFree);

    aclRet = aclrtMalloc(&dy, yBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc dy failed. ERROR: %d\n", aclRet); return aclRet);
    std::unique_ptr<void, aclError (*)(void*)> dyPtr(dy, aclrtFree);

    aclRet = aclrtMemcpy(dA, aBytes, hA.data(), aBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy H2D dA failed. ERROR: %d\n", aclRet); return aclRet);

    aclRet = aclrtMemcpy(dx, xBytes, hX.data(), xBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy H2D dx failed. ERROR: %d\n", aclRet); return aclRet);

    aclRet = aclrtMemcpy(dy, yBytes, hY.data(), yBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy H2D dy failed. ERROR: %d\n", aclRet); return aclRet);

    // 4. Call aclblasSgemvStridedBatched
    blasRet = aclblasSgemvStridedBatched(
        static_cast<aclblasHandle_t>(handlePtr.get()),
        ACLBLAS_OP_T, m, n, &alpha,
        static_cast<const float*>(dA), lda, strideA,
        static_cast<const float*>(dx), incx, stridex,
        &beta,
        static_cast<float*>(dy), incy, stridey,
        batchCount);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS,
              LOG_PRINT("aclblasSgemvStridedBatched failed. ERROR: %d\n", blasRet); return blasRet);

    // 5. Synchronize the stream
    aclRet = aclrtSynchronizeStream(stream);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", aclRet); return aclRet);

    // 6. Copy the output to the host and print it
    std::vector<float> hYOut(static_cast<size_t>(batchCount) * stridey);
    aclRet = aclrtMemcpy(hYOut.data(), yBytes, dy, yBytes, ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy D2H dy failed. ERROR: %d\n", aclRet); return aclRet);

    // trans=T: output y has n elements per batch
    for (int b = 0; b < batchCount; b++) {
        LOG_PRINT("Batch %d:", b);
        for (int i = 0; i < n; i++) {
            LOG_PRINT(" %.4f", static_cast<double>(hYOut[b * stridey + i * incy]));
        }
        LOG_PRINT("\n");
    }

    return ACL_SUCCESS;
}

int main()
{
    AclContext ctx(0);
    auto ret = ctx.Init();
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = aclblasSgemvStridedBatchedTest(ctx);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclblasSgemvStridedBatchedTest failed. ERROR: %d\n", ret); return ret);
    return 0;
}
```

### aclblasHSHgemvStridedBatched

#### Prototype

```cpp
aclblasStatus_t aclblasHSHgemvStridedBatched(aclblasHandle_t handle, aclblasOperation_t trans, int m, int n, const float *alpha, const uint16_t *A, int lda, int64_t strideA, const uint16_t *x, int incx, int64_t stridex, const float *beta, uint16_t *y, int incy, int64_t stridey, int batchCount)
```

#### Example

```cpp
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

#define LOG_PRINT(message, ...)         \
    do {                                \
        printf(message, ##__VA_ARGS__); \
    } while (0)

class AclContext {
public:
    explicit AclContext(int32_t deviceId) : deviceId_(deviceId) {}
    ~AclContext()
    {
        if (stream_ != nullptr) { aclrtDestroyStream(stream_); stream_ = nullptr; }
        if (deviceSet_) { aclrtResetDevice(deviceId_); deviceSet_ = false; }
        if (aclInited_) { aclFinalize(); aclInited_ = false; }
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
    bool aclInited_ = false, deviceSet_ = false;
};

static float fp16_to_float(uint16_t h)
{
    uint32_t sign = (uint32_t)(h & 0x8000) << 16;
    uint32_t exp = (h >> 10) & 0x1F;
    uint32_t mant = h & 0x3FF;
    uint32_t bits;
    if (exp == 0) {
        bits = sign;
    } else if (exp == 0x1F) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp - 15 + 127) << 23) | (mant << 13);
    }
    float f;
    memcpy(&f, &bits, 4);
    return f;
}

struct BlasHandleDeleter {
    void operator()(aclblasHandle_t h) const { aclblasDestroy(h); }
};

int aclblasHSHgemvStridedBatchedTest(AclContext& ctx)
{
    // 1. Create the ops-blas handle
    aclrtStream stream = ctx.Stream();
    aclblasHandle_t rawHandle = nullptr;
    auto blasRet = aclblasCreate(&rawHandle);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS,
              LOG_PRINT("aclblasCreate failed. ERROR: %d\n", blasRet); return blasRet);
    std::unique_ptr<std::remove_pointer<aclblasHandle_t>::type, BlasHandleDeleter> handlePtr(rawHandle);
    blasRet = aclblasSetStream(static_cast<aclblasHandle_t>(handlePtr.get()), stream);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS,
              LOG_PRINT("aclblasSetStream failed. ERROR: %d\n", blasRet); return blasRet);

    // 2. Prepare host data
    int m = 8, n = 4, batchCount = 2;
    LOG_PRINT("[INFO] m=%d, n=%d, batchCount=%d, trans=T\n", m, n, batchCount);
    int lda = m, incx = 1, incy = 1;
    int64_t strideA = static_cast<int64_t>(lda) * n;
    int64_t stridex = m, stridey = n;
    float alpha = 1.0f, beta = 0.0f;  // The FP16 interface uses FP32 scalars
    LOG_PRINT("[INFO] alpha=%.1f, beta=%.1f, lda=%d, incx=%d, incy=%d\n", alpha, beta, lda, incx, incy);

    size_t elemSize = sizeof(uint16_t);
    size_t aBytes = static_cast<size_t>(batchCount) * strideA * elemSize;
    size_t xBytes = static_cast<size_t>(batchCount) * stridex * elemSize;
    size_t yBytes = static_cast<size_t>(batchCount) * stridey * elemSize;
    if (batchCount == 0) {
        LOG_PRINT("[INFO] batchCount=0, skip computation\n");
        return ACL_SUCCESS;
    }

    // FP16 encoding: 1.0f = 0x3C00, 2.0f = 0x4000
    std::vector<uint16_t> hA(batchCount * strideA, 0x3C00);
    std::vector<uint16_t> hX(batchCount * stridex, 0x4000);
    std::vector<uint16_t> hY(batchCount * stridey, 0);

    // 3. Allocate device buffers and copy the inputs
    void *dA = nullptr, *dx = nullptr, *dy = nullptr;
    auto aclRet = aclrtMalloc(&dA, aBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc dA failed. ERROR: %d\n", aclRet); return aclRet);
    std::unique_ptr<void, aclError (*)(void*)> dAPtr(dA, aclrtFree);
    aclRet = aclrtMalloc(&dx, xBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc dx failed. ERROR: %d\n", aclRet); return aclRet);
    std::unique_ptr<void, aclError (*)(void*)> dxPtr(dx, aclrtFree);
    aclRet = aclrtMalloc(&dy, yBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc dy failed. ERROR: %d\n", aclRet); return aclRet);
    std::unique_ptr<void, aclError (*)(void*)> dyPtr(dy, aclrtFree);

    aclRet = aclrtMemcpy(dA, aBytes, hA.data(), aBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy H2D dA failed. ERROR: %d\n", aclRet); return aclRet);
    aclRet = aclrtMemcpy(dx, xBytes, hX.data(), xBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy H2D dx failed. ERROR: %d\n", aclRet); return aclRet);

    // 4. Call aclblasHSHgemvStridedBatched
    LOG_PRINT("[INFO] Calling aclblasHSHgemvStridedBatched...\n");
    blasRet = aclblasHSHgemvStridedBatched(
        static_cast<aclblasHandle_t>(handlePtr.get()),
        ACLBLAS_OP_T, m, n, &alpha,
        static_cast<const uint16_t*>(dA), lda, strideA,
        static_cast<const uint16_t*>(dx), incx, stridex,
        &beta,
        static_cast<uint16_t*>(dy), incy, stridey,
        batchCount);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS,
              LOG_PRINT("aclblasHSHgemvStridedBatched failed. ERROR: %d\n", blasRet); return blasRet);

    // 5. Synchronize the stream
    aclRet = aclrtSynchronizeStream(stream);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", aclRet); return aclRet);

    // 6. Copy the output to the host and print it
    std::vector<uint16_t> hYOut(batchCount * stridey);
    aclRet = aclrtMemcpy(hYOut.data(), yBytes, dy, yBytes, ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy D2H dy failed. ERROR: %d\n", aclRet); return aclRet);

    for (int b = 0; b < batchCount; b++) {
        LOG_PRINT("Batch %d:", b);
        for (int i = 0; i < n; i++) {
            LOG_PRINT(" %.4f", static_cast<double>(fp16_to_float(hYOut[b * stridey + i * incy])));
        }
        LOG_PRINT("\n");
    }
    LOG_PRINT("[INFO] aclblasHSHgemvStridedBatched test PASSED\n");
    return ACL_SUCCESS;
}

int main()
{
    AclContext ctx(0);
    auto ret = ctx.Init();
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("AclContext Init failed. ERROR: %d\n", ret); return ret);
    ret = aclblasHSHgemvStridedBatchedTest(ctx);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclblasHSHgemvStridedBatchedTest failed. ERROR: %d\n", ret); return ret);
    return 0;
}
```

### aclblasHSSgemvStridedBatched

#### Prototype

```cpp
aclblasStatus_t aclblasHSSgemvStridedBatched(aclblasHandle_t handle, aclblasOperation_t trans, int m, int n, const float *alpha, const uint16_t *A, int lda, int64_t strideA, const uint16_t *x, int incx, int64_t stridex, const float *beta, float *y, int incy, int64_t stridey, int batchCount)
```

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
        if (stream_ != nullptr) { aclrtDestroyStream(stream_); stream_ = nullptr; }
        if (deviceSet_) { aclrtResetDevice(deviceId_); deviceSet_ = false; }
        if (aclInited_) { aclFinalize(); aclInited_ = false; }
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
    bool aclInited_ = false, deviceSet_ = false;
};

struct BlasHandleDeleter {
    void operator()(aclblasHandle_t h) const { aclblasDestroy(h); }
};

int aclblasHSSgemvStridedBatchedTest(AclContext& ctx)
{
    // 1. Create the ops-blas handle
    aclrtStream stream = ctx.Stream();
    aclblasHandle_t rawHandle = nullptr;
    auto blasRet = aclblasCreate(&rawHandle);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS,
              LOG_PRINT("aclblasCreate failed. ERROR: %d\n", blasRet); return blasRet);
    std::unique_ptr<std::remove_pointer<aclblasHandle_t>::type, BlasHandleDeleter> handlePtr(rawHandle);
    blasRet = aclblasSetStream(static_cast<aclblasHandle_t>(handlePtr.get()), stream);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS,
              LOG_PRINT("aclblasSetStream failed. ERROR: %d\n", blasRet); return blasRet);

    // 2. Prepare host data
    int m = 8, n = 4, batchCount = 2;
    LOG_PRINT("[INFO] m=%d, n=%d, batchCount=%d, trans=T\n", m, n, batchCount);
    int lda = m, incx = 1, incy = 1;
    int64_t strideA = static_cast<int64_t>(lda) * n;
    int64_t stridex = m, stridey = n;
    float alpha = 1.0f, beta = 0.0f;  // alpha and beta use FP32
    LOG_PRINT("[INFO] alpha=%.1f, beta=%.1f, lda=%d, incx=%d, incy=%d\n", alpha, beta, lda, incx, incy);

    size_t aBytes = static_cast<size_t>(batchCount) * strideA * sizeof(uint16_t);
    size_t xBytes = static_cast<size_t>(batchCount) * stridex * sizeof(uint16_t);
    size_t yBytes = static_cast<size_t>(batchCount) * stridey * sizeof(float);  // y: FP32
    if (batchCount == 0) {
        LOG_PRINT("[INFO] batchCount=0, skip computation\n");
        return ACL_SUCCESS;
    }

    // FP16 encoding: 1.0f = 0x3C00, 2.0f = 0x4000
    std::vector<uint16_t> hA(batchCount * strideA, 0x3C00);
    std::vector<uint16_t> hX(batchCount * stridex, 0x4000);
    std::vector<float> hY(batchCount * stridey, 0.0f);

    // 3. Allocate device buffers and copy the inputs
    void *dA = nullptr, *dx = nullptr, *dy = nullptr;
    auto aclRet = aclrtMalloc(&dA, aBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc dA failed. ERROR: %d\n", aclRet); return aclRet);
    std::unique_ptr<void, aclError (*)(void*)> dAPtr(dA, aclrtFree);
    aclRet = aclrtMalloc(&dx, xBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc dx failed. ERROR: %d\n", aclRet); return aclRet);
    std::unique_ptr<void, aclError (*)(void*)> dxPtr(dx, aclrtFree);
    aclRet = aclrtMalloc(&dy, yBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc dy failed. ERROR: %d\n", aclRet); return aclRet);
    std::unique_ptr<void, aclError (*)(void*)> dyPtr(dy, aclrtFree);

    aclRet = aclrtMemcpy(dA, aBytes, hA.data(), aBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy H2D dA failed. ERROR: %d\n", aclRet); return aclRet);
    aclRet = aclrtMemcpy(dx, xBytes, hX.data(), xBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy H2D dx failed. ERROR: %d\n", aclRet); return aclRet);

    // 4. Call aclblasHSSgemvStridedBatched
    LOG_PRINT("[INFO] Calling aclblasHSSgemvStridedBatched...\n");
    blasRet = aclblasHSSgemvStridedBatched(
        static_cast<aclblasHandle_t>(handlePtr.get()),
        ACLBLAS_OP_T, m, n, &alpha,
        static_cast<const uint16_t*>(dA), lda, strideA,
        static_cast<const uint16_t*>(dx), incx, stridex,
        &beta,
        static_cast<float*>(dy), incy, stridey,
        batchCount);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS,
              LOG_PRINT("aclblasHSSgemvStridedBatched failed. ERROR: %d\n", blasRet); return blasRet);

    // 5. Synchronize the stream
    aclRet = aclrtSynchronizeStream(stream);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", aclRet); return aclRet);

    // 6. Copy the FP32 output to the host and print it
    std::vector<float> hYOut(batchCount * stridey);
    aclRet = aclrtMemcpy(hYOut.data(), yBytes, dy, yBytes, ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy D2H dy failed. ERROR: %d\n", aclRet); return aclRet);

    for (int b = 0; b < batchCount; b++) {
        LOG_PRINT("Batch %d:", b);
        for (int i = 0; i < n; i++) {
            LOG_PRINT(" %.4f", static_cast<double>(hYOut[b * stridey + i * incy]));
        }
        LOG_PRINT("\n");
    }
    LOG_PRINT("[INFO] aclblasHSSgemvStridedBatched test PASSED\n");
    return ACL_SUCCESS;
}

int main()
{
    AclContext ctx(0);
    auto ret = ctx.Init();
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("AclContext Init failed. ERROR: %d\n", ret); return ret);
    ret = aclblasHSSgemvStridedBatchedTest(ctx);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclblasHSSgemvStridedBatchedTest failed. ERROR: %d\n", ret); return ret);
    return 0;
}
```

### aclblasTSTgemvStridedBatched

#### Prototype

```cpp
aclblasStatus_t aclblasTSTgemvStridedBatched(aclblasHandle_t handle, aclblasOperation_t trans, int m, int n, const float *alpha, const uint16_t *A, int lda, int64_t strideA, const uint16_t *x, int incx, int64_t stridex, const float *beta, uint16_t *y, int incy, int64_t stridey, int batchCount)
```

#### Example

```cpp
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

#define LOG_PRINT(message, ...)         \
    do {                                \
        printf(message, ##__VA_ARGS__); \
    } while (0)

class AclContext {
public:
    explicit AclContext(int32_t deviceId) : deviceId_(deviceId) {}
    ~AclContext()
    {
        if (stream_ != nullptr) { aclrtDestroyStream(stream_); stream_ = nullptr; }
        if (deviceSet_) { aclrtResetDevice(deviceId_); deviceSet_ = false; }
        if (aclInited_) { aclFinalize(); aclInited_ = false; }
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
    bool aclInited_ = false, deviceSet_ = false;
};

static float bf16_to_float(uint16_t bf)
{
    uint32_t bits = (uint32_t)bf << 16;
    float f;
    memcpy(&f, &bits, 4);
    return f;
}

struct BlasHandleDeleter {
    void operator()(aclblasHandle_t h) const { aclblasDestroy(h); }
};

int aclblasTSTgemvStridedBatchedTest(AclContext& ctx)
{
    // 1. Create the ops-blas handle
    aclrtStream stream = ctx.Stream();
    aclblasHandle_t rawHandle = nullptr;
    auto blasRet = aclblasCreate(&rawHandle);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS,
              LOG_PRINT("aclblasCreate failed. ERROR: %d\n", blasRet); return blasRet);
    std::unique_ptr<std::remove_pointer<aclblasHandle_t>::type, BlasHandleDeleter> handlePtr(rawHandle);
    blasRet = aclblasSetStream(static_cast<aclblasHandle_t>(handlePtr.get()), stream);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS,
              LOG_PRINT("aclblasSetStream failed. ERROR: %d\n", blasRet); return blasRet);

    // 2. Prepare host data
    int m = 8, n = 4, batchCount = 2;
    LOG_PRINT("[INFO] m=%d, n=%d, batchCount=%d, trans=T\n", m, n, batchCount);
    int lda = m, incx = 1, incy = 1;
    int64_t strideA = static_cast<int64_t>(lda) * n;
    int64_t stridex = m, stridey = n;
    float alpha = 1.0f, beta = 0.0f;  // The BF16 interface uses FP32 scalars
    LOG_PRINT("[INFO] alpha=%.1f, beta=%.1f, lda=%d, incx=%d, incy=%d\n", alpha, beta, lda, incx, incy);

    size_t elemSize = sizeof(uint16_t);  // BF16 uses uint16_t storage
    size_t aBytes = static_cast<size_t>(batchCount) * strideA * elemSize;
    size_t xBytes = static_cast<size_t>(batchCount) * stridex * elemSize;
    size_t yBytes = static_cast<size_t>(batchCount) * stridey * elemSize;
    if (batchCount == 0) {
        LOG_PRINT("[INFO] batchCount=0, skip computation\n");
        return ACL_SUCCESS;
    }

    // BF16 encoding: 1.0f = 0x3F80, 2.0f = 0x4000
    std::vector<uint16_t> hA(batchCount * strideA, 0x3F80);
    std::vector<uint16_t> hX(batchCount * stridex, 0x4000);
    std::vector<uint16_t> hY(batchCount * stridey, 0);

    // 3. Allocate device buffers and copy the inputs
    void *dA = nullptr, *dx = nullptr, *dy = nullptr;
    auto aclRet = aclrtMalloc(&dA, aBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc dA failed. ERROR: %d\n", aclRet); return aclRet);
    std::unique_ptr<void, aclError (*)(void*)> dAPtr(dA, aclrtFree);
    aclRet = aclrtMalloc(&dx, xBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc dx failed. ERROR: %d\n", aclRet); return aclRet);
    std::unique_ptr<void, aclError (*)(void*)> dxPtr(dx, aclrtFree);
    aclRet = aclrtMalloc(&dy, yBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc dy failed. ERROR: %d\n", aclRet); return aclRet);
    std::unique_ptr<void, aclError (*)(void*)> dyPtr(dy, aclrtFree);

    aclRet = aclrtMemcpy(dA, aBytes, hA.data(), aBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy H2D dA failed. ERROR: %d\n", aclRet); return aclRet);
    aclRet = aclrtMemcpy(dx, xBytes, hX.data(), xBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy H2D dx failed. ERROR: %d\n", aclRet); return aclRet);

    // 4. Call aclblasTSTgemvStridedBatched
    LOG_PRINT("[INFO] Calling aclblasTSTgemvStridedBatched...\n");
    blasRet = aclblasTSTgemvStridedBatched(
        static_cast<aclblasHandle_t>(handlePtr.get()),
        ACLBLAS_OP_T, m, n, &alpha,
        static_cast<const uint16_t*>(dA), lda, strideA,
        static_cast<const uint16_t*>(dx), incx, stridex,
        &beta,
        static_cast<uint16_t*>(dy), incy, stridey,
        batchCount);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS,
              LOG_PRINT("aclblasTSTgemvStridedBatched failed. ERROR: %d\n", blasRet); return blasRet);

    // 5. Synchronize the stream
    aclRet = aclrtSynchronizeStream(stream);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", aclRet); return aclRet);

    // 6. Copy the output to the host and print it
    std::vector<uint16_t> hYOut(batchCount * stridey);
    aclRet = aclrtMemcpy(hYOut.data(), yBytes, dy, yBytes, ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy D2H dy failed. ERROR: %d\n", aclRet); return aclRet);

    for (int b = 0; b < batchCount; b++) {
        LOG_PRINT("Batch %d:", b);
        for (int i = 0; i < n; i++) {
            LOG_PRINT(" %.4f", static_cast<double>(bf16_to_float(hYOut[b * stridey + i * incy])));
        }
        LOG_PRINT("\n");
    }
    LOG_PRINT("[INFO] aclblasTSTgemvStridedBatched test PASSED\n");
    return ACL_SUCCESS;
}

int main()
{
    AclContext ctx(0);
    auto ret = ctx.Init();
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("AclContext Init failed. ERROR: %d\n", ret); return ret);
    ret = aclblasTSTgemvStridedBatchedTest(ctx);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclblasTSTgemvStridedBatchedTest failed. ERROR: %d\n", ret); return ret);
    return 0;
}
```

### aclblasTSSgemvStridedBatched

#### Prototype

```cpp
aclblasStatus_t aclblasTSSgemvStridedBatched(aclblasHandle_t handle, aclblasOperation_t trans, int m, int n, const float *alpha, const uint16_t *A, int lda, int64_t strideA, const uint16_t *x, int incx, int64_t stridex, const float *beta, float *y, int incy, int64_t stridey, int batchCount)
```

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
        if (stream_ != nullptr) { aclrtDestroyStream(stream_); stream_ = nullptr; }
        if (deviceSet_) { aclrtResetDevice(deviceId_); deviceSet_ = false; }
        if (aclInited_) { aclFinalize(); aclInited_ = false; }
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
    bool aclInited_ = false, deviceSet_ = false;
};

struct BlasHandleDeleter {
    void operator()(aclblasHandle_t h) const { aclblasDestroy(h); }
};

int aclblasTSSgemvStridedBatchedTest(AclContext& ctx)
{
    // 1. Create the ops-blas handle
    aclrtStream stream = ctx.Stream();
    aclblasHandle_t rawHandle = nullptr;
    auto blasRet = aclblasCreate(&rawHandle);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS,
              LOG_PRINT("aclblasCreate failed. ERROR: %d\n", blasRet); return blasRet);
    std::unique_ptr<std::remove_pointer<aclblasHandle_t>::type, BlasHandleDeleter> handlePtr(rawHandle);
    blasRet = aclblasSetStream(static_cast<aclblasHandle_t>(handlePtr.get()), stream);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS,
              LOG_PRINT("aclblasSetStream failed. ERROR: %d\n", blasRet); return blasRet);

    // 2. Prepare host data
    int m = 8, n = 4, batchCount = 2;
    LOG_PRINT("[INFO] m=%d, n=%d, batchCount=%d, trans=T\n", m, n, batchCount);
    int lda = m, incx = 1, incy = 1;
    int64_t strideA = static_cast<int64_t>(lda) * n;
    int64_t stridex = m, stridey = n;
    float alpha = 1.0f, beta = 0.0f;
    LOG_PRINT("[INFO] alpha=%.1f, beta=%.1f, lda=%d, incx=%d, incy=%d\n", alpha, beta, lda, incx, incy);

    size_t aBytes = static_cast<size_t>(batchCount) * strideA * sizeof(uint16_t);  // A: BF16
    size_t xBytes = static_cast<size_t>(batchCount) * stridex * sizeof(uint16_t);  // x: BF16
    size_t yBytes = static_cast<size_t>(batchCount) * stridey * sizeof(float);     // y: FP32
    if (batchCount == 0) {
        LOG_PRINT("[INFO] batchCount=0, skip computation\n");
        return ACL_SUCCESS;
    }

    // BF16 encoding: 1.0f = 0x3F80, 2.0f = 0x4000
    std::vector<uint16_t> hA(batchCount * strideA, 0x3F80);
    std::vector<uint16_t> hX(batchCount * stridex, 0x4000);
    std::vector<float> hY(batchCount * stridey, 0.0f);

    // 3. Allocate device buffers and copy the inputs
    void *dA = nullptr, *dx = nullptr, *dy = nullptr;
    auto aclRet = aclrtMalloc(&dA, aBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc dA failed. ERROR: %d\n", aclRet); return aclRet);
    std::unique_ptr<void, aclError (*)(void*)> dAPtr(dA, aclrtFree);
    aclRet = aclrtMalloc(&dx, xBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc dx failed. ERROR: %d\n", aclRet); return aclRet);
    std::unique_ptr<void, aclError (*)(void*)> dxPtr(dx, aclrtFree);
    aclRet = aclrtMalloc(&dy, yBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc dy failed. ERROR: %d\n", aclRet); return aclRet);
    std::unique_ptr<void, aclError (*)(void*)> dyPtr(dy, aclrtFree);

    aclRet = aclrtMemcpy(dA, aBytes, hA.data(), aBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy H2D dA failed. ERROR: %d\n", aclRet); return aclRet);
    aclRet = aclrtMemcpy(dx, xBytes, hX.data(), xBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy H2D dx failed. ERROR: %d\n", aclRet); return aclRet);

    // 4. Call aclblasTSSgemvStridedBatched
    LOG_PRINT("[INFO] Calling aclblasTSSgemvStridedBatched...\n");
    blasRet = aclblasTSSgemvStridedBatched(
        static_cast<aclblasHandle_t>(handlePtr.get()),
        ACLBLAS_OP_T, m, n, &alpha,
        static_cast<const uint16_t*>(dA), lda, strideA,
        static_cast<const uint16_t*>(dx), incx, stridex,
        &beta,
        static_cast<float*>(dy), incy, stridey,
        batchCount);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS,
              LOG_PRINT("aclblasTSSgemvStridedBatched failed. ERROR: %d\n", blasRet); return blasRet);

    // 5. Synchronize the stream
    aclRet = aclrtSynchronizeStream(stream);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", aclRet); return aclRet);

    // 6. Copy the FP32 output to the host and print it
    std::vector<float> hYOut(batchCount * stridey);
    aclRet = aclrtMemcpy(hYOut.data(), yBytes, dy, yBytes, ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy D2H dy failed. ERROR: %d\n", aclRet); return aclRet);

    for (int b = 0; b < batchCount; b++) {
        LOG_PRINT("Batch %d:", b);
        for (int i = 0; i < n; i++) {
            LOG_PRINT(" %.4f", static_cast<double>(hYOut[b * stridey + i * incy]));
        }
        LOG_PRINT("\n");
    }
    LOG_PRINT("[INFO] aclblasTSSgemvStridedBatched test PASSED\n");
    return ACL_SUCCESS;
}

int main()
{
    AclContext ctx(0);
    auto ret = ctx.Init();
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("AclContext Init failed. ERROR: %d\n", ret); return ret);
    ret = aclblasTSSgemvStridedBatchedTest(ctx);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclblasTSSgemvStridedBatchedTest failed. ERROR: %d\n", ret); return ret);
    return 0;
}
```
