# 算子接口

## 使用说明

ops-blas 提供基于 C 的 BLAS 标准接口，以及轻量化 GEMM / 矩阵变换接口，便于在 NPU 上高效完成线性代数计算。

- **头文件/库文件**

  调用接口时，需引用依赖的头文件和库文件。头文件默认位于 `${INSTALL_DIR}/include`，库文件默认位于 `${INSTALL_DIR}/lib64`，具体文件如下：

  - 头文件（推荐引用总头文件）：
    - [cann_ops_blas.h](../../include/cann_ops_blas.h)：aclBLAS 计算接口与 aclBLAS Helper 接口
    - [cann_ops_blas_common.h](../../include/cann_ops_blas_common.h)：公共类型与枚举定义
    - [cann_ops_blasLt.h](../../include/cann_ops_blasLt.h)：aclBLASLt 计算接口与 aclBLASLt Helper 接口
  - 库文件：
    - `libops_blas.so`：aclBLAS 库
    - `libops_blasLt.so`：aclBLASLt 库

  `${INSTALL_DIR}` 表示 CANN 安装路径。

## aclBLAS Datatypes Reference

[cann_ops_blas_common.h](../../include/cann_ops_blas_common.h) 定义 aclBLAS / aclBLASLt 共用的类型与枚举。

### aclblasStatus_t

函数状态返回类型。所有 aclBLAS / aclBLASLt 库函数均通过该类型返回执行结果。`aclblasLtStatus` 为同类型别名。

| 取值 | 含义 |
|---|---|
| `ACLBLAS_STATUS_SUCCESS` (0) | 函数执行成功。 |
| `ACLBLAS_STATUS_NOT_INITIALIZED` (1) | 库未初始化，通常因未先调用 `aclblasCreate` / `aclblasLtCreate`，或 CANN 运行环境未就绪。 |
| `ACLBLAS_STATUS_ALLOC_FAILED` (2) | 库内部资源分配失败（如 device/host 内存申请失败）。 |
| `ACLBLAS_STATUS_INVALID_VALUE` (3) | 传入了非法或不支持的参数值（如维度为负、指针为空且不允许为空等）。 |
| `ACLBLAS_STATUS_MAPPING_ERROR` (4) | 访问设备内存空间失败。 |
| `ACLBLAS_STATUS_EXECUTION_FAILED` (5) | 算子在设备侧执行失败（如下发失败、stream 同步失败等）。 |
| `ACLBLAS_STATUS_INTERNAL_ERROR` (6) | 库内部操作失败。 |
| `ACLBLAS_STATUS_NOT_SUPPORTED` (7) | 当前平台、数据类型或参数组合下，该功能尚未实现或不支持。 |
| `ACLBLAS_STATUS_ARCH_MISMATCH` (8) | 设备架构与当前实现不匹配。 |
| `ACLBLAS_STATUS_HANDLE_IS_NULLPTR` (9) | 传入的 handle 为空指针。 |
| `ACLBLAS_STATUS_INVALID_ENUM` (10) | 传入了不支持的枚举取值。 |
| `ACLBLAS_STATUS_UNKNOWN` (11) | 后端返回了库未识别的状态码。 |

### aclblasFillMode_t

指定对称矩阵、三角矩阵或 packed 矩阵使用上三角还是下三角部分。取值与 Fortran BLAS 中 `U` / `L` 参数语义一致。

| 取值 | 含义 |
|---|---|
| `ACLBLAS_UPPER` (121) | 使用矩阵的上三角部分。 |
| `ACLBLAS_LOWER` (122) | 使用矩阵的下三角部分。 |

### aclblasDiagType_t

指定三角矩阵的对角线元素是否视为单位阵（对角元为 1、不参与读写）。取值与 Fortran BLAS 中 `N` / `U` 参数语义一致。

| 取值 | 含义 |
|---|---|
| `ACLBLAS_NON_UNIT` (131) | 非单位对角线，对角元素从矩阵数据中读取。 |
| `ACLBLAS_UNIT` (132) | 单位对角线，对角元素视为 1，调用方无需显式存储。 |

### aclblasSideMode_t

指定对称矩阵乘法（symm）等运算中，对称矩阵位于乘积的左侧还是右侧。

| 取值 | 含义 |
|---|---|
| `ACLBLAS_SIDE_LEFT` (141) | 对称/三角矩阵在乘法左侧（op(A)·B 形式）。 |
| `ACLBLAS_SIDE_RIGHT` (142) | 对称/三角矩阵在乘法右侧（B·op(A) 形式）。 |

### aclblasOperation_t

指定对稠密矩阵执行的操作：原矩阵、转置或共轭转置。取值与 Fortran BLAS 中 `N` / `T` / `C` 参数语义一致。

| 取值 | 含义 |
|---|---|
| `ACLBLAS_OP_N` (111) | 不转置，使用原矩阵 op(A) = A。 |
| `ACLBLAS_OP_T` (112) | 转置，op(A) = A<sup>T</sup>。 |
| `ACLBLAS_OP_C` (113) | 共轭转置，op(A) = A<sup>H</sup>；实数矩阵下与 `ACLBLAS_OP_T` 等价。 |

### aclblasComputeType_t

指定 GemmEx / GemmBatchedEx 等扩展 GEMM 接口的内部计算精度。具体支持范围依赖后端实现与输入数据类型。

| 取值 | 含义 |
|---|---|
| `ACLBLAS_COMPUTE_16F` (0) | 计算精度至少为 16 位浮点。 |
| `ACLBLAS_COMPUTE_16F_PEDANTIC` (1) | 计算精度严格为 16 位浮点。 |
| `ACLBLAS_COMPUTE_32F` (2) | 计算精度至少为 32 位浮点。 |
| `ACLBLAS_COMPUTE_32F_PEDANTIC` (3) | 计算精度严格为 32 位浮点。 |
| `ACLBLAS_COMPUTE_32F_FAST_16F` (4) | 32 位输入可降级为 16 位计算以提升性能。 |
| `ACLBLAS_COMPUTE_32F_FAST_16BF` (5) | 32 位输入使用 BF16 路径计算。 |
| `ACLBLAS_COMPUTE_32F_FAST_TF32` (6) | 32 位输入可使用 TF32 等加速计算路径。 |
| `ACLBLAS_COMPUTE_64F` (7) | 计算精度至少为 64 位浮点。 |
| `ACLBLAS_COMPUTE_64F_PEDANTIC` (8) | 计算精度严格为 64 位浮点。 |
| `ACLBLAS_COMPUTE_32I` (9) | 计算精度至少为 32 位整数。 |
| `ACLBLAS_COMPUTE_32I_PEDANTIC` (10) | 计算精度严格为 32 位整数。 |

### aclblasGemmAlgo_t

指定 GemmEx 等接口使用的 GEMM 算法。除默认算法外，其余枚举值为预留，具体支持情况依赖后端。

| 取值 | 含义 |
|---|---|
| `ACLBLAS_GEMM_DEFAULT` (0) | 默认算法，由后端自动选择。 |
| `ACLBLAS_GEMM_ALGO0` (1) ~ `ACLBLAS_GEMM_ALGO7` (8) | 预留算法编号，供后续扩展。 |

### aclblasLapackInfo_t

批量 LAPACK 风格接口（如 `aclblasSgetrfBatched`、`aclblasSgeqrfBatched`）中 `info` / `infoArray` 参数的取值约定，语义对齐 LAPACK `xINFO`：

- `info = 0`：成功退出。
- `info < 0`：若 `info = -i`，表示第 `i` 个参数非法（不含 handle 与 info 本身）。

参数编号遵循 LAPACK 惯例：handle 与 info 不参与计数。例如 `aclblasSgeqrfBatched(handle, m, n, Aarray, lda, TauArray, info, batchSize)` 中，m=1，n=2，Aarray=3，lda=4，TauArray=5，batchSize=6。

| 取值 | 含义 |
|---|---|
| `ACLBLAS_LAPACK_INFO_OK` (0) | 成功退出。 |
| `ACLBLAS_LAPACK_INFO_ARG_1` (-1) | 第 1 个 LAPACK 风格参数非法。 |
| `ACLBLAS_LAPACK_INFO_ARG_2` (-2) | 第 2 个 LAPACK 风格参数非法。 |
| `ACLBLAS_LAPACK_INFO_ARG_3` (-3) | 第 3 个 LAPACK 风格参数非法。 |
| `ACLBLAS_LAPACK_INFO_ARG_4` (-4) | 第 4 个 LAPACK 风格参数非法。 |
| `ACLBLAS_LAPACK_INFO_ARG_5` (-5) | 第 5 个 LAPACK 风格参数非法。 |
| `ACLBLAS_LAPACK_INFO_ARG_6` (-6) | 第 6 个 LAPACK 风格参数非法。 |
| `ACLBLAS_LAPACK_INFO_ARG_7` (-7) | 第 7 个 LAPACK 风格参数非法。 |
| `ACLBLAS_LAPACK_INFO_ARG_8` (-8) | 第 8 个 LAPACK 风格参数非法。 |

## aclBLAS Helper Function Reference

Helper 函数用于库初始化、资源管理、日志配置及 aclBLASLt 描述符管理，不直接执行 BLAS 计算。

### aclBLAS Helper

#### aclblasCreate()

```cpp
aclblasStatus_t aclblasCreate(aclblasHandle_t* handle);
```

初始化 ops-blas 库并在堆上分配 handle，返回 opaque 库上下文。创建时会预分配 32 MiB 默认 workspace（设备内存，由库管理）。调用任何其他 aclBLAS 函数前必须先成功调用本函数。

调用前 `*handle` 必须为 `nullptr`；若 `*handle` 已非空，视为重复创建，返回错误以防止内存泄漏。aclBLAS 库上下文与当前 CANN 设备绑定；多设备场景下每个设备应创建独立 handle。

| 返回值 | 含义 |
|---|---|
| `ACLBLAS_STATUS_SUCCESS` | 创建成功。 |
| `ACLBLAS_STATUS_HANDLE_IS_NULLPTR` | `handle` 为空指针。 |
| `ACLBLAS_STATUS_INVALID_VALUE` | `*handle` 非空。 |
| `ACLBLAS_STATUS_ALLOC_FAILED` | 内存分配失败。 |

#### aclblasDestroy()

```cpp
aclblasStatus_t aclblasDestroy(aclblasHandle_t handle);
```

释放 handle 占用的库内资源。销毁前会同步关联 stream，释放库默认 workspace，并清除用户 workspace 引用（不释放用户自行分配的设备内存）。通常为针对该 handle 的最后一次库调用。

| 返回值 | 含义 |
|---|---|
| `ACLBLAS_STATUS_SUCCESS` | 销毁成功。 |
| `ACLBLAS_STATUS_HANDLE_IS_NULLPTR` | `handle` 为空指针。 |
| `ACLBLAS_STATUS_EXECUTION_FAILED` | stream 同步失败。 |

#### aclblasSetStream()

```cpp
aclblasStatus_t aclblasSetStream(aclblasHandle_t handle, aclrtStream stream);
```

设置 handle 绑定的 AscendCL stream，后续通过该 handle 下发的算子均在此 stream 上执行。若未设置 stream，使用默认 stream。`stream` 为 `nullptr` 时选择默认 stream。

**注意：** 切换 stream 会自动恢复为库默认 workspace；若此前通过 `aclblasSetWorkspace` 设置了用户 workspace，切换 stream 后须重新设置。

| 返回值 | 含义 |
|---|---|
| `ACLBLAS_STATUS_SUCCESS` | 设置成功。 |
| `ACLBLAS_STATUS_HANDLE_IS_NULLPTR` | `handle` 为空指针。 |

#### aclblasGetStream()

```cpp
aclblasStatus_t aclblasGetStream(aclblasHandle_t handle, aclrtStream* stream);
```

获取 handle 当前绑定的 stream。

| 返回值 | 含义 |
|---|---|
| `ACLBLAS_STATUS_SUCCESS` | 获取成功。 |
| `ACLBLAS_STATUS_HANDLE_IS_NULLPTR` | `handle` 为空指针。 |
| `ACLBLAS_STATUS_INVALID_VALUE` | `stream` 为空指针。 |

#### aclblasSetWorkspace()

```cpp
aclblasStatus_t aclblasSetWorkspace(aclblasHandle_t handle, void* workspace, size_t workspaceSize);
```

将用户提供的设备内存借给 handle 作为算子临时存储区，库不取得所有权。支持 grow-only 更新：仅当新 `workspaceSize` 大于当前用户 workspace 大小时才更新设置。**必须同时传入有效的 `workspace` 和 `workspaceSize`**；恢复库默认 workspace 请调用 `aclblasSetStream()`（与 cuBLAS 行为一致）。

算子内部禁止额外 `aclrtMalloc` 分配 workspace；workspace 不足时部分算子可能返回 `ACLBLAS_STATUS_EXECUTION_FAILED`，用户可通过本接口扩容后重试。

| 参数 | 说明 |
|---|---|
| `handle` | aclBLAS 句柄。 |
| `workspace` | 用户分配的设备内存；不可为 `nullptr`。 |
| `workspaceSize` | workspace 字节数；必须大于 0。 |

| 返回值 | 含义 |
|---|---|
| `ACLBLAS_STATUS_SUCCESS` | 设置成功。 |
| `ACLBLAS_STATUS_HANDLE_IS_NULLPTR` | `handle` 为空指针。 |
| `ACLBLAS_STATUS_INVALID_VALUE` | `workspace` 为 `nullptr` 或 `workspaceSize` 为 0。 |

#### aclblasGetVersion()

```cpp
aclblasStatus_t aclblasGetVersion(aclblasHandle_t handle, int* version);
```

返回 ops-blas 库版本号，编码方式为 `MAJOR * 10000 + MINOR * 100 + PATCH`（例如 1.0.0 对应 10000）。`handle` 可为 `nullptr`，允许在不创建 handle 的情况下查询版本。

| 返回值 | 含义 |
|---|---|
| `ACLBLAS_STATUS_SUCCESS` | 查询成功。 |
| `ACLBLAS_STATUS_INVALID_VALUE` | 参数非法（如 `version` 为空）。 |

#### aclblasLoggerConfigure()

```cpp
aclblasStatus_t aclblasLoggerConfigure(
    int logIsOn, int logToStdOut, int logToStdErr, const char* logFile);
```

预留接口。当前调用仅保存配置，不影响 ops-blas 实际日志输出。库日志由外部日志框架 `log/log.h` 的 `OP_LOGx` 输出，该框架不读取此配置；不要依赖本接口开启、关闭、重定向或抑制日志。

| 参数 | 说明 |
|---|---|
| `logIsOn` | 预留配置项；当前保存该值，但不影响实际日志输出。 |
| `logToStdOut` | 预留配置项；当前保存该值，但不影响实际日志输出。 |
| `logToStdErr` | 预留配置项；当前保存该值，但不影响实际日志输出。 |
| `logFile` | 预留配置项；路径字符串会在调用时复制保存，调用返回后可释放或复用原缓冲区。当前不会将实际库日志写入该路径；传入 `nullptr` 时不写文件。 |

| 返回值 | 含义 |
|---|---|
| `ACLBLAS_STATUS_SUCCESS` | 配置值保存成功；不表示实际日志行为已改变。 |

#### aclblasSetLoggerCallback()

```cpp
aclblasStatus_t aclblasSetLoggerCallback(aclblasLogCallback userCallback);
```

预留接口：保存用户自定义日志回调函数指针，可通过 `aclblasGetLoggerCallback()` 读回，但当前不会调用该回调。库日志由外部日志框架 `log/log.h` 的 `OP_LOGx` 输出，不会回调到用户代码。传入 `nullptr` 可清除已保存的回调指针。

| 返回值 | 含义 |
|---|---|
| `ACLBLAS_STATUS_SUCCESS` | 回调指针保存成功；不表示该回调会接收日志。 |

#### aclblasGetLoggerCallback()

```cpp
aclblasStatus_t aclblasGetLoggerCallback(aclblasLogCallback* userCallback);
```

获取当前已保存的用户自定义日志回调函数指针。该接口只读回指针，不表示回调会被用于日志输出。

| 返回值 | 含义 |
|---|---|
| `ACLBLAS_STATUS_SUCCESS` | 获取成功。 |
| `ACLBLAS_STATUS_INVALID_VALUE` | `userCallback` 为空指针。 |

### aclBLASLt Helper

#### aclblasLtGetVersion()

```cpp
aclblasStatus_t aclblasLtGetVersion(size_t* version);
```

返回 aclBLASLt 库打包版本号。

| 返回值 | 含义 |
|---|---|
| `ACLBLAS_STATUS_SUCCESS` | 查询成功。 |
| `ACLBLAS_STATUS_INVALID_VALUE` | `version` 为空指针。 |

#### aclblasLtGetProperty()

```cpp
aclblasStatus_t aclblasLtGetProperty(aclblasLtPropertyType_t type, int* value);
```

查询 aclBLASLt 库属性。`type` 取值见 `aclblasLtPropertyType_t`：`ACLBLASLT_PROPERTY_MAJOR_VERSION`、`ACLBLASLT_PROPERTY_MINOR_VERSION`、`ACLBLASLT_PROPERTY_PATCH_LEVEL`。

| 返回值 | 含义 |
|---|---|
| `ACLBLAS_STATUS_SUCCESS` | 查询成功。 |
| `ACLBLAS_STATUS_INVALID_VALUE` | `type` 非法或 `value` 为空指针。 |

#### aclblasLtCreate()

```cpp
aclblasStatus_t aclblasLtCreate(aclblasLtHandle_t* lightHandle);
```

初始化 aclBLASLt 库并创建 opaque 库上下文 handle，分配必要的 host/device 轻量资源。调用任何其他 aclBLASLt 函数前必须先成功调用本函数。库上下文与当前 CANN 设备绑定；多设备场景下每个设备应创建独立 handle。

建议尽量减少 `aclblasLtCreate` / `aclblasLtDestroy` 调用次数，因 Destroy 会隐式触发设备同步。

| 返回值 | 含义 |
|---|---|
| `ACLBLAS_STATUS_SUCCESS` | 创建成功。 |
| `ACLBLAS_STATUS_INVALID_VALUE` | `lightHandle` 为空指针。 |
| `ACLBLAS_STATUS_NOT_INITIALIZED` | CANN 运行环境未初始化。 |
| `ACLBLAS_STATUS_ALLOC_FAILED` | 内存分配失败。 |

#### aclblasLtDestroy()

```cpp
aclblasStatus_t aclblasLtDestroy(const aclblasLtHandle_t lightHandle);
```

释放 aclBLASLt handle 占用的硬件资源，通常为针对该 handle 的最后一次库调用。

| 返回值 | 含义 |
|---|---|
| `ACLBLAS_STATUS_SUCCESS` | 销毁成功。 |
| `ACLBLAS_STATUS_INVALID_VALUE` | `lightHandle` 为空指针或无效句柄。 |

#### aclblasLtMatrixLayoutCreate()

```cpp
aclblasStatus_t aclblasLtMatrixLayoutCreate(aclblasLtMatrixLayout_t* matLayout,
                                            aclDataType type,
                                            uint64_t rows,
                                            uint64_t cols,
                                            int64_t ld);
```

创建矩阵 layout 描述符，用于描述矩阵的数据类型、维度及 leading dimension。列主序下 `ld` 为相邻列之间的元素跨度，须满足 `ld >= rows`。

| 返回值 | 含义 |
|---|---|
| `ACLBLAS_STATUS_SUCCESS` | 创建成功。 |
| `ACLBLAS_STATUS_INVALID_VALUE` | `matLayout` 为空指针或 `ld` 为负数。 |
| `ACLBLAS_STATUS_ALLOC_FAILED` | 描述符内存分配失败。 |

#### aclblasLtMatrixLayoutDestroy()

```cpp
aclblasStatus_t aclblasLtMatrixLayoutDestroy(const aclblasLtMatrixLayout_t matLayout);
```

销毁先前创建的矩阵 layout 描述符。

| 返回值 | 含义 |
|---|---|
| `ACLBLAS_STATUS_SUCCESS` | 销毁成功。 |
| `ACLBLAS_STATUS_INVALID_VALUE` | `matLayout` 为空指针。 |

#### aclblasLtMatrixLayoutSetAttribute()

```cpp
aclblasStatus_t aclblasLtMatrixLayoutSetAttribute(aclblasLtMatrixLayout_t matLayout,
                                                  aclblasLtMatrixLayoutAttribute_t attr,
                                                  const void* buf,
                                                  size_t sizeInBytes);
```

设置矩阵 layout 描述符属性。常用属性包括 batch count、strided batch offset、数据类型、内存 order（`aclblasLtOrder_t`）、行/列数、leading dimension 等，详见 `aclblasLtMatrixLayoutAttribute_t`。

| 返回值 | 含义 |
|---|---|
| `ACLBLAS_STATUS_SUCCESS` | 设置成功。 |
| `ACLBLAS_STATUS_INVALID_VALUE` | `buf` 为空、`sizeInBytes` 与属性所需大小不匹配，或属性值非法（`LD` 为负数，或 `ORDER` 不是合法的 `aclblasLtOrder_t` 枚举值）。 |
| `ACLBLAS_STATUS_NOT_SUPPORTED` | `attr` 不是已识别的属性。 |

#### aclblasLtMatrixLayoutGetAttribute()

```cpp
aclblasStatus_t aclblasLtMatrixLayoutGetAttribute(const aclblasLtMatrixLayout_t matLayout,
                                                  aclblasLtMatrixLayoutAttribute_t attr,
                                                  void* buf,
                                                  size_t sizeInBytes,
                                                  size_t* sizeWritten);
```

查询矩阵 layout 描述符属性。`sizeWritten` 可为 `nullptr`；若 `buf` 缓冲区过小，可通过 `sizeWritten` 获知所需大小。

| 返回值 | 含义 |
|---|---|
| `ACLBLAS_STATUS_SUCCESS` | 查询成功。 |
| `ACLBLAS_STATUS_INVALID_VALUE` | `matLayout` 为空，或 `buf` 非空但缓冲区过小。 |
| `ACLBLAS_STATUS_NOT_SUPPORTED` | `attr` 不是已识别的属性。 |

#### aclblasLtMatmulDescCreate()

```cpp
aclblasStatus_t aclblasLtMatmulDescCreate(aclblasLtMatmulDesc_t* matmulDesc,
                                          aclblasComputeType_t computeType,
                                          aclDataType scaleType);
```

创建矩阵乘法描述符，指定内部计算精度（`computeType`）与缩放因子数据类型（`scaleType`）。后续通过 SetAttribute 配置 transA/transB、epilogue、scale 指针等，供 `aclblasLtMatmul` 使用。

| 返回值 | 含义 |
|---|---|
| `ACLBLAS_STATUS_SUCCESS` | 创建成功。 |
| `ACLBLAS_STATUS_INVALID_VALUE` | `matmulDesc` 为空指针。 |
| `ACLBLAS_STATUS_ALLOC_FAILED` | 描述符内存分配失败。 |

#### aclblasLtMatmulDescDestroy()

```cpp
aclblasStatus_t aclblasLtMatmulDescDestroy(const aclblasLtMatmulDesc_t matmulDesc);
```

销毁先前创建的矩阵乘法描述符。

| 返回值 | 含义 |
|---|---|
| `ACLBLAS_STATUS_SUCCESS` | 销毁成功。 |
| `ACLBLAS_STATUS_INVALID_VALUE` | `matmulDesc` 为空指针。 |

#### aclblasLtMatmulDescInit()

```cpp
aclblasStatus_t aclblasLtMatmulDescInit(aclblasLtMatmulDesc_t matmulDesc,
                                        aclblasComputeType_t computeType,
                                        aclDataType scaleType);
```

初始化调用方预分配的矩阵乘法描述符胶囊（如栈上分配），不分配堆内存。与 `aclblasLtMatmulDescCreate` 的区别：Create 在堆上分配胶囊并返回指针，Init 仅写入已分配的胶囊。通过 Init 初始化的栈胶囊**禁止**传给 `aclblasLtMatmulDescDestroy`（后者会 `delete`）。

| 返回值 | 含义 |
|---|---|
| `ACLBLAS_STATUS_SUCCESS` | 初始化成功。 |
| `ACLBLAS_STATUS_INVALID_VALUE` | `matmulDesc` 为空指针。 |
| `ACLBLAS_STATUS_INTERNAL_ERROR` | 内部拷贝失败。 |

#### aclblasLtMatmulDescSetAttribute()

```cpp
aclblasStatus_t aclblasLtMatmulDescSetAttribute(aclblasLtMatmulDesc_t matmulDesc,
                                                aclblasLtMatmulDescAttribute_t attr,
                                                const void* buf,
                                                size_t sizeInBytes);
```

设置矩阵乘法描述符属性，如 `ACLBLASLT_MATMUL_DESC_TRANSA`、`ACLBLASLT_MATMUL_DESC_TRANSB`、`ACLBLASLT_MATMUL_DESC_EPILOGUE`、各矩阵 scale 指针等，详见 `aclblasLtMatmulDescAttribute_t`。

| 返回值 | 含义 |
|---|---|
| `ACLBLAS_STATUS_SUCCESS` | 设置成功。 |
| `ACLBLAS_STATUS_INVALID_VALUE` | `buf` 为空，或 `sizeInBytes` 与属性所需大小不匹配。 |
| `ACLBLAS_STATUS_NOT_SUPPORTED` | `attr` 不是已识别的属性。 |

#### aclblasLtMatmulDescGetAttribute()

```cpp
aclblasStatus_t aclblasLtMatmulDescGetAttribute(aclblasLtMatmulDesc_t desc,
                                                aclblasLtMatmulDescAttribute_t attr,
                                                void* buf,
                                                size_t sizeInBytes,
                                                size_t* sizeWritten);
```

查询矩阵乘法描述符属性。

| 返回值 | 含义 |
|---|---|
| `ACLBLAS_STATUS_SUCCESS` | 查询成功。 |
| `ACLBLAS_STATUS_INVALID_VALUE` | `desc` 或 `buf` 为空，或缓冲区过小。 |
| `ACLBLAS_STATUS_NOT_SUPPORTED` | `attr` 不是已识别的属性。 |

#### aclblasLtMatmulPreferenceCreate()

```cpp
aclblasStatus_t aclblasLtMatmulPreferenceCreate(aclblasLtMatmulPreference_t* pref);
```

创建矩阵乘法算法搜索偏好描述符，用于 `aclblasLtMatmulAlgoGetHeuristic` 约束 workspace 上限等搜索条件。

| 返回值 | 含义 |
|---|---|
| `ACLBLAS_STATUS_SUCCESS` | 创建成功。 |
| `ACLBLAS_STATUS_INVALID_VALUE` | `pref` 为空指针。 |
| `ACLBLAS_STATUS_ALLOC_FAILED` | 描述符内存分配失败。 |

#### aclblasLtMatmulPreferenceInit()

```cpp
aclblasStatus_t aclblasLtMatmulPreferenceInit(aclblasLtMatmulPreference_t pref);
```

初始化调用方预分配的算法搜索偏好描述符胶囊（如栈上分配），不分配堆内存，就地写入与 `aclblasLtMatmulPreferenceCreate` 相同的默认属性值（`SEARCH_MODE`=0、`MAX_WORKSPACE_BYTES`=32MB 等；对标 cuBLASLt `cublasLtMatmulPreferenceInit(pref)`，签名逐参数一致）。与 Create 的区别：Create 在堆上分配胶囊并返回指针，Init 仅写入已分配的胶囊。通过 Init 初始化的**栈胶囊**禁止传给 `aclblasLtMatmulPreferenceDestroy()`——传错会得到 `ACLBLAS_STATUS_INVALID_VALUE`（运行期来源防护）而非对非堆指针 `delete`。对 **Create 产物**调用 Init 则是「纯重置」，与 cuBLASLt「initializes ... in a previously allocated one」的语义一致：全部属性回到默认值，内部堆来源标志位被保留，故该胶囊仍可正常 `Destroy`；cuBLASLt 合法的「Create → Init（重置复用）→ Destroy」模式因此能正常释放而不会泄漏。

**存储前提（`[in,out]` 参数）**：`pref` 指向的存储会被本函数先读后写——为识别 Create 产物并保留其堆来源位，Init 会先读回其首部字节，故存储入口内容必须为**确定值**：要么零初始化（如 `aclblasLtMatmulPreferenceOpaque_t pref{};`），要么是 `aclblasLtMatmulPreferenceCreate` / `aclblasLtMatmulPreferenceInit` 的产物胶囊。传入未初始化（不确定值）存储违反该前提，属未定义行为。这是与 cuBLASLt 的一处使用差异：cuBLASLt 的 Init 不读取存储内容，允许未初始化的句柄声明；本实现因来源位保留机制要求确定值入口。全零字节必不匹配内部 magic 数，故零初始化存储必走纯重置路径（来源位为 0，`Destroy` 拒绝），不会被误标为堆来源。

| 返回值 | 含义 |
|---|---|
| `ACLBLAS_STATUS_SUCCESS` | 初始化成功。 |
| `ACLBLAS_STATUS_INVALID_VALUE` | `pref` 为空指针。 |
| `ACLBLAS_STATUS_INTERNAL_ERROR` | 内部拷贝失败。 |

#### aclblasLtMatmulPreferenceDestroy()

```cpp
aclblasStatus_t aclblasLtMatmulPreferenceDestroy(const aclblasLtMatmulPreference_t pref);
```

销毁先前创建的算法搜索偏好描述符。

| 返回值 | 含义 |
|---|---|
| `ACLBLAS_STATUS_SUCCESS` | 销毁成功。 |
| `ACLBLAS_STATUS_INVALID_VALUE` | `pref` 为空指针，或胶囊非 `aclblasLtMatmulPreferenceCreate()` 产物（在调用方存储上 `Init` 出的胶囊 `heapOwned=0`，来源防护在 delete 前拒绝）。对 `Create` 产物调用 `Init` 会保留 `heapOwned=1`，故此类胶囊仍可正常销毁。 |

#### aclblasLtMatmulPreferenceSetAttribute()

```cpp
aclblasStatus_t aclblasLtMatmulPreferenceSetAttribute(aclblasLtMatmulPreference_t pref,
                                                      aclblasLtMatmulPreferenceAttribute_t attr,
                                                      const void* buf,
                                                      size_t sizeInBytes);
```

设置算法搜索偏好属性，如 `ACLBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES`（允许的最大 workspace 字节数，默认 32MB——该默认值与 0 值预算的语义均与 cuBLASLt 存在有意偏差，详见 `aclblasLtMatmulPreferenceAttribute_t`）。值域约束：`ACLBLASLT_MATMUL_PREF_SEARCH_MODE` 仅接受 0（启发式）/1（穷举）/2（快速），且写入缓冲须为 4 字节 `uint32_t`——这三个取值语义为**仓内自定义**，其中 1/2 与 cuBLASLt `cublasLtMatmulSearch_t` 分叉（cuBLASLt 中 1=`CUBLASLT_SEARCH_LIMITED_BY_ALGO_ID`、2~7 为保留值），仅 0（两侧同为 `BEST_FIT`）可移植；该分叉当前为潜伏状态，仓内无任何执行路径消费已存储的搜索模式（`Set` 存、`Get` 读回，heuristic 不读取），故不影响任何结果，详见 `aclblasLtMatmulPreferenceAttribute_t`。`ACLBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES` 的写入缓冲须为 8 字节（`uint64_t`）——实现按 `sizeof(size_t)` 与 `sizeof(uint64_t)` 精确匹配，而本仓构建目标均为 LP64（AArch64 / x86_64），两者同为 8，故 4 字节写入会被拒绝；值不得超过 `INT64_MAX`，越界返回 `INVALID_VALUE`。

| 返回值 | 含义 |
|---|---|
| `ACLBLAS_STATUS_SUCCESS` | 设置成功。 |
| `ACLBLAS_STATUS_INVALID_VALUE` | `buf` 为空、`sizeInBytes` 与属性所需大小不匹配，或属性值超出上述值域。 |
| `ACLBLAS_STATUS_NOT_SUPPORTED` | `attr` 不是已识别的属性。 |

#### aclblasLtMatmulPreferenceGetAttribute()

```cpp
aclblasStatus_t aclblasLtMatmulPreferenceGetAttribute(aclblasLtMatmulPreference_t pref,
                                                      aclblasLtMatmulPreferenceAttribute_t attr,
                                                      void* buf,
                                                      size_t sizeInBytes,
                                                      size_t* sizeWritten);
```

查询算法搜索偏好描述符属性。`sizeWritten` 允许为 `nullptr`（不回写所需大小）；`sizeInBytes=0` 时为探测模式，不写 `buf`，仅通过 `sizeWritten` 返回所需字节数。**有意宽松**：`sizeInBytes=0` 且 `sizeWritten=nullptr` 的组合在本接口返回 `SUCCESS`，而 cuBLASLt 与本库 `aclblasLtMatmulAlgoCapGetAttribute` 均对该组合返回 `INVALID_VALUE`——本属性族把 `sizeWritten` 设计为可选（丢弃所需大小的探测仍是一次合法的空调用），Cap 族则逐条复刻 cuBLASLt 的该守卫（其错误码矩阵是按 cuBLASLt 文档逐行制定的）；需要严格口径的调用方传入非空 `sizeWritten` 即可。

| 返回值 | 含义 |
|---|---|
| `ACLBLAS_STATUS_SUCCESS` | 查询成功（含 `sizeInBytes=0` 探测，以及 `sizeInBytes=0` 且 `sizeWritten=nullptr` 的组合）。 |
| `ACLBLAS_STATUS_INVALID_VALUE` | `pref` 为空；或 `sizeInBytes` 非 0 而 `buf` 为空；或缓冲区过小（此时 `sizeWritten` 仍回传所需字节数，属相对 cuBLASLt 的宽松超集——cuBLASLt 文档规定 `sizeWritten` 仅在返回 `SUCCESS` 时有效）。 |
| `ACLBLAS_STATUS_NOT_SUPPORTED` | `attr` 不是已识别的属性。 |

#### aclblasLtMatmulAlgoInit()

```cpp
aclblasStatus_t aclblasLtMatmulAlgoInit(aclblasLtHandle_t lightHandle,
                                        aclblasComputeType_t computeType,
                                        aclDataType scaleType,
                                        aclDataType Atype,
                                        aclDataType Btype,
                                        aclDataType Ctype,
                                        aclDataType Dtype,
                                        int algoId,
                                        aclblasLtMatmulAlgo_t* algo);
```

根据算法 ID 和数据类型组合初始化 `aclblasLtMatmulAlgo_t` 结构体。`algoId=0` 请求默认配置；默认 ID 随构建架构变化：Atlas A2/A3（arch22）为 H0 `0x22000000`，Ascend 950PR/950DT（arch35）为 `0x00808201`。非 0 值须为所选架构支持的算法 ID，否则返回 `INVALID_VALUE`。

| 返回值 | 含义 |
|---|---|
| `ACLBLAS_STATUS_SUCCESS` | 初始化成功。 |
| `ACLBLAS_STATUS_NOT_INITIALIZED` | `lightHandle` 为空指针。 |
| `ACLBLAS_STATUS_INVALID_VALUE` | `algo` 为空、`algoId` 为负数或非零 `algoId` 无法解码。 |
| `ACLBLAS_STATUS_NOT_SUPPORTED` | 数据类型组合不支持。 |

#### aclblasLtMatmulAlgoConfigSetAttribute()

```cpp
aclblasStatus_t aclblasLtMatmulAlgoConfigSetAttribute(aclblasLtMatmulAlgo_t* algo,
                                                      aclblasLtMatmulAlgoConfigAttributes_t attr,
                                                      const void* buf,
                                                      size_t sizeInBytes);
```

设置算法描述符的配置属性。属性到内部字段的映射详见 `aclblasLtMatmulAlgoConfigAttributes_t`。每次 Set 后自动重算 `algoId`，其中 l1k 取自 algo 内部 flags 高位编码的 K 维 tile（由 Heuristic/AlgoInit 设置，默认 128），不会因修改其他属性而被重置。

| 返回值 | 含义 |
|---|---|
| `ACLBLAS_STATUS_SUCCESS` | 属性设置成功。 |
| `ACLBLAS_STATUS_INVALID_VALUE` | 指针为空、`sizeInBytes` 不匹配、值超范围、tileId 非法或 magic 校验失败。 |
| `ACLBLAS_STATUS_NOT_SUPPORTED` | 属性为只读（`ALGO_CONFIG_ID`）、不支持（`INNER_SHAPE_ID`）或未识别。 |

#### aclblasLtMatmulAlgoConfigGetAttribute()

```cpp
aclblasStatus_t aclblasLtMatmulAlgoConfigGetAttribute(const aclblasLtMatmulAlgo_t* algo,
                                                      aclblasLtMatmulAlgoConfigAttributes_t attr,
                                                      void* buf,
                                                      size_t sizeInBytes,
                                                      size_t* sizeWritten);
```

查询算法描述符的配置属性。当 `sizeInBytes=0` 时，仅通过 `sizeWritten` 返回所需字节数，不写 `buf`（对齐 cuBLAS 探测（probe）语义）。

| 返回值 | 含义 |
|---|---|
| `ACLBLAS_STATUS_SUCCESS` | 查询成功（含 `sizeInBytes=0` 探测）。 |
| `ACLBLAS_STATUS_INVALID_VALUE` | 指针为空、缓冲区过小或 magic 校验失败。 |
| `ACLBLAS_STATUS_NOT_SUPPORTED` | 属性未识别或不支持。 |

#### aclblasLtMatmulAlgoCapGetAttribute()

```cpp
aclblasStatus_t aclblasLtMatmulAlgoCapGetAttribute(const aclblasLtMatmulAlgo_t* algo,
                                                   aclblasLtMatmulAlgoCapAttributes_t cap,
                                                   void* capAttribute,
                                                   size_t capAttributeSize,
                                                   size_t* sizeWritten);
```

查询算法的静态能力属性（对标 cuBLASLt `cublasLtMatmulAlgoCapGetAttribute`）。能力值由静态有效域派生，与 A/B/C/D 数据类型及 algo 内已编码配置无关（algo 仅做 magic 校验，强制「已初始化」契约）。口径 = 混合口径：实现能力类 cap 报实际实现能力（`SPLITK_SUPPORT`=0 / `REDUCTION_SCHEME_MASK`=0 / `STRIDED_BATCH_SUPPORT`=0），接受域类 cap 报 Host API 接受域（`STAGES_IDS` / `CUSTOM_OPTION_MAX`，与 `ConfigSet/GetAttribute` 自洽）。标量属性写 1 个 `uint32_t`；数组属性（`TILE_IDS` / `STAGES_IDS`）写升序 `uint32_t` 数组。`capAttributeSize=0` 时为探长：不写 `capAttribute`，仅经 `sizeWritten` 返回所需字节数（对齐 cuBLAS 探长语义）。

| 返回值 | 含义 |
|---|---|
| `ACLBLAS_STATUS_SUCCESS` | 查询成功（含 `capAttributeSize=0` 探长）。 |
| `ACLBLAS_STATUS_INVALID_VALUE` | `algo` 为空、magic 校验失败、`capAttributeSize=0` 且 `sizeWritten` 为空、`capAttributeSize!=0` 且 `capAttribute` 为空，或缓冲区过小。参数、algo 或能力值校验失败时不修改 `sizeWritten`；能力值有效并进入结果写出阶段后，`sizeWritten` 会先回传所需字节数，因此缓冲区过小时仍可读取该值。 |
| `ACLBLAS_STATUS_NOT_SUPPORTED` | `cap` 为枚举子集外任意取值（8~12、14 及以上，含哨兵；不使用 `INVALID_ENUM`）。 |
| `ACLBLAS_STATUS_INTERNAL_ERROR` | securec 拷贝失败（防御性分支，正常不可达）；进入结果写出阶段时 `sizeWritten` 已先回传所需字节数。 |

#### aclblasLtMatmulAlgoGetIds()

```cpp
aclblasStatus_t aclblasLtMatmulAlgoGetIds(aclblasLtHandle_t lightHandle,
                                          aclblasComputeType_t computeType,
                                          aclDataType scaleType,
                                          aclDataType Atype,
                                          aclDataType Btype,
                                          aclDataType Ctype,
                                          aclDataType Dtype,
                                          int requestedAlgoCount,
                                          int algoIdsArray[],
                                          int* returnAlgoCount);
```

查询指定计算类型与数据类型组合下 aclBLASLt 支持的全部算法 ID 集合，每个 ID 均可作为 `aclblasLtMatmulAlgoInit` 的合法 `algoId` 输入。ID 按升序写入 `algoIdsArray`；当 `requestedAlgoCount` 小于可用 ID 数量时，仅写入前 `requestedAlgoCount` 个，实际写入数量通过 `returnAlgoCount` 返回。`scaleType` 的参与程度按构建目标不同：**arch35**（Ascend 950 系列）实现下不参与类型组合校验（保留参数），类型组合合法性仅由 `computeType` 与 A/B 及 C/D 决定（语义与 `aclblasLtMatmulAlgoInit` 的 `scaleType` 不同）；**arch22**（Atlas A2/A3 系列）实现下参与校验，`scaleType` 不为 `ACL_FLOAT` 时返回 `NOT_SUPPORTED`。`returnAlgoCount` 在非空前提下总会被写入：任何失败返回路径写 0，成功时写实际数量。

| 返回值 | 含义 |
|---|---|
| `ACLBLAS_STATUS_SUCCESS` | 查询成功。 |
| `ACLBLAS_STATUS_NOT_INITIALIZED` | `lightHandle` 为空指针。 |
| `ACLBLAS_STATUS_INVALID_VALUE` | `algoIdsArray` 或 `returnAlgoCount` 为空指针，或 `requestedAlgoCount <= 0`。 |
| `ACLBLAS_STATUS_NOT_SUPPORTED` | 数据类型组合不支持，或 `Ctype` 与 `Dtype` 不一致。 |

#### aclblasLtMatmulAlgoGetHeuristic()

```cpp
aclblasStatus_t aclblasLtMatmulAlgoGetHeuristic(aclblasLtHandle_t lightHandle,
                                                aclblasLtMatmulDesc_t matmulDesc,
                                                aclblasLtMatrixLayout_t Adesc,
                                                aclblasLtMatrixLayout_t Bdesc,
                                                aclblasLtMatrixLayout_t Cdesc,
                                                aclblasLtMatrixLayout_t Ddesc,
                                                aclblasLtMatmulPreference_t pref,
                                                int requestedAlgoCount,
                                                aclblasLtMatmulHeuristicResult_t heuristicResultsArray[],
                                                int* returnAlgoCount);
```

根据给定的 matmul 描述符与 A/B/C/D 矩阵 layout，检索可用的矩阵乘法算法启发式结果。结果按当前构建目标的内部启发式规则写入 `heuristicResultsArray`；该顺序不是实测或估算计算时间的保证，也不承诺跨设备、版本保持一致。arch35（Ascend 950 系列）当前按综合多核负载平衡、L1 利用率和 L0 tile 偏好匹配的评分排序；arch22（Atlas A2/A3 系列）按形状相关的算法优先级列出候选。调用方不应依赖固定索引代表固定性能顺序，应检查每项状态和 workspace，并按实际 workload 测量。实际返回数量写入 `returnAlgoCount`。调用 `aclblasLtMatmul` 时可将 `heuristicResultsArray[i].algo` 传入 `algo` 参数。`pref` 允许为空，但**空偏好与显式传入默认偏好并不等价**：arch35（Ascend 950 系列）实现下 `pref` 为空时 workspace 预算取 0，而本仓 0 值预算的语义是「关闭预算过滤」（即无上限），显式传入 `Create`/`Init` 产物则按默认 32MB 预算过滤候选，两者在存在超 32MB workspace 候选时结果不同；arch22（Atlas A2/A3 系列）实现下 `pref` 为空时预算取默认 32MB，与显式传入默认偏好一致。两种实现下 `pref` 为空时均不设置 L0 tile 偏好。

**矩阵布局限制**：matmul 内核仅支持行主序，A/B/C/D 四个 layout 的 order 均须显式设置为 `ACLBLASLT_ORDER_ROW`（layout 描述符的默认值为 `ACLBLASLT_ORDER_COL`）。本接口当前**不按 order 过滤候选**——默认 COL layout 下仍会返回候选，但返回的候选仅可在 ROW layout 下执行：后续 `aclblasLtMatmulAlgoCheck` 与 `aclblasLtMatmul` 对任一非 ROW 的 layout 会返回 `ACLBLAS_STATUS_NOT_SUPPORTED`。调用方应将全部 layout 显式设置为 `ACLBLASLT_ORDER_ROW` 后再查询，约束详情见 [LtMatmul README](../../blasLt/README.md)。

成功返回后应检查 `heuristicResultsArray[0 .. returnAlgoCount-1].state` 确认各候选算法是否可用。超过偏好中 workspace 预算的候选算法会被跳过（不计入返回数量，不写对应结果项）；**预算为 0 时的语义按构建目标不同**——arch35（Ascend 950 系列）实现把 0 读作「关闭预算过滤」（即无上限，不过滤任何候选），arch22（Atlas A2/A3 系列）实现与 cuBLASLt 一致、把 0 读作「零字节预算」（只保留无 workspace 需求的候选），详见 `aclblasLtMatmulPreferenceAttribute_t`；计算类型与输入矩阵数据类型不兼容时返回 `INVALID_VALUE`，且 `heuristicResultsArray[0].state` 会被写为 `INVALID_VALUE`。无论返回码如何，`returnAlgoCount` 均会被写入（失败路径写 0）。结果项中 `wavesCount` 当前为固定填充值 1.0（不代表实测设备利用率），`reserved` 为保留字段（填 0，调用方忽略）。

| 返回值 | 含义 |
|---|---|
| `ACLBLAS_STATUS_SUCCESS` | 查询成功（须进一步检查各结果项的 `state`）。 |
| `ACLBLAS_STATUS_INVALID_VALUE` | `lightHandle`、`matmulDesc`、`Adesc`、`Bdesc`、`Cdesc`、`Ddesc`、`heuristicResultsArray` 或 `returnAlgoCount` 为空，`requestedAlgoCount` 小于等于 0，或计算类型与输入矩阵数据类型不兼容。 |
| `ACLBLAS_STATUS_NOT_SUPPORTED` | 无可用候选算法（此时 `returnAlgoCount` 为 0）。 |

#### aclblasLtMatmulAlgoCheck()

```cpp
aclblasStatus_t aclblasLtMatmulAlgoCheck(aclblasLtHandle_t lightHandle,
                                         aclblasLtMatmulDesc_t operationDesc,
                                         aclblasLtMatrixLayout_t Adesc,
                                         aclblasLtMatrixLayout_t Bdesc,
                                         aclblasLtMatrixLayout_t Cdesc,
                                         aclblasLtMatrixLayout_t Ddesc,
                                         const aclblasLtMatmulAlgo_t* algo,
                                         aclblasLtMatmulHeuristicResult_t* result);
```

校验给定算法是否可用于由 `operationDesc` 与 A/B/C/D 四个 layout 描述的矩阵乘法问题，并把结论写入 `result`。与 `aclblasLtMatmulAlgoGetHeuristic` 的区别是：后者由库检索候选算法，本接口由调用方指定算法、库只负责判定其可用性并回填所需 workspace 大小。

**矩阵布局限制**：matmul 内核仅支持行主序，A/B/C/D 四个 layout 的 order 均须显式设置为 `ACLBLASLT_ORDER_ROW`（layout 描述符的默认值为 `ACLBLASLT_ORDER_COL`）；任一 layout 未设置为 ROW 时本接口直接返回 `ACLBLAS_STATUS_NOT_SUPPORTED`，不再静默按行主序解释（对齐 `aclblasLtMatmul` 的拒绝行为）。注意 `aclblasLtMatmulAlgoGetHeuristic` 不按 order 过滤候选，默认 COL layout 下查询到的候选在本接口会被拒绝，两接口配合使用时应先统一设置为 ROW。

`m == 0` 或 `n == 0` 的 no-op 情形视为可用，此时 `result` 的 `workspaceSize` 为 0。

| 返回值 | 含义 |
|---|---|
| `ACLBLAS_STATUS_SUCCESS` | 该算法可用于给定问题（含 no-op 情形），`result` 已填充。 |
| `ACLBLAS_STATUS_NOT_INITIALIZED` | `lightHandle` 为空指针，**且其余指针参数均非空**（参数形状检查优先于 handle 检查）。 |
| `ACLBLAS_STATUS_INVALID_VALUE` | 除 `lightHandle` 外的任一指针参数为空（此参数形状校验优先于 handle 检查；若同时为空仍返回此状态）、`algo` 结构非法（magic 错误，或 `algoId` 非 0 且无法解码），或问题参数冲突（不支持的 pointer mode、非 float 的 scale type、非法维度/layout/leading dimension、batch 元数据、整数取值范围，或 MXFP 的 k / scale 指针约束）。 |
| `ACLBLAS_STATUS_NOT_SUPPORTED` | 该算法无法运行给定问题（不支持的 transpose 模式、dtype 组合或矩阵 order）。 |
| `ACLBLAS_STATUS_INTERNAL_ERROR` | 内部拷贝失败。 |

#### aclblasLtMatrixTransformDescCreate()

```cpp
aclblasStatus_t aclblasLtMatrixTransformDescCreate(aclblasLtMatrixTransformDesc_t* transformDesc,
                                                   aclDataType scaleType);
```

创建矩阵变换描述符，指定计算（scale）精度类型，供 `aclblasLtMatrixTransform` 使用。

| 返回值 | 含义 |
|---|---|
| `ACLBLAS_STATUS_SUCCESS` | 创建成功。 |
| `ACLBLAS_STATUS_INVALID_VALUE` | `transformDesc` 为空指针。 |
| `ACLBLAS_STATUS_ALLOC_FAILED` | 描述符内存分配失败。 |

#### aclblasLtMatrixTransformDescInit()

```cpp
aclblasStatus_t aclblasLtMatrixTransformDescInit(aclblasLtMatrixTransformDesc_t transformDesc,
                                                 aclDataType scaleType);
```

就地初始化调用方预分配的矩阵变换描述符胶囊（如栈上分配），指定计算（scale）精度类型，供 `aclblasLtMatrixTransform` 使用。参数面与 cuBLASLt `cublasLtMatrixTransformDescInit(transformDesc, scaleType)` 一致——transa/transb **不是** Init 参数（与 cuBLASLt 相同），初始化后经 `aclblasLtMatrixTransformDescSetAttribute` 的 `TRANSA`/`TRANSB` 设置；未设置时保持默认 `ACLBLAS_OP_N`，**属性取值**与新建 `Create` 描述符等价；但在调用方存储上 `Init` 出的胶囊与 `Create` 产物并非逐字节相同——内部来源标志位 `heapOwned` 在 `Create` 产物中为 1、在调用方存储的 `Init` 产物中为 0，该差异正是 `Destroy` 区分两种来源并拒绝后者的判定依据（对 `Create` 产物调用 `Init` 会保留该标志位，见下）。

本函数**不分配堆内存**，因此在调用方存储上初始化出的描述符**不得**传给 `aclblasLtMatrixTransformDescDestroy()`——传错时 `Destroy` 会以 `ACLBLAS_STATUS_INVALID_VALUE` 拒绝（运行期来源防护），而非对非堆指针执行 delete。对 **`Create` 产物**调用 Init 则是「纯重置」，与 cuBLASLt「initializes ... in a previously allocated one」的语义一致：`scaleType` 取入参、其余属性回到默认值，内部堆来源标志位被保留，故该描述符仍可正常 `Destroy`；cuBLASLt 合法的「Create → Init（重置复用）→ Destroy」模式因此能正常释放而不会泄漏。`transformDesc` 为值传递（与 cuBLASLt `cublasLtMatrixTransformDescInit` 及本仓库 `aclblasLtMatmulDescInit` / `aclblasLtMatmulPreferenceInit` 一致），必须指向不小于 `sizeof(aclblasLtMatrixTransformDescOpaque_t)` 字节的调用方存储（**[in,out] 参数**：函数会先读回其首部字节以识别是否为 `Create` 产物并保留其堆来源位）。存储入口内容必须为**确定值**：要么零初始化（如 `aclblasLtMatrixTransformDescOpaque_t desc{};`），要么是 `Create` / `Init` 的产物胶囊；传入未初始化（不确定值）存储违反该前提，属未定义行为。这是与 cuBLASLt 的一处使用差异：cuBLASLt 的 Init 不读取存储内容，允许未初始化的句柄声明；本实现因来源位保留机制要求确定值入口。全零字节必不匹配内部 magic 数，故零初始化存储必走纯重置路径（来源位为 0，`Destroy` 拒绝），不会被误标为堆来源。

| 返回值 | 含义 |
|---|---|
| `ACLBLAS_STATUS_SUCCESS` | 初始化成功。 |
| `ACLBLAS_STATUS_INVALID_VALUE` | `transformDesc` 为空指针。 |
| `ACLBLAS_STATUS_INTERNAL_ERROR` | 内部拷贝失败。 |

#### aclblasLtMatrixTransformDescDestroy()

```cpp
aclblasStatus_t aclblasLtMatrixTransformDescDestroy(const aclblasLtMatrixTransformDesc_t transformDesc);
```

销毁先前创建的矩阵变换描述符。

| 返回值 | 含义 |
|---|---|
| `ACLBLAS_STATUS_SUCCESS` | 销毁成功。 |
| `ACLBLAS_STATUS_INVALID_VALUE` | `transformDesc` 为空指针，或胶囊非 `aclblasLtMatrixTransformDescCreate()` 产物（调用方存储上的 `Init` 胶囊 / 损坏 / 外来胶囊，来源与 magic 防护在 delete 前拒绝）。对 `Create` 产物调用 `Init` 会保留 `heapOwned=1`，故此类胶囊仍可正常销毁。 |

#### aclblasLtMatrixTransformDescSetAttribute()

```cpp
aclblasStatus_t aclblasLtMatrixTransformDescSetAttribute(aclblasLtMatrixTransformDesc_t transformDesc,
                                                         aclblasLtMatrixTransformDescAttribute_t attr,
                                                         const void* buf,
                                                         size_t sizeInBytes);
```

设置矩阵变换描述符属性，如 `TRANSA`/`TRANSB`（`aclblasOperation_t`）、pointer mode 等，详见 `aclblasLtMatrixTransformDescAttribute_t`。`SCALE_TYPE` 允许在 Set 阶段覆盖，但其值须为变换引擎支持的精度（`ACL_FLOAT` / `ACL_BF16` / `ACL_INT32`），其余 `aclDataType` 取值会被拒绝。`TRANSA` / `TRANSB` 同样在 Set 阶段校验值域，白名单与变换引擎运行期的判定同域（`ACLBLAS_OP_N` / `ACLBLAS_OP_T` / `ACLBLAS_OP_C`，其中 C 按 T 处理——本库无复数 dtype），越界取值返回 `INVALID_VALUE` 而不是先存下、等到 `aclblasLtMatrixTransform` 阶段才失败；该口径与本仓 `MatrixLayout` 的 `ORDER` 属性 Set 期白名单一致。`POINTER_MODE` **仅接受 `ACLBLASLT_POINTER_MODE_HOST`(0)**：`aclblasLtMatrixTransform` 的标量执行链恒按主机指针解引用 alpha/beta，本库未实现 device 指针模式，故非 HOST 取值在 Set 阶段即返回 `NOT_SUPPORTED`，而不是记录后在执行阶段静默把设备地址当主机指针解读；cuBLASLt 对该属性支持 `CUBLASLT_POINTER_MODE_DEVICE`，依赖 device 侧标量的迁移代码会在此得到响亮拒绝。校验顺序为：描述符判空与 magic 校验 → `buf` 判空 → `sizeInBytes` 校验 → `attr` 识别与值域校验；因此非法 `sizeInBytes` 搭配未识别 `attr` 时返回 `INVALID_VALUE`（size 校验先于 attr 识别）。

| 返回值 | 含义 |
|---|---|
| `ACLBLAS_STATUS_SUCCESS` | 设置成功。 |
| `ACLBLAS_STATUS_INVALID_VALUE` | `transformDesc` 或 `buf` 为空、描述符 magic 校验失败、`sizeInBytes` 不匹配，或属性值越界（`SCALE_TYPE` 不是变换引擎支持的精度；`TRANSA` / `TRANSB` 不是 `ACLBLAS_OP_N` / `ACLBLAS_OP_T` / `ACLBLAS_OP_C`）。 |
| `ACLBLAS_STATUS_NOT_SUPPORTED` | `attr` 不是已识别的属性；或 `attr` 为 `POINTER_MODE` 而取值不是 `ACLBLASLT_POINTER_MODE_HOST`（本库仅实现主机指针模式）。 |

#### aclblasLtMatrixTransformDescGetAttribute()

```cpp
aclblasStatus_t aclblasLtMatrixTransformDescGetAttribute(aclblasLtMatrixTransformDesc_t transformDesc,
                                                         aclblasLtMatrixTransformDescAttribute_t attr,
                                                         void* buf,
                                                         size_t sizeInBytes,
                                                         size_t* sizeWritten);
```

查询矩阵变换描述符属性。描述符须由 `aclblasLtMatrixTransformDescCreate` 创建且未销毁（内部 magic 校验，未初始化或已损坏的描述符返回 `INVALID_VALUE`）。`sizeWritten` 允许为 `nullptr`（不回写所需大小）；`sizeInBytes=0` 时为探测模式，不写 `buf`，仅通过 `sizeWritten` 返回所需字节数。**有意宽松**：`sizeInBytes=0` 且 `sizeWritten=nullptr` 的组合在本接口返回 `SUCCESS`，而 cuBLASLt 与本库 `aclblasLtMatmulAlgoCapGetAttribute` 均对该组合返回 `INVALID_VALUE`——本属性族把 `sizeWritten` 设计为可选（丢弃所需大小的探测仍是一次合法的空调用），Cap 族则逐条复刻 cuBLASLt 的该守卫（其错误码矩阵是按 cuBLASLt 文档逐行制定的）；需要严格口径的调用方传入非空 `sizeWritten` 即可。

| 返回值 | 含义 |
|---|---|
| `ACLBLAS_STATUS_SUCCESS` | 查询成功（含 `sizeInBytes=0` 探测，以及 `sizeInBytes=0` 且 `sizeWritten=nullptr` 的组合）。 |
| `ACLBLAS_STATUS_INVALID_VALUE` | `transformDesc` 为空或描述符 magic 校验失败；或 `sizeInBytes` 非 0 而 `buf` 为空；或缓冲区过小（此时 `sizeWritten` 仍回传所需字节数，属相对 cuBLASLt 的宽松超集——cuBLASLt 文档规定 `sizeWritten` 仅在返回 `SUCCESS` 时有效）。 |
| `ACLBLAS_STATUS_NOT_SUPPORTED` | `attr` 不是已识别的属性。 |

#### aclblasLtLoggerSetFile()

```cpp
aclblasStatus_t aclblasLtLoggerSetFile(FILE* file);
```

设置日志输出文件句柄。注册后该文件句柄不得关闭，除非再次调用本函数切换到其他文件句柄。若从未调用本函数，日志默认输出到 stdout。

| 参数 | 说明 |
|---|---|
| `file` | 已打开且具有写权限的文件指针。 |

| 返回值 | 含义 |
|---|---|
| `ACLBLAS_STATUS_SUCCESS` | 设置成功。 |
| `ACLBLAS_STATUS_INVALID_VALUE` | `file` 为空指针。 |

#### aclblasLtLoggerSetLevel()

```cpp
aclblasStatus_t aclblasLtLoggerSetLevel(int level);
```

设置日志级别。仅在掩码允许且级别匹配时输出日志消息。取值见 `aclblasLtLogLevel_t`，有效范围为 [0, 5]。

| 参数 | 说明 |
|---|---|
| `level` | 日志级别，取值见 `aclblasLtLogLevel_t`。 |

| 返回值 | 含义 |
|---|---|
| `ACLBLAS_STATUS_SUCCESS` | 设置成功。 |
| `ACLBLAS_STATUS_INVALID_VALUE` | `level` 不是合法日志级别。 |

#### aclblasLtLoggerSetMask()

```cpp
aclblasStatus_t aclblasLtLoggerSetMask(int mask);
```

设置日志掩码，以位掩码形式控制各类消息的输出。取值为 `aclblasLtLogMask_t` 标志的按位 OR 组合（例如 `5` = Error + Hints）。

| 参数 | 说明 |
|---|---|
| `mask` | 日志掩码（`ACLBLASLT_LOG_MASK_*` 的按位 OR）。 |

| 返回值 | 含义 |
|---|---|
| `ACLBLAS_STATUS_SUCCESS` | 设置成功。 |

#### aclblasLtLoggerForceDisable()

```cpp
aclblasStatus_t aclblasLtLoggerForceDisable(void);
```

强制禁用日志。调用后整个进程生命周期内无法通过任何其他 Logger API 或环境变量重新启用日志。

| 返回值 | 含义 |
|---|---|
| `ACLBLAS_STATUS_SUCCESS` | 已成功禁用日志。 |

#### aclblasLtLoggerSetCallback()

```cpp
aclblasStatus_t aclblasLtLoggerSetCallback(aclblasLtLoggerCallback_t callback);
```

设置日志回调函数。设置后日志消息将传递给回调函数，而非写入文件或 stdout。传入 `nullptr` 可清除已设置的回调。

| 参数 | 说明 |
|---|---|
| `callback` | 回调函数指针，见 `aclblasLtLoggerCallback_t`。传 `nullptr` 清除回调。 |

| 返回值 | 含义 |
|---|---|
| `ACLBLAS_STATUS_SUCCESS` | 设置成功。 |

#### aclblasLtLoggerOpenFile()

```cpp
aclblasStatus_t aclblasLtLoggerOpenFile(const char* logFile);
```

按路径打开日志文件并设为日志输出目标。文件句柄由库内部管理，在重新配置日志输出或程序退出时自动关闭。

| 参数 | 说明 |
|---|---|
| `logFile` | 日志文件路径。 |

| 返回值 | 含义 |
|---|---|
| `ACLBLAS_STATUS_SUCCESS` | 文件打开成功。 |
| `ACLBLAS_STATUS_INVALID_VALUE` | `logFile` 为空指针。 |
| `ACLBLAS_STATUS_INTERNAL_ERROR` | 文件无法打开。 |

## aclBLAS Level 1 Function Reference

Level 1 接口在向量之间进行运算，典型操作包括向量缩放（scal）、向量加法（axpy）、点积（dot）、范数（nrm2）、元素交换（swap）等。

算子接口列表如下：

| 接口名 | 说明 |
|---|---|
| [aclblasSasum](../../blas/asum/README.md) | 实数向量绝对值之和 |
| [aclblasScasum](../../blas/asum/README.md) | 复数（complex64）向量绝对值分量之和（Ascend 950PR 支持） |
| [aclblasSaxpy](../../blas/axpy/README.md) | 单精度浮点 AXPY（y = αx + y） |
| [aclblasCaxpy](../../blas/axpy/README.md) | 复数 AXPY |
| [aclblasAxpyEx](../../blas/axpy_ex/README.md) | 混合精度向量 AXPY（alpha 为 FP32，x/y 支持 FP16/BF16/FP32） |
| [aclblasScopy](../../blas/copy/README.md) | 单精度浮点向量拷贝 |
| [aclblasCcopy](../../blas/copy/README.md) | 复数向量拷贝 |
| [aclblasScopy_legacy](../../blas/copy/README.md) | 单精度浮点向量拷贝（legacy 接口） |
| [aclblasSdot](../../blas/dot/README.md) | 实数向量点积 |
| [aclblasCdotu](../../blas/dot/README.md) | 无共轭复数点积 |
| [aclblasCdotc](../../blas/dot/README.md) | 共轭复数点积 |
| [aclblasDotEx](../../blas/dotex/README.md) | 扩展精度向量点积 |
| [aclblasIsamax](../../blas/iamax/README.md) | 查找向量中绝对值最大元素的索引 |
| [aclblasIcamax](../../blas/iamax/README.md) | 查找复数向量中绝对值最大元素的索引 |
| [aclblasIsamin](../../blas/iamin/README.md) | 查找向量中绝对值最小元素的索引 |
| [aclblasIcamin](../../blas/iamin/README.md) | 查找复数向量中模最小元素的索引 |
| [aclblasSnrm2](../../blas/nrm2/README.md) | 实数向量欧几里得范数 |
| [aclblasScnrm2](../../blas/nrm2/README.md) | 复数向量欧几里得范数 |
| [aclblasSnrm2Ex](../../blas/nrm2/README.md) | 扩展精度欧几里得范数（支持 FP16/FP32 输入） |
| [aclblasCsrot](../../blas/rot/README.md) | 复数向量平面旋转 |
| [aclblasSrot](../../blas/rot/README.md) | 单精度实数向量平面旋转 |
| [aclblasCrot](../../blas/rot/README.md) | 复数向量平面旋转（旋转正弦为复数，y 的更新使用其共轭） |
| [aclblasRotEx](../../blas/rotex/README.md) | 混合精度 Givens 向量旋转 |
| [aclblasSrotm](../../blas/rotm/README.md) | 实数向量 Modified Givens 旋转 |
| [aclblasSrotmg](../../blas/rotmg/README.md) | 构造修正 Givens 旋转参数 |
| [aclblasSrotg](../../blas/rotg/README.md) | 单精度构造 Givens 旋转参数 |
| [aclblasCrotg](../../blas/rotg/README.md) | 单精度复数构造 Givens 旋转参数 |
| [aclblasSscal](../../blas/scal/README.md) | 实数向量乘以标量 |
| [aclblasCscal](../../blas/scal/README.md) | 复数向量乘以复数标量 |
| [aclblasCsscal](../../blas/scal/README.md) | 复数向量乘以实数标量 |
| [aclblasScalex](../../blas/scalex/README.md) | 混合精度向量标量乘 |
| [aclblasSswap](../../blas/swap/README.md) | 实数向量交换 |
| [aclblasCswap](../../blas/swap/README.md) | 复数向量交换 |

## aclBLAS Level 2 Function Reference

Level 2 接口在矩阵与向量之间进行运算，典型操作包括通用矩阵-向量乘法（gemv）、对称矩阵-向量乘法（symv）、秩-1 更新（ger）、三角矩阵-向量乘法（trmv）等。

算子接口列表如下：

| 接口名 | 说明 |
|---|---|
| [aclblasSgbmv](../../blas/gbmv/README.md) | 单精度浮点带状矩阵-向量乘法 |
| [aclblasCgbmv](../../blas/gbmv/README.md) | 单精度复数带状矩阵-向量乘法 |
| [aclblasSgemv](../../blas/gemv/README.md) | 单精度浮点矩阵-向量乘法 |
| [aclblasCgemv](../../blas/gemv/README.md) | 复数矩阵-向量乘法 |
| [aclblasSgemvBatched](../../blas/gemv_batched/README.md) | 单精度批量矩阵-向量乘法 |
| [aclblasHSHgemvBatched](../../blas/gemv_batched/README.md) | FP16 入/出批量矩阵-向量乘法 |
| [aclblasHSSgemvBatched](../../blas/gemv_batched/README.md) | FP16 入/FP32 出批量矩阵-向量乘法 |
| [aclblasTSTgemvBatched](../../blas/gemv_batched/README.md) | BF16 入/BF16 出批量矩阵-向量乘法（T 精度变体） |
| [aclblasTSSgemvBatched](../../blas/gemv_batched/README.md) | BF16 入/FP32 出批量矩阵-向量乘法（T 精度变体） |
| [aclblasCgemvBatched](../../blas/gemv_batched/README.md) | 复数批量矩阵-向量乘法 |
| [aclblasSgemvStridedBatched](../../blas/gemv_strided_batched/README.md) | FP32 批量矩阵-向量跨步乘法 |
| [aclblasHSHgemvStridedBatched](../../blas/gemv_strided_batched/README.md) | FP16 入/出批量矩阵-向量跨步乘法 |
| [aclblasHSSgemvStridedBatched](../../blas/gemv_strided_batched/README.md) | FP16 入/FP32 出批量矩阵-向量跨步乘法 |
| [aclblasTSTgemvStridedBatched](../../blas/gemv_strided_batched/README.md) | BF16 入/出批量矩阵-向量跨步乘法（T 精度变体） |
| [aclblasTSSgemvStridedBatched](../../blas/gemv_strided_batched/README.md) | BF16 入/FP32 出批量矩阵-向量跨步乘法（T 精度变体） |
| [aclblasSger](../../blas/ger/README.md) | 单精度浮点矩阵秩-1 更新 |
| [aclblasCgeru](../../blas/ger/README.md) | 复数矩阵无共轭秩-1 更新 |
| [aclblasCgerc](../../blas/gerc/README.md) | 复数矩阵共轭秩-1 更新 |
| [aclblasSsbmv](../../blas/sbmv/README.md) | 单精度浮点对称带状矩阵-向量乘法 |
| [aclblasCsbmv](../../blas/sbmv/README.md#aclblascsbmv) | 单精度复数对称带状矩阵-向量乘法 |
| [aclblasChbmv](../../blas/sbmv/README.md#aclblaschbmv) | 单精度复数 Hermitian 带状矩阵-向量乘法 |
| [aclblasSspmv](../../blas/spmv/README.md) | 单精度浮点对称 packed 矩阵-向量乘法 |
| [aclblasChpmv](../../blas/spmv/README.md#aclblaschpmv) | 单精度复数 Hermitian packed 矩阵-向量乘法 |
| [aclblasSspr](../../blas/spr/README.md) | 单精度对称 packed 秩-1 更新 |
| [aclblasChpr](../../blas/hpr/README.md) | 单精度复数 Hermitian packed 秩-1 更新 |
| [aclblasSspr2](../../blas/spr2/README.md) | 单精度对称矩阵 packed 格式秩-2 更新 |
| [aclblasChpr2](../../blas/spr2/README.md) | 单精度复数 Hermitian packed 秩-2 更新 |
| [aclblasSsymv](../../blas/symv/README.md) | 单精度对称矩阵-向量乘法 |
| [aclblasCsymv](../../blas/symv/README.md) | 单精度复数对称矩阵-向量乘法 |
| [aclblasChemv](../../blas/symv/README.md) | 单精度复数 Hermitian 矩阵-向量乘法（支持 Atlas A2 / A3、Ascend 950PR） |
| [aclblasStbmv](../../blas/tbmv/README.md) | 单精度三角带状矩阵-向量乘法（标准接口） |
| [aclblasCtbmv](../../blas/tbmv/README.md) | 单精度复数三角带状矩阵-向量乘法（标准接口） |
| [aclblasStbmv_legacy](../../blas/tbmv/README.md) | 单精度三角带状矩阵-向量乘法（legacy 接口） |
| [aclblasStpmv](../../blas/tpmv/README.md) | 单精度三角压缩矩阵-向量乘法（标准接口） |
| [aclblasCtpmv](../../blas/tpmv/README.md) | 单精度复数三角压缩矩阵-向量乘法 |
| [aclblasStpmv_legacy](../../blas/tpmv/README.md) | 单精度三角压缩矩阵-向量乘法（legacy 接口） |
| [aclblasStpsv](../../blas/tpsv/README.md) | 单精度三角 packed 矩阵求解 |
| [aclblasCtpsv](../../blas/tpsv/README.md) | 单精度复数三角 packed 矩阵求解 |
| [aclblasStpttr](../../blas/tpttr/README.md) | 单精度压缩三角矩阵展开为常规矩阵 |
| [aclblasCtpttr](../../blas/tpttr/README.md#aclblasctpttr) | 单精度复数 packed 三角矩阵按列解包 |
| [aclblasStrmv](../../blas/trmv/README.md) | 实数三角矩阵-向量乘法 |
| [aclblasCtrmv](../../blas/trmv/README.md) | 复数三角矩阵-向量乘法 |
| [aclblasStrsv](../../blas/trsv/README.md) | 单精度三角矩阵求解 |
| [aclblasCtrsv](../../blas/trsv/README.md#aclblasctrsv) | 单精度复数三角矩阵求解 |
| [aclblasStbsv](../../blas/tbsv/README.md) | 单精度三角带状方程组求解 |
| [aclblasCtbsv](../../blas/tbsv/README.md) | 单精度复数三角带状方程组求解 |
| [aclblasStrttp](../../blas/trttp/README.md) | 单精度常规三角矩阵压缩为 packed 格式 |
| [aclblasCtrttp](../../blas/trttp/README.md#aclblasctrttp) | 单精度复数常规三角矩阵压缩为 packed 格式 |
| [aclblasSsyr](../../blas/syr/README.md) | 单精度对称秩-1 更新 |
| [aclblasCsyr](../../blas/syr/README.md) | 单精度复数对称秩-1 更新（不共轭） |
| [aclblasCher](../../blas/syr/README.md) | 单精度复数 Hermitian 秩-1 更新（Ascend 950PR / Ascend 950DT） |
| [aclblasSsyr2](../../blas/syr2/README.md) | 单精度对称秩-2 更新 |
| [aclblasCsyr2](../../blas/syr2/README.md) | 单精度复数对称秩-2 更新（不共轭） |
| [aclblasCher2](../../blas/syr2/README.md) | 单精度复数 Hermitian 秩-2 更新 |

## aclBLAS Level 3 Function Reference

Level 3 接口在矩阵之间进行运算，典型操作包括对称矩阵乘法（symm）、分组批量 GEMM、批量 LAPACK 分解与求解等。

算子接口列表如下：

| 接口名 | 说明 |
|---|---|
| [aclblasSgemm](../../blas/gemm/README.md) | 单精度浮点通用矩阵乘法 |
| [aclblasCgemm](../../blas/gemm/README.md) | 复数通用矩阵乘法 |
| [aclblasHgemm](../../blas/gemm/README.md#aclblashgemm) | 半精度浮点通用矩阵乘法（FLOAT32 累加） |
| [aclblasCgemm3m](../../blas/gemm/README.md#aclblascgemm3m) | 复数三乘法通用矩阵乘法（支持 Atlas A2 / A3、Ascend 950PR） |
| [aclblasSgemmBatched](../../blas/gemm_batched/README.md) | 单精度浮点批量矩阵乘法 |
| [aclblasCgemmBatched](../../blas/gemm_batched/README.md) | 单精度复数批量矩阵乘法 |
| [aclblasHgemmBatched](../../blas/gemm_batched/README.md#aclblashgemmbatched) | 半精度浮点批量矩阵乘法（Ascend 950PR 支持） |
| [aclblasHgemmStridedBatched](../../blas/gemm/README.md) | 半精度固定步长批量矩阵乘法（FP32 累加） |
| [aclblasSgemmStridedBatched](../../blas/gemm_strided_batched/README.md) | 单精度浮点批量矩阵跨步乘法 |
| [aclblasCgemmStridedBatched](../../blas/gemm_strided_batched/README.md) | 单精度复数批量矩阵跨步乘法 |
| [aclblasCgemm3mStridedBatched](../../blas/gemm/README.md) | 复数 3M 方法固定步长批量矩阵乘法 |
| [aclblasSgemm3m](../../blas/gemm3m/README.md) | 单精度 3M 方法矩阵乘法 |
| [aclblasSgemmGroupedBatched](../../blas/gemm_grouped_batched/README.md) | 单精度浮点分组批量矩阵乘法 |
| [aclblasSsyrk](../../blas/syrk/README.md) | 单精度对称秩-k 更新 |
| [aclblasCsyrk](../../blas/syrk/README.md) | 单精度复数对称秩-k 更新 |
| [aclblasSsyr2k](../../blas/syr2k/README.md) | 单精度浮点对称秩-2k 更新 |
| [aclblasCsyr2k](../../blas/syr2k/README.md) | 单精度复数对称秩-2k 更新 |
| [aclblasSsyrkx](../../blas/syrkx/README.md) | 单精度浮点对称秩-k 更新扩展（A≠B） |
| [aclblasCsyrkx](../../blas/syrkx/README.md) | 单精度复数对称秩-k 更新扩展（A≠B） |
| [aclblasCsyrkEx](../../blas/syrk/README.md) | 单精度复数对称秩-k 更新扩展（Atlas 950PR） |
| [aclblasCherk](../../blas/herk/README.md) | 单精度复数 Hermitian 秩-k 更新 |
| [aclblasCherkEx](../../blas/herk/README.md#aclblascherkex) | 单精度复数 Hermitian 秩-k 更新扩展（Ascend 950PR，支持 complex64 与 complex-int8 输入） |
| [aclblasCherk3mEx](../../blas/herk/README.md#aclblascherk3mex) | 单精度复数 3M（三乘法）Hermitian 秩-k 更新（Atlas 950PR），支持交错 complex-int8 和 complex64 输入 |
| [aclblasCherkx](../../blas/herkx/README.md) | 单精度复数 Hermitian 秩-k 更新扩展（A≠B） |
| [aclblasCher2k](../../blas/her2k/README.md) | 单精度复数 Hermitian 秩-2k 更新 |
| [aclblasSsymm](../../blas/symm/README.md) | 单精度浮点对称矩阵乘法 |
| [aclblasCsymm](../../blas/symm/README.md) | 单精度复数对称矩阵乘法 |
| [aclblasChemm](../../blas/hemm/README.md) | 单精度复数厄米特矩阵乘法 |
| [aclblasStrmm](../../blas/trmm/README.md) | 单精度浮点三角矩阵乘法 |
| [aclblasCtrmm](../../blas/trmm/README.md) | 单精度复数三角矩阵乘法 |
| [aclblasStrsm](../../blas/trsm/README.md#aclblasstrsm) | 单精度三角矩阵线性方程组求解 |
| [aclblasStrsmBatched](../../blas/trsmbatched/README.md) | 单精度浮点批量三角求解 |
| [aclblasCtrsmBatched](../../blas/trsmbatched/README.md) | 单精度复数批量三角求解（Atlas 950PR） |
| [aclblasSgelsBatched](../../blas/gels_batched/README.md) | 单精度批量最小二乘/最小范数求解 |
| [aclblasSgeqrfBatched](../../blas/geqrf_batched/README.md) | 单精度批量 QR 分解 |
| [aclblasSgetrfBatched](../../blas/getrf_batched/README.md) | 单精度批量 LU 分解（带部分主元选取） |
| [aclblasCgetrfBatched](../../blas/getrf_batched/arch35/README.md) | 单精度复数批量 LU 分解（带部分主元选取） |
| [aclblasSgetriBatched](../../blas/getri_batched/README.md) | 单精度批量矩阵求逆 |
| [aclblasCgetriBatched](../../blas/getri_batched/README.md) | 单精度复数批量矩阵求逆 |
| [aclblasSgetrsBatched](../../blas/getrs_batched/README.md) | 单精度批量线性方程组求解 |
| [aclblasSmatinvBatched](../../blas/matinv_batched/README.md) | 单精度批量矩阵求逆 |
| [aclblasCtrsm](../../blas/trsm/README.md#aclblasctrsm) | 单精度复数三角矩阵线性方程组求解（Ascend 950PR） |

## BLAS-like Extension

BLAS-like Extension 提供标准 BLAS Level 1/2/3 之外的矩阵扩展接口，包括对角矩阵乘法（DGMM）、矩阵加法（GEAM）、扩展 GEMM 和矩阵逐元素运算。`aclblasGemmEx`为19参数，含computeType/algo；`aclblasSgemmEx`和`aclblasCgemmEx`各17参数，含A/B/C的aclDataType，不含computeType/algo。支持类型组合以各架构实现说明为准。

算子接口列表如下：

| 接口名 | 说明 |
|---|---|
| [aclblasSgeam](../../blas/geam/README.md) | 单精度矩阵加法：C = alpha * op(A) + beta * op(B) |
| [aclblasCgeam](../../blas/geam/README.md) | 复数矩阵加法：C = alpha * op(A) + beta * op(B) |
| [aclblasSdgmm](../../blas/dgmm/README.md) | 对角矩阵与单精度矩阵相乘（按行或按列缩放） |
| [aclblasCdgmm](../../blas/dgmm/README.md) | 对角矩阵与复数矩阵相乘（当前支持 LEFT 模式） |
| [aclblasGemmEx](../../blas/gemm_ex/README.md) | 通用矩阵乘法扩展接口，支持 A/B/C 独立数据类型 |
| [aclblasSgemmEx](../../blas/gemm_ex/README.md) | 单精度通用矩阵乘法（支持转置与 alpha/beta 缩放） |
| [aclblasCgemmEx](../../blas/gemm_ex/README.md) | 扩展复数通用矩阵乘法，A/B/C 可独立指定元素类型 |
| [aclblasGemmBatchedEx](../../blas/gemm_batched_ex/README.md) | 通用矩阵乘法批量扩展接口 |
| [aclblasGemmStridedBatchedEx](../../blas/gemm_strided_batched_ex/README.md) | 通用矩阵乘法跨步批量扩展接口 |
| [aclblasGemmGroupedBatchedEx](../../blas/gemm_grouped_batched_ex/README.md) | 通用矩阵乘法分组批量扩展接口 |
| [aclblasComplexMatDot](../../extensions/complexmatdot/README.md) | 复数矩阵逐元素点乘 |

## aclBLASLt Datatypes Reference

### aclblasLtLoggerCallback_t

日志回调函数指针类型。通过 `aclblasLtLoggerSetCallback` 设置后，库内日志消息将通过该回调输出，替代文件或 stdout 输出。

```c
typedef void (*aclblasLtLoggerCallback_t)(int logLevel,
                                          const char* functionName,
                                          const char* message);
```

| 参数 | 说明 |
|---|---|
| `logLevel` | 日志消息的级别，见 `aclblasLtLogLevel_t`。 |
| `functionName` | 产生该日志的 API 函数名。 |
| `message` | 日志消息文本（以 null 结尾）。 |

### aclblasLtLogLevel_t

aclBLASLt 日志级别枚举。与 cuBLASLt 的 `CUBLASLT_LOG_LEVEL` 取值一一对应。

| 取值 | 含义 |
|---|---|
| `ACLBLASLT_LOG_LEVEL_OFF` (0) | 禁用日志（默认）。 |
| `ACLBLASLT_LOG_LEVEL_ERROR` (1) | 仅记录错误。 |
| `ACLBLASLT_LOG_LEVEL_TRACE` (2) | 记录启动 kernel 的 API 调用参数与关键信息。 |
| `ACLBLASLT_LOG_LEVEL_HINTS` (3) | 记录可能提升性能的提示。 |
| `ACLBLASLT_LOG_LEVEL_INFO` (4) | 记录库执行的通用信息。 |
| `ACLBLASLT_LOG_LEVEL_API_TRACE` (5) | 记录所有 API 调用的参数与关键信息。 |

### aclblasLtLogMask_t

aclBLASLt 日志掩码位标志枚举，按位组合控制各类消息的输出。与 cuBLASLt 的 `CUBLASLT_LOG_MASK` 取值一一对应。

| 取值 | 含义 |
|---|---|
| `ACLBLASLT_LOG_MASK_OFF` (0) | 关闭。 |
| `ACLBLASLT_LOG_MASK_ERROR` (1) | 错误消息。 |
| `ACLBLASLT_LOG_MASK_TRACE` (2) | kernel 启动追踪。 |
| `ACLBLASLT_LOG_MASK_HINTS` (4) | 性能提示。 |
| `ACLBLASLT_LOG_MASK_INFO` (8) | 通用信息。 |
| `ACLBLASLT_LOG_MASK_API_TRACE` (16) | API 追踪。 |

### aclblasLtOrder_t

指定矩阵的内存布局 order。用于 `ACLBLASLT_MATRIX_LAYOUT_ORDER` 属性。

| 取值 | 含义 |
|---|---|
| `ACLBLASLT_ORDER_COL` (0) | 列主序（column major）。 |
| `ACLBLASLT_ORDER_ROW` (1) | 行主序（row major）。 |
| `ACLBLASLT_ORDER_COL32` (2) | 32 列复合分块，分块内列主序。 |
| `ACLBLASLT_ORDER_COL4_4R2_8C` (3) | 32 列 8 行复合量化分块。 |
| `ACLBLASLT_ORDER_COL32_2R_4R4` (4) | 32 列 32 行复合量化分块。 |

### aclblasLtPropertyType_t

`aclblasLtGetProperty` 查询的库属性类型。

| 取值 | 含义 |
|---|---|
| `ACLBLASLT_PROPERTY_MAJOR_VERSION` (0) | 主版本号。 |
| `ACLBLASLT_PROPERTY_MINOR_VERSION` (1) | 次版本号。 |
| `ACLBLASLT_PROPERTY_PATCH_LEVEL` (2) | 补丁版本号。 |

### aclblasLtEpilogue_t

指定矩阵乘法结果的后处理（epilogue）融合操作，通过 `ACLBLASLT_MATMUL_DESC_EPILOGUE` 属性设置。取值为位掩码，可组合（例如 `BIAS | RELU` = 6）。`AUX` 类变体会将 GEMM 原始结果写入辅助缓冲区。

| 取值 | 含义 |
|---|---|
| `ACLBLASLT_EPILOGUE_DEFAULT` (1) | 无特殊后处理；必要时执行 scale / 量化。 |
| `ACLBLASLT_EPILOGUE_RELU` (2) | 对结果逐点应用 ReLU（`x := max(x, 0)`）。 |
| `ACLBLASLT_EPILOGUE_BIAS` (4) | 广播偏置向量并相加；偏置长度须等于 D 的行数且 stride 为 1。 |
| `ACLBLASLT_EPILOGUE_RELU_BIAS` (6) | 先加偏置，再应用 ReLU。 |
| `ACLBLASLT_EPILOGUE_GELU` (32) | 对结果逐点应用 GELU（`x := GELU(x)`）。 |
| `ACLBLASLT_EPILOGUE_GELU_BIAS` (36) | 先加偏置，再应用 GELU。 |
| `ACLBLASLT_EPILOGUE_RELU_AUX` (130) | 输出 GEMM 原始结果至辅助缓冲区，再应用 ReLU。 |
| `ACLBLASLT_EPILOGUE_RELU_AUX_BIAS` (134) | 输出加偏置后的 GEMM 结果至辅助缓冲区，再应用 ReLU。 |
| `ACLBLASLT_EPILOGUE_DRELU` (136) | 应用 ReLU 梯度变换，需额外辅助输入。 |
| `ACLBLASLT_EPILOGUE_DRELU_BGRAD` (152) | 应用 ReLU 梯度变换并对偏置求梯度，需额外辅助输入。 |
| `ACLBLASLT_EPILOGUE_GELU_AUX` (160) | 输出 GEMM 原始结果至辅助缓冲区，再应用 GELU。 |
| `ACLBLASLT_EPILOGUE_GELU_AUX_BIAS` (164) | 输出加偏置后的 GEMM 结果至辅助缓冲区，再应用 GELU。 |
| `ACLBLASLT_EPILOGUE_DGELU` (192) | 应用 GELU 梯度变换，需额外辅助输入。 |
| `ACLBLASLT_EPILOGUE_DGELU_BGRAD` (208) | 应用 GELU 梯度变换并对偏置求梯度，需额外辅助输入。 |
| `ACLBLASLT_EPILOGUE_BGRADA` (256) | 对 A 求偏置梯度并输出 GEMM 结果。 |
| `ACLBLASLT_EPILOGUE_BGRADB` (512) | 对 B 求偏置梯度并输出 GEMM 结果。 |
| `ACLBLASLT_EPILOGUE_SIGMOID` (1024) | 对结果逐点应用 sigmoid 激活函数。 |
| `ACLBLASLT_EPILOGUE_SWISH_EXT` (65536) | 对结果逐点应用 Swish（`x := Swish(x, 1)`）。 |
| `ACLBLASLT_EPILOGUE_SWISH_BIAS_EXT` (65540) | 先加偏置，再应用 Swish。 |
| `ACLBLASLT_EPILOGUE_CLAMP_EXT` (131072) | 对结果逐点 clamp（`x := max(alpha, min(x, beta))`）。 |
| `ACLBLASLT_EPILOGUE_CLAMP_BIAS_EXT` (131076) | 先加偏置，再 clamp。 |
| `ACLBLASLT_EPILOGUE_CLAMP_AUX_EXT` (131200) | 输出 GEMM 原始结果至辅助缓冲区，再 clamp。 |
| `ACLBLASLT_EPILOGUE_CLAMP_AUX_BIAS_EXT` (131204) | 输出加偏置后的 GEMM 结果至辅助缓冲区，再 clamp。 |

### aclblasLtMatrixLayoutAttribute_t

矩阵 layout 描述符的可配置属性，用于 `aclblasLtMatrixLayoutSetAttribute` / `aclblasLtMatrixLayoutGetAttribute`。数值与 cuBLASLt `cublasLtMatrixLayoutAttribute_t` 子集 0~6 实测权威值一一对应（跨 CUDA 11.0.3~13.2.0 稳定，迁移友好）；cuBLASLt 的 `PLANE_OFFSET`(7)/`BATCH_MODE`(8) 无仓内对应物、有意不纳入枚举，子集外任何取值 Set/Get 一律返回 `NOT_SUPPORTED`。

| 取值 | 含义 | 数据类型 | 默认值 |
|---|---|---|---|
| `ACLBLASLT_MATRIX_LAYOUT_TYPE` (0) | 矩阵数据类型，见 `aclDataType`。 | `uint32_t` | 创建时指定 |
| `ACLBLASLT_MATRIX_LAYOUT_ORDER` (1) | 内存 order，见 `aclblasLtOrder_t`。 | `int32_t` | `ACLBLASLT_ORDER_COL` |
| `ACLBLASLT_MATRIX_LAYOUT_ROWS` (2) | 行数。 | `uint64_t` | 创建时指定 |
| `ACLBLASLT_MATRIX_LAYOUT_COLS` (3) | 列数。 | `uint64_t` | 创建时指定 |
| `ACLBLASLT_MATRIX_LAYOUT_LD` (4) | leading dimension（元素数）。 | `int64_t` | 创建时指定 |
| `ACLBLASLT_MATRIX_LAYOUT_BATCH_COUNT` (5) | batch 数量。 | `int32_t` | 1 |
| `ACLBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET` (6) | strided-batch 偏移（元素数）。 | `int64_t` | 0 |

### aclblasLtMatmulDescAttribute_t

矩阵乘法描述符的可配置属性，用于 `aclblasLtMatmulDescSetAttribute` / `aclblasLtMatmulDescGetAttribute`。

| 取值 | 含义 | 数据类型 | 默认值 |
|---|---|---|---|
| `ACLBLASLT_MATMUL_DESC_TRANSA` (0) | 对矩阵 A 的变换操作，见 `aclblasOperation_t`。 | `int32_t` | `ACLBLAS_OP_N` |
| `ACLBLASLT_MATMUL_DESC_TRANSB` (1) | 对矩阵 B 的变换操作，见 `aclblasOperation_t`。 | `int32_t` | `ACLBLAS_OP_N` |
| `ACLBLASLT_MATMUL_DESC_EPILOGUE` (2) | epilogue 后处理，见 `aclblasLtEpilogue_t`。 | `uint32_t` | `ACLBLASLT_EPILOGUE_DEFAULT` |
| `ACLBLASLT_MATMUL_DESC_BIAS_POINTER` (3) | 设备侧偏置 / 偏置梯度向量指针。 | `void*` / `const void*` | NULL |
| `ACLBLASLT_MATMUL_DESC_BIAS_DATA_TYPE` (4) | 偏置向量数据类型，可同 D 矩阵或 scale 类型。 | `int32_t`（`aclDataType`） | — |
| `ACLBLASLT_MATMUL_DESC_A_SCALE_POINTER` (5) | A 的 scale 因子设备指针；为 NULL 时视为 1。 | `void*` / `const void*` | NULL |
| `ACLBLASLT_MATMUL_DESC_B_SCALE_POINTER` (6) | 同 A_SCALE_POINTER，作用于矩阵 B。 | `void*` / `const void*` | NULL |
| `ACLBLASLT_MATMUL_DESC_C_SCALE_POINTER` (7) | 同 A_SCALE_POINTER，作用于矩阵 C。 | `void*` / `const void*` | NULL |
| `ACLBLASLT_MATMUL_DESC_D_SCALE_POINTER` (8) | 同 A_SCALE_POINTER，作用于矩阵 D。 | `void*` / `const void*` | NULL |
| `ACLBLASLT_MATMUL_DESC_EPILOGUE_AUX_SCALE_POINTER` (9) | 同 A_SCALE_POINTER，作用于辅助缓冲区。 | `void*` / `const void*` | NULL |
| `ACLBLASLT_MATMUL_DESC_EPILOGUE_AUX_POINTER` (10) | epilogue 辅助缓冲区设备指针。 | `void*` / `const void*` | NULL |
| `ACLBLASLT_MATMUL_DESC_EPILOGUE_AUX_LD` (11) | 辅助缓冲区的 leading dimension。 | `int64_t` | — |
| `ACLBLASLT_MATMUL_DESC_EPILOGUE_AUX_BATCH_STRIDE` (12) | 辅助缓冲区的 batch stride。 | `int64_t` | — |
| `ACLBLASLT_MATMUL_DESC_POINTER_MODE` (13) | alpha / beta 的传递方式（host / device / 向量）。 | `int32_t` | host |
| `ACLBLASLT_MATMUL_DESC_AMAX_D_POINTER` (14) | 完成时写入 D 矩阵绝对值最大值的设备指针。 | `void*` / `const void*` | NULL |
| `ACLBLASLT_MATMUL_DESC_EPILOGUE_AUX_DATA_TYPE` (22) | 辅助向量数据类型；默认使用 D 矩阵类型。 | `int32_t`（`aclDataType`） | D 矩阵类型 |
| `ACLBLASLT_MATMUL_DESC_A_SCALE_MODE` (31) | A 的 scale 因子解释方式。 | `int32_t` | — |
| `ACLBLASLT_MATMUL_DESC_B_SCALE_MODE` (32) | B 的 scale 因子解释方式。 | `int32_t` | — |
| `ACLBLASLT_MATMUL_DESC_COMPUTE_INPUT_TYPE_A_EXT` (100) | 输入 A 参与计算的数据类型。 | `int32_t` | — |
| `ACLBLASLT_MATMUL_DESC_COMPUTE_INPUT_TYPE_B_EXT` (101) | 输入 B 参与计算的数据类型。 | `int32_t` | — |
| `ACLBLASLT_MATMUL_DESC_EPILOGUE_ACT_ARG0_EXT` (102) | 激活函数的第一个附加参数。 | `float` | — |
| `ACLBLASLT_MATMUL_DESC_EPILOGUE_ACT_ARG1_EXT` (103) | 激活函数的第二个附加参数。 | `float` | — |

### aclblasLtMatrixTransformDescAttribute_t

矩阵变换描述符的可配置属性，用于 `aclblasLtMatrixTransformDescSetAttribute` / `aclblasLtMatrixTransformDescGetAttribute`。

| 取值 | 含义 | 数据类型 | 默认值 |
|---|---|---|---|
| `ACLBLASLT_MATRIX_TRANSFORM_DESC_SCALE_TYPE` (0) | 计算（scale）数据类型，创建时指定。 | `int32_t`（`aclDataType`） | 创建时指定 |
| `ACLBLASLT_MATRIX_TRANSFORM_DESC_POINTER_MODE` (1) | alpha / beta 的传递方式。**仅接受 host**（`ACLBLASLT_POINTER_MODE_HOST`=0）：本库标量执行链恒按主机指针解引用 alpha/beta，设 device 取值在 `SetAttribute` 阶段返回 `NOT_SUPPORTED`（cuBLASLt 支持 device，属有意偏差）。 | `int32_t` | host |
| `ACLBLASLT_MATRIX_TRANSFORM_DESC_TRANSA` (2) | 对矩阵 A 的变换操作，见 `aclblasOperation_t`。Set 阶段校验白名单 `ACLBLAS_OP_N` / `ACLBLAS_OP_T` / `ACLBLAS_OP_C`（C 按 T 处理），越界返回 `INVALID_VALUE`。 | `int32_t` | `ACLBLAS_OP_N` |
| `ACLBLASLT_MATRIX_TRANSFORM_DESC_TRANSB` (3) | 对矩阵 B 的变换操作，见 `aclblasOperation_t`。Set 阶段校验白名单同 `TRANSA`，越界返回 `INVALID_VALUE`。 | `int32_t` | `ACLBLAS_OP_N` |

### aclblasLtMatmulPreferenceAttribute_t

矩阵乘法算法搜索偏好的可配置属性，用于 `aclblasLtMatmulPreferenceSetAttribute` / `aclblasLtMatmulPreferenceGetAttribute`。

`ACLBLASLT_MATMUL_PREF_SEARCH_MODE` 的取值语义为**仓内自定义**，与 cuBLASLt `cublasLtMatmulSearch_t` 存在分叉：仓内 0/1/2 分别为「启发式 / 穷举 / 快速」，而 cuBLASLt 中 0=`CUBLASLT_SEARCH_BEST_FIT`、1=`CUBLASLT_SEARCH_LIMITED_BY_ALGO_ID`（「只为预配置的 algo id 寻找最佳配置」）、2~7 为保留值。因此从 cuBLASLt 迁移、传入 `CUBLASLT_SEARCH_LIMITED_BY_ALGO_ID`(1) 的代码在本仓会被解释为「穷举」，传入 cuBLASLt 保留值 2 会被解释为「快速」；仅 0 在两侧同义、可移植。该分叉当前为**潜伏**状态：仓内无任何执行路径消费已存储的搜索模式（`SetAttribute` 存、`GetAttribute` 读回，heuristic 不读取），故不影响任何返回结果；在此披露是因为一旦有消费方落地即会生效。

`ACLBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES` 的默认值 32MB 是**相对 cuBLASLt 的有意偏差**（cuBLASLt 默认为 0，即「不允许 workspace」）：本仓 `aclblasLtMatmulAlgoInit` 会给每个算法打上 `max_workspace_bytes = 32MB` 标记，而 `aclblasLtMatmul` 会以该标记校验 `workspaceSizeInBytes`；若照搬 cuBLASLt 的 0 默认值，`Create`/`Init` 得到的默认偏好将拒绝全部候选算法。

**0 值预算的语义按构建目标不同**：arch35（Ascend 950 系列）实现把 0 读作「关闭预算过滤」（即无上限），arch22（Atlas A2/A3 系列）实现与 cuBLASLt 一致、把 0 读作「零字节预算」。因此从 cuBLASLt 迁移、以 `SetAttribute(MAX_WORKSPACE_BYTES, 0)` 表达「不要 workspace」的代码，在 arch35 上反而会拿到需要 workspace 的候选算法，随后按 cuBLASLt 习惯传 0 字节 workspace 调用 `aclblasLtMatmul` 会得到 `INVALID_VALUE`；此类调用方应改为读取 `heuristicResultsArray[i].workspaceSize` 并按其分配。

| 取值 | 含义 | 数据类型 | 默认值 |
|---|---|---|---|
| `ACLBLASLT_MATMUL_PREF_SEARCH_MODE` (0) | 搜索模式：0=启发式，1=穷举，2=快速。**仓内自定义语义**，1/2 与 cuBLASLt `cublasLtMatmulSearch_t` 分叉（见上）；当前无执行路径消费该值。 | `uint32_t` | 0 |
| `ACLBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES` (1) | 允许的最大 workspace 字节数；0 值语义按构建目标不同（见上）。 | `uint64_t` | 32MB（`32*1024*1024`）；cuBLASLt 默认为 0 |
| `ACLBLASLT_MATMUL_PREF_MAX` (2) | repo-local 哨兵（cuBLASLt 无此哨兵），**不是可读写属性**：以该取值调用 Set/Get 与子集外任意取值一样返回 `NOT_SUPPORTED`。数值与 cuBLASLt `MATH_MODE_MASK`(2，已废弃) 重合，本库不提供该属性，迁移代码传该数值得到的是响亮拒绝而非静默误解释。 | — | — |

### aclblasLtMatmulTile_t

矩阵乘法 L1 Tile 的 M×N 形状枚举。仅包含内部 tile 候选列表中实际存在的 M×N 组合；K 维度不编码（受 `PackedAlgo` 16 字节布局限制）。用于 `ACLBLASLT_ALGO_CONFIG_TILE_ID` 属性。

| 取值 | 含义 |
|---|---|
| `ACLBLASLT_MATMUL_TILE_UNDEFINED` (0) | 未定义，由 heuristic 决定。 |
| `ACLBLASLT_MATMUL_TILE_128x128` (1) | 128×128（l1mDiv16=8, l1nDiv16=8）。 |
| `ACLBLASLT_MATMUL_TILE_128x256` (2) | 128×256（l1mDiv16=8, l1nDiv16=16）。 |
| `ACLBLASLT_MATMUL_TILE_256x128` (3) | 256×128（l1mDiv16=16, l1nDiv16=8）。 |
| `ACLBLASLT_MATMUL_TILE_256x256` (4) | 256×256（l1mDiv16=16, l1nDiv16=16）。 |

### aclblasLtMatmulStages_t

矩阵乘法流水级数（buffer 深度）枚举。映射到 `PackedAlgo.numBuffers`。用于 `ACLBLASLT_ALGO_CONFIG_STAGES_ID` 属性。

| 取值 | 含义 |
|---|---|
| `ACLBLASLT_MATMUL_STAGES_UNDEFINED` (0) | 自动选择（Set 时为 no-op）。 |
| `ACLBLASLT_MATMUL_STAGES_1` (1) | 单缓冲。 |
| `ACLBLASLT_MATMUL_STAGES_2` (2) | 双缓冲。 |
| `ACLBLASLT_MATMUL_STAGES_3` (3) | 三级流水。 |
| `ACLBLASLT_MATMUL_STAGES_4` (4) | 四级流水。 |

### aclblasLtReductionScheme_t

SplitK 归约方案枚举。映射到 `PackedAlgo.flags` 低 2 位。用于 `ACLBLASLT_ALGO_CONFIG_REDUCTION_SCHEME` 属性。Phase 1 仅完成 flags 字段读写，matmul 计算路径尚未消费。

| 取值 | 含义 |
|---|---|
| `ACLBLASLT_REDUCTION_SCHEME_NONE` (0) | 无归约（splitK=1）。 |
| `ACLBLASLT_REDUCTION_SCHEME_INPLACE` (1) | 原地归约（预留）。 |
| `ACLBLASLT_REDUCTION_SCHEME_WORKSPACE` (2) | 使用 workspace 归约（预留）。 |

### aclblasLtMatmulAlgoConfigAttributes_t

矩阵乘法算法配置属性枚举，用于 `aclblasLtMatmulAlgoConfigSetAttribute` / `aclblasLtMatmulAlgoConfigGetAttribute`。

| 取值 | 含义 | 数据类型 | 默认值 |
|---|---|---|---|
| `ACLBLASLT_ALGO_CONFIG_ID` (0) | 只读。算法索引，由 AlgoInit / ConfigSet 维护。 | `int32_t` | arch22：`0x22000000`（H0）；arch35：`0x00808201` |
| `ACLBLASLT_ALGO_CONFIG_TILE_ID` (1) | L1 Tile M×N 形状，见 `aclblasLtMatmulTile_t`。 | `uint32_t` | `TILE_128x128` |
| `ACLBLASLT_ALGO_CONFIG_STAGES_ID` (2) | 流水级数，见 `aclblasLtMatmulStages_t`。 | `uint32_t` | `STAGES_1` |
| `ACLBLASLT_ALGO_CONFIG_SPLITK_NUM` (3) | K 维切分数，范围 [1, 255]。 | `uint32_t` | 1 |
| `ACLBLASLT_ALGO_CONFIG_REDUCTION_SCHEME` (4) | SplitK 归约方案，见 `aclblasLtReductionScheme_t`。 | `uint32_t` | `NONE` |
| `ACLBLASLT_ALGO_CONFIG_CUSTOM_OPTION` (5) | dispatch policy（0=sync, 1=pingpong, 2=multi_stage）。 | `uint32_t` | 0 |
| `ACLBLASLT_ALGO_CONFIG_INNER_SHAPE_ID` (6) | 内部 MMA 形状（当前不支持，Set/Get 返回 `NOT_SUPPORTED`）。 | `uint16_t` | — |

### aclblasLtMatmulAlgoCapAttributes_t

矩阵乘法算法能力查询属性枚举，用于 `aclblasLtMatmulAlgoCapGetAttribute`。数值与 cuBLASLt `cublasLtMatmulAlgoCapAttributes_t` 实测权威值一一对应（0~6 + `CUSTOM_OPTION_MAX`=7 + `STAGES_IDS`=13，跨 CUDA 11.0.3~13.2.0 稳定，迁移友好）；cuBLASLt 其余属性（8~12、14~23：`MATHMODE_IMPL`/`GAUSSIAN_IMPL`/`CUSTOM_MEMORY_ORDER`/`POINTER_MODE_MASK`/`EPILOGUE_MASK`/`LD_NEGATIVE`/`NUMERICAL_IMPL_FLAGS`/`MIN_ALIGNMENT_*`/`ATOMIC_SYNC`/13.x 新增）无仓内对应物、不纳入枚举，子集外任何取值查询一律返回 `NOT_SUPPORTED`。`ACLBLASLT_ALGO_CAP_MAX`(=14) 为 repo-local 哨兵（cuBLASLt 无此哨兵）；本库对 14 返回 `NOT_SUPPORTED`。该数值与 cuBLASLt `LD_NEGATIVE`(14) 重合，但本库不提供该属性（cuBLASLt 中该属性受支持、查询返回 `SUCCESS`）。能力值口径 = 混合口径：实现能力类 cap（`SPLITK_SUPPORT`/`REDUCTION_SCHEME_MASK`/`STRIDED_BATCH_SUPPORT`）报实际实现能力；接受域类 cap（`STAGES_IDS`/`CUSTOM_OPTION_MAX`）报 Host API 接受域（与 `ConfigSet/GetAttribute` 自洽，对齐各自 cuBLASLt 官方措辞）；记录配置与 kernel 生效行为的已知差异逐项注记如下。

| 取值 | 含义 | 数据类型 | 能力值 |
|---|---|---|---|
| `ACLBLASLT_ALGO_CAP_SPLITK_SUPPORT` (0) | 是否支持 split-K。口径 = 实现能力（cuBLASLt 官方语义 "split-K implementation is supported"）：当前 kernel 集无 split-K reduction stage、FP32 tiling 路径不消费 splitK，故恒 0；与 `REDUCTION_SCHEME_MASK`=0 自洽（无归约实现即无 split-K 执行）。注：`ConfigSetSplitK` 仍接受 [1,255]、algoId 编码域 {1,2,3}，splitK>1 被记录但不以真实 split 执行。 | `uint32_t` | `0` |
| `ACLBLASLT_ALGO_CAP_REDUCTION_SCHEME_MASK` (1) | 支持的归约方案位掩码，语义对齐 cuBLASLt = 受支持的 `aclblasLtReductionScheme_t` 枚举值按位或（NONE=0 不占位）；INPLACE/WORKSPACE 无实现、不支持，故恒 0；与 SPLITK_SUPPORT=0 自洽（无归约实现即无 split-K 执行）。迁移检查示例：`mask & ACLBLASLT_REDUCTION_SCHEME_INPLACE == 0` → INPLACE 不支持。 | `uint32_t` | `0` |
| `ACLBLASLT_ALGO_CAP_CTA_SWIZZLING_SUPPORT` (2) | CTA swizzling 支持。本库无 CTA swizzling 概念。 | `uint32_t` | `0` |
| `ACLBLASLT_ALGO_CAP_STRIDED_BATCH_SUPPORT` (3) | strided batch 支持。layout 的 `BATCH_COUNT`/`STRIDED_BATCH_OFFSET` 属性可存取，但 `aclblasLtMatmul` 计算路径不消费 batch 字段（仅单矩阵），故为 0。 | `uint32_t` | `0` |
| `ACLBLASLT_ALGO_CAP_OUT_OF_PLACE_RESULT_SUPPORT` (4) | out-of-place 结果支持：`aclblasLtMatmul` 支持 in-place（C==D）与 out-of-place（C!=D）。 | `uint32_t` | `1` |
| `ACLBLASLT_ALGO_CAP_UPLO_SUPPORT` (5) | uplo/三角属性支持。matmul 描述符无 uplo/三角属性。 | `uint32_t` | `0` |
| `ACLBLASLT_ALGO_CAP_TILE_IDS` (6) | 全部支持的 L1 tile 形状 id（升序），即 `aclblasLtMatmulTile_t` 全量（128×128..256×256）。探长（`capAttributeSize=0`）可得所需字节数 16。注：FP32 tiling 路径仅消费 N/K tile、不消费 M tile（`ApplyAlgoTilingOverrideFp32`），256 M tile 仅按接受域/编码域上报。 | `uint32_t` 数组 | `{1,2,3,4}`（16 字节） |
| `ACLBLASLT_ALGO_CAP_CUSTOM_OPTION_MAX` (7) | `ConfigSetCustomOption` 接受域上界。 | `uint32_t` | `2` |
| `ACLBLASLT_ALGO_CAP_STAGES_IDS` (13) | 全部支持的流水级数（升序）= `ConfigSetStages` 接受域 [1,4]。注：stages 解码记录，但当前 FP32 tiling 路径不生效。 | `uint32_t` 数组 | `{1,2,3,4}`（16 字节） |

## aclBLASLt Function Reference

aclBLASLt 提供描述符风格的矩阵乘法与矩阵变换能力，支持多种数据类型、内存布局（order）及 epilogue 融合，适用于大模型推理等场景。

| 接口名 | 说明 |
|---|---|
| [aclblasLtMatmul](../../blasLt/README.md) | 矩阵乘法 D = α·op(A)·op(B) + β·C，支持 FP32/MXFP8/MXFP4 等 |
| [aclblasLtMatrixTransform](../../blasLt/matrix_transform/README.md) | 矩阵转置、缩放、加法及 layout/dtype 转换 |
