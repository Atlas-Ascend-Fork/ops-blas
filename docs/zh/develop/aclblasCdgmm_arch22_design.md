# aclblasCdgmm（arch22）列主序与 LEFT/RIGHT 对齐设计文档

文档头信息表：

| 项目 | 内容 |
| --- | --- |
| 变更对象 | `aclblasCdgmm`（arch22 / Atlas A2、A3） |
| 变更类型 | 语义对齐（行主序、仅 LEFT → 列主序、LEFT/RIGHT、cuBLAS 对齐） |
| 参考实现 | `blas/dgmm/arch35/`（Ascend 950PR 列主序实现）、cuBLAS `cublasCdgmm` |
| 适配硬件 | Atlas A2/A3（`arch22`，dav-2201）；验证平台 `ascend910b3` |
| CANN 版本 | 9.1.0 |
| 代码目标目录 | `blas/dgmm/arch22/`、`test/dgmm/cdgmm/arch22/` |
| 代码提交分支 | `feat/cdgmm-arch22-cublas-align` |
| 文档分支 | `docs/cdgmm-arch22-cublas-align-design` |
| 文档状态 | 设计说明；代码、测试与上板验证证据见上述代码分支 |

# 需求背景

## 需求来源

`aclblasCdgmm` 是复数对角矩阵缩放算子。历史上 arch22 实现采用**行主序、仅支持 LEFT**的私有契约，与 arch35（Ascend 950PR）以及 cuBLAS `cublasCdgmm` 的列主序、LEFT/RIGHT 语义不一致：同一个 `aclblasCdgmm` 调用在不同产品线上对同一块内存的解释不同，迁移与跨产品线复用成本高。

本次变更把 arch22 的语义对齐到 arch35 / cuBLAS：

1. 存储改为**列主序**：`A(i,j) = A[i + j·lda]`，`C(i,j) = C[i + j·ldc]`；
2. 同时支持 **LEFT 与 RIGHT**；
3. `x` 的逻辑长度在 LEFT 时为 `m`、RIGHT 时为 `n`，`incx` 支持正负；
4. 前导维约束改为 `lda/ldc ≥ max(1, m)`；
5. 校验顺序、错误码与空矩阵/原地语义对齐 950PR 任务书。

## 现状分析

- `include/cann_ops_blas.h` 中的 `aclblasCdgmm` 声明保持不变，两条产品线共用同一符号。
- arch35（950PR）已实现列主序 LEFT/RIGHT，作为语义基准。
- arch22 旧实现（`blas/dgmm/arch22/cdgmm_*`）为行主序、RIGHT 返回 `NOT_SUPPORTED`、`lda/ldc ≥ max(1,n)`、非法 mode 返回 `INVALID_ENUM`，且 kernel 只在 LEFT 下按行处理。
- 测试侧 `test/dgmm/cdgmm/arch22/` 的 golden、数据生成、wrapper 与 CSV 均按行主序编写，需要同步改造；`test/dgmm/cdgmm/arch35/` 有独立的 golden/param，不受影响。

## 语义契约

| 参数 | 含义 | 约束 / 异常行为 |
| --- | --- | --- |
| handle | 句柄，携带 stream | 为空返回 `HANDLE_IS_NULLPTR` |
| mode | LEFT / RIGHT | 非 LEFT/RIGHT 返回 `INVALID_VALUE` |
| m, n | A/C 行列数 | 任一为负返回 `INVALID_VALUE`；任一为 0 为合法 no-op |
| A | 列主序复数矩阵 | `m>0 && n>0` 时不可为空；只读 |
| lda | A 的列主维 | `< max(1,m)` 返回 `INVALID_VALUE` |
| x | 对角向量 | LEFT 逻辑长度 m，RIGHT 逻辑长度 n；`m>0 && n>0` 时不可为空 |
| incx | x 的有符号步长 | `incx==0` 返回 `INVALID_VALUE`；负数合法 |
| C | 列主序复数输出 | `m>0 && n>0` 时不可为空；可与 A 同址（原地） |
| ldc | C 的列主维 | `< max(1,m)` 返回 `INVALID_VALUE` |

数学定义：

~~~text
LEFT : C(i,j) = x(idx(i)) · A(i,j)
RIGHT: C(i,j) = A(i,j) · x(idx(j))

idx(k) = k · incx                (incx > 0)
       = (L - 1 - k) · |incx|    (incx < 0)，L = m(LEFT) / n(RIGHT)
~~~

复数乘法按 float32 展开：`(ar·xr − ai·xi, ar·xi + ai·xr)`。

## 口径裁决

1. **校验顺序**：handle → mode → m → n → incx → lda → ldc → 空矩阵早返回 → A/x/C 判空 → 原地条件。
2. **前导维先于早返回**：例如 `n=0` 且 `lda=0` 仍返回 `INVALID_VALUE`。
3. **非法 mode 返回 `INVALID_VALUE`**（cuBLAS 对齐），不使用 `INVALID_ENUM`。
4. **空矩阵**：`m==0 || n==0` 返回 `SUCCESS`，不写 C，A/x/C 可为空。
5. **原地执行**：`A==C` 要求 `lda==ldc`，否则 `INVALID_VALUE`；C 与 x 不复用内存。
6. **只写逻辑块**：仅写 C 的 `m×n` 元素，`ldc` padding 行不写；A 的 padding 行不读。
7. **arch22 加固**：非空输入下额外拒绝 `incx == INT32_MIN`（issue #780，无合法可寻址场景）；该检查放在空矩阵早返回之后，保证空矩阵行为与 950PR 完全一致。

# 需求分析

## 需求描述

在不修改公共 ABI、不新增私有接口的前提下，把 arch22 `aclblasCdgmm` 的实现与测试改造为列主序 + LEFT/RIGHT，并在 Atlas A2/A3 上完成精度验证。

## 需求拆解

1. Host 校验与 tiling 改为列主序语义；
2. kernel 按列处理，避免行主序的"整行连续"假设；
3. LEFT 的乘数随行变化（每个行 tile 预构建行符号向量），RIGHT 的乘数按列恒定（按列 256B 模式广播），两种模式都以向量指令完成复数乘，不做逐元素标量乘；
4. 支持负步长与任意 `lda/ldc` padding；
5. 原地执行与 padding 不被写；
6. 测试 golden、生成器、wrapper、CSV 全量同步，并补充显式原地用例；
7. 精度判定对齐生态标准（COMPLEX64 按 FLOAT32 分量，mixed tolerance）。

# 详细设计

## Host 设计

### 校验

`ValidateCdgmmParams`（`blas/dgmm/arch22/cdgmm_host.cpp`）按契约表顺序返回状态码：

~~~text
handle → mode → m → n → incx → lda → ldc → 空矩阵早返回 → A/x/C 判空 → 原地条件
~~~

非法 mode 返回 `INVALID_VALUE`；`m==0 || n==0` 在 lda/ldc 校验之后立即返回 `SUCCESS`；`A==C` 要求 `lda==ldc`；`incx==INT32_MIN` 加固放在空矩阵早返回之后，保证空矩阵行为与 950PR 一致。

### Tiling

二维分块（与 arch22 `sdgmm` 同构），`CdgmmTilingData` 以值传递进 kernel：

~~~text
colBlocks = max(1, min(n, aivCoreNum))        // 沿 n 切列，宽矩阵吃满核
perCoreN  = n / colBlocks;  remainder = n % colBlocks
tileM     = m                                 // m <= 1024：单行 tile
          = min(1792, ceil8(m))               // m > 1024
mTiles    = ceil(m / tileM)
mBlocks   = (colBlocks < aivCoreNum && mTiles > 1)
            ? min(aivCoreNum / colBlocks, mTiles) : 1
numBlocks = colBlocks * mBlocks
~~~

- 小 m 直接令 `tileM = m`：每个 block 的行 tile 都是满 tile，双列流水得以覆盖全部中小 shape；kernel 侧自行把平面输出偏移与舞台按 8 浮点（32B）向上取整，因此 `tileM` 不要求是 8 的倍数。
- 瘦高矩阵（`n < aivCoreNum`）用 `mBlocks` 继续切行 tile，避免单核串行。

### Launch

`cdgmm_kernel_do` 通过 `<<<numBlocks, nullptr, stream>>>` 异步发射。下发路径只做常数级工作（取 AIV 核数、二维 tiling 计算、一次发射），日志降为 DEBUG，也不再在发射前后调用错误查询接口——发射失败由后续同步与精度校验暴露，避免每次调用产生固定的 host 开销。

## Kernel 设计

### 分块与遍历

每个 block 处理 `[startCol, endCol) × [startM, endM)`：

~~~text
for row in [startM, endM), step tileM:
    curM = min(tileM, endM - row)
    LEFT : 载入 x[row .. row+curM)，构建行符号向量
    RIGHT: x 列与本 block 的全部行 tile 无关，整个 block 只载入一次
    for 每 colBatch 列为一组（group）in [startCol, endCol):
        整组载入 A → 计算 → 整组写回 C
~~~

### 流水组织

`tileM <= 1024` 时 `colBatch = 2`，否则为 1。一组列用一条 `DataCopyPad` 载入 VECIN 队列（`lda==ldc==curM` 时整组在 GM 中连续，用单 burst；否则按列 burst），计算完再用一条写回 VECOUT 队列。入/出队列各 depth 2 并预取下一组，使 MOVE 与 VEC 重叠；探针按行 tile 做一次归约，而不是按列。

批处理只在同时满足以下条件时启用，否则回退单列流水：

- `curM == tileM`（满行 tile）；
- `2*curM % 8 == 0`（组内每列的向量视图基址需 32B 对齐）。

### LEFT：成对归约

保持 AoS（packed）载入、不做逐列解交织，利用“复数乘 = 两次相邻对求和”：

~~~text
realSign = [xr, -xi]（按行）        imagSign = [xi, xr]（按行）
re = pairSum(A * realSign)          im = pairSum(A * imagSign)
C  = interleave(re, im)
~~~

- 行符号每个行 tile 构建一次（`negOdd` 表 + 一次相邻对 `Gather`），组内按列复制；
- `pairSum` 用 `ReducePairElem<SUM>`（vcpadd，相邻 float 对求和），一次覆盖整组列；
- 平面 re/im 用一次 `Gather` 重交织为 packed，偏移表 `idx[i] = 4*(i>>1) + (i&1)*4*imOffset`。

### RIGHT：packed 交换 + 融合乘加

保持 packed 输出，只把 A 做一次相邻对交换，再用一条融合乘加得到复数积：

~~~text
swap = Gather(A, swapTable)          // 每组一次，swapTable[i] = 4*(i^1)
C    = A*xr + swap*[-xi, +xi]        // 每列：Muls + MulAddDst
~~~

- 两个乘子都用 256B 模式广播（`[xr,xr]` 与 `[-xi,+xi]`，由 `xStage` 经 64 元素 `Gather` 生成），`BinaryRepeatParams` 置 `src1RepStride = 0`，因此整条流水线没有标量广播，也就没有 `S_V` 往返；
- `perCol` 不是 64 的倍数时回退逐列标量 swap 形式（`Muls/Mul/Muls/Add`）。

### 非有限值探针与极端幅值

每个行 tile 结束后把整组输出带符号累加进 `acc`，`ReduceSum` 后检查是否出现 Inf/NaN：

- 有限值：直接写回，常规路径不做任何缩放；
- 出现非有限值：该行 tile 按元素重新计算，用 `CdgmmMulComplex` 做 float32 复数乘，中间乘积接近 float 上限时用 arch35 的 `CdgmmScaledSum` 折半重缩放。这样在“有限输入、中间溢出但真值有限”的极端填充下也能得到与 float64 golden 一致的有限结果。

### 原地（`A == C`）

逐列串行：载入 A 列 → 计算 → 逐列探针 → 重交织 → 写回，保证 A 在被消费前不被覆盖；`lda == ldc` 由 Host 保证。

### UB 预算

`tileM = 1792`、`colBatch = 1` 时：`xStage` 2T、`outParts/tmp/acc/realSign/imagSign` 各 2T、`idx` 2T（int32）、`swap/negOdd` 各 2T，加上 depth-2 的入/出队列约 170KB，留出 V220 192KB UB 的余量；小 tile 时按 `2*colBatch*tileM` 等比缩小，`tileM <= 1024` 的双列舞台约 150KB。

### 关键实现约束

- **向量建表**：`idx/swap/negOdd` 在 `Init` 内用 `CreateVecIndex + Cast(FLOOR) + 乘加` 构建（标量逐元素建表会显著拖慢小 shape）；构建顺序保证 floor/parity 在 swap、idx 之间不被覆盖，`tmp_/outParts_/acc_` 复用为暂存。
- **表按需构建**：`idx` 只在 LEFT 与原地路径构建；`swap` 在 RIGHT 批处理下覆盖整组（`stageFloats` 项）、LEFT 下只需行符号长度；模式间互斥，避免多余 UB 占用。
- **同步**：入/出队列由 TQue 托管；手工 `MTE2_V` 保护 A/x 载入，`MTE3_V` 保护探针归约；只有回退路径的标量广播才使用 `S_V`。
- **对齐**：`imOffset`、`stageFloats` 与组内每列的视图都按 8 浮点（32B）对齐，非对齐 UB 视图会触发 vector core 异常（`507035`）。
- **回退**：`curM < tileM`、`incx != 1`、`lda != ldc`、以及不满足批处理对齐条件的场景统一走单列流水，只写逻辑元素、不碰 padding 行。

## 测试设计

### CPU Golden

`test/dgmm/cdgmm/cdgmm_golden.h` 为列主序：A/C 按 `i+j·ld` 寻址，LEFT/RIGHT 分别取 `x[i]`/`x[j]`，负步长按 `(L-1-k)·|incx|`；复数乘用 float64 计算后收窄到 float32；校验顺序与 Host 一致（含 arch22 的 `INT32_MIN` 加固）。

### 用例

- 数据生成按列主序矩阵，x 逻辑长度按 mode 取 m/n；
- wrapper 的设备字节数按 `lda·n`、`ldc·n` 申请，x 按 mode 取长度；
- CSV 覆盖：LEFT/RIGHT、`incx=1/2/3/-1/-2`、`lda/ldc` padding 与 `lda!=ldc`、空矩阵、非法 mode/维度/前导维/空指针、Inf/NaN、极端幅值、宽矩阵/瘦高矩阵、多核；
- CSV 无法表达指针别名，新增 `InPlaceBothModesAndSignedStrides`：两种 mode × `incx=1/2/-1/-2`，A/C 共用同一设备缓冲，并校验 x 未被修改。

### 精度判定

COMPLEX64 按 FLOAT32 分量逐分量判定，采用生态 mixed tolerance：

~~~text
|actual - golden| <= atol + rtol·|golden|，atol = rtol = 2^-13
matched_ratio >= 0.99
max_abs_error <= max(1e-2, 32·ULP(golden))
~~~

NaN 与同号 Inf 按等价处理；有限值与 Inf/NaN 混判为不通过。

## 验证方法

- `cdgmm_test`（arch22）：仓库 CSV 全量 + NullHandle + 原地用例，全部通过；
- 构建：`bash build.sh --soc=ascend910b --ops=cdgmm`。

## 已知差异与风险

1. **`INT32_MIN`**：arch22 在非空输入下拒绝 `incx == INT32_MIN`，950PR 未显式拒绝；空矩阵行为一致。该差异为 arch22 既有加固（issue #780），文中已注明。
2. **极端有限值**：arch22 通过“行 tile 探针 + 按元素缩放重算”覆盖，与 950PR 的自适应缩放目标语义一致（有限输入、中间乘积溢出但真值有限时输出有限值）；不触发探针的常规路径没有任何缩放，精度与性能不受影响。
3. **性能**：本文档只描述实现方式，性能压测与调优记录放在代码分支的提交说明中。实现按“二维分块 + 双列流水 + 组内连续 DMA + 融合乘加”组织，后续可在保持语义不变的前提下继续优化。

# 交付物

| 交付件 | 路径 / 分支 |
| --- | --- |
| 设计文档 | `docs/zh/develop/aclblasCdgmm_arch22_design.md`（`docs/cdgmm-arch22-cublas-align-design`） |
| 算子实现 | `blas/dgmm/arch22/cdgmm_{host,kernel,kernel.h,tiling_data.h}` |
| 测试工程 | `test/dgmm/cdgmm/arch22/`、`test/dgmm/cdgmm/cdgmm_{golden,param}.h` |
| 文档更新 | `blas/dgmm/README.md`、`docs/zh/api_list.md` |
| 代码分支 | `feat/cdgmm-arch22-cublas-align` |
