# 快速入门：基于ops-blas仓

## 使用须知

本指南旨在帮助您快速上手CANN和`ops-blas`算子仓的使用。为方便快速了解算子开发全流程，将以**scopy**算子为实践对象，算子源码按芯片架构区分目录（A2/A3 平台对应 `arch22/`，Ascend 950 PR/DT 对应 `arch35/`），以下以 A2/A3 硬件平台为例，其源文件位于`ops-blas/blas/copy/arch22/`，具体操作流程如下：

1. **[环境部署](zh/install/quick_install.md)**：完成软件包安装和源码下载，此处不再赘述。快速入门场景下，**推荐CANNLab或Docker环境**，安装操作简单。

   > **说明**：当前CANNLab或Docker环境默认最新商发版CANN包；如需体验master分支最新能力，可手动安装CANN包，注意软件与源码版本配套。

2. **[编译运行](#一编译运行)**：编译自定义算子包并安装，实现快速调用算子。

3. **[算子开发](#二算子开发)**：通过修改现有算子Kernel，体验开发、编译、验证的完整闭环。

4. **[算子调试](#三算子调试)**：掌握算子打印和性能采集方法。

## 一、编译运行

本阶段目的是**快速体验项目标准流程**，验证环境能否成功进行算子源码编译、打包、安装和运行。

### 1. 编译scopy算子

环境准备好后（注意软件与源码版本配套），进入环境并访问项目源码根目录，编译指定算子。

通用编译命令格式：`bash build.sh --pkg --soc=<芯片版本> --ops=<算子名>`。以scopy算子为例，编译命令如下：

```bash
bash build.sh --pkg --soc=${soc_version} --ops=scopy
```

本节用 scopy 进行编译与运行，请按以下平台设置 `${soc_version}`。

访问[CANN下载中心](https://www.hiascend.com/cann/download)，根据页面提示复制硬件查询命令，在当前环境中执行，返回芯片ID信息，再回填到官网按Enter键获取产品名，产品名对应的${soc_version}取值如下，请按实际场景传参。

- Atlas A2 训练系列产品/Atlas A2 推理系列产品：取值为ascend910b
- Atlas A3 训练系列产品/Atlas A3 推理系列产品：取值为ascend910_93
- 950系列产品：取值为ascend950

Ascend 310P 对应 `arch20`。本节 scopy 的算子与测试使用 `arch22` 或 `arch35`，请使用上述支持的平台。后续修改 Kernel 的示例以 A2/A3 为例。完整支持范围见 [Copy 算子](../blas/copy/README.md)。

<img src="./zh/figures/socInfo.png" alt="芯片版本" width="800px" height="160px">

若提示如下信息，说明编译成功。
```bash
Self-extractable archive "cann-<芯片名>-ops-blas_${cann_version}_linux-${arch}.run" successfully created.
```
编译成功后，run 包存放于项目根目录的 `build_out` 目录下。文件名中的芯片名随 `--soc` 参数变化（如 `ascend910b` 对应 `910b`、`ascend950` 对应 `950`）。`${cann_version}` 取自仓库 `cmake/version.cmake` 的 `OPS_BLAS_RUN_VERSION`（当前固定为 9.0.0），与本地安装的 CANN toolkit 版本无关。

### 2. 安装scopy算子包

> **说明**：run包必须通过`--install`参数执行安装，不带参数仅显示帮助信息不会安装。可通过`--install-path=<路径>`指定安装目录，默认安装路径：root用户为`/usr/local/Ascend`，普通用户为`~/Ascend`。

用本次编译成功日志中的完整文件名设置 `ops_blas_run`，不要使用通配符（如 `cann-*-ops-blas_*.run`）定位安装包：如果 `build_out/` 目录中保留了其他芯片或版本的多个 run 包，Bash 会将通配符展开出的多个文件分别当作命令和参数执行，导致安装失败（显示帮助信息、退出码为 1）。下面以 Ascend 950 的 aarch64 安装包为例。

```bash
ops_blas_run='./build_out/cann-950-ops-blas_9.0.0_linux-aarch64.run'
"$ops_blas_run" --install --quiet
```

### 3. 快速验证：运行算子样例

通用的运行命令格式：`bash build.sh --soc=${soc_version} --ops=<算子名> --run`。

以scopy算子为例，其测试样例位于`test/copy/scopy/arch22/scopy_test.cpp`，运行该样例验证本次源码编译生成的算子功能是否正常。此处不传`--pkg`：该命令运行本次源码构建的测试程序，不会打包或验证上一步安装的run包。如需在独立工程中链接并验证已安装的库，请参阅[编译与运行样例](zh/develop/compile_and_run_example.md)。

```bash
bash build.sh --soc=${soc_version} --ops=scopy --run
```
预期输出：`scopy_test`完成Scopy数据比对。该测试入口还会运行Ccopy，因此完整日志包含Scopy与Ccopy两组比对和两项空handle负例提示；下方仅摘录Scopy的数据比对部分。

```
========== Running scopy_test ==========
Output: 1.2 1.2 1.2 1.2 1.2 1.2 1.2 1.2 ...
Golden: 1.2 1.2 1.2 1.2 1.2 1.2 1.2 1.2 ...
[Success] Case accuracy is verification passed.
```

> **提示**：若已完成编译且仅需重新验证功能，可直接运行已编译的二进制文件，无需再次编译。编译完成后，测试二进制文件位于`build/test/<家族>/<算子名>/<算子名>_test`，例如scopy算子的测试文件为`build/test/copy/scopy/scopy_test`，直接执行即可：
>
> ```bash
> ./build/test/copy/scopy/scopy_test
> ```

## 二、算子开发

本阶段目的是对已成功运行的scopy算子尝试**修改核函数代码**。

### 1. 修改Kernel实现

找到scopy算子的核心kernel实现文件`blas/copy/arch22/scopy_kernel.cpp`。scopy的搬运分两条路径：

- `SingleIteration`：每次搬运一个完整分块（90KB / 4B = 23040个元素），仅在单核数据量达到23040个元素时执行；
- `SingleIterationAligned`：搬运不足一个分块的剩余元素，**默认样例（16384个元素、8核，每核2048个元素）只会走这条路径**。

以`SingleIterationAligned`为例，尝试注释掉其中的输出搬运`DataCopyPad`操作：

```cpp
template <typename T>
__aicore__ inline void CopyAIV<T>::SingleIterationAligned(uint32_t curOffset, uint32_t dataCount)
{
    uint8_t paddingNum = elementsPerBlock - dataCount % elementsPerBlock;
    DataCopyExtParams copyParams{1, dataCount * BYTENUM_PER_FLOAT32, 0, 0, 0};
    DataCopyPadExtParams<T> padParams{true, 0, paddingNum, 0};

    LocalTensor<T> inLocal = inQueue.AllocTensor<T>();
    DataCopyPad(inLocal, inGM[curOffset], copyParams, padParams);
    inQueue.EnQue<T>(inLocal);

    int32_t eventIDMTE2ToMTE3 = static_cast<int32_t>(GetTPipePtr()->FetchEventID(AscendC::HardEvent::MTE2_MTE3));
    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(eventIDMTE2ToMTE3);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(eventIDMTE2ToMTE3);

    LocalTensor<T> outLocal = inQueue.DeQue<T>();
    // 注释掉输出搬运，重新编译运行，观察样例的比对结果
    // DataCopyPad(outGM[curOffset], outLocal, copyParams);
    inQueue.FreeTensor(outLocal);

    int32_t eventIDMTE3ToMTE2 = static_cast<int32_t>(GetTPipePtr()->FetchEventID(AscendC::HardEvent::MTE3_MTE2));
    AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(eventIDMTE3ToMTE2);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(eventIDMTE3ToMTE2);
}
```

### 2. 编译与验证

重复[编译运行](#一编译运行)章节中的步骤：

1. **重新编译**：
    先回到项目根目录，编译命令如下：

    ```bash
    bash build.sh --pkg --soc=${soc_version} --ops=scopy
    ```

2. **重新安装**：按本次编译成功日志更新 `ops_blas_run`。
    ```bash
    ops_blas_run='./build_out/cann-950-ops-blas_9.0.0_linux-aarch64.run'
    "$ops_blas_run" --install --quiet
    ```

3. **重新验证**：
    ```bash
    bash build.sh --soc=${soc_version} --ops=scopy --run
    ```

4. **预期结果**：注释掉输出搬运后，样例会打印比对失败，说明修改已编译生效，且测试能够捕获问题（样例的输出向量初始化为2.3、输入向量为1.2，输出搬运被注释后输出保持初始值2.3，与期望值1.2不一致）：
    ```
    ========== Running scopy_test ==========
    Output: 2.3 2.3 2.3 2.3 2.3 2.3 2.3 2.3 ...
    Golden: 1.2 1.2 1.2 1.2 1.2 1.2 1.2 1.2 ...
    [Failed] Case accuracy is verification failed!
    ```

5. **恢复验证**：将注释恢复为原代码后重新编译、安装、运行，输出恢复为精度比对成功，完成「修改→编译→验证」闭环：
    ```
    ========== Running scopy_test ==========
    Output: 1.2 1.2 1.2 1.2 1.2 1.2 1.2 1.2 ...
    Golden: 1.2 1.2 1.2 1.2 1.2 1.2 1.2 1.2 ...
    [Success] Case accuracy is verification passed.
    ```

> **说明**：样例中scopy与ccopy用例复用同一份kernel，注释后两个用例都会打印比对失败，属预期现象。
>
> 若改为注释`SingleIteration`中的输出搬运，默认样例（每核2048个元素）不经过该路径，测试仍会打印`[Success]`；需要把样例数据量放大到单核达到23040个元素（如`test/copy/scopy/arch22/scopy_test.cpp`中8核合计达到184320个元素）才能观察到影响。

## 三、算子调试
本阶段以scopy算子为例，在算子中添加打印并采集算子性能数据，以便后续问题分析定位。

### 1. 打印
算子如果出现执行失败、精度异常等问题，添加打印进行问题分析和定位。

请在`blas/copy/arch22/scopy_kernel.cpp`中进行代码修改（若你已在「二、算子开发」中注释过输出搬运，请先恢复代码再继续本节）。下面两个示例分别加在`Process()`与`SingleIterationAligned()`中，两者都会被默认样例执行到；`SingleIteration`仅在单核数据量达到23040个元素时执行，如需在该路径加打印请先放大样例数据量。

* **printf**

  该接口支持打印Scalar类型数据，如整数、字符型、布尔型等，详细介绍请参见[《Ascend C API》](https://hiascend.com/document/redirect/CannCommunityAscendCApi)中“算子调测API > printf”。在`CopyAIV<T>::Process()`中添加：

  ```cpp
  // 打印当前核的数据量与起始偏移
  AscendC::PRINTF("Block %d: n is %u, calNum is %u, startOffset is %u\n", this->vecIdx, this->n, this->calNum,
                  this->startOffset);
  ```
* **DumpTensor**

  该接口支持Dump指定Tensor的内容，同时支持打印自定义附加信息，比如当前行号等，详细介绍请参见[《Ascend C API》](https://hiascend.com/document/redirect/CannCommunityAscendCApi)中“算子调测API > DumpTensor”。在`SingleIterationAligned()`中已有语句`LocalTensor<T> outLocal = inQueue.DeQue<T>();`之后添加一行：

  ```cpp
  // 打印outLocal前32个元素的信息
  AscendC::DumpTensor(outLocal, 0, 32);
  ```

  > **输出位置与启用条件**
  >
  > `DumpTensor`默认启用；若编译时定义了`ASCENDC_DUMP=0`，输出会被关闭。实际输出位置与执行方式、CANN版本有关：
  >
  > - 本QuickStart的ST流程是单算子直调，测试框架使用`aclInit(nullptr)`，不加载dump配置，输出通常直接显示在进程终端。若看不到，先打开日志打屏后重跑：
  >   ```bash
  >   export ASCEND_GLOBAL_LOG_LEVEL=1          # INFO；仍看不到可试 0（DEBUG）
  >   export ASCEND_LOG_PRINT_TO_STDOUT=1       # 新版本；旧版本使用 ASCEND_SLOG_PRINT_TO_STDOUT=1
  >   ```
  >   未打屏时，host日志默认在`$HOME/ascend/log/debug/plog/plog-*.log`。
  > - 如需落盘，配置`acl.json`并在调用`aclInit`时传入：
  >   ```json
  >   {
  >     "dump": {
  >       "dump_kernel_data": "tensor",
  >       "dump_path": "./dump"
  >     }
  >   }
  >   ```
  >   当前ST框架使用`aclInit(nullptr)`，不会读取该文件；未开启Data Dump时，部分版本会写到`ASCEND_WORK_PATH/printf`或当前目录的`printf/`下。落盘文件需用`show_kernel_debug_data <bin> <out_dir>`解析。
  > - 单次调用受每核Dump数据量限制（SIMD默认30KB，部分版本为1MB），超出不会打印。
  >
  > 若以上位置仍无输出，依次检查：
  > 1. 编译时未定义`ASCENDC_DUMP=0`；
  > 2. 运行的是本次构建的`libops_blas.so`：`source set_env.sh`后`${ASCEND_HOME_PATH}/lib64`优先于构建目录，旧库会让插桩完全不生效，可先执行`export LD_LIBRARY_PATH=$(pwd)/build:$(pwd)/out/lib64:$LD_LIBRARY_PATH`；
  > 3. 插桩代码确实执行（默认样例会走`SingleIterationAligned`）；
  > 4. `dumpSize`不超过Tensor实际长度。
### 2. 性能采集

当算子功能验证正确后，可通过`msprof`工具采集算子性能数据。

-  **生成可执行文件**

    调用scopy算子的test样例，生成可执行文件（scopy_test），该文件位于项目`ops-blas/build/test/copy/scopy`目录。
    ```bash
    bash build.sh --soc=${soc_version} --ops=scopy
    ```

-  **采集性能数据**

    进入scopy算子可执行文件目录`ops-blas/build/test/copy/scopy`，执行如下命令：

    ```bash
    msprof --application="./scopy_test"
    ```
采集结果在项目`ops-blas/build/test/copy/scopy`目录，msprof命令执行完后会自动解析并导出性能数据结果文件，详细内容请参见[msprof](https://www.hiascend.com/document/detail/zh/mindstudio/82RC1/T&ITools/Profiling/atlasprofiling_16_0110.html#ZH-CN_TOPIC_0000002504160251)。
