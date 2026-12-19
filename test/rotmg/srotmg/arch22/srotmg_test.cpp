/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <vector>

#include "verify.h"
#include "blas_test.h"
#include "csv_loader.h"
#include "srotmg_param.h"
#include "srotmg_golden.h"
#include "srotmg_npu_wrapper.h"
#include "SrotmgArch22Param.h"
#include "SrotmgArch22Test.h"

// Compare the eight output scalars (d1/d2/x1 + param[0..4]) against golden.
static void SrotmgVerifyOutputs(
    float d1, float d2, float x1, const float* param, float d1G, float d2G, float x1G, const float* paramG,
    const VerifyConfig& cfg, const std::string& caseName)
{
    EXPECT_TRUE(Verifier::verifyScalar(d1, d1G, cfg, caseName + "_d1"));
    EXPECT_TRUE(Verifier::verifyScalar(d2, d2G, cfg, caseName + "_d2"));
    EXPECT_TRUE(Verifier::verifyScalar(x1, x1G, cfg, caseName + "_x1"));
    EXPECT_TRUE(Verifier::verifyScalar(param[0], paramG[0], cfg, caseName + "_param_sflag"));
    EXPECT_TRUE(Verifier::verifyScalar(param[1], paramG[1], cfg, caseName + "_param_h11"));
    EXPECT_TRUE(Verifier::verifyScalar(param[2], paramG[2], cfg, caseName + "_param_h21"));
    EXPECT_TRUE(Verifier::verifyScalar(param[3], paramG[3], cfg, caseName + "_param_h12"));
    EXPECT_TRUE(Verifier::verifyScalar(param[4], paramG[4], cfg, caseName + "_param_h22"));
}

static bool IsPerfCase(const std::string& name) { return name.rfind("TC_PF_", 0) == 0; }

// ==========================================================================
// issue #1891：srotmg 契约要求 H 把 (x1, y1) 映射到 (x1', 0) 且满足权重关系
// d1'·h11² + d2'·h21² = d1、d1'·h12² + d2'·h22² = d2。系统 CBLAS（netlib 参考
// 实现同款缺陷）在重复缩放轮次里把已缩放的显式非对角项重置回 ±1，输出违反
// 契约；arch22 host/device 修复后（隐式项只展开一次、后续连续缩放，与 arch35
// !2094 一致）在这批用例上与 cblas golden 分歧。检测到 cblas golden 违反契约
// 时，用契约正确的参考实现覆盖 param golden；d1/d2/x1 的标量演化两条路径完全
// 一致，无需覆盖。参考实现为 double 精度，与算子 float 实现的差异被 CSV
// MERE/MARE 容差吸收。
// ==========================================================================

// flag 隐含的矩阵项补全（flag=0 隐含对角 1，flag=1 隐含非对角 ±1，flag=-2 为单位阵）
static void SrotmgMaterializeImplied(float sflag, float& h11, float& h21, float& h12, float& h22)
{
    if (sflag == -2.0f) {
        h11 = 1.0f;
        h21 = 0.0f;
        h12 = 0.0f;
        h22 = 1.0f;
    } else if (sflag == 0.0f) {
        h11 = 1.0f;
        h22 = 1.0f;
    } else if (sflag == 1.0f) {
        h21 = -1.0f;
        h12 = 1.0f;
    }
}

static bool SrotmgCloseRel(float a, float b)
{
    const float scale = std::max(std::max(std::fabs(a), std::fabs(b)), 1e-30f);
    return std::fabs(a - b) <= 1e-4f * scale;
}

// 契约校验：param（按 flag 补全隐含项后）是否满足映射与权重关系。
// 违反（含 NaN）返回 true。NaN 输入的关系为 NaN，会走参考实现覆盖，参考实现
// 复现与算子一致的 NaN 模式，结果不变。
static bool SrotmgParamViolatesContract(
    float d1In, float d2In, float x1In, float y1In, const float* param, float d1Out, float d2Out, float x1Out)
{
    float h11 = param[1];
    float h21 = param[2];
    float h12 = param[3];
    float h22 = param[4];
    SrotmgMaterializeImplied(param[0], h11, h21, h12, h22);
    const float mapX = h11 * x1In + h12 * y1In;
    const float mapY = h21 * x1In + h22 * y1In;
    const float w1 = d1Out * h11 * h11 + d2Out * h21 * h21;
    const float w2 = d1Out * h12 * h12 + d2Out * h22 * h22;
    return !(
        SrotmgCloseRel(mapX, x1Out) && SrotmgCloseRel(mapY, 0.0f) && SrotmgCloseRel(w1, d1In) &&
        SrotmgCloseRel(w2, d2In));
}

// 契约正确的 srotmg 参考实现：netlib 结构 + 隐式项只展开一次（issue #1891）。
// 仅在被 cblas golden 违反契约的用例上作为 param golden 使用。按 codecheck
// 函数规模约束拆分为 branch / 两条 rescale 循环 helper。
namespace {
struct SrotmgRefState {
    double d1 = 0.0;
    double d2 = 0.0;
    double x1 = 0.0;
    double dflag = -1.0;
    double h11 = 0.0;
    double h21 = 0.0;
    double h12 = 0.0;
    double h22 = 0.0;
};
constexpr double REF_GAM = 4096.0;
constexpr double REF_GAMSQ = 1.67772e7;
constexpr double REF_RGAMSQ = 5.96046e-8;
constexpr uint32_t REF_MAX_RESCALE_LOOPS = 64;

// netlib 主分支决策（flag 取值与矩阵初值），与算子 ComputeBranch 同构
void SrotmgRefComputeBranch(SrotmgRefState& s, float y1In)
{
    // 调用方契约：SrotmgFixedSemanticsReference 仅在 d2*y1In != 0.0 时进入本函数，
    // y1In 恒非零（y1In == 0 时走 flag=-2 单位阵分支，不会进入此函数）；守卫仅为
    // 静态除零检查兜底，可达路径零行为变化
    if (y1In == 0.0f) {
        return;
    }
    const double sp1 = s.d1 * s.x1;
    const double sp2 = s.d2 * y1In;
    const double sq1 = sp1 * s.x1;
    const double sq2 = sp2 * y1In;
    if (std::fabs(sq1) > std::fabs(sq2)) {
        s.h21 = -y1In / s.x1;
        s.h12 = sp2 / sp1;
        const double su = 1.0 - s.h12 * s.h21;
        if (su > 0.0) {
            s.dflag = 0.0;
            s.d1 /= su;
            s.d2 /= su;
            s.x1 *= su;
        } else {
            s.dflag = -1.0;
            s.h11 = s.h12 = s.h21 = s.h22 = 0.0;
            s.d1 = s.d2 = s.x1 = 0.0;
        }
    } else if (sq2 < 0.0) {
        s.dflag = -1.0;
        s.d1 = s.d2 = s.x1 = 0.0;
    } else {
        s.dflag = 1.0;
        s.h11 = sp1 / sp2;
        s.h22 = s.x1 / y1In;
        const double su = 1.0 + s.h11 * s.h22;
        const double dtemp = s.d2 / su;
        s.d2 = s.d1 / su;
        s.d1 = dtemp;
        s.x1 = y1In * su;
    }
}

// flag 隐含项展开：只在首个缩放轮执行（issue #1891，与算子 ExpandImplicitEntries 同构）
void SrotmgRefExpandImplicit(SrotmgRefState& s)
{
    if (s.dflag == 0.0) {
        s.h11 = 1.0;
        s.h22 = 1.0;
        s.dflag = -1.0;
    } else if (s.dflag != -1.0) {
        s.h21 = -1.0;
        s.h12 = 1.0;
        s.dflag = -1.0;
    }
}

// SD1 缩放循环：d1 与 x1、h11/h12 联动，double 精度
void SrotmgRefRescaleD1(SrotmgRefState& s)
{
    uint32_t guard = 0;
    while (s.d1 != 0.0 && (s.d1 <= REF_RGAMSQ || s.d1 >= REF_GAMSQ) && guard < REF_MAX_RESCALE_LOOPS) {
        ++guard;
        SrotmgRefExpandImplicit(s);
        if (s.d1 <= REF_RGAMSQ) {
            s.d1 *= REF_GAM * REF_GAM;
            s.x1 /= REF_GAM;
            s.h11 /= REF_GAM;
            s.h12 /= REF_GAM;
        } else {
            s.d1 /= REF_GAM * REF_GAM;
            s.x1 *= REF_GAM;
            s.h11 *= REF_GAM;
            s.h12 *= REF_GAM;
        }
    }
}

// SD2 缩放循环：d2 与 h21/h22 联动，double 精度
void SrotmgRefRescaleD2(SrotmgRefState& s)
{
    uint32_t guard = 0;
    while (s.d2 != 0.0 && (std::fabs(s.d2) <= REF_RGAMSQ || std::fabs(s.d2) >= REF_GAMSQ) &&
           guard < REF_MAX_RESCALE_LOOPS) {
        ++guard;
        SrotmgRefExpandImplicit(s);
        if (std::fabs(s.d2) <= REF_RGAMSQ) {
            s.d2 *= REF_GAM * REF_GAM;
            s.h21 /= REF_GAM;
            s.h22 /= REF_GAM;
        } else {
            s.d2 /= REF_GAM * REF_GAM;
            s.h21 *= REF_GAM;
            s.h22 *= REF_GAM;
        }
    }
}
} // namespace

static void SrotmgFixedSemanticsReference(float d1In, float d2In, float x1In, float y1In, float* param)
{
    SrotmgRefState s;
    s.d1 = d1In;
    s.d2 = d2In;
    s.x1 = x1In;
    if (s.d1 < 0.0) {
        s.d1 = 0.0;
        s.d2 = 0.0;
        s.x1 = 0.0;
    } else if (s.d2 * y1In == 0.0) {
        s.dflag = -2.0;
    } else {
        SrotmgRefComputeBranch(s, y1In);
        SrotmgRefRescaleD1(s);
        SrotmgRefRescaleD2(s);
    }
    param[0] = static_cast<float>(s.dflag);
    param[1] = static_cast<float>(s.h11);
    param[2] = static_cast<float>(s.h21);
    param[3] = static_cast<float>(s.h12);
    param[4] = static_cast<float>(s.h22);
}

// golden 覆盖入口：cblas param 违反契约时用参考实现覆盖 param golden。
static void SrotmgContractGoldenOverride(
    float d1In, float d2In, float x1In, float y1In, float d1Out, float d2Out, float x1Out, float* paramGolden)
{
    if (!SrotmgParamViolatesContract(d1In, d2In, x1In, y1In, paramGolden, d1Out, d2Out, x1Out)) {
        return;
    }
    float ref[5] = {};
    SrotmgFixedSemanticsReference(d1In, d2In, x1In, y1In, ref);
    for (int i = 0; i < 5; ++i) {
        paramGolden[i] = ref[i];
    }
}

// Null handle error path test (not in CSV)
TEST_F(SrotmgArch22Test, NullHandle)
{
    float d1 = 1.0f;
    float d2 = 2.0f;
    float x1 = 3.0f;
    float y1 = 4.0f;
    float param[5] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    aclblasStatus_t ret = aclblasSrotmg_npu(nullptr, &d1, &d2, &x1, &y1, param);
    EXPECT_EQ(ret, ACLBLAS_STATUS_HANDLE_IS_NULLPTR);
}

// issue #1891：重复缩放场景下显式系数不得被重置。d1=d2 等权、x1/y1 非零相等时
// H 初始为 [[1,1],[-1,1]]，两权重同步减半（#1845 arch35 同款复现口径，d1=d2=
// 2^28、x1=2、y1=1 需多轮缩放）：修复后 H 仍须把 (x, y) 映射到 (x1', 0) 并保持
// 权重关系；host 与 device 双路径对称覆盖。
TEST_F(SrotmgArch22Test, PreserveExplicitMatrixAcrossRescales)
{
    constexpr float x = 2.0f;
    constexpr float y = 1.0f;
    for (bool device : {false, true}) {
        for (float weight : {0x1p28f, 0x1p-29f, 0x1p52f}) {
            float d1 = weight;
            float d2 = weight;
            float x1 = x;
            float param[5] = {};
            const aclblasStatus_t status = device ? aclblasSrotmg_npu(handle_, &d1, &d2, &x1, &y, param) :
                                                    aclblasSrotmg(handle_, &d1, &d2, &x1, &y, param);
            ASSERT_EQ(status, ACLBLAS_STATUS_SUCCESS);
            ASSERT_EQ(param[0], -1.0f);
            // 全显式系数下 H 仍须把 (x, y) 映射到 (x1, 0) 并保持权重关系
            EXPECT_FLOAT_EQ(param[2] * x + param[4] * y, 0.0f);
            EXPECT_FLOAT_EQ(param[1] * x + param[3] * y, x1);
            EXPECT_FLOAT_EQ(d1 * param[3] * param[3] + d2 * param[4] * param[4], weight);
            EXPECT_FLOAT_EQ(d1 * param[1] * param[1] + d2 * param[2] * param[2], weight);
        }
    }
}

INSTANTIATE_TEST_SUITE_P(
    Srotmg, SrotmgArch22Test,
    ::testing::ValuesIn(GetCasesFromCsv<SrotmgArch22Param>(ReplaceFileExtension2Csv(__FILE__))),
    PrintCaseInfoString<SrotmgArch22Param>);

// Timed median of ROUNDS independent rounds of continuous same-stream calls.
// Long batch runs occasionally hit transient SoC clock/power states that
// inflate a single round by ~1us; the median filters that out.
template <typename CallT>
static double SrotmgTimedMedian(CallT& call, int samples)
{
    const int safeSamples = (samples > 0) ? samples : 1;
    constexpr int ROUNDS = 3;
    double roundAvgs[ROUNDS];
    for (int r = 0; r < ROUNDS; r++) {
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < samples; i++) {
            if (call() != ACLBLAS_STATUS_SUCCESS) {
                return -1.0;
            }
        }
        if (aclrtSynchronizeDevice() != ACL_SUCCESS) {
            return -1.0;
        }
        auto t1 = std::chrono::steady_clock::now();
        roundAvgs[r] = std::chrono::duration<double, std::micro>(t1 - t0).count() / safeSamples;
    }
    double a = roundAvgs[0];
    double b = roundAvgs[1];
    double c = roundAvgs[2];
    return (a > b) ? ((b > c) ? b : ((a > c) ? c : a)) : ((a > c) ? a : ((b > c) ? c : b));
}

// ==========================================================================
// Perf path (TC_PF_*): fixed-cost / batch-throughput measurement.
// The five scalars live in one packed device buffer so each iteration resets
// d1/d2/x1/y1 with a single 16-byte async H2D copy on the same stream, then
// calls aclblasSrotmg on device pointers. Average per-call latency is taken
// over >50 timed iterations after warmup, per task requirements.
// ==========================================================================
static void SrotmgPerfDevice(aclblasHandle_t handle, const SrotmgArch22Param& p, double* avgUsOut)
{
    constexpr int WARMUP = 50;
    constexpr int MIN_SAMPLES = 1000;

    float init[4] = {p.d1, p.d2, p.x1, p.y1};
    float* devBuf = nullptr; // [d1, d2, x1, y1, param[0..4]]
    ASSERT_EQ(
        aclrtMalloc(reinterpret_cast<void**>(&devBuf), 9 * sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST), ACL_SUCCESS);
    ASSERT_EQ(aclrtMemcpy(devBuf, 4 * sizeof(float), init, 4 * sizeof(float), ACL_MEMCPY_HOST_TO_DEVICE), ACL_SUCCESS);

    auto call = [&]() { return aclblasSrotmg(handle, devBuf + 0, devBuf + 1, devBuf + 2, devBuf + 3, devBuf + 4); };
    auto resetInput = [&]() {
        // issue #613: 重置拷贝失败会使正确性检查基于错误输入，须显式失败
        ASSERT_EQ(
            aclrtMemcpy(devBuf, 4 * sizeof(float), init, 4 * sizeof(float), ACL_MEMCPY_HOST_TO_DEVICE), ACL_SUCCESS);
    };

    // golden (CPU cblas) on the same inputs
    float d1G = p.d1;
    float d2G = p.d2;
    float x1G = p.x1;
    float y1G = p.y1;
    float paramG[5] = {};
    ASSERT_EQ(aclblasSrotmg_cpu(handle, &d1G, &d2G, &x1G, &y1G, paramG), ACLBLAS_STATUS_SUCCESS);
    // 主机 CBLAS 带 netlib 同款缺陷（重复缩放轮次重置显式系数）时会违反 #1891 契约
    // （CI 实证：TC_PF_1026 输入 d1=d2=1e15 两轮缩放，cblas 输出 h21=-4096/h12=1，
    // 设备侧契约正确值为 ±4096²）。与精度路径同口径：契约校验失败时用参考实现覆盖
    // param golden；d1/d2/x1 标量演化两条路径一致，无需覆盖
    SrotmgContractGoldenOverride(p.d1, p.d2, p.x1, p.y1, d1G, d2G, x1G, paramG);

    for (int i = 0; i < WARMUP; i++) {
        resetInput();
        ASSERT_EQ(call(), ACLBLAS_STATUS_SUCCESS);
    }
    ASSERT_EQ(aclrtSynchronizeDevice(), ACL_SUCCESS);

    // Timed loop: continuous same-stream calls only. Previous outputs feed the
    // next iteration in-place (QR-iteration usage model), so the fixed launch
    // overhead is what is measured — no per-call reset memcpy inside the loop.
    // Every case takes at least MIN_SAMPLES timed calls: small-iters cases
    // (5/10/20) otherwise average in the first-launch warm-up spike and the
    // trailing sync cost, skewing the per-call latency high.
    // Each case is timed over ROUNDS independent rounds and the median round
    // average is reported: long batch runs occasionally hit transient SoC
    // clock/power states that inflate a single round by ~1us.
    const int samples = p.iters > MIN_SAMPLES ? p.iters : MIN_SAMPLES;
    double avgUs = SrotmgTimedMedian(call, samples);
    // issue #613: 计时失败哨兵值 -1.0 必须使用例 FAIL，不得静默记为性能数据
    ASSERT_GE(avgUs, 0.0) << "srotmg perf timing failed (sentinel -1.0)";
    if (avgUsOut != nullptr) {
        *avgUsOut = avgUs;
    }

    // correctness check on a fresh single call from the original inputs
    resetInput();
    ASSERT_EQ(call(), ACLBLAS_STATUS_SUCCESS);
    ASSERT_EQ(aclrtSynchronizeDevice(), ACL_SUCCESS);

    // correctness of the last iteration (device path result)
    float out[9] = {};
    ASSERT_EQ(aclrtMemcpy(out, 9 * sizeof(float), devBuf, 9 * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST), ACL_SUCCESS);

    printf("[PERF-DEV] %s iters=%d avg=%.3f us\n", p.caseName.c_str(), samples, avgUs);

    VerifyConfig cfg;
    cfg.mode = PrecisionMode::EXACT;
    EXPECT_TRUE(Verifier::verifyScalar(out[0], d1G, cfg, p.caseName + "_perf_d1"));
    EXPECT_TRUE(Verifier::verifyScalar(out[1], d2G, cfg, p.caseName + "_perf_d2"));
    EXPECT_TRUE(Verifier::verifyScalar(out[2], x1G, cfg, p.caseName + "_perf_x1"));
    EXPECT_TRUE(Verifier::verifyScalar(out[4 + 0], paramG[0], cfg, p.caseName + "_perf_sflag"));
    EXPECT_TRUE(Verifier::verifyScalar(out[5], paramG[1], cfg, p.caseName + "_perf_param_h11"));
    EXPECT_TRUE(Verifier::verifyScalar(out[6], paramG[2], cfg, p.caseName + "_perf_param_h21"));
    EXPECT_TRUE(Verifier::verifyScalar(out[7], paramG[3], cfg, p.caseName + "_perf_param_h12"));
    EXPECT_TRUE(Verifier::verifyScalar(out[8], paramG[4], cfg, p.caseName + "_perf_param_h22"));

    aclrtFree(devBuf);
}

// CSV-driven: all-device path (via NPU wrapper)
TEST_P(SrotmgArch22Test, CsvDrivenDevice)
{
    const auto& p = GetParam();

    if (IsPerfCase(p.caseName)) {
        double avgUs = 0.0;
        SrotmgPerfDevice(handle_, p, &avgUs);
        RecordProperty("avg_us", avgUs);
        return;
    }

    float d1Npu = p.d1;
    float d2Npu = p.d2;
    float x1Npu = p.x1;
    float y1Val = p.y1;
    float paramNpu[5] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    // Golden
    float d1Golden = p.d1;
    float d2Golden = p.d2;
    float x1Golden = p.x1;
    float y1Golden = p.y1;
    float paramGolden[5] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    EXPECT_EQ(
        aclblasSrotmg_cpu(handle_, &d1Golden, &d2Golden, &x1Golden, &y1Golden, paramGolden), ACLBLAS_STATUS_SUCCESS);
    SrotmgContractGoldenOverride(p.d1, p.d2, p.x1, p.y1, d1Golden, d2Golden, x1Golden, paramGolden);

    aclblasStatus_t ret = aclblasSrotmg_npu(
        handle_, p.d1Null ? nullptr : &d1Npu, p.d2Null ? nullptr : &d2Npu, p.x1Null ? nullptr : &x1Npu,
        p.y1Null ? nullptr : &y1Val, p.paramNull ? nullptr : paramNpu);
    EXPECT_EQ(static_cast<int>(ret), static_cast<int>(p.expectResult));
    if (p.expectResult != ACLBLAS_STATUS_SUCCESS) {
        return;
    }

    VerifyConfig cfg;
    applyMixedTolerance(cfg, ACL_FLOAT, d1Golden);

    EXPECT_TRUE(Verifier::verifyScalar(x1Npu, x1Golden, cfg, p.caseName + "_x1"));
    EXPECT_TRUE(Verifier::verifyScalar(d1Npu, d1Golden, cfg, p.caseName + "_d1"));
    EXPECT_TRUE(Verifier::verifyScalar(d2Npu, d2Golden, cfg, p.caseName + "_d2"));
    EXPECT_TRUE(Verifier::verifyScalar(paramNpu[0], paramGolden[0], cfg, p.caseName + "_param_sflag"));
    EXPECT_TRUE(Verifier::verifyScalar(paramNpu[1], paramGolden[1], cfg, p.caseName + "_param_h11"));
    EXPECT_TRUE(Verifier::verifyScalar(paramNpu[2], paramGolden[2], cfg, p.caseName + "_param_h21"));
    EXPECT_TRUE(Verifier::verifyScalar(paramNpu[3], paramGolden[3], cfg, p.caseName + "_param_h12"));
    EXPECT_TRUE(Verifier::verifyScalar(paramNpu[4], paramGolden[4], cfg, p.caseName + "_param_h22"));
}

// CSV-driven: all-host path (aclrtMallocHost pinned memory, direct call)
// Allocate the five pinned host scalars for the CSV-driven host path.
static void SrotmgAllocHostBuffers(float** d1, float** d2, float** x1, float** y1, float** param)
{
    ASSERT_EQ(aclrtMallocHost(reinterpret_cast<void**>(d1), sizeof(float)), ACL_SUCCESS);
    ASSERT_EQ(aclrtMallocHost(reinterpret_cast<void**>(d2), sizeof(float)), ACL_SUCCESS);
    ASSERT_EQ(aclrtMallocHost(reinterpret_cast<void**>(x1), sizeof(float)), ACL_SUCCESS);
    ASSERT_EQ(aclrtMallocHost(reinterpret_cast<void**>(y1), sizeof(float)), ACL_SUCCESS);
    ASSERT_EQ(aclrtMallocHost(reinterpret_cast<void**>(param), 5 * sizeof(float)), ACL_SUCCESS);
}

// Release the five pinned host scalars.
static void SrotmgFreeHostBuffers(float* d1, float* d2, float* x1, float* y1, float* param)
{
    if (d1) {
        aclrtFreeHost(d1);
    }
    if (d2) {
        aclrtFreeHost(d2);
    }
    if (x1) {
        aclrtFreeHost(x1);
    }
    if (y1) {
        aclrtFreeHost(y1);
    }
    if (param) {
        aclrtFreeHost(param);
    }
}

// CSV-driven host path: accuracy case body (pinned host memory, direct call).
static void SrotmgHostAccuracyCase(aclblasHandle_t handle, const SrotmgArch22Param& p)
{
    float* d1 = nullptr;
    float* d2 = nullptr;
    float* x1 = nullptr;
    float* y1 = nullptr;
    float* param = nullptr;
    SrotmgAllocHostBuffers(&d1, &d2, &x1, &y1, &param);

    *d1 = p.d1;
    *d2 = p.d2;
    *x1 = p.x1;
    *y1 = p.y1;

    // Golden
    float d1G = p.d1;
    float d2G = p.d2;
    float x1G = p.x1;
    float y1G = p.y1;
    float paramG[5] = {};
    ASSERT_EQ(aclblasSrotmg_cpu(handle, &d1G, &d2G, &x1G, &y1G, paramG), ACLBLAS_STATUS_SUCCESS);
    SrotmgContractGoldenOverride(p.d1, p.d2, p.x1, p.y1, d1G, d2G, x1G, paramG);

    aclblasStatus_t ret = aclblasSrotmg(
        handle, p.d1Null ? nullptr : d1, p.d2Null ? nullptr : d2, p.x1Null ? nullptr : x1, p.y1Null ? nullptr : y1,
        p.paramNull ? nullptr : param);
    EXPECT_EQ(static_cast<int>(ret), static_cast<int>(p.expectResult));

    if (ret == ACLBLAS_STATUS_SUCCESS) {
        VerifyConfig cfg;
        cfg.mode = (p.mereThreshold > 0.0) ? PrecisionMode::MERE_MARE : PrecisionMode::EXACT;
        if (p.mereThreshold > 0.0) {
            cfg.mereThreshold = p.mereThreshold;
            cfg.mareMultiplier = p.mareMultiplier;
        }
        SrotmgVerifyOutputs(*d1, *d2, *x1, param, d1G, d2G, x1G, paramG, cfg, p.caseName);
    }

    SrotmgFreeHostBuffers(d1, d2, x1, y1, param);
}

// CSV-driven host path: perf case body (plain stack scalars, direct call).
static void SrotmgHostPerfCase(aclblasHandle_t handle, const SrotmgArch22Param& p)
{
    constexpr int WARMUP = 20;
    constexpr int SAMPLES = 1000;
    float init[3] = {p.d1, p.d2, p.x1};
    float d1 = init[0];
    float d2 = init[1];
    float x1 = init[2];
    float y1 = p.y1;
    float param[5] = {};
    for (int i = 0; i < WARMUP; i++) {
        d1 = init[0];
        d2 = init[1];
        x1 = init[2];
        aclblasSrotmg(handle, &d1, &d2, &x1, &y1, param);
    }
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < SAMPLES; i++) {
        d1 = init[0];
        d2 = init[1];
        x1 = init[2];
        aclblasSrotmg(handle, &d1, &d2, &x1, &y1, param);
    }
    auto t1 = std::chrono::steady_clock::now();
    double avgUs = std::chrono::duration<double, std::micro>(t1 - t0).count() / SAMPLES;
    printf("[PERF-HOST] %s iters=%d avg=%.3f us\n", p.caseName.c_str(), SAMPLES, avgUs);
}

TEST_P(SrotmgArch22Test, CsvDrivenHost)
{
    const auto& p = GetParam();
    if (IsPerfCase(p.caseName)) {
        SrotmgHostPerfCase(handle_, p);
        return;
    }
    SrotmgHostAccuracyCase(handle_, p);
}
