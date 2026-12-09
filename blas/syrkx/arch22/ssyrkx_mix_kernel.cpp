/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cstdint>

#include "ssyrkx_kernel.h"
#include "ssyrkx_tiling_data.h"

#include "kernel_operator.h"

using namespace AscendC;

namespace {
constexpr uint32_t SSYRKX_RAW_M = SSYRKX_MIX_TILE_M;                        // 64
constexpr uint32_t SSYRKX_SUB_N = 256U;                                     // 64x256 = 64 KB -> dbL0C=2 & dbL0B=2
constexpr uint32_t SSYRKX_EARLY_N = 256U;                                   // Early wakeup after first 256 rows
constexpr uint32_t SSYRKX_EARLY_THRESH = 512U;                              // Proven optimal vs 320U
constexpr uint32_t SSYRKX_CHUNK_N = 1152U;                                  // 4608B (9x512B), 2*1152=2304>=2220
constexpr uint32_t SSYRKX_SLOTS_PER_UNIT = 4U;                              // <=3 chunks per unit for n<=2304
constexpr uint32_t SSYRKX_BATCH_COLS = 10U;                                 // 10x1152 = 11520 floats = 45 KB
constexpr uint32_t SSYRKX_BATCH_FLOATS = SSYRKX_BATCH_COLS * SSYRKX_CHUNK_N;
constexpr uint32_t SSYRKX_RAW_STORAGE_BYTES = 188416U;                      // 47104 floats <= 192 KB UB
constexpr uint32_t SSYRKX_RAW_FLOATS_PER_BLOCK = 8U;
constexpr float SSYRKX_SAFE_AB_THRESH = 1.0e14F;

__aicore__ inline uint32_t MixAlignUp(uint32_t v, uint32_t a)
{
    if (a == 0U) {
        return v;
    }
    return ((v + a - 1U) / a) * a;
}

__aicore__ inline uint32_t MixFloatToBits(float x)
{
    union {
        float f;
        uint32_t u;
    } v{};
    v.f = x;
    return v.u;
}

__aicore__ inline float MixBitsToFloat(uint32_t u)
{
    union {
        uint32_t u;
        float f;
    } v{};
    v.u = u;
    return v.f;
}

struct MixExtF32 {
    float m;
    int32_t e;
    bool special;
};

__aicore__ inline MixExtF32 MixExtFrom(float x)
{
    const uint32_t bits = MixFloatToBits(x);
    const uint32_t expBits = (bits >> 23U) & 0xFFU;
    const uint32_t fracBits = bits & 0x7FFFFFU;
    if (expBits == 0xFFU) {
        return MixExtF32{x, 0, true};
    }
    if (expBits == 0U && fracBits == 0U) {
        return MixExtF32{0.0F, 0, false};
    }
    if (expBits == 0U) {
        float scaled = x * MixBitsToFloat(0x5F800000U); // 2^64
        const uint32_t sb = MixFloatToBits(scaled);
        const int32_t se = static_cast<int32_t>((sb >> 23U) & 0xFFU) - 127 - 64;
        const float sm = MixBitsToFloat((sb & 0x807FFFFFU) | 0x3F800000U);
        return MixExtF32{sm, se, false};
    }
    const int32_t e = static_cast<int32_t>(expBits) - 127;
    const float m = MixBitsToFloat((bits & 0x807FFFFFU) | 0x3F800000U);
    return MixExtF32{m, e, false};
}

__aicore__ inline float MixLdexpF(float x, int32_t expShift)
{
    if (x == 0.0F) {
        return x;
    }
    float v = x;
    int32_t e = expShift;
    while (e > 64) {
        v *= MixBitsToFloat(0x5F800000U);
        e -= 64;
    }
    while (e < -64) {
        v *= MixBitsToFloat(0x1F800000U);
        e += 64;
    }
    return v * MixBitsToFloat(static_cast<uint32_t>(e + 127) << 23U);
}

__aicore__ inline MixExtF32 MixExtNorm(float m, int32_t e)
{
    if (m == 0.0F) {
        return MixExtF32{0.0F, 0, false};
    }
    const uint32_t bits = MixFloatToBits(m);
    const uint32_t expBits = (bits >> 23U) & 0xFFU;
    if (expBits == 0xFFU) {
        return MixExtF32{m, 0, true};
    }
    if (expBits == 0U) {
        return MixExtFrom(MixLdexpF(m, e));
    }
    const int32_t de = static_cast<int32_t>(expBits) - 127;
    const float nm = MixBitsToFloat((bits & 0x807FFFFFU) | 0x3F800000U);
    return MixExtF32{nm, e + de, false};
}

__aicore__ inline MixExtF32 MixExtMul(MixExtF32 a, MixExtF32 b)
{
    if (a.special || b.special) {
        const float af = a.special ? a.m : MixLdexpF(a.m, a.e);
        const float bf = b.special ? b.m : MixLdexpF(b.m, b.e);
        return MixExtF32{af * bf, 0, true};
    }
    if (a.m == 0.0F || b.m == 0.0F) {
        return MixExtF32{0.0F, 0, false};
    }
    return MixExtNorm(a.m * b.m, a.e + b.e);
}

__aicore__ inline MixExtF32 MixExtAdd(MixExtF32 a, MixExtF32 b)
{
    if (a.special || b.special) {
        const float af = a.special ? a.m : MixLdexpF(a.m, a.e);
        const float bf = b.special ? b.m : MixLdexpF(b.m, b.e);
        return MixExtF32{af + bf, 0, true};
    }
    if (a.m == 0.0F) {
        return b;
    }
    if (b.m == 0.0F) {
        return a;
    }
    if (a.e < b.e) {
        MixExtF32 tmp = a;
        a = b;
        b = tmp;
    }
    const int32_t diff = a.e - b.e;
    if (diff > 30) {
        return a;
    }
    const float bScaled = b.m * MixBitsToFloat(static_cast<uint32_t>(127 - diff) << 23U);
    return MixExtNorm(a.m + bScaled, a.e);
}

__aicore__ inline float MixExtToFloat(MixExtF32 a)
{
    if (a.special) {
        return a.m;
    }
    if (a.m == 0.0F) {
        return 0.0F;
    }
    if (a.e > 127) {
        return (a.m < 0.0F) ? MixBitsToFloat(0xFF800000U) : MixBitsToFloat(0x7F800000U);
    }
    if (a.e < -150) {
        return 0.0F;
    }
    return MixLdexpF(a.m, a.e);
}

struct MixChunk {
    uint32_t c0;
    uint32_t cw;        // <= 64
    uint32_t r0;
    uint32_t rw;        // <= 1152
    uint32_t rPad;      // 0..15 leading pad so (r0 - rPad) is 64B-aligned for Nd2Nz
    uint32_t rowStride; // 512B-aligned non-pow2 Fixpipe stride
    uint32_t slotOff;   // 512B-aligned offset inside unit's ring arena
    uint32_t bandId;    // 0 or 1
    bool hasCorner;
};

__aicore__ inline void MixPushChunk(
    MixChunk chunks[SSYRKX_SLOTS_PER_UNIT], uint32_t& count, uint32_t& curOff,
    uint32_t c0, uint32_t cw, uint32_t r0, uint32_t rw, uint32_t rPad, uint32_t rs, uint32_t bi, bool hasCorner)
{
    chunks[count++] = MixChunk{c0, cw, r0, rw, rPad, rs, curOff, bi, hasCorner};
    curOff += MixAlignUp(cw * rs, 128U);
    if ((curOff & 1023U) == 0U) {
        curOff += 128U; // Stagger 512B across slots so consecutive slots never hit same 4KB L2 set!
    }
}

__aicore__ inline uint32_t MixNonPow2Stride(uint32_t rw)
{
    uint32_t rs = MixAlignUp(rw, 128U);
    if (rs == 256U || rs == 512U || rs == 1024U) {
        rs += 128U;
    }
    return rs;
}

template <bool IS_UPPER, bool IS_TRANS>
__aicore__ inline uint32_t MixLowerAShift(uint32_t n)
{
    if constexpr (!IS_UPPER && IS_TRANS) {
        if (n > SSYRKX_CHUNK_N) {
            return (128U - ((n - SSYRKX_CHUNK_N) & 127U)) & 127U;
        }
    }
    return 0U;
}

template <bool IS_UPPER, bool IS_TRANS = false>
__aicore__ inline uint32_t MixBuildUnitChunksT(
    const SsyrkxMixTilingData& t, uint32_t unit, MixChunk chunks[SSYRKX_SLOTS_PER_UNIT])
{
    const uint32_t totalBands = t.bandW;
    // Small band first staggers AIC Fixpipe & AIV MTE2/MTE3 across units (avoids GM contention!).
    const uint32_t bFirst = IS_UPPER ? unit : (totalBands - 1U - unit);
    const uint32_t bSecond = (totalBands - 1U) - bFirst;
    const uint32_t bands[2] = {bFirst, bSecond};
    const uint32_t aShift = MixLowerAShift<IS_UPPER, IS_TRANS>(t.n);

    uint32_t count = 0U;
    uint32_t curOff = 0U;

    for (uint32_t bi = 0U; bi < 2U; ++bi) {
        const uint32_t b = bands[bi];
        const uint32_t c0 = static_cast<uint32_t>((static_cast<uint64_t>(b) * t.n) / totalBands);
        const uint32_t c1 = static_cast<uint32_t>((static_cast<uint64_t>(b + 1U) * t.n) / totalBands);
        if (c0 >= c1) {
            continue;
        }
        const uint32_t cw = c1 - c0;
        if constexpr (IS_UPPER) {
            if (c1 <= SSYRKX_CHUNK_N) {
                MixPushChunk(chunks, count, curOff, c0, cw, 0U, c1, 0U, MixNonPow2Stride(c1), bi, true);
            } else {
                const uint32_t split = (c0 < SSYRKX_CHUNK_N) ? c0 : SSYRKX_CHUNK_N;
                const uint32_t rw2 = c1 - split;
                const uint32_t pad2 = (rw2 + (split & 15U) <= SSYRKX_CHUNK_N) ? (split & 15U) : 0U;
                // Mirror LOWER order: staggered corner chunk first, denseRingCopy 1152-row rect last!
                MixPushChunk(chunks, count, curOff, c0, cw, split, rw2, pad2, MixNonPow2Stride(rw2 + pad2), bi, true);
                MixPushChunk(chunks, count, curOff, c0, cw, 0U, split, 0U, MixNonPow2Stride(split), bi, false);
            }
        } else {
            const uint32_t totalRows = t.n - c0;
            if (totalRows <= SSYRKX_CHUNK_N) {
                const uint32_t rawPad0 = (c0 + aShift) & 15U;
                const uint32_t pad0 = (c0 >= rawPad0 && totalRows + rawPad0 <= SSYRKX_CHUNK_N) ? rawPad0 : 0U;
                MixPushChunk(
                    chunks, count, curOff, c0, cw, c0, totalRows, pad0, MixNonPow2Stride(totalRows + pad0), bi, true);
            } else {
                const uint32_t split =
                    ((t.n - c1) < SSYRKX_CHUNK_N) ? c1 : (t.n - SSYRKX_CHUNK_N);
                const uint32_t rw1 = split - c0;
                const uint32_t rawPad1 = (c0 + aShift) & 15U;
                const uint32_t pad1 = (c0 >= rawPad1 && rw1 + rawPad1 <= SSYRKX_CHUNK_N) ? rawPad1 : 0U;
                MixPushChunk(chunks, count, curOff, c0, cw, c0, rw1, pad1, MixNonPow2Stride(rw1 + pad1), bi, true);
                const uint32_t rw2 = t.n - split;
                // With aShift on LOWER+TRANS, (split + aShift) is 512B-aligned and rw2==1152 uses denseRingCopy.
                MixPushChunk(chunks, count, curOff, c0, cw, split, rw2, 0U, MixNonPow2Stride(rw2), bi, false);
            }
        }
    }
    return count;
}

__aicore__ inline void InitRawLoad3D(
    LoadData3DParamsV2<float>& p, uint32_t widthKPad16, uint32_t channelMNPad16)
{
    p = {};
    p.l1H = 1U;
    p.l1W = widthKPad16;
    p.channelSize = channelMNPad16;
    p.kExtension = channelMNPad16;
    p.mExtension = widthKPad16;
    p.strideW = 1U;
    p.strideH = 1U;
    p.filterW = 1U;
    p.filterH = 1U;
    p.dilationFilterW = 1U;
    p.dilationFilterH = 1U;
    p.filterSizeW = false;
    p.filterSizeH = false;
    p.enTranspose = true;
    p.fMatrixCtrl = false;
}

__aicore__ inline void MixZeroL1Fast(const LocalTensor<float>& dst, uint32_t totalBytes)
{
    const uint32_t full4K = totalBytes >> 12U;
    uint32_t offsetElems = 0U;
    if (full4K > 0U) {
        InitConstValueParams<float> p{};
        p.repeatTimes = static_cast<uint16_t>(full4K);
        p.blockNum = 128U; // 128 * 32B = 4096B per repeat
        p.dstGap = 0U;
        p.initValue = 0.0F;
        InitConstValue(dst, p);
        offsetElems = full4K << 10U;
    }
    const uint32_t remBytes = totalBytes & 4095U;
    if (remBytes > 0U) {
        InitConstValueParams<float> p{};
        p.repeatTimes = 1U;
        p.blockNum = static_cast<uint16_t>(remBytes >> 5U);
        p.dstGap = 0U;
        p.initValue = 0.0F;
        InitConstValue(dst[offsetElems], p);
    }
}

constexpr uint32_t SSYRKX_WIDE_B1_SLICE = 32U * SSYRKX_SUB_N; // 8192 floats = 32 KB per K-slice

struct CubeKMeta {
    uint32_t kIters;
    uint32_t kLen[4];
    uint32_t kPad16[4];
    bool needKZero[4];
    uint32_t mmadK[4];
};

__aicore__ __attribute__((always_inline)) inline CubeKMeta MakeCubeKMeta(uint32_t kTotal)
{
    CubeKMeta km{};
    km.kIters = (kTotal + 31U) / 32U;
    for (uint32_t ki = 0U; ki < km.kIters; ++ki) {
        const uint32_t rem = kTotal - ki * 32U;
        km.kLen[ki] = (rem > 32U) ? 32U : rem;
        km.kPad16[ki] = MixAlignUp(km.kLen[ki], 16U);
        km.needKZero[ki] = (((km.kLen[ki] + 7U) / 8U) < (km.kPad16[ki] / 8U));
        km.mmadK[ki] = km.needKZero[ki] ? km.kPad16[ki] : km.kLen[ki];
    }
    return km;
}

__aicore__ __attribute__((always_inline)) inline void CopyNd2NzMatrix(
    const LocalTensor<float>& dst, const GlobalTensor<float>& srcGm, uint64_t gmOff,
    uint32_t nVal, uint32_t dVal, uint32_t srcLd, uint32_t dstC0Stride)
{
    Nd2NzParams matCopy{};
    matCopy.ndNum = 1U;
    matCopy.nValue = static_cast<uint16_t>(nVal);
    matCopy.dValue = static_cast<uint16_t>(dVal);
    matCopy.srcNdMatrixStride = 0U;
    matCopy.srcDValue = static_cast<uint16_t>(srcLd);
    matCopy.dstNzC0Stride = static_cast<uint16_t>(dstC0Stride);
    matCopy.dstNzNStride = 1U;
    matCopy.dstNzMatrixStride = 0U;
    DataCopy(dst, srcGm[gmOff], matCopy);
}

__aicore__ __attribute__((always_inline)) inline void ZeroCubeL1Narrow(const CubeKMeta& km)
{
    LocalTensor<float> a1[2] = {
        LocalTensor<float>{TPosition::A1, 0U, SSYRKX_RAW_M * 32U},
        LocalTensor<float>{TPosition::A1, 8192U, SSYRKX_RAW_M * 32U}};
    LocalTensor<float> b1[2] = {
        LocalTensor<float>{TPosition::B1, 16384U, 32U * SSYRKX_CHUNK_N},
        LocalTensor<float>{TPosition::B1, 163840U, 32U * SSYRKX_CHUNK_N}};
    bool zeroedAny = false;
    for (uint32_t ki = 0U; ki < km.kIters; ++ki) {
        if (km.needKZero[ki]) {
            const uint32_t kpBytes = km.kPad16[ki] * static_cast<uint32_t>(sizeof(float));
            MixZeroL1Fast(a1[ki], SSYRKX_RAW_M * kpBytes);
            MixZeroL1Fast(b1[ki], SSYRKX_CHUNK_N * kpBytes);
            zeroedAny = true;
        }
    }
    if (zeroedAny) {
        PipeBarrier<PIPE_ALL>();
    }
}

__aicore__ __attribute__((always_inline)) inline void ZeroCubeL1Wide(const CubeKMeta& km)
{
    LocalTensor<float> a1[4] = {
        LocalTensor<float>{TPosition::A1, 0U, SSYRKX_RAW_M * 32U},
        LocalTensor<float>{TPosition::A1, 8192U, SSYRKX_RAW_M * 32U},
        LocalTensor<float>{TPosition::A1, 16384U, SSYRKX_RAW_M * 32U},
        LocalTensor<float>{TPosition::A1, 24576U, SSYRKX_RAW_M * 32U}};
    LocalTensor<float> b1[2] = {
        LocalTensor<float>{TPosition::B1, 32768U, 128U * SSYRKX_SUB_N},
        LocalTensor<float>{TPosition::B1, 163840U, 128U * SSYRKX_SUB_N}};
    bool zeroedAny = false;
    for (uint32_t ki = 0U; ki < km.kIters; ++ki) {
        if (km.needKZero[ki]) {
            const uint32_t kpBytes = km.kPad16[ki] * static_cast<uint32_t>(sizeof(float));
            MixZeroL1Fast(a1[ki], SSYRKX_RAW_M * kpBytes);
            MixZeroL1Fast(b1[0][ki * SSYRKX_WIDE_B1_SLICE], SSYRKX_SUB_N * kpBytes);
            MixZeroL1Fast(b1[1][ki * SSYRKX_WIDE_B1_SLICE], SSYRKX_SUB_N * kpBytes);
            zeroedAny = true;
        }
    }
    if (zeroedAny) {
        PipeBarrier<PIPE_ALL>();
    }
}

__aicore__ __attribute__((always_inline)) inline void LoadBandA2FromL1(
    LocalTensor<float>* a1, LocalTensor<float>* a2, const CubeKMeta& km,
    uint32_t mPad16, uint32_t loadedBand, TEventID evSync)
{
    if (loadedBand != 0xFFFFFFFFU) {
        WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
        SetFlag<HardEvent::M_MTE1>(EVENT_ID0);
        WaitFlag<HardEvent::M_MTE1>(EVENT_ID1);
        SetFlag<HardEvent::M_MTE1>(EVENT_ID1);
    }
    for (uint32_t ki = 0U; ki < km.kIters; ++ki) {
        LoadData3DParamsV2<float> aLoad{};
        InitRawLoad3D(aLoad, km.kPad16[ki], mPad16);
        LoadData(a2[ki], a1[ki], aLoad);
    }
    SetFlag<HardEvent::MTE1_M>(evSync);
    WaitFlag<HardEvent::MTE1_M>(evSync);
}

__aicore__ __attribute__((always_inline)) inline void EmitCubeFixpipeSubTile(
    const GlobalTensor<float>& ringUnitGm, const LocalTensor<float>& c1Buf,
    const MixChunk& ch, uint32_t subOff, uint32_t pw, uint32_t mPad16, TEventID ev, bool earlyWake)
{
    FixpipeParamsV220 fix{};
    fix.mSize = static_cast<uint16_t>(ch.cw);
    fix.nSize = static_cast<uint16_t>(pw);
    fix.srcStride = static_cast<uint16_t>(mPad16);
    fix.dstStride = static_cast<uint32_t>(ch.rowStride);
    fix.ndNum = 1U;
    fix.srcNdStride = 0U;
    fix.dstNdStride = 0U;

    SetFlag<HardEvent::M_FIX>(ev);
    WaitFlag<HardEvent::M_FIX>(ev);
    Fixpipe(ringUnitGm[ch.slotOff + subOff], c1Buf, fix);
    SetFlag<HardEvent::FIX_M>(ev);
    if (earlyWake && subOff == 0U) {
        CrossCoreSetFlag<2, PIPE_FIX>(4U);
    }
}

__aicore__ __attribute__((always_inline)) inline void RunCubeOneMmadStep(
    const LocalTensor<float>& c1Buf, const LocalTensor<float>& a2Buf,
    const LocalTensor<float>& b2Buf, const LocalTensor<float>& b1Src,
    uint32_t kPad16, uint32_t mmadK, uint32_t mPad16, uint32_t nPad16, bool initC, TEventID ev)
{
    LoadData3DParamsV2<float> bLoad{};
    InitRawLoad3D(bLoad, kPad16, nPad16);
    MmadParams mmad{};
    mmad.m = static_cast<uint16_t>(mPad16);
    mmad.n = static_cast<uint16_t>(nPad16);
    mmad.k = static_cast<uint16_t>(mmadK);
    mmad.cmatrixInitVal = initC;
    WaitFlag<HardEvent::M_MTE1>(ev);
    LoadData(b2Buf, b1Src, bLoad);
    SetFlag<HardEvent::MTE1_M>(ev);
    WaitFlag<HardEvent::MTE1_M>(ev);
    Mmad(c1Buf, a2Buf, b2Buf, mmad);
    SetFlag<HardEvent::M_MTE1>(ev);
}

__aicore__ __attribute__((always_inline)) inline void InitCubeBaseEvents(bool wideK)
{
    SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
    if (wideK) {
        SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID3);
    }
    SetFlag<HardEvent::M_MTE1>(EVENT_ID0);
    SetFlag<HardEvent::M_MTE1>(EVENT_ID1);
    SetFlag<HardEvent::FIX_M>(EVENT_ID0);
    SetFlag<HardEvent::FIX_M>(EVENT_ID1);
}

__aicore__ __attribute__((always_inline)) inline void DrainCubeBaseEvents(bool wideK)
{
    WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
    if (wideK) {
        WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID3);
    }
    WaitFlag<HardEvent::FIX_M>(EVENT_ID0);
    WaitFlag<HardEvent::FIX_M>(EVENT_ID1);
    WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
    WaitFlag<HardEvent::M_MTE1>(EVENT_ID1);
    SetFlag<HardEvent::FIX_S>(EVENT_ID0);
    WaitFlag<HardEvent::FIX_S>(EVENT_ID0);
}

__aicore__ __attribute__((always_inline)) inline void RunNarrowCubeSubTile(
    const GlobalTensor<float>& ringUnitGm, LocalTensor<float>* a2, LocalTensor<float>* b1,
    LocalTensor<float>* b2, LocalTensor<float>* c1, const CubeKMeta& km,
    const MixChunk& ch, uint32_t subOff, uint32_t pw, uint32_t mPad16, uint32_t p, bool earlyWake)
{
    const uint32_t nPad16 = MixAlignUp(pw, 16U);
    const TEventID ev = (p == 0U) ? EVENT_ID0 : EVENT_ID1;
    WaitFlag<HardEvent::FIX_M>(ev);
    for (uint32_t ki = 0U; ki < km.kIters; ++ki) {
        RunCubeOneMmadStep(
            c1[p], a2[ki], b2[p], b1[ki][subOff * km.kPad16[ki]],
            km.kPad16[ki], km.mmadK[ki], mPad16, nPad16, ki == 0U, ev);
    }
    EmitCubeFixpipeSubTile(ringUnitGm, c1[p], ch, subOff, pw, mPad16, ev, earlyWake);
}

__aicore__ __attribute__((always_inline)) inline void RunNarrowCubeChunk(
    const GlobalTensor<float>& aSrcGm, uint32_t aLd, const GlobalTensor<float>& bSrcGm, uint32_t bLd,
    const GlobalTensor<float>& ringUnitGm, LocalTensor<float>* a1, LocalTensor<float>* b1,
    LocalTensor<float>* a2, LocalTensor<float>* b2, LocalTensor<float>* c1, const CubeKMeta& km,
    const MixChunk& ch, uint32_t ci, bool c0WasSmall, bool allowC1EarlyWake,
    uint32_t& loadedBand, uint32_t& subIdx)
{
    const uint32_t mPad16 = MixAlignUp(ch.cw, 16U);
    const bool needBandLoad = (ch.bandId != loadedBand);
    const uint32_t r0Load = ch.r0 - ch.rPad;
    const uint32_t rwLoad = ch.rw + ch.rPad;

    WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
    for (uint32_t ki = 0U; ki < km.kIters; ++ki) {
        if (needBandLoad) {
            CopyNd2NzMatrix(
                a1[ki], bSrcGm, static_cast<uint64_t>(ki * 32U) * bLd + ch.c0,
                km.kLen[ki], ch.cw, bLd, km.kPad16[ki]);
        }
        CopyNd2NzMatrix(
            b1[ki], aSrcGm, static_cast<uint64_t>(ki * 32U) * aLd + r0Load,
            km.kLen[ki], rwLoad, aLd, km.kPad16[ki]);
    }
    SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
    WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
    if (needBandLoad) {
        LoadBandA2FromL1(a1, a2, km, mPad16, loadedBand, EVENT_ID2);
        loadedBand = ch.bandId;
    }
    const bool earlyWake =
        (ci == 0U && ch.rw > SSYRKX_EARLY_THRESH) ||
        (allowC1EarlyWake && ci == 1U && c0WasSmall && ch.rw > SSYRKX_EARLY_THRESH);
    for (uint32_t subOff = 0U; subOff < rwLoad; subOff += SSYRKX_SUB_N) {
        const uint32_t pw = (subOff + SSYRKX_SUB_N > rwLoad) ? (rwLoad - subOff) : SSYRKX_SUB_N;
        RunNarrowCubeSubTile(ringUnitGm, a2, b1, b2, c1, km, ch, subOff, pw, mPad16, (subIdx++) & 1U, earlyWake);
    }
    SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
    CrossCoreSetFlag<2, PIPE_FIX>(ci);
}

struct CubeGmTriplet {
    GlobalTensor<float> aSrcGm;
    GlobalTensor<float> bSrcGm;
    GlobalTensor<float> ringUnitGm;
    LocalTensor<float> b2[2];
    LocalTensor<float> c1[2];

    __aicore__ __attribute__((always_inline)) inline void Init(
        __gm__ float* aSrcPtr, __gm__ float* bSrcPtr, __gm__ float* ringUnitPtr, uint32_t unitSlotFloats)
    {
        aSrcGm.SetGlobalBuffer(aSrcPtr);
        bSrcGm.SetGlobalBuffer(bSrcPtr);
        ringUnitGm.SetGlobalBuffer(ringUnitPtr, unitSlotFloats);
        b2[0] = LocalTensor<float>{TPosition::B2, 0U, 32U * SSYRKX_SUB_N};
        b2[1] = LocalTensor<float>{TPosition::B2, 32768U, 32U * SSYRKX_SUB_N};
        c1[0] = LocalTensor<float>{TPosition::CO1, 0U, SSYRKX_RAW_M * SSYRKX_SUB_N};
        c1[1] = LocalTensor<float>{TPosition::CO1, 65536U, SSYRKX_RAW_M * SSYRKX_SUB_N};
    }
};

__aicore__ inline void RunRawCubeLoop(
    __gm__ float* aSrcPtr, uint32_t aLd, __gm__ float* bSrcPtr, uint32_t bLd,
    __gm__ float* ringUnitPtr, const MixChunk chunks[SSYRKX_SLOTS_PER_UNIT],
    uint32_t numChunks, uint32_t kTotal, uint32_t unitSlotFloats, bool alreadyZeroed, bool allowC1EarlyWake)
{
    CubeGmTriplet gm;
    gm.Init(aSrcPtr, bSrcPtr, ringUnitPtr, unitSlotFloats);
    const CubeKMeta km = MakeCubeKMeta(kTotal);
    LocalTensor<float> a1[2] = {
        LocalTensor<float>{TPosition::A1, 0U, SSYRKX_RAW_M * 32U},
        LocalTensor<float>{TPosition::A1, 8192U, SSYRKX_RAW_M * 32U}};
    LocalTensor<float> b1[2] = {
        LocalTensor<float>{TPosition::B1, 16384U, 32U * SSYRKX_CHUNK_N},
        LocalTensor<float>{TPosition::B1, 163840U, 32U * SSYRKX_CHUNK_N}};
    LocalTensor<float> a2[2] = {
        LocalTensor<float>{TPosition::A2, 0U, SSYRKX_RAW_M * 32U},
        LocalTensor<float>{TPosition::A2, 8192U, SSYRKX_RAW_M * 32U}};

    if (!alreadyZeroed) {
        ZeroCubeL1Narrow(km);
    }
    InitCubeBaseEvents(false);
    uint32_t loadedBand = 0xFFFFFFFFU;
    uint32_t subIdx = 0U;
    const bool c0WasSmall = (chunks[0].rw <= SSYRKX_EARLY_THRESH);
    for (uint32_t ci = 0U; ci < numChunks; ++ci) {
        RunNarrowCubeChunk(
            gm.aSrcGm, aLd, gm.bSrcGm, bLd, gm.ringUnitGm, a1, b1, a2, gm.b2, gm.c1, km,
            chunks[ci], ci, c0WasSmall, allowC1EarlyWake, loadedBand, subIdx);
    }
    DrainCubeBaseEvents(false);
}

__aicore__ __attribute__((always_inline)) inline void PrefetchWideKB1Slice(
    const LocalTensor<float>& b1Slot, const GlobalTensor<float>& aSrcGm, const CubeKMeta& km,
    uint32_t aLd, uint32_t rBase, uint32_t pw, TEventID evB)
{
    WaitFlag<HardEvent::MTE1_MTE2>(evB);
    for (uint32_t ki = 0U; ki < km.kIters; ++ki) {
        const uint64_t aOff = static_cast<uint64_t>(ki * 32U) * aLd + rBase;
        CopyNd2NzMatrix(b1Slot[ki * SSYRKX_WIDE_B1_SLICE], aSrcGm, aOff, km.kLen[ki], pw, aLd, km.kPad16[ki]);
    }
    SetFlag<HardEvent::MTE2_MTE1>(evB);
}

__aicore__ __attribute__((always_inline)) inline void RunWideKCubeSubTile(
    const GlobalTensor<float>& aSrcGm, const GlobalTensor<float>& ringUnitGm,
    LocalTensor<float>* a2, LocalTensor<float>* b1, LocalTensor<float>* b2, LocalTensor<float>* c1,
    const CubeKMeta& km, const MixChunk& ch, uint32_t aLd, uint32_t r0Load, uint32_t rwLoad,
    uint32_t subOff, uint32_t mPad16, uint32_t p, bool earlyWake)
{
    const uint32_t pw = (subOff + SSYRKX_SUB_N > rwLoad) ? (rwLoad - subOff) : SSYRKX_SUB_N;
    const uint32_t nPad16 = MixAlignUp(pw, 16U);
    const TEventID ev = (p == 0U) ? EVENT_ID0 : EVENT_ID1;
    const TEventID evB = (p == 0U) ? EVENT_ID2 : EVENT_ID3;

    if (subOff + SSYRKX_SUB_N < rwLoad) {
        const uint32_t nextOff = subOff + SSYRKX_SUB_N;
        const uint32_t npw = (nextOff + SSYRKX_SUB_N > rwLoad) ? (rwLoad - nextOff) : SSYRKX_SUB_N;
        const uint32_t np = p ^ 1U;
        PrefetchWideKB1Slice(b1[np], aSrcGm, km, aLd, r0Load + nextOff, npw, (np == 0U) ? EVENT_ID2 : EVENT_ID3);
    }

    WaitFlag<HardEvent::MTE2_MTE1>(evB);
    WaitFlag<HardEvent::FIX_M>(ev);
    for (uint32_t ki = 0U; ki < km.kIters; ++ki) {
        RunCubeOneMmadStep(
            c1[p], a2[ki], b2[p], b1[p][ki * SSYRKX_WIDE_B1_SLICE],
            km.kPad16[ki], km.mmadK[ki], mPad16, nPad16, ki == 0U, ev);
    }
    SetFlag<HardEvent::MTE1_MTE2>(evB);
    EmitCubeFixpipeSubTile(ringUnitGm, c1[p], ch, subOff, pw, mPad16, ev, earlyWake);
}

__aicore__ __attribute__((always_inline)) inline void RunWideKCubeChunk(
    const GlobalTensor<float>& aSrcGm, uint32_t aLd, const GlobalTensor<float>& bSrcGm, uint32_t bLd,
    const GlobalTensor<float>& ringUnitGm, LocalTensor<float>* a1, LocalTensor<float>* b1,
    LocalTensor<float>* a2, LocalTensor<float>* b2, LocalTensor<float>* c1, const CubeKMeta& km,
    const MixChunk& ch, uint32_t ci, bool c0WasSmall, bool allowC1EarlyWake,
    uint32_t& loadedBand, uint32_t& subIdx)
{
    const uint32_t mPad16 = MixAlignUp(ch.cw, 16U);
    const uint32_t r0Load = ch.r0 - ch.rPad;
    const uint32_t rwLoad = ch.rw + ch.rPad;

    if (ch.bandId != loadedBand) {
        for (uint32_t ki = 0U; ki < km.kIters; ++ki) {
            CopyNd2NzMatrix(
                a1[ki], bSrcGm, static_cast<uint64_t>(ki * 32U) * bLd + ch.c0,
                km.kLen[ki], ch.cw, bLd, km.kPad16[ki]);
        }
        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID4);
        WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID4);
        LoadBandA2FromL1(a1, a2, km, mPad16, loadedBand, EVENT_ID4);
        loadedBand = ch.bandId;
    }
    if (rwLoad > 0U) {
        const uint32_t p0 = subIdx & 1U;
        const uint32_t pw0 = (SSYRKX_SUB_N > rwLoad) ? rwLoad : SSYRKX_SUB_N;
        PrefetchWideKB1Slice(b1[p0], aSrcGm, km, aLd, r0Load, pw0, (p0 == 0U) ? EVENT_ID2 : EVENT_ID3);
    }
    const bool earlyWake =
        (ci == 0U && ch.rw > SSYRKX_EARLY_THRESH) ||
        (allowC1EarlyWake && ci == 1U && c0WasSmall && ch.rw > SSYRKX_EARLY_THRESH);
    for (uint32_t subOff = 0U; subOff < rwLoad; subOff += SSYRKX_SUB_N) {
        RunWideKCubeSubTile(
            aSrcGm, ringUnitGm, a2, b1, b2, c1, km, ch, aLd, r0Load, rwLoad,
            subOff, mPad16, (subIdx++) & 1U, earlyWake);
    }
    CrossCoreSetFlag<2, PIPE_FIX>(ci);
}

// Wide-K Cube loop (64 < k <= 128): 4 K-slots in L1/L0A + double-buffered 256-row B1 with lookahead.
__aicore__ inline void RunRawCubeLoopWideK(
    __gm__ float* aSrcPtr, uint32_t aLd, __gm__ float* bSrcPtr, uint32_t bLd,
    __gm__ float* ringUnitPtr, const MixChunk chunks[SSYRKX_SLOTS_PER_UNIT],
    uint32_t numChunks, uint32_t kTotal, uint32_t unitSlotFloats, bool alreadyZeroed, bool allowC1EarlyWake)
{
    CubeGmTriplet gm;
    gm.Init(aSrcPtr, bSrcPtr, ringUnitPtr, unitSlotFloats);
    const CubeKMeta km = MakeCubeKMeta(kTotal);
    LocalTensor<float> a1[4] = {
        LocalTensor<float>{TPosition::A1, 0U, SSYRKX_RAW_M * 32U},
        LocalTensor<float>{TPosition::A1, 8192U, SSYRKX_RAW_M * 32U},
        LocalTensor<float>{TPosition::A1, 16384U, SSYRKX_RAW_M * 32U},
        LocalTensor<float>{TPosition::A1, 24576U, SSYRKX_RAW_M * 32U}};
    LocalTensor<float> b1[2] = {
        LocalTensor<float>{TPosition::B1, 32768U, 128U * SSYRKX_SUB_N},
        LocalTensor<float>{TPosition::B1, 163840U, 128U * SSYRKX_SUB_N}};
    LocalTensor<float> a2[4] = {
        LocalTensor<float>{TPosition::A2, 0U, SSYRKX_RAW_M * 32U},
        LocalTensor<float>{TPosition::A2, 8192U, SSYRKX_RAW_M * 32U},
        LocalTensor<float>{TPosition::A2, 16384U, SSYRKX_RAW_M * 32U},
        LocalTensor<float>{TPosition::A2, 24576U, SSYRKX_RAW_M * 32U}};

    if (!alreadyZeroed) {
        ZeroCubeL1Wide(km);
    }
    InitCubeBaseEvents(true);
    uint32_t loadedBand = 0xFFFFFFFFU;
    uint32_t subIdx = 0U;
    const bool c0WasSmall = (chunks[0].rw <= SSYRKX_EARLY_THRESH);
    for (uint32_t ci = 0U; ci < numChunks; ++ci) {
        RunWideKCubeChunk(
            gm.aSrcGm, aLd, gm.bSrcGm, bLd, gm.ringUnitGm, a1, b1, a2, gm.b2, gm.c1, km,
            chunks[ci], ci, c0WasSmall, allowC1EarlyWake, loadedBand, subIdx);
    }
    DrainCubeBaseEvents(true);
}

template <bool IS_UPPER, bool IS_TRANS>
__aicore__ inline void RunMixAicT(
    GM_ADDR aAddr, GM_ADDR bAddr, GM_ADDR wsAddr, const SsyrkxMixTilingData& t)
{
    SetHF32Mode(HF32Mode::DISABLE);
    const uint32_t unit = static_cast<uint32_t>(GetBlockIdx());
    if (unit >= t.unitNum) {
        return;
    }

    MixChunk chunks[SSYRKX_SLOTS_PER_UNIT];
    const uint32_t numChunks = MixBuildUnitChunksT<IS_UPPER, IS_TRANS>(t, unit, chunks);
    const uint32_t aShift = MixLowerAShift<IS_UPPER, IS_TRANS>(t.n);

    bool alreadyZeroed = false;
    if constexpr (IS_TRANS) {
        const CubeKMeta km = MakeCubeKMeta(t.k);
        if (t.k <= 64U) {
            ZeroCubeL1Narrow(km);
        } else {
            ZeroCubeL1Wide(km);
        }
        alreadyZeroed = true;
        CrossCoreWaitFlag<2>(7U);
        CrossCoreSetFlag<0, PIPE_FIX>(6U);
        CrossCoreWaitFlag<0>(6U);
    }
    if (numChunks == 0U) {
        return;
    }

    __gm__ float* aSrcPtr = IS_TRANS ? (reinterpret_cast<__gm__ float*>(wsAddr + t.aTOff) + aShift)
                                     : reinterpret_cast<__gm__ float*>(aAddr);
    __gm__ float* bSrcPtr = IS_TRANS ? reinterpret_cast<__gm__ float*>(wsAddr + t.bTOff)
                                     : reinterpret_cast<__gm__ float*>(bAddr);
    const uint32_t aLd = IS_TRANS ? t.abLd : t.lda;
    const uint32_t bLd = IS_TRANS ? t.abLd : t.ldb;
    const uint32_t unitSlotFloats = t.slotsPerUnit;
    __gm__ float* ringUnitPtr =
        reinterpret_cast<__gm__ float*>(wsAddr) + static_cast<uint64_t>(unit) * unitSlotFloats;

    const bool allowC1Ew = IS_TRANS && IS_UPPER;
    if (t.k > 64U) {
        RunRawCubeLoopWideK(
            aSrcPtr, aLd, bSrcPtr, bLd, ringUnitPtr, chunks, numChunks, t.k, unitSlotFloats, alreadyZeroed, allowC1Ew);
    } else {
        RunRawCubeLoop(
            aSrcPtr, aLd, bSrcPtr, bLd, ringUnitPtr, chunks, numChunks, t.k, unitSlotFloats, alreadyZeroed, allowC1Ew);
    }
}

__aicore__ inline uint32_t PrefetchMixRectC(
    const GlobalTensor<float>& cGm,
    const LocalTensor<float>& cInBuf0, const LocalTensor<float>& cInBuf1,
    uint32_t colBase, uint32_t cStart, uint32_t cEnd,
    uint32_t rowGmStart, uint32_t rowLen, uint32_t ldc, uint32_t s0, uint32_t maxPrefetch)
{
    if (cStart >= cEnd || rowLen == 0U || maxPrefetch == 0U) {
        return 0U;
    }
    const DataCopyPadExtParams<float> padNoZero{false, 0U, 0U, 0.0F};
    const uint32_t rowBytes = rowLen * static_cast<uint32_t>(sizeof(float));
    const uint32_t cGmStride = (ldc - rowLen) * static_cast<uint32_t>(sizeof(float));
    const uint32_t totalCols = cEnd - cStart;
    const uint32_t numBatches = (totalCols + SSYRKX_BATCH_COLS - 1U) / SSYRKX_BATCH_COLS;
    const uint32_t nPref = (numBatches < maxPrefetch) ? numBatches : maxPrefetch;
    for (uint32_t b = 0U; b < nPref; ++b) {
        const uint32_t s = (s0 + b) & 1U;
        const uint32_t colOff = b * SSYRKX_BATCH_COLS;
        const uint32_t bc = (colOff + SSYRKX_BATCH_COLS > totalCols) ? (totalCols - colOff) : SSYRKX_BATCH_COLS;
        const uint64_t cOff = static_cast<uint64_t>(colBase + cStart + colOff) * ldc + rowGmStart;
        const DataCopyExtParams cIn{static_cast<uint16_t>(bc), rowBytes, cGmStride, 0U, 0U};
        const TEventID cev = (s == 0U) ? EVENT_ID2 : EVENT_ID3;
        const LocalTensor<float>& cBuf = (s == 0U) ? cInBuf0 : cInBuf1;
        WaitFlag<HardEvent::V_MTE2>(cev);
        DataCopyPad(cBuf, cGm[cOff], cIn, padNoZero);
        SetFlag<HardEvent::MTE2_V>(cev);
    }
    return nPref;
}

__aicore__ inline bool PrefetchMixCornerC(
    const GlobalTensor<float>& cGm,
    const LocalTensor<float>& cInBuf0, const LocalTensor<float>& cInBuf1,
    uint32_t colBase, uint32_t cStart, uint32_t cEnd,
    uint32_t cornerRow0, uint32_t cornerLen, uint32_t ldc, uint32_t s0)
{
    if (cStart >= cEnd || cornerLen == 0U) {
        return false;
    }
    const DataCopyPadExtParams<float> padNoZero{false, 0U, 0U, 0.0F};
    const uint32_t colLen = cEnd - cStart;
    const uint32_t rowBytes = cornerLen * static_cast<uint32_t>(sizeof(float));
    const uint32_t rowPad = MixAlignUp(cornerLen, SSYRKX_RAW_FLOATS_PER_BLOCK);
    const uint32_t cGmStride = (ldc - cornerLen) * static_cast<uint32_t>(sizeof(float));
    const uint64_t cBlockOff = static_cast<uint64_t>(colBase + cStart) * ldc + cornerRow0;
    const uint16_t ubGapBlocks = static_cast<uint16_t>((64U - rowPad) / 8U);
    const DataCopyExtParams cIn{static_cast<uint16_t>(colLen), rowBytes, cGmStride, ubGapBlocks, 0U};
    const TEventID cev = (s0 == 0U) ? EVENT_ID2 : EVENT_ID3;
    const LocalTensor<float>& cBuf = (s0 == 0U) ? cInBuf0 : cInBuf1;
    WaitFlag<HardEvent::V_MTE2>(cev);
    DataCopyPad(cBuf, cGm[cBlockOff], cIn, padNoZero);
    SetFlag<HardEvent::MTE2_V>(cev);
    return true;
}

struct MixAivPingPong {
    GlobalTensor<float> ringGm;
    GlobalTensor<float> cGm;
    LocalTensor<float> tempBuf0;
    LocalTensor<float> tempBuf1;
    LocalTensor<float> cInBuf0;
    LocalTensor<float> cInBuf1;
};

__aicore__ __attribute__((always_inline)) inline void IssueMixRectFastMte2(
    const MixAivPingPong& pp, uint64_t ringOff, uint64_t cOff, uint32_t bc, uint32_t rowStride,
    uint32_t rowBytes, uint32_t ringSrcStride, uint32_t cGmStride, bool denseRingCopy,
    bool loadC, uint32_t slot)
{
    const DataCopyPadExtParams<float> padNoZero{false, 0U, 0U, 0.0F};
    const TEventID ev = (slot == 0U) ? EVENT_ID0 : EVENT_ID1;
    const TEventID cev = (slot == 0U) ? EVENT_ID2 : EVENT_ID3;
    const LocalTensor<float>& tBuf = (slot == 0U) ? pp.tempBuf0 : pp.tempBuf1;
    const LocalTensor<float>& cBuf = (slot == 0U) ? pp.cInBuf0 : pp.cInBuf1;
    WaitFlag<HardEvent::MTE3_MTE2>(ev);
    if (denseRingCopy) {
        DataCopy(tBuf, pp.ringGm[ringOff], bc * rowStride);
    } else {
        const DataCopyExtParams ringIn{static_cast<uint16_t>(bc), rowBytes, ringSrcStride, 0U, 0U};
        DataCopyPad(tBuf, pp.ringGm[ringOff], ringIn, padNoZero);
    }
    if (loadC) {
        const DataCopyExtParams cIn{static_cast<uint16_t>(bc), rowBytes, cGmStride, 0U, 0U};
        WaitFlag<HardEvent::V_MTE2>(cev);
        DataCopyPad(cBuf, pp.cGm[cOff], cIn, padNoZero);
        SetFlag<HardEvent::MTE2_V>(cev);
    }
    SetFlag<HardEvent::MTE2_V>(ev);
}

// Fast-path AIV interior update (alpha==1, beta==1): ZERO branches, continuous ping-pong + C prefetch!
__aicore__ inline void UpdateMixRectFast(
    const MixAivPingPong& pp, uint64_t slotBase, uint32_t rowStride, uint32_t colBase,
    uint32_t cStart, uint32_t cEnd, uint32_t rowGmStart, uint32_t rowSlotOff, uint32_t rowLen,
    uint32_t ldc, uint32_t& slotToggle, uint32_t prefetchedBatches = 0U)
{
    if (cStart >= cEnd || rowLen == 0U) {
        return;
    }
    const uint32_t rowBytes = rowLen * static_cast<uint32_t>(sizeof(float));
    const uint32_t rowPad = MixAlignUp(rowLen, SSYRKX_RAW_FLOATS_PER_BLOCK);
    const bool denseRingCopy = (rowLen == rowStride) && (rowSlotOff == 0U);
    const uint32_t ringSrcStride = (rowStride - rowLen) * static_cast<uint32_t>(sizeof(float));
    const uint32_t cGmStride = (ldc - rowLen) * static_cast<uint32_t>(sizeof(float));
    const uint32_t totalCols = cEnd - cStart;
    const uint32_t numBatches = (totalCols + SSYRKX_BATCH_COLS - 1U) / SSYRKX_BATCH_COLS;
    const uint32_t s0 = slotToggle;

    const uint32_t bc0 = (totalCols > SSYRKX_BATCH_COLS) ? SSYRKX_BATCH_COLS : totalCols;
    IssueMixRectFastMte2(
        pp, slotBase + static_cast<uint64_t>(cStart) * rowStride + rowSlotOff,
        static_cast<uint64_t>(colBase + cStart) * ldc + rowGmStart, bc0, rowStride, rowBytes,
        ringSrcStride, cGmStride, denseRingCopy, prefetchedBatches == 0U, s0);

    for (uint32_t b = 0U; b < numBatches; ++b) {
        const uint32_t s = (s0 + b) & 1U;
        const uint32_t colOff = b * SSYRKX_BATCH_COLS;
        const uint32_t bc = (colOff + SSYRKX_BATCH_COLS > totalCols) ? (totalCols - colOff) : SSYRKX_BATCH_COLS;
        if (b + 1U < numBatches) {
            const uint32_t nextOff = (b + 1U) * SSYRKX_BATCH_COLS;
            const uint32_t nbc =
                (nextOff + SSYRKX_BATCH_COLS > totalCols) ? (totalCols - nextOff) : SSYRKX_BATCH_COLS;
            IssueMixRectFastMte2(
                pp, slotBase + static_cast<uint64_t>(cStart + nextOff) * rowStride + rowSlotOff,
                static_cast<uint64_t>(colBase + cStart + nextOff) * ldc + rowGmStart, nbc, rowStride,
                rowBytes, ringSrcStride, cGmStride, denseRingCopy, (b + 1U) >= prefetchedBatches, s ^ 1U);
        }
        const uint64_t cOff = static_cast<uint64_t>(colBase + cStart + colOff) * ldc + rowGmStart;
        const DataCopyExtParams cOut{static_cast<uint16_t>(bc), rowBytes, 0U, cGmStride, 0U};
        const LocalTensor<float>& tBuf = (s == 0U) ? pp.tempBuf0 : pp.tempBuf1;
        const LocalTensor<float>& cBuf = (s == 0U) ? pp.cInBuf0 : pp.cInBuf1;
        const TEventID ev = (s == 0U) ? EVENT_ID0 : EVENT_ID1;
        const TEventID cev = (s == 0U) ? EVENT_ID2 : EVENT_ID3;
        WaitFlag<HardEvent::MTE2_V>(ev);
        WaitFlag<HardEvent::MTE2_V>(cev);
        Add(tBuf, cBuf, tBuf, bc * rowPad);
        SetFlag<HardEvent::V_MTE2>(cev);
        SetFlag<HardEvent::V_MTE3>(ev);
        WaitFlag<HardEvent::V_MTE3>(ev);
        DataCopyPad(pp.cGm[cOff], tBuf, cOut);
        SetFlag<HardEvent::MTE3_MTE2>(ev);
    }
    slotToggle = (s0 + numBatches) & 1U;
}

template <bool IS_UPPER>
__aicore__ __attribute__((always_inline)) inline void FillMixCornerMask(
    const LocalTensor<uint8_t>& cornerMask, uint32_t colBase, uint32_t cStart, uint32_t colLen,
    uint32_t cornerRow0, uint32_t cornerLen)
{
    auto maskU64 = cornerMask.ReinterpretCast<uint64_t>();
    if constexpr (IS_UPPER) {
        const uint32_t cornerRowEnd = cornerRow0 + cornerLen;
        for (uint32_t g = 0U; g < colLen; ++g) {
            const uint32_t col = colBase + cStart + g;
            uint64_t m = 0ULL;
            if (col >= cornerRow0) {
                const uint32_t rHi = ((col + 1U) < cornerRowEnd) ? (col + 1U) : cornerRowEnd;
                const uint32_t validLen = rHi - cornerRow0;
                m = (validLen >= 64U) ? ~0ULL : ((1ULL << validLen) - 1ULL);
            }
            maskU64.SetValue(g, m);
        }
    } else {
        for (uint32_t g = 0U; g < colLen; ++g) {
            const uint32_t rOff = cStart + g;
            maskU64.SetValue(g, (rOff >= 64U) ? 0ULL : ((~0ULL) << rOff));
        }
    }
}

template <bool IS_UPPER>
__aicore__ inline void UpdateMixCornerFast(
    const MixAivPingPong& pp, const LocalTensor<uint8_t>& cornerMask,
    uint64_t slotBase, uint32_t rowStride, uint32_t colBase, uint32_t cStart, uint32_t cEnd,
    uint32_t cornerRow0, uint32_t cornerSlotOff, uint32_t cornerLen, uint32_t ldc, uint32_t& slotToggle,
    bool cPrefetched = false)
{
    if (cStart >= cEnd || cornerLen == 0U) {
        return;
    }
    const DataCopyPadExtParams<float> padNoZero{false, 0U, 0U, 0.0F};
    const uint32_t colLen = cEnd - cStart;
    const uint32_t rowBytes = cornerLen * static_cast<uint32_t>(sizeof(float));
    const uint32_t rowPad = MixAlignUp(cornerLen, SSYRKX_RAW_FLOATS_PER_BLOCK);
    const uint16_t ubGapBlocks = static_cast<uint16_t>((64U - rowPad) / 8U);
    const uint64_t ringOff = slotBase + static_cast<uint64_t>(cStart) * rowStride + cornerSlotOff;
    const uint64_t cBlockOff = static_cast<uint64_t>(colBase + cStart) * ldc + cornerRow0;
    const DataCopyExtParams ringIn{
        static_cast<uint16_t>(colLen), rowBytes, (rowStride - cornerLen) * static_cast<uint32_t>(sizeof(float)),
        ubGapBlocks, 0U};
    const DataCopyExtParams cIn{
        static_cast<uint16_t>(colLen), rowBytes, (ldc - cornerLen) * static_cast<uint32_t>(sizeof(float)),
        ubGapBlocks, 0U};
    const uint32_t s = slotToggle;
    const TEventID ev = (s == 0U) ? EVENT_ID0 : EVENT_ID1;
    const TEventID cev = (s == 0U) ? EVENT_ID2 : EVENT_ID3;
    const LocalTensor<float>& tBuf = (s == 0U) ? pp.tempBuf0 : pp.tempBuf1;
    const LocalTensor<float>& cBuf = (s == 0U) ? pp.cInBuf0 : pp.cInBuf1;
    slotToggle = s ^ 1U;

    WaitFlag<HardEvent::MTE3_MTE2>(ev);
    DataCopyPad(tBuf, pp.ringGm[ringOff], ringIn, padNoZero);
    if (!cPrefetched) {
        WaitFlag<HardEvent::V_MTE2>(cev);
        DataCopyPad(cBuf, pp.cGm[cBlockOff], cIn, padNoZero);
        SetFlag<HardEvent::MTE2_V>(cev);
    }
    SetFlag<HardEvent::MTE2_V>(ev);

    FillMixCornerMask<IS_UPPER>(cornerMask, colBase, cStart, colLen, cornerRow0, cornerLen);
    SetFlag<HardEvent::S_V>(ev);
    WaitFlag<HardEvent::S_V>(ev);
    WaitFlag<HardEvent::MTE2_V>(ev);
    WaitFlag<HardEvent::MTE2_V>(cev);

    Add(tBuf, cBuf, tBuf, colLen * 64U);
    PipeBarrier<PIPE_V>();
    Select(tBuf, cornerMask, tBuf, cBuf, SELMODE::VSEL_TENSOR_TENSOR_MODE, colLen * 64U);
    SetFlag<HardEvent::V_MTE2>(cev);
    SetFlag<HardEvent::V_MTE3>(ev);
    WaitFlag<HardEvent::V_MTE3>(ev);
    const DataCopyExtParams cOut{
        static_cast<uint16_t>(colLen), rowBytes, ubGapBlocks,
        (ldc - cornerLen) * static_cast<uint32_t>(sizeof(float)), 0U};
    DataCopyPad(pp.cGm[cBlockOff], tBuf, cOut);
    SetFlag<HardEvent::MTE3_MTE2>(ev);
}

__aicore__ __attribute__((always_inline)) inline void LoadPhase0SourceRows(
    const LocalTensor<float>& workA, const GlobalTensor<float>& srcGm,
    uint32_t row0, uint32_t validRows, uint32_t k, uint32_t ld, bool compact)
{
    const DataCopyPadExtParams<float> padNoZero{false, 0U, 0U, 0.0F};
    if (compact) {
        const uint64_t srcOff = static_cast<uint64_t>(row0) * ld;
        const uint32_t rawElems = validRows * k;
        if ((srcOff & 7U) == 0U && (rawElems & 7U) == 0U) {
            DataCopy(workA, srcGm[srcOff], rawElems);
        } else {
            const DataCopyExtParams inParams{1U, rawElems * static_cast<uint32_t>(sizeof(float)), 0U, 0U, 0U};
            DataCopyPad(workA, srcGm[srcOff], inParams, padNoZero);
        }
    } else {
        const uint32_t kPad8 = MixAlignUp(k, 8U);
        const uint8_t kRightPad = static_cast<uint8_t>(kPad8 - k);
        const DataCopyPadExtParams<float> kPadParams{kRightPad != 0U, 0U, kRightPad, 0.0F};
        const DataCopyExtParams inParams{
            static_cast<uint16_t>(validRows), k * static_cast<uint32_t>(sizeof(float)),
            (ld - k) * static_cast<uint32_t>(sizeof(float)), 0U, 0U};
        DataCopyPad(workA, srcGm[static_cast<uint64_t>(row0) * ld], inParams, kPadParams);
    }
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
}

__aicore__ __attribute__((always_inline)) inline void BuildPhase0GatherIdx(
    const LocalTensor<int32_t>& idxI32, uint32_t lenPad, uint32_t strideFloats)
{
    CreateVecIndex(idxI32, 0, lenPad);
    PipeBarrier<PIPE_V>();
    Muls(idxI32, idxI32, static_cast<int32_t>(strideFloats * static_cast<uint32_t>(sizeof(float))), lenPad);
    PipeBarrier<PIPE_V>();
}

__aicore__ __attribute__((always_inline)) inline void GatherAndStorePhase0Rows(
    const GlobalTensor<float>& dstGm, const LocalTensor<float>& workA, const LocalTensor<float>& workB,
    const LocalTensor<uint32_t>& idxU32, uint32_t dstCol, uint32_t validRows, uint32_t outPad,
    uint32_t k, uint32_t abLd, bool allowPaddedDataCopy)
{
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    for (uint32_t p = 0U; p < k; ++p) {
        Gather(workB[p * outPad], workA, idxU32, p * static_cast<uint32_t>(sizeof(float)), validRows);
    }
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);

    const bool fastCopy = allowPaddedDataCopy ? ((dstCol & 7U) == 0U) : ((dstCol & 7U) == 0U && (validRows & 7U) == 0U);
    if (fastCopy) {
        const uint32_t copyFloats = allowPaddedDataCopy ? outPad : validRows;
        const DataCopyParams outCopy{
            static_cast<uint16_t>(k), static_cast<uint16_t>(copyFloats / 8U),
            0U, static_cast<uint16_t>((abLd - copyFloats) / 8U)};
        DataCopy(dstGm[dstCol], workB, outCopy);
    } else {
        const DataCopyExtParams outParams{
            static_cast<uint16_t>(k), validRows * static_cast<uint32_t>(sizeof(float)), 0U,
            (abLd - validRows) * static_cast<uint32_t>(sizeof(float)), 0U};
        DataCopyPad(dstGm[dstCol], workB, outParams);
    }
}

__aicore__ __attribute__((always_inline)) inline void InitMixAivPingPong(
    MixAivPingPong& pp, GM_ADDR cAddr, GM_ADDR wsAddr, const LocalTensor<float>& storage)
{
    pp.cGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(cAddr));
    pp.ringGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(wsAddr));
    pp.tempBuf0 = storage[0U];
    pp.tempBuf1 = storage[SSYRKX_BATCH_FLOATS];
    pp.cInBuf0 = storage[2U * SSYRKX_BATCH_FLOATS];
    pp.cInBuf1 = storage[3U * SSYRKX_BATCH_FLOATS];
}

__aicore__ __attribute__((always_inline)) inline void RunPhase0SingleRound(
    const GlobalTensor<float>& aGm, const GlobalTensor<float>& bGm,
    const GlobalTensor<float>& aTGm, const GlobalTensor<float>& bTGm,
    const LocalTensor<float>& workA, const LocalTensor<float>& workB,
    const LocalTensor<int32_t>& idxAI32, uint32_t aivIdx, uint32_t numRowBlocks,
    uint32_t aStride, uint32_t bStride, const SsyrkxMixTilingData& t, uint32_t aShift)
{
    const bool isB = (aivIdx >= numRowBlocks);
    const uint32_t row0 = (isB ? (aivIdx - numRowBlocks) : aivIdx) * t.rowTile;
    const uint32_t validRows = (row0 + t.rowTile > t.n) ? (t.n - row0) : t.rowTile;
    const uint32_t outPad = MixAlignUp(validRows, SSYRKX_RAW_FLOATS_PER_BLOCK);
    LoadPhase0SourceRows(
        workA, isB ? bGm : aGm, row0, validRows, t.k, isB ? t.ldb : t.lda,
        isB ? (t.ldb == t.k) : (t.lda == t.k));
    BuildPhase0GatherIdx(idxAI32, outPad, isB ? bStride : aStride);
    GatherAndStorePhase0Rows(
        isB ? bTGm : aTGm, workA, workB, idxAI32.ReinterpretCast<uint32_t>(),
        row0 + (isB ? 0U : aShift), validRows, outPad, t.k, t.abLd, true);
}

__aicore__ __attribute__((always_inline)) inline void RunPhase0MultiRound(
    const GlobalTensor<float>& aGm, const GlobalTensor<float>& bGm,
    const GlobalTensor<float>& aTGm, const GlobalTensor<float>& bTGm,
    const LocalTensor<float>& workA, const LocalTensor<float>& workB,
    const LocalTensor<int32_t>& idxAI32, const LocalTensor<int32_t>& idxBI32,
    uint32_t aivIdx, uint32_t aivNum, uint32_t numRowBlocks, uint32_t totalTasks,
    uint32_t aStride, uint32_t bStride, const SsyrkxMixTilingData& t, uint32_t aShift)
{
    const uint32_t rowTilePad = MixAlignUp(t.rowTile, SSYRKX_RAW_FLOATS_PER_BLOCK);
    bool idxReady = false;
    for (uint32_t task = aivIdx; task < totalTasks; task += aivNum) {
        const bool isB = (task >= numRowBlocks);
        const uint32_t row0 = (isB ? (task - numRowBlocks) : task) * t.rowTile;
        const uint32_t validRows = (row0 + t.rowTile > t.n) ? (t.n - row0) : t.rowTile;
        const uint32_t outPad = MixAlignUp(validRows, SSYRKX_RAW_FLOATS_PER_BLOCK);
        LoadPhase0SourceRows(
            workA, isB ? bGm : aGm, row0, validRows, t.k, isB ? t.ldb : t.lda,
            isB ? (t.ldb == t.k) : (t.lda == t.k));
        if (!idxReady) {
            BuildPhase0GatherIdx(idxAI32, rowTilePad, aStride);
            if (bStride != aStride) {
                BuildPhase0GatherIdx(idxBI32, rowTilePad, bStride);
            }
            idxReady = true;
        }
        auto idxAU32 = idxAI32.ReinterpretCast<uint32_t>();
        auto idxBU32 = (bStride == aStride) ? idxAU32 : idxBI32.ReinterpretCast<uint32_t>();
        GatherAndStorePhase0Rows(
            isB ? bTGm : aTGm, workA, workB, isB ? idxBU32 : idxAU32,
            row0 + (isB ? 0U : aShift), validRows, outPad, t.k, t.abLd, false);
        if (task + aivNum < totalTasks) {
            SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
            SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        }
    }
}

__aicore__ inline void RunPhase0Transpose(
    const GlobalTensor<float>& aGm, const GlobalTensor<float>& bGm,
    const GlobalTensor<float>& aTGm, const GlobalTensor<float>& bTGm,
    const LocalTensor<float>& storage, uint32_t aivIdx, uint32_t aivNum,
    const SsyrkxMixTilingData& t, uint32_t aShift)
{
    const uint32_t numRowBlocks = (t.n + t.rowTile - 1U) / t.rowTile;
    const uint32_t totalTasks = 2U * numRowBlocks;
    if (aivIdx < totalTasks) {
        LocalTensor<float> workA = storage[0U];
        LocalTensor<float> workB = storage[16384U];
        LocalTensor<int32_t> idxAI32 = storage[32768U].ReinterpretCast<int32_t>();
        LocalTensor<int32_t> idxBI32 = storage[33280U].ReinterpretCast<int32_t>();
        const uint32_t kPad8 = MixAlignUp(t.k, SSYRKX_RAW_FLOATS_PER_BLOCK);
        const uint32_t aStride = (t.lda == t.k) ? t.k : kPad8;
        const uint32_t bStride = (t.ldb == t.k) ? t.k : kPad8;
        if (totalTasks <= aivNum) {
            RunPhase0SingleRound(
                aGm, bGm, aTGm, bTGm, workA, workB, idxAI32, aivIdx, numRowBlocks, aStride, bStride, t, aShift);
        } else {
            RunPhase0MultiRound(
                aGm, bGm, aTGm, bTGm, workA, workB, idxAI32, idxBI32,
                aivIdx, aivNum, numRowBlocks, totalTasks, aStride, bStride, t, aShift);
        }
    }
    CrossCoreSetFlag<2, PIPE_MTE3>(7U);
}

template <bool IS_UPPER>
__aicore__ __attribute__((always_inline)) inline void PrefetchMixEarlyPart1(
    const MixAivPingPong& pp, const MixChunk& ch, uint32_t cStart, uint32_t cEnd,
    uint32_t ewRows, uint32_t maxPref, uint32_t ldc, uint32_t slotToggle,
    uint32_t& prefRect1, bool& prefCorner1)
{
    if (maxPref == 0U || cStart >= cEnd) {
        return;
    }
    if (!ch.hasCorner || IS_UPPER) {
        prefRect1 = PrefetchMixRectC(
            pp.cGm, pp.cInBuf0, pp.cInBuf1, ch.c0, cStart, cEnd, ch.r0, ewRows, ldc, slotToggle, maxPref);
        return;
    }
    prefCorner1 = PrefetchMixCornerC(
        pp.cGm, pp.cInBuf0, pp.cInBuf1, ch.c0, cStart, cEnd, ch.c0, ch.cw, ldc, slotToggle);
    if (maxPref > 1U) {
        prefRect1 = PrefetchMixRectC(
            pp.cGm, pp.cInBuf0, pp.cInBuf1, ch.c0, cStart, cEnd,
            ch.c0 + ch.cw, ewRows - ch.cw, ldc, slotToggle ^ 1U, 1U);
    }
}

template <bool IS_UPPER>
__aicore__ __attribute__((always_inline)) inline void ProcessMixChunkEarlyWake(
    const MixAivPingPong& pp, const LocalTensor<uint8_t>& cMask, const MixChunk& ch,
    uint32_t ci, uint64_t slotBase, uint32_t cStart, uint32_t cEnd, uint32_t maxPref,
    uint32_t ldc, uint32_t& slotToggle)
{
    const uint32_t ewRows = SSYRKX_EARLY_N - ch.rPad;
    const uint32_t rEnd = ch.r0 + ch.rw;
    uint32_t prefRect1 = 0U;
    bool prefCorner1 = false;
    PrefetchMixEarlyPart1<IS_UPPER>(pp, ch, cStart, cEnd, ewRows, maxPref, ldc, slotToggle, prefRect1, prefCorner1);
    CrossCoreWaitFlag<2>(4U);
    if (cStart < cEnd) {
        if (!ch.hasCorner || IS_UPPER) {
            UpdateMixRectFast(
                pp, slotBase, ch.rowStride, ch.c0, cStart, cEnd, ch.r0, 0U, ewRows, ldc, slotToggle, prefRect1);
        } else {
            UpdateMixCornerFast<false>(
                pp, cMask, slotBase, ch.rowStride, ch.c0, cStart, cEnd, ch.c0, 0U, ch.cw, ldc, slotToggle, prefCorner1);
            UpdateMixRectFast(
                pp, slotBase, ch.rowStride, ch.c0, cStart, cEnd,
                ch.c0 + ch.cw, ch.cw, ewRows - ch.cw, ldc, slotToggle, prefRect1);
        }
    }
    const uint32_t r2Start = (!ch.hasCorner || IS_UPPER) ? (ch.r0 + ewRows) : (ch.c0 + ewRows);
    const uint32_t r2Len = (ch.hasCorner && IS_UPPER) ? (ch.c0 - r2Start) : (ch.rw - ewRows);
    uint32_t prefRect2 = 0U;
    if (maxPref > 0U && cStart < cEnd) {
        prefRect2 = PrefetchMixRectC(
            pp.cGm, pp.cInBuf0, pp.cInBuf1, ch.c0, cStart, cEnd, r2Start, r2Len, ldc, slotToggle, maxPref);
    }
    CrossCoreWaitFlag<2>(ci);
    if (cStart < cEnd) {
        UpdateMixRectFast(
            pp, slotBase, ch.rowStride, ch.c0, cStart, cEnd, r2Start, ewRows, r2Len, ldc, slotToggle, prefRect2);
        if (ch.hasCorner && IS_UPPER) {
            UpdateMixCornerFast<true>(
                pp, cMask, slotBase, ch.rowStride, ch.c0, cStart, cEnd,
                ch.c0, ch.c0 - ch.r0, rEnd - ch.c0, ldc, slotToggle);
        }
    }
}

template <bool IS_UPPER>
__aicore__ __attribute__((always_inline)) inline void PrefetchMixChunkNormal(
    const MixAivPingPong& pp, const MixChunk& ch, uint32_t cStart, uint32_t cEnd,
    uint32_t maxPref, uint32_t ldc, uint32_t slotToggle, uint32_t& prefRect, bool& prefCorner)
{
    if (maxPref == 0U || cStart >= cEnd) {
        return;
    }
    const uint32_t rEnd = ch.r0 + ch.rw;
    if (!ch.hasCorner) {
        prefRect = PrefetchMixRectC(
            pp.cGm, pp.cInBuf0, pp.cInBuf1, ch.c0, cStart, cEnd, ch.r0, ch.rw, ldc, slotToggle, maxPref);
    } else if constexpr (IS_UPPER) {
        if (ch.r0 >= ch.c0) {
            prefCorner = PrefetchMixCornerC(
                pp.cGm, pp.cInBuf0, pp.cInBuf1, ch.c0, cStart, cEnd, ch.r0, ch.rw, ldc, slotToggle);
        } else {
            const uint32_t preLen = ch.c0 - ch.r0;
            prefRect = PrefetchMixRectC(
                pp.cGm, pp.cInBuf0, pp.cInBuf1, ch.c0, cStart, cEnd, ch.r0, preLen, ldc, slotToggle, maxPref);
        }
    } else {
        const uint32_t c1 = ch.c0 + ch.cw;
        prefCorner = PrefetchMixCornerC(
            pp.cGm, pp.cInBuf0, pp.cInBuf1, ch.c0, cStart, cEnd, ch.c0, ch.cw, ldc, slotToggle);
        if (maxPref > 1U && rEnd > c1) {
            prefRect = PrefetchMixRectC(
                pp.cGm, pp.cInBuf0, pp.cInBuf1, ch.c0, cStart, cEnd, c1, rEnd - c1, ldc, slotToggle ^ 1U, 1U);
        }
    }
}

template <bool IS_UPPER>
__aicore__ __attribute__((always_inline)) inline void ProcessMixChunkNormal(
    const MixAivPingPong& pp, const LocalTensor<uint8_t>& cMask, const MixChunk& ch,
    uint32_t ci, uint64_t slotBase, uint32_t cStart, uint32_t cEnd, uint32_t maxPref,
    uint32_t ldc, uint32_t& slotToggle)
{
    const uint32_t rEnd = ch.r0 + ch.rw;
    uint32_t prefRect = 0U;
    bool prefCorner = false;
    PrefetchMixChunkNormal<IS_UPPER>(pp, ch, cStart, cEnd, maxPref, ldc, slotToggle, prefRect, prefCorner);
    CrossCoreWaitFlag<2>(ci);
    if (cStart >= cEnd) {
        return;
    }
    if (!ch.hasCorner) {
        UpdateMixRectFast(pp, slotBase, ch.rowStride, ch.c0, cStart, cEnd, ch.r0, 0U, ch.rw, ldc, slotToggle, prefRect);
    } else if constexpr (IS_UPPER) {
        if (ch.r0 >= ch.c0) {
            UpdateMixCornerFast<true>(
                pp, cMask, slotBase, ch.rowStride, ch.c0, cStart, cEnd, ch.r0, 0U, ch.rw, ldc, slotToggle, prefCorner);
        } else {
            const uint32_t preLen = ch.c0 - ch.r0;
            UpdateMixRectFast(
                pp, slotBase, ch.rowStride, ch.c0, cStart, cEnd, ch.r0, 0U, preLen, ldc, slotToggle, prefRect);
            UpdateMixCornerFast<true>(
                pp, cMask, slotBase, ch.rowStride, ch.c0, cStart, cEnd, ch.c0, preLen, rEnd - ch.c0, ldc, slotToggle);
        }
    } else {
        const uint32_t c1 = ch.c0 + ch.cw;
        UpdateMixCornerFast<false>(
            pp, cMask, slotBase, ch.rowStride, ch.c0, cStart, cEnd, ch.c0, 0U, ch.cw, ldc, slotToggle, prefCorner);
        if (rEnd > c1) {
            UpdateMixRectFast(
                pp, slotBase, ch.rowStride, ch.c0, cStart, cEnd, c1, ch.cw, rEnd - c1, ldc, slotToggle, prefRect);
        }
    }
}

template <bool IS_UPPER, bool IS_TRANS>
__aicore__ __attribute__((always_inline)) inline void RunMixAivFastChunks(
    const MixAivPingPong& pp, const LocalTensor<uint8_t>& cornerMask0,
    const LocalTensor<uint8_t>& cornerMask1, const MixChunk chunks[SSYRKX_SLOTS_PER_UNIT],
    uint32_t numChunks, uint32_t unit, uint32_t sub, const SsyrkxMixTilingData& t)
{
    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
    SetFlag<HardEvent::V_MTE2>(EVENT_ID2);
    SetFlag<HardEvent::V_MTE2>(EVENT_ID3);
    uint32_t slotToggle = 0U;
    const uint64_t unitRingBase = static_cast<uint64_t>(unit) * t.slotsPerUnit;
    const bool c0WasSmall = (chunks[0].rw <= SSYRKX_EARLY_THRESH);

    for (uint32_t ci = 0U; ci < numChunks; ++ci) {
        const MixChunk& ch = chunks[ci];
        const uint32_t mid = (ch.cw + 1U) >> 1U;
        const uint32_t cStart = (sub == 0U) ? 0U : mid;
        const uint32_t cEnd = (sub == 0U) ? mid : ch.cw;
        const uint64_t slotBase = unitRingBase + ch.slotOff + ch.rPad;
        const LocalTensor<uint8_t>& cMask = (ch.bandId == 0U) ? cornerMask0 : cornerMask1;
        const uint32_t maxPref = (!IS_TRANS) ? 1U : ((!IS_UPPER && ci == 2U) ? 1U : 0U);
        const bool earlyWake =
            (ci == 0U && ch.rw > SSYRKX_EARLY_THRESH) ||
            (IS_TRANS && IS_UPPER && ci == 1U && c0WasSmall && ch.rw > SSYRKX_EARLY_THRESH);
        if (earlyWake) {
            ProcessMixChunkEarlyWake<IS_UPPER>(pp, cMask, ch, ci, slotBase, cStart, cEnd, maxPref, t.ldc, slotToggle);
        } else {
            ProcessMixChunkNormal<IS_UPPER>(pp, cMask, ch, ci, slotBase, cStart, cEnd, maxPref, t.ldc, slotToggle);
        }
    }
    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID3);
}

struct MixAivStorage {
    TPipe pipe;
    TBuf<TPosition::VECCALC> buf;

    __aicore__ __attribute__((always_inline)) inline LocalTensor<float> Init()
    {
        pipe.InitBuffer(buf, SSYRKX_RAW_STORAGE_BYTES);
        return buf.Get<float>();
    }
};

template <bool IS_UPPER, bool IS_TRANS>
__aicore__ inline void RunMixAivFastT(
    GM_ADDR aAddr, GM_ADDR bAddr, GM_ADDR cAddr, GM_ADDR wsAddr, const SsyrkxMixTilingData& t)
{
    const uint32_t aivIdx = static_cast<uint32_t>(GetBlockIdx());
    const uint32_t unit = aivIdx >> 1U;
    if (unit >= t.unitNum) {
        return;
    }
    MixAivStorage store;
    LocalTensor<float> storage = store.Init();

    if constexpr (IS_TRANS) {
        GlobalTensor<float> aGm;
        GlobalTensor<float> bGm;
        GlobalTensor<float> aTGm;
        GlobalTensor<float> bTGm;
        aGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(aAddr));
        bGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(bAddr));
        aTGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(wsAddr + t.aTOff));
        bTGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(wsAddr + t.bTOff));
        RunPhase0Transpose(
            aGm, bGm, aTGm, bTGm, storage, aivIdx, 2U * t.unitNum, t, MixLowerAShift<IS_UPPER, IS_TRANS>(t.n));
    }

    MixChunk chunks[SSYRKX_SLOTS_PER_UNIT];
    const uint32_t numChunks = MixBuildUnitChunksT<IS_UPPER, IS_TRANS>(t, unit, chunks);
    if (numChunks == 0U) {
        return;
    }
    MixAivPingPong pp{};
    InitMixAivPingPong(pp, cAddr, wsAddr, storage);
    RunMixAivFastChunks<IS_UPPER, IS_TRANS>(
        pp, storage[4U * SSYRKX_BATCH_FLOATS].ReinterpretCast<uint8_t>(),
        storage[4U * SSYRKX_BATCH_FLOATS + 64U].ReinterpretCast<uint8_t>(), chunks, numChunks, unit, aivIdx & 1U, t);
}

// ============================================================================
// General path (alpha != 1 || beta != 1) with A/B overflow guard + ext-exp fallback
// ============================================================================

__aicore__ inline void RecomputeSafeStripColumn(
    const GlobalTensor<float>& cGm, const LocalTensor<float>& aUb, const LocalTensor<float>& bUb,
    const LocalTensor<float>& cUb, const LocalTensor<float>& outUb, uint32_t col, uint32_t g,
    uint32_t sR0, uint32_t sRw, uint32_t rowPad, uint32_t colPad,
    MixExtF32 alphaE, MixExtF32 betaE, const SsyrkxMixTilingData& t)
{
    const uint32_t rLo = (t.uploMode == SSYRKX_UPLO_UPPER) ? sR0 : ((col > sR0) ? col : sR0);
    const uint32_t rHi = (t.uploMode == SSYRKX_UPLO_UPPER)
                             ? (((col + 1U) < (sR0 + sRw)) ? (col + 1U) : (sR0 + sRw))
                             : (sR0 + sRw);
    if (rLo >= rHi) {
        return;
    }
    const DataCopyPadExtParams<float> padNoZero{false, 0U, 0U, 0.0F};
    const uint32_t validLen = rHi - rLo;
    const uint32_t rOff = rLo - sR0;
    const uint64_t cOff = static_cast<uint64_t>(col) * t.ldc + rLo;
    const DataCopyExtParams cParams{1U, validLen * static_cast<uint32_t>(sizeof(float)), 0U, 0U, 0U};
    if (t.beta != 0.0F) {
        DataCopyPad(cUb, cGm[cOff], cParams, padNoZero);
        PipeBarrier<PIPE_ALL>();
    }
    for (uint32_t rr = 0U; rr < validLen; ++rr) {
        MixExtF32 dot{0.0F, 0, false};
        for (uint32_t p = 0U; p < t.k; ++p) {
            const float av = aUb.GetValue(p * rowPad + rOff + rr);
            const float bv = bUb.GetValue(p * colPad + g);
            dot = MixExtAdd(dot, MixExtMul(MixExtFrom(av), MixExtFrom(bv)));
        }
        MixExtF32 res = MixExtMul(alphaE, dot);
        if (t.beta != 0.0F) {
            res = MixExtAdd(res, MixExtMul(betaE, MixExtFrom(cUb.GetValue(rr))));
        }
        outUb.SetValue(rr, MixExtToFloat(res));
    }
    PipeBarrier<PIPE_ALL>();
    DataCopyPad(cGm[cOff], outUb, cParams);
    PipeBarrier<PIPE_ALL>();
}

__attribute__((noinline)) __aicore__ void RecomputeSubBlockSafe(
    const GlobalTensor<float>& aSrcGm, uint32_t aLd,
    const GlobalTensor<float>& bSrcGm, uint32_t bLd,
    const GlobalTensor<float>& cGm, const LocalTensor<float>& storage,
    uint32_t colBase, uint32_t cStart, uint32_t cEnd, uint32_t rowStart, uint32_t rowLen,
    const SsyrkxMixTilingData& t)
{
    if (cStart >= cEnd || rowLen == 0U) {
        return;
    }
    const DataCopyPadExtParams<float> padNoZero{false, 0U, 0U, 0.0F};
    const uint32_t colLen = cEnd - cStart;
    const uint32_t colPad = MixAlignUp(colLen, SSYRKX_RAW_FLOATS_PER_BLOCK);
    LocalTensor<float> aUb = storage[0U];
    LocalTensor<float> bUb = storage[32768U];
    LocalTensor<float> cUb = storage[36864U];
    LocalTensor<float> outUb = storage[37376U];

    const DataCopyExtParams bParams{
        static_cast<uint16_t>(t.k), colLen * static_cast<uint32_t>(sizeof(float)),
        (bLd - colLen) * static_cast<uint32_t>(sizeof(float)), 0U, 0U};
    DataCopyPad(bUb, bSrcGm[colBase + cStart], bParams, padNoZero);
    PipeBarrier<PIPE_ALL>();

    const MixExtF32 alphaE = MixExtFrom(t.alpha);
    const MixExtF32 betaE = MixExtFrom(t.beta);
    const uint32_t stripStep = (t.k <= 64U) ? 512U : 256U;
    for (uint32_t strip = 0U; strip < rowLen; strip += stripStep) {
        const uint32_t sR0 = rowStart + strip;
        const uint32_t sRw = (strip + stripStep > rowLen) ? (rowLen - strip) : stripStep;
        const uint32_t rowPad = MixAlignUp(sRw, SSYRKX_RAW_FLOATS_PER_BLOCK);
        const DataCopyExtParams aParams{
            static_cast<uint16_t>(t.k), sRw * static_cast<uint32_t>(sizeof(float)),
            (aLd - sRw) * static_cast<uint32_t>(sizeof(float)), 0U, 0U};
        DataCopyPad(aUb, aSrcGm[sR0], aParams, padNoZero);
        PipeBarrier<PIPE_ALL>();
        for (uint32_t g = 0U; g < colLen; ++g) {
            RecomputeSafeStripColumn(
                cGm, aUb, bUb, cUb, outUb, colBase + cStart + g, g, sR0, sRw, rowPad, colPad, alphaE, betaE, t);
        }
    }
}

__aicore__ inline bool CheckVecRangePad8(
    const LocalTensor<float>& src, uint32_t elemsPad8, float thresh,
    const LocalTensor<uint8_t>& maskHi, const LocalTensor<uint8_t>& maskLo)
{
    const uint32_t count256 = MixAlignUp(elemsPad8, 256U);
    if (count256 > elemsPad8) {
        Duplicate(src[elemsPad8], 0.0F, count256 - elemsPad8);
        PipeBarrier<PIPE_V>();
    }
    Compares(maskHi, src, thresh, CMPMODE::LE, count256);
    Compares(maskLo, src, -thresh, CMPMODE::GE, count256);
    PipeBarrier<PIPE_V>();

    auto hiU16 = maskHi.ReinterpretCast<uint16_t>();
    auto loU16 = maskLo.ReinterpretCast<uint16_t>();
    uint32_t cur = count256 >> 4U;
    And(hiU16, hiU16, loU16, cur);
    while (cur > 16U) {
        const uint32_t half = (cur >> 1U) & ~15U;
        const uint32_t rem = cur - 2U * half;
        PipeBarrier<PIPE_V>();
        And(hiU16, hiU16, hiU16[half], half);
        if (rem > 0U) {
            PipeBarrier<PIPE_V>();
            And(hiU16, hiU16, hiU16[2U * half], rem);
        }
        cur = half;
    }
    SetFlag<HardEvent::V_S>(EVENT_ID2);
    WaitFlag<HardEvent::V_S>(EVENT_ID2);
    auto u64 = maskHi.ReinterpretCast<uint64_t>();
    const uint64_t v = u64.GetValue(0U) & u64.GetValue(1U) & u64.GetValue(2U) & u64.GetValue(3U);
    return (v == ~0ULL);
}

__aicore__ inline bool ScanABColsLocalSafe(
    const GlobalTensor<float>& aSrcGm, uint32_t aLd, const GlobalTensor<float>& bSrcGm, uint32_t bLd,
    const LocalTensor<float>& workA, const LocalTensor<uint8_t>& maskHi, const LocalTensor<uint8_t>& maskLo,
    uint32_t aivIdx, uint32_t aivNum, const SsyrkxMixTilingData& t)
{
    const uint32_t totalColsAB = 2U * t.k;
    const uint32_t nPad8 = MixAlignUp(t.n, SSYRKX_RAW_FLOATS_PER_BLOCK);
    const uint8_t nRightPad = static_cast<uint8_t>(nPad8 - t.n);
    const DataCopyPadExtParams<float> padZeroN{nRightPad != 0U, 0U, nRightPad, 0.0F};
    const DataCopyExtParams colParams{1U, t.n * static_cast<uint32_t>(sizeof(float)), 0U, 0U, 0U};

    for (uint32_t task = aivIdx; task < totalColsAB; task += aivNum) {
        const bool isB = (task >= t.k);
        const uint32_t p = isB ? (task - t.k) : task;
        const uint64_t off = static_cast<uint64_t>(p) * (isB ? bLd : aLd);
        if (nRightPad == 0U && (off & 7U) == 0U) {
            DataCopy(workA, (isB ? bSrcGm : aSrcGm)[off], t.n);
        } else {
            DataCopyPad(workA, (isB ? bSrcGm : aSrcGm)[off], colParams, padZeroN);
        }
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        if (!CheckVecRangePad8(workA, nPad8, SSYRKX_SAFE_AB_THRESH, maskHi, maskLo)) {
            return false;
        }
        if (task + aivNum < totalColsAB) {
            SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        }
    }
    return true;
}

__aicore__ inline bool CheckABSafeGeneral(
    const GlobalTensor<float>& aSrcGm, uint32_t aLd,
    const GlobalTensor<float>& bSrcGm, uint32_t bLd,
    const GlobalTensor<uint32_t>& flagGm, const LocalTensor<float>& storage,
    uint32_t aivIdx, uint32_t aivNum, const SsyrkxMixTilingData& t)
{
    if (t.safeAccThresh < 0.0F || t.safeCThresh < 0.0F) {
        return false;
    }
    const uint32_t totalColsAB = 2U * t.k;
    const uint32_t numWriters = (totalColsAB < aivNum) ? totalColsAB : aivNum;
    LocalTensor<uint8_t> maskHi = storage[17408U].ReinterpretCast<uint8_t>();
    LocalTensor<uint32_t> flagUb = storage[17920U].ReinterpretCast<uint32_t>();
    LocalTensor<uint32_t> flagReadUb = storage[18432U].ReinterpretCast<uint32_t>();

    if (aivIdx < numWriters) {
        const bool localOk = ScanABColsLocalSafe(
            aSrcGm, aLd, bSrcGm, bLd, storage[0U], maskHi, maskHi[1024U], aivIdx, aivNum, t);
        flagUb.SetValue(0U, localOk ? 0U : 1U);
        SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
        DataCopy(flagGm[aivIdx * 8U], flagUb, 8U);
    }
    CrossCoreSetFlag<0, PIPE_MTE3>(8U);
    CrossCoreWaitFlag<0>(8U);
    DataCopy(flagReadUb, flagGm, numWriters * 8U);
    SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
    for (uint32_t i = 0U; i < numWriters; ++i) {
        if (flagReadUb.GetValue(i * 8U) != 0U) {
            return false;
        }
    }
    return true;
}

__aicore__ __attribute__((always_inline)) inline void IssueMixRectGeneralMte2(
    const MixAivPingPong& pp, uint64_t ringOff, uint64_t cOff, uint32_t bc, uint32_t rowStride,
    uint32_t rowBytes, uint32_t ringSrcStride, uint32_t cGmStride, bool denseRingCopy,
    bool betaZero, uint32_t slot)
{
    const DataCopyPadExtParams<float> padNoZero{false, 0U, 0U, 0.0F};
    const TEventID ev = (slot == 0U) ? EVENT_ID0 : EVENT_ID1;
    const LocalTensor<float>& tBuf = (slot == 0U) ? pp.tempBuf0 : pp.tempBuf1;
    const LocalTensor<float>& cBuf = (slot == 0U) ? pp.cInBuf0 : pp.cInBuf1;
    WaitFlag<HardEvent::MTE3_MTE2>(ev);
    if (denseRingCopy) {
        DataCopy(tBuf, pp.ringGm[ringOff], bc * rowStride);
    } else {
        const DataCopyExtParams ringIn{static_cast<uint16_t>(bc), rowBytes, ringSrcStride, 0U, 0U};
        DataCopyPad(tBuf, pp.ringGm[ringOff], ringIn, padNoZero);
    }
    if (!betaZero) {
        const DataCopyExtParams cIn{static_cast<uint16_t>(bc), rowBytes, cGmStride, 0U, 0U};
        DataCopyPad(cBuf, pp.cGm[cOff], cIn, padNoZero);
    }
    SetFlag<HardEvent::MTE2_V>(ev);
}

__aicore__ __attribute__((always_inline)) inline void BlendAndStoreMixRectGeneral(
    const MixAivPingPong& pp, uint64_t cOff, uint32_t bc, uint32_t rowPad,
    uint32_t rowBytes, uint32_t cGmStride, uint32_t slot, bool betaZero, const SsyrkxMixTilingData& t)
{
    const DataCopyExtParams cOut{static_cast<uint16_t>(bc), rowBytes, 0U, cGmStride, 0U};
    const LocalTensor<float>& tBuf = (slot == 0U) ? pp.tempBuf0 : pp.tempBuf1;
    const LocalTensor<float>& cBuf = (slot == 0U) ? pp.cInBuf0 : pp.cInBuf1;
    const TEventID ev = (slot == 0U) ? EVENT_ID0 : EVENT_ID1;
    WaitFlag<HardEvent::MTE2_V>(ev);
    LocalTensor<float> outBuf = tBuf;
    if (betaZero) {
        Muls(tBuf, tBuf, t.alpha, bc * rowPad);
    } else {
        Muls(cBuf, cBuf, t.beta, bc * rowPad);
        PipeBarrier<PIPE_V>();
        Axpy(cBuf, tBuf, t.alpha, bc * rowPad);
        outBuf = cBuf;
    }
    SetFlag<HardEvent::V_MTE3>(ev);
    WaitFlag<HardEvent::V_MTE3>(ev);
    DataCopyPad(pp.cGm[cOff], outBuf, cOut);
    SetFlag<HardEvent::MTE3_MTE2>(ev);
}

__aicore__ inline void UpdateMixRectGeneral(
    const MixAivPingPong& pp, uint64_t slotBase, uint32_t rowStride, uint32_t colBase,
    uint32_t cStart, uint32_t cEnd, uint32_t rowGmStart, uint32_t rowSlotOff, uint32_t rowLen,
    const SsyrkxMixTilingData& t, bool betaZero)
{
    if (cStart >= cEnd || rowLen == 0U) {
        return;
    }
    const uint32_t rowBytes = rowLen * static_cast<uint32_t>(sizeof(float));
    const uint32_t rowPad = MixAlignUp(rowLen, SSYRKX_RAW_FLOATS_PER_BLOCK);
    const bool denseRingCopy = (rowLen == rowStride) && (rowSlotOff == 0U);
    const uint32_t ringSrcStride = (rowStride - rowLen) * static_cast<uint32_t>(sizeof(float));
    const uint32_t cGmStride = (t.ldc - rowLen) * static_cast<uint32_t>(sizeof(float));
    const uint32_t totalCols = cEnd - cStart;
    const uint32_t numBatches = (totalCols + SSYRKX_BATCH_COLS - 1U) / SSYRKX_BATCH_COLS;
    const uint32_t bc0 = (totalCols > SSYRKX_BATCH_COLS) ? SSYRKX_BATCH_COLS : totalCols;

    IssueMixRectGeneralMte2(
        pp, slotBase + static_cast<uint64_t>(cStart) * rowStride + rowSlotOff,
        static_cast<uint64_t>(colBase + cStart) * t.ldc + rowGmStart, bc0, rowStride,
        rowBytes, ringSrcStride, cGmStride, denseRingCopy, betaZero, 0U);

    for (uint32_t b = 0U; b < numBatches; ++b) {
        const uint32_t colOff = b * SSYRKX_BATCH_COLS;
        const uint32_t bc = (colOff + SSYRKX_BATCH_COLS > totalCols) ? (totalCols - colOff) : SSYRKX_BATCH_COLS;
        if (b + 1U < numBatches) {
            const uint32_t nextOff = (b + 1U) * SSYRKX_BATCH_COLS;
            const uint32_t nbc =
                (nextOff + SSYRKX_BATCH_COLS > totalCols) ? (totalCols - nextOff) : SSYRKX_BATCH_COLS;
            IssueMixRectGeneralMte2(
                pp, slotBase + static_cast<uint64_t>(cStart + nextOff) * rowStride + rowSlotOff,
                static_cast<uint64_t>(colBase + cStart + nextOff) * t.ldc + rowGmStart, nbc, rowStride,
                rowBytes, ringSrcStride, cGmStride, denseRingCopy, betaZero, (b + 1U) & 1U);
        }
        const uint64_t cOff = static_cast<uint64_t>(colBase + cStart + colOff) * t.ldc + rowGmStart;
        BlendAndStoreMixRectGeneral(pp, cOff, bc, rowPad, rowBytes, cGmStride, b & 1U, betaZero, t);
    }
}

__aicore__ inline void StoreMixCornerGeneralUpper(
    const GlobalTensor<float>& cGm, const LocalTensor<float>& rawOut,
    uint32_t colBase, uint32_t cStart, uint32_t colLen, uint32_t cornerRow0, uint32_t cornerLen,
    uint32_t rowPad, uint32_t ldc)
{
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    const uint32_t cornerRowEnd = cornerRow0 + cornerLen;
    for (uint32_t g = 0U; g < colLen; ++g) {
        const uint32_t col = colBase + cStart + g;
        if (col < cornerRow0) {
            continue;
        }
        const uint32_t rHi = ((col + 1U) < cornerRowEnd) ? (col + 1U) : cornerRowEnd;
        const uint32_t validLen = rHi - cornerRow0;
        const uint64_t cOff = static_cast<uint64_t>(col) * ldc + cornerRow0;
        const DataCopyExtParams outParams{1U, validLen * static_cast<uint32_t>(sizeof(float)), 0U, 0U, 0U};
        DataCopyPad(cGm[cOff], rawOut[g * rowPad], outParams);
    }
    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
}

__aicore__ inline void StoreMixCornerGeneralLower(
    const GlobalTensor<float>& cGm, const LocalTensor<float>& rawOut, const LocalTensor<float>& tempBuf1,
    const LocalTensor<uint32_t>& shiftU32, uint32_t colBase, uint32_t cStart, uint32_t colLen,
    uint32_t cornerRow0, uint32_t cornerLen, uint32_t rowPad, uint32_t ldc)
{
    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
    PipeBarrier<PIPE_V>();
    for (uint32_t g = 0U; g < colLen; ++g) {
        const uint32_t col = colBase + cStart + g;
        const uint32_t rOff = col - cornerRow0;
        Gather(
            tempBuf1[g * rowPad], rawOut[g * rowPad], shiftU32,
            rOff * static_cast<uint32_t>(sizeof(float)), cornerLen - rOff);
    }
    SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
    for (uint32_t g = 0U; g < colLen; ++g) {
        const uint32_t col = colBase + cStart + g;
        const uint32_t validLen = cornerLen - (col - cornerRow0);
        const uint64_t cOff = static_cast<uint64_t>(col) * ldc + col;
        const DataCopyExtParams outParams{1U, validLen * static_cast<uint32_t>(sizeof(float)), 0U, 0U, 0U};
        DataCopyPad(cGm[cOff], tempBuf1[g * rowPad], outParams);
    }
    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
}

__aicore__ inline void UpdateMixCornerGeneral(
    const MixAivPingPong& pp, const LocalTensor<uint32_t>& shiftU32,
    uint64_t slotBase, uint32_t rowStride, uint32_t colBase, uint32_t cStart, uint32_t cEnd,
    uint32_t cornerRow0, uint32_t cornerSlotOff, uint32_t cornerLen,
    const SsyrkxMixTilingData& t, bool betaZero)
{
    if (cStart >= cEnd || cornerLen == 0U) {
        return;
    }
    const DataCopyPadExtParams<float> padNoZero{false, 0U, 0U, 0.0F};
    const uint32_t colLen = cEnd - cStart;
    const uint32_t rowBytes = cornerLen * static_cast<uint32_t>(sizeof(float));
    const uint32_t rowPad = MixAlignUp(cornerLen, SSYRKX_RAW_FLOATS_PER_BLOCK);
    const uint64_t ringOff = slotBase + static_cast<uint64_t>(cStart) * rowStride + cornerSlotOff;
    const uint64_t cBlockOff = static_cast<uint64_t>(colBase + cStart) * t.ldc + cornerRow0;
    const DataCopyExtParams ringIn{
        static_cast<uint16_t>(colLen), rowBytes,
        (rowStride - cornerLen) * static_cast<uint32_t>(sizeof(float)), 0U, 0U};
    const DataCopyExtParams cIn{
        static_cast<uint16_t>(colLen), rowBytes,
        (t.ldc - cornerLen) * static_cast<uint32_t>(sizeof(float)), 0U, 0U};

    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    DataCopyPad(pp.tempBuf0, pp.ringGm[ringOff], ringIn, padNoZero);
    if (!betaZero) {
        DataCopyPad(pp.cInBuf0, pp.cGm[cBlockOff], cIn, padNoZero);
    }
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

    const uint32_t totalElems = colLen * rowPad;
    LocalTensor<float> rawOut = pp.tempBuf0;
    if (betaZero) {
        Muls(pp.tempBuf0, pp.tempBuf0, t.alpha, totalElems);
    } else {
        Muls(pp.cInBuf0, pp.cInBuf0, t.beta, totalElems);
        PipeBarrier<PIPE_V>();
        Axpy(pp.cInBuf0, pp.tempBuf0, t.alpha, totalElems);
        rawOut = pp.cInBuf0;
    }
    if (t.uploMode == SSYRKX_UPLO_UPPER) {
        StoreMixCornerGeneralUpper(pp.cGm, rawOut, colBase, cStart, colLen, cornerRow0, cornerLen, rowPad, t.ldc);
    } else {
        StoreMixCornerGeneralLower(
            pp.cGm, rawOut, pp.tempBuf1, shiftU32, colBase, cStart, colLen, cornerRow0, cornerLen, rowPad, t.ldc);
    }
}

__aicore__ inline void ProcessGeneralChunk(
    const MixAivPingPong& pp, const GlobalTensor<float>& aSrcGm, uint32_t aSrcLd,
    const GlobalTensor<float>& bSrcGm, uint32_t bSrcLd, const LocalTensor<float>& storage,
    const LocalTensor<uint32_t>& shiftU32, const MixChunk& ch, uint64_t slotBase,
    uint32_t cStart, uint32_t cEnd, bool unitSafe, bool betaZero, const SsyrkxMixTilingData& t)
{
    if (cStart >= cEnd) {
        return;
    }
    if (!unitSafe) {
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
        RecomputeSubBlockSafe(aSrcGm, aSrcLd, bSrcGm, bSrcLd, pp.cGm, storage, ch.c0, cStart, cEnd, ch.r0, ch.rw, t);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
        return;
    }
    const uint32_t rEnd = ch.r0 + ch.rw;
    if (!ch.hasCorner) {
        UpdateMixRectGeneral(pp, slotBase, ch.rowStride, ch.c0, cStart, cEnd, ch.r0, 0U, ch.rw, t, betaZero);
    } else if (t.uploMode == SSYRKX_UPLO_UPPER) {
        if (ch.r0 >= ch.c0) {
            UpdateMixCornerGeneral(
                pp, shiftU32, slotBase, ch.rowStride, ch.c0, cStart, cEnd, ch.r0, 0U, ch.rw, t, betaZero);
        } else {
            const uint32_t preLen = ch.c0 - ch.r0;
            UpdateMixRectGeneral(pp, slotBase, ch.rowStride, ch.c0, cStart, cEnd, ch.r0, 0U, preLen, t, betaZero);
            UpdateMixCornerGeneral(
                pp, shiftU32, slotBase, ch.rowStride, ch.c0, cStart, cEnd, ch.c0, preLen, rEnd - ch.c0, t, betaZero);
        }
    } else {
        const uint32_t c1 = ch.c0 + ch.cw;
        UpdateMixCornerGeneral(
            pp, shiftU32, slotBase, ch.rowStride, ch.c0, cStart, cEnd, ch.c0, 0U, ch.cw, t, betaZero);
        if (rEnd > c1) {
            UpdateMixRectGeneral(pp, slotBase, ch.rowStride, ch.c0, cStart, cEnd, c1, ch.cw, rEnd - c1, t, betaZero);
        }
    }
}

__aicore__ inline uint32_t BuildGeneralUnitChunks(
    const SsyrkxMixTilingData& t, uint32_t unit, MixChunk chunks[SSYRKX_SLOTS_PER_UNIT])
{
    if (t.uploMode == SSYRKX_UPLO_UPPER) {
        return (t.isTrans != 0U) ? MixBuildUnitChunksT<true, true>(t, unit, chunks)
                                 : MixBuildUnitChunksT<true, false>(t, unit, chunks);
    }
    return (t.isTrans != 0U) ? MixBuildUnitChunksT<false, true>(t, unit, chunks)
                             : MixBuildUnitChunksT<false, false>(t, unit, chunks);
}

__aicore__ inline void RunMixAivGeneralLoop(
    const MixAivPingPong& pp, const GlobalTensor<float>& aSrcGm, uint32_t aSrcLd,
    const GlobalTensor<float>& bSrcGm, uint32_t bSrcLd, const LocalTensor<float>& storage,
    const LocalTensor<uint32_t>& shiftU32, const MixChunk chunks[SSYRKX_SLOTS_PER_UNIT],
    uint32_t numChunks, uint32_t unit, uint32_t sub, bool unitSafe, const SsyrkxMixTilingData& t)
{
    const bool betaZero = (t.beta == 0.0F);
    const uint64_t unitRingBase = static_cast<uint64_t>(unit) * t.slotsPerUnit;
    const bool c0WasSmall = (chunks[0].rw <= SSYRKX_EARLY_THRESH);
    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
    for (uint32_t ci = 0U; ci < numChunks; ++ci) {
        const MixChunk& ch = chunks[ci];
        const uint32_t mid = (ch.cw + 1U) >> 1U;
        const uint32_t cStart = (sub == 0U) ? 0U : mid;
        const uint32_t cEnd = (sub == 0U) ? mid : ch.cw;
        const uint64_t slotBase = unitRingBase + ch.slotOff + ch.rPad;
        const bool isC1UpperTransEw =
            (t.isTrans != 0U && t.uploMode == SSYRKX_UPLO_UPPER && ci == 1U && c0WasSmall);
        if ((ci == 0U || isC1UpperTransEw) && ch.rw > SSYRKX_EARLY_THRESH) {
            CrossCoreWaitFlag<2>(4U);
        }
        CrossCoreWaitFlag<2>(ci);
        ProcessGeneralChunk(
            pp, aSrcGm, aSrcLd, bSrcGm, bSrcLd, storage, shiftU32, ch, slotBase,
            cStart, cEnd, unitSafe, betaZero, t);
    }
    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
}

__aicore__ inline void PrepareGeneralPhase0(
    GM_ADDR aAddr, GM_ADDR bAddr, GM_ADDR wsAddr, const LocalTensor<float>& storage,
    uint32_t aivIdx, uint32_t aShift, const SsyrkxMixTilingData& t,
    GlobalTensor<float>& aSrcGm, GlobalTensor<float>& bSrcGm)
{
    GlobalTensor<float> aGm;
    GlobalTensor<float> bGm;
    aGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(aAddr));
    bGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(bAddr));
    if (t.isTrans != 0U) {
        GlobalTensor<float> aTGm;
        GlobalTensor<float> bTGm;
        aTGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(wsAddr + t.aTOff));
        bTGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(wsAddr + t.bTOff));
        RunPhase0Transpose(aGm, bGm, aTGm, bTGm, storage, aivIdx, 2U * t.unitNum, t, aShift);
        CrossCoreSetFlag<0, PIPE_MTE3>(9U);
        CrossCoreWaitFlag<0>(9U);
        aSrcGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(wsAddr + t.aTOff) + aShift);
        bSrcGm = bTGm;
    } else {
        aSrcGm = aGm;
        bSrcGm = bGm;
    }
}

__aicore__ inline void RunMixAivGeneral(
    GM_ADDR aAddr, GM_ADDR bAddr, GM_ADDR cAddr, GM_ADDR wsAddr, const SsyrkxMixTilingData& t)
{
    const uint32_t aivIdx = static_cast<uint32_t>(GetBlockIdx());
    const uint32_t unit = aivIdx >> 1U;
    if (unit >= t.unitNum) {
        return;
    }
    MixAivStorage store;
    LocalTensor<float> storage = store.Init();

    const uint32_t aShift =
        (t.uploMode == SSYRKX_UPLO_LOWER && t.isTrans != 0U) ? MixLowerAShift<false, true>(t.n) : 0U;
    GlobalTensor<float> aSrcGm;
    GlobalTensor<float> bSrcGm;
    PrepareGeneralPhase0(aAddr, bAddr, wsAddr, storage, aivIdx, aShift, t, aSrcGm, bSrcGm);

    MixChunk chunks[SSYRKX_SLOTS_PER_UNIT];
    const uint32_t numChunks = BuildGeneralUnitChunks(t, unit, chunks);
    if (numChunks == 0U) {
        return;
    }

    GlobalTensor<uint32_t> flagGm;
    flagGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(wsAddr + t.flagOff));
    const uint32_t aSrcLd = (t.isTrans != 0U) ? t.abLd : t.lda;
    const uint32_t bSrcLd = (t.isTrans != 0U) ? t.abLd : t.ldb;
    const bool unitSafe =
        CheckABSafeGeneral(aSrcGm, aSrcLd, bSrcGm, bSrcLd, flagGm, storage, aivIdx, 2U * t.unitNum, t);

    MixAivPingPong pp{};
    InitMixAivPingPong(pp, cAddr, wsAddr, storage);
    LocalTensor<int32_t> shiftI32 = storage[4U * SSYRKX_BATCH_FLOATS + 64U].ReinterpretCast<int32_t>();
    if (t.uploMode == SSYRKX_UPLO_LOWER) {
        BuildPhase0GatherIdx(shiftI32, SSYRKX_RAW_M, 1U);
    }
    RunMixAivGeneralLoop(
        pp, aSrcGm, aSrcLd, bSrcGm, bSrcLd, storage, shiftI32.ReinterpretCast<uint32_t>(),
        chunks, numChunks, unit, aivIdx & 1U, unitSafe, t);
}

} // namespace

extern "C" __global__ __aicore__ __schedmode__(1) void ssyrkx_mix_u_n_fast_kernel(
    GM_ADDR aAddr, GM_ADDR bAddr, GM_ADDR cAddr, GM_ADDR wsAddr,
    const SsyrkxMixTilingData tiling, uint64_t syncAddress)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    SetSyncBaseAddr(syncAddress);
    if ASCEND_IS_AIC {
        InitSocState();
        RunMixAicT<true, false>(aAddr, bAddr, wsAddr, tiling);
    } else {
        RunMixAivFastT<true, false>(aAddr, bAddr, cAddr, wsAddr, tiling);
    }
    PipeBarrier<PIPE_ALL>();
    SetSyncBaseAddr(0U);
}

extern "C" __global__ __aicore__ __schedmode__(1) void ssyrkx_mix_u_t_fast_kernel(
    GM_ADDR aAddr, GM_ADDR bAddr, GM_ADDR cAddr, GM_ADDR wsAddr,
    const SsyrkxMixTilingData tiling, uint64_t syncAddress)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    SetSyncBaseAddr(syncAddress);
    if ASCEND_IS_AIC {
        InitSocState();
        RunMixAicT<true, true>(aAddr, bAddr, wsAddr, tiling);
    } else {
        RunMixAivFastT<true, true>(aAddr, bAddr, cAddr, wsAddr, tiling);
    }
    PipeBarrier<PIPE_ALL>();
    SetSyncBaseAddr(0U);
}

extern "C" __global__ __aicore__ __schedmode__(1) void ssyrkx_mix_l_n_fast_kernel(
    GM_ADDR aAddr, GM_ADDR bAddr, GM_ADDR cAddr, GM_ADDR wsAddr,
    const SsyrkxMixTilingData tiling, uint64_t syncAddress)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    SetSyncBaseAddr(syncAddress);
    if ASCEND_IS_AIC {
        InitSocState();
        RunMixAicT<false, false>(aAddr, bAddr, wsAddr, tiling);
    } else {
        RunMixAivFastT<false, false>(aAddr, bAddr, cAddr, wsAddr, tiling);
    }
    PipeBarrier<PIPE_ALL>();
    SetSyncBaseAddr(0U);
}

extern "C" __global__ __aicore__ __schedmode__(1) void ssyrkx_mix_l_t_fast_kernel(
    GM_ADDR aAddr, GM_ADDR bAddr, GM_ADDR cAddr, GM_ADDR wsAddr,
    const SsyrkxMixTilingData tiling, uint64_t syncAddress)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    SetSyncBaseAddr(syncAddress);
    if ASCEND_IS_AIC {
        InitSocState();
        RunMixAicT<false, true>(aAddr, bAddr, wsAddr, tiling);
    } else {
        RunMixAivFastT<false, true>(aAddr, bAddr, cAddr, wsAddr, tiling);
    }
    PipeBarrier<PIPE_ALL>();
    SetSyncBaseAddr(0U);
}

extern "C" __global__ __aicore__ __schedmode__(1) void ssyrkx_mix_general_kernel(
    GM_ADDR aAddr, GM_ADDR bAddr, GM_ADDR cAddr, GM_ADDR wsAddr,
    const SsyrkxMixTilingData tiling, uint64_t syncAddress)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    SetSyncBaseAddr(syncAddress);
    if ASCEND_IS_AIC {
        InitSocState();
        if (tiling.uploMode == SSYRKX_UPLO_UPPER) {
            if (tiling.isTrans != 0U) {
                RunMixAicT<true, true>(aAddr, bAddr, wsAddr, tiling);
            } else {
                RunMixAicT<true, false>(aAddr, bAddr, wsAddr, tiling);
            }
        } else {
            if (tiling.isTrans != 0U) {
                RunMixAicT<false, true>(aAddr, bAddr, wsAddr, tiling);
            } else {
                RunMixAicT<false, false>(aAddr, bAddr, wsAddr, tiling);
            }
        }
    } else {
        RunMixAivGeneral(aAddr, bAddr, cAddr, wsAddr, tiling);
    }
    PipeBarrier<PIPE_ALL>();
    SetSyncBaseAddr(0U);
}

aclError ssyrkx_mix_launch(
    uint32_t unitNum, void* stream, uint8_t* a, uint8_t* b, uint8_t* c, uint8_t* workspace,
    const SsyrkxMixTilingData& tiling, uint64_t syncAddress)
{
    // issue #1804: pre-clear stale thread error before launch and return this launch status
    static_cast<void>(aclrtGetLastError(ACL_RT_THREAD_LEVEL));
    if (tiling.alpha == 1.0F && tiling.beta == 1.0F) {
        if (tiling.uploMode == SSYRKX_UPLO_UPPER) {
            if (tiling.isTrans != 0U) {
                ssyrkx_mix_u_t_fast_kernel<<<unitNum, nullptr, stream>>>(a, b, c, workspace, tiling, syncAddress);
            } else {
                ssyrkx_mix_u_n_fast_kernel<<<unitNum, nullptr, stream>>>(a, b, c, workspace, tiling, syncAddress);
            }
        } else {
            if (tiling.isTrans != 0U) {
                ssyrkx_mix_l_t_fast_kernel<<<unitNum, nullptr, stream>>>(a, b, c, workspace, tiling, syncAddress);
            } else {
                ssyrkx_mix_l_n_fast_kernel<<<unitNum, nullptr, stream>>>(a, b, c, workspace, tiling, syncAddress);
            }
        }
    } else {
        ssyrkx_mix_general_kernel<<<unitNum, nullptr, stream>>>(a, b, c, workspace, tiling, syncAddress);
    }
    return aclrtGetLastError(ACL_RT_THREAD_LEVEL);
}
