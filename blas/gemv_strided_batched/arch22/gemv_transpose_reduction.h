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

#include "gemv_panel_storage.h"
#include "gemv_strip_panel.h"
#include "gemv_vector_math.h"

namespace gemv_sb::device {

class GemvTransposeReduction : public GemvPanelStorage,
    protected GemvVectorMath<GemvTransposeReduction>,
    protected GemvStripPanel<GemvTransposeReduction> {
    friend class GemvVectorMath<GemvTransposeReduction>;
    friend class GemvStripPanel<GemvTransposeReduction>;

protected:
    using GemvVectorMath<GemvTransposeReduction>::ReduceLongColumns;
    using GemvVectorMath<GemvTransposeReduction>::ReduceShortColumns;
    static constexpr uint32_t maxNarrowChunk = 2112U;
    static constexpr bool fixedStripBank = false;
    template <typename I>
    __aicore__ inline void GatherConsumeSparsePanelLanes(uint32_t cur, uint32_t count);

    template <typename I>
    __aicore__ inline void ConsumeSparsePanel(
        uint32_t step, uint32_t tiles, uint32_t first, LocalTensor<uint32_t>& idx, const event_t (&ready)[2],
        const event_t (&free)[2], uint32_t it);

    template <typename I>
    __aicore__ inline void BuildSparsePanelsOffsets(
        GlobalTensor<I>& a, GlobalTensor<I>& x, int64_t base, int64_t sx, uint32_t step, uint32_t tiles,
        uint32_t stride, uint32_t first);

    template <typename I, typename O>
    __aicore__ inline void SparsePanels(
        GlobalTensor<I>& a, GlobalTensor<I>& x, GlobalTensor<O>& y, int64_t base, int64_t sx, int64_t sy);

    template <typename I>
    __aicore__ inline void GatherAccumulateStripBanksLanes(
        GlobalTensor<I>& a, int64_t base, uint32_t step, DataCopyPadExtParams<I>& pad, DataCopyExtParams& cp);

    template <typename I>
    __aicore__ inline void AccumulateStripBanks(GlobalTensor<I>& a, int64_t base, uint32_t step);

    template <typename I, typename O>
    __aicore__ inline void StripBank(
        GlobalTensor<I>& a, GlobalTensor<I>& x, GlobalTensor<O>& y, int64_t base, int64_t sx, int64_t sy);

    template <typename I, typename O>
    __aicore__ inline void NativeColumns(
        GlobalTensor<I>& a, GlobalTensor<I>& x, GlobalTensor<O>& y, int64_t base, int64_t sx, int64_t sy);

    template <typename I>
    __aicore__ inline void BuildPhaseColumnOffsets(GlobalTensor<I>& a, int64_t base, uint32_t bank, uint32_t span);

    template <typename I, typename O>
    __aicore__ inline void PhaseColumn(
        GlobalTensor<I>& a, GlobalTensor<I>& x, GlobalTensor<O>& y, int64_t base, int64_t sx, int64_t sy);

    template <typename I>
    __aicore__ inline void AccumulateAccumulateLongSmallProductsProducts(
        GlobalTensor<I>& a, int64_t base, uint32_t width, uint32_t pitch, uint32_t step);

    template <typename I, typename O>
    __aicore__ inline void AccumulateLongSmallProducts(
        GlobalTensor<I>& a, GlobalTensor<O>& y, int64_t base, int64_t sy, uint32_t width, uint32_t pitch, uint32_t step,
        LocalTensor<float>& result);

    template <typename I, typename O>
    __aicore__ inline void LongSmall(
        GlobalTensor<I>& a, GlobalTensor<I>& x, GlobalTensor<O>& y, int64_t base, int64_t sx, int64_t sy);

    template <typename I>
    __aicore__ inline void ReduceLongColumns(
        GlobalTensor<I>& a, int64_t base, uint32_t width, uint32_t pitch, uint32_t bank, uint32_t span, uint32_t step);

    template <typename I, typename O>
    __aicore__ inline void LongColumn(
        GlobalTensor<I>& a, GlobalTensor<I>& x, GlobalTensor<O>& y, int64_t base, int64_t sx, int64_t sy);
    static constexpr uint32_t WIDE_ELEMS = 16384U;
    bool wideTrans_ = false;
    bool shortTrans_ = false;
    bool narrowNormal_ = false;
    GM_ADDR aAddr_ = nullptr;
    GM_ADDR xAddr_ = nullptr;
    GM_ADDR yAddr_ = nullptr;
    uint32_t blockIdx_ = 0U;
    TBuf<TPosition::VECCALC> bufRed_;
    bool sparseStream_ = false;
    bool stripBank_ = false;
    bool nativeColumns_ = false;
    bool phaseColumn_ = false;
    bool longColumn_ = false;
    bool compactBatch_ = false;
    uint32_t compactK_ = 0;
    uint32_t compactN_ = 0;
    uint32_t compactGroup_ = 0;
    uint32_t compactXp_ = 0;
    TBuf<TPosition::VECCALC> compactXIndex_;
    TBuf<TPosition::VECCALC> compactInputLane_;
    __aicore__ inline void InitCompactBatchBuffers(
        const GemvStridedBatchedTilingData& t, uint32_t k, uint32_t n, int64_t sx, int64_t xs);

    __aicore__ inline bool InitCompactBatch(const GemvStridedBatchedTilingData& t);

    template <class I, class O>
    __aicore__ inline void AccumulateStoreCompactBatchOutputProducts(
        GlobalTensor<O>& y, uint64_t first, uint32_t num, int64_t yn);

    template <class I, class O>
    __aicore__ inline void StoreCompactBatchOutput(GlobalTensor<O>& y, uint64_t first, uint32_t num, int64_t yn);

    template <class I>
    __aicore__ inline void BuildCompactBatchOffsets(
        uint32_t q, uint32_t batchPitch, uint32_t group, uint32_t mp, uint32_t step);

    template <class I>
    __aicore__ inline void ReduceCompactBatchTile(
        uint32_t m, uint32_t q, uint32_t batchPitch, LocalTensor<int32_t>& cols, LocalTensor<I>& typed, uint32_t num);

    template <class I, class O>
    __aicore__ inline void CompactBatch(GlobalTensor<I>& a, GlobalTensor<I>& x, GlobalTensor<O>& y);

    template <uint32_t bankElements, class I>
    __aicore__ inline void PrefetchShortPanel(
        LocalTensor<I> raw, GlobalTensor<I> a, uint32_t bank, uint64_t b, uint32_t first, uint32_t cols);

    template <class O>
    __aicore__ inline void StoreShortPanel(
        GlobalTensor<O>& y, int64_t sy, uint32_t off, uint32_t cols, LocalTensor<O> values);
    // A packed column panel repeats x. Gather takes FP32 byte offsets, (i % rows) * sizeof(float).
    // products may alias offsets. Each vector stage completes before its scratch space is reused.
    __aicore__ inline void BuildRepeatedInputOffsets(
        LocalTensor<int32_t> sequence, LocalTensor<float> work, LocalTensor<int32_t> offsets,
        LocalTensor<int32_t> products, int32_t rows, uint32_t count);
    __aicore__ inline void InitCompactRowsBuffers(
        const GemvStridedBatchedTilingData& tiling, uint32_t inputBytes, int64_t xSpan, uint32_t outputBytes,
        int64_t ySpan);

    __aicore__ inline void InitBundledColumnsBuffers(
        const GemvStridedBatchedTilingData& tiling, int64_t sx, uint32_t inputBytes);

    __aicore__ inline void InitBfloatWindowBuffers(
        const GemvStridedBatchedTilingData& tiling, int64_t xSpan, int64_t ySpan);

    __aicore__ inline void InitMiddleTileBuffers(const GemvStridedBatchedTilingData& tiling, uint32_t inputBytes);
    template <typename I>
    __aicore__ inline void AccumulateBundledColumns(
        uint32_t ap, uint32_t xp, const BinaryRepeatParams& rep, uint32_t b);

    template <typename O>
    __aicore__ inline void StoreBundleOutput(
        GlobalTensor<O>& y, uint32_t dy, DataCopyExtParams& ycp, uint64_t first, uint32_t b);

    template <typename I, typename O>
    __aicore__ inline void Bundle(GlobalTensor<I>& a, GlobalTensor<I>& x, GlobalTensor<O>& y);

    template <typename I>
    __aicore__ inline void ReduceMiddleTile(
        GlobalTensor<I>& a, int64_t base, uint32_t pitch, uint32_t tile, const BinaryRepeatParams& repeat,
        DataCopyPadExtParams<I>& pad, uint32_t first, uint32_t width);

    template <typename I, typename O>
    __aicore__ inline void MidTile(
        GlobalTensor<I>& a, GlobalTensor<I>& x, GlobalTensor<O>& y, int64_t base, int64_t sx, int64_t sy);

    template <typename O>
    __aicore__ inline void AccumulateWideTransProducts(uint32_t width, bool direct);

    template <typename I, class SumsType, class CurrentType>
    __aicore__ inline void PrepareWideTransValues(
        uint32_t pitch, LocalTensor<float>& mat, uint32_t cols, SumsType& sums, CurrentType& current);

    template <class I>
    __aicore__ inline bool PrepareWideInput(GlobalTensor<I>& x, int64_t startX, uint32_t rows, uint32_t pitch,
        LocalTensor<I>& raw);

    template <typename I, typename O>
    __aicore__ inline void WideTrans(
        GlobalTensor<I>& a, GlobalTensor<I>& x, GlobalTensor<O>& y, int64_t base, int64_t startX, int64_t startY);

    __aicore__ inline void ReduceBfloatPanel(uint32_t words, uint32_t group, uint32_t count);

    __aicore__ inline void StoreBFShortOutput(
        GlobalTensor<bfloat16_t>& a, GlobalTensor<bfloat16_t>& x, GlobalTensor<bfloat16_t>& y, uint32_t words,
        uint32_t group, uint32_t extent, uint32_t yp, uint32_t xs);

    template <class QType, class TempType>
    __aicore__ inline void BuildBFShortOffsets(
        uint32_t ys, uint32_t yp, LocalTensor<int32_t>& pos, QType& q, TempType& temp, LocalTensor<float>& f,
        LocalTensor<uint8_t>& mask);

    __aicore__ inline void BFShort(
        GlobalTensor<bfloat16_t>& a, GlobalTensor<bfloat16_t>& x, GlobalTensor<bfloat16_t>& y);
    template <typename I, typename O>
    __aicore__ inline void BuildPackedRowMap(uint32_t group, uint32_t step, uint32_t yp);

    template <typename O>
    __aicore__ inline void GatherPackedOutputValues(
        uint32_t group, uint32_t yspan, uint32_t yp, uint32_t cnt, DataCopyExtParams& yy);

    template <typename O>
    __aicore__ inline void BuildPackedSmallOffsets(
        uint32_t group, uint32_t yspan, uint32_t yp, uint32_t cnt, DataCopyExtParams& yy, uint32_t halfWords);

    template <typename I, typename O>
    __aicore__ inline void AccumulatePackedSmallLanes(
        uint32_t words, uint32_t group, uint32_t yspan, uint32_t yp, uint32_t cnt, DataCopyExtParams& yy);

    template <typename I, typename O>
    __aicore__ inline void ProcessPackedSmallGroups(
        GlobalTensor<I>& a, GlobalTensor<I>& x, GlobalTensor<O>& y, uint32_t words, uint32_t group, uint32_t step);

    template <typename I, typename O>
    __aicore__ inline void StorePackedSmallOutput(GlobalTensor<I>& a, GlobalTensor<I>& x, GlobalTensor<O>& y);

    template <typename I, typename O>
    __aicore__ inline void PackedSmall(GlobalTensor<I>& a, GlobalTensor<I>& x, GlobalTensor<O>& y);

    template <typename I, typename O>
    __aicore__ inline void OneColumn(
        GlobalTensor<I>& a, GlobalTensor<I>& x, GlobalTensor<O>& y, int64_t base, int64_t sx, int64_t sy);

    template <typename I>
    __aicore__ inline void AccumulateReduceRowPairLanes(
        uint32_t cols, LocalTensor<std::conditional_t<sizeof(I) == 2, half, float>>& src);

    template <typename I, typename O>
    __aicore__ inline void ReduceRowPair(
        GlobalTensor<O>& y, int64_t sy, uint32_t off, uint32_t cols,
        LocalTensor<std::conditional_t<sizeof(I) == 2, half, float>>& src);

    template <typename I, typename O>
    __aicore__ inline void PairRows(
        GlobalTensor<I>& a, GlobalTensor<I>& x, GlobalTensor<O>& y, int64_t base, int64_t sx, int64_t sy);

    template <typename TIn, typename TOut>
    __aicore__ inline void ProcessAssignedSlice(
        GlobalTensor<TIn>& aGm, GlobalTensor<TIn>& xGm, GlobalTensor<TOut>& yGm,
        int64_t baseA, int64_t startOffX, int64_t startOffY);
    bool midTile_ = false;
    uint32_t bundleGroup_ = 1;
    enum class ShortPanelLayout { Flat, Balanced, Interleaved33 };
    bool shortFlat_ = false;
    TBuf<TPosition::VECCALC> panelWeights_;
    TBuf<TPosition::VECCALC> panelOffsets_;
    TBuf<TPosition::VECCALC> panelTail_;

    __aicore__ inline void InitShortReductionBuffers(const GemvStridedBatchedTilingData& t,
        uint32_t weights, uint32_t offsets);

    __aicore__ inline bool InitLargerShort(const GemvStridedBatchedTilingData& t);

    __aicore__ inline bool InitStreamShort(const GemvStridedBatchedTilingData& t);

    __aicore__ inline bool InitPhase33(const GemvStridedBatchedTilingData& t);

    template <ShortPanelLayout Layout>
    __aicore__ inline uint32_t ShortReductionCapacity(uint32_t m, uint32_t n);

    template <ShortPanelLayout Layout, class I>
    __aicore__ inline void BuildShortReductionMap(uint32_t m, uint32_t cap, uint32_t group);

    template <ShortPanelLayout Layout, class I>
    __aicore__ inline void LoadShortReductionWeights(GlobalTensor<I>& x, uint64_t batch, uint32_t m, uint32_t size);

    __aicore__ inline void ReduceShortColumns(LocalTensor<float> buf, uint32_t m, uint32_t cols, uint32_t group);

    __aicore__ inline void ReduceInterleaved33(LocalTensor<float> buf, uint32_t cols);

    template <ShortPanelLayout Layout, class I, class O>
    __aicore__ inline void StoreShortReduction(GlobalTensor<O>& y, uint64_t batch, uint32_t first, uint32_t cols);

    template <ShortPanelLayout Layout, class I>
    __aicore__ inline void ComputeShortReduction(LocalTensor<I> curr, uint32_t m, uint32_t cols, uint32_t group);

    template <ShortPanelLayout Layout, class I, class O>
    __aicore__ inline void RunShortReduction(GlobalTensor<I>& a, GlobalTensor<I>& x, GlobalTensor<O>& y);
    bool stripLong_ = false;
    bool pairRows_ = false;
};

} // namespace gemv_sb::device
