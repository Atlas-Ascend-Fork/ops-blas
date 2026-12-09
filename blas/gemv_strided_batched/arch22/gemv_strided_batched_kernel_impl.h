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

#include "gemv_sb_sparse_panel.h"
#include "gemv_sb_vector_workspace.h"
#include "gemv_strided_batched_kernel.h"

namespace gemv_sb::device {

class GemvStridedBatchedKernelImpl : public GemvTransposeReduction {
public:
    template <class I, class O, uint32_t M>
    __aicore__ inline void RaggedEntry(
        GM_ADDR a, GM_ADDR x, GM_ADDR y, const GemvStridedBatchedTilingData& tiling, TPipe* pipe);

    template <typename I, typename O>
    __aicore__ inline void ProcessShortFamily(
        GM_ADDR a, GM_ADDR x, GM_ADDR y, const GemvStridedBatchedTilingData& t, TPipe* pipe);

    template <class I, class O>
    __aicore__ inline void SingleKind(
        GM_ADDR a, GM_ADDR x, GM_ADDR y, const GemvStridedBatchedTilingData& t, TPipe* pipe);

    template <typename I, typename O>
    __aicore__ inline void DedicatedStripe(
        GM_ADDR matrix, GM_ADDR vector, GM_ADDR output, const GemvStridedBatchedTilingData& t, TPipe* pipe);

    template <typename I, typename O>
    __aicore__ inline void Window(
        GM_ADDR mat, GM_ADDR vec, GM_ADDR dst, const GemvStridedBatchedTilingData& tiling, TPipe* pipe);

    template <class I, class O>
    __aicore__ inline void DirectDotEntry(
        GM_ADDR a, GM_ADDR x, GM_ADDR y, const GemvStridedBatchedTilingData& tiling, TPipe* pipe);

    template <class I, class O>
    __aicore__ inline void BundleEntry(
        GM_ADDR a, GM_ADDR x, GM_ADDR y, const GemvStridedBatchedTilingData& tiling, TPipe* pipe);

private:
    template <typename I, typename O>
    __aicore__ inline void DispatchShortReduction(GlobalTensor<I>& mat, GlobalTensor<I>& in, GlobalTensor<O>& out);

    template <typename I, typename O>
    __aicore__ inline void InitWindowBuffers(
        const GemvStridedBatchedTilingData& tiling, int64_t xSpan, int64_t ySpan, GlobalTensor<I>& a,
        GlobalTensor<I>& x, GlobalTensor<O>& y);
    template <class I, uint32_t M>
    __aicore__ inline void InitRaggedBuffers(const GemvStridedBatchedTilingData& tiling);
    event_t batchReady_[2];
    event_t batchFree_[2];
    bool thickY_ = false;
    bool raggedMaps_ = false;
    uint32_t thickCached_ = 0;
    TBuf<TPosition::VECCALC> thickMap_;
    TBuf<TPosition::VECCALC> ragBody_;
    TBuf<TPosition::VECCALC> ragEdge_;
    TBuf<TPosition::VECCALC> ragXMap_;
    TBuf<TPosition::VECCALC> ragExpanded_;
    template <class JType, class FlagType>
    __aicore__ inline void BuildRaggedOffsets(
        uint32_t cap, bool extra, uint32_t q, uint32_t blocks, uint32_t len, LocalTensor<int32_t>& seq, JType& j,
        FlagType& flag);

    template <typename I, typename O>
    __aicore__ inline void StoreRaggedOutput(GlobalTensor<O>& y, int64_t sy, uint32_t first, uint32_t width);

    template <class DstType>
    __aicore__ inline void ReduceRaggedTile(
        uint32_t blocks, uint64_t (&mask)[2], LocalTensor<float>& flat, uint32_t cols, uint32_t len, DstType& dst,
        bool skew);

    template <typename I, typename O>
    struct RaggedViews {
        LocalTensor<int32_t> ix;
        LocalTensor<float> exp;
        LocalTensor<int32_t> ed;
        LocalTensor<I> raw;
        LocalTensor<float> vx;
        LocalTensor<I> in;
        LocalTensor<float> body;
        LocalTensor<float> g;
        LocalTensor<float> vals;
        LocalTensor<float> temp;
        LocalTensor<O> out;
    };

    template <typename I, typename O, uint32_t M>
    __aicore__ inline void BuildRaggedInputOffsets(
        uint32_t m, uint32_t cap, bool fast, bool extra, uint32_t q, uint32_t blocks, RaggedViews<I, O>& views);

    template <typename I, typename O>
    __aicore__ inline void GatherRaggedLanes(uint32_t m, RaggedViews<I, O>& views);

    template <typename I, typename O, class DstType>
    __aicore__ inline void FinalizeRaggedSum(
        RaggedViews<I, O>& views, uint32_t cols, DstType& dst, bool skew);

    template <typename I, typename O>
    struct RaggedBatch {
        RaggedViews<I, O> views;
        uint32_t m;
        uint32_t cap;
        bool fast;
        bool extra;
        uint32_t q;
        uint32_t blocks;
        uint64_t mask[2];
        event_t ready[2];
        event_t freeSlot[2];
    };

    template <typename I, typename O, uint32_t M>
    __aicore__ inline RaggedBatch<I, O> MakeRaggedBatch();

    template <typename I, typename O, uint32_t M>
    __aicore__ inline void InitRaggedInputMap(RaggedBatch<I, O>& batch);

    template <typename I, typename O>
    __aicore__ inline LocalTensor<float> InitRaggedReduction(RaggedBatch<I, O>& batch);

    template <typename I, typename O>
    __aicore__ inline void PrefetchRaggedOperands(
        RaggedBatch<I, O>& batch, GlobalTensor<I>& a, GlobalTensor<I>& x, GlobalTensor<O>& y, int64_t base, int64_t sx,
        int64_t sy);

    template <typename I, typename O>
    __aicore__ inline void PrefetchRaggedWindow(
        RaggedBatch<I, O>& batch, GlobalTensor<I>& a, GlobalTensor<O>& y, int64_t base, int64_t sy, uint32_t first,
        uint32_t width);

    template <typename I, typename O, uint32_t M>
    __aicore__ inline void ReduceRaggedWindow(
        RaggedBatch<I, O>& batch, GlobalTensor<I>& a, GlobalTensor<O>& y, int64_t base, int64_t sy, uint32_t first,
        uint32_t width, LocalTensor<float> flat);

    template <typename I, typename O, uint32_t M = 0>
    __aicore__ inline void Ragged(
        GlobalTensor<I>& a, GlobalTensor<I>& x, GlobalTensor<O>& y, int64_t base, int64_t sx, int64_t sy);
    template <class O>
    __aicore__ inline void MergeWindowOutput(uint32_t n, LocalTensor<float> sums, uint32_t span);

    template <class O>
    __aicore__ inline void BuildWindowStoreOffsets(uint32_t n, LocalTensor<float> sums);

    template <class O, class SeqType>
    __aicore__ inline void PrepareWindowStoreValues(
        uint32_t padded, LocalTensor<uint8_t>& key, LocalTensor<float>& fp, SeqType& seq);

    template <class O>
    __aicore__ inline void WritePhysicalWindow(
        GlobalTensor<O>& y, int64_t sy, uint32_t first, uint32_t n, LocalTensor<float>& sums);

    template <class O>
    __aicore__ inline void WindowStore(
        GlobalTensor<O>& y, int64_t sy, uint32_t first, uint32_t n, LocalTensor<float> sums);
    static constexpr uint32_t SHORT_ROWS = 31;
    static constexpr uint32_t SHORT_COLS = 512;
    static constexpr uint32_t SHORT_BANK = SHORT_ROWS * SHORT_COLS;
    // The contiguous-input reduction reads one vector block before each panel.
    static constexpr uint32_t SHORT_PREFIX = 8;
    TBuf<TPosition::VECCALC> shortRaw_;
    TBuf<TPosition::VECCALC> shortMatrix_;
    TBuf<TPosition::VECCALC> shortWeight_;
    TBuf<TPosition::VECCALC> shortIndex_;
    TBuf<TPosition::VECCALC> shortOut_;
    TBuf<TPosition::VECCALC> shortStore_;
    TBuf<TPosition::VECCALC> shortVec_;
    TBuf<TPosition::VECCALC> shortSrc_;
    TBuf<TPosition::VECCALC> shortOrder_;
    TBuf<TPosition::VECCALC> shortScratch_;
    TBuf<TPosition::VECCALC> shortMain_;
    TBuf<TPosition::VECCALC> shortHalfSums_;
    TBuf<TPosition::VECCALC> shortEdges_;
    TBuf<TPosition::VECCALC> shortGapSum_;

    __aicore__ inline bool SupportsShortPanel(const GemvStridedBatchedTilingData& t);

    template <bool UnitInput, class I, class O>
    __aicore__ inline void InitShortPanel();

    __aicore__ inline void ReduceShortUnit(LocalTensor<float> value, LocalTensor<float> mat);

    __aicore__ inline void ReduceShortStrided(LocalTensor<float> value, LocalTensor<float> mat);

    template <class I>
    __aicore__ inline void InitShortWeights();

    template <class I>
    __aicore__ inline void RefreshShortWeights();

    template <class I>
    __aicore__ inline void FetchShortPanel(GlobalTensor<I>& a, uint64_t job, uint32_t panels, uint32_t bank);

    template <bool UnitInput, class I>
    __aicore__ inline LocalTensor<float> WeightShortPanel(uint32_t bank);

    template <bool UnitInput, class I, class O>
    __aicore__ inline void ProcessShortPanelJobs(
        GlobalTensor<I>& a, GlobalTensor<I>& x, GlobalTensor<O>& y, uint32_t panels, uint64_t begin, uint64_t end,
        uint64_t& prev, uint64_t job);

    template <bool UnitInput, class I, class O>
    __aicore__ inline void StoreRunShortPanelOutput(
        GlobalTensor<I>& a, GlobalTensor<I>& x, GlobalTensor<O>& y, uint32_t panels, uint64_t begin, uint64_t end);

    template <bool UnitInput, class I, class O>
    __aicore__ inline void RunShortPanel(GlobalTensor<I>& a, GlobalTensor<I>& x, GlobalTensor<O>& y);

    TBuf<TPosition::VECCALC> dA_;
    TBuf<TPosition::VECCALC> dX_;
    TBuf<TPosition::VECCALC> dY_;
    TBuf<TPosition::VECCALC> dMat_;
    TBuf<TPosition::VECCALC> dHalf_;
    TBuf<TPosition::VECCALC> dAi_;
    TBuf<TPosition::VECCALC> dXi_;
    TBuf<TPosition::VECCALC> dYi_;
    TBuf<TPosition::VECCALC> dW_;
    TBuf<TPosition::VECCALC> dSum_;
    TBuf<TPosition::VECCALC> dOut_;
    template <class I, class O>
    __aicore__ inline void ReducePipelinedColumns(
        uint32_t n, LocalTensor<std::conditional_t<sizeof(I) == 2, half, float>>& xvalues, LocalTensor<O>& out,
        LocalTensor<std::conditional_t<sizeof(I) == 2, half, float>>& aa);

    template <class I, class O>
    __aicore__ inline void BuildPipe63Offsets(uint32_t xs, uint32_t yp);

    struct Pipe63Layout {
        uint32_t n;
        uint32_t np;
        uint32_t ap;
        uint32_t xs;
        uint32_t xp;
        uint32_t ys;
        uint32_t yp;
    };

    __aicore__ inline Pipe63Layout MakePipe63Layout(const GemvStridedBatchedTilingData& t, const uint32_t M);

    template <class I, class O>
    struct Pipe63Views {
        LocalTensor<I> raw;
        LocalTensor<I> xin;
        LocalTensor<O> ywin;
        LocalTensor<int32_t> xi;
        LocalTensor<int32_t> yi;
        LocalTensor<float> w;
    };

    template <class I, class O, class LayoutType>
    __aicore__ inline void InitPipe63Buffers(LayoutType& layout);

    template <class I, class O>
    __aicore__ inline void GatherPipe63Lanes(
        const Pipe63Layout& layout, Pipe63Views<I, O>& views,
        LocalTensor<std::conditional_t<sizeof(I) == 2, half, float>>& xvalues, uint32_t whole, uint32_t left,
        uint64_t (&mask)[2], uint64_t (&tail)[2], uint32_t bank);

    template <class I, class O>
    __aicore__ inline bool TryStorePipe63Output(
        GlobalTensor<I>& a, GlobalTensor<I>& x, GlobalTensor<O>& y, const Pipe63Layout& layout,
        Pipe63Views<I, O>& views, LocalTensor<std::conditional_t<sizeof(I) == 2, half, float>>& xvalues);

    template <class I, class O>
    __aicore__ inline void Pipe63(GlobalTensor<I>& a, GlobalTensor<I>& x, GlobalTensor<O>& y);

    bool piped31_ = false;
    TBuf<TPosition::VECCALC> pRaw_;
    TBuf<TPosition::VECCALC> pMatrix_;
    TBuf<TPosition::VECCALC> pWeight_;
    TBuf<TPosition::VECCALC> pIndex_;
    TBuf<TPosition::VECCALC> pOut_;
    TBuf<TPosition::VECCALC> pStore_;
    TBuf<TPosition::VECCALC> pVec_;
    TBuf<TPosition::VECCALC> pSrc_;
    TBuf<TPosition::VECCALC> pOrder_;
    TBuf<TPosition::VECCALC> pScratch_;
    TBuf<TPosition::VECCALC> pStrided_;
    TBuf<TPosition::VECCALC> pScatterMap_;
    __aicore__ inline bool InitPiped31(const GemvStridedBatchedTilingData& t);
    template <class O>
    __aicore__ inline void ReadYBank(GlobalTensor<O>& y, uint32_t bank, uint64_t b, uint32_t off, uint32_t cols);
    template <class O>
    __aicore__ inline void BuildPiped31Offsets();

    template <class I>
    __aicore__ inline void GatherPiped31Lanes(uint64_t& prev, uint64_t b);

    template <class O, class DestType>
    __aicore__ inline void StorePiped31Output(
        GlobalTensor<O>& y, uint32_t bank, uint64_t b, uint32_t off, uint32_t cols, event_t ev, DestType& dest);

    struct Piped31Layout {
        uint32_t panels;
        uint64_t begin;
        uint64_t end;
    };

    static constexpr uint32_t PIPED31_COLUMNS = 256;

    __aicore__ inline Piped31Layout MakePiped31Layout(const GemvStridedBatchedTilingData& t);

    __aicore__ inline void ReducePiped31Lanes(LocalTensor<float> value, LocalTensor<float> mat, uint32_t cols);

    template <class I, class O, class LayoutType>
    __aicore__ inline void CopyPiped31Tile(
        GlobalTensor<I>& a, GlobalTensor<O>& y, LayoutType& layout, DataCopyPadExtParams<I>& pi, uint32_t bank,
        DataCopyExtParams& ap, uint64_t job, event_t other);

    template <class I>
    __aicore__ inline void InitPiped31Input();

    template <class I>
    __aicore__ inline void ReducePiped31Bank(uint32_t bank, uint32_t cols, bool waitForOutput, event_t ev);

    template <class O>
    __aicore__ inline void WritePiped31Bank(
        GlobalTensor<O>& y, uint32_t bank, uint64_t b, uint32_t off, uint32_t cols, event_t ev, bool reuse);

    template <class I, class O>
    __aicore__ inline void Piped31(GlobalTensor<I>& a, GlobalTensor<I>& x, GlobalTensor<O>& y);
    uint32_t fewGroup_ = 0;
    uint32_t fewK_ = 0;
    TBuf<TPosition::VECCALC> fewA_;
    TBuf<TPosition::VECCALC> fewX_;
    TBuf<TPosition::VECCALC> fewV_;
    TBuf<TPosition::VECCALC> fewW_;
    TBuf<TPosition::VECCALC> fewIx_;
    TBuf<TPosition::VECCALC> fewAx_;
    TBuf<TPosition::VECCALC> fewRaw_;
    TBuf<TPosition::VECCALC> fewMiddle_;
    TBuf<TPosition::VECCALC> fewR_;
    TBuf<TPosition::VECCALC> fewO_;
    __aicore__ inline void InitFewOutputBuffers(
        const GemvStridedBatchedTilingData& t, uint32_t ib, uint32_t q, uint32_t g);

    __aicore__ inline bool InitFewOutputs(const GemvStridedBatchedTilingData& t);
    template <class I>
    __aicore__ inline void AccumulateFewOutputsLanes(uint64_t (&bits)[2], uint32_t count);

    template <class I, class O>
    __aicore__ inline void StoreFewOutputsOutput(
        GlobalTensor<I>& a, GlobalTensor<I>& x, GlobalTensor<O>& y, uint32_t g, uint32_t q, uint32_t xs,
        uint64_t (&bits)[2]);

    template <class I, class O>
    __aicore__ inline void FewOutputs(GlobalTensor<I>& a, GlobalTensor<I>& x, GlobalTensor<O>& y);

    uint32_t directCap_ = 0;
    uint32_t directPitch_ = 0;
    TBuf<TPosition::VECCALC> directYStage_;
    TBuf<TPosition::VECCALC> directMaps_;
    TBuf<TPosition::VECCALC> directXPicked_;
    __aicore__ inline bool InitDirectDot(const GemvStridedBatchedTilingData& t);
    template <class O, class IyType, class RevType>
    __aicore__ inline void ReduceDirectTile(
        uint32_t q, IyType& iy, RevType& rev, uint32_t width, LocalTensor<float>& mat);

    template <class I, class O, class IyType, class RevType>
    __aicore__ inline void ReduceDirectColumns(uint32_t q, IyType& iy, RevType& rev, uint32_t width);

    template <class O>
    __aicore__ inline void StoreDirectDotOutput(GlobalTensor<O>& y, uint32_t sy, uint32_t width, uint64_t yb);

    struct DirectDotLayout {
        uint32_t m;
        uint32_t n;
        uint32_t cap;
        uint32_t q;
        uint32_t sx;
        uint32_t sy;
        uint64_t begin;
        uint64_t end;
    };

    __aicore__ inline DirectDotLayout MakeDirectDotLayout(const GemvStridedBatchedTilingData& t);

    template <class I, class O>
    struct DirectDotViews {
        LocalTensor<I> aRaw;
        LocalTensor<I> rawX;
        LocalTensor<float> vx;
        LocalTensor<std::conditional_t<sizeof(I) == 2, half, float>> xr;
        LocalTensor<std::conditional_t<sizeof(O) == 2, half, float>> stage;
        LocalTensor<int32_t> ix;
    };

    template <class I, class O>
    __aicore__ inline void GatherDirectDotWeights(DirectDotViews<I, O>& views, uint32_t length);

    template <class I, class O, class LayoutType>
    __aicore__ inline void StoreDirectDotInputOutput(
        GlobalTensor<I>& a, GlobalTensor<I>& x, GlobalTensor<O>& y, LayoutType& layout, uint32_t xByte, uint32_t yByte,
        DirectDotViews<I, O>& views);

    template <class I, class O>
    __aicore__ inline void DirectDot(GlobalTensor<I>& a, GlobalTensor<I>& x, GlobalTensor<O>& y);
    uint32_t batchK_ = 0;
    uint32_t batchN_ = 0;
    uint32_t batchG_ = 0;
    uint32_t batchXp_ = 0;
    uint32_t batchYp_ = 0;
    TBuf<TPosition::VECCALC> blockI_;
    TBuf<TPosition::VECCALC> blockXI_;
    TBuf<TPosition::VECCALC> blockYI_;
    TBuf<TPosition::VECCALC> blockRawY_;
    TBuf<TPosition::VECCALC> blockCasted_;
    TBuf<TPosition::VECCALC> blockSum_;
    TBuf<TPosition::VECCALC> blockTmp_;
    __aicore__ inline void InitBlockedInputBuffers(
        const GemvStridedBatchedTilingData& t, int64_t sy, uint64_t xs, uint64_t ys);

    __aicore__ inline bool InitBlockShort(const GemvStridedBatchedTilingData& t);

    template <class I>
    __aicore__ inline void ReduceBlockedShortRows(
        uint32_t m, uint32_t n, uint32_t q, uint32_t np, uint32_t mp, uint64_t invalid, uint64_t (&clearMask)[2],
        uint32_t count);

    template <class O>
    __aicore__ inline void ReduceBlockShortTile(uint32_t q, uint32_t np, uint32_t count);

    template <class O>
    __aicore__ inline void StoreBlockShortOutput(
        GlobalTensor<O>& y, uint32_t np, uint32_t ys, uint64_t (&allMask)[2], uint64_t (&tailMask)[2], uint64_t first,
        uint32_t count);

    template <class I, class O>
    __aicore__ inline void BuildBlockShortOffsets(uint32_t g, uint32_t xs, LocalTensor<int32_t>& ix, int32_t syShift);

    struct BlockShortLayout {
        uint32_t m;
        uint32_t n;
        uint32_t q;
        uint32_t np;
        uint32_t g;
    };

    __aicore__ inline BlockShortLayout MakeBlockShortLayout(const GemvStridedBatchedTilingData& t);

    template <class I, class O>
    struct BlockShortViews {
        LocalTensor<int32_t> ai;
        LocalTensor<float> mat;
        LocalTensor<I> fromA;
        LocalTensor<I> fromX;
        LocalTensor<O> win;
    };

    template <class I, class O>
    __aicore__ inline void InitBlockShortMaps(const BlockShortLayout& layout, BlockShortViews<I, O>& views,
        uint32_t sy, uint32_t xs, uint64_t (&clearMask)[2]);

    template <class I, class O>
    __aicore__ inline void BlockShort(GlobalTensor<I>& a, GlobalTensor<I>& x, GlobalTensor<O>& y);

    uint32_t physicalCap_ = 0;
    uint32_t physicalWidth_ = 0;
    TBuf<TPosition::VECCALC> physicalRaw_;
    TBuf<TPosition::VECCALC> physicalExpanded_;
    TBuf<TPosition::VECCALC> physicalMap_;
    TBuf<TPosition::VECCALC> physicalMask_;
    TBuf<TPosition::VECCALC> physicalIndices_;
    TBuf<TPosition::VECCALC> physicalX_;
    TBuf<TPosition::VECCALC> physicalCoef_;
    __aicore__ inline bool InitPhysicalDot(const GemvStridedBatchedTilingData& t);
    template <class O, class IndyType, class ReverseType>
    __aicore__ inline void StorePhysicalDotResult(
        IndyType& indy, ReverseType& reverse, uint32_t cols, uint32_t extended);

    template <class O>
    __aicore__ inline void BuildPhysicalDotOffsets(uint32_t win, uint32_t sy);

    template <class I>
    __aicore__ inline void AccumulatePhysicalDotLanes(uint32_t m, float (&c)[7], uint32_t cols);

    struct PhysicalDotOutputSlice {
        uint32_t m;
        uint32_t n;
        uint32_t cap;
        uint32_t win;
        uint32_t pitch;
        uint32_t sx;
        uint32_t sy;
    };

    __aicore__ inline PhysicalDotOutputSlice MakePhysicalDotOutputSlice(const GemvStridedBatchedTilingData& t);

    template <class I, class OutputSliceType>
    __aicore__ inline void BuildPhysicalDotOutputOffsets(OutputSliceType& outputSlice);

    template <class I, class O, class OutputSliceType, class IndyType, class ReverseType>
    __aicore__ inline void WriteStridedDot(
        GlobalTensor<I>& a, GlobalTensor<I>& x, GlobalTensor<O>& y, OutputSliceType& outputSlice, IndyType& indy,
        ReverseType& reverse);

    template <class I, class O, class OutputSliceType, class IndyType>
    __aicore__ inline void StorePhysicalDotOutput(
        GlobalTensor<I>& a, GlobalTensor<I>& x, GlobalTensor<O>& y, OutputSliceType& outputSlice, IndyType& indy);

    template <class I, class O>
    __aicore__ inline void PhysicalDot(GlobalTensor<I>& a, GlobalTensor<I>& x, GlobalTensor<O>& y);
};

} // namespace gemv_sb::device
