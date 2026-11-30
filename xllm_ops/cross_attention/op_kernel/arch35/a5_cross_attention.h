/**
 * Copyright (c) 2026 The xLLM Authors. All Rights Reserved.
 * Licensed under the Apache License, Version 2.0 (the "License");
 */
#ifndef XLLM_OPS_CROSS_ATTN_ARCH35_A5_CA_DISPATCH_H
#define XLLM_OPS_CROSS_ATTN_ARCH35_A5_CA_DISPATCH_H

#include "a5_cross_attention_kernel.h"
#include "a5_ca_block_mmad_fullload.h"
#include "catlass_model/a5_ca_mm_block_qk_nsplit.hpp"
#include "catlass_model/a5_ca_mm_block_pv_ksplit.hpp"
#include "catlass_model/a5_softmax_ascend950_s2_256.hpp"

namespace CrossAttnA5 {

// A5 (Ascend950/DAV_3510) device dispatch helper for CrossAttention.
// enableMaskFlag is always false (no mask input); paged KV cache is always on.
template <class Dtype, class KvLenT, class L1TileShapeT>
CATLASS_DEVICE void CAInferA5DispatchImpl(
    GM_ADDR query, GM_ADDR key, GM_ADDR value, GM_ADDR blockTable, GM_ADDR actualKvLens, GM_ADDR attnOut,
    GM_ADDR tiling)
{
    using namespace Catlass;
    using ArchTag = Arch::Ascend950;
    using ElementQ = Dtype;
    using LayoutTagQ = layout::RowMajor;
    using ElementK = Dtype;
    using LayoutTagK = layout::ColumnMajor;
    using ElementV = Dtype;
    using LayoutTagV = layout::RowMajor;
    using ElementS = float;
    using LayoutTagS = layout::RowMajor;
    using ElementP = Dtype;
    using LayoutTagP = layout::zN;
    using ElementO = Dtype;
    using LayoutTagO = layout::RowMajor;
    using ElementMask = uint8_t;
    using LayoutTagMask = layout::RowMajor;
    using ElementOTmp = float;
    using LayoutTagOTmp = layout::RowMajor;
    // L1TileShape::K must be embedding
    using L1TileShape = L1TileShapeT;
    using L0TileShape = L1TileShape;
    // GEMM Block: Q * K^T (paged KV)
    using DispatchPolicyQK = Gemm::MmadFAIQK<ArchTag, true>;
    using TileCopyQK = Gemm::Tile::PackedTileCopyTlaToUB<
        ArchTag, ElementQ, LayoutTagQ, ElementK, LayoutTagK, ElementS, LayoutTagS, void,
        Gemm::Tile::CopyL0CToUBMode::SPLIT_M>;
    using TileMmadQK = Gemm::Tile::TileMmadTla<ArchTag, ElementQ, typename TileCopyQK::LayoutTagL1A>;
    using BlockMmadQK = Gemm::Block::BlockMmadTla<
        DispatchPolicyQK, L1TileShape, L0TileShape, ElementQ, ElementK, ElementS, void, TileCopyQK, TileMmadQK>;

    // Epilogue Block: online softmax (no attention mask)
    using DispatchPolicySoftmax = Epilogue::EpilogueAscend950FASoftmax<false>;
    using PType = Gemm::GemmType<ElementP, LayoutTagP>;
    using SType = Gemm::GemmType<ElementS, LayoutTagS>;
    using maskType = Gemm::GemmType<ElementMask, LayoutTagMask>;
    using EpilogueOnlineSoftmax =
        Epilogue::Block::BlockEpilogue<DispatchPolicySoftmax, L1TileShape, PType, SType, maskType>;

    // GEMM Block: P * V (paged KV)
    using DispatchPolicyPV = Gemm::MmadFAIPV<ArchTag, true>;
    using TileCopyPV = Gemm::Tile::PackedTileCopyTlaToUB<
        ArchTag, ElementP, LayoutTagP, ElementV, LayoutTagV, ElementOTmp, LayoutTagV, void,
        Gemm::Tile::CopyL0CToUBMode::SPLIT_M>;
    using TileMmadPV = Gemm::Tile::TileMmadTla<ArchTag, ElementP, typename TileCopyPV::LayoutTagL1A>;
    using BlockMmadPV = Gemm::Block::BlockMmadTla<
        DispatchPolicyPV, L1TileShape, L0TileShape, ElementP, ElementV, ElementOTmp, void, TileCopyPV, TileMmadPV>;

    // Epilogue Block: O rescale/update
    using DispatchPolicyRescaleO = Epilogue::EpilogueAscend950FARescaleO;
    using OType = Gemm::GemmType<ElementO, LayoutTagO>;
    using OTmpType = Gemm::GemmType<ElementOTmp, LayoutTagOTmp>;
    using EpilogueRescaleO = Epilogue::Block::BlockEpilogue<DispatchPolicyRescaleO, L1TileShape, OType, OTmpType>;

    using CaKernel = CaA5InferKernel<
        BlockMmadQK, BlockMmadPV, EpilogueOnlineSoftmax, EpilogueRescaleO, true, KvLenT>;
    CaA5KernelParams params{query, key, value, blockTable, actualKvLens, attnOut, tiling};
    CaKernel crossAttnKernel;
    crossAttnKernel(params);
}

// FullLoadA path: Q fully resident in L1 (loaded once per task group),
// L0A/L0B/L0C 2-stage ping-pong overlapping MTE1 (L1->L0) with CUBE.
// PV and epilogues stay identical to the FAI path.
template <class Dtype, class KvLenT, class L1TileShapeT>
CATLASS_DEVICE void CAInferA5DispatchImplFullLoad(
    GM_ADDR query, GM_ADDR key, GM_ADDR value, GM_ADDR blockTable, GM_ADDR actualKvLens, GM_ADDR attnOut,
    GM_ADDR tiling)
{
    using namespace Catlass;
    using ArchTag = Arch::Ascend950;
    using ElementQ = Dtype;
    using LayoutTagQ = layout::RowMajor;
    using ElementK = Dtype;
    using LayoutTagK = layout::ColumnMajor;
    using ElementV = Dtype;
    using LayoutTagV = layout::RowMajor;
    using ElementS = float;
    using LayoutTagS = layout::RowMajor;
    using ElementP = Dtype;
    using LayoutTagP = layout::zN;
    using ElementO = Dtype;
    using LayoutTagO = layout::RowMajor;
    using ElementMask = uint8_t;
    using LayoutTagMask = layout::RowMajor;
    using ElementOTmp = float;
    using LayoutTagOTmp = layout::RowMajor;
    using L1TileShape = L1TileShapeT;
    using L0TileShape = L1TileShape;
    // GEMM Block: Q * K^T via FullLoadA QK block with paged KV
    using TileCopyQK = Gemm::Tile::PackedTileCopyTlaToUB<
        ArchTag, ElementQ, LayoutTagQ, ElementK, LayoutTagK, ElementS, LayoutTagS, void,
        Gemm::Tile::CopyL0CToUBMode::SPLIT_M>;
    using TileMmadQK = Gemm::Tile::TileMmadTla<ArchTag, ElementQ, typename TileCopyQK::LayoutTagL1A>;
    using BlockMmadQKFullLoad =
        Gemm::Block::BlockMmadQKFullLoadT<true, L1TileShape, L0TileShape, ElementQ, ElementK, ElementS, void,
                                          TileCopyQK, TileMmadQK>;

    // Epilogue Block: online softmax (no attention mask)
    using DispatchPolicySoftmax = Epilogue::EpilogueAscend950FASoftmax<false>;
    using PType = Gemm::GemmType<ElementP, LayoutTagP>;
    using SType = Gemm::GemmType<ElementS, LayoutTagS>;
    using maskType = Gemm::GemmType<ElementMask, LayoutTagMask>;
    using EpilogueOnlineSoftmax =
        Epilogue::Block::BlockEpilogue<DispatchPolicySoftmax, L1TileShape, PType, SType, maskType>;

    // GEMM Block: P * V (paged KV, FAI unchanged for first integration)
    using DispatchPolicyPV = Gemm::MmadFAIPV<ArchTag, true>;
    using TileCopyPV = Gemm::Tile::PackedTileCopyTlaToUB<
        ArchTag, ElementP, LayoutTagP, ElementV, LayoutTagV, ElementOTmp, LayoutTagV, void,
        Gemm::Tile::CopyL0CToUBMode::SPLIT_M>;
    using TileMmadPV = Gemm::Tile::TileMmadTla<ArchTag, ElementP, typename TileCopyPV::LayoutTagL1A>;
    using BlockMmadPV = Gemm::Block::BlockMmadTla<
        DispatchPolicyPV, L1TileShape, L0TileShape, ElementP, ElementV, ElementOTmp, void, TileCopyPV, TileMmadPV>;

    // Epilogue Block: O rescale/update
    using DispatchPolicyRescaleO = Epilogue::EpilogueAscend950FARescaleO;
    using OType = Gemm::GemmType<ElementO, LayoutTagO>;
    using OTmpType = Gemm::GemmType<ElementOTmp, LayoutTagOTmp>;
    using EpilogueRescaleO = Epilogue::Block::BlockEpilogue<DispatchPolicyRescaleO, L1TileShape, OType, OTmpType>;

    using CaKernel = CaA5InferKernel<
        BlockMmadQKFullLoad, BlockMmadPV, EpilogueOnlineSoftmax, EpilogueRescaleO, true, KvLenT>;
    CaA5KernelParams params{query, key, value, blockTable, actualKvLens, attnOut, tiling};
    CaKernel crossAttnKernel;
    crossAttnKernel(params);
}

// AIV-2 merged-kv-tile path (tileMode=5): one task covers twice the kv range.
// QK block splits L0B along N (256 -> 2x128), PV block splits along K
// (256 -> 2x128, accumulate), so both stay inside the L0B capacity while
// halving the per-(batch,head) task count and its AIC SCALAR overhead.
// NOTE (blocker): online-softmax epilogue still dispatches on n==128/64/65-127;
// n=256 currently takes no scale/mask branch, so this path must stay gated
// off (tileMode never set to 5) until the epilogue gets a 256 branch.
template <class Dtype, class KvLenT>
CATLASS_DEVICE void CAInferA5DispatchImplNsplit(
    GM_ADDR query, GM_ADDR key, GM_ADDR value, GM_ADDR blockTable, GM_ADDR actualKvLens, GM_ADDR attnOut,
    GM_ADDR tiling)
{
    using namespace Catlass;
    using ArchTag = Arch::Ascend950;
    using ElementQ = Dtype;
    using LayoutTagQ = layout::RowMajor;
    using ElementK = Dtype;
    using LayoutTagK = layout::ColumnMajor;
    using ElementV = Dtype;
    using LayoutTagV = layout::RowMajor;
    using ElementS = float;
    using LayoutTagS = layout::RowMajor;
    using ElementP = Dtype;
    using LayoutTagP = layout::zN;
    using ElementO = Dtype;
    using LayoutTagO = layout::RowMajor;
    using ElementMask = uint8_t;
    using LayoutTagMask = layout::RowMajor;
    using ElementOTmp = float;
    using LayoutTagOTmp = layout::RowMajor;
    using L1TileShape = tla::Shape<tla::_32, tla::_256, tla::_128>;
    using L0TileShape = tla::Shape<tla::_32, tla::_128, tla::_128>;

    using TileCopyQK = Gemm::Tile::PackedTileCopyTlaToUB<
        ArchTag, ElementQ, LayoutTagQ, ElementK, LayoutTagK, ElementS, LayoutTagS, void,
        Gemm::Tile::CopyL0CToUBMode::SPLIT_M>;
    using TileMmadQK = Gemm::Tile::TileMmadTla<ArchTag, ElementQ, typename TileCopyQK::LayoutTagL1A>;
    using BlockMmadQK = CrossAttnA5::CatlassModel::BlockMmadQKNsplit<
        true, L1TileShape, L0TileShape, ElementQ, ElementK, ElementS, TileCopyQK, TileMmadQK>;

    using PType = Gemm::GemmType<ElementP, LayoutTagP>;
    using SType = Gemm::GemmType<ElementS, LayoutTagS>;
    using maskType = Gemm::GemmType<ElementMask, LayoutTagMask>;
    using EpilogueOnlineSoftmax =
        CrossAttnA5::CatlassModel::A5SoftmaxAscend950256Block<L1TileShape, PType, SType, maskType, false, false>;

    using TileCopyPV = Gemm::Tile::PackedTileCopyTlaToUB<
        ArchTag, ElementP, LayoutTagP, ElementV, LayoutTagV, ElementOTmp, LayoutTagV, void,
        Gemm::Tile::CopyL0CToUBMode::SPLIT_M>;
    using TileMmadPV = Gemm::Tile::TileMmadTla<ArchTag, ElementP, typename TileCopyPV::LayoutTagL1A>;
    using BlockMmadPV = CrossAttnA5::CatlassModel::BlockMmadPVKsplit<
        true, L1TileShape, L0TileShape, ElementP, ElementV, ElementOTmp, TileCopyPV, TileMmadPV>;

    using DispatchPolicyRescaleO = Epilogue::EpilogueAscend950FARescaleO;
    using OType = Gemm::GemmType<ElementO, LayoutTagO>;
    using OTmpType = Gemm::GemmType<ElementOTmp, LayoutTagOTmp>;
    using EpilogueRescaleO = Epilogue::Block::BlockEpilogue<DispatchPolicyRescaleO, L1TileShape, OType, OTmpType>;

    using CaKernel = CaA5InferKernel<BlockMmadQK, BlockMmadPV, EpilogueOnlineSoftmax, EpilogueRescaleO, true, KvLenT>;
    CaA5KernelParams params{query, key, value, blockTable, actualKvLens, attnOut, tiling};
    CaKernel crossAttnKernel;
    crossAttnKernel(params);
}
// Runtime selector: host sets inputParamsRegbase.tileMode (0 = 128-tile,
// 1 = small decode tile) so decode shapes (q <= 16) cut the scalar/MTE fixed
// overhead per task.
template <class Dtype, class KvLenT>
CATLASS_DEVICE void CAInferA5Dispatch(
    GM_ADDR query, GM_ADDR key, GM_ADDR value, GM_ADDR blockTable, GM_ADDR actualKvLens, GM_ADDR attnOut,
    GM_ADDR tiling)
{
    auto caTiling = (__gm__ CrossAttnA5::CATilingData*)tiling;
    uint32_t tileMode = caTiling->inputParamsRegbase.tileMode;
    if (tileMode == 5U) {
        CAInferA5DispatchImplNsplit<Dtype, KvLenT>(
            query, key, value, blockTable, actualKvLens, attnOut, tiling);
    } else if (tileMode == 1U) {
        CAInferA5DispatchImpl<Dtype, KvLenT, tla::Shape<tla::_32, tla::_128, tla::_128>>(
            query, key, value, blockTable, actualKvLens, attnOut, tiling);

    } else if (tileMode == 3U) {
        // P1+B: mid tile for 32 < q <= 64. Same task count as the 128 tile
        // (qSeqOuterSize = 1) but half the per-task fixpipe / L0 copy bytes,
        // halving the per-task scalar copy instructions while keeping CUBE
        // output volume (actual m) unchanged. Capacity verified: L1 160KB <
        // 128-tile 256KB in-flight; UB 64KB < 128KB; L0C 32KB < 64KB.
        CAInferA5DispatchImpl<Dtype, KvLenT, tla::Shape<tla::_64, tla::_128, tla::_128>>(
            query, key, value, blockTable, actualKvLens, attnOut, tiling);
    } else {
        CAInferA5DispatchImpl<Dtype, KvLenT, tla::Shape<tla::_128, tla::_128, tla::_128>>(
            query, key, value, blockTable, actualKvLens, attnOut, tiling);
    }
}

} // namespace CrossAttnA5

#endif // XLLM_OPS_CROSS_ATTN_ARCH35_A5_CA_DISPATCH_H
