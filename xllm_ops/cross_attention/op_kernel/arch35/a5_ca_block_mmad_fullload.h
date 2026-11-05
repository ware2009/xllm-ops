/**
 * Copyright (c) 2026 The xLLM Authors. All Rights Reserved.
 * Licensed under the Apache License, Version 2.0 (the "License");
 *
 * A5 cross_attention FullLoadA-style mmad block with paged KV support.
 * Forked from catlass block_mmad_pingpong_full_loadA_ascend950_tla.hpp.
 * Implemented as a plain class template (not a BlockMmadTla partial
 * specialization) exposing the same interface the FAI kernel expects:
 * ArchTag, L1TileShape, Element and LayoutTag aliases, ctor
 * (resource, l1BufAddrStart, l0CBufAddrStart) and
 * operator()(A, B, C, blockTable, actualShape, taskId, blockSize, needLoadL1).
 *  - B (K) is gathered from the paged GM cache via blockTable (per L1B stage).
 *  - L1B layout follows the FAI QK block: (K, N) = (embed rows, kv cols).
 *  - L1A (Q) is fully resident: loaded once per task group (needLoadL1),
 *    reused afterwards (GM re-fetch of Q is skipped for later kv tasks).
 *  - L0A/L0B/L0C are 2-stage ping-pong to overlap MTE1 (L1->L0) with CUBE,
 *    unlike the FAI block where L1->L0 and mmad are strictly serialized.
 *  - L0C result goes to UB through the SPLIT_M fixpipe of TileCopy
 *    (dualDstCtl=1) so the AIC<->AIV pipeline is preserved, then waits on
 *    the AIV consumer via CrossCoreWaitFlag(MM1_RES_INTRA_EVENT) like FAI.
 */
#ifndef XLLM_OPS_CROSS_ATTN_ARCH35_A5_CA_BLOCK_MMAD_FULLLOAD_H
#define XLLM_OPS_CROSS_ATTN_ARCH35_A5_CA_BLOCK_MMAD_FULLLOAD_H

#include "catlass/catlass.hpp"
#include "catlass/arch/arch.hpp"
#include "catlass/arch/resource.hpp"
#include "catlass/coord.hpp"
#include "catlass/gemm/dispatch_policy.hpp"
#include "catlass/gemm/tile/tile_copy.hpp"
#include "catlass/gemm/tile/tile_mmad.hpp"
#include "tla/tensor.hpp"
#include "tla/layout.hpp"

namespace Catlass::Gemm::Block {

template <
    bool PAGED_CACHE_FLAG_, class L1TileShape_, class L0TileShape_, class ElementA_, class ElementB_, class ElementC_,
    class ElementBias_, class TileCopy_, class TileMmad_>
struct BlockMmadQKFullLoadT {
    static constexpr bool PAGED_CACHE_FLAG = PAGED_CACHE_FLAG_;
    static constexpr uint32_t L1A_STAGES = 1;
    static constexpr uint32_t L1B_STAGES = 2;
    static constexpr uint32_t L0A_STAGES = 2;
    static constexpr uint32_t L0B_STAGES = 2;
    static constexpr uint32_t L0C_STAGES = 2;
    static constexpr uint32_t SYNC_MODE = 4;
    static constexpr uint32_t BLOCK_EVENT_ID = 0;
    static constexpr uint32_t MM1_RES_INTRA_EVENT[2] = {9, 10};

    static_assert(std::is_same_v<ElementBias_, void>, "FullLoadA QK block requires ElementBias = void");

    using ArchTag = Arch::Ascend950;
    using TileCopy = TileCopy_;
    using L1TileShape = L1TileShape_;
    using L0TileShape = L0TileShape_;
    using ElementA = ElementA_;
    using LayoutA = typename TileCopy::LayoutA;
    using ElementB = ElementB_;
    using LayoutB = typename TileCopy::LayoutB;
    using ElementC = ElementC_;
    using LayoutC = typename TileCopy::LayoutC;
    using TileMmad = TileMmad_;
    using CopyL1ToL0A = typename TileCopy::CopyL1ToL0A;
    using CopyL1ToL0B = typename TileCopy::CopyL1ToL0B;
    using ElementAccumulator = typename TileCopy::ElementAccumulator;
    using LayoutTagA = typename TileCopy::LayoutTagA;
    using LayoutTagB = typename TileCopy::LayoutTagB;
    using LayoutTagC = typename TileCopy::LayoutTagC;
    using LayoutTagL1A = typename TileCopy::LayoutTagL1A;
    using LayoutTagL1B = typename TileCopy::LayoutTagL1B;
    using LayoutTagL0A = typename TileCopy::LayoutTagL0A;
    using LayoutTagL0B = typename TileCopy::LayoutTagL0B;

    static constexpr uint32_t L1_TILE_M = tla::get<0>(L1TileShape{});
    static constexpr uint32_t L1_TILE_N = tla::get<1>(L1TileShape{});
    static constexpr uint32_t L1_TILE_K = tla::get<2>(L1TileShape{});
    static constexpr uint32_t L0_TILE_M = tla::get<0>(L0TileShape{});
    static constexpr uint32_t L0_TILE_N = tla::get<1>(L0TileShape{});
    static constexpr uint32_t L0_TILE_K = tla::get<2>(L0TileShape{});

    static constexpr uint32_t L1A_TILE_SIZE = L1_TILE_M * L1_TILE_K * sizeof(ElementA);
    static constexpr uint32_t L1B_TILE_SIZE = L1_TILE_N * L1_TILE_K * sizeof(ElementB);
    static constexpr uint32_t L0A_TILE_SIZE = L0_TILE_M * L0_TILE_K * sizeof(ElementA);
    static constexpr uint32_t L0B_TILE_SIZE = L0_TILE_K * L0_TILE_N * sizeof(ElementB);
    static constexpr uint32_t L0C_TILE_SIZE = L0_TILE_M * L0_TILE_N * sizeof(ElementAccumulator);

    static_assert(L0A_TILE_SIZE * L0A_STAGES <= ArchTag::L0A_SIZE, "L0TileShape exceeding the L0A space!");
    static_assert(L0B_TILE_SIZE * L0B_STAGES <= ArchTag::L0B_SIZE, "L0TileShape exceeding the L0B space!");
    static_assert(L0C_TILE_SIZE * L0C_STAGES <= ArchTag::L0C_SIZE, "L0TileShape exceeding the L0C space!");
    static_assert(L1_TILE_M == L0_TILE_M, "L1/L0 m mismatch not supported");

    CATLASS_DEVICE
    BlockMmadQKFullLoadT(Arch::Resource<ArchTag>& resource, uint32_t& l1BufAddrStart, uint32_t& l0CBufAddrStart)
    {
        uint32_t l1AOffset = l1BufAddrStart;
        uint32_t l1BOffset = l1BufAddrStart + L1A_TILE_SIZE;
        uint32_t l0COffset = l0CBufAddrStart;
        for (uint32_t i = 0; i < L1B_STAGES; i++) {
            l1BTensorList[i] = resource.l1Buf.template GetBufferByByte<ElementB>(l1BOffset + L1B_TILE_SIZE * i);
            l1BEventList[i] = BLOCK_EVENT_ID + i + L1A_STAGES;
            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(l1BEventList[i]);
        }
        l1ATensorList[0] = resource.l1Buf.template GetBufferByByte<ElementA>(l1AOffset);
        l1AEventList[0] = BLOCK_EVENT_ID;
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(l1AEventList[0]);
        for (uint32_t i = 0; i < L0A_STAGES; i++) {
            l0ATensorList[i] = resource.l0ABuf.template GetBufferByByte<ElementA>(L0A_TILE_SIZE * i);
            l0AEventList[i] = i;
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(l0AEventList[i]);
        }
        for (uint32_t i = 0; i < L0B_STAGES; i++) {
            l0BTensorList[i] = resource.l0BBuf.template GetBufferByByte<ElementB>(L0B_TILE_SIZE * i);
            l0BEventList[i] = i + L0A_STAGES;
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(l0BEventList[i]);
        }
        for (uint32_t i = 0; i < L0C_STAGES; i++) {
            l0CTensorList[i] =
                resource.l0CBuf.template GetBufferByByte<ElementAccumulator>(l0COffset + L0C_TILE_SIZE * i);
            l0CEventList[i] = i;
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(l0CEventList[i]);
        }
        l1BufAddrStart += L1A_TILE_SIZE * L1A_STAGES + L1B_TILE_SIZE * L1B_STAGES;
        l0CBufAddrStart += L0C_TILE_SIZE * L0C_STAGES;
    }

    CATLASS_DEVICE
    ~BlockMmadQKFullLoadT()
    {
        for (uint32_t i = 0; i < L1B_STAGES; i++) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(l1BEventList[i]);
        }
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(l1AEventList[0]);
        for (uint32_t i = 0; i < L0A_STAGES; i++) {
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(l0AEventList[i]);
        }
        for (uint32_t i = 0; i < L0B_STAGES; i++) {
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(l0BEventList[i]);
        }
        for (uint32_t i = 0; i < L0C_STAGES; i++) {
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(l0CEventList[i]);
        }
    }

    // paged gather of one L1B tile (K rows x N cols) from the GM paged cache.
    // L1B layout is (K, N): rows = embed, cols = kv seq (same as FAI QK block).
    template <class TensorL1B, class TensorB>
    CATLASS_DEVICE void CopyInL1B(
        TensorL1B& tensorL1B, TensorB& tensorB, AscendC::GlobalTensor<int32_t>& blockTable, int32_t tileK,
        int32_t tileN, int32_t blockSize)
    {
        using CopyGmToL1B = typename TileCopy::template CopyGmToL1B<TensorB>;
        CopyGmToL1B copyGmToL1B;
        if constexpr (PAGED_CACHE_FLAG_) {
            int32_t copyColCnt = 0;
            int32_t blockLoops = (tileN + blockSize - 1) / blockSize;
            for (int32_t blockIdx = 0; blockIdx < blockLoops; ++blockIdx) {
                int32_t curCopyCol = blockIdx == blockLoops - 1 ? tileN - copyColCnt : blockSize;
                int32_t idInBlockTable = blockTable.GetValue(blockIdx);
                auto tensorL1TileB =
                    GetTile(tensorL1B, tla::MakeCoord(0, copyColCnt), tla::MakeShape(tileK, curCopyCol));
                auto tensorTileB = GetTile(
                    tensorB, tla::MakeCoord(0, idInBlockTable * blockSize), tla::MakeShape(tileK, curCopyCol));
                copyGmToL1B(tensorL1TileB, tensorTileB);
                copyColCnt += curCopyCol;
            }
        } else {
            auto tensorTileB = GetTile(tensorB, tla::MakeCoord(0, 0), tla::MakeShape(tileK, tileN));
            copyGmToL1B(tensorL1B, tensorTileB);
        }
    }

    template <class TensorA, class TensorB, class TensorC, class Shape>
    CATLASS_DEVICE void operator()(
        TensorA& tensorA, TensorB& tensorB, TensorC& tensorC, AscendC::GlobalTensor<int32_t>& blockTable,
        Shape const& actualShape, int64_t taskId, int32_t blockSize, bool needLoadL1, bool isLastLoop = false)
    {
        using CopyGmToL1A = typename TileCopy::template CopyGmToL1A<TensorA>;
        using CopyL0CToDst = typename TileCopy::template CopyL0CToDst<TensorC>;
        CopyGmToL1A copyGmToL1A;
        CopyL0CToDst copyL0CToDst;

        int32_t mBlockActual = tla::get<0>(actualShape);
        int32_t nBlockActual = tla::get<1>(actualShape);
        int32_t kBlockActual = tla::get<2>(actualShape);

        int32_t mL1Actual = mBlockActual;
        int32_t nL1Actual = nBlockActual;
        int32_t kL1Actual = (kBlockActual < (int32_t)L1_TILE_K) ? kBlockActual : (int32_t)L1_TILE_K;

        auto layoutInL0C = tla::MakeLayoutL0C(mL1Actual, nL1Actual);
        auto tensorL0C = tla::MakeTensor(l0CTensorList[l0CListId], layoutInL0C, Arch::PositionL0C{});

        // Load Q fully into L1 once per task group; stays resident afterwards.
        auto L1A_LAYOUT = tla::MakeLayout<ElementA, LayoutTagL1A>(tla::Int<L1_TILE_M>{}, tla::Int<L1_TILE_K>{});
        if (needLoadL1) {
            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(l1AEventList[0]);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(l1AEventList[0]);
            auto tensorL1A = tla::MakeTensor(l1ATensorList[0], L1A_LAYOUT, Arch::PositionL1{});
            auto tensorTileA = GetTile(tensorA, tla::MakeCoord(0, 0), tla::MakeShape(mL1Actual, kL1Actual));
            copyGmToL1A(tensorL1A, tensorTileA);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(l1AEventList[0]);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(l1AEventList[0]);
        }

        // Load K (paged) into the current L1B stage.
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(l1BEventList[l1BListId]);
        {
            auto tensorL1B = tla::MakeTensor(l1BTensorList[l1BListId], L1B_LAYOUT_C, Arch::PositionL1{});
            CopyInL1B(tensorL1B, tensorB, blockTable, kL1Actual, nL1Actual, blockSize);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(l1BEventList[l1BListId]);

        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(l0CEventList[l0CListId]);

        uint32_t mL0Loop = CeilDiv<L0_TILE_M>(mL1Actual);
        uint32_t nL0Loop = CeilDiv<L0_TILE_N>(nL1Actual);
        uint32_t kL0Loop = CeilDiv<L0_TILE_K>(kL1Actual);
        for (uint32_t mL0Idx = 0; mL0Idx < mL0Loop; mL0Idx++) {
            uint32_t mL0Actual = (mL0Idx < mL0Loop - 1) ? L0_TILE_M : (mL1Actual - mL0Idx * L0_TILE_M);
            for (uint32_t kL0Idx = 0; kL0Idx < kL0Loop; kL0Idx++) {
                uint32_t kL0Actual = (kL0Idx < kL0Loop - 1) ? L0_TILE_K : (kL1Actual - kL0Idx * L0_TILE_K);
                auto l0ATile = l0ATensorList[l0AListId];
                auto layoutAInL0 = tla::MakeLayout<ElementA, LayoutTagL0A>(mL0Actual, kL0Actual);
                auto tensorL0A = tla::MakeTensor(l0ATile, layoutAInL0, Arch::PositionL0A{});
                auto tensorL1A = tla::MakeTensor(l1ATensorList[0], L1A_LAYOUT, Arch::PositionL1{});
                auto tensorTileL1A = GetTile(
                    tensorL1A, tla::MakeCoord(mL0Idx * L0_TILE_M, kL0Idx * L0_TILE_K),
                    tla::MakeShape(mL0Actual, kL0Actual));
                AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(l0AEventList[l0AListId]);
                copyL1ToL0A(tensorL0A, tensorTileL1A);

                bool initC = (kL0Idx == 0);
                for (uint32_t nL0Idx = 0; nL0Idx < nL0Loop; nL0Idx++) {
                    uint32_t nL0Actual = (nL0Idx < nL0Loop - 1) ? L0_TILE_N : (nL1Actual - nL0Idx * L0_TILE_N);
                    auto l0BTile = l0BTensorList[l0BListId];
                    auto layoutBInL0 = tla::MakeLayout<ElementB, LayoutTagL0B>(kL0Actual, nL0Actual);
                    auto tensorL0B = tla::MakeTensor(l0BTile, layoutBInL0, Arch::PositionL0B{});
                    auto tensorL1B = tla::MakeTensor(l1BTensorList[l1BListId], L1B_LAYOUT_C, Arch::PositionL1{});
                    auto tensorTileL1B = GetTile(
                        tensorL1B, tla::MakeCoord(kL0Idx * L0_TILE_K, nL0Idx * L0_TILE_N),
                        tla::MakeShape(kL0Actual, nL0Actual));
                    AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(l0BEventList[l0BListId]);
                    if ((kL0Idx == 0) && (nL0Idx == 0)) {
                        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(l1BEventList[l1BListId]);
                    }
                    copyL1ToL0B(tensorL0B, tensorTileL1B);
                    if ((kL0Idx == kL0Loop - 1) && (nL0Idx == nL0Loop - 1)) {
                        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(l1BEventList[l1BListId]);
                    }
                    AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(l0CEventList[l0CListId]);
                    auto tensorTileL0C = GetTile(
                        tensorL0C, tla::MakeCoord(mL0Idx * L0_TILE_M, nL0Idx * L0_TILE_N),
                        tla::MakeShape(mL0Actual, nL0Actual));
                    AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(l0CEventList[l0CListId]);
                    tileMmad(tensorTileL0C, tensorL0A, tensorL0B, mL0Actual, nL0Actual, kL0Actual, initC);
                    AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(l0BEventList[l0BListId]);
                    l0BListId = (l0BListId + 1 < L0B_STAGES) ? (l0BListId + 1) : 0;
                }
                AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(l0AEventList[l0AListId]);
                l0AListId = (l0AListId + 1 < L0A_STAGES) ? (l0AListId + 1) : 0;
            }
        }

        // L0C -> UB through SPLIT_M fixpipe, waiting on the AIV consumer like FAI.
        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(l0CEventList[l0CListId]);
        AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(l0CEventList[l0CListId]);
        AscendC::CrossCoreWaitFlag<SYNC_MODE, PIPE_FIX>(MM1_RES_INTRA_EVENT[taskId & 1]);
        AscendC::CrossCoreWaitFlag<SYNC_MODE, PIPE_FIX>(16 + MM1_RES_INTRA_EVENT[taskId & 1]);
        copyL0CToDst(tensorC, tensorL0C);
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(l0CEventList[l0CListId]);
        l0CListId = (l0CListId + 1 < L0C_STAGES) ? (l0CListId + 1) : 0;
        l1BListId = (l1BListId + 1 < L1B_STAGES) ? (l1BListId + 1) : 0;
    }

private:
    // L1B layout is (K, N): rows = L1_TILE_K (embed), cols = L1_TILE_N (kv).
    static constexpr auto L1B_LAYOUT_C =
        tla::MakeLayout<ElementB, LayoutTagL1B>(tla::Int<L1_TILE_K>{}, tla::Int<L1_TILE_N>{});

    AscendC::LocalTensor<ElementA> l1ATensorList[L1A_STAGES];
    AscendC::LocalTensor<ElementB> l1BTensorList[L1B_STAGES];
    AscendC::LocalTensor<ElementA> l0ATensorList[L0A_STAGES];
    AscendC::LocalTensor<ElementB> l0BTensorList[L0B_STAGES];
    AscendC::LocalTensor<ElementAccumulator> l0CTensorList[L0C_STAGES];
    int32_t l1AEventList[L1A_STAGES];
    int32_t l1BEventList[L1B_STAGES];
    int32_t l0AEventList[L0A_STAGES];
    int32_t l0BEventList[L0B_STAGES];
    int32_t l0CEventList[L0C_STAGES];
    uint32_t l1BListId{0};
    uint32_t l0AListId{0};
    uint32_t l0BListId{0};
    uint32_t l0CListId{0};
    TileMmad tileMmad;
    CopyL1ToL0A copyL1ToL0A;
    CopyL1ToL0B copyL1ToL0B;
};

} // namespace Catlass::Gemm::Block

#endif // XLLM_OPS_CROSS_ATTN_ARCH35_A5_CA_BLOCK_MMAD_FULLLOAD_H