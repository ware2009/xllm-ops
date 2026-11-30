/**
 * Copyright (c) 2026 The xLLM Authors. All Rights Reserved.
 * Licensed under the Apache License, Version 2.0 (the "License");
 *
 * AIV-2 PV block with L0B/L0A split along K: one 256-deep kv tile is computed
 * by two L0-128 K steps (accumulate across them) so a single task covers
 * twice the kv range. Same ctor/operator signature and CrossCoreWait
 * (MM2_RES_INTRA_EVENT) handoff as the FAI PV block.
 */
#ifndef XLLM_OPS_CROSS_ATTN_ARCH35_CATLASS_MODEL_A5_CA_MM_BLOCK_PV_KSPLIT_H
#define XLLM_OPS_CROSS_ATTN_ARCH35_CATLASS_MODEL_A5_CA_MM_BLOCK_PV_KSPLIT_H

#include "catlass/catlass.hpp"
#include "catlass/arch/arch.hpp"
#include "catlass/arch/resource.hpp"
#include "catlass/coord.hpp"
#include "catlass/gemm/dispatch_policy.hpp"
#include "catlass/gemm/tile/tile_copy.hpp"
#include "catlass/gemm/tile/tile_mmad.hpp"
#include "tla/tensor.hpp"
#include "tla/layout.hpp"

namespace CrossAttnA5::CatlassModel {

template <
    bool PAGED_CACHE_FLAG_, class L1TileShape_, class L0TileShape_, class ElementA_, class ElementB_, class ElementC_,
    class TileCopy_, class TileMmad_>
struct BlockMmadPVKsplit {
    static constexpr bool PAGED_CACHE_FLAG = PAGED_CACHE_FLAG_;
    static constexpr uint32_t STAGES = 2;
    static constexpr uint32_t SYNC_MODE = 4;
    static constexpr uint32_t BLOCK_EVENT_ID = 4;
    static constexpr uint16_t M_ALIGN = 16;
    static constexpr uint32_t MM2_RES_INTRA_EVENT[2] = {7, 8};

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
    using LayoutTagA = typename TileCopy::LayoutTagA;
    using LayoutTagB = typename TileCopy::LayoutTagB;
    using LayoutTagC = typename TileCopy::LayoutTagC;
    using TileMmad = TileMmad_;
    using CopyL1ToL0A = typename TileCopy::CopyL1ToL0A;
    using CopyL1ToL0B = typename TileCopy::CopyL1ToL0B;
    using ElementAccumulator = typename TileCopy::ElementAccumulator;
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
    static_assert(L1_TILE_M == L0_TILE_M, "L1/L0 M mismatch");
    static_assert(L1_TILE_K % L0_TILE_K == 0, "L1 K must be a multiple of L0 K");

    static constexpr uint32_t L1B_TILE_SIZE = L1_TILE_N * L1_TILE_K * sizeof(ElementB);
    static constexpr uint32_t L0A_TILE_SIZE = L0_TILE_M * L0_TILE_K * sizeof(ElementA);
    static constexpr uint32_t L0B_TILE_SIZE = L0_TILE_K * L0_TILE_N * sizeof(ElementB);
    static constexpr uint32_t L0C_TILE_SIZE = L0_TILE_M * L0_TILE_N * sizeof(ElementAccumulator);
    static constexpr uint32_t BLOCK_L1_SIZE = L1B_TILE_SIZE * STAGES;
    static constexpr uint32_t BLOCK_L0C_SIZE = L0C_TILE_SIZE * STAGES;

    static_assert(L0A_TILE_SIZE * STAGES <= ArchTag::L0A_SIZE, "L0A space");
    static_assert(L0B_TILE_SIZE * STAGES <= ArchTag::L0B_SIZE, "L0B space");
    static_assert(L1B_TILE_SIZE * STAGES <= ArchTag::L1_SIZE, "L1B space");

    CATLASS_DEVICE
    BlockMmadPVKsplit(Arch::Resource<ArchTag>& resource, uint32_t& l1BufAddrStart, uint32_t& l0CBufAddrStart)
    {
        uint32_t l1BOffset = l1BufAddrStart;
        uint32_t l0COffset = l0CBufAddrStart;
        for (uint32_t i = 0; i < STAGES; i++) {
            l1BTensorList_[i] = resource.l1Buf.template GetBufferByByte<ElementB>(l1BOffset + L1B_TILE_SIZE * i);
            l0ATensorList_[i] = resource.l0ABuf.template GetBufferByByte<ElementA>(L0A_TILE_SIZE * i);
            l0BTensorList_[i] = resource.l0BBuf.template GetBufferByByte<ElementB>(L0B_TILE_SIZE * i);
            l0CTensorList_[i] =
                resource.l0CBuf.template GetBufferByByte<ElementAccumulator>(l0COffset + L0C_TILE_SIZE * i);
            l1BEventList_[i] = BLOCK_EVENT_ID + i + STAGES;
            l0AEventList_[i] = i;
            l0BEventList_[i] = i + STAGES;
            l0CEventList_[i] = BLOCK_EVENT_ID + i;
            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(l1BEventList_[i]);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(l0AEventList_[i]);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(l0BEventList_[i]);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(l0CEventList_[i]);
        }
        l1BufAddrStart += BLOCK_L1_SIZE;
        l0CBufAddrStart += BLOCK_L0C_SIZE;
    }

    CATLASS_DEVICE
    ~BlockMmadPVKsplit()
    {
        for (uint32_t i = 0; i < STAGES; i++) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(l1BEventList_[i]);
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(l0AEventList_[i]);
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(l0BEventList_[i]);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(l0CEventList_[i]);
        }
    }

public:
    template <class TensorA, class TensorB, class TensorC, class Shape>
    CATLASS_DEVICE void operator()(
        TensorA& tensorA, TensorB& tensorB, TensorC& tensorC, AscendC::GlobalTensor<int32_t>& blockTable,
        Shape& actualShape, int64_t taskId, int32_t blockSize)
    {
        int32_t blockM = tla::get<0>(actualShape);
        int32_t blockN = tla::get<1>(actualShape);
        int32_t blockK = tla::get<2>(actualShape);

        // V (B, paged) to L1: full K=256 gather per L1 tile.
        auto layoutBInL1 = tla::MakeLayout<ElementB, typename TileCopy::LayoutTagL1B>(blockK, blockN);
        auto tensorL1B = tla::MakeTensor(l1BTensorList_[l1BListId_], layoutBInL1, Arch::PositionL1{});
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(l1BEventList_[l1BListId_]);
        CopyInL1B(tensorL1B, tensorB, blockTable, blockK, blockN, blockSize);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(l1BEventList_[l1BListId_]);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(l1BEventList_[l1BListId_]);

        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(l0CEventList_[l0CListId_]);
        auto layoutInL0C = tla::MakeLayoutL0C(blockM, blockN);
        auto tensorL0C = tla::MakeTensor(l0CTensorList_[l0CListId_], layoutInL0C, Arch::PositionL0C{});

        uint32_t nLoops = (blockN + L0_TILE_N - 1) / L0_TILE_N;
        uint32_t tailSize = blockN % L0_TILE_N;
        uint32_t tailN = tailSize ? tailSize : L0_TILE_N;

        uint32_t kLoops = (blockK + L0_TILE_K - 1) / L0_TILE_K;
        uint32_t tailK = blockK % L0_TILE_K;
        uint32_t tailKv = tailK ? tailK : L0_TILE_K;

        uint32_t tileM = (blockM == 1 ? M_ALIGN : static_cast<uint32_t>(blockM));
        for (uint32_t nIdx = 0; nIdx < nLoops; nIdx++) {
            uint32_t tileN = (nIdx == (nLoops - 1)) ? tailN : L0_TILE_N;

            // Inner K loop: L0A (P slice) and L0B (V slice) get one L0_TILE_K
            // row band at a time; mmad accumulates into the same L0C tile.
            for (uint32_t kIdx = 0; kIdx < kLoops; kIdx++) {
                uint32_t tileK = (kIdx == (kLoops - 1)) ? tailKv : L0_TILE_K;

                auto layoutAInL0 = tla::MakeLayout<ElementA, typename TileCopy::LayoutTagL0A>(blockM, tileK);
                auto tensorL0A = tla::MakeTensor(l0ATensorList_[l0AListId_], layoutAInL0, Arch::PositionL0A{});
                auto tensorL1TileA =
                    GetTile(tensorA, tla::MakeCoord(0, kIdx * L0_TILE_K), tla::MakeShape(blockM, tileK));
                AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(l0AEventList_[l0AListId_]);
                copyL1ToL0A(tensorL0A, tensorL1TileA);

                auto layoutBInL0 = tla::MakeLayout<ElementB, typename TileCopy::LayoutTagL0B>(tileK, tileN);
                auto tensorL0B = tla::MakeTensor(l0BTensorList_[l0BListId_], layoutBInL0, Arch::PositionL0B{});
                auto tensorL1TileB =
                    GetTile(tensorL1B, tla::MakeCoord(kIdx * L0_TILE_K, nIdx * L0_TILE_N), tla::MakeShape(tileK, tileN));
                AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(l0BEventList_[l0BListId_]);
                copyL1ToL0B(tensorL0B, tensorL1TileB);

                AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(l0CEventList_[l0CListId_]);
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(l0CEventList_[l0CListId_]);

                bool initC = (nIdx == 0 && kIdx == 0);
                auto tensorTileL0C =
                    GetTile(tensorL0C, tla::MakeCoord(0, nIdx * L0_TILE_N), tla::MakeShape(tileM, tileN));
                tileMmad(tensorTileL0C, tensorL0A, tensorL0B, tileM, tileN, tileK, initC);

                AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(l0AEventList_[l0AListId_]);
                AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(l0BEventList_[l0BListId_]);
                l0AListId_ = (l0AListId_ + 1 < STAGES) ? (l0AListId_ + 1) : 0;
                l0BListId_ = (l0BListId_ + 1 < STAGES) ? (l0BListId_ + 1) : 0;
            }
        }

        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(l1BEventList_[l1BListId_]);
        l1BListId_ = (l1BListId_ + 1 < STAGES) ? (l1BListId_ + 1) : 0;

        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(l0CEventList_[l0CListId_]);
        AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(l0CEventList_[l0CListId_]);
        AscendC::CrossCoreWaitFlag<SYNC_MODE, PIPE_FIX>(MM2_RES_INTRA_EVENT[taskId & 1]);
        AscendC::CrossCoreWaitFlag<SYNC_MODE, PIPE_FIX>(16 + MM2_RES_INTRA_EVENT[taskId & 1]);

        using CopyL0CToDst = typename TileCopy::template CopyL0CToDst<TensorC>;
        CopyL0CToDst copyL0CToDst;
        copyL0CToDst(tensorC, tensorL0C);

        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(l0CEventList_[l0CListId_]);
        l0CListId_ = (l0CListId_ + 1 < STAGES) ? (l0CListId_ + 1) : 0;
    }


    // C2 hook no-op: this block does not implement cross-task L1B prefetch
    // (kernel calls it only when inputParamsRegbase.kvPrefetchEn != 0, which
    // is never set for the merged-tile path).
    template <class TensorB>
    CATLASS_DEVICE void PrefetchL1B(
        TensorB& tensorB, AscendC::GlobalTensor<int32_t> blockTable, int32_t copyN, int32_t blockSize)
    {}

private:
    template <class TensorL1B, class TensorB>
    CATLASS_DEVICE void CopyInL1B(
        TensorL1B& tensorL1B, TensorB& tensorB, AscendC::GlobalTensor<int32_t>& blockTable, int32_t tileK,
        int32_t tileN, int32_t blockSize)
    {
        using CopyGmToL1B = typename TileCopy::template CopyGmToL1B<TensorB>;
        CopyGmToL1B copyGmToL1B;
        if constexpr (PAGED_CACHE_FLAG_) {
            int32_t copyRowCnt = 0;
            int32_t blockLoops = (tileK + blockSize - 1) / blockSize;
            for (int32_t blockIdx = 0; blockIdx < blockLoops; ++blockIdx) {
                int32_t curCopyRow = blockIdx == blockLoops - 1 ? tileK - copyRowCnt : blockSize;
                int32_t idInBlockTable = blockTable.GetValue(blockIdx);
                auto tensorL1TileB =
                    GetTile(tensorL1B, tla::MakeCoord(copyRowCnt, 0), tla::MakeShape(curCopyRow, tileN));
                auto tensorTileB = GetTile(
                    tensorB, tla::MakeCoord(idInBlockTable * blockSize, 0), tla::MakeShape(curCopyRow, tileN));
                copyGmToL1B(tensorL1TileB, tensorTileB);
                copyRowCnt += curCopyRow;
            }
        } else {
            auto tensorTileB = GetTile(tensorB, tla::MakeCoord(0, 0), tla::MakeShape(tileK, tileN));
            copyGmToL1B(tensorL1B, tensorTileB);
        }
    }

    AscendC::LocalTensor<ElementB> l1BTensorList_[STAGES];
    AscendC::LocalTensor<ElementA> l0ATensorList_[STAGES];
    AscendC::LocalTensor<ElementB> l0BTensorList_[STAGES];
    AscendC::LocalTensor<ElementAccumulator> l0CTensorList_[STAGES];
    int32_t l1BEventList_[STAGES];
    int32_t l0AEventList_[STAGES];
    int32_t l0BEventList_[STAGES];
    int32_t l0CEventList_[STAGES];
    uint32_t l1BListId_{0};
    uint32_t l0AListId_{0};
    uint32_t l0BListId_{0};
    uint32_t l0CListId_{0};
    CopyL1ToL0A copyL1ToL0A;
    CopyL1ToL0B copyL1ToL0B;
    TileMmad tileMmad;
};

} // namespace CrossAttnA5::CatlassModel

#endif // XLLM_OPS_CROSS_ATTN_ARCH35_CATLASS_MODEL_A5_CA_MM_BLOCK_PV_KSPLIT_H
