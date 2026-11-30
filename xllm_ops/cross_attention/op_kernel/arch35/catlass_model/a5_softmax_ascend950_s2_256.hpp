/**
 * Copyright (c) 2026 The xLLM Authors. All Rights Reserved.
 * Licensed under the Apache License, Version 2.0 (the "License");
 *
 * A5 (Ascend950) online-softmax epilogue for the merged-kv-tile path
 * (L1 S2 = 256): two-pass, half-aware driver. Forked from catlass
 * block_epilogue_fa_softmax_ascend950.hpp; namespace-level MicroAPI
 * helpers are defined before the class so unqualified member calls resolve.
 */
#ifndef XLLM_OPS_CROSS_ATTN_ARCH35_CATLASS_MODEL_A5_SOFTMAX_S2_256_H
#define XLLM_OPS_CROSS_ATTN_ARCH35_CATLASS_MODEL_A5_SOFTMAX_S2_256_H

#include "catlass/catlass.hpp"
#include "catlass/arch/cross_core_sync.hpp"
#include "catlass/arch/resource.hpp"
#include "catlass/epilogue/dispatch_policy.hpp"
#include "tla/tensor.hpp"
#include "tla/layout.hpp"

namespace CrossAttnA5::CatlassModel {

constexpr uint16_t FLOAT_REP_SIZE_CA = 64;   // MicroAPI vector rep (32B = 64 fp16/bf16)
constexpr uint16_t DOUBLE_FLOAT_REP_SIZE_CA = 128;
constexpr float MIN_VALUE_CA = -3e38f;
constexpr uint32_t REPEAT_STRIDE_CA = 1;

// ---- half-aware (S2_HALF=128-wide, row stride S2_BASE_SIZE=256) helpers ----
template <typename ElementS>
CATLASS_DEVICE_SIMD_VF void ComputeMaskandScaleHalf(
    __ubuf__ ElementS* srcBase, uint32_t colOff, __ubuf__ ElementS* newMaxUb, uint32_t tailN_, uint16_t m, ElementS dScale)
{
    using namespace AscendC::MicroAPI;
    RegTensor<float> minVreg;
    RegTensor<float> srcVreg0;
    RegTensor<float> srcVreg1;
    RegTensor<float> maxVreg;
    RegTensor<float> maxTmpVreg;
    UnalignReg maxUreg;
    MaskReg pregFull = CreateMask<float, MaskPattern::ALL>();
        MaskReg pregFull16 = CreateMask<uint16_t, MaskPattern::ALL>();
    uint32_t tailLo = (tailN_ < FLOAT_REP_SIZE_CA) ? tailN_ : FLOAT_REP_SIZE_CA;
    uint32_t tailHi = (tailN_ > FLOAT_REP_SIZE_CA) ? (tailN_ - FLOAT_REP_SIZE_CA) : 0;
    MaskReg pregTailLo = UpdateMask<uint32_t>(tailLo);
    MaskReg pregTailHi = UpdateMask<uint32_t>(tailHi);
    Duplicate(minVreg, MIN_VALUE_CA);
    for (uint16_t i = 0; i < m; ++i) {
        const uint32_t rowBase = colOff + static_cast<uint32_t>(i) * 256U;
        LoadAlign(srcVreg0, srcBase + rowBase);
        Muls(srcVreg0, srcVreg0, dScale, pregTailLo);
        LoadAlign(srcVreg1, srcBase + rowBase + FLOAT_REP_SIZE_CA);
        Muls(srcVreg1, srcVreg1, dScale, pregTailHi);
        Select(srcVreg1, minVreg, srcVreg1, pregTailHi);
        StoreAlign<float, StoreDist::DIST_NORM_B32>(srcBase + rowBase, srcVreg0, pregTailLo);
        StoreAlign<float, StoreDist::DIST_NORM_B32>(srcBase + rowBase + FLOAT_REP_SIZE_CA, srcVreg1, pregFull);
        Max(maxTmpVreg, srcVreg0, srcVreg1, pregFull);
        ReduceMax(maxVreg, maxTmpVreg, pregFull);
        StoreUnAlign<float, PostLiteral::POST_MODE_UPDATE>(newMaxUb, maxVreg, maxUreg, 1);
    }
    StoreUnAlignPost(newMaxUb, maxUreg, 0);
}

template <typename ElementP, typename ElementS>
CATLASS_DEVICE_SIMD_VF void ComputeExpSubSumHalf(
    __ubuf__ ElementP* expUb, __ubuf__ ElementS* srcBase, uint32_t colOff, __ubuf__ ElementS* nowMaxUb,
    __ubuf__ ElementS* expSumUb, uint16_t m, uint32_t blockStride, uint32_t tailN_)
{
    using namespace AscendC::MicroAPI;
    constexpr static CastTrait castTraitZero = {
        RegLayout::ZERO,
        SatMode::SAT,
        MaskMergeMode::ZEROING,
        AscendC::RoundMode::CAST_ROUND,
    };
    constexpr static CastTrait castTraitOne = {
        RegLayout::ONE,
        SatMode::SAT,
        MaskMergeMode::ZEROING,
        AscendC::RoundMode::CAST_ROUND,
    };
    RegTensor<float> srcVreg0;
    RegTensor<float> srcVreg1;
    RegTensor<float> expVreg;
    RegTensor<float> expVreg0;
    RegTensor<float> expVreg1;
    RegTensor<float> expSumVreg;
    RegTensor<float> maxVreg;
    RegTensor<ElementP> expDstVreg0;
    RegTensor<ElementP> expDstVreg1;
    RegTensor<ElementP> expDstVreg;
    UnalignReg expSumUreg;

    MaskReg pregFull = CreateMask<float, MaskPattern::ALL>();
    MaskReg pregFull8 = CreateMask<uint8_t, MaskPattern::ALL>();
    MaskReg pregFull16 = CreateMask<uint16_t, MaskPattern::ALL>();
    MaskReg pregHalf8 = CreateMask<uint8_t, MaskPattern::H>();
    uint32_t tailLo = (tailN_ < FLOAT_REP_SIZE_CA) ? tailN_ : FLOAT_REP_SIZE_CA;
    uint32_t tailHi = (tailN_ > FLOAT_REP_SIZE_CA) ? (tailN_ - FLOAT_REP_SIZE_CA) : 0;
    MaskReg pregTailLo = UpdateMask<float>(tailLo);
    MaskReg pregTailHi = UpdateMask<float>(tailHi);
    for (uint16_t i = 0; i < m; ++i) {
        LoadAlign<float, LoadDist::DIST_BRC_B32>(maxVreg, nowMaxUb + i);
        const uint32_t rowBase = colOff + static_cast<uint32_t>(i) * 256U;
        LoadAlign<ElementS, LoadDist::DIST_DINTLV_B32>(srcVreg0, srcVreg1, srcBase + rowBase);
        ExpSub(expVreg0, srcVreg0, maxVreg, pregFull);
        ExpSub(expVreg1, srcVreg1, maxVreg, pregFull);
        Add(expVreg, expVreg0, expVreg1, pregFull);
        Cast<ElementP, ElementS, castTraitZero>(expDstVreg0, expVreg0, pregFull);
        Cast<ElementP, ElementS, castTraitOne>(expDstVreg1, expVreg1, pregFull);
        Or((RegTensor<uint16_t>&)expDstVreg, (RegTensor<uint16_t>&)expDstVreg0,
           (RegTensor<uint16_t>&)expDstVreg1, pregFull16);
        StoreAlign<ElementP, DataCopyMode::DATA_BLOCK_COPY, PostLiteral::POST_MODE_UPDATE>(
            expUb, expDstVreg, blockStride, REPEAT_STRIDE_CA, pregFull16);
        ReduceSum(expSumVreg, expVreg, pregFull);
        StoreUnAlign<float, PostLiteral::POST_MODE_UPDATE>(expSumUb, expSumVreg, expSumUreg, 1);
    }
    StoreUnAlignPost(expSumUb, expSumUreg, 0);
}

template <typename ElementS>
CATLASS_DEVICE_SIMD_VF void ClearExpSum(__ubuf__ ElementS* expSumUb, uint32_t tailM)
{
    using namespace AscendC::MicroAPI;
    RegTensor<float> zeroVreg;
    Duplicate(zeroVreg, 0.0f);
    MaskReg pregTailM = UpdateMask<float>(tailM);
    StoreAlign<float, StoreDist::DIST_NORM_B32>(expSumUb, zeroVreg, pregTailM);
}

template <typename ElementS>
CATLASS_DEVICE_SIMD_VF void UpdateMax(__ubuf__ ElementS* nowMaxUb, __ubuf__ ElementS* lastMaxUb, uint32_t tailM)
{
    using namespace AscendC::MicroAPI;
    RegTensor<float> nowMaxVreg;
    RegTensor<float> lastMaxVreg;
    RegTensor<float> maxVreg;
    MaskReg pregTailM = UpdateMask<float>(tailM);
    LoadAlign(lastMaxVreg, lastMaxUb);
    LoadAlign(nowMaxVreg, nowMaxUb);
    Max(maxVreg, nowMaxVreg, lastMaxVreg, pregTailM);
    StoreAlign<float, StoreDist::DIST_NORM_B32>(nowMaxUb, maxVreg, pregTailM);
}

template <typename ElementS>
CATLASS_DEVICE_SIMD_VF void UpdateExpSumAndExpMax(
    __ubuf__ ElementS* sumUb, __ubuf__ ElementS* expMaxUb, __ubuf__ ElementS* maxUb, __ubuf__ ElementS* expSumUb,
    __ubuf__ ElementS* nowMaxUb, uint32_t tailM)
{
    using namespace AscendC::MicroAPI;
    RegTensor<float> nowMaxVreg;
    RegTensor<float> lastMaxVreg;
    RegTensor<float> expMaxVreg;
    RegTensor<float> lastExpSumVreg;
    RegTensor<float> brcExpSumVreg;
    MaskReg pregTailM = UpdateMask<float>(tailM);
    LoadAlign(lastMaxVreg, maxUb);
    LoadAlign(nowMaxVreg, nowMaxUb);
    ExpSub(expMaxVreg, lastMaxVreg, nowMaxVreg, pregTailM);
    StoreAlign<float, StoreDist::DIST_NORM_B32>(expMaxUb, expMaxVreg, pregTailM);
    StoreAlign<float, StoreDist::DIST_NORM_B32>(maxUb, nowMaxVreg, pregTailM);

    LoadAlign(lastExpSumVreg, sumUb);
    LoadAlign(brcExpSumVreg, expSumUb);
    MulDstAdd(expMaxVreg, lastExpSumVreg, brcExpSumVreg, pregTailM);
    StoreAlign<float, StoreDist::DIST_NORM_B32>(sumUb, expMaxVreg, pregTailM);
}

template <
    class L1TileShape_, class PType_, class SType_, class MaskType_, bool ATTENTION_MASK_FLAG_ = false,
    bool ENABLE_P_SCALE_ = false>
class A5SoftmaxAscend950256Block {
public:
    using ArchTag = Catlass::Arch::Ascend950;
    using L1TileShape = L1TileShape_;
    using ElementP = typename PType_::Element;
    using ElementS = typename SType_::Element;
    using ElementMask = typename MaskType_::Element;
    using LayoutTagMask = typename MaskType_::Layout;
    using LayoutTagP = typename PType_::Layout;

    static constexpr uint32_t S1_BASE_SIZE = tla::get<0>(L1TileShape{});
    static constexpr uint32_t S2_BASE_SIZE = tla::get<1>(L1TileShape{});
    static constexpr bool ATTENTION_MASK_FLAG = ATTENTION_MASK_FLAG_;
    static constexpr bool ENABLE_P_SCALE = ENABLE_P_SCALE_;
    static constexpr int32_t HALF_S1_BASE_SIZE = S1_BASE_SIZE >> 1;
    static constexpr int32_t HALF_VEC_SIZE = HALF_S1_BASE_SIZE * sizeof(ElementS);
    static constexpr int32_t HALF_MASK_BLOCK_SIZE = HALF_S1_BASE_SIZE * S2_BASE_SIZE * sizeof(ElementMask);
    static constexpr int32_t HALF_SCM_BLOCK_SIZE = HALF_S1_BASE_SIZE * S2_BASE_SIZE * sizeof(ElementP);
    static constexpr uint32_t ELE_NUM_PER_C0 = Catlass::BYTE_PER_C0 / sizeof(ElementP);
    static constexpr uint32_t TASK_NUM2 = 2;
    static constexpr uint32_t TASK_NUM3 = 3;
    static constexpr int32_t SYNC_MODE = 4;

    CATLASS_DEVICE
    A5SoftmaxAscend950256Block(
        Arch::Resource<ArchTag>& resource, ElementS scaleValue_, uint32_t& ubBufAddrStart, ElementS pScaleValue_ = 0.0)
    {
        int32_t eventVMTE2 = 0;
        int32_t eventMTE2V = 0;
        int32_t eventMTE3V = 0;
        int32_t eventVMTE3 = 0;
        scaleValue = scaleValue_;
        if constexpr (ENABLE_P_SCALE_) {
            pScaleValue = pScaleValue_;
        }
        expSumUb = resource.ubBuf.template GetBufferByByte<ElementS>(ubBufAddrStart);
        ubBufAddrStart += HALF_VEC_SIZE;
        nowMaxUb = resource.ubBuf.template GetBufferByByte<ElementS>(ubBufAddrStart);
        ubBufAddrStart += HALF_VEC_SIZE;
        for (uint32_t i = 0; i < TASK_NUM2; i++) {
            vf1OutUbList[i] = resource.ubBuf.template GetBufferByByte<ElementP>(ubBufAddrStart);
            ubBufAddrStart += HALF_SCM_BLOCK_SIZE;
            if constexpr (ATTENTION_MASK_FLAG_) {
                attenMaskUbList[i] = resource.ubBuf.template GetBufferByByte<ElementMask>(ubBufAddrStart);
                ubBufAddrStart += HALF_MASK_BLOCK_SIZE;
                eventUbMaskVMTE2List[i] = eventVMTE2++;
                eventUbMaskMTE2VList[i] = eventMTE2V++;
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(eventUbMaskVMTE2List[i]);
            }
        }
        for (uint32_t i = 0; i < TASK_NUM3; i++) {
            eventUbPMTE3VList[i] = eventMTE3V++;
            eventUbPVMTE3List[i] = eventVMTE3++;
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(eventUbPMTE3VList[i]);
        }
    }

    CATLASS_DEVICE
    ~A5SoftmaxAscend950256Block()
    {
        if constexpr (ATTENTION_MASK_FLAG_) {
            for (uint32_t i = 0; i < TASK_NUM2; i++) {
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(eventUbMaskVMTE2List[i]);
            }
            for (uint32_t i = 0; i < TASK_NUM2; i++) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(eventUbMaskMTE2VList[i]);
            }
        }
        for (uint32_t i = 0; i < TASK_NUM3; i++) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(eventUbPMTE3VList[i]);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(eventUbPVMTE3List[i]);
        }
    }

    // S2=256 softmax driver (two-pass, half-aware). Half-A (cols 0-127) and
    // half-B (cols 128-255) each run a mask+scale+rowmax pass into nowMaxUb
    // (half-B uses expSumUb as scratch, folded via UpdateMax); each half then
    // runs an exp+sum pass against the merged row max, with half-B P landing
    // at the +8*C0-blocks zN offset of the shared vf1OutUb tile. Row sums
    // accumulate across both halves; the whole 256-wide P goes to L1 once.
    template <class TensorDst, class TensorSrc, class TensorMask>
    CATLASS_DEVICE void operator()(
        TensorDst& vf1OutL1, AscendC::LocalTensor<ElementS>& sumUb, AscendC::LocalTensor<ElementS>& lastMaxUb,
        AscendC::LocalTensor<ElementS>& expMaxUb, TensorSrc& bmm1Res, TensorMask attenMaskGm, bool isUpdate,
        int8_t taskIdMod2, int8_t taskIdMod3, uint64_t MM1_RES_INTRA_EVENT, uint64_t SYNC_V1_C2_FLAG)
    {
        constexpr uint32_t S2_HALF = S2_BASE_SIZE >> 1;
        uint32_t m = tla::get<0>(bmm1Res.shape());
        uint32_t nFull = tla::get<1>(bmm1Res.shape());
        uint32_t blockStride = AscendC::CeilDivision(m, ELE_NUM_PER_C0) * ELE_NUM_PER_C0;

        auto vf1UbLayout = tla::MakeLayout(
            tla::MakeShape(
                tla::MakeShape(m, tla::Int<1>{}),
                tla::MakeShape(
                    tla::Int<ELE_NUM_PER_C0>{}, AscendC::CeilDivision(S2_BASE_SIZE, tla::Int<ELE_NUM_PER_C0>{}))),
            tla::MakeStride(
                tla::MakeStride(tla::Int<ELE_NUM_PER_C0>{}, tla::Int<ELE_NUM_PER_C0>{} * m),
                tla::MakeStride(tla::Int<1>{}, blockStride * ELE_NUM_PER_C0)));
        auto vf1OutUb = tla::MakeTensor(vf1OutUbList[taskIdMod2], vf1UbLayout, Arch::PositionUB{});

        uint32_t tailM = m;
        bool hasHalfB = nFull > S2_HALF;
        uint32_t tailA = (nFull < S2_HALF) ? nFull : S2_HALF;
        uint32_t tailB = hasHalfB ? (nFull - S2_HALF) : 0U;

        __ubuf__ ElementS* inputAddr = (__ubuf__ ElementS*)bmm1Res.data().GetPhyAddr();
        __ubuf__ ElementP* outputAddrA = (__ubuf__ ElementP*)vf1OutUb.data().GetPhyAddr();
        __ubuf__ ElementP* outputAddrB = outputAddrA + (8U * blockStride * ELE_NUM_PER_C0);

        // pass 1: mask*scale + per-half row maxima (half-B row max scratched in expSumUb)
        ComputeMaskandScaleHalf<ElementS>(inputAddr, 0U, (__ubuf__ ElementS*)nowMaxUb.GetPhyAddr(), tailA, static_cast<uint16_t>(m), scaleValue);
        if (hasHalfB) {
            ComputeMaskandScaleHalf<ElementS>(inputAddr, S2_HALF, (__ubuf__ ElementS*)expSumUb.GetPhyAddr(), tailB, static_cast<uint16_t>(m), scaleValue);
            UpdateMax<ElementS>((__ubuf__ ElementS*)nowMaxUb.GetPhyAddr(), (__ubuf__ ElementS*)expSumUb.GetPhyAddr(), tailM);
        }
        if (likely(isUpdate)) {
            UpdateMax<ElementS>((__ubuf__ ElementS*)nowMaxUb.GetPhyAddr(), (__ubuf__ ElementS*)lastMaxUb.GetPhyAddr(), tailM);
        }

        // pass 2: exp against merged row max; row sums across both halves
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(taskIdMod3);
        ClearExpSum<ElementS>((__ubuf__ ElementS*)expSumUb.GetPhyAddr(), tailM);
        ComputeExpSubSumHalf<ElementP, ElementS>(
            outputAddrA, inputAddr, 0U, (__ubuf__ ElementS*)nowMaxUb.GetPhyAddr(), (__ubuf__ ElementS*)expSumUb.GetPhyAddr(), static_cast<uint16_t>(m), blockStride, tailA);
        if (hasHalfB) {
            ComputeExpSubSumHalf<ElementP, ElementS>(
                outputAddrB, inputAddr, S2_HALF, (__ubuf__ ElementS*)nowMaxUb.GetPhyAddr(), (__ubuf__ ElementS*)expSumUb.GetPhyAddr(), static_cast<uint16_t>(m), blockStride, tailB);
        }

        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(taskIdMod2);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(taskIdMod2);
        AscendC::CrossCoreSetFlag<SYNC_MODE, PIPE_V>(MM1_RES_INTRA_EVENT);

        if (likely(m != 0)) {
            using CopyUbToL1P = Catlass::Epilogue::Tile::CopyUb2L1Tla<ArchTag, decltype(vf1OutUb), TensorDst>;
            CopyUbToL1P copyUb2L1P;
            copyUb2L1P(vf1OutL1, vf1OutUb);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(taskIdMod3);
        AscendC::CrossCoreSetFlag<SYNC_MODE, PIPE_MTE3>(SYNC_V1_C2_FLAG);

        if (likely(isUpdate)) {
            __ubuf__ ElementS* sumUbAddr = (__ubuf__ ElementS*)sumUb.GetPhyAddr();
            __ubuf__ ElementS* expMaxUbAddr = (__ubuf__ ElementS*)expMaxUb.GetPhyAddr();
            __ubuf__ ElementS* lastMaxUbAddr = (__ubuf__ ElementS*)lastMaxUb.GetPhyAddr();
            __ubuf__ ElementS* expSumUbAddr = (__ubuf__ ElementS*)expSumUb.GetPhyAddr();
            __ubuf__ ElementS* nowMaxUbAddr = (__ubuf__ ElementS*)nowMaxUb.GetPhyAddr();
            UpdateExpSumAndExpMax<ElementS>(
                sumUbAddr, expMaxUbAddr, lastMaxUbAddr, expSumUbAddr, nowMaxUbAddr, tailM);
        }
    }

private:
    int32_t eventUbMaskVMTE2List[TASK_NUM2];
    int32_t eventUbMaskMTE2VList[TASK_NUM2];
    int32_t eventUbPMTE3VList[TASK_NUM3];
    int32_t eventUbPVMTE3List[TASK_NUM3];

    ElementS scaleValue;
    ElementS pScaleValue;
    AscendC::LocalTensor<uint8_t> attenMaskUbList[TASK_NUM2];
    AscendC::LocalTensor<ElementP> vf1OutUbList[TASK_NUM2];
    AscendC::LocalTensor<ElementS> expSumUb;
    AscendC::LocalTensor<ElementS> nowMaxUb;
};

} // namespace CrossAttnA5::CatlassModel

#endif // XLLM_OPS_CROSS_ATTN_ARCH35_CATLASS_MODEL_A5_SOFTMAX_S2_256_H