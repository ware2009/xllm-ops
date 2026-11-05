/**
 * Copyright (c) 2026 The xLLM Authors. All Rights Reserved.
 * Licensed under the Apache License, Version 2.0 (the "License");
 *
 * Host-side A5 (Ascend950) tiling for CrossAttention, ported from the catlass
 * example49 ascend950_flash_attention_infer tiling. No attention mask;
 * qSeqlen is fixed (per-batch equal); kv "capacity" is maxNumBlocksPerBatch *
 * blockSize and the real per-batch length is applied on device by reading
 * the actual_kv_lens input.
 */
#ifndef XLLM_OPS_CROSS_ATTN_ARCH35_HOST_A5_CA_TILING_H
#define XLLM_OPS_CROSS_ATTN_ARCH35_HOST_A5_CA_TILING_H

#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#include "../../op_kernel/arch35/a5_cross_attention_tiling_data_def.h"

namespace CrossAttnA5 {
namespace Tiling {

constexpr int64_t SPARSE_MODE_INT_MAX = 2147483647;
constexpr int32_t SPARSE_MODE_NO_MASK = 0;

constexpr int32_t BLOCK_BASE_SIZE = 128;
constexpr uint32_t CV_RATIO = 2;
const int32_t WORKSPACE_BLOCK_SIZE_DB = 131072;

struct CAInfo {
    int64_t batchSize = 0;
    int64_t numOfHeads = 0;
    int64_t numOfKVHeads = 0;
    int64_t seqSize = 0;
    int64_t seqInnerSize = 0;
    int64_t headSize = 0;

    uint32_t numBlocks = 0;
    uint32_t blockSize = 0;
    uint32_t maxBlockNumPerBatch = 0;

    uint32_t maskType = SPARSE_MODE_NO_MASK;
    float scaleValue = 1.0;
    uint32_t tileMode = 0;
    uint32_t kvPrefetchEn = 0; // C2: cross-task L1B prefetch enable
    int64_t* actualSeqLengths{nullptr};
    int64_t* actualSeqLengthsKV{nullptr};
};

template <typename T>
auto CeilDivision(T num1, T num2) -> T
{
    if (num2 == 0) {
        return 0;
    }
    return (num1 + num2 - 1) / num2;
}

template <typename T>
auto CalcTailSize(T num1, T num2) -> T
{
    if (num2 == 0) {
        return 0;
    }
    T mod = num1 % num2;
    return mod != 0 ? mod : num2;
}

inline void GetPreNextTokensLeftUp(CATilingData& tilingData, int64_t actualSeqLength, int64_t actualSeqLengthKV,
                                   int64_t& preTokensLeftUp, int64_t& nextTokensLeftUp)
{
    auto& baseParams = tilingData.inputParamsRegbase;
    int64_t preTokens = SPARSE_MODE_INT_MAX;
    int64_t nextTokens = SPARSE_MODE_INT_MAX;
    if (baseParams.attenMaskCompressMode == 1) { // LEFT_UP
        preTokens = SPARSE_MODE_INT_MAX;
        nextTokens = 0;
    }
    if (baseParams.attenMaskCompressMode == 2) { // RIGHT_DOWN
        preTokensLeftUp = SPARSE_MODE_INT_MAX;
        nextTokensLeftUp = actualSeqLengthKV - actualSeqLength;
    } else {
        preTokensLeftUp = preTokens;
        nextTokensLeftUp = nextTokens;
    }
}

inline void FixParamWithRowInvalid(int64_t& actualSeqLength, int64_t actualSeqLengthKV, int64_t& preTokensLeftUp,
                                   int64_t& nextTokensLeftUp)
{
    int64_t nextTokensError = (nextTokensLeftUp < 0) ? -nextTokensLeftUp : 0;
    int64_t preTokensError = (actualSeqLength > actualSeqLengthKV + preTokensLeftUp) ?
                                 (actualSeqLength - actualSeqLengthKV - preTokensLeftUp) :
                                 0;
    nextTokensLeftUp += nextTokensError;
    preTokensLeftUp -= nextTokensError;
    actualSeqLength -= nextTokensError;
    actualSeqLength -= preTokensError;
}

inline int64_t GetCutBlockNums(int64_t blockSeqLengthKV, int64_t blockSeqLength, int64_t sInner, int64_t sOuter,
                               int64_t token)
{
    if (sInner == 0 || sOuter == 0) {
        return 0;
    }
    int64_t blockNums = 0;
    int64_t blockToken = token > 0 ? ((token + sInner - 1) / sInner * sInner) : (token / sInner * sInner);
    int64_t outDivIn = sOuter > sInner ? sOuter / sInner : 1;
    int64_t InDivOut = sInner > sOuter ? sInner / sOuter : 1;
    int64_t tolerance = 0;
    int64_t smallSize = 0;
    if (outDivIn >= 1) {
        tolerance = outDivIn;
        smallSize = sInner;
    } else {
        tolerance = InDivOut;
        smallSize = sOuter;
    }
    int64_t innerCutBlockNums = (blockSeqLengthKV - blockToken) / smallSize - tolerance;
    int64_t innerCutBlockLeftNums = -blockToken / smallSize - tolerance;
    int64_t innerCutBlockDownNums = (blockSeqLengthKV - blockSeqLength - blockToken) / smallSize - tolerance;
    int64_t tmpInnerCutBlockNums =
        (innerCutBlockNums > 0) ?
            (innerCutBlockNums % tolerance + innerCutBlockNums) * (innerCutBlockNums / tolerance + 1) / 2 :
            0;
    blockNums += tmpInnerCutBlockNums;
    int64_t tmpInnerCutBlockLeftNums =
        (innerCutBlockLeftNums > 0) ?
            (innerCutBlockLeftNums % tolerance + innerCutBlockLeftNums) *
                (innerCutBlockLeftNums / tolerance + 1) / 2 :
            0;
    blockNums -= tmpInnerCutBlockLeftNums;
    int64_t tmpInnerCutBlockDownNums =
        (innerCutBlockDownNums > 0) ?
            (innerCutBlockDownNums % tolerance + innerCutBlockDownNums) *
                (innerCutBlockDownNums / tolerance + 1) / 2 :
            0;
    blockNums -= tmpInnerCutBlockDownNums;
    return blockNums;
}

inline int64_t GetCalcBlockNumsOneHead(int64_t actualSeqLength, int64_t actualSeqLengthKV, int64_t sOuterSize,
                                       int64_t sInnerSize, int64_t preTokensLeftUp, int64_t nextTokensLeftUp,
                                       bool isAttenMaskUsed)
{
    if (!isAttenMaskUsed) {
        int64_t outerBlockNums = (actualSeqLength + sOuterSize - 1) / sOuterSize;
        int64_t innerBlockNums = (actualSeqLengthKV + sInnerSize - 1) / sInnerSize;
        return innerBlockNums * outerBlockNums;
    } else {
        int64_t innerBlockNums = (actualSeqLengthKV + static_cast<int64_t>(sInnerSize) - 1) /
                                 static_cast<int64_t>(sInnerSize);
        int64_t blockSeqLengthKV = innerBlockNums * static_cast<int64_t>(sInnerSize);
        int64_t outerBlockNums = (actualSeqLength + static_cast<int64_t>(sOuterSize) - 1) /
                                 static_cast<int64_t>(sOuterSize);
        int64_t blockSeqLength = outerBlockNums * static_cast<int64_t>(sOuterSize);
        int64_t toCalcBlockNums = innerBlockNums * outerBlockNums;
        toCalcBlockNums -= GetCutBlockNums(blockSeqLengthKV, blockSeqLength, static_cast<int64_t>(sInnerSize),
                                           static_cast<int64_t>(sOuterSize), nextTokensLeftUp);
        toCalcBlockNums -= GetCutBlockNums(blockSeqLengthKV, blockSeqLength, static_cast<int64_t>(sInnerSize),
                                           static_cast<int64_t>(sOuterSize),
                                           blockSeqLengthKV - blockSeqLength + preTokensLeftUp);
        return toCalcBlockNums;
    }
}

inline int64_t GetSInnerBlockNums(int64_t sInnerIndexStart, int64_t sInnerIndexEnd, int64_t innerBlockNums)
{
    int64_t sInnerBlockNums = 0;
    if (sInnerIndexEnd < 0) {
        sInnerBlockNums = 0;
    } else if (sInnerIndexEnd < innerBlockNums) {
        sInnerBlockNums = (sInnerIndexStart < 0) ? (sInnerIndexEnd + 1) : (sInnerIndexEnd - sInnerIndexStart + 1);
    } else {
        int64_t tmpSInnerBlockNums = sInnerIndexStart < innerBlockNums ? innerBlockNums - sInnerIndexStart : 0;
        sInnerBlockNums = (sInnerIndexStart < 0) ? innerBlockNums : tmpSInnerBlockNums;
    }
    return sInnerBlockNums;
}

// Split (batch, qHead, qSeqOuter) across cores with a greedy balanced policy.
inline void ComputeSplitNBSeq(CATilingData& tilingData, uint32_t batchSize, const size_t tilingElementArrayLen,
                              std::vector<int64_t>& actualSeqLengths, std::vector<int64_t>& actualSeqLengthsKV,
                              int64_t sOuterSize, int64_t sInnerSize, double coreWightTarget, uint32_t& curCore)
{
    auto& baseParams = tilingData.inputParamsRegbase;
    std::vector<uint32_t> bnAxisStartIdx(tilingElementArrayLen, 0U);
    std::vector<int64_t> qSeqAxisStartIdx(tilingElementArrayLen, 0L);
    int64_t curWeight = 0;
    uint32_t lastHeadIdx = 0;
    uint32_t lastBatchIdx = 0;
    uint32_t lastQSeqOuterIdx = 0;
    for (uint32_t batchIdx = 0; batchIdx < batchSize; batchIdx++) {
        for (uint32_t headNum = 0; headNum < baseParams.qHeads; headNum++) {
            int64_t preTokensLeftUp = 0;
            int64_t nextTokensLeftUp = 0;
            GetPreNextTokensLeftUp(tilingData, actualSeqLengths[batchIdx], actualSeqLengthsKV[batchIdx],
                                   preTokensLeftUp, nextTokensLeftUp);
            FixParamWithRowInvalid(actualSeqLengths[batchIdx], actualSeqLengthsKV[batchIdx], preTokensLeftUp,
                                   nextTokensLeftUp);
            int64_t outerBlockNums = (actualSeqLengths[batchIdx] + sOuterSize - 1) / sOuterSize;
            int64_t innerBlockNums = (actualSeqLengthsKV[batchIdx] + sInnerSize - 1) / sInnerSize;
            for (uint32_t sOuterIndex = 0; sOuterIndex < outerBlockNums; sOuterIndex++) {
                int64_t diff = static_cast<int64_t>(coreWightTarget * double(curCore + 1)) - curWeight;
                int64_t sInnerIndexStart =
                    -(preTokensLeftUp > 0 ? (preTokensLeftUp + sInnerSize - 1) / sInnerSize :
                                            preTokensLeftUp / sInnerSize);
                int64_t sInnerIndexEnd = nextTokensLeftUp > 0 ? (nextTokensLeftUp + sInnerSize - 1) / sInnerSize :
                                                                nextTokensLeftUp / sInnerSize;
                int64_t sInnerBlockNums = GetSInnerBlockNums(sInnerIndexStart, sInnerIndexEnd, innerBlockNums);
                if (sInnerBlockNums - diff > diff &&
                    !(lastHeadIdx == 0 && lastBatchIdx == 0 && lastQSeqOuterIdx == 0)) {
                    curCore += 1;
                    bnAxisStartIdx[curCore] = batchIdx * baseParams.qHeads + headNum;
                    qSeqAxisStartIdx[curCore] = sOuterIndex;
                }
                lastHeadIdx = headNum + 1;
                lastBatchIdx = batchIdx + 1;
                lastQSeqOuterIdx = sOuterIndex + 1;
                curWeight += sInnerBlockNums;
                preTokensLeftUp -= sOuterSize;
                nextTokensLeftUp += sOuterSize;
            }
        }
    }
    bnAxisStartIdx[curCore + 1] = batchSize * baseParams.qHeads;
    qSeqAxisStartIdx[curCore + 1] = static_cast<int64_t>(lastQSeqOuterIdx);

    std::copy(std::begin(bnAxisStartIdx), std::end(bnAxisStartIdx),
              std::begin(tilingData.multiCoreParamsRegbase.bnAxisStartIdx));
    std::copy(std::begin(qSeqAxisStartIdx), std::end(qSeqAxisStartIdx),
              std::begin(tilingData.multiCoreParamsRegbase.sparseStartIdx));
}

inline void FillInputParams(const CAInfo& caInfo, CATilingData& tilingData)
{
    auto& inputParams = tilingData.inputParamsRegbase;
    inputParams.batch = caInfo.batchSize;
    inputParams.qHeads = caInfo.numOfHeads;
    inputParams.kvHeads = caInfo.numOfKVHeads;
    inputParams.groupSize = caInfo.numOfHeads / caInfo.numOfKVHeads;
    inputParams.qSeqlen = caInfo.seqSize;
    inputParams.kvSeqlen = caInfo.seqInnerSize;
    inputParams.embed = caInfo.headSize;
    inputParams.scaleValue = caInfo.scaleValue;

    inputParams.attenMaskCompressMode = caInfo.maskType;
    inputParams.headNumRatio = static_cast<uint32_t>(caInfo.numOfHeads / caInfo.numOfKVHeads);
    inputParams.blockSize = caInfo.blockSize;
    inputParams.blockTableDim2 = caInfo.maxBlockNumPerBatch;
    inputParams.paBlockNumSum = caInfo.numBlocks;
    inputParams.attenMaskQSeqlen = static_cast<uint32_t>(caInfo.seqSize);
    inputParams.attenMaskKvSeqlen = static_cast<uint32_t>(caInfo.seqInnerSize);
    inputParams.tileMode = caInfo.tileMode;
    inputParams.kvPrefetchEn = caInfo.kvPrefetchEn;
}

inline void FillActualSeqLengths(const CAInfo& caInfo, CATilingData& tilingData,
                                 std::vector<int64_t>& actualSeqLengths, std::vector<int64_t>& actualSeqLengthsKV)
{
    auto& inputParams = tilingData.inputParamsRegbase;
    int64_t batchSize = inputParams.batch;
    bool isActualSeqLengthsNull = (caInfo.actualSeqLengths == nullptr) ? true : false;
    bool isActualSeqLengthsKVNull = (caInfo.actualSeqLengthsKV == nullptr) ? true : false;
    auto actualSeqLengthsSize = (caInfo.actualSeqLengths == nullptr) ? batchSize : 0;
    auto actualSeqLengthsKVSize = (caInfo.actualSeqLengthsKV == nullptr) ? batchSize : 0;
    inputParams.isActualSeqLengthsNull = isActualSeqLengthsNull;
    inputParams.isActualSeqLengthsKVNull = isActualSeqLengthsKVNull;
    inputParams.actualSeqLengthsSize = static_cast<uint32_t>(actualSeqLengthsSize);
    inputParams.actualSeqLengthsKVSize = static_cast<uint32_t>(actualSeqLengthsKVSize);
    for (int64_t batchIdx = 0; batchIdx < batchSize; batchIdx++) {
        if (isActualSeqLengthsNull) {
            actualSeqLengths[batchIdx] = inputParams.qSeqlen;
        } else {
            actualSeqLengths[batchIdx] = caInfo.actualSeqLengths[batchIdx];
        }
        if (isActualSeqLengthsKVNull) {
            actualSeqLengthsKV[batchIdx] = inputParams.kvSeqlen;
        } else {
            actualSeqLengthsKV[batchIdx] = caInfo.actualSeqLengthsKV[batchIdx];
        }
    }
}

inline int32_t GetCATilingParam(const CAInfo& caInfo, uint32_t blockDim, CATilingData& caTilingData)
{
    FillInputParams(caInfo, caTilingData);
    auto& inputParams = caTilingData.inputParamsRegbase;
    int64_t batchSize = inputParams.batch;
    std::vector<int64_t> actualSeqLengths(batchSize);
    std::vector<int64_t> actualSeqLengthsKV(batchSize);
    FillActualSeqLengths(caInfo, caTilingData, actualSeqLengths, actualSeqLengthsKV);

    bool isAttenMaskUsed = caInfo.maskType != SPARSE_MODE_NO_MASK;
    int64_t totalBlockNumsOneHead = 0;
    constexpr static auto sInnerSize = BLOCK_BASE_SIZE;
    constexpr static auto sOuterSize = BLOCK_BASE_SIZE;
    for (int64_t batchIdx = 0; batchIdx < batchSize; batchIdx++) {
        int64_t actualSeqLengthsTmp = actualSeqLengths[batchIdx];
        int64_t preTokensLeftUp = 0;
        int64_t nextTokensLeftUp = 0;
        GetPreNextTokensLeftUp(caTilingData, actualSeqLengths[batchIdx], actualSeqLengthsKV[batchIdx],
                               preTokensLeftUp, nextTokensLeftUp);
        FixParamWithRowInvalid(actualSeqLengthsTmp, actualSeqLengthsKV[batchIdx], preTokensLeftUp,
                               nextTokensLeftUp);
        totalBlockNumsOneHead += GetCalcBlockNumsOneHead(actualSeqLengthsTmp, actualSeqLengthsKV[batchIdx],
                                                         sOuterSize, sInnerSize, preTokensLeftUp,
                                                         nextTokensLeftUp, isAttenMaskUsed);
    }

    double coreWeightTarget = (double(totalBlockNumsOneHead * inputParams.qHeads) / double(blockDim));
    int64_t qSeqlenOuterSize = (inputParams.qSeqlen + sOuterSize - 1) / sOuterSize;
    const size_t tilingElementArrayLen = A5_MAX_CORE_NUM;
    uint32_t curIndx = 0;
    ComputeSplitNBSeq(caTilingData, batchSize, tilingElementArrayLen, actualSeqLengths, actualSeqLengthsKV,
                      sOuterSize, sInnerSize, coreWeightTarget, curIndx);

    int64_t sInnerBlockNum = (inputParams.kvSeqlen + sInnerSize - 1) / sInnerSize;
    int64_t totalSize = (totalBlockNumsOneHead / sInnerBlockNum) * inputParams.qHeads;

    caTilingData.multiCoreParamsRegbase.qSeqlenOuterSize = qSeqlenOuterSize;
    caTilingData.multiCoreParamsRegbase.coreNum = static_cast<int32_t>(curIndx + 1);
    caTilingData.multiCoreParamsRegbase.totalSize = totalSize;
    caTilingData.multiCoreParamsRegbase.splitFactorSize = CeilDivision(totalSize, static_cast<int64_t>(curIndx + 1));
    caTilingData.multiCoreParamsRegbase.splitFactorTailSize =
        CalcTailSize(totalSize, caTilingData.multiCoreParamsRegbase.splitFactorSize);

    return 0;
}

} // namespace Tiling
} // namespace CrossAttnA5

#endif // XLLM_OPS_CROSS_ATTN_ARCH35_HOST_A5_CA_TILING_H
