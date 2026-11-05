/**
 * Copyright (c) 2026 The xLLM Authors. All Rights Reserved.
 * Licensed under the Apache License, Version 2.0 (the "License");
 */
#ifndef XLLM_OPS_CROSS_ATTN_ARCH35_A5_CA_TILING_DATA_DEF_H
#define XLLM_OPS_CROSS_ATTN_ARCH35_A5_CA_TILING_DATA_DEF_H

#include <cstdint>

namespace CrossAttnA5 {

constexpr uint32_t A5_MAX_CORE_NUM = 64;

class InputParamsRegbase {
public:
    int64_t batch;
    int64_t qHeads;
    int64_t kvHeads;
    int64_t groupSize;
    int64_t qSeqlen;
    int64_t kvSeqlen;
    int64_t embed;
    float scaleValue;
    uint8_t attenMaskCompressMode; // 0: no mask

    uint8_t isActualSeqLengthsNull;
    uint8_t isActualSeqLengthsKVNull;
    uint32_t actualSeqLengthsSize;
    uint32_t actualSeqLengthsKVSize;

    uint32_t headNumRatio;
    uint32_t blockSize;
    uint32_t blockTableDim2;
    uint32_t paBlockNumSum;
    uint32_t attenMaskQSeqlen;
    uint32_t attenMaskKvSeqlen;
    uint32_t tileMode;
    uint32_t kvPrefetchEn;
    uint32_t pad0; // reserved
};

class MultiCoreParamsRegbase {
public:
    int32_t coreNum;
    int64_t totalSize;
    int64_t qSeqlenOuterSize;
    int64_t splitFactorSize;
    int64_t splitFactorTailSize;
    uint32_t bnAxisStartIdx[A5_MAX_CORE_NUM];
    int64_t sparseStartIdx[A5_MAX_CORE_NUM];
};

class CATilingData {
public:
    InputParamsRegbase inputParamsRegbase;
    MultiCoreParamsRegbase multiCoreParamsRegbase;
};

} // namespace CrossAttnA5

#endif // XLLM_OPS_CROSS_ATTN_ARCH35_A5_CA_TILING_DATA_DEF_H
