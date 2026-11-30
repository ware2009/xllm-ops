/* Copyright 2026 The xLLM Authors. All Rights Reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    https://gitcode.com/xLLM-AI/xllm_ops/blob/main/LICENSE

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#include "cross_attention_tiling.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include <iostream>
#include <cstring>

namespace optiling {

#if defined(CATLASS_ARCH) && (CATLASS_ARCH == 3510)
#include "arch35/a5_cross_attention_tiling.h"
#endif

enum InputIndex {
    QUERY = 0,
    KEY,
    VALUE,
    BLOCK_TABLE,
    ACTUAL_KV_LENS
};

constexpr uint32_t Q_S_BLOCK_TILE = 128;
constexpr uint32_t MAX_ROWS_PER_QK_TILE = 16;
constexpr uint32_t BLOCK_SIZE = 128;
constexpr int32_t WORKSPACE_BLOCK_SIZE_DB = 128 * 128 * 4;
constexpr int32_t SCALE_VALUE_ATTR_INDEX = 0;

class TilingCrossAttentionFunc {
  public:
    explicit TilingCrossAttentionFunc(gert::TilingContext* tiling_context)
        : tiling_context_(tiling_context) {}
    ge::graphStatus RunTiling();
  private:
    CrossAttentionTilingData tiling_data_;
    gert::TilingContext* tiling_context_ = nullptr;
    uint32_t cubeCoreNum;
    uint32_t vecCoreNum;
    uint32_t inputDtype{0};
    ge::graphStatus FillBasicTilingData();
    void FillSplitCoreTilingData();
    void SetWorkspaces();
    uint32_t GetQNBlockTile(uint32_t qSeqlen, uint32_t groupSize);
#if defined(CATLASS_ARCH) && (CATLASS_ARCH == 3510)
    ge::graphStatus RunTilingA5();
    void SetWorkspaceA5();
#endif
};

uint32_t TilingCrossAttentionFunc::GetQNBlockTile(uint32_t qSeqlen, uint32_t groupSize)
{
    uint32_t qRowNumCeil = 128;
    uint32_t qNBlockTile = (qRowNumCeil / qSeqlen) / 2 * 2;
    qNBlockTile = std::min(qNBlockTile, groupSize);
    qNBlockTile = std::max(qNBlockTile, static_cast<uint32_t>(1));
    return qNBlockTile;
}

void TilingCrossAttentionFunc::SetWorkspaces()
{
  auto platform_info = platform_ascendc::PlatformAscendC(tiling_context_->GetPlatformInfo());
  size_t systemWorkspaceSize = static_cast<size_t>(platform_info.GetLibApiWorkSpaceSize());
  size_t userWorkspaceSize = 0;
  auto usedCoreNum = tiling_data_.get_usedCoreNum();
  uint64_t mm1OutSize = usedCoreNum * WORKSPACE_BLOCK_SIZE_DB * 3 * sizeof(float);
  uint64_t pOutSize = usedCoreNum * WORKSPACE_BLOCK_SIZE_DB * 3 * sizeof(int16_t);
  uint64_t mm2OutSize = usedCoreNum * WORKSPACE_BLOCK_SIZE_DB * 3 * sizeof(float);
  tiling_data_.set_mm1OutSize(mm1OutSize);
  tiling_data_.set_pOutSize(pOutSize);
  tiling_data_.set_mm2OutSize(mm2OutSize);
  tiling_data_.set_wsBlockSizeDb(static_cast<uint64_t>(WORKSPACE_BLOCK_SIZE_DB));
  userWorkspaceSize = mm1OutSize + pOutSize + mm2OutSize;
  size_t* workspace = tiling_context_->GetWorkspaceSizes(1);
  workspace[0] = systemWorkspaceSize + userWorkspaceSize;
}
#if defined(CATLASS_ARCH) && (CATLASS_ARCH == 3510)
void TilingCrossAttentionFunc::SetWorkspaceA5()
{
  // The A5 arch35 kernel runs fully on-chip (UB/L1); only the framework system
  // workspace is required.
  auto platform_info = platform_ascendc::PlatformAscendC(tiling_context_->GetPlatformInfo());
  size_t systemWorkspaceSize = static_cast<size_t>(platform_info.GetLibApiWorkSpaceSize());
  size_t* workspace = tiling_context_->GetWorkspaceSizes(1);
  workspace[0] = systemWorkspaceSize;
}

ge::graphStatus TilingCrossAttentionFunc::RunTilingA5()
{
  // Reuse the basic fields already parsed into tiling_data_.
  int64_t batch = static_cast<int64_t>(tiling_data_.get_batch());
  int64_t qHeadNum = static_cast<int64_t>(tiling_data_.get_qHeads());
  int64_t kvHeadNum = static_cast<int64_t>(tiling_data_.get_kvHeads());
  int64_t embed = static_cast<int64_t>(tiling_data_.get_headDim());
  int64_t qSeqlen = static_cast<int64_t>(tiling_data_.get_qSeqlen());
  uint32_t blockSize = tiling_data_.get_blockSize();
  uint32_t maxBlockNumPerBatch = tiling_data_.get_maxNumBlocksPerBatch();
  float scaleValue = tiling_data_.get_scaleValue();

  auto keyShape = tiling_context_->GetInputShape(InputIndex::KEY)->GetStorageShape();
  int64_t blockNum = keyShape.GetDim(0);

  // kvSeqlen is the paged-cache capacity; the real per-batch length comes from
  // the actual_kv_lens input on device.
  // kvSeqlen here is the FULL paged-cache extent (numBlocks * blockSize) so that the
  // kernel-side K/V layouts (N = batch * kvSeqlen) cover every block-table position. The
  // per-batch real length is applied on device by clipping with actual_kv_lens.
  int64_t kvSeqlen = static_cast<int64_t>(blockNum) * static_cast<int64_t>(blockSize);

  CrossAttnA5::Tiling::CAInfo caInfo{};
  caInfo.batchSize = batch;
  caInfo.numOfHeads = qHeadNum;
  caInfo.numOfKVHeads = kvHeadNum;
  caInfo.seqSize = qSeqlen;
  caInfo.seqInnerSize = kvSeqlen;
  caInfo.headSize = embed;
  caInfo.numBlocks = static_cast<uint32_t>(blockNum);
  caInfo.blockSize = blockSize;
  caInfo.maxBlockNumPerBatch = maxBlockNumPerBatch;
  caInfo.maskType = CrossAttnA5::Tiling::SPARSE_MODE_NO_MASK;
  caInfo.scaleValue = scaleValue;
  // AIV-2 merged-kv tile (S2=256) validated functional 37/37 but perf-neutral
  // (task-count halving offset by 2x L1B traffic + two-pass softmax), so the
  // (32,128,128) decode tile stays default; tileMode=5 infrastructure remains
  // available for future larger-q/k pipeline rework.\n  caInfo.tileMode = (qSeqlen <= 32) ? 1U : (qSeqlen <= 64 ? 3U : 0U);
  // P1: decode shapes (q <= 32) use the small (32,128,128) L1 tile instantiation
  // to cut the scalar/MTE fixed overhead per task. S1 must be >= 32: the softmax
  // epilogue stores P in a C0-aligned fractal UB layout whose row stride rounds
  // up to ELE_NUM_PER_C0 (=16 for fp16/bf16), so HALF_S1 must be >= 16 to hold
  // one full aligned row block (a 16-tile instantiation silently overruns the
  // UB slot by ~2KB and corrupts neighbouring buffers).
  // 1: decode tile (32x128x128) for q <= 32; 3: mid tile (64x128x128) for
  // 32 < q <= 64 (same task count as 128-tile, half per-task scalar copies);
  // 0: full 128x128x128 for q > 64.
  // C2 cross-task L1B prefetch: validated functional (37/37) and MTE2 -12pp
  // (0.798->0.703) on decode shapes, but latency-neutral because AIC MTE2
  // already hides behind the AIV softmax wait. Off by default; enable when
  // head_dim/k grows so GM fetch becomes the critical path.
  caInfo.kvPrefetchEn = 0U;
  caInfo.actualSeqLengths = nullptr;
  caInfo.actualSeqLengthsKV = nullptr;

  CrossAttnA5::CATilingData caTilingData{};
  // Odd q (e.g. decode q=3) keeps the SPLIT_M padded-row path in the catlass
  // QK/PV pipeline. Across the full 28-core chip that combination exposes a
  // low-probability (~10-15%) timing race that corrupts a single (batch, head)
  // output row when ops run back-to-back in one process (verified 0/80+ at
  // <=8 cores, ~13% at 28 cores). Cap the multi-core split to 8 cube cores for
  // odd q; even q keeps the full chip. Revisit with msprof to lift the cap.
  // Odd q (e.g. decode q=3) keeps the SPLIT_M padded-row path in the catlass
  // QK/PV pipeline. Across the full 28-core chip that combination exposes a
  // ~2-4% timing race that corrupts a single (batch, head) output row when ops
  // run back-to-back in one process (verified 0/130+ at <=8 cores, 2-4% at 28).
  // Cap the multi-core split to 8 cube cores for odd q; even q keeps full chip.
  // Measured perf impact of the cap is within noise (b6 q3 kv256: 19.2 vs 19.7us).
  // Lifting the cap requires CANN timeline-level per-core flag race analysis.
  uint32_t effCubeCoreNum =
      (qSeqlen % 2 == 1) ? std::min<uint32_t>(cubeCoreNum, 8U) : static_cast<uint32_t>(cubeCoreNum);
  int32_t ret = CrossAttnA5::Tiling::GetCATilingParam(caInfo, effCubeCoreNum, caTilingData);
  if (ret != 0) {
    return ge::GRAPH_FAILED;
  }
  int32_t coreNum = caTilingData.multiCoreParamsRegbase.coreNum;
  if (coreNum <= 0) {
    return ge::GRAPH_FAILED;
  }

  auto rawTiling = tiling_context_->GetRawTilingData();
  if (rawTiling->GetCapacity() < sizeof(CrossAttnA5::CATilingData)) {
    return ge::GRAPH_FAILED;
  }
  std::memcpy(rawTiling->GetData(), &caTilingData, sizeof(CrossAttnA5::CATilingData));
  rawTiling->SetDataSize(sizeof(CrossAttnA5::CATilingData));
  tiling_context_->SetBlockDim(static_cast<uint32_t>(coreNum));

  SetWorkspaceA5();
  return ge::GRAPH_SUCCESS;
}
#endif

void TilingCrossAttentionFunc::FillSplitCoreTilingData()
{
  uint32_t totalTaskNum = 0;
  uint32_t groupSize = tiling_data_.get_groupSize();
  uint32_t qSeqlen = tiling_data_.get_qSeqlen();
  uint32_t curQNBlockTile = std::min<uint32_t>(GetQNBlockTile(qSeqlen, groupSize), MAX_ROWS_PER_QK_TILE);
  uint32_t qNBlockNumPerGroup = (groupSize + curQNBlockTile - 1) / curQNBlockTile;
  uint32_t curQNBlockNum = qNBlockNumPerGroup * tiling_data_.get_kvHeads();
  uint32_t curQSBlockTile = std::min(Q_S_BLOCK_TILE,
                                     std::max<uint32_t>(1, MAX_ROWS_PER_QK_TILE / curQNBlockTile));
  uint32_t curQSBlockNum = (qSeqlen + curQSBlockTile - 1) / curQSBlockTile;
  uint32_t perBatchTaskNum = curQNBlockNum * curQSBlockNum;
  totalTaskNum = perBatchTaskNum * tiling_data_.get_batch();
  uint32_t usedCoreNum = std::min(totalTaskNum, cubeCoreNum);
  tiling_data_.set_qSBlockTile(curQSBlockTile);
  tiling_data_.set_qNBlockTile(curQNBlockTile);
  tiling_data_.set_qNBlockNumPerGroup(qNBlockNumPerGroup);
  tiling_data_.set_qNBlockNum(curQNBlockNum);
  tiling_data_.set_qSBlockNum(curQSBlockNum);
  tiling_data_.set_perBatchTaskNum(perBatchTaskNum);
  tiling_data_.set_totalTaskNum(totalTaskNum);
  tiling_data_.set_usedCoreNum(usedCoreNum);
}
ge::graphStatus TilingCrossAttentionFunc::FillBasicTilingData()
{
  auto queryShape = tiling_context_->GetInputShape(QUERY)->GetStorageShape();
  auto keyShape = tiling_context_->GetInputShape(KEY)->GetStorageShape();
  auto blockTableShape = tiling_context_->GetInputShape(BLOCK_TABLE)->GetStorageShape();

  int64_t batch = queryShape.GetDim(0);
  int64_t qSeqlen = queryShape.GetDim(1);
  int64_t qHeadNum = queryShape.GetDim(2);
  int64_t headDim = queryShape.GetDim(3);
  int64_t blockSize = keyShape.GetDim(1);
  int64_t kvHeadNum = keyShape.GetDim(2);
  int64_t maxNumBlocksPerBatch = blockTableShape.GetDim(1);
  float scaleValue = static_cast<float>(1.0 / std::sqrt(1.0 * headDim));
  auto attrs = tiling_context_->GetAttrs();
  if (attrs != nullptr) {
    const auto* attr_scale_value = attrs->GetAttrPointer<float>(SCALE_VALUE_ATTR_INDEX);
    if (attr_scale_value != nullptr && *attr_scale_value > 0.0f) {
      scaleValue = *attr_scale_value;
    }
  }
  int32_t groupSize = qHeadNum / kvHeadNum;

  tiling_data_.set_scaleValue(scaleValue);
  tiling_data_.set_batch(static_cast<uint32_t>(batch));
  tiling_data_.set_qHeads(static_cast<uint32_t>(qHeadNum));
  tiling_data_.set_kvHeads(static_cast<uint32_t>(kvHeadNum));
  tiling_data_.set_headDim(static_cast<uint32_t>(headDim));
  tiling_data_.set_groupSize(static_cast<uint32_t>(groupSize));
  tiling_data_.set_qSeqlen(static_cast<uint32_t>(qSeqlen));
  tiling_data_.set_blockSize(static_cast<uint32_t>(blockSize));
  tiling_data_.set_maxNumBlocksPerBatch(static_cast<uint32_t>(maxNumBlocksPerBatch));
  return ge::GRAPH_SUCCESS;
}

ge::graphStatus TilingCrossAttentionFunc::RunTiling()
{
  // Get platform hardware information
  auto platform_info = platform_ascendc::PlatformAscendC(tiling_context_->GetPlatformInfo());
  cubeCoreNum = platform_info.GetCoreNumAic();
  vecCoreNum = platform_info.GetCoreNumAiv();

  auto ret = FillBasicTilingData();
  if (ret != ge::GRAPH_SUCCESS) {
    return ge::GRAPH_FAILED;
  }

#if defined(CATLASS_ARCH) && (CATLASS_ARCH == 3510)
  return RunTilingA5();
#else
  FillSplitCoreTilingData();
  SetWorkspaces();

  // Save tilingData
  tiling_data_.SaveToBuffer(tiling_context_->GetRawTilingData()->GetData(),
                            tiling_context_->GetRawTilingData()->GetCapacity());
  tiling_context_->GetRawTilingData()->SetDataSize(tiling_data_.GetDataSize());
  tiling_context_->SetBlockDim(tiling_data_.get_usedCoreNum());

  return ge::GRAPH_SUCCESS;
#endif
}

static ge::graphStatus TilingFunc(gert::TilingContext* context)
{
  TilingCrossAttentionFunc tilingObject(context);
  auto ret = tilingObject.RunTiling();

  if (ret != ge::GRAPH_SUCCESS) {
    return ge::GRAPH_FAILED;
  }

  return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(CrossAttention)
    .Tiling(TilingFunc);
}


