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

// A5(Ascend950/DAV_3510) arch guard. Device side uses __NPU_ARCH__ (and also
// accepts the host-injected CATLASS_ARCH) so the A5 path is selected on the
// ascend950 kernel translation unit, where catlass Ascend950 specializations
// (CopyGmToL1/CopyL1ToL0A/...) become visible.
#if (defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)) || (defined(CATLASS_ARCH) && (CATLASS_ARCH == 3510))
#define CA_ARCH35 1
#if !defined(CATLASS_ARCH)
#define CATLASS_ARCH 3510
#endif
#endif

#include "kernel_operator.h"

#if defined(CA_ARCH35)
#include "arch35/a5_cross_attention.h"
#else
#include "cross_attention_catlass_helper.h"
#include "lib/matmul_intf.h"
using namespace AscendC;
#endif

extern "C" __global__ __aicore__ void cross_attention(GM_ADDR query, GM_ADDR key, GM_ADDR value,
                        GM_ADDR block_table, GM_ADDR actual_kv_lens, GM_ADDR attn_out, GM_ADDR workspace, GM_ADDR tiling) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
#if defined(CA_ARCH35)
    // A5(Ascend950/DAV_3510): dispatch into the arch35 catlass example49-ported
    // kernel. The kernel is fully on-chip: workspace is not used; tiling is the
    // CrossAttnA5::CATilingData blob built by the host RunTilingA5.
    CrossAttnA5::CAInferA5Dispatch<DTYPE_QUERY, DTYPE_ACTUAL_KV_LENS>(
        query, key, value, block_table, actual_kv_lens, attn_out, tiling);
#else
    GET_TILING_DATA(tiling_data, tiling);
    GM_ADDR s = workspace;
    GM_ADDR p = workspace + tiling_data.mm1OutSize;
    GM_ADDR oTemp = p + tiling_data.pOutSize;
    CrossAttnKernelParams params{query, key, value, block_table, actual_kv_lens,
                                 s, p, oTemp, attn_out, tiling};

    CallCrossAttention<DTYPE_QUERY, DTYPE_BLOCK_TABLE, DTYPE_ACTUAL_KV_LENS>(params, &tiling_data);
#endif
}
