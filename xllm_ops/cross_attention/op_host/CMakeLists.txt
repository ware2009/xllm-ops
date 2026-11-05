# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
add_op_to_compiled_list()

if (BUILD_OPEN_PROJECT)
    target_sources(op_host_aclnn PRIVATE
        cross_attention_def.cpp
    )
endif()

# Dynamically select CATLASS_ARCH based on the SOC being built. The reliable
# variable is ASCEND_COMPUTE_UNIT (e.g. "ascend950"); accept SOC_VERSION too.
# - A5 (ascend950 / ascend310p5): use the catlass example49-ported arch35 kernel
#   (Ascend950 specializations: MmadFAIQK/PV Tla, EpilogueAscend950FASoftmax...).
# - Legacy A2/A910B: keep the original AtlasA2 FAI blocks (CATLASS_ARCH == 2201).
string(TOLOWER "${SOC_VERSION}" _CA_SOC_LOWER)
string(TOLOWER "${ASCEND_COMPUTE_UNIT}" _CA_UNIT_LOWER)
if(_CA_SOC_LOWER MATCHES "ascend950" OR _CA_SOC_LOWER MATCHES "ascend310p5"
   OR _CA_UNIT_LOWER MATCHES "ascend950" OR _CA_UNIT_LOWER MATCHES "ascend310p5")
    set(CA_CATLASS_ARCH_DEF "-DCATLASS_ARCH=3510")
    set(_CA_IS_A5 TRUE)
else()
    set(CA_CATLASS_ARCH_DEF "-DCATLASS_ARCH=2201")
    set(_CA_IS_A5 FALSE)
endif()

add_ops_compile_options(
    OP_NAME CrossAttention
    OPTIONS --cce-auto-sync=on
            -Wno-deprecated-declarations
            -Werror
            ${CA_CATLASS_ARCH_DEF}
            -I${CANN_3RD_LIB_PATH}/catlass/include
            -I${CMAKE_CURRENT_LIST_DIR}/../
)

# The host tiling object is compiled into a framework-aggregated OBJECT library
# (ophost_xllm_tiling_obj) defined elsewhere, so per-source COMPILE_DEFINITIONS
# from this subdir cannot reach it. Instead generate a per-build config header
# next to the tiling sources; the A5 build gets `#define CATLASS_ARCH 3510`
# (compiles the arch35 branch + reserved tiling blob) while other builds get an
# empty header (legacy layout unchanged). The tiling sources include this header
# via a same-dir relative path.
if(_CA_IS_A5)
    set(CA_ARCH_CONFIG_BODY "#define CATLASS_ARCH 3510")
else()
    set(CA_ARCH_CONFIG_BODY "")
endif()
configure_file(
    ${CMAKE_CURRENT_SOURCE_DIR}/ca_arch_config.h.in
    ${CMAKE_CURRENT_SOURCE_DIR}/ca_arch_config.h
    @ONLY
)

if (NOT BUILD_OPS_RTY_KERNEL)
    add_modules_sources(OPTYPE cross_attention ACLNNTYPE aclnn)
endif()
