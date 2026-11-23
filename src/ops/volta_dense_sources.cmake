# Dense NVFP4 / FP8 routes for sm_70, ported from the ninfer-v3-v100 tree (liujun-7788 + our
# patches): QPN prepacked small-T GEMMs for decode/verify, a Volta mma wide-T GEMM, CUTLASS Sm70
# prefill GEMMs, and the load-time prepack permutations. CUTLASS is header-only; point
# NINFER_CUTLASS_DIR at a v4.4.2 checkout (default: /cutlass, the build container's mount).
set(NINFER_CUTLASS_DIR "/cutlass" CACHE PATH "CUTLASS v4.4.2 source tree (headers only)")
set(ninfer_volta_dense_sources
  "${CMAKE_CURRENT_LIST_DIR}/linear/nvfp4/nvfp4_volta_qpn_gemm.cu"
  "${CMAKE_CURRENT_LIST_DIR}/linear/nvfp4/nvfp4_volta_mma_gemm.cu"
  "${CMAKE_CURRENT_LIST_DIR}/linear/nvfp4/nvfp4_cutlass_sm70.cu"
  "${CMAKE_CURRENT_LIST_DIR}/linear/nvfp4/nvfp4_prepack_sm70.cu"
  "${CMAKE_CURRENT_LIST_DIR}/linear_swiglu/nvfp4/nvfp4_linear_swiglu_qpn_split.cu"
  "${CMAKE_CURRENT_LIST_DIR}/linear_swiglu/nvfp4/nvfp4_linear_swiglu_volta_qpn.cu"
  "${CMAKE_CURRENT_LIST_DIR}/linear/fp8/fp8_volta_qpn_gemm.cu"
  "${CMAKE_CURRENT_LIST_DIR}/linear/fp8/fp8_cutlass_sm70.cu"
  "${CMAKE_CURRENT_LIST_DIR}/linear/fp8/fp8_prepack_sm70.cu"
  "${CMAKE_CURRENT_LIST_DIR}/attn_input_proj/fp8/fp8_attn_input_cutlass_sm70.cu"
  "${CMAKE_CURRENT_LIST_DIR}/attn_input_proj/fp8/fp8_attn_input_volta_qpn.cu"
  "${CMAKE_CURRENT_LIST_DIR}/gdn_input_proj/fp8/fp8_gdn_input_cutlass_sm70.cu"
  "${CMAKE_CURRENT_LIST_DIR}/gdn_input_proj/fp8/fp8_gdn_input_volta_qpn.cu"
  "${CMAKE_CURRENT_LIST_DIR}/linear_add/fp8/fp8_linear_add_volta_qpn.cu"
  "${CMAKE_CURRENT_LIST_DIR}/linear_swiglu/fp8/fp8_linear_swiglu_cutlass_sm70.cu"
  "${CMAKE_CURRENT_LIST_DIR}/linear_swiglu/fp8/fp8_linear_swiglu_qpn_split.cu"
  "${CMAKE_CURRENT_LIST_DIR}/volta_dense_routes.cpp")
target_sources(ninfer_ops PRIVATE ${ninfer_volta_dense_sources})
set_source_files_properties(${ninfer_volta_dense_sources} TARGET_DIRECTORY ninfer_ops
  PROPERTIES INCLUDE_DIRECTORIES "${NINFER_CUTLASS_DIR}/include")
