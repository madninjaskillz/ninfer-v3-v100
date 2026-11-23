#pragma once

// Dense NVFP4 / FP8 routes for sm_70 (Tesla V100), ported from the ninfer-v3-v100 tree.
//
// Volta has no FP4/FP8 hardware and no BF16 tensor cores, so these routes dequantize to FP16 and
// run on the m8n8k4 FP16 tensor cores:
//   * QPN ("quadpair split-N") GEMMs for T <= 32 (decode, MTP verify, multi-lane rounds). They read
//     weights that were permuted at load into QuantLayout::VoltaQpnPrepacked.
//   * a Volta-mma wide-T GEMM (NVFP4) and CUTLASS Sm70 GEMMs (NVFP4 and FP8) for prefill widths.
// The fork's plan dispatchers call the volta_* entry points below first under NINFER_VOLTA_BUILD;
// the kernels themselves are unchanged from the source tree.

#include "core/arena.h"
#include "core/tensor.h"
#include "core/weight.h"
#include "ninfer/ops/linear.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

#ifdef NINFER_VOLTA_BUILD

namespace ninfer::ops::detail {

// ---- NVFP4 kernels (ops/linear/nvfp4/*volta*, *_sm70) ----------------------------------------
inline constexpr std::int32_t kNvfp4VoltaQpnRowsPerTile = 8;
inline constexpr std::int32_t kNvfp4VoltaQpnMaxTokens   = 32;
void launch_nvfp4_volta_qpn(const Tensor&, const Weight&, Tensor&, cudaStream_t);
[[nodiscard]] bool nvfp4_volta_qpn_supported(std::int32_t n, std::int32_t k,
                                             std::int32_t t) noexcept;
void launch_nvfp4_volta_mma(const Tensor& x, const Weight& w, Tensor& out, WorkspaceArena& ws,
                            cudaStream_t stream, int splits_override = 0);
[[nodiscard]] bool nvfp4_volta_mma_supported(std::int32_t n, std::int32_t k,
                                             std::int32_t t) noexcept;
[[nodiscard]] std::size_t nvfp4_volta_mma_workspace_bytes(std::int32_t n, std::int32_t k,
                                                          std::int32_t t) noexcept;
[[nodiscard]] int nvfp4_volta_mma_splits(std::int32_t n, std::int32_t k, std::int32_t t) noexcept;

void nvfp4_linear_swiglu_volta_qpn_launch(const Tensor& x, const Weight& weight, Tensor& out,
                                          cudaStream_t stream);
[[nodiscard]] bool nvfp4_linear_swiglu_volta_qpn_supported(std::int32_t k, std::int32_t t) noexcept;
void nvfp4_linear_swiglu_qpn_split_launch(const Tensor& x, const Weight& weight, Tensor& out,
                                          float* gate_scratch, float* up_scratch,
                                          void* activation_scratch, cudaStream_t stream);
[[nodiscard]] bool nvfp4_linear_swiglu_qpn_split_supported(std::int32_t k, std::int32_t t) noexcept;

// ---- FP8 row-scale kernels (ops/linear/fp8/*volta*, *_sm70) ------------------------------------
inline constexpr std::int32_t kFp8VoltaQpnRowsPerTile = 8;
inline constexpr std::int32_t kFp8VoltaQpnMaxTokens   = 32;
void fp8_stage_bf16_activation_sm70(const Tensor& x, void* fp16_out, cudaStream_t stream);
void launch_fp8_volta_qpn(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream);
void launch_fp8_volta_qpn_fp16(const Tensor& x, const Weight& weight, const void* x_fp16,
                               Tensor& out, cudaStream_t stream);
[[nodiscard]] bool fp8_volta_qpn_supported(std::int32_t n, std::int32_t k,
                                           std::int32_t t) noexcept;
void fp8_linear_add_qpn_launch(const Tensor& x, const Weight& weight, Tensor& residual,
                               cudaStream_t stream);
void launch_fp8_attn_input_volta_qpn(const Tensor& x, const Weight& weight, Tensor& query,
                                     const void* x_fp16, Tensor& gate, Tensor& key, Tensor& value,
                                     cudaStream_t stream);
void launch_fp8_gdn_input_volta_qpn(const Tensor& x, const Weight& weight, Tensor& qkv, Tensor& z,
                                    const void* x_fp16, cudaStream_t stream);

// ---- Routes (ops/volta_dense_routes.cpp) --------------------------------------------------------
// Each returns false when the weight is not one the Volta routes own (format/layout/shape), and
// the fork's own dispatcher then continues as before.
[[nodiscard]] bool volta_dense_owns(const Weight& weight) noexcept;

bool volta_linear(const Tensor& x, const Weight& weight, Tensor& out, WorkspaceArena* workspace,
                  cudaStream_t stream);
[[nodiscard]] std::size_t volta_linear_workspace_bytes(QType qtype, std::int32_t n,
                                                       std::int32_t k, std::int32_t max_tokens);

bool volta_linear_swiglu(const Tensor& x, const Weight& weight, Tensor& out,
                         WorkspaceArena& workspace, cudaStream_t stream);
[[nodiscard]] std::size_t volta_linear_swiglu_workspace_bytes(QType qtype, std::int32_t max_tokens);

bool volta_linear_add(const Tensor& x, const Weight& weight, Tensor& residual,
                      WorkspaceArena& workspace, cudaStream_t stream);
[[nodiscard]] std::size_t volta_linear_add_workspace_bytes(QType qtype, std::int32_t n,
                                                           std::int32_t k,
                                                           std::int32_t max_tokens);

bool volta_fp8_attn_input(const Tensor& x, const Weight& weight, Tensor& q, Tensor& gate,
                          Tensor& k, Tensor& v, WorkspaceArena* workspace, cudaStream_t stream);
[[nodiscard]] std::size_t volta_fp8_attn_input_workspace_bytes(std::int32_t max_tokens);

bool volta_fp8_gdn_input(const Tensor& x, const Weight& weight, Tensor& qkv, Tensor& z,
                         WorkspaceArena* workspace, cudaStream_t stream);
[[nodiscard]] std::size_t volta_fp8_gdn_input_workspace_bytes(std::int32_t max_tokens);

// Load-time permutation into QuantLayout::VoltaQpnPrepacked (in place, same size).
void nvfp4_prepack_qpn_sm70(Weight& weight, cudaStream_t stream);
void fp8_prepack_qpn_sm70(Weight& weight, cudaStream_t stream);

} // namespace ninfer::ops::detail

#endif // NINFER_VOLTA_BUILD
