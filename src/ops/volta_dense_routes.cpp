// Route selection for the dense NVFP4 / FP8 Volta kernels (see ops/volta_dense.h).
//
// The width frontiers and chunking mirror the ninfer-v3-v100 plans they come from
// (nvfp4_dispatch, nvfp4_linear_swiglu_plan, nvfp4_linear_add_plan, fp8_dispatch,
// fp8_linear_swiglu_plan, fp8_linear_add_plan, fp8_attn_input_plan, fp8_gdn_input_plan), so a
// request runs the same kernels in the same order and produces the same tokens.

#include "core/weight.h"
#include "ops/volta_dense.h"

#ifdef NINFER_VOLTA_BUILD

#include "core/layout.h"
#include "ninfer/ops/residual_add.h"
#include "ninfer/ops/silu_mul.h"
#include "ops/attn_input_proj/fp8/fp8_attn_input_cutlass_sm70.h"
#include "ops/gdn_input_proj/fp8/fp8_gdn_input_cutlass_sm70.h"
#include "ops/linear/fp8/fp8_cutlass_sm70.h"
#include "ops/linear/nvfp4/nvfp4_cutlass_sm70.h"
#include "ops/linear_swiglu/fp8/fp8_linear_swiglu_cutlass_sm70.h"

#include <algorithm>
#include <cstdint>
#include <optional>
#include <stdexcept>

namespace ninfer::ops::detail {

// Our QPN/cutlass split-swiglu is FP8-only in the fp8 tree; declared here to keep volta_dense.h
// to what the fork's plans need.
void fp8_linear_swiglu_qpn_split_launch(const Tensor& x, const Weight& weight, Tensor& out,
                                        float* gate_scratch, float* up_scratch,
                                        void* activation_scratch, cudaStream_t stream);
[[nodiscard]] bool fp8_linear_swiglu_qpn_split_supported(std::int32_t k, std::int32_t t) noexcept;

namespace {

constexpr std::int32_t kWideMinT = 33; // kVoltaCutlassMinT in every source plan

// Gate/up geometry (Qwen3.6/3.8-27B dense MLP).
constexpr std::int32_t kGateUpRows     = 34816;
constexpr std::int32_t kGateUpInput    = 5120;
constexpr std::int32_t kIntermediate   = kGateUpRows / 2;
// FP8 gate/up chunk of the source tree's A16 route (kFp8LinearSmallTMax<Fp8MlpGateUpGeometry>).
constexpr std::int32_t kFp8GateUpChunk = 4;

constexpr std::int32_t kAttnQRows  = 6144;
constexpr std::int32_t kAttnKvRows = 1024;

bool is_prepacked(const Weight& w) noexcept { return w.layout == QuantLayout::VoltaQpnPrepacked; }

Tensor columns(const Tensor& t, std::int32_t rows, std::int32_t begin, std::int32_t count) {
    auto* base = static_cast<std::uint8_t*>(t.data) +
                 static_cast<std::int64_t>(begin) * rows * sizeof(std::uint16_t);
    return Tensor(base, DType::BF16, {rows, count});
}

std::size_t floor256(std::size_t bytes) { return std::max<std::size_t>(bytes, 256); }

// ---- NVFP4 linear (nvfp4_dispatch.cpp launch_a16, Volta branch) ---------------------------------
void nvfp4_linear(const Tensor& x, const Weight& w, Tensor& out, WorkspaceArena* workspace,
                  cudaStream_t stream) {
    const std::int32_t total_t = x.ne[1];
    if (is_prepacked(w)) {
        // The wide-T Volta-mma GEMM reads the portable layout only; a weight permuted at load
        // (QuantLayout::VoltaQpnPrepacked, every resident NVFP4 matrix) takes CUTLASS, whose
        // dequantizer reads the QPN order, when the workspace holds its FP16 copy, else QPN in
        // 32-column chunks below.
        if (workspace != nullptr && total_t > kNvfp4VoltaQpnMaxTokens) {
            const std::size_t need = nvfp4_cutlass_sm70_workspace_bytes(w.n, w.k, total_t);
            if (workspace->capacity() - workspace->used() >= need) {
                nvfp4_cutlass_sm70_launch(x, w, out, *workspace, stream);
                return;
            }
        }
    } else if (workspace != nullptr && total_t > kNvfp4VoltaQpnMaxTokens &&
        nvfp4_volta_mma_supported(w.n, w.k, total_t)) {
        const std::size_t need = nvfp4_volta_mma_workspace_bytes(w.n, w.k, total_t);
        if (need == 0 || workspace->capacity() - workspace->used() >= need) {
            launch_nvfp4_volta_mma(x, w, out, *workspace, stream);
            return;
        }
    }
    if (!nvfp4_volta_qpn_supported(w.n, w.k, kNvfp4VoltaQpnMaxTokens)) {
        throw std::logic_error("nvfp4 Volta linear: shape has no QPN route");
    }
    for (std::int32_t begin = 0; begin < total_t; begin += kNvfp4VoltaQpnMaxTokens) {
        const std::int32_t active = std::min(kNvfp4VoltaQpnMaxTokens, total_t - begin);
        Tensor in  = columns(x, w.k, begin, active);
        Tensor dst = columns(out, w.n, begin, active);
        launch_nvfp4_volta_qpn(in, w, dst, stream);
    }
}

std::size_t nvfp4_linear_workspace(std::int32_t n, std::int32_t k, std::int32_t max_tokens) {
    if (max_tokens > kNvfp4VoltaQpnMaxTokens && nvfp4_volta_mma_supported(n, k, max_tokens)) {
        return nvfp4_volta_mma_workspace_bytes(n, k, max_tokens);
    }
    return 0;
}

// ---- FP8 linear (fp8_dispatch.cpp launch_a16, Volta branch) -------------------------------------
void fp8_linear(const Tensor& x, const Weight& w, Tensor& out, WorkspaceArena* workspace,
                cudaStream_t stream) {
    if (!fp8_volta_qpn_supported(w.n, w.k, kFp8VoltaQpnMaxTokens)) {
        throw std::logic_error("fp8 Volta linear: shape has no QPN route");
    }
    const std::int32_t chunk = kFp8VoltaQpnMaxTokens;
    std::optional<WorkspaceArena::Scope> scope;
    DeviceSpan activation;
    if (workspace != nullptr) {
        scope.emplace(workspace->scope());
        activation = workspace->alloc_bytes(
            static_cast<std::size_t>(w.k) * std::min(x.ne[1], chunk) * sizeof(std::uint16_t), 256);
    }
    for (std::int32_t begin = 0; begin < x.ne[1]; begin += chunk) {
        const std::int32_t active = std::min(chunk, x.ne[1] - begin);
        Tensor in  = columns(x, w.k, begin, active);
        Tensor dst = columns(out, w.n, begin, active);
        if (activation.data != nullptr) {
            fp8_stage_bf16_activation_sm70(in, activation.data, stream);
            launch_fp8_volta_qpn_fp16(in, w, activation.data, dst, stream);
        } else {
            launch_fp8_volta_qpn(in, w, dst, stream);
        }
    }
}

std::size_t fp8_linear_workspace(std::int32_t k, std::int32_t max_tokens) {
    return static_cast<std::size_t>(k) * std::min(max_tokens, kFp8VoltaQpnMaxTokens) *
           sizeof(std::uint16_t);
}

// ---- Split SwiGLU scratch (both formats) ---------------------------------------------------------
struct SplitScratch {
    DeviceSpan gate;
    DeviceSpan up;
    DeviceSpan activation;
};

template <class Allocator>
SplitScratch allocate_split(Allocator& allocator, std::int32_t tokens) {
    const std::size_t bytes = static_cast<std::size_t>(kIntermediate) * tokens * sizeof(float);
    SplitScratch out;
    out.gate       = allocator.alloc_bytes(bytes, 256);
    out.up         = allocator.alloc_bytes(bytes, 256);
    out.activation = allocator.alloc_bytes(
        static_cast<std::size_t>(kGateUpInput) * tokens * sizeof(std::uint16_t), 256);
    return out;
}

std::size_t split_bytes(std::int32_t tokens) {
    WorkspaceLayoutBuilder layout;
    (void)allocate_split(layout, tokens);
    return layout.peak_bytes(1);
}

std::size_t projected_bytes(std::int32_t rows, std::int32_t tokens) {
    WorkspaceLayoutBuilder layout;
    (void)layout.alloc(DType::BF16, {rows, tokens}, 256);
    return layout.peak_bytes(1);
}

} // namespace

bool volta_dense_owns(const Weight& w) noexcept {
    return is_prepacked(w) && (w.qtype == QType::NVFP4 || w.qtype == QType::FP8_E4M3FN_ROW_BF16);
}

// ---- Linear -------------------------------------------------------------------------------------
bool volta_linear(const Tensor& x, const Weight& w, Tensor& out, WorkspaceArena* workspace,
                  cudaStream_t stream) {
    if (!volta_dense_owns(w)) { return false; }
    if (w.qtype == QType::NVFP4) {
        nvfp4_linear(x, w, out, workspace, stream);
    } else {
        fp8_linear(x, w, out, workspace, stream);
    }
    return true;
}

std::size_t volta_linear_workspace_bytes(QType qtype, std::int32_t n, std::int32_t k,
                                         std::int32_t max_tokens) {
    if (qtype == QType::NVFP4) { return nvfp4_linear_workspace(n, k, max_tokens); }
    if (qtype == QType::FP8_E4M3FN_ROW_BF16) { return fp8_linear_workspace(k, max_tokens); }
    return 0;
}

// ---- LinearSwiGLU -------------------------------------------------------------------------------
bool volta_linear_swiglu(const Tensor& x, const Weight& w, Tensor& out, WorkspaceArena& workspace,
                         cudaStream_t stream) {
    if (!volta_dense_owns(w)) { return false; }
    // The whole gate/up, or a tensor-parallel rank's share of it (its gate rows, then its up rows).
    const bool whole = w.n == kGateUpRows;
    // A share is whole 128-row units of the gate rows and the same of the up rows.
    const bool share = w.n < kGateUpRows && w.n > 0 && w.n % 256 == 0;
    if ((!whole && !share) || w.k != kGateUpInput) {
        throw std::invalid_argument("Volta linear_swiglu: unsupported gate/up shape");
    }
    const std::int32_t intermediate = w.n / 2;
    const std::int32_t t            = x.ne[1];
    if (w.qtype == QType::NVFP4) {
        // T=1..32: two QPN passes into FP32 scratch then the combine; wider: CUTLASS + silu_mul.
        if (nvfp4_linear_swiglu_qpn_split_supported(w.k, t)) {
            auto scope           = workspace.scope();
            SplitScratch scratch = allocate_split(workspace, t);
            nvfp4_linear_swiglu_qpn_split_launch(x, w, out, static_cast<float*>(scratch.gate.data),
                                                 static_cast<float*>(scratch.up.data),
                                                 scratch.activation.data, stream);
            return true;
        }
        auto scope       = workspace.scope();
        Tensor projected = workspace.alloc(DType::BF16, {w.n, t}, 256);
        nvfp4_cutlass_sm70_launch(x, w, projected, workspace, stream);
        silu_mul(projected.slice(0, 0, intermediate),
                 projected.slice(0, intermediate, intermediate), out, stream);
        return true;
    }
    // FP8
    if (t >= kWideMinT) {
        auto scope     = workspace.scope();
        Tensor gate_up = workspace.alloc(DType::BF16, {w.n, t});
        fp8_linear_swiglu_cutlass_sm70_launch(x, w, gate_up, workspace, stream);
        silu_mul(gate_up.slice(0, 0, intermediate), gate_up.slice(0, intermediate, intermediate),
                 out, stream);
        return true;
    }
    for (std::int32_t begin = 0; begin < t; begin += kFp8GateUpChunk) {
        const std::int32_t active = std::min(kFp8GateUpChunk, t - begin);
        Tensor in  = columns(x, w.k, begin, active);
        Tensor dst = columns(out, intermediate, begin, active);
        if (!fp8_linear_swiglu_qpn_split_supported(w.k, active)) {
            throw std::logic_error("fp8 Volta linear_swiglu: no QPN split route");
        }
        auto scope           = workspace.scope();
        SplitScratch scratch = allocate_split(workspace, active);
        fp8_linear_swiglu_qpn_split_launch(in, w, dst, static_cast<float*>(scratch.gate.data),
                                           static_cast<float*>(scratch.up.data),
                                           scratch.activation.data, stream);
    }
    return true;
}

std::size_t volta_linear_swiglu_workspace_bytes(QType qtype, std::int32_t max_tokens) {
    if (qtype == QType::NVFP4) {
        std::size_t need = split_bytes(std::min(max_tokens, kNvfp4VoltaQpnMaxTokens));
        if (max_tokens > kNvfp4VoltaQpnMaxTokens) {
            need = std::max(need, projected_bytes(kGateUpRows, max_tokens) +
                                      nvfp4_cutlass_sm70_workspace_bytes(kGateUpRows, kGateUpInput,
                                                                         max_tokens));
        }
        return need;
    }
    if (qtype == QType::FP8_E4M3FN_ROW_BF16) {
        std::size_t need = split_bytes(std::min(max_tokens, kFp8GateUpChunk));
        if (max_tokens >= kWideMinT) {
            need = std::max(need, projected_bytes(kGateUpRows, max_tokens) +
                                      fp8_linear_swiglu_cutlass_workspace_bytes(
                                          kGateUpRows, kGateUpInput, max_tokens));
        }
        return need;
    }
    return 0;
}

// ---- LinearAdd ----------------------------------------------------------------------------------
bool volta_linear_add(const Tensor& x, const Weight& w, Tensor& residual,
                      WorkspaceArena& workspace, cudaStream_t stream) {
    if (!volta_dense_owns(w)) { return false; }
    const std::int32_t t = x.ne[1];
    if (w.qtype == QType::FP8_E4M3FN_ROW_BF16 && t <= kFp8VoltaQpnMaxTokens) {
        fp8_linear_add_qpn_launch(x, w, residual, stream);
        return true;
    }
    auto scope       = workspace.scope();
    Tensor projected = workspace.alloc(DType::BF16, {w.n, t}, 256);
    if (t >= kWideMinT) {
        if (w.qtype == QType::NVFP4) {
            nvfp4_cutlass_sm70_launch(x, w, projected, workspace, stream);
        } else {
            fp8_cutlass_sm70_launch(x, w, projected, workspace, stream);
        }
    } else {
        // NVFP4, T <= 32: the source plan runs linear() at the A16 policy into its own sub-arena.
        const std::size_t bytes = floor256(nvfp4_linear_workspace(w.n, w.k, t));
        WorkspaceArena sub(workspace.alloc_bytes(bytes, 256));
        nvfp4_linear(x, w, projected, &sub, stream);
    }
    residual_add(projected, residual, stream);
    return true;
}

std::size_t volta_linear_add_workspace_bytes(QType qtype, std::int32_t n, std::int32_t k,
                                             std::int32_t max_tokens) {
    if (qtype != QType::NVFP4 && qtype != QType::FP8_E4M3FN_ROW_BF16) { return 0; }
    if (qtype == QType::FP8_E4M3FN_ROW_BF16 && max_tokens <= kFp8VoltaQpnMaxTokens) { return 0; }
    WorkspaceLayoutBuilder layout;
    (void)layout.alloc(DType::BF16, {n, max_tokens}, 256);
    std::size_t linear_bytes = 0;
    if (max_tokens >= kWideMinT) {
        linear_bytes = qtype == QType::NVFP4
                           ? nvfp4_cutlass_sm70_workspace_bytes(n, k, max_tokens)
                           : fp8_cutlass_sm70_workspace_bytes(n, k, max_tokens);
        // NVFP4 also serves T <= 32 inside this interval through linear().
        if (qtype == QType::NVFP4) {
            linear_bytes = std::max(linear_bytes, floor256(nvfp4_linear_workspace(
                                                      n, k, std::min(max_tokens, 32))));
        }
    } else {
        linear_bytes = floor256(nvfp4_linear_workspace(n, k, max_tokens));
    }
    (void)layout.alloc_bytes(std::max<std::size_t>(linear_bytes, 256), 256);
    return layout.peak_bytes(1);
}

// ---- FP8 attention input projection (query/key/gate/value) --------------------------------------
bool volta_fp8_attn_input(const Tensor& x, const Weight& w, Tensor& q, Tensor& gate, Tensor& k,
                          Tensor& v, WorkspaceArena* workspace, cudaStream_t stream) {
    if (!volta_dense_owns(w) || w.qtype != QType::FP8_E4M3FN_ROW_BF16) { return false; }
    if (x.ne[1] >= kWideMinT) {
        if (workspace == nullptr) {
            throw std::invalid_argument("fp8 Volta attention prefill requires caller workspace");
        }
        fp8_attn_input_cutlass_sm70_launch(x, w, q, gate, k, v, *workspace, stream);
        return true;
    }
    if (!fp8_volta_qpn_supported(w.n, w.k, kFp8VoltaQpnMaxTokens)) {
        throw std::logic_error("fp8 Volta attention problem has no QPN route");
    }
    const std::int32_t chunk = kFp8VoltaQpnMaxTokens;
    std::optional<WorkspaceArena::Scope> scope;
    DeviceSpan activation;
    if (workspace != nullptr) {
        scope.emplace(workspace->scope());
        activation = workspace->alloc_bytes(
            static_cast<std::size_t>(w.k) * std::min(x.ne[1], chunk) * sizeof(std::uint16_t), 256);
    }
    for (std::int32_t begin = 0; begin < x.ne[1]; begin += chunk) {
        const std::int32_t active = std::min(chunk, x.ne[1] - begin);
        Tensor in = columns(x, w.k, begin, active);
        Tensor qc = columns(q, kAttnQRows, begin, active);
        Tensor gc = columns(gate, kAttnQRows, begin, active);
        Tensor kc = columns(k, kAttnKvRows, begin, active);
        Tensor vc = columns(v, kAttnKvRows, begin, active);
        if (activation.data != nullptr) {
            fp8_stage_bf16_activation_sm70(in, activation.data, stream);
        }
        launch_fp8_attn_input_volta_qpn(in, w, qc, activation.data, gc, kc, vc, stream);
    }
    return true;
}

std::size_t volta_fp8_attn_input_workspace_bytes(std::int32_t max_tokens) {
    std::size_t capacity = static_cast<std::size_t>(kGateUpInput) *
                           std::min(max_tokens, kFp8VoltaQpnMaxTokens) * sizeof(std::uint16_t);
    if (max_tokens >= kWideMinT) {
        capacity = std::max(capacity, fp8_attn_input_cutlass_workspace_bytes(max_tokens));
    }
    return capacity;
}

// ---- FP8 GDN input projection (qkv/z) -----------------------------------------------------------
bool volta_fp8_gdn_input(const Tensor& x, const Weight& w, Tensor& qkv, Tensor& z,
                         WorkspaceArena* workspace, cudaStream_t stream) {
    if (!volta_dense_owns(w) || w.qtype != QType::FP8_E4M3FN_ROW_BF16) { return false; }
    if (x.ne[1] >= kWideMinT) {
        if (workspace == nullptr) {
            throw std::invalid_argument("fp8 Volta GDN prefill requires caller workspace");
        }
        fp8_gdn_input_cutlass_sm70_launch(x, w, qkv, z, *workspace, stream);
        return true;
    }
    if (!fp8_volta_qpn_supported(w.n, w.k, kFp8VoltaQpnMaxTokens)) {
        throw std::logic_error("fp8 Volta GDN problem has no QPN route");
    }
    const std::int32_t chunk = kFp8VoltaQpnMaxTokens;
    std::optional<WorkspaceArena::Scope> scope;
    DeviceSpan activation;
    if (workspace != nullptr) {
        scope.emplace(workspace->scope());
        activation = workspace->alloc_bytes(
            static_cast<std::size_t>(w.k) * std::min(x.ne[1], chunk) * sizeof(std::uint16_t), 256);
    }
    for (std::int32_t begin = 0; begin < x.ne[1]; begin += chunk) {
        const std::int32_t active = std::min(chunk, x.ne[1] - begin);
        Tensor in  = columns(x, w.k, begin, active);
        // A tensor-parallel share has fewer rows of both.
        Tensor qc  = columns(qkv, qkv.ne[0], begin, active);
        Tensor zc  = columns(z, z.ne[0], begin, active);
        if (activation.data != nullptr) {
            fp8_stage_bf16_activation_sm70(in, activation.data, stream);
        }
        launch_fp8_gdn_input_volta_qpn(in, w, qc, zc, activation.data, stream);
    }
    return true;
}

std::size_t volta_fp8_gdn_input_workspace_bytes(std::int32_t max_tokens) {
    std::size_t capacity = static_cast<std::size_t>(kGateUpInput) *
                           std::min(max_tokens, kFp8VoltaQpnMaxTokens) * sizeof(std::uint16_t);
    if (max_tokens >= kWideMinT) {
        capacity = std::max(capacity, fp8_gdn_input_cutlass_workspace_bytes(max_tokens));
    }
    return capacity;
}

} // namespace ninfer::ops::detail

#endif // NINFER_VOLTA_BUILD
