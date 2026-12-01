#pragma once

// Looped-Qwen3.8 recurrent depth (docs/looped-qwen38.md): the gated workspace adapter of
// sliderforthewin/Looped-Qwen3.8-27B, ported from the math of its reference implementation.
//
// With T passes the forward pass is
//   prelude  layers [0, cs)                          -> anchor
//   pass 0   layers [cs, ce), unadapted              -> m0
//   pass p   x = entry_p(anchor, m_{p-1}); for each core step i:
//              x = mixer_{p,i}(x, m_{p-1}); x = layer_{cs+i}(x) with pass p's LoRA -> m_p
//   LoopCD   m = m_{T-1} + omega (m_{T-1} - m_ref), RMS-matched to m_{T-1}
//   coda     layers [ce, L) with LoRA on the first coda_lora_layers           -> head
// Pass p's layers are the config's virtual layers (LoopConfig): their own KV cache / recurrent
// state over the source layers' weights. The LoRAs (every pass layer, and the coda) go through
// the ordinary LoRA sites as one always-selected adapter (TextContext::lora_block).

#include "core/arena.h"
#include "core/tensor.h"
#include "models/qwen3_5/config.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <memory>
#include <vector>

namespace ninfer::models::qwen3_5::execution {

class Parameters;
struct LoraParameters;

struct LoopEntryParameters {
    const float* norm_s = nullptr;
    const float* norm_a = nullptr;
    const float* down   = nullptr; // entry_a [R, 2H]
    const float* up     = nullptr; // entry_b [H, R]
    const float* state_gate = nullptr; // tanh(g_state) [H]
    const float* mix_gate   = nullptr; // g_mix [H]
};

struct LoopMixerParameters {
    const float* norm  = nullptr; // [H]
    const float* down  = nullptr; // mix_a [R, H]
    const float* up    = nullptr; // mix_b [H, R]
    const float* gamma = nullptr; // [H]
    const float* kappa = nullptr; // [H]
};

struct LoopParameters {
    LoopConfig config;
    std::int32_t hidden     = 0;
    std::int32_t entry_rank = 0;
    std::int32_t mixer_rank = 0;
    float omega             = 0;
    bool ref_first          = false; // LoopCD reference m0 instead of m_{T-2}
    bool rms_match          = true;
    std::vector<LoopEntryParameters> entries;             // [pass - 1]
    std::vector<std::vector<LoopMixerParameters>> mixers; // [pass - 1][step]
    std::shared_ptr<const LoraParameters> lora;
    DeviceBuffer storage;
};

// Reads NINFER_LOOP_ADAPTER for the model's LoopConfig; null when the model is not looped.
[[nodiscard]] std::shared_ptr<const LoopParameters> load_loop_parameters(const Parameters& parameters);

// Workspace one column-count `t` of the loop's own ops takes at its peak (the persistent hidden
// planes of loop_hidden_planes are separate).
[[nodiscard]] std::size_t loop_scratch_bytes(const LoopParameters& loop, std::int32_t t);
inline constexpr int kLoopHiddenPlanes = 3; // anchor, m_prev, m_ref

void loop_entry(const LoopParameters& loop, std::uint32_t pass, const Tensor& anchor,
                const Tensor& state, Tensor& out, WorkspaceArena& workspace, cudaStream_t stream);
void loop_mix(const LoopParameters& loop, std::uint32_t pass, std::uint32_t step, Tensor& x,
              const Tensor& state, WorkspaceArena& workspace, cudaStream_t stream);
void loop_cd(const LoopParameters& loop, Tensor& m, const Tensor& ref, cudaStream_t stream);

} // namespace ninfer::models::qwen3_5::execution
