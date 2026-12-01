#pragma once

// Ops of the looped-Qwen3.8 gated workspace adapter (docs/looped-qwen38.md). Hidden states are
// contiguous BF16 [H, T] (column t holds H values); adapter matrices and every intermediate are
// FP32. All of them run in FP32 and round once to BF16 on output, as the reference does.

#include <cuda_runtime.h>

#include <cstdint>

namespace ninfer::ops {

// out[n, t] = sum_k w[n, k] * x[k, t]: x FP32 [K, T], w FP32 row-major [N, K], out FP32 [N, T].
void looped_project(const float* x, const float* w, float* out, std::int32_t k, std::int32_t n,
                    std::int32_t t, cudaStream_t stream);

// out[n, t] = sum_k w[n, k] * x[k, t] for BF16 x [K, T] (column stride K), BF16 row-major w [N, K]
// and BF16 out [N, T]; FP32 accumulation. Any T (the raw GDN controls of an adapted layer).
void looped_linear_bf16(const void* x, const void* w, void* out, std::int32_t k, std::int32_t n,
                        std::int32_t t, cudaStream_t stream);

// Causal width-four convolution + SiLU of x (BF16 [C,W,B]) from the windows conv_states[slots[b]]
// (BF16 [C,3,S], device I32 slots [B]) into out (BF16 [C,W,B]), without writing any state. valid
// (device I32 [B], may be null) zeroes each row's tail. A speculative verify that records for
// replay (the adapted GDN input) runs its convolution with this.
void looped_conv1d_silu_slots(const void* x, const void* weight, const void* conv_states,
                              const std::int32_t* slots, const std::int32_t* valid, void* out,
                              std::int32_t c, std::int32_t w, std::int32_t b, cudaStream_t stream);

// The workspace entry's inputs for anchor a and state s (BF16 [H, T]):
//   ns = rmsnorm(s) * norm_s, na = rmsnorm(a) * norm_a           (eps 1e-5, plain weight)
//   cat = [ns; na]                                                FP32 [2H, T]
//   s_hat = ns * rms(a) / rms(ns)                                 FP32 [H, T]   (eps 1e-6)
void looped_entry_prepare(const void* anchor, const void* state, const float* norm_s,
                          const float* norm_a, float* cat, float* s_hat, std::int32_t h,
                          std::int32_t t, cudaStream_t stream);

// out = a + gs * (s_hat - a) + gm * delta, to BF16 [H, T] (out may not alias a).
void looped_entry_finish(const void* anchor, const float* s_hat, const float* delta,
                         const float* gs, const float* gm, void* out, std::int32_t h,
                         std::int32_t t, cudaStream_t stream);

// out = rmsnorm(x) * weight (eps 1e-5, plain weight), FP32 [H, T] from BF16 x.
void looped_rmsnorm(const void* x, const float* weight, float* out, std::int32_t h, std::int32_t t,
                    cudaStream_t stream);

// x = x + kappa * x + gamma * delta, in place on BF16 x [H, T].
void looped_mixer_finish(void* x, const float* delta, const float* gamma, const float* kappa,
                         std::int32_t h, std::int32_t t, cudaStream_t stream);

// LoopCD-Hidden: y = m + omega (m - ref); with rms_match y *= rms(m) / rms(y) (eps 1e-6). BF16
// out [H, T]; out may alias m.
void looped_cd(const void* m, const void* ref, float omega, bool rms_match, void* out,
               std::int32_t h, std::int32_t t, cudaStream_t stream);

} // namespace ninfer::ops
