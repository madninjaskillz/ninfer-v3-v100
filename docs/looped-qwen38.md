# Looped Qwen3.8-27B (gated-workspace adapter)

ninfer runs the "Looped-Qwen3.8-27B" adapter (`ckpt_final` / `v3.1/ckpt_200` safetensors, F32,
LoopConfig `mode = gated_workspace`) on the dense Qwen3.8-27B. This page writes down the math the
engine implements and how it maps onto the engine. It was written from the adapter's published
weights and config and from reading the reference implementation as documentation. No reference
code is used or run.

## Usage

```
ninfer-serve qwen3_8_27b_nvfp4.ninfer --loop-t 3 --loop-adapter v3.1/ckpt_200.safetensors \
    [--loop-omega 0.15] [--loop-cd-ref prev|first] [--spec mtp --draft-tokens 3 [--mtp-pre-norm]] ...
```

- **Flags.**
  - `--loop-t N`: N = 1 is the base model, bit for bit; N = 2..8 runs N passes over the core.
  - `--loop-omega F`: the LoopCD-Hidden weight. It defaults to 0.15 when N >= 3 and to 0 otherwise.
  - `--loop-cd-ref`: the LoopCD reference pass. It defaults to `prev`.
  - `--spec mtp`: MTP speculative decoding through the looped passes (the only drafter allowed with N > 1).
  - `--mtp-pre-norm`: the MTP head reads the last layer's output before the final norm. Use it with a head calibrated that way, such as the adapter's `model-mtp.safetensors` (see "MTP" below).
- **Environment variables.** The flags set `NINFER_LOOP_T`, `NINFER_LOOP_ADAPTER`, `NINFER_LOOP_OMEGA` and `NINFER_LOOP_CD_REF`. The model loader reads those, so the variables also work on their own. Two more are read:
  - `NINFER_LOOP_CD_RMS_MATCH` (default 1);
  - `NINFER_LOOP_CLAMP_PASS_IDX` (default: clamp when the JSON has `T_max`).
- **Sibling JSON.** The loader reads the `.json` next to the safetensors for `loop_config` and `T_max`.

## The math

Notation:

| Symbol | Meaning |
|---|---|
| L = 64 | layers |
| [cs, ce) = [24, 40) | the core |
| C = 16 | core steps |
| H = 5120 | hidden width |
| `rms(v)` | `sqrt(mean(v^2) + eps)` |
| `rmsnorm(v)` | `v / rms(v)` (eps 1e-5), times a plain weight, not `1 + w` |

Per token column, with T passes:

1. **Prelude.** Layers 0..23 run as usual. The result is the anchor `a`.
2. **Pass 0.** Core layers 24..39 run unadapted, and the result is `m_0`.
3. **Each pass p = 1..T-1.** The pass starts from `m_{p-1}`.
   - **Workspace entry** (all FP32, one rounding to BF16):
     - `ns = rmsnorm(m_{p-1}) * entry.norm_s` and `na = rmsnorm(a) * entry.norm_a`;
     - `s_hat = ns * rms(a) / rms(ns)` (eps 1e-6);
     - `delta = entry.up . (entry.down . [ns; na])`, with rank 128;
     - `x = a + tanh(g_state[p]) * (s_hat - a) + g_mix[p] * delta`.
   - **For each core step i**, the mixer runs first and then the layer:
     - `u = rmsnorm(m_{p-1}) * mix_i.norm`;
     - `x = x + kappa_{p,i} * x + gamma_{p,i} * (mix_i.up . (mix_i.down . u))`;
     - then layer `24 + i` runs on `x` with its pass-p LoRA. It keeps its **own** KV cache and GDN state for this pass, separate from pass 0 and from the other passes.
   - The result is `m_p`.
4. **LoopCD-Hidden.**
   - `m = m_{T-1} + omega * (m_{T-1} - ref)`, where `ref = m_{T-2}` (prev) or `m_0` (first).
   - With RMS matching (the default), `m *= rms(m_{T-1}) / rms(m)` (eps 1e-6).
   - It is skipped when omega = 0.
5. **Coda.** Layers 40..63. Layers 40..51 carry the coda LoRA, but only when T > 1.

**Per-pass gates.**
- Each table has 7 slots, indexed by `p_idx = p - 1` and `rem_idx = T - 1 - p`. When the JSON has `T_max`, the indices are clamped to `T_max - 2`.
- The entry gates `g_state`, `g_mix` and the mixer gates `gamma`, `kappa` are vectors over H. They are picked by `p_idx`, or by `(p_idx, rem_idx)` where the tensor has both axes.

**LoRA.**
- The LoRA has rank 16 and alpha 32, so the scale is 2.
- The pass conditioning folds into B, one factor per rank column: `B_eff = B * 2 * (1 + pass_delta[p_idx] + rem_delta[rem_idx])`.
- Targets:
  - attention `q_proj` (HF layout: q and gate interleaved per head), `k_proj`, `v_proj`, `o_proj`;
  - GDN `in_proj_qkv`, `in_proj_a`, `in_proj_b`, `out_proj`;
  - MLP `up_proj` and `down_proj`; there is no gate LoRA.

**Cost.** Each extra pass runs 16 more layers. T = 3 runs 96 layer evaluations instead of 64 (1.5×). It also keeps 32 more layers of KV (8 attention layers) and of GDN state (24 linear layers). LoopCD costs only an elementwise pass.

## Engine mapping

- **Virtual layers.**
  - `apply_loop` (config.cpp) appends (T-1)×16 *virtual layers* to the text config.
  - Each has the source layer's mixer kind and a fresh compact cache index, so the existing KV pools, GDN state pools, state images and pause/replay size themselves to the larger layer count.
  - Virtual layer `64 + (p-1)*16 + i` binds the same weights as layer `24 + i` (load/text.cpp, parameters.cpp), so no weights are copied.
- **Run order.** `run_stage_layers` runs prelude → core → for each pass (entry, then per step: mixer + virtual layer) → LoopCD → coda. The anchor and the previous pass's output are two (or three) BF16 planes in the step workspace.
- **LoRA.**
  - The loop LoRA is packed as one always-selected adapter (`pack_lora_parameters`) over the extended layer list, with the per-pass gates already folded into B.
  - Two GDN sites were added for it: `gdn_input`, a three-output site (qkv, a, b) on the primal-basis input, and `gdn_output`.
  - An adapted GDN layer runs the unfused projection → LoRA → conv/gating route. Layers without LoRA keep their fused kernels, so T = 1 is the base model exactly.
- **Entry, mixer and LoopCD ops.** These live in `src/ops/looped` and are FP32 throughout, with one BF16 rounding per output.

## Limits

- One GPU only. Tensor parallelism, pipeline stages, user LoRAs and steering are refused with a looped model.
- Speculative decoding: MTP only. DFlash/DFlash2/DSpark and `--ngram-draft-tokens` are refused at startup with N > 1.
- Prefix reuse is turned off for T > 1.
  - With the loop LoRA loaded, a request that resumed from a reused prefix gave visibly wrong logits.
  - This happened even with an all-zero adapter on the MLP sites only; with `--no-prefix-reuse` the output matches the base.
  - This happened even with an all-zero adapter on the MLP sites only; it was most likely the wide-T NVFP4 bug below, but it has not been retested, so reuse stays off.
- An adapted MLP runs its gate/up projection through plain `linear` (to add the LoRA into the plane before SiLU). On Volta, `linear` for T > 32 took the Volta-mma GEMM, which reads only the portable NVFP4 layout, while every resident matrix is permuted at load into the QPN order. Prefill chunks over 32 tokens got a garbage plane, so the model lost prompt details. `nvfp4_linear` now sends prepacked weights to the CUTLASS route (whose dequantizer reads the QPN order), or QPN in 32-column chunks. The base model never hit this: its MLP uses `linear_swiglu`.

## Validation

- **T unset or 1.** Greedy text is byte-identical to the stock build: four prompts, 200 tokens each.
- **T = 3 with an all-zero adapter.** The same tensors and config with zero data make every pass reproduce pass 0. Top-4 logprobs match the stock build to BF16 rounding: the same top tokens, with differences ≤ 0.13 on tail tokens. This checks the virtual-layer caches, the run order, the entry/mixer/CD ops and the LoRA routes end to end.
- **Layer-40 MLP vs Hugging Face BF16.** On real prefill requests (T = 38 and 51) ninfer's MLP output matches the HF BF16 weights applied to ninfer's own input at cos 0.993-0.999 after the fix (cos ~0 before it).
- **v3.1 at T = 2.** The three detail probes (a train time, a capital, a pet's name) are answered correctly.

## Bench (2026-12-01, V100 32 GB, one request, greedy)

Ten self-written Python tasks with unit tests, thinking on, 4,096-token cap. The base is the same stock NVFP4 file with no speculative decoding.

| Run | Card | Decode tok/s | Pass | Mean tokens | Wall |
|---|---|---|---|---|---|
| Base (no spec) | A | 33.2 | 9/10 | 1,797 | 544 s |
| T = 2 | B | 21.6 | 9/10 | 1,425 | 661 s |
| T = 3 | A | 19.4 | 9/10 | 1,684 | 869 s |
| Base + DFlash2 (reference) | B | 52.5 | 8/10 | 1,979 | 226 s |

Each run failed a different task. Every run except the DFlash2 one hit the token cap on one task; the DFlash2 run hit it on two. Ten tasks are too few to show a quality difference. T = 2 used about 20% fewer tokens than the base, but at 65% of the decode speed its wall time was longer.

## MTP (2026-12-01)

A verify round records ReplaySSM transitions for every GDN layer, the virtual ones included. An adapted GDN layer, which runs the unfused projection, records its adapted convolution inputs. Its convolution reads the source windows without writing state (`looped_conv1d_silu_slots`). Rejected drafts therefore need no extra rollback: the commit replays the accepted prefix of every pass, and attention KV past the accepted position is overwritten.

**Lossless check.** Six prompts, greedy, thinking on, 400 tokens; the same results on either card.

| Run | Same text as no MTP | Acceptance |
|---|---|---|
| T = 3, base head | 5/6 | 74% |
| T = 4, base head | 5/6 | 77% |
| T = 3, their head (`--mtp-pre-norm`) | 5/6 | 66% |
| T = 4, their head | 5/6 | 70% |
| Base model (no loop), MTP | 3/6 | 80% |

Each divergence is a single token flip deep in the text, after hundreds of identical characters. The stock model's own MTP diverges more often, because a verify row and a width-one decode step round differently. So the looped verify is as lossless as the engine's MTP generally is.

**Their MTP head.** The adapter's `model-mtp.safetensors` is the standard 15-tensor head, calibrated on the looped model. It reads the hidden before the final norm, hence `--mtp-pre-norm`, and stores five RMSNorm weights as effective gammas, which `replace_mtp` converts. Against the artifact's own head the weights match at cos 0.988–1.000. `python3 -m tools.artifact.replace_mtp BASE model-mtp.safetensors OUT` writes an artifact copy with it. On this NVFP4 base it accepted fewer drafts than the base head, so the bench uses the base head.

**Bench.** Same ten tasks as above, all runs on card A (V100-SXM3), one request. "Base, no spec" is the earlier run on the same card.

| Run | tok/s | Acceptance | Pass | Mean tokens | Wall |
|---|---|---|---|---|---|
| T = 3 + MTP (3 drafts) | 48.3 | 63.2% | 9/10 | 1,759 | 364 s |
| T = 4 + MTP (3 drafts) | 41.6 | 65.6% | 9/10 | 1,409 | 339 s |
| T = 3, no spec | 19.4 | — | 9/10 | 1,684 | 869 s |
| Base + MTP (3 drafts) | 81.1 | 64.1% | 10/10 | 1,688 | 208 s |
| Base + DFlash2 (7 drafts) | 97.7 | 43.5% | 8/10 | 1,979 | 203 s |
| Base, no spec (earlier run) | 33.2 | — | 9/10 | 1,797 | 544 s |

MTP makes the looped model 2.5 times faster (T = 3: 869 s to 364 s). T = 4 + MTP used the fewest tokens and had the shortest looped wall time. Both are still slower than the base model with MTP or DFlash2. Ten tasks are too few to show a quality difference.

