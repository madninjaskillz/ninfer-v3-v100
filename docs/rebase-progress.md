# Rebase onto the parent: progress

Branch `merged/rebase-parent` (worktree `src-rebase` on DeepThought), pushed to
`madninjaskillz/ninfer-v3-v100`. Goal: ashalliants/ninfer-3090 master plus our V100 dense kernels
(QPN prepack, QPN/CUTLASS NVFP4/FP8) and the whole tensor-parallel stack, with the parent's new
sm_70 work (#600 dp4a verify, #608 tensor-core INT8-KV verify attention, #610, #637 NVFP4/FP8 dp4a
decode and FP16 cuBLAS prefill) kept beside ours, per-op measured at our TP shapes.

## Done

1. Our 43 commits since `c55baf2` (#592), from `merged/tensor-parallel` @ `076ab0c4d`, rewritten
   to the noreply identity (env-filter over `james@ezmuze.co.uk` and `none@local`).
2. Merge of origin/master `be23dfa09` (v0.21.0, 94 commits). Seven files conflicted, all textual:
   - `parameters.cpp`, `load/text.cpp`, `vision_overlay.cpp`: the parent's `TokenEmbedding`
     (`.table`) and `--hot-embedding-rows` beside our head shares and `NINFER_TP_EMBEDDING_HOST`.
     `--hot-embedding-rows` still refuses several ranks (the parent's rule); under TP the pinned
     table stays our env flag.
   - `nvfp4_linear_swiglu_plan.cpp`: our `volta_linear_swiglu` first, then the parent's stream route.
   - `causal_softmax_attention.cpp`, `small_t.cu`: the 12-head TP share (`CausalD256H12Kv2`, INT8
     G64 only) beside the parent's packed-KV flash rule, verify-prompt rule and SM-count argument.
   - `wrapper/linear_swiglu.cpp`: the parent's 34816-row block (cuBLAS scratch) first, then our
     share-shape block.
3. Safety: the parent's NVFP4/FP8 dp4a stream routes (`try_launch_nvfp4_stream`,
   `try_launch_fp8_stream_tiles`) refuse QPN-prepacked weights. The parent's FP16 cuBLAS prefill
   already accepts only the artifact layouts (`w4_cublas_prefill_supported`).
4. A/B switch: `NINFER_VOLTA_QPN=0` keeps every NVFP4/FP8 weight in the artifact layout, so the
   parent's sm_70 routes serve it; `NINFER_VOLTA_QPN_SKIP=<name parts>` does so per weight name.

## Next

- Built: `builds/merged-rebase-0cfbc07bc` (first try, no errors). Then (`rebase-probe/build.sh serve|tests`, dirs `build-rb`, `build-rb-tests`), the TP real
  test, then per-op A/B at the per-rank shapes, then the long-prompt bench against live.
- Candidate: the parent's #608 HMMA verify attention is 24-head only; a TP rank has 12 heads, whose
  small-T route takes at most 2 tokens (an MTP3 verify is two 2-token launches).
