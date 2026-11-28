# Rebase onto the parent: progress

Branch `merged/rebase-parent` (worktree `src-rebase` on DeepThought), pushed to
`madninjaskillz/ninfer-v3-v100`. Goal: ashalliants/ninfer-3090 master plus our V100 dense kernels
(QPN prepack, QPN/CUTLASS NVFP4/FP8) and the whole tensor-parallel stack, with the parent's new
sm_70 work (#600 dp4a verify, #608 tensor-core INT8-KV verify attention, #610, #637 NVFP4/FP8 dp4a
decode and FP16 cuBLAS prefill) kept beside ours, per-op measured at our TP shapes.

## Done

1. Our 43 commits since `c55baf2` (#592), from `merged/tensor-parallel` @ `076ab0c4d`, rewritten
   to the noreply identity (env-filter over `james@ezmuze.co.uk` and `none@local`).
2. `0cfbc07bc`: merge of origin/master `be23dfa09` (v0.21.0, 94 commits). Seven files conflicted,
   all textual:
   - `parameters.cpp`, `load/text.cpp`, `vision_overlay.cpp`: the parent's `TokenEmbedding`
     (`.table`) and `--hot-embedding-rows` beside our head shares and `NINFER_TP_EMBEDDING_HOST`.
     `--hot-embedding-rows` still refuses several ranks (the parent's rule); under TP the pinned
     table stays our env flag.
   - `nvfp4_linear_swiglu_plan.cpp`: our `volta_linear_swiglu` first, then the parent's stream route.
   - `causal_softmax_attention.cpp`, `small_t.cu`: the 12-head TP share (`CausalD256H12Kv2`, INT8
     G64 only) beside the parent's packed-KV flash rule, verify-prompt rule and SM-count argument.
   - `wrapper/linear_swiglu.cpp`: the parent's 34816-row block (cuBLAS scratch) first, then our
     share-shape block.
3. Safety (in the merge commit): the parent's NVFP4/FP8 dp4a stream routes
   (`try_launch_nvfp4_stream`, `try_launch_fp8_stream_tiles`) refuse QPN-prepacked weights; only
   ops/volta_dense reads those. The parent's FP16 cuBLAS prefill already accepts only the artifact
   layouts (`w4_cublas_prefill_supported`).
4. A/B switch: `NINFER_VOLTA_QPN=0` keeps every NVFP4/FP8 weight in the artifact layout, so the
   parent's sm_70 routes serve it; `NINFER_VOLTA_QPN_SKIP=<name parts>` does so per weight name
   (`8567ae0f8` logs each one kept).
5. `d2eb8f155`: a TP rank's verify attention (12 query heads over 2 KV heads) takes the parent's
   FP16 tensor-core INT8-KV kernel (#608) at 1-8 columns, with twice the 24-head split cap. Before,
   it ran as two-token CUDA-core chunks, each reading the cache. `NINFER_SM70_VERIFY_ATTN_HMMA_TP=0`
   keeps the chunks. `1991181a0` adds 12/2 cases to `ninfer_softmax_attention_test`. Not yet run
   on a GPU.
6. Builds (first try, no compile errors): `builds/merged-rebase-0cfbc07bc` (the merge) and
   `builds/merged-rebase-d2eb8f155` (+ 12-head tensor-core verify). Tests binary
   `src-rebase/build-rb-tests` at `1991181a0`. Scripts: `rebase-probe/build.sh serve|tests`
   (dirs `build-rb`, `build-rb-tests`), `rebase-probe/one.sh` (one bench arm, port 18191),
   `rebase-probe/s1.sh` (GPU session).

7. `9b30930f3`: 🟦A's `bb493e8b4` (phase-4 docs) cherry-picked; `merged/tensor-parallel` has nothing
   else past `076ab0c4d`.
8. Go-live prepared (`rebase-probe/`): `golive-compare.py LIVE CAND...` (decode 1 and 4, prefill
   2.2k and 16k, strict no-slower by default, `--tol` for noise; texts vs live), and
   `golive.sh <build dir> "<reason>"` (backs up the live catalog via GET /admin/api/config, points
   `engines.ninfer.builds.merged-tp` at the new dir with the old one as a rollback comment,
   `apply-catalog.sh`, cards-free then merged-dense-tp, checks the running container mounts the new
   dir, `live-check.py`). Rollback: `golive.sh merged-tp-41a96fdc8 "rollback: ..."`.

## Blocked

GPU session 1 (`rebase-probe/s1.sh`, under `gpu.lock`) did not run: `switch-layout.sh cards-free`
was refused by the router ("cards-free would leave no card serving"). No GPU work was done (logs
in `rebase-probe/logs/old-s1-aborted`). The session now aborts and restores if the cards are not
free.

## Next

- Session 1: the TP real test, attention, multi-GPU and selection tests; long-prompt bench arms
  live (`merged-tp-41a96fdc8`) vs the merge vs the merge + 12-head tensor-core verify, and the
  merge with `NINFER_VOLTA_QPN=0`, all at the live flags (MTP 3, 0.55/0.45, 4 lanes).
- Then per-op A/B with `NINFER_VOLTA_QPN_SKIP`, defaults set to the faster path, then go-live.
