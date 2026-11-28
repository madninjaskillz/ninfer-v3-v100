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

## Session 1 (2026-11-28 12:34-12:50, `rebase-probe/logs/*-s1-*`, `res.jsonl`, `res-text.jsonl`)

Live flags (MTP 3, `--lm-head-draft`, `--tensor-split 0.55,0.45`, 4 lanes, 131072, INT8 KV, vision
off), the same prompts on every arm; 2 reps for decode and prefill, 1 for the long prompts.
`golive-compare.py s1-live s1-new s1-hmma`:

| metric | live 41a96fdc8 | merge 0cfbc07bc | merge + 12-head TC verify d2eb8f155 |
|---|---|---|---|
| MTP decode, 1 request (reps) | 96.1 (98.5, 93.8) | 96.2 (95.9, 96.5) | 94.5 (92.5, 96.5) |
| MTP decode, 4 requests total | 212.5 | 211.6 | 213.4 |
| prefill ~2.2k tokens | 1308.2 | 1308.3 | 1311.8 |
| prefill ~16k tokens | 1315.0 | 1312.4 | 1312.0 |
| decode after a 1,656-token prompt | 95.9 | 95.8 | 98.0 |
| decode after a 12,420-token prompt | 80.5 | 80.6 | 86.0 |

- Text: the merge gives the same long-prompt summaries as live at both sizes; d2eb8f155 gives the
  same at 1,656 tokens and parts at char 614/1385 at 12,420 (the attention sum order changes).
  Short decodes part from live where live's own reps part (char 404 etc., the FP32 partial order).
- Strict no-slower (tolerance 0): both candidates FAIL on at least one row, every gap within the
  run-to-run spread (live's own two 1-request reps differ by 5%).
- `NINFER_VOLTA_QPN=0` under TP does not start: "text/layers/0 verify tensor-parallel columns=4:
  fp8 linear: unsupported shape". The parent's sm_70 routes have no TP share shapes, so per-op A/B
  of those routes under TP needs their share shapes added first.
- The GPU tests did not launch (the test name was passed to docker before the image); session 2
  (`s2.sh`) reran them.
- Live restored to merged-dense-tp, live-check PASS (1 request 105.1, 4 requests 227.2 total).

## Session 2 (2026-11-28 13:18-13:58, `rebase-probe/logs/*-s2-*`): GPU tests at 1991181a0

All pass: `ninfer_qwen3_5_stages_real_test` with `NINFER_TEST_TENSOR_PARALLEL_ONLY=1` (TP two ranks,
eager, uneven FFN split, MTP: short, long, continuation and exact repeat identical),
`ninfer_softmax_attention_test` (with the new 12/2 tensor-core verify cases),
`ninfer_multi_gpu_test`, `ninfer_artifact_selection_test`. Live restored, live-check PASS.

## Go-live decision (2026-11-28 14:02)

The rule is strict no-slower vs 41a96fdc8 (`golive-compare.py`, tolerance 0). Neither 0cfbc07bc nor
d2eb8f155 passes, so this branch did not go live. Per the user's catalog decision the live
`merged-dense-tp` went to 6 lanes x 131072 with `NINFER_TP_EMBEDDING_HOST=1` on
`builds/merged-tp-076ab0c4d` (merged/tensor-parallel), via `rebase-probe/golive6.sh` +
`catalog-6lane.py` (new build key `merged-tp-6lane`, new profile `ninfer-merged-tp-6lane`, the layout
on it; `merged-tp` = 41a96fdc8 and `ninfer-merged-tp-4lane` kept for rollback).
Startup: `KV 786,432 tokens, int8 | pages 12,288/12,288 | free 3.24 GiB`, `6 active + 6 extra device
states`. Live-check PASS. Router slots A1-A6.

Open: the gateway still admits 4 at once on A (`/status` lanes 4; a 6-request test ran 4 + queued
2). `overlay()` in orca-router `control/startup.rs` never copies the running profile's lanes into
`upstreams[card].lanes`, which stays at the static `router.json` value (A=4).

## Session 3 (2026-11-28 15:37-16:02, `rebase-probe/logs/*-r[123]-*`): 3 interleaved rounds at the live 6-lane config

Both arms: 6 lanes x 131072, `--device-state-slots 6`, `NINFER_TP_EMBEDDING_HOST=1`, 0.55/0.45, MTP 3,
vision on; order live, rebase, live, rebase, live, rebase. `rep3-compare.py live rb`. Each round value
is the mean of the bench's 2 internal reps; spread = (max-min)/mean over the 3 rounds, the larger arm's.

| metric | live 076ab0c4d (rounds) | mean | rebase d2eb8f155 (rounds) | mean | delta | spread |
|---|---|---|---|---|---|---|
| decode, 1 request | 93.6/93.5/93.6 | 93.6 | 94.7/94.7/94.7 | 94.7 | +1.2% | 0.1% |
| decode, 4 requests total | 213.4/212.1/214.1 | 213.2 | 214.1/214.1/215.4 | 214.5 | +0.6% | 0.9% |
| decode, 6 requests total | 228.5/227.9/230.8 | 229.1 | 233.2/231.4/234.2 | 232.9 | +1.7% | 1.3% |
| prefill ~2.2k | 1306.5/1307.2/1309.7 | 1307.8 | 1308.5/1310.6/1304.9 | 1308.0 | +0.0% | 0.4% |
| prefill ~16k | 1311.2/1310.8/1310.5 | 1310.8 | 1310.5/1311.4/1309.8 | 1310.5 | -0.0% | 0.1% |
| decode after a 1,656-token prompt | 95.8/95.8/95.8 | 95.8 | 97.9/97.8/97.8 | 97.9 | +2.2% | 0.1% |
| decode after a 12,420-token prompt | 80.3/80.4/80.4 | 80.4 | 86.1/86.0/86.0 | 86.0 | +7.0% | 0.1% |

PASS on every row. Text: 1,656-token summary identical; 12,420-token summary parts at char 614/1385
in every round (sum order) and stays coherent. KV on the rebase build: `786,432 tokens, int8 | pages
12,288/12,288 | free 3.24 GiB`.

## Live (2026-11-28 16:07)

`merged-dense-tp` runs `builds/merged-rebase-d2eb8f155` (build key `merged-tp-rb6`, profile
`ninfer-merged-tp-rb6`): 6 lanes x 131072, `NINFER_TP_EMBEDDING_HOST=1`, 0.55/0.45, MTP 3, images.
Startup KV 786,432 tokens (6 x 131072), free 3.16 GiB. Live-check PASS (aliases as before), router
`/status` lanes 6, slots A1-A6, 6 concurrent chats through :8010 all admitted (max in flight 6,
queued 0). Rollback: the layout back on `ninfer-merged-tp-6lane` (076ab0c4d); `ninfer-merged-tp-4lane`
(41a96fdc8) kept too. Catalog backup `rebase-probe/golive/live-before-20261128-160355.toml`.

## DFlash2 drafter: session 4 (2026-11-28 19:08-19:18, single card A, `rebase-probe/logs/*-s4-*`, `dfres.jsonl`)

- Already on this branch from the parent: #605 (drafter linears on dp4a), #610, #625, #647.
- No download: our `qwen3_8_27b_piadapted_abl_nvfp4.v3fork.ninfer` and the base
  `qwen3_8_27b_nvfp4.ninfer` both carry the `dflash2` component (5 sliding-window layers, taps target
  layers 5/19/33/47/61, mask token 248070).
- The parent's 147 code / 190 JSON are on the Q4/Q5 groupwise 27B; its NVFP4 QAD figures are DFlash2
  116 vs MTP3 90 on code.
- Under TP: refused at startup (`startup.cpp`: "--tensor-parallel does not run a masked drafter";
  `run_tensor_parallel` throws on a feature tap). Under TP rank 0 holds a full copy of the residual after
  every layer, so the tap can capture there as stage 0 does; the drafter runs whole on rank 0.

Build d2eb8f155 on card A, 65,536 context, 2 lanes, INT8 KV, greedy, 400 tokens, 2 reps (identical
to 0.1 tok/s); MTP3 = `--spec mtp --draft-tokens 3 --lm-head-draft`, DFlash2 = `--spec dflash2
--draft-tokens 7 --lm-head-draft --ngram-draft-tokens 15`. Decode tok/s (acceptance):

| prompt | ours MTP3 | ours DFlash2 | base MTP3 | base DFlash2 |
|---|---|---|---|---|
| code | 98.6 (0.83) | **141.8** (0.69) | 95.3 (0.79) | 125.8 (0.59) |
| JSON | 106.5 (0.92) | **159.2** (0.77) | 107.0 (0.93) | 172.3 (0.86) |
| agent (tools, thinking) | 99.5 (0.85) | **137.1** (0.62) | 91.3 (0.76)* | 104.0 (0.47)* |
| chat (travel plan) | 67.8 (0.46) | 68.3 (0.26) | 64.3 (0.42) | 61.2 (0.21) |
| think (arithmetic) | 89.8 (0.72) | **126.2** (0.59) | 93.5 (0.77) | 139.6 (0.66) |

\* the base model stops after 145-218 tokens here. Texts: DFlash2 parts from MTP3's at different
chars (the verify width changes sum order), JSON identical, all coherent; the agent prompt's tool
call is the same `read_file`. Drafter memory on one card: runtime 6.00 -> 7.56 GiB, free 5.94 ->
4.00 GiB at 2 lanes.

## DFlash2 under tensor parallelism (sessions 5-6, 2026-11-28 19:23-20:21)

Code: `0b6f40091` (rank 0 captures the feature layers from its replica of the residual and runs the
drafter whole; no refusal) and `e7830ae8d` (narrower rounds, e.g. n-gram copy rounds, over several
StateImage shards: per-shard narrowed ReplaySSM records and folds). Verify attention for TP's
12-head share: 3-8 columns per request on the tensor-core kernel, 9-16 on the chunked CUDA-core
path (as on one card).

TP real tests (`test-s6-real-tp.log`, build e7830ae8d tree = `builds/merged-rebase-49a3473d4`): all
rows identical, including the new ones: DFlash2 (graphs), DFlash2 eager, DFlash2 + n-gram copies on
a 0.55/0.45 split.

One arm each at the live 6-lane config (131072, `--device-state-slots 6`,
`NINFER_TP_EMBEDDING_HOST=1`, 0.55/0.45, vision), single rep, so indicative only:

| | MTP3 (d2eb8f155) | DFlash2 K7 + n-gram 15 | DFlash2 K7 |
|---|---|---|---|
| dfbench code, 1 request | 125.9 | 171.3 | 171.1 |
| dfbench JSON | 136.5 | 202.2 | 209.4 |
| dfbench agent | 122.9 | 192.8 | 174.2 |
| dfbench chat | 77.8 | 82.4 | 82.2 |
| dfbench think | 114.1 | 145.1 | 144.9 |
| essay decode, 1 request (2 reps) | 93.2 / 96.5 | 95.1 / 91.3 | 94.5 / 90.9 |
| essay decode, 4 requests total | 210.2 / 216.2 | 130.0 / 133.3 | 130.0 / 134.1 |
| essay decode, 6 requests total | 225.1 / 236.3 | 79.3 / 83.6 | 78.7 / 84.8 |
| KV tokens (of 786,432) | 786,432 | 581,376 | 604,416 |

- 1 request: +36% code, +48-53% JSON, +42-57% agent, +6% chat, +27% think; essay prose level.
- Batched decode collapses: 4 requests -38%, 6 requests -65%. GPU-bound (host 0.3-0.9%). The
  parent's own single-V100 record shows the same (two requests total: MTP3 122.0-122.8, DFlash2
  74.0-74.2), so it is DFlash2's batch scaling on sm_70, not tensor parallelism.
- KV falls short of 6 x 131072 by 23-26% (drafter state and wider round workspace on rank 0).
- Not live: the 6-request total collapses.

## DFlash2 batched profile (sessions 7-9, 2026-11-28 20:33-20:54, `rebase-probe/logs/nsys/`)

nsys 2024.6.2 (image `local/ninfer-3090-nsys:cuda12.8.1` = build image + `nsight-systems-cli`),
`--trace=cuda,nvtx --cuda-graph-trace=node`, one capture per essay decode window (`tpbench.py --dec N`,
384 tokens each) at the live 6-lane config, 0.55/0.45. Scripts `s9.sh`, `kern.py`, `cats.py`. Profiler
cost is small: MTP3 6 requests 226.8 under nsys vs 225-236 unprofiled. Rounds = `recurrent_fold_kernel`
launches; tokens/round = total tok/s x wall ms/round (derived).

GPU ms per round, rank 0 (card A):

| | MTP3 n1 | DF2 n1 | MTP3 n4 | DF2 n4 | MTP3 n6 | DF2 n6 |
|---|---|---|---|---|---|---|
| total tok/s (this capture) | 87.0 | 90.5 | 207.1 | 131.3 | 226.8 | 80.5 |
| wall ms / round | 30.4 | 35.7 | 48.9 | 89.6 | 66.3 | 203.3 |
| verify linears, QPN/dp4a | 18.05 | 19.93 | 28.60 | 46.80 | 39.75 | 15.23 |
| verify linears, FP16 dequant + cuBLAS | - | - | - | - | - | 111.33 |
| drafter forward (rank 0 only) | 1.20 | 4.17 | 1.31 | 11.77 | 1.36 | 30.82 |
| DFlash2 candidate top-k (`q4_m64_linear_topk`) | - | <0.5% | - | 6.84 | - | 9.40 |
| TP exchanges (reduce) | 1.78 | 2.81 | 5.13 | 9.15 | 7.26 | 13.13 |
| GDN record/fold/recurrent | 1.35 | 1.74 | 2.51 | 3.31 | 3.41 | 3.64 |
| verify attention | 1.21 | 1.14 | 1.58 | 1.89 | 1.90 | 2.50 |
| sampling + acceptance | <0.5% | <0.5% | <0.5% | <0.5% | <0.5% | <0.5% |
| rank 1 busy ms / round | 24.3 | 27.8 | 40.5 | 65.3 | 55.9 | 150.6 |

Per-request essay acceptance in the DFlash2 server log: 24-32%.

Causes, 6 requests (share of the 203 ms DFlash2 round):
1. **Verify linears fall off the QPN fast path: 111 ms, 55%.** 6 x (1+7) = 48 rows > 32
   (`kNvfp4VoltaQpnMaxTokens`, `kFp8VoltaQpnMaxTokens`, `kWideMinT = 33` in `ops/volta_dense*`), so every
   NVFP4/FP8 linear goes dequant-to-FP16 + cuBLAS (29,440 dequant launches = 29,440 GEMMs). At 4 requests
   (32 rows) it stays on QPN, which is why n4 only loses 38%.
2. **Drafter forward, rank 0 only: 31 ms, 15%** (its linears `q8_a16_mma` + attention + context KV), and
   rank 1 idles for it (busy 151 of 203 ms).
3. **TP exchanges 13 ms (6.5%) and candidate top-k 9.4 ms (4.6%)**, both scale with rows.
   Not causes: verify attention (1.2%, the hmma kernel; the 9-16 chunked fallback barely runs) and
   sampling/acceptance (<0.5%).

Tokens per round on essay prose barely change: n6 MTP3 ~15.0, DFlash2 ~16.4 (n4 10.1 vs 11.8; n1 2.6
vs 3.2). The batched loss on this bench is DFlash2's round costing 2-3x for about the same tokens.

KV at 0.5/0.5 (DFlash2 K7 + n-gram 15, `mem-s7-df2-50.txt`): 613,504 tokens (pages 9,586/12,288,
free 5.08 GiB, still bound by stage 0), vs 581,376 at 0.55/0.45. Short of 786,432 by 22%: not recovered.

## Live: DFlash2 (2026-11-28 21:09, user choice)

The user chose DFlash2 for the single-agent gain, accepting the smaller context and the weaker 4-6
request totals. `golive-df2.sh merged-rebase-49a3473d4 94208` (`catalog-df2.py`; run dir
`rebase-probe/golive/run-20261128-210546`):

- Profile `ninfer-merged-tp-df2`, build key `merged-tp-df2` = `builds/merged-rebase-49a3473d4`:
  `--spec dflash2 --draft-tokens 7 --ngram-draft-tokens 15 --lm-head-draft`, `--max-context 94208`,
  6 lanes / 6 device-state slots, 0.55/0.45, `NINFER_TP_EMBEDDING_HOST=1`, vision. Layout
  `merged-dense-tp` uses it.
- Context 94,208 = 23 x 4096, the largest multiple of 4096 with 6 x context <= 581,376 (the KV DFlash2
  left at 131072). Startup: `KV 565,248 tokens, int8, auto | pages 8,832/8,832 | runtime 17.5 GiB |
  free 5.34 GiB`, bound by stage 0 = exactly 6 x 94,208.
- live-check PASS (alias results as before: `qwen3.8-flash-next-b` 503, `dense-pi`/`dense-pi-abl` 400
  were the same in the 20:53 check). `/status` A lanes 6; registry slots A1-A6.
- 6 concurrent chats through :8010: all six started at 21:09:54.73-.74 (all admitted), all 200.
- Code prompt, 1 request through :8010, 400 tokens: 147.9 / 158.9 tok/s end to end; server decode
  162.4 tok/s, DFlash2 accepted 62.8%.
- Rollback (one step): layout `merged-dense-tp` back on profile `ninfer-merged-tp-rb6` (MTP 3,
  6 x 131072), e.g. `apply-catalog.sh golive/live-before-20261128-210546.toml`, then
  `switch-layout.sh cards-free` and `merged-dense-tp`.

Context settings elsewhere (not changed):
- Router `router.json` advertises `max_input_tokens` 65,536 for the deployments (under 94k).
- Catalog `engines.ninfer.max_context = 131072` (engine default; the profile sets 94,208).
- OpenOrca `~/.openorca/config.json`: `context.contextWindowSize` 131072, auto-detect on (reads
  `max_model_len` / Strata `max_context`; the router's `/v1/models` and `/health` send neither),
  `autoCompactThreshold` 0.8, so compaction would start near 104,858 tokens, above 94,208.

## `--adaptive-draft-tokens 3` (session 10, 2026-11-28 21:57-22:11, `rebase-probe/logs/*-s10-*`, `adres.jsonl`)

Live DFlash2 config (6 x 94208) vs the same + `--adaptive-draft-tokens 3`, and rb6 (MTP3, 6 x 131072)
as the reference; `adbench.py` (N concurrent distinct prompts, greedy, 384 tokens, total = sum of
per-stream rates). One round only: stopped after round 1 because the adaptive arm never ran the narrow
window.

| total tok/s | DFlash2 (live) | + adaptive 3 | MTP3 (rb6) |
|---|---|---|---|
| code, 1 request | 169.2 | 169.3 | 126.1 |
| code, 4 | 216.6 | 214.1 | 275.2 |
| code, 6 | 138.3 | 135.8 | 294.0 |
| prose, 1 | 97.4 | 97.4 | 96.4 |
| prose, 4 | 127.1 | 128.3 | 217.3 |
| prose, 6 | 80.4 | 80.5 | 231.7 |

- Every request of the adaptive arm logged `K=3 in 0 rounds` (23 of 23), also 6-request prose at
  24-31% acceptance. The engine started at 94,208 with the extra graphs.
- Why: `DraftWindowSelector` (`program/speculative/draft_window_policy.h`) uses a prior cost ratio
  K3/K7 = (1 + 4/32) / (1 + 8/32) = 0.9 (one lane on an RTX 3090) at every batch size until both
  windows have 16 measured rounds at that batch size. At 0.9 plus the 5% switch margin the narrow
  window wins only at a per-position acceptance rate below about 0.45, so it never runs and never gets
  measured. On sm_70 TP at 6 lanes the real ratio is far lower (48 rows leave the QPN path; 24 do not).
- Not live: 4 and 6 requests do not improve.
- Fix candidate (not built): a batch-aware prior, e.g. the column cost scaled by the lane count
  (1 + lanes x (K+1)/32): 0.9 at one lane (unchanged), 0.7 at six, so the narrow window gets tried
  and its measured cost then decides.

## Two lanes: one card vs TP, DFlash2 vs MTP3 (session 11, 2026-11-28 22:16-22:47, `logs/*-s11-*`, `adres2.jsonl`)

`--max-concurrency 2 --device-state-slots 2`, vision, int8 KV; DFlash2 = K7 + n-gram 15 (build 49a3473d4),
MTP3 = build d2eb8f155; one card = card A alone; TP = 0.55/0.45 + `NINFER_TP_EMBEDDING_HOST=1`. Context:
the largest multiple of 4096 with KV >= 2 x context (`ana11.py`, `adbench.py`, greedy, 384 tokens).
Two interleaved rounds (r1 df1, mt1, dftp, mttp; r2 reversed); the rounds agree within 0.7 tok/s.

| total tok/s (acceptance) | DF2 one card | MTP3 one card | DF2 TP | MTP3 TP |
|---|---|---|---|---|
| 2-lane context | 61,440 (KV 122,880) | 110,592 (KV 221,184) | 262,144 (KV 524,288) | 262,144 (KV 524,288) |
| code, 1 request | 140.2 / 140.1 (68%) | 98.1 / 98.0 (82%) | 169.3 / 169.4 (65%) | 126.0 / 126.2 (83%) |
| code, 2 | 151.4 / 151.4 (57%) | 162.2 / 162.2 (79%) | 190.6 / 190.9 (56%) | 202.7 / 202.0 (79%) |
| prose, 1 | 78.8 / 78.8 (37%) | 73.6 / 73.6 (62-68%) | 97.4 / 97.5 (37%) | 96.4 / 96.5 (63-69%) |
| prose, 2 | 95.4 / 95.4 (29%) | 134.3 / 134.3 (55%) | 122.2 / 122.4 (30%) | 164.0 / 163.9 (55%) |

- One card, DFlash2: KV stays 125,952 tokens from 65,536 to 114,688 asked (drafter + workspace), so
  2 lanes fit 61,440; 131,072 does not start (runtime reservation). 262,144 is the largest asked under TP.
- Two one-card DFlash2 copies (A and B, 1 lane each, 61,440): card A code 140.1 / prose 78.8, card B
  125.8 / 70.7 alone and the same with both busy, so 2 requests total code 266.0, prose 149.6.
- Not live (measurement only).

## Idle slots: two one-card DFlash2 copies, 3 requests (session 12, 2026-11-28 23:05-23:13, `logs/*-s12-*`, `slots12.jsonl`)

DFlash2 K7 + n-gram 15 (build 49a3473d4), card A and card B each their own server, 3 requests started
together (`multi.py`, barrier, greedy, 384 tokens, per-request decode rate). X = A 2 lanes + B 2 lanes;
Y = A 2 lanes + B 1 lane. Card A's server stayed up throughout; card B restarted between X and Y.
Order X, Y, Y, X.

| tok/s: A requests / B requests = total | code r1 | code r2 | prose r1 | prose r2 |
|---|---|---|---|---|
| X, A2 + B1 | 80.3, 71.1 / 92.7 = 244.1 | 86.1, 71.1 / 92.9 = 250.1 | 50.2, 45.2 / 58.3 = 153.7 | 50.2, 46.3 / 58.3 = 154.7 |
| Y, A2 + B1 | 86.1, 71.1 / 92.7 = 249.8 | 86.1, 71.1 / 92.9 = 250.1 | 49.9, 44.7 / 58.3 = 152.9 | 48.9, 45.2 / 58.2 = 152.3 |
| X, A1 + B2 | 140.2 / 58.0, 56.3 = 254.4 | 140.1 / 57.3, 59.1 = 256.5 | 78.8 / 37.6, 37.3 = 153.7 | 78.7 / 37.6, 37.4 = 153.7 |

- Card B's single request runs the same with 2 lanes configured as with 1 (code 92.7-92.9, prose
  58.2-58.3): an idle configured lane costs no speed. The spread between X and Y totals comes from card A
  (its first code request 80.3 once, 86.1 otherwise), whose server did not change.
- Context per lane: 2 lanes 61,440 each (KV 122,880); 1 lane 122,880 (KV 122,880, runtime 7.37 vs
  8.67 GiB, free 3.16 GiB; larger was not tried). The idle lane costs half the context.

## Defaults on this branch

- `NINFER_SM70_VERIFY_ATTN_HMMA_TP` (12-head TC verify): on by default in code; measured +6.9%
  decode after a 12k prompt, +2.1% at 1.6k, 1-request short decode within noise. Off reproduces
  the merge's text exactly.
- QPN prepack stays the default (the parent's sm_70 routes cannot run the TP share shapes).

## Earlier

The first attempt at GPU session 1 (`rebase-probe/s1.sh`, under `gpu.lock`) did not run: `switch-layout.sh cards-free`
was refused by the router ("cards-free would leave no card serving"). No GPU work was done (logs
in `rebase-probe/logs/old-s1-aborted`). The session now aborts and restores if the cards are not
free.

## Next

- Session 1: the TP real test, attention, multi-GPU and selection tests; long-prompt bench arms
  live (`merged-tp-41a96fdc8`) vs the merge vs the merge + 12-head tensor-core verify, and the
  merge with `NINFER_VOLTA_QPN=0`, all at the live flags (MTP 3, 0.55/0.45, 4 lanes).
- Then per-op A/B with `NINFER_VOLTA_QPN_SKIP`, defaults set to the faster path, then go-live.
