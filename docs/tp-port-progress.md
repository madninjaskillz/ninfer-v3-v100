# Tensor-parallel port: progress

Branch `merged/tensor-parallel` (local only, never pushed upstream). Phase 1 = plain TP over two
V100s: even split, no MTP, no vision, peer/auto transport. Phase 2 (MTP under TP, uneven split,
multi-lane, tests) waits for an OK after the phase 1 numbers.

## Done

1. `28a923724` port of upstream `230ef8951`: `--tensor-parallel`, artifact selections (now also
   row-scaled FP8 and block-scaled NVFP4, several row ranges per selection), GDN head and dense FFN
   row shares per rank, `TextContext::run_tensor_parallel` (two FP32-partial exchanges per layer;
   attention, KV, embedding and head stay on rank 0), TP state shards, the 8x24 recurrent fold.
2. `dfd63e136` load: `Bindings::joint_rows` keeps a rank's q/k/v/z share and gate/up share each as
   one fused device object (8192x5120 FP8, 17408x5120 NVFP4); QPN prepack runs on the weight's device.
3. `712988f95` ops: Volta routes at share shapes (NVFP4 split SwiGLU, FP8 GDN input QPN/CUTLASS,
   conv snapshot/record plans, wrapper checks); `ops::linear_fp32` for the partials.

4. `6afe0c6be`..`5273948a9` build fix, then startup fixes: the planner sizes each op at the
   rank's shapes, so the FP8 GDN parent (8192 rows), the half-K output projections (3072, 8704)
   and the gate/up half (17408 rows, NVFP4 and FP8; 6 layers' MLP are FP8) are admitted and
   planned at the whole profile.

5. `a8624b412` wrong-text fix: a rank's FP32 partial at prefill widths went through linear(),
   whose wide NVFP4 route (the Volta mma GEMM) reads codes in native order, but every Volta-owned
   weight is QPN-prepacked. Wide partials now take the CUTLASS GEMMs linear_add uses on one card.

## Phase 1 result (2026-11-27, r5; `tp-probe/res-p1.jsonl`, logs `tp-probe/logs/*-r5*`)

| arm | dec 1 | dec 2 total | dec 4 total | prefill 1 | prefill 4 |
|---|---|---|---|---|---|
| one card plain (A), `p1-plain-A` | 33.4 | 64.2 | 121.0 | 1286 | 1261 |
| TP A+B, no MTP, `p1-tp-fix` | 43.5 | 83.0 | 154.1 | 1333 | 1334 |

Greedy text vs one card: rep 0 identical over 384 tokens; rep 1 parts at char 404 of 1638, where
the FP32 partial sums round differently from one card's. The short-prompt check
(`logs/short-p1-tp-r5.log`) is correct. Before the fix the r4 run (`p1-tp`) was fast but wrong.

## Phase 2 (approved 2026-11-27)

Step 1, MTP under TP: runs as ported, no code change (`--spec mtp --draft-tokens 3
--lm-head-draft`). Run m1, `tp-probe/res-p2.jsonl`, logs `tp-probe/logs/*-m1*`:

| arm | dec 1 | dec 2 total | dec 4 total |
|---|---|---|---|
| one card MTP (`merged-mtp-A`, earlier probe) | 76.1 | - | 163.1 |
| two copies MTP (earlier probe) | 76 | 144.5 | 241 |
| TP A+B MTP (`p2-tp-mtp`) | 90.5 | 155.9 | 209.5 |

Greedy text: rep 0 identical to one card plain; rep 1 parts at char 404 as plain TP does (one-card
MTP itself parts from one-card plain at 810/1230). MTP acceptance ~54% (239/431, 234/444).

Step 2, `--tensor-split W,W` (serve option, FFN rows only, 128-row units; logged as
`tensor-parallel FFN rows: rank r holds n of 17408`). TP+MTP, dec 1, 2 reps each (runs s1-s4):

| FFN split (rank 0 = SXM3 / rank 1 = PCIe) | dec 1 |
|---|---|
| 0.5/0.5 (three sessions) | 90.5, 90.7, 89.4 |
| 0.55/0.45 (two sessions) | 92.9, 92.9 |
| 0.58/0.42 | 91.1 |
| 0.6/0.4 | 88.9 |
| 0.65/0.35 | 86.4 |
| 0.45/0.55 | 88.0 |
| 0.4/0.6 | 83.7 / 77.6 |
| 0.3/0.7, 0.25/0.75, 0.35/0.65 (before the schedule fix) | 74-80 |

- Uneven shares first lost the tuned split-half QPN GEMV schedule (only n == 17408 took it):
  every share below 16384 rows now does (commit "sm_70: every gate/up share ...").
- Barriers separate the GDN, attention and FFN segments, so the split only balances the FFN
  segment; rank 0's attention, head and MTP draft idle rank 1 whatever the split.
- 0.55/0.45 is about 2% over even, inside the run-to-run spread of even (89.1-92.4 per rep).
  Its greedy text is fluent but parts earlier (rep 1 at char 22, a different title wording) as
  the sum order changes; even parts at char 404. Recommendation: keep the even split.
- Transport: `auto` picks peer-read on A+B (logged). Forcing staged-host costs ~4% (87.0 vs
  90.7), so the exchange is a small part of a token; upstream's peer-write (491401110, ~1000
  lines) is not ported, it could win at most a few percent.

Step 3, overlap: not done. The exchange's whole cost bound is the ~4% above, and overlapping it
needs the pass split into per-rank pipelined segments under graph capture. The real lever is the
rank-0-only work: attention split by KV heads and a split output head (upstream 2e47bd3aa,
12aaf40cc, e6ef990b9), each a large port.

Step 4, lanes (`max-concurrency 5`, `device-state-slots 5`, even split, MTP; run l5 and s4):

| arm | dec 1 | dec 2 total | dec 4 total |
|---|---|---|---|
| two copies MTP (earlier probe) | 76 | 144.5 | 241 |
| TP+MTP, 4 lanes (m1) | 90.5 | 155.9 | 209.5 |
| TP+MTP, 5 lanes (l5) | 89.4 | 153.3 | 204.8 |
| TP+MTP 0.5/0.5, 4 lanes (s4) | 90.7 | 155.1 | 207.9 |
| TP+MTP 0.55/0.45, 4 lanes (s4) | 92.9 | 157.9 | 209.2 |

TP wins one request by ~19% and two by ~7%; two copies win four by ~15%. Five lanes cost
nothing measurable over four.

Step 5, tests:
- `ninfer_qwen3_5_stages_real_test`: tensor-parallel rows (graphs, eager, 0.4/0.6 split, MTP)
  against one device on the 1,301-token prompt and the short one, passing on the first 8 tokens
  of each part. `NINFER_TEST_TENSOR_PARALLEL_ONLY=1` runs just them.
- `ninfer_artifact_selection_test`: row ranges and K shares of row-scaled FP8 and NVFP4.
- Upstream's exchange test (`test_tensor_parallel.cu` in `ninfer_multi_gpu_test`) and the parted
  state-image test now build on this fork. Run on A+B: multi-GPU, state image and selection pass.

Negative check: with the wide-route fix undone (`linear_fp32` back on the mma GEMM for prepacked
weights) all four TP rows fail, `long first difference at token 0`; restored and rebuilt after.

Vision under TP (`--vision`, MTP, even split): loads (KV 443,008 tokens int8, 1.23 GiB free on
rank 0) and answers an image request exactly as one card does ("RED ON LEFT").

Step 6, proposed layout (not applied; needs the user's OK and a layoutctl change):

- Profile `merged-dense-tp`: the abliterated dense 27B (`dense-pi-abl-v3fork`) on A+B as one
  server, for when single-request speed matters (Lead or one agent): ~91 tok/s vs 76 on one card
  with MTP, ~7% more at two requests, ~15% less than two copies at four.
- Engine options: build `merged-tp-20261127`; `--devices 1,0 --tensor-parallel --spec mtp
  --draft-tokens 3 --lm-head-draft --max-concurrency 4 --device-state-slots 4 --max-context
  131072 --kv-capacity auto --kv-dtype int8 --prefill-chunk 2048 --host-context-mib 31744
  --vision`, env `NINFER_OPENAI_SHARED_PREFIX=structural`, even split (no `--tensor-split`).
  CPUs from both cards' sets; one port (A's).
- layoutctl today starts one container per card with one UUID. It needs a two-card card spec
  (A runs with `NVIDIA_VISIBLE_DEVICES=A,B`, `CUDA_DEVICE_ORDER=PCI_BUS_ID`; B is marked as held
  by A), and the router/gateway one upstream with 4 lanes instead of two of 4.
- Rollback: switch back to `merged-inkling-x2` (or `merged-a-inkling-b`); the TP build sits
  beside `merged` and nothing else changes.

## Phase 3: make TP faster (approved 2026-11-27)

Builds now go to `builds/merged-tp-<shortsha>` (`build-lock.sh`); `merged-tp-good` is the phase-2
commit b1a6038ab rebuilt, pinned for the router's TP layout; `merged-tp-20261127` is left alone.
Measurements: long-prompt bench, even split, `tp-probe/res-p3.jsonl`, logs `logs/*-p3-<tag>*`;
text compared with one card (`p1-plain-A`) by `tpsum.py`.

Diagnostics first (plain decode, 1 request; wrong output, timing only): base 43.6 tok/s (22.9 ms);
no exchange waits (`NINFER_TP_DIAG_LOCAL_REDUCE=1`) 49.5, so the waits cost ~2.7 ms per pass;
attention left out (`NINFER_TP_DIAG_SKIP_ATTENTION=1`) 51.0, so rank-0 attention cost ~3.3 ms.
Local reduce at 0.6/0.4 gave 45.2 and at 0.4/0.6 48.1, both below even (49.5): rank 1 (PCIe) is
not the slower card.

Step 1, attention by KV heads (c93c22703..4c43f153f): each rank holds 2 of the 4 KV heads with
their 12 query heads (input projection rows via `linear_rows`, output projection columns, its KV
planes as `PagedKVCache` parts). sm_70 int8 small-T (T 1-2) and flash prompt kernels, the fixed
RoPE and the fused-projection prep gained the 12/2 geometry. `NINFER_TP_ATTENTION=rank0` restores
rank-0 attention. Result: plain 43.6 -> 44.6; MTP 89.6 / 155.9 / 206.5 (1/2/4), unchanged within
noise. Text: rep0 parts at char 810/1704 (was identical), rep1 at 404 as before: the attention
output is now a sum of two partials, a rounding-order change.

Step 2a, output head rows divided (upstream a9587f26d, output head only; c492672c0): plain
44.6 -> 45.7; MTP 90.9 / 157.7 / 205.5. Text identical to step 1. The real TP test passes (graphs,
eager, uneven split, MTP: short/long/continuation/repeat identical). Needed: overlapping source
ranges on one rank upload in separate passes (rank 0 holds the whole head and its share).
MTP drafts use the optimized proposal head, not the output head, so 2a only helped verify.

Step 2b, proposal head (624a16cae, ce257524a): MTP drafts project the optimized proposal head,
but the 27B's stored proposal head cannot be cut by rows ("a selection cuts only contiguous
matrices, ggml blocks, row-scaled FP8 and block-scaled NVFP4 matrices"), so dividing it is opt-in
(`NINFER_TP_PROPOSAL_DIVIDE=1`) and off here. The MTP layer's FFN and attention (upstream
db1559370, 96c577788) are not ported: one layer per draft, under 1% of a round by bytes read.

Step 4 experiments, exchange without cross-device events (opt-in, both pass the real TP test):
- `NINFER_TP_EXCHANGE=flags`: device counters, peer reads: plain 36.7 tok/s (events: 45.7).
- `NINFER_TP_EXCHANGE=hostflags`: counters and partials in mapped host memory: 36.7.
Both lose ~5 ms per pass, so the cost is the spin-wait scheme on these cards, not the
transport; the event-ordered peer-read exchange stays the default. No nsys in the build image,
so the cause is not profiled.

Step 3, the split re-measured (build `merged-tp-41a96fdc8`, default exchange; runs s5, s6):

| arm | plain 1 | MTP 1 | MTP 2 total | MTP 4 total |
|---|---|---|---|---|
| phase 2 (b1a6038ab, even) | 43.6 | 90.5 | 155 | 208 |
| steps 1+2a, even | 45.7 | 90.9 / 91.0 | 157.7 | 205.5 |
| steps 1+2a, 0.55/0.45 | 47.0 | 96.0 / 96.0 | 165.0 | 215.7 |
| steps 1+2a, 0.6/0.4 | - | 88.6 | - | - |
| steps 1+2a, 0.45/0.55 | - | 86.9 | - | - |

0.55/0.45 text vs one card: plain rep0 parts at char 1491/1779, rep1 identical; MTP rep0 at
1147/1792, rep1 at 404. With attention and the head divided, rank 0's FFN share can grow; plain
decode, which does not depend on acceptance, gains 2.8% over even. Exchange-wait diagnostic on
this build (`NINFER_TP_DIAG_LOCAL_REDUCE=1`, wrong output): 48.0 vs 45.7, so the waits now cost
~1 ms per pass (was ~2.7 ms).

Candidate: `merged-tp-41a96fdc8` with `--tensor-split 0.55,0.45` (all new paths default on; the
flags exchanges and the proposal split are opt-in and off). `merged-tp-good` stays b1a6038ab.

## Live build, rebuilding, opt-in flags (final, 2026-11-27)

- Live (TP layout, set by the router session): `builds/merged-tp-41a96fdc8`, commit 41a96fdc8 on
  `merged/tensor-parallel`, `--devices 1,0 --tensor-parallel --tensor-split 0.55,0.45 --spec mtp
  --draft-tokens 3 --lm-head-draft`. Fallback: `builds/merged-tp-good` (b1a6038ab, even split).
  Neither dir is to be overwritten.
- Rebuild: sync `tp-sync` into `src-tp` (`git merge --ff-only tp-sync`), then
  `tp-probe/build-tp.sh` (sm_70, `src-tp/build-tp`, CPU only); install the binary into a new
  `builds/merged-tp-<shortsha>` (`tp-probe/build-lock.sh` does both, then runs a session under
  `flock gpu.lock`). Tests: `tp-probe/build-tests.sh` (`build-tp-tests`), then
  `NINFER_TEST_TENSOR_PARALLEL_ONLY=1 ./tests/ninfer_tests ninfer_qwen3_5_stages_real_test`.
- Opt-in env flags (all off by default):
  - `NINFER_TP_ATTENTION=rank0`: attention and its KV whole on rank 0 (phase-2 behaviour).
  - `NINFER_TP_HEAD_WHOLE=1`: the output head whole on rank 0.
  - `NINFER_TP_PROPOSAL_DIVIDE=1`: divide the proposal head (not cuttable on the 27B artifact).
  - `NINFER_TP_EXCHANGE=flags|hostflags`: counter-ordered exchanges (correct, ~20% slower here).
  - `NINFER_TP_DIAG_LOCAL_REDUCE=1`, `NINFER_TP_DIAG_SKIP_ATTENTION=1`: timing diagnostics,
    wrong output.
- Optimisation stopped here at the user's request. Not done: upstream peer-write exchange, MTP
  layer FFN/attention split, removing the attention share's four row copies per layer.

## Phase 4: KV sizing, Split-D prefill, MTP draft window (approved 2026-11-27)

Commits 1075553ff, d788ab4a2, 076ab0c4d; build `builds/merged-tp-076ab0c4d`. Results: session
`tp-probe/p5-s1.sh` (one arm per `p5-one.sh`, logs `tp-probe/logs/*-p5-*`, `res-p5*.jsonl`).

1. **Per-card KV sizing.** Automatic KV capacity already takes the smallest page count any rank
   allows (`runtime/engine/kv_capacity.cpp`). Live it was not memory-bound at all: 524,288 tokens
   is `--max-concurrency 4` x `--max-context 131072`, with 6.38 GiB still free on rank 0. Rank 0
   (card A) is the binding card because, besides an equal KV share (attention divided by KV
   heads), it alone holds the token embedding (1.27 GB), the whole output head (1.27 GB; the
   proposal head selects from it), MTP (0.45 GB) and Vision (0.30 GB).
   - Rank 0's share of the divided head is now a row prefix of the whole head it holds anyway
     (0.70 GB at 0.55/0.45), default; `NINFER_TP_HEAD_SHARE_COPY=1` restores the copy.
   - `NINFER_TP_EMBEDDING_HOST=1`: the token table in pinned host memory (1.27 GB), opt-in.
   - Int8 KV costs 1.08 MB per 64-token page per rank (16 attention layers x 2 KV heads x 528 B),
     plus MTP's layer on rank 0.
2. **Split-D prefill** (`NINFER_VOLTA_SPLITD=1`, opt-in): 1CatAI's D256 kernel via
   fishlikeX/sm70-attn, vendored in `third_party/sm70_d256_splitd` (provenance there), wiring
   adapted from taskeee/ninfer-v100-splitd-kernel. Both the 24-head and the 12-head TP share.
3. **MTP draft window** (`NINFER_MTP_ATTENTION_WINDOW=auto|N`, opt-in), from iamwavecut/ninfer-all
   554a0e680 + 286c234b0. Under TP the MTP layer is whole on rank 0, so the window is rank 0's.

Results (2026-11-28, sessions `p5-s1.sh` and `p5-s2.sh`, TP 0.55/0.45 with MTP 3 + lm-head draft, against the live
build 41a96fdc8; single-request greedy texts identical to it unless noted):

- **KV capacity** (auto, int8, vision on, `--max-context 262144`; rank 0 binds in every arm):

  | arm | lanes | pages | tokens |
  |---|---|---|---|
  | live 41a96fdc8 | 4 | 12,743 | 815,552 |
  | 076ab0c4d (head prefix) | 4 | 13,319 | 852,416 (+4.5%) |
  | + `NINFER_TP_EMBEDDING_HOST=1` | 4 | 14,362 | 919,168 (+12.7%) |
  | + embedding host | 8 | 13,788 | 882,432 |
  | + embedding host, ctx 184320 | 6 | 14,075 | 900,800 |
  | head prefix only, ctx 184320 | 6 | 13,032 | 834,048 |

- **Speed** (total tok/s, 384 tokens): live 1 request 95.9; head prefix 96.2 / 4 requests 214.0;
  embedding host 96.0 / 215.2 (4), 229.3 (6 lanes), 251.4 (8 lanes). No regression vs 96/216.
  Batched lane 0 differs rep to rep in every arm (batch composition), single requests do not.
- **MTP window** `auto` (1 request, text identical on vs off as expected):
  TP 50.6k tokens 67.68 vs 67.71 tok/s off, acceptance 48% vs 52%; TP 97.8k 50.04 vs 52.31,
  acceptance 50% vs 60%; TP 104.6k (`p5-s2.sh`; the longest prompt the corpus gives) 46.32 vs
  44.51, acceptance 51% vs 54%; card A 50.6k 40.14 vs 40.17. One rep each, within +-4% either
  way: no clear gain, stays off.
- **Tests** (`p5-s2.sh`, build `src-tp/build-tp-tests`): softmax attention with Split-D on, and
  with the three-way split forced (`NINFER_SM70_SPLITKV3_MIN_KV=64`), the window op test, and the
  real TP stages test with Split-D on (plain, eager, uneven FFN split, MTP: all identical) pass.
- **Split-D**: TP prefill 2.2k 1290 vs 1309 tok/s, 12.4k 1293 vs 1315; card A 1271 vs 1260 and
  1244 vs 1223; 1-request decode TP 92.9 vs 95.9, card A 72.5 vs 76.1 (per-call position check
  and sync). Texts part at 275-614 chars (a different numeric path; TP vs one card parts at the
  same scale). No gain: stays opt-in, off.
- **Catalog proposal** (not applied): 076ab0c4d + `NINFER_TP_EMBEDDING_HOST=1`,
  `--max-concurrency 6 --max-context 184320`: a 900k-token pool, any request up to 184k, six at
  ~150k together (6 x 147456 fits outright).

## Resume

Local clone: scratchpad `tp/`. Sync: `git push origin HEAD:refs/heads/tp-sync`, then in
`src-tp`: `git merge --ff-only tp-sync`. Phase 3: `tp-probe/build-lock.sh <session>` builds
`src-tp/build-tp`, installs into `builds/merged-tp-<shortsha>` and runs the session under
`flock gpu.lock`; sessions `p4-s*.sh` check the cards are free and use `p3-one.sh`.
