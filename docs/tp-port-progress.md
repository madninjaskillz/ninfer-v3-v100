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

## Next (phase 2, only after an OK)

MTP under TP, uneven split (rank 0 also holds attention, embedding and head), multi-lane serving,
tests. Not started.

## Resume

Local clone: scratchpad `tp/`. Sync: `git push origin HEAD:refs/heads/tp-sync`, then in
`src-tp`: `git merge --ff-only tp-sync`. Build and run: `tp-probe/build-run.sh <tag> [session
script]` (it builds into `src-tp/build-tp`, installs into `builds/merged-tp-20261127`, offlines
A and B, runs, and restores the live layout).
