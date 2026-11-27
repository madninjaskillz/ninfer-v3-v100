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

## Phase 1 run (2026-11-27, r4; `tp-probe/res-p1.jsonl`)

| arm | dec 1 | dec 2 total | dec 4 total | prefill 1 | prefill 4 |
|---|---|---|---|---|---|
| one card plain (A) | 33.4 | 64.2 | 121.0 | 1286 | 1261 |
| TP A+B, no MTP | 43.5 | 83.2 | 155.5 | 1011 | 992 |

**The TP text is wrong**: fluent, but not an answer to the prompt (it differs from the first
token). Decode looks sane and the ~34-token prompts run the wide (T>=33) routes, so the suspect is
a prefill-width path at share shapes. Check: `--prefill-chunk 32` run (label `p1-tp-chunk32`).

## Next

- Find and fix the wrong-text bug; re-run the bench (numbers may move) and the greedy compare.
- Then the go/no-go on phase 2.

## Resume

Local clone: scratchpad `tp/`. Sync: `git push origin HEAD:refs/heads/tp-sync`, then in
`src-tp`: `git merge --ff-only tp-sync`. Not yet checked at runtime: GDN norm/gating and the
recurrent update at 8 key / 24 value heads, per-device kernel attribute caches on rank 1.
