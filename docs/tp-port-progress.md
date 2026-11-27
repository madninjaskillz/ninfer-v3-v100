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

## Next

- Build `src-tp` into `build-tp` (`tp-probe/build-tp.sh`, done marker `build-tp.done`); fix errors.
- GPU session: one-card plain vs `--devices 1,0 --tensor-parallel` at 1/2/4 requests + prefill,
  greedy text compare. Restore merged-inkling-x2 afterwards and check the aliases.

## Resume

Local clone: scratchpad `tp/`. Sync: `git push origin HEAD:refs/heads/tp-sync`, then in
`src-tp`: `git merge --ff-only tp-sync`. Not yet checked at runtime: GDN norm/gating and the
recurrent update at 8 key / 24 value heads, per-device kernel attribute caches on rank 1.
