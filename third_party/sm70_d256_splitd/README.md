# 1CatAI D256 Split-D FlashAttention kernel for sm_70 (vendored)

Used only by the opt-in sm_70 prompt-attention route
`src/ops/launcher/gqa_attention_volta_splitd.cu` (`NINFER_VOLTA_SPLITD=1`). That one translation
unit sees this directory and the CUTLASS headers (`NINFER_CUTLASS_DIR`, the build container's
`/cutlass`); see `src/ops/CMakeLists.txt`.

## Contents and provenance

| file | origin | license | change |
|---|---|---|---|
| `fattn-sm70-d256-kernel.cuh` | [fishlikeX/sm70-attn](https://github.com/fishlikeX/sm70-attn) `ggml/src/ggml-cuda/fattn-sm70-d256-kernel.cuh` at commit `707cf247c1beb5e7c701f47fe6f828c5b84b729d`, as published byte for byte (SHA-256 `f3a45709ed2c88bd466912e7c4e2855bec6226ca4fda918d17855fbe2cb1f71e`, LF endings) by [taskeee/ninfer-v100-splitd-kernel](https://github.com/taskeee/ninfer-v100-splitd-kernel) `kernel/`. The kernel itself is 1CatAI's Split-D kernel (1CatAI/1Cat-vLLM v1.3.0, `csrc/flash_attn/src/flash_fwd_d256_splitd_sm70.cu`), (c) 2026 1CatAI | BSD-3-Clause (file header); the sm70-attn repository is MIT (`licenses/sm70-attn-LICENSE-MIT.txt`) | two include lines: `"sm70-vendor/cute/tensor.hpp"` and `"sm70-vendor/cutlass/numeric_types.h"` became `<cute/tensor.hpp>` and `<cutlass/numeric_types.h>`, so CuTe and CUTLASS come from the tree the rest of the sm_70 build already uses (v4.4.2) instead of a second 14 MB copy |
| `sm70-vendor/flash/*` (7 headers) | fishlikeX/sm70-attn `ggml/src/ggml-cuda/sm70-vendor/flash/` at `da38b1363f84bc7fea8a38a4888aea4e8b9db956`, itself from [zhinianqin/flash-attention-v100](https://github.com/zhinianqin/flash-attention-v100) at `c2eda5e6115b98c3ba4bfd181570668742eece22` | BSD-3-Clause (`sm70-vendor/LICENSE-flash-attention`) | none (line endings only) |
| `sm70-vendor/LICENSE-*` | the same directory | | none |
| `licenses/` | the license texts taskeee's repository ships for each component | | none |

Upstream built the kernel against NVIDIA CUTLASS `62750a2b75c802660e4894434dc55e839f322277`
(Apache-2.0 / BSD-3-Clause, `sm70-vendor/LICENSE-cute-cutlass`); here it compiles against the
build's CUTLASS v4.4.2.

The wiring in `gqa_attention_volta_splitd.cu` is adapted from taskeee's
`integration/gqa_attention_volta_splitd.cu` (Apache-2.0); its header lists what changed.
