// ninfer::ops::detail - sm_70 D256 Split-D prefill attention route (opt-in).
//
// Adapted from taskeee/ninfer-v100-splitd-kernel
// (https://github.com/taskeee/ninfer-v100-splitd-kernel, integration/gqa_attention_volta_splitd.cu,
// Apache-2.0, the same license as this repository); modified for this tree: per-device staging
// and shared-memory attribute (tensor parallelism drives two devices from one thread), one
// positions check per call instead of one per Q-block, the 12-query-head tensor-parallel share,
// and masked calls left to the llama.cpp kernel.
//
// The kernel is the 1CatAI D256 Split-D FlashAttention kernel as carried by fishlikeX/sm70-attn
// (MIT repository; the kernel file itself is BSD-3-Clause, (c) 2026 1CatAI), vendored under
// third_party/sm70_d256_splitd with its licenses and provenance. It was written for this shape:
// sm_70, head_dim 256, causal prefill, and replaces the vendored llama.cpp MMA kernel of
// gqa_attention_volta_flash.cu for one Q-block at a time. It reuses that route's staging: the
// paged KV gathered into contiguous FP16 [key][kv_heads][256], which is the layout the kernel
// reads (row stride kv_heads*256, head stride 256).
//
// What this file adds: Q as FP16 [row][head][256] padded to a multiple of 64 rows (on the INT8
// cache crossing the same normalized Hadamard the K codes did), the kernel, its optional
// three-way key split for long prefixes, and the FP32 -> BF16 output conversion.
//
// The kernel derives its causal mask from (kv_len, kv_offset), so it applies only when the call's
// query columns sit at contiguous positions at the tail of the key range -- always so for a prompt
// chunk, but the attention contract allows any positions. Each call checks that once (one small
// device-to-host copy and a sync) and otherwise stays on the llama.cpp kernel, as does any call
// with masked columns or inside a graph capture.
//
// Switch: NINFER_VOLTA_SPLITD=1 selects the route; anything else keeps the llama.cpp kernel.

#include "fattn-sm70-d256-kernel.cuh" // vendored; defines FLASH_NAMESPACE, cutlass::half_t

#include "core/device.h"
#include "core/tensor.h"
#include "ops/kv_cache/int8_g64_codec.cuh"
#include "ops/softmax_attention/dense/causal_cache/geometry.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <mutex>
#include <string>
#include <utility>

namespace ninfer::ops::detail {
namespace {

constexpr int kHeadDim     = 256;
constexpr int kD256BlockM  = 64;  // FLASH_NAMESPACE::Sm70D256SplitDTraits::kBlockM
constexpr int kD256Threads = 256; // ...::kNThreads
// The route's Q-block is kVoltaFlashQBlockTokens (1024) wide, so the padded row count never
// exceeds this; staging is sized once for it.
constexpr int kMaxRows = 1024;

constexpr int round_up_rows(int rows) {
    return ((rows + kD256BlockM - 1) / kD256BlockM) * kD256BlockM;
}

// Upstream's SplitKV3 activation threshold (LLAMA_SM70_SPLITKV3_MIN_KV default); 0 disables it.
int split3_min_kv() {
    static const int value = [] {
        const char* env = std::getenv("NINFER_SM70_SPLITKV3_MIN_KV");
        return env != nullptr ? std::atoi(env) : 2048;
    }();
    return value;
}

// bf16 Q [D][heads][rows] -> f16 [row][head][D] padded to q_pad, zero past `rows`. With Int8 each
// row crosses the normalized D256 Hadamard the K codes were rotated by at append time.
template <bool Int8>
__launch_bounds__(256) __global__ void splitd_stage_q_kernel(const __nv_bfloat16* __restrict__ q,
                                                             cutlass::half_t* __restrict__ qs,
                                                             int rows, int q_pad, int heads) {
    constexpr int kWarps = 8;
    const int warp       = static_cast<int>(threadIdx.x) >> 5;
    const int lane       = static_cast<int>(threadIdx.x) & 31;
    auto* dst_base       = reinterpret_cast<half*>(qs);
    const int unit       = static_cast<int>(blockIdx.x) * kWarps + warp;
    if (unit >= q_pad * heads) { return; }
    const int row = unit / heads;
    const int h   = unit - row * heads;
    half* dst     = dst_base + (static_cast<std::size_t>(row) * heads + h) * kHeadDim;
    if (row >= rows) {
        // Padding rows are read by the kernel (query_len == q_pad) and must be defined.
        for (int d = lane; d < kHeadDim; d += 32) { dst[d] = __float2half(0.0f); }
        return;
    }
    const auto* src = q + (static_cast<std::size_t>(row) * heads + h) * kHeadDim;
    if constexpr (Int8) {
        float values[8];
#pragma unroll
        for (int item = 0; item < 8; ++item) {
            values[item] = __bfloat162float(src[lane + 32 * item]);
        }
        normalized_hadamard_d256_inplace(values, lane);
#pragma unroll
        for (int item = 0; item < 8; ++item) { dst[lane + 32 * item] = __float2half(values[item]); }
    } else {
        for (int d = lane; d < kHeadDim; d += 32) {
            dst[d] = __float2half(__bfloat162float(src[d]));
        }
    }
}

// f32 [row][head][D] (padded) -> bf16 [D][heads][rows]: the same element order, first `rows`.
__global__ void splitd_unstage_out_kernel(const float* __restrict__ o,
                                          __nv_bfloat16* __restrict__ out, std::int64_t count) {
    for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < count; i += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
        out[i] = __float2bfloat16(o[i]);
    }
}

// Fixed-shape staging outside the engine workspace, one set per device and head count
// (12 heads x 1024 rows: 6.3 MiB of Q, 12.6 MiB of output, 38 MiB of split partials).
struct SplitDStaging {
    cutlass::half_t* q   = nullptr;
    float* o             = nullptr;
    float* partial_out   = nullptr;
    float* partial_max   = nullptr;
    float* partial_sum   = nullptr;
    int* host_positions  = nullptr; // pinned, host_capacity positions
    int host_capacity    = 0;
    bool smem_ready      = false;
};

std::mutex& staging_mutex() {
    static std::mutex m;
    return m;
}

SplitDStaging& splitd_staging(int device, int heads) {
    static std::map<std::pair<int, int>, SplitDStaging> all;
    SplitDStaging& staging = all[{device, heads}];
    if (staging.q == nullptr) {
        const std::size_t elements = static_cast<std::size_t>(kMaxRows) * heads * kHeadDim;
        const std::size_t rows3    = static_cast<std::size_t>(kMaxRows) * heads;
        CUDA_CHECK(cudaMalloc(&staging.q, elements * sizeof(cutlass::half_t)));
        CUDA_CHECK(cudaMalloc(&staging.o, elements * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&staging.partial_out, 3 * rows3 * kHeadDim * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&staging.partial_max, 3 * rows3 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&staging.partial_sum, 3 * rows3 * sizeof(float)));
    }
    return staging;
}

// cudaFuncSetAttribute is per device and cannot run inside a capture; until it has run on this
// device the caller keeps the llama.cpp kernel.
bool splitd_smem_ready(SplitDStaging& staging) {
    using Traits = FLASH_NAMESPACE::Sm70D256SplitDTraits;
    if (staging.smem_ready) { return true; }
    const auto kernel =
        FLASH_NAMESPACE::sm70_d256_splitd_dense_kernel<cutlass::half_t, false, float, false,
                                                       false, false>;
    const auto kernel_s3 =
        FLASH_NAMESPACE::sm70_d256_splitd_dense_kernel<cutlass::half_t, false, float, true,
                                                       false, false>;
    for (const void* kfn :
         {reinterpret_cast<const void*>(kernel), reinterpret_cast<const void*>(kernel_s3)}) {
        if (cudaFuncSetAttribute(kfn, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 Traits::kSmemBytes) != cudaSuccess) {
            (void)cudaGetLastError();
            std::fprintf(stderr, "warning: sm70 split-D kernel smem attribute failed\n");
            return false;
        }
    }
    staging.smem_ready = true;
    return true;
}

} // namespace

bool volta_splitd_requested() {
    static const bool requested = [] {
        const char* env = std::getenv("NINFER_VOLTA_SPLITD");
        return env != nullptr && std::string(env) == "1";
    }();
    return requested;
}

// Whether this call may take the Split-D route at all: not captured, set up on this device, and
// its `width` query columns at positions base, base+1, ... (one copy and a sync).
bool volta_splitd_usable(const void* positions, int width, int base, int heads,
                         cudaStream_t stream) {
    if (positions == nullptr || width <= 0) { return false; }
    cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &capture) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    if (capture != cudaStreamCaptureStatusNone) { return false; }
    int device = 0;
    CUDA_CHECK(cudaGetDevice(&device));
    std::lock_guard lock(staging_mutex());
    SplitDStaging& staging = splitd_staging(device, heads);
    if (!splitd_smem_ready(staging)) { return false; }
    if (staging.host_capacity < width) {
        if (staging.host_positions != nullptr) { CUDA_CHECK(cudaFreeHost(staging.host_positions)); }
        staging.host_positions = nullptr;
        staging.host_capacity  = 0;
        CUDA_CHECK(cudaMallocHost(&staging.host_positions,
                                  static_cast<std::size_t>(width) * sizeof(int)));
        staging.host_capacity = width;
    }
    CUDA_CHECK(cudaMemcpyAsync(staging.host_positions, positions,
                               static_cast<std::size_t>(width) * sizeof(int),
                               cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    for (int i = 0; i < width; ++i) {
        if (staging.host_positions[i] != base + i) { return false; }
    }
    return true;
}

// One Q-block: stage Q, run the kernel over the gathered K/V, convert the result. `q_bf16` and
// `out_bf16` are the block's first column in [D][heads][columns]; `kv_len` is the padded visible
// key count and `kv_offset` the position of the block's first column.
template <typename Geometry>
bool volta_splitd_block(const void* q_bf16, const void* k_f16, const void* v_f16, int rows,
                        int kv_len, int kv_offset, float scale, bool int8_q, void* out_bf16,
                        cudaStream_t stream) {
    using Traits           = FLASH_NAMESPACE::Sm70D256SplitDTraits;
    constexpr int kHeads   = Geometry::QHeads;
    constexpr int kKvHeads = Geometry::KVHeads;
    static_assert(Geometry::QHeads / Geometry::KVHeads == Geometry::GroupSize, "gqa mismatch");
    if (rows <= 0 || rows > kMaxRows) { return false; }

    int device = 0;
    CUDA_CHECK(cudaGetDevice(&device));
    SplitDStaging* staging = nullptr;
    {
        std::lock_guard lock(staging_mutex());
        staging = &splitd_staging(device, kHeads);
        if (!staging->smem_ready) { return false; }
    }

    const int q_pad           = round_up_rows(rows);
    constexpr int kStageWarps = 8;
    const int stage_blocks    = (q_pad * kHeads + kStageWarps - 1) / kStageWarps;
    if (int8_q) {
        splitd_stage_q_kernel<true><<<stage_blocks, kStageWarps * 32, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(q_bf16), staging->q, rows, q_pad, kHeads);
    } else {
        splitd_stage_q_kernel<false><<<stage_blocks, kStageWarps * 32, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(q_bf16), staging->q, rows, q_pad, kHeads);
    }
    CUDA_CHECK(cudaGetLastError());

    // SplitKV3 splits long prefixes three ways (upstream: +3.7% on a 176k prefill): a single
    // sequence, past the key threshold, with a prefix to split.
    const float softmax_scale_log2 = scale * 1.4426950408889634f;
    const bool use_split3 = split3_min_kv() > 0 && kv_len >= split3_min_kv() && kv_len > q_pad;
    const auto kernel =
        use_split3 ? FLASH_NAMESPACE::sm70_d256_splitd_dense_kernel<cutlass::half_t, false, float,
                                                                    true, false, false>
                   : FLASH_NAMESPACE::sm70_d256_splitd_dense_kernel<cutlass::half_t, false, float,
                                                                    false, false, false>;
    const dim3 grid(q_pad / kD256BlockM, use_split3 ? 3U : 1U, static_cast<unsigned>(kHeads));
    // Q/out are [row][head][D] (row stride heads*D, head stride D), matching the staging
    // kernels and the SplitKV3 merge's flat row (query_row*heads_q + head_q).
    kernel<<<grid, dim3(kD256Threads), Traits::kSmemBytes, stream>>>(
        reinterpret_cast<const cutlass::half_t*>(staging->q),
        reinterpret_cast<const cutlass::half_t*>(k_f16),
        reinterpret_cast<const cutlass::half_t*>(v_f16), staging->o,
        /*q_batch_stride*/ q_pad * kHeads * kHeadDim,
        /*q_row_stride  */ kHeads * kHeadDim,
        /*q_head_stride */ kHeadDim,
        /*k_outer_stride*/ 0,
        /*k_row_stride  */ kKvHeads * kHeadDim,
        /*k_head_stride */ kHeadDim,
        /*v_outer_stride*/ 0,
        /*v_row_stride  */ kKvHeads * kHeadDim,
        /*v_head_stride */ kHeadDim, q_pad, kv_len, kHeads, kKvHeads, kv_offset,
        softmax_scale_log2,
        /*block_table*/ nullptr, /*page_size*/ 0, /*block_table_batch_stride*/ 0,
        use_split3 ? staging->partial_out : nullptr, use_split3 ? staging->partial_max : nullptr,
        use_split3 ? staging->partial_sum : nullptr);
    CUDA_CHECK(cudaGetLastError());
    if (use_split3) {
        const std::int64_t rows3 = static_cast<std::int64_t>(q_pad) * kHeads;
        FLASH_NAMESPACE::sm70_d256_splitkv3_merge_kernel<<<dim3(static_cast<unsigned>(rows3)),
                                                           dim3(kHeadDim), 0, stream>>>(
            staging->partial_out, staging->partial_max, staging->partial_sum, staging->o, rows3,
            softmax_scale_log2);
        CUDA_CHECK(cudaGetLastError());
    }

    const std::int64_t count = static_cast<std::int64_t>(rows) * kHeads * kHeadDim;
    const int unstage_blocks = static_cast<int>(std::min<std::int64_t>((count + 255) / 256, 8192));
    splitd_unstage_out_kernel<<<unstage_blocks, 256, 0, stream>>>(
        staging->o, static_cast<__nv_bfloat16*>(out_bf16), count);
    CUDA_CHECK(cudaGetLastError());
    return true;
}

template bool volta_splitd_block<CausalD256H24Kv4>(const void*, const void*, const void*, int, int,
                                                   int, float, bool, void*, cudaStream_t);
template bool volta_splitd_block<CausalD256H12Kv2>(const void*, const void*, const void*, int, int,
                                                   int, float, bool, void*, cudaStream_t);
template bool volta_splitd_block<CausalD256H16Kv2>(const void*, const void*, const void*, int, int,
                                                   int, float, bool, void*, cudaStream_t);

} // namespace ninfer::ops::detail
