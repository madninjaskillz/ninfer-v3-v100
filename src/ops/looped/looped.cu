// Implements: include/ninfer/ops/looped.h
#include "ninfer/ops/looped.h"

#include "core/device.h" // CUDA_CHECK

#include <cuda_bf16.h>

#include <cstdint>
#include <stdexcept>

namespace ninfer::ops {
namespace {

constexpr int kBlock = 256;

__device__ float block_sum(float v, float* shared) {
    for (int o = 16; o > 0; o >>= 1) { v += __shfl_xor_sync(0xffffffffU, v, o); }
    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    __syncthreads();
    if (lane == 0) { shared[warp] = v; }
    __syncthreads();
    float total = 0.0f;
    for (int w = 0; w < static_cast<int>(blockDim.x / 32); ++w) { total += shared[w]; }
    return total;
}

__device__ float load(const __nv_bfloat16* p, std::int64_t i) { return __bfloat162float(p[i]); }

// One warp per output row, every column (t <= 8) at once.
__global__ void project_narrow_kernel(const float* __restrict__ x, const float* __restrict__ w,
                                      float* __restrict__ out, int k, int n, int t) {
    const int row  = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    if (row >= n) { return; }
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    const float* wr = w + static_cast<std::int64_t>(row) * k;
    for (int i = lane; i < k; i += 32) {
        const float wv = wr[i];
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            if (c < t) { acc[c] += wv * x[static_cast<std::int64_t>(c) * k + i]; }
        }
    }
#pragma unroll
    for (int c = 0; c < 8; ++c) {
        float v = acc[c];
        for (int o = 16; o > 0; o >>= 1) { v += __shfl_xor_sync(0xffffffffU, v, o); }
        if (lane == 0 && c < t) { out[static_cast<std::int64_t>(c) * n + row] = v; }
    }
}

// One warp per output row over a block of up to 8 columns (blockIdx.y), BF16 in and out.
__global__ void linear_bf16_kernel(const __nv_bfloat16* __restrict__ x,
                                   const __nv_bfloat16* __restrict__ w,
                                   __nv_bfloat16* __restrict__ out, int k, int n, int t) {
    const int row  = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int col0 = blockIdx.y * 8;
    if (row >= n) { return; }
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    const __nv_bfloat16* wr = w + static_cast<std::int64_t>(row) * k;
    for (int i = lane; i < k; i += 32) {
        const float wv = __bfloat162float(wr[i]);
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            if (col0 + c < t) { acc[c] += wv * __bfloat162float(x[static_cast<std::int64_t>(col0 + c) * k + i]); }
        }
    }
#pragma unroll
    for (int c = 0; c < 8; ++c) {
        float v = acc[c];
        for (int o = 16; o > 0; o >>= 1) { v += __shfl_xor_sync(0xffffffffU, v, o); }
        if (lane == 0 && col0 + c < t) {
            out[static_cast<std::int64_t>(col0 + c) * n + row] = __float2bfloat16(v);
        }
    }
}

// 64 x 64 output tiles (rows n, columns t), 16-deep K steps, 4 x 4 per thread.
__global__ void project_tiled_kernel(const float* __restrict__ x, const float* __restrict__ w,
                                     float* __restrict__ out, int k, int n, int t) {
    __shared__ float ws[16][65];
    __shared__ float xs[16][65];
    const int row0 = blockIdx.x * 64;
    const int col0 = blockIdx.y * 64;
    const int tr   = threadIdx.x / 16; // 0..15: rows tr*4..
    const int tc   = threadIdx.x % 16; // 0..15: cols tc*4..
    float acc[4][4] = {};
    for (int k0 = 0; k0 < k; k0 += 16) {
        for (int e = threadIdx.x; e < 64 * 16; e += kBlock) {
            const int r  = e / 16;
            const int kk = e % 16;
            const int gr = row0 + r;
            const int gk = k0 + kk;
            ws[kk][r] = (gr < n && gk < k) ? w[static_cast<std::int64_t>(gr) * k + gk] : 0.0f;
            const int gc = col0 + r;
            xs[kk][r] = (gc < t && gk < k) ? x[static_cast<std::int64_t>(gc) * k + gk] : 0.0f;
        }
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < 16; ++kk) {
            float a[4], b[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                a[i] = ws[kk][tr * 4 + i];
                b[i] = xs[kk][tc * 4 + i];
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
#pragma unroll
                for (int j = 0; j < 4; ++j) { acc[i][j] += a[i] * b[j]; }
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int gr = row0 + tr * 4 + i;
            const int gc = col0 + tc * 4 + j;
            if (gr < n && gc < t) { out[static_cast<std::int64_t>(gc) * n + gr] = acc[i][j]; }
        }
    }
}

__global__ void entry_prepare_kernel(const __nv_bfloat16* __restrict__ anchor,
                                     const __nv_bfloat16* __restrict__ state,
                                     const float* __restrict__ norm_s,
                                     const float* __restrict__ norm_a, float* __restrict__ cat,
                                     float* __restrict__ s_hat, int h) {
    __shared__ float red[32];
    const std::int64_t col = blockIdx.x;
    const __nv_bfloat16* a = anchor + col * h;
    const __nv_bfloat16* s = state + col * h;
    float* c               = cat + col * 2 * h;
    float* sh              = s_hat + col * h;
    float ss = 0.0f, aa = 0.0f;
    for (int i = threadIdx.x; i < h; i += blockDim.x) {
        const float sv = load(s, i), av = load(a, i);
        ss += sv * sv;
        aa += av * av;
    }
    ss = block_sum(ss, red);
    aa = block_sum(aa, red);
    const float rs = rsqrtf(ss / h + 1e-5f);
    const float ra = rsqrtf(aa / h + 1e-5f);
    float nn       = 0.0f;
    for (int i = threadIdx.x; i < h; i += blockDim.x) {
        const float ns = load(s, i) * rs * norm_s[i];
        c[i]           = ns;
        c[h + i]       = load(a, i) * ra * norm_a[i];
        nn += ns * ns;
    }
    nn                = block_sum(nn, red);
    const float scale = sqrtf(aa / h + 1e-6f) / sqrtf(nn / h + 1e-6f);
    for (int i = threadIdx.x; i < h; i += blockDim.x) { sh[i] = c[i] * scale; }
}

__global__ void entry_finish_kernel(const __nv_bfloat16* __restrict__ anchor,
                                    const float* __restrict__ s_hat,
                                    const float* __restrict__ delta, const float* __restrict__ gs,
                                    const float* __restrict__ gm, __nv_bfloat16* __restrict__ out,
                                    int h, std::int64_t total) {
    for (std::int64_t e = blockIdx.x * static_cast<std::int64_t>(blockDim.x) + threadIdx.x;
         e < total; e += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
        const int i    = static_cast<int>(e % h);
        const float av = __bfloat162float(anchor[e]);
        out[e]         = __float2bfloat16(av + gs[i] * (s_hat[e] - av) + gm[i] * delta[e]);
    }
}

__global__ void rmsnorm_kernel(const __nv_bfloat16* __restrict__ x, const float* __restrict__ weight,
                               float* __restrict__ out, int h) {
    __shared__ float red[32];
    const std::int64_t col  = blockIdx.x;
    const __nv_bfloat16* xc = x + col * h;
    float ss                = 0.0f;
    for (int i = threadIdx.x; i < h; i += blockDim.x) {
        const float v = load(xc, i);
        ss += v * v;
    }
    ss             = block_sum(ss, red);
    const float r  = rsqrtf(ss / h + 1e-5f);
    float* o       = out + col * h;
    for (int i = threadIdx.x; i < h; i += blockDim.x) { o[i] = load(xc, i) * r * weight[i]; }
}

__global__ void mixer_finish_kernel(__nv_bfloat16* __restrict__ x, const float* __restrict__ delta,
                                    const float* __restrict__ gamma,
                                    const float* __restrict__ kappa, int h, std::int64_t total) {
    for (std::int64_t e = blockIdx.x * static_cast<std::int64_t>(blockDim.x) + threadIdx.x;
         e < total; e += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
        const int i    = static_cast<int>(e % h);
        const float xv = __bfloat162float(x[e]);
        x[e]           = __float2bfloat16(xv + kappa[i] * xv + gamma[i] * delta[e]);
    }
}

__global__ void cd_kernel(const __nv_bfloat16* __restrict__ m, const __nv_bfloat16* __restrict__ ref,
                          float omega, bool rms_match, __nv_bfloat16* out, int h) {
    __shared__ float red[32];
    const std::int64_t col = blockIdx.x;
    const __nv_bfloat16* mc = m + col * h;
    const __nv_bfloat16* rc = ref + col * h;
    float mm = 0.0f, yy = 0.0f;
    for (int i = threadIdx.x; i < h; i += blockDim.x) {
        const float mv = load(mc, i);
        const float y  = mv + omega * (mv - load(rc, i));
        mm += mv * mv;
        yy += y * y;
    }
    mm                = block_sum(mm, red);
    yy                = block_sum(yy, red);
    const float scale = rms_match ? sqrtf(mm / h + 1e-6f) / sqrtf(yy / h + 1e-6f) : 1.0f;
    // Every thread reads its own elements before writing them, so out may alias m.
    for (int i = threadIdx.x; i < h; i += blockDim.x) {
        const float mv = load(mc, i);
        const float y  = mv + omega * (mv - load(rc, i));
        out[col * h + i] = __float2bfloat16(y * scale);
    }
}

int elementwise_grid(std::int64_t total) {
    const std::int64_t blocks = (total + kBlock - 1) / kBlock;
    return static_cast<int>(blocks < 4096 ? (blocks < 1 ? 1 : blocks) : 4096);
}

void require(bool condition, const char* message) {
    if (!condition) { throw std::invalid_argument(message); }
}


// Width-four causal convolution + SiLU for B rows of W columns, each row starting from the window in
// conv_states[initial_slots[b]] ([C,3,S], oldest first). The state pool is only read. Columns at
// or past valid_columns[b] are zero. The accumulation order matches the snapshot kernels.
__global__ void conv_slots_kernel(const __nv_bfloat16* x, const __nv_bfloat16* weight,
                                  const __nv_bfloat16* conv_states, const std::int32_t* slots,
                                  const std::int32_t* valid, __nv_bfloat16* out, std::int32_t c_n,
                                  std::int32_t w_n, std::int32_t b_n) {
    const std::int64_t c = blockIdx.x * static_cast<std::int64_t>(blockDim.x) + threadIdx.x;
    const std::int64_t C = c_n;
    if (c >= C) { return; }
    const float w0 = __bfloat162float(weight[c]), w1 = __bfloat162float(weight[C + c]);
    const float w2 = __bfloat162float(weight[2 * C + c]), w3 = __bfloat162float(weight[3 * C + c]);
    for (std::int32_t b = 0; b < b_n; ++b) {
        const __nv_bfloat16* init = conv_states + static_cast<std::int64_t>(slots[b]) * 3 * C;
        __nv_bfloat16 h0 = init[c], h1 = init[C + c], h2 = init[2 * C + c];
        const std::int32_t live = valid != nullptr ? valid[b] : w_n;
        for (std::int32_t w = 0; w < w_n; ++w) {
            const std::int64_t at = (static_cast<std::int64_t>(b) * w_n + w) * C + c;
            if (w >= live) { out[at] = __float2bfloat16(0.0F); continue; }
            const __nv_bfloat16 x0 = x[at];
            float acc = 0.0F;
            acc += w0 * __bfloat162float(h0);
            acc += w1 * __bfloat162float(h1);
            acc += w2 * __bfloat162float(h2);
            acc += w3 * __bfloat162float(x0);
            out[at] = __float2bfloat16_rn(acc / (1.0F + expf(-acc)));
            h0 = h1;
            h1 = h2;
            h2 = x0;
        }
    }
}

} // namespace

void looped_project(const float* x, const float* w, float* out, std::int32_t k, std::int32_t n,
                    std::int32_t t, cudaStream_t stream) {
    require(k > 0 && n > 0 && t > 0, "looped_project: empty shape");
    if (t <= 8) {
        const int rows_per_block = kBlock / 32;
        project_narrow_kernel<<<(n + rows_per_block - 1) / rows_per_block, kBlock, 0, stream>>>(
            x, w, out, k, n, t);
    } else {
        const dim3 grid((n + 63) / 64, (t + 63) / 64);
        project_tiled_kernel<<<grid, kBlock, 0, stream>>>(x, w, out, k, n, t);
    }
    CUDA_CHECK(cudaGetLastError());
}

void looped_linear_bf16(const void* x, const void* w, void* out, std::int32_t k, std::int32_t n,
                        std::int32_t t, cudaStream_t stream) {
    require(k > 0 && n > 0 && t > 0, "looped_linear_bf16: empty shape");
    const int rows_per_block = kBlock / 32;
    const dim3 grid((n + rows_per_block - 1) / rows_per_block, (t + 7) / 8);
    linear_bf16_kernel<<<grid, kBlock, 0, stream>>>(static_cast<const __nv_bfloat16*>(x),
                                                    static_cast<const __nv_bfloat16*>(w),
                                                    static_cast<__nv_bfloat16*>(out), k, n, t);
    CUDA_CHECK(cudaGetLastError());
}

void looped_entry_prepare(const void* anchor, const void* state, const float* norm_s,
                          const float* norm_a, float* cat, float* s_hat, std::int32_t h,
                          std::int32_t t, cudaStream_t stream) {
    require(h > 0 && t > 0, "looped_entry_prepare: empty shape");
    entry_prepare_kernel<<<t, kBlock, 0, stream>>>(static_cast<const __nv_bfloat16*>(anchor),
                                                   static_cast<const __nv_bfloat16*>(state),
                                                   norm_s, norm_a, cat, s_hat, h);
    CUDA_CHECK(cudaGetLastError());
}

void looped_entry_finish(const void* anchor, const float* s_hat, const float* delta,
                         const float* gs, const float* gm, void* out, std::int32_t h,
                         std::int32_t t, cudaStream_t stream) {
    const std::int64_t total = static_cast<std::int64_t>(h) * t;
    entry_finish_kernel<<<elementwise_grid(total), kBlock, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(anchor), s_hat, delta, gs, gm,
        static_cast<__nv_bfloat16*>(out), h, total);
    CUDA_CHECK(cudaGetLastError());
}

void looped_rmsnorm(const void* x, const float* weight, float* out, std::int32_t h, std::int32_t t,
                    cudaStream_t stream) {
    rmsnorm_kernel<<<t, kBlock, 0, stream>>>(static_cast<const __nv_bfloat16*>(x), weight, out, h);
    CUDA_CHECK(cudaGetLastError());
}

void looped_mixer_finish(void* x, const float* delta, const float* gamma, const float* kappa,
                         std::int32_t h, std::int32_t t, cudaStream_t stream) {
    const std::int64_t total = static_cast<std::int64_t>(h) * t;
    mixer_finish_kernel<<<elementwise_grid(total), kBlock, 0, stream>>>(
        static_cast<__nv_bfloat16*>(x), delta, gamma, kappa, h, total);
    CUDA_CHECK(cudaGetLastError());
}

void looped_cd(const void* m, const void* ref, float omega, bool rms_match, void* out,
               std::int32_t h, std::int32_t t, cudaStream_t stream) {
    cd_kernel<<<t, kBlock, 0, stream>>>(static_cast<const __nv_bfloat16*>(m),
                                        static_cast<const __nv_bfloat16*>(ref), omega, rms_match,
                                        static_cast<__nv_bfloat16*>(out), h);
    CUDA_CHECK(cudaGetLastError());
}

void looped_conv1d_silu_slots(const void* x, const void* weight, const void* conv_states,
                              const std::int32_t* slots, const std::int32_t* valid, void* out,
                              std::int32_t c, std::int32_t w, std::int32_t b, cudaStream_t stream) {
    require(c > 0 && w > 0 && b > 0, "looped_conv1d_silu_slots: empty shape");
    conv_slots_kernel<<<(c + kBlock - 1) / kBlock, kBlock, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(x), static_cast<const __nv_bfloat16*>(weight),
        static_cast<const __nv_bfloat16*>(conv_states), slots, valid,
        static_cast<__nv_bfloat16*>(out), c, w, b);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops
