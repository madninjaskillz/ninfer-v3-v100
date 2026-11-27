// linear() into an FP32 output: a tensor-parallel rank's partial of a row-split projection, which
// the exchange adds in FP32 before the one BF16 rounding (core/tensor_parallel.h).
#include "ninfer/ops/linear.h"

#include "core/device.h"
#include "core/weight.h"

#ifdef NINFER_VOLTA_BUILD
#include "ops/linear/fp8/fp8_output.cuh"
#include "ops/linear/fp8/fp8_volta_qpn_gemm.cuh"
#include "ops/linear/nvfp4/nvfp4_output.cuh"
#include "ops/linear/nvfp4/nvfp4_volta_qpn_gemm.cuh"
#include "ops/linear/fp8/fp8_cutlass_sm70.h"
#include "ops/linear/nvfp4/nvfp4_cutlass_sm70.h"
#include "ops/volta_dense.h"
#endif

#include <cuda_bf16.h>

#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>

namespace ninfer::ops {
namespace {

__global__ void bf16_to_fp32_kernel(const __nv_bfloat16* __restrict__ input,
                                    float* __restrict__ output, std::int64_t count) {
    const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) { output[i] = __bfloat162float(input[i]); }
}

void require_fp32_out(const Tensor& x, const Weight& w, const Tensor& out) {
    if (x.dtype != DType::BF16 || out.dtype != DType::FP32 || x.ne[0] != w.k ||
        out.ne[0] != w.n || out.ne[1] != x.ne[1] || !x.is_contiguous() || !out.is_contiguous()) {
        throw std::invalid_argument("linear_fp32: expected BF16 [K,T] x [N,K] -> FP32 [N,T]");
    }
}

#ifdef NINFER_VOLTA_BUILD
// The QPN GEMMs write FP32 straight from their accumulators at decode and verify widths.
bool volta_qpn_fp32(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream) {
    using namespace detail;
    if (!volta_dense_owns(w)) { return false; }
    const std::int32_t t = x.ne[1];
    auto* data           = static_cast<float*>(out.data);
    if (w.qtype == QType::NVFP4) {
        if (t > kNvfp4VoltaQpnMaxTokens || !nvfp4_volta_qpn_supported(w.n, w.k, t)) {
            return false;
        }
        launch_nvfp4_volta_qpn_with_output(x, w, Nvfp4Fp32ContiguousOutput{data, w.n}, w.n,
                                           1.0F / w.weight_scale_divisor, stream);
        return true;
    }
    if (t > kFp8VoltaQpnMaxTokens || !fp8_volta_qpn_supported(w.n, w.k, t)) { return false; }
    launch_fp8_volta_qpn_with_output(x, w, Fp8Fp32ContiguousOutput{data, w.n}, w.n, stream);
    return true;
}
#endif

} // namespace

void linear_fp32(const Tensor& x, const Weight& w, Tensor& out, LinearPolicy policy,
                 WorkspaceArena& workspace, cudaStream_t stream) {
    require_fp32_out(x, w, out);
#ifdef NINFER_VOLTA_BUILD
    if (volta_qpn_fp32(x, w, out, stream)) { return; }
#endif
    // Prefill widths: the BF16 projection linear_add runs on one card, widened.
    auto scope        = workspace.scope();
    Tensor projected  = workspace.alloc(DType::BF16, {w.n, x.ne[1]}, 256);
#ifdef NINFER_VOLTA_BUILD
    // A QPN-prepacked weight takes the CUTLASS GEMMs, which read the prepacked codes; linear()'s
    // wide NVFP4 route (the Volta mma GEMM) reads them in native order.
    if (detail::volta_dense_owns(w)) {
        if (w.qtype == QType::NVFP4) {
            detail::nvfp4_cutlass_sm70_launch(x, w, projected, workspace, stream);
        } else {
            detail::fp8_cutlass_sm70_launch(x, w, projected, workspace, stream);
        }
    } else {
        linear(x, w, projected, policy, workspace, stream);
    }
#else
    linear(x, w, projected, policy, workspace, stream);
#endif
    const std::int64_t count = static_cast<std::int64_t>(w.n) * x.ne[1];
    bf16_to_fp32_kernel<<<static_cast<unsigned>((count + 255) / 256), 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(projected.data), static_cast<float*>(out.data), count);
    CUDA_CHECK(cudaGetLastError());
}

void linear_rows(const Tensor& x, const Weight& w, std::span<Tensor* const> outputs,
                 LinearPolicy policy, WorkspaceArena& workspace, cudaStream_t stream) {
    std::int64_t rows = 0;
    for (const Tensor* out : outputs) {
        if (out == nullptr || out->dtype != DType::BF16 || out->ne[1] != x.ne[1] ||
            !out->is_contiguous()) {
            throw std::invalid_argument("linear_rows: expected BF16 [rows,T] outputs");
        }
        rows += out->ne[0];
    }
    if (x.dtype != DType::BF16 || x.ne[0] != w.k || rows != w.n || !x.is_contiguous()) {
        throw std::invalid_argument("linear_rows: the outputs' rows do not cover the weight's");
    }
    auto scope       = workspace.scope();
    Tensor projected = workspace.alloc(DType::BF16, {w.n, x.ne[1]}, 256);
#ifdef NINFER_VOLTA_BUILD
    // As linear_fp32: a QPN-prepacked weight past the QPN widths takes the CUTLASS GEMMs.
    const std::int32_t t = x.ne[1];
    const bool qpn =
        w.qtype == QType::NVFP4
            ? t <= detail::kNvfp4VoltaQpnMaxTokens && detail::nvfp4_volta_qpn_supported(w.n, w.k, t)
            : t <= detail::kFp8VoltaQpnMaxTokens && detail::fp8_volta_qpn_supported(w.n, w.k, t);
    if (detail::volta_dense_owns(w) && !qpn) {
        if (w.qtype == QType::NVFP4) {
            detail::nvfp4_cutlass_sm70_launch(x, w, projected, workspace, stream);
        } else {
            detail::fp8_cutlass_sm70_launch(x, w, projected, workspace, stream);
        }
    } else {
        linear(x, w, projected, policy, workspace, stream);
    }
#else
    linear(x, w, projected, policy, workspace, stream);
#endif
    const std::size_t pitch = static_cast<std::size_t>(w.n) * sizeof(__nv_bfloat16);
    std::size_t offset      = 0;
    for (Tensor* out : outputs) {
        const std::size_t width = static_cast<std::size_t>(out->ne[0]) * sizeof(__nv_bfloat16);
        CUDA_CHECK(cudaMemcpy2DAsync(out->data, width,
                                     static_cast<const std::byte*>(projected.data) + offset, pitch,
                                     width, static_cast<std::size_t>(x.ne[1]),
                                     cudaMemcpyDeviceToDevice, stream));
        offset += width;
    }
}

} // namespace ninfer::ops
