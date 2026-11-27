#include "core/weight.h"
#include "ops/gdn_input_proj/fp8/fp8_gdn_input_output.cuh"
#include "ops/gdn_input_proj/fp8/fp8_gdn_input_plan.h"
#include "ops/linear/fp8/fp8_volta_qpn_gemm.cuh"

#include <cuda_bf16.h>

#include <stdexcept>

namespace ninfer::ops::detail {

#ifdef NINFER_VOLTA_BUILD

namespace {

template <class Output>
void launch_with(const Tensor& x, const Weight& weight, const Output& output, const void* x_fp16,
                 cudaStream_t stream) {
    if (x_fp16 != nullptr) {
        launch_fp8_volta_qpn_with_fp16_activation(
            x, weight, static_cast<const half*>(x_fp16), output, weight.n, stream);
    } else {
        launch_fp8_volta_qpn_with_output(x, weight, output, weight.n, stream);
    }
}

// A tensor-parallel rank's share of the 27B projection over two ranks: q, k and v of half the
// heads (5120 channels), then their z rows.
using Fp8GdnInputShare2Output = LinearBf16SegmentedOutput<5120, 3072>;

} // namespace

// See the attention sibling: same kernel, same reason, different epilogue.
void launch_fp8_gdn_input_volta_qpn(const Tensor& x, const Weight& weight, Tensor& qkv, Tensor& z,
                                    const void* x_fp16, cudaStream_t stream) {
    auto* qkv_data = static_cast<__nv_bfloat16*>(qkv.data);
    auto* z_data   = static_cast<__nv_bfloat16*>(z.data);
    if (weight.n == 10240 + 6144) {
        launch_with(x, weight, Fp8GdnInputOutput{qkv_data, z_data}, x_fp16, stream);
        return;
    }
    if (weight.n == 5120 + 3072) {
        launch_with(x, weight, Fp8GdnInputShare2Output{qkv_data, z_data}, x_fp16, stream);
        return;
    }
    throw std::invalid_argument("fp8 Volta GDN input: unsupported projection rows");
}

#endif // NINFER_VOLTA_BUILD

} // namespace ninfer::ops::detail
