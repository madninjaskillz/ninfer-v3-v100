// FP8 linear_add on sm_70: the QPN GEMM with a residual-accumulating output policy (from the
// ninfer-v3-v100 tree's fp8_linear_add_decode.cu, Volta block).
#include "core/weight.h"
#include "ops/volta_dense.h"

#include "ops/linear/fp8/fp8_output.cuh"
#include "ops/linear/fp8/fp8_volta_qpn_gemm.cuh"

#include <cuda_bf16.h>

namespace ninfer::ops::detail {

#ifdef NINFER_VOLTA_BUILD
void fp8_linear_add_qpn_launch(const Tensor& x, const Weight& weight, Tensor& residual,
                               cudaStream_t stream) {
    launch_fp8_volta_qpn_with_output(
        x, weight,
        Fp8ResidualOutput{static_cast<__nv_bfloat16*>(residual.data), weight.n}, weight.n, stream);
}
#endif

} // namespace ninfer::ops::detail
