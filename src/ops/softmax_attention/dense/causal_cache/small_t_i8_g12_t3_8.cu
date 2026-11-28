// ninfer::ops - INT8-family small-T partial-kernel slice: a tensor-parallel rank's half of the 27B
// (twelve query heads over two KV heads), T=3..8. Only the sm_70 tensor-core verify kernel
// (small_t_i8_hmma.cuh) runs these widths; the CUDA-core route chunks them two tokens at a time.
#include "ops/softmax_attention/dense/causal_cache/small_t_i8_launch.cuh"

namespace ninfer::ops::detail {

void causal_small_t_i8_g12_t3(const SmallTI8SliceArgs& args) {
    small_t_i8_slice<CausalD256H12Kv2, 3>(args);
}

void causal_small_t_i8_g12_t4(const SmallTI8SliceArgs& args) {
    small_t_i8_slice<CausalD256H12Kv2, 4>(args);
}

void causal_small_t_i8_g12_t5(const SmallTI8SliceArgs& args) {
    small_t_i8_slice<CausalD256H12Kv2, 5>(args);
}

void causal_small_t_i8_g12_t6(const SmallTI8SliceArgs& args) {
    small_t_i8_slice<CausalD256H12Kv2, 6>(args);
}

void causal_small_t_i8_g12_t7(const SmallTI8SliceArgs& args) {
    small_t_i8_slice<CausalD256H12Kv2, 7>(args);
}

void causal_small_t_i8_g12_t8(const SmallTI8SliceArgs& args) {
    small_t_i8_slice<CausalD256H12Kv2, 8>(args);
}

} // namespace ninfer::ops::detail
