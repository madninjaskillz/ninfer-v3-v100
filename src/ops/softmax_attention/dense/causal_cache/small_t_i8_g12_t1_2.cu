// ninfer::ops - INT8-family small-T partial-kernel slice: a tensor-parallel rank's half of the 27B
// (twelve query heads over two KV heads), T=1..2.
#include "ops/softmax_attention/dense/causal_cache/small_t_i8_launch.cuh"

namespace ninfer::ops::detail {

void causal_small_t_i8_g12_t1(const SmallTI8SliceArgs& args) {
    small_t_i8_slice<CausalD256H12Kv2, 1>(args);
}

void causal_small_t_i8_g12_t2(const SmallTI8SliceArgs& args) {
    small_t_i8_slice<CausalD256H12Kv2, 2>(args);
}

} // namespace ninfer::ops::detail
