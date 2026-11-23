#pragma once
#include "core/weight.h"
#include "core/tensor.h"
#include <cuda_runtime.h>

namespace ninfer::ops::detail {
using Fp8Launch = void (*)(const Tensor&, const Weight&, Tensor&, cudaStream_t);
}

#ifdef NINFER_VOLTA_BUILD
#include "ops/volta_dense.h"
#endif
