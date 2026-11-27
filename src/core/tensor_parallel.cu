#include "core/tensor_parallel.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace ninfer {
namespace {

void check(cudaError_t err, const char* what) {
    if (err == cudaSuccess) { return; }
    throw std::runtime_error(std::string("TensorParallelExchange ") + what + ": " +
                             cudaGetErrorName(err) + ": " + cudaGetErrorString(err));
}

struct PartialSet {
    const float* part[kMaxRanks];
    int count;
};

// Four values per thread where the residual allows it; the adds run in rank order either way.
__global__ void tensor_parallel_reduce_kernel(__nv_bfloat16* __restrict__ residual,
                                              PartialSet parts, std::int64_t values) {
    const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
    for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < values; i += stride) {
        float sum = parts.part[0][i];
        for (int r = 1; r < parts.count; ++r) { sum += parts.part[r][i]; }
        residual[i] = __float2bfloat16(__bfloat162float(residual[i]) + sum);
    }
}

struct CounterSet {
    const unsigned int* counter[kMaxRanks];
    int count;
};

__global__ void tensor_parallel_publish_counter_kernel(unsigned int* counter) {
    __threadfence_system();
    atomicAdd(counter, 1U);
    __threadfence_system();
}

// The same sums as tensor_parallel_reduce_kernel, after every block has seen each other rank's
// counter reach this rank's. The other ranks' partials are read past the caches: a slot holds a
// new partial two exchanges later at the same address.
__global__ void tensor_parallel_counted_reduce_kernel(__nv_bfloat16* __restrict__ residual,
                                                      PartialSet parts, std::int64_t values,
                                                      const unsigned int* own, CounterSet waits) {
    if (threadIdx.x == 0) {
        const unsigned int want = *reinterpret_cast<const volatile unsigned int*>(own);
        for (int r = 0; r < waits.count; ++r) {
            const volatile unsigned int* other =
                reinterpret_cast<const volatile unsigned int*>(waits.counter[r]);
            while (static_cast<int>(*other - want) < 0) {}
        }
        __threadfence_system();
    }
    __syncthreads();
    const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
    for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < values; i += stride) {
        float sum = 0.0F;
        for (int r = 0; r < parts.count; ++r) {
            const float value = __ldcv(parts.part[r] + i);
            sum               = r == 0 ? value : sum + value;
        }
        residual[i] = __float2bfloat16(__bfloat162float(residual[i]) + sum);
    }
}

__global__ void tensor_parallel_publish_host_kernel(const float* __restrict__ source,
                                                    float* host, std::int64_t values,
                                                    unsigned int* ticket, unsigned int* counter,
                                                    unsigned int* host_counter) {
    const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
    for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < values; i += stride) {
        host[i] = source[i];
    }
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        const unsigned int taken = atomicAdd(ticket, 1U);
        if (taken + 1U == gridDim.x) {
            *ticket                  = 0U;
            const unsigned int value = *counter + 1U;
            *counter                 = value;
            __threadfence_system();
            *reinterpret_cast<volatile unsigned int*>(host_counter) = value;
            __threadfence_system();
        }
    }
}

} // namespace

namespace detail {

void tensor_parallel_publish_host(const float* source, float* host, std::int64_t values,
                                  unsigned int* ticket, unsigned int* counter,
                                  unsigned int* host_counter, cudaStream_t stream) {
    constexpr int kBlock      = 256;
    const std::int64_t blocks =
        std::max<std::int64_t>(1, std::min<std::int64_t>((values + kBlock - 1) / kBlock, 1024));
    tensor_parallel_publish_host_kernel<<<static_cast<unsigned>(blocks), kBlock, 0, stream>>>(
        source, host, values, ticket, counter, host_counter);
    check(cudaGetLastError(), "publish host launch");
}

void tensor_parallel_publish_counter(unsigned int* counter, cudaStream_t stream) {
    tensor_parallel_publish_counter_kernel<<<1, 1, 0, stream>>>(counter);
    check(cudaGetLastError(), "publish counter launch");
}

void tensor_parallel_counted_reduce(__nv_bfloat16* residual, const float* const* parts,
                                    std::size_t count, std::int64_t values,
                                    const unsigned int* own, const unsigned int* const* waits,
                                    std::size_t wait_count, cudaStream_t stream) {
    if (count == 0 || count > kMaxRanks || values < 0 || wait_count > kMaxRanks) {
        throw std::invalid_argument("tensor_parallel_counted_reduce: invalid counts");
    }
    PartialSet set{};
    for (std::size_t r = 0; r < count; ++r) { set.part[r] = parts[r]; }
    set.count = static_cast<int>(count);
    CounterSet wait{};
    for (std::size_t r = 0; r < wait_count; ++r) { wait.counter[r] = waits[r]; }
    wait.count                = static_cast<int>(wait_count);
    constexpr int kBlock      = 256;
    const std::int64_t blocks =
        std::max<std::int64_t>(1, std::min<std::int64_t>((values + kBlock - 1) / kBlock, 4096));
    tensor_parallel_counted_reduce_kernel<<<static_cast<unsigned>(blocks), kBlock, 0, stream>>>(
        residual, set, values, own, wait);
    check(cudaGetLastError(), "counted reduce launch");
}

void tensor_parallel_reduce(__nv_bfloat16* residual, const float* const* parts, std::size_t count,
                            std::int64_t values, cudaStream_t stream) {
    if (count == 0 || count > kMaxRanks || values < 0) {
        throw std::invalid_argument("tensor_parallel_reduce: invalid rank or value count");
    }
    if (values == 0) { return; }
    PartialSet set{};
    for (std::size_t r = 0; r < count; ++r) { set.part[r] = parts[r]; }
    set.count             = static_cast<int>(count);
    constexpr int kBlock  = 256;
    const std::int64_t blocks = std::min<std::int64_t>((values + kBlock - 1) / kBlock, 4096);
    tensor_parallel_reduce_kernel<<<static_cast<unsigned>(blocks), kBlock, 0, stream>>>(
        residual, set, values);
    check(cudaGetLastError(), "reduce launch");
}

} // namespace detail

TensorParallelExchange::TensorParallelExchange(const DeviceContext& context,
                                               TensorParallelExchangeOptions options)
    : slot_bytes_(options.slot_bytes) {
    if (context.size() < 2) {
        throw std::invalid_argument("a tensor-parallel exchange needs at least two ranks");
    }
    if (slot_bytes_ == 0 || slot_bytes_ % sizeof(float) != 0) {
        throw std::invalid_argument("a tensor-parallel slot holds a positive number of floats");
    }
    bool peer = !options.force_staged;
    for (std::size_t a = 0; a < context.size() && peer; ++a) {
        for (std::size_t b = 0; b < context.size(); ++b) {
            if (a != b && !context.same_physical_device(a, b) && !context.peer_access(b, a)) {
                peer = false;
                break;
            }
        }
    }
    const char* mode = std::getenv("NINFER_TP_EXCHANGE");
    const bool flags      = peer && mode != nullptr && std::string(mode) == "flags";
    const bool host_flags = mode != nullptr && std::string(mode) == "hostflags";
    transport_ = host_flags ? TensorParallelTransport::HostFlags
                 : flags    ? TensorParallelTransport::PeerFlags
                 : peer     ? TensorParallelTransport::Peer
                            : TensorParallelTransport::StagedHost;
    std::fprintf(stderr, "tensor-parallel exchange: %zu ranks, %s transport, %zu-byte slots\n",
                 context.size(),
                 host_flags ? "host-flags"
                 : flags    ? "peer-flags"
                 : peer     ? "peer-read"
                            : "staged-host",
                 slot_bytes_);
    ranks_.resize(context.size());
    try {
        for (std::size_t r = 0; r < ranks_.size(); ++r) {
            Rank& rank  = ranks_[r];
            rank.device = context.rank(r).device;
            DeviceBinding bind(rank.device);
            for (std::size_t slot = 0; slot < kSlots; ++slot) {
                check(cudaMalloc(reinterpret_cast<void**>(&rank.device_slot[slot]), slot_bytes_),
                      "cudaMalloc");
                if (transport_ == TensorParallelTransport::StagedHost ||
                    transport_ == TensorParallelTransport::HostFlags) {
                    // Mapped, so a reduce on any rank reads it in place; portable, so every
                    // rank's context treats it as pinned.
                    check(cudaHostAlloc(reinterpret_cast<void**>(&rank.host_slot[slot]),
                                        slot_bytes_, cudaHostAllocMapped | cudaHostAllocPortable),
                          "cudaHostAlloc");
                }
                // Events cannot be created while a stream captures, so all exist up front. A
                // rank records its own events.
                check(cudaEventCreateWithFlags(&rank.published[slot], cudaEventDisableTiming),
                      "cudaEventCreate");
            }
            if (transport_ == TensorParallelTransport::PeerFlags ||
                transport_ == TensorParallelTransport::HostFlags) {
                check(cudaMalloc(reinterpret_cast<void**>(&rank.counter), sizeof(unsigned int)),
                      "cudaMalloc counter");
                check(cudaMemset(rank.counter, 0, sizeof(unsigned int)), "counter reset");
            }
            if (transport_ == TensorParallelTransport::HostFlags) {
                check(cudaMalloc(reinterpret_cast<void**>(&rank.ticket), sizeof(unsigned int)),
                      "cudaMalloc ticket");
                check(cudaMemset(rank.ticket, 0, sizeof(unsigned int)), "ticket reset");
                check(cudaHostAlloc(reinterpret_cast<void**>(&rank.host_counter),
                                    sizeof(unsigned int),
                                    cudaHostAllocMapped | cudaHostAllocPortable),
                      "cudaHostAlloc counter");
                *rank.host_counter = 0;
            }
            if (rank.counter != nullptr) { check(cudaDeviceSynchronize(), "counter reset sync"); }
        }
    } catch (...) {
        release();
        throw;
    }
}

TensorParallelExchange::~TensorParallelExchange() { release(); }

void TensorParallelExchange::release() noexcept {
    for (Rank& rank : ranks_) {
        DeviceBinding bind(rank.device);
        for (std::size_t slot = 0; slot < kSlots; ++slot) {
            if (rank.published[slot] != nullptr) { (void)cudaEventDestroy(rank.published[slot]); }
            if (rank.device_slot[slot] != nullptr) { (void)cudaFree(rank.device_slot[slot]); }
            if (rank.host_slot[slot] != nullptr) { (void)cudaFreeHost(rank.host_slot[slot]); }
            rank.published[slot]   = nullptr;
            rank.device_slot[slot] = nullptr;
            rank.host_slot[slot]   = nullptr;
        }
        if (rank.counter != nullptr) { (void)cudaFree(rank.counter); }
        if (rank.ticket != nullptr) { (void)cudaFree(rank.ticket); }
        if (rank.host_counter != nullptr) { (void)cudaFreeHost(rank.host_counter); }
        rank.counter      = nullptr;
        rank.ticket       = nullptr;
        rank.host_counter = nullptr;
    }
    ranks_.clear();
}

void TensorParallelExchange::check_slot(std::size_t rank, std::size_t slot,
                                        std::size_t bytes) const {
    if (rank >= ranks_.size() || slot >= kSlots) {
        throw std::out_of_range("tensor-parallel rank or slot is out of range");
    }
    if (bytes > slot_bytes_) {
        throw std::invalid_argument("tensor-parallel partial exceeds its slot");
    }
}

float* TensorParallelExchange::partial(std::size_t rank, std::size_t slot) const {
    check_slot(rank, slot, 0);
    return ranks_[rank].device_slot[slot];
}

void TensorParallelExchange::publish(std::size_t rank, std::size_t slot, std::size_t bytes,
                                     cudaStream_t stream) {
    check_slot(rank, slot, bytes);
    Rank& self = ranks_[rank];
    DeviceBinding bind(self.device);
    if (transport_ == TensorParallelTransport::StagedHost && bytes != 0) {
        check(cudaMemcpyAsync(self.host_slot[slot], self.device_slot[slot], bytes,
                              cudaMemcpyDeviceToHost, stream),
              "publish copy");
    }
    if (transport_ == TensorParallelTransport::PeerFlags) {
        detail::tensor_parallel_publish_counter(self.counter, stream);
        return;
    }
    if (transport_ == TensorParallelTransport::HostFlags) {
        detail::tensor_parallel_publish_host(
            self.device_slot[slot], self.host_slot[slot],
            static_cast<std::int64_t>(bytes / sizeof(float)), self.ticket, self.counter,
            self.host_counter, stream);
        return;
    }
    check(cudaEventRecord(self.published[slot], stream), "publish fence");
}

void TensorParallelExchange::reduce(std::size_t rank, std::size_t slot, __nv_bfloat16* residual,
                                    std::int64_t count, std::size_t contributors,
                                    cudaStream_t stream) {
    check_slot(rank, slot, static_cast<std::size_t>(count) * sizeof(float));
    if (contributors == 0 || contributors > ranks_.size()) {
        throw std::invalid_argument("tensor-parallel reduce needs one to all ranks as contributors");
    }
    std::array<const float*, kMaxRanks> parts{};
    DeviceBinding bind(ranks_[rank].device);
    // Diagnostic only (wrong output): NINFER_TP_DIAG_LOCAL_REDUCE=1 sums the rank's own partial
    // in place of every other's, with no wait on another rank, to time a pass without its exchange.
    static const bool local_only = [] {
        const char* value = std::getenv("NINFER_TP_DIAG_LOCAL_REDUCE");
        return value != nullptr && value[0] == '1';
    }();
    if (local_only) {
        for (std::size_t r = 0; r < contributors; ++r) { parts[r] = ranks_[rank].device_slot[slot]; }
        detail::tensor_parallel_reduce(residual, parts.data(), contributors, count, stream);
        return;
    }
    if (transport_ == TensorParallelTransport::PeerFlags ||
        transport_ == TensorParallelTransport::HostFlags) {
        const bool host = transport_ == TensorParallelTransport::HostFlags;
        std::array<const unsigned int*, kMaxRanks> waits{};
        std::size_t wait_count = 0;
        for (std::size_t r = 0; r < ranks_.size(); ++r) {
            parts[r] =
                host && r != rank ? ranks_[r].host_slot[slot] : ranks_[r].device_slot[slot];
            if (r != rank) {
                waits[wait_count++] = host ? ranks_[r].host_counter : ranks_[r].counter;
            }
        }
        detail::tensor_parallel_counted_reduce(residual, parts.data(), contributors, count,
                                               ranks_[rank].counter, waits.data(), wait_count,
                                               stream);
        return;
    }
    for (std::size_t r = 0; r < ranks_.size(); ++r) {
        if (r == rank) {
            parts[r] = ranks_[r].device_slot[slot];
            continue;
        }
        check(cudaStreamWaitEvent(stream, ranks_[r].published[slot], 0), "reduce wait");
        parts[r] = transport_ == TensorParallelTransport::Peer ? ranks_[r].device_slot[slot]
                                                               : ranks_[r].host_slot[slot];
    }
    detail::tensor_parallel_reduce(residual, parts.data(), contributors, count, stream);
}

} // namespace ninfer
