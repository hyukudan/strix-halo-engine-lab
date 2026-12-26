// Scatter / gather of one GPU-direct exchange between the caller's device buffer and the per-stream arena slots,
// one launch each, with the in-band header: identity of the exchange and a checksum of every 4-byte word.
#include "strix/dist/gpu_direct_copy.hpp"
#include "strix/dist/gpu_direct_pair_plan.hpp"
#include "xport/channel_device.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <stdexcept>
#include <string>

namespace strix::dist {
namespace {

// The RX arena is read through a DMA-BUF mapping that is slow per access (the gather ran at ~1.2 GB/s with one
// 4-byte load per thread in 64 blocks): 16-byte accesses, about one per thread, up to 256 blocks per part.
constexpr unsigned threads = gpu_direct_copy_threads, max_blocks = gpu_direct_copy_max_blocks;

// Word i of the message contributes (w ^ golden(i)) * (2i + 1): order independent, sensitive to shifts.
__device__ __forceinline__ unsigned long long mix(unsigned w, unsigned long long i) { return gpu_direct_mix(w, i); }

// Blocks x parts; the last block to finish (over the whole grid) handles the header.
// WaveRelease (scatter only, GpuDirectScatterFence::wave_release): every wave of every block completes its slot stores
// with a release fence before the block's reduction, so each block's count in `blocks_done`, and with it the last
// block's `produced` store, follows every slot store of the grid. It is the default form
// (STRIX_DIST_GPU_SCATTER_FENCE=seq_cst selects the other). Without it (the seq_cst form) only the wave of
// thread 0 of each block fences (seq_cst, system scope); the other waves' stores are ordered by the end of the kernel,
// which the caller's producer event observes.
template <bool Scatter, bool Vector, bool WaveRelease, bool Acquired = false>
__device__ __forceinline__ void exchange_body(const GpuDirectParts& parts, unsigned* __restrict__ message, GpuDirectIdentity id,
                                                           GpuDirectScratch* __restrict__ scratch, const unsigned long long* flag,
                                                           GpuDirectError* error, unsigned long long* produced) {
    __shared__ unsigned long long block_sum[Acquired ? threads / 32U : threads];
    const unsigned j = blockIdx.y;
    unsigned long long sum = 0;
    if constexpr (!Scatter && !Acquired) {
        // One load of the (fine-grained, uncached) flag per block, not per thread.
        __shared__ bool failed;
        if (threadIdx.x == 0) failed = __hip_atomic_load(flag, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) == ~0ULL;
        __syncthreads();
        if (failed) {
            if (threadIdx.x == 0 && blockIdx.x == 0 && j == 0) {
                error->sequence = id.sequence;
                error->tag = id.tag;
                error->layer = id.layer;
                __threadfence_system();
                atomicCAS(&error->code, 0U, 1U);
                __threadfence_system();
            }
            __builtin_trap();
        }
        // The controller wrote the cached RX slot before the host published
        // this sequence. Acquire at system scope before loading the arena.
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");
    }
    // A replay gather acquired its sequence in wait_view(). Keep the same
    // system-scope acquire between that release and the arena loads.
    if constexpr (!Scatter && Acquired) __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");
    if (j < parts.count) {
        auto* slot = static_cast<unsigned*>(parts.slot[j]);
        // Only the last part may end inside a word: its last word travels zero-padded, and only its real bytes are
        // read from / written to the message.
        const unsigned long long first = parts.offset[j] / 4U, words = (parts.bytes[j] + 3U) / 4U;
        const unsigned tail = Acquired ? 0U : static_cast<unsigned>(parts.bytes[j] % 4U);
        // Whole 16-byte groups first (offsets are multiples of 64 B; the message is 16-byte aligned on this path),
        // then the last 0-3 words (the final one possibly partial) one by one.
        unsigned long long scalar_from = 0;
        if constexpr (Vector) {
            const unsigned long long groups = (tail ? words - 1U : words) / 4U;
            scalar_from = groups * 4U;
            auto* slot4 = reinterpret_cast<uint4*>(slot);
            auto* message4 = reinterpret_cast<uint4*>(message + first);
            for (unsigned long long g = static_cast<unsigned long long>(blockIdx.x) * threads + threadIdx.x; g < groups;
                 g += static_cast<unsigned long long>(gridDim.x) * threads) {
                uint4 v;
                if constexpr (Scatter) { v = message4[g]; slot4[g] = v; }
                else { v = slot4[g]; message4[g] = v; }
                const unsigned long long i = first + 4U * g;
                sum += mix(v.x, i) + mix(v.y, i + 1U) + mix(v.z, i + 2U) + mix(v.w, i + 3U);
            }
        }
        if constexpr (!Acquired) for (unsigned long long i = scalar_from + static_cast<unsigned long long>(blockIdx.x) * threads + threadIdx.x; i < words;
             i += static_cast<unsigned long long>(gridDim.x) * threads) {
            unsigned w;
            if (tail && i + 1U == words) {
                auto* m = reinterpret_cast<unsigned char*>(message + first + i);
                if constexpr (Scatter) {
                    w = 0U;
                    for (unsigned b = 0; b < tail; ++b) w |= static_cast<unsigned>(m[b]) << (8U * b);
                    slot[i] = w;
                } else {
                    w = slot[i];
                    for (unsigned b = 0; b < tail; ++b) m[b] = static_cast<unsigned char>(w >> (8U * b));
                }
            } else if constexpr (Scatter) { w = message[first + i]; slot[i] = w; }
            else { w = slot[i]; message[first + i] = w; }
            sum += mix(w, first + i);
        }
    }
    if constexpr (Acquired) {
        // Replay parts cover whole vectors. Keep the 64-bit checksum
        // arithmetic but use a single LDS handoff between subgroups.
        for (int s = 16; s; s /= 2) sum += __shfl_xor(sum, s, 32);
        if ((threadIdx.x & 31U) == 0U) block_sum[threadIdx.x / 32U] = sum;
        if constexpr (Scatter) __builtin_amdgcn_fence(__ATOMIC_RELEASE, "");
        __syncthreads();
        if (threadIdx.x >= 32U) return;
        sum = threadIdx.x < threads / 32U ? block_sum[threadIdx.x] : 0ULL;
        for (int s = static_cast<int>(threads / 64U); s; s /= 2) sum += __shfl_xor(sum, s, 32);
    } else {
        block_sum[threadIdx.x] = sum;
        // No lane leaves before its wave's slot stores are complete.
        if constexpr (Scatter && WaveRelease) __builtin_amdgcn_fence(__ATOMIC_RELEASE, "");
        __syncthreads();
        for (unsigned s = threads / 2U; s; s /= 2U) {
            if (threadIdx.x < s) block_sum[threadIdx.x] += block_sum[threadIdx.x + s];
            __syncthreads();
        }
        sum = block_sum[0];
    }
    if (threadIdx.x != 0) return;
    atomicAdd(&scratch->sum, sum);
    // Incumbent scatter: a system-scope seq_cst fence on thread 0's wave of each block. Wave-release scatter: every
    // wave fenced above; this one orders thread 0's reduction behind them before the block is counted.
    if constexpr (Scatter && WaveRelease) __builtin_amdgcn_fence(__ATOMIC_RELEASE, "");
    else if constexpr (Scatter) __threadfence_system();
    else __threadfence();
    const unsigned total = gridDim.x * gridDim.y;
    if (atomicAdd(&scratch->blocks_done, 1U) + 1U != total) return;
    // Last block: every word is accounted for.
    __threadfence();
    const unsigned long long checksum = atomicAdd(&scratch->sum, 0ULL);
    scratch->sum = 0;
    scratch->blocks_done = 0;
    const unsigned last = parts.count - 1U;
    auto* header = gpu_direct_header_words(parts.slot[last], parts.bytes[last]);
    if constexpr (Scatter) {
        gpu_direct_store_header(header, {gpu_direct_header_magic, id.sequence, id.plan, id.request,
                                         id.bytes, checksum, id.tag, id.layer, 0});
        // The header's stores are complete before `produced` says so.
        if constexpr (WaveRelease) __builtin_amdgcn_fence(__ATOMIC_RELEASE, "");
        else __threadfence_system();
        // The CPU polls this (host-mapped) instead of querying the producer event in a loop: no HIP call while the
        // caller's thread launches work. The system-release event is still checked before SUBMIT.
        if (produced) __hip_atomic_store(produced, id.sequence, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    } else {
        const auto h = gpu_direct_load_header(header);
        const unsigned code = h.magic != gpu_direct_header_magic ? 2U : h.sequence != id.sequence ? 3U : h.plan != id.plan ? 4U
            : h.request != id.request ? 5U : h.tag != id.tag ? 6U : h.layer != id.layer ? 7U : h.bytes != id.bytes ? 8U
            : h.checksum != checksum ? 9U : h.reserved ? 10U : 0U;
        if (code) {
            error->sequence = id.sequence;
            error->tag = id.tag;
            error->layer = id.layer;
            error->peer_tag = h.tag;
            error->peer_layer = h.layer;
            __threadfence_system();
            atomicCAS(&error->code, 0U, code);
            __threadfence_system();
            __builtin_trap();
        }
    }
}

template <bool Scatter, bool Vector, bool WaveRelease>
__global__ __launch_bounds__(threads) void exchange_kernel(GpuDirectParts parts, unsigned* __restrict__ message, GpuDirectIdentity id,
                                                           GpuDirectScratch* __restrict__ scratch, const unsigned long long* flag,
                                                           GpuDirectError* error, unsigned long long* produced) {
    exchange_body<Scatter, Vector, WaveRelease>(parts, message, id, scratch, flag, error, produced);
}

__global__ void direct_epoch_kernel(std::uint64_t* gate, const std::uint64_t* ring) {
    xport::acquire_replay_base(gate + 1, gate + 2, ring);
}

// Replay uses aligned, complete words. The acquire is part of the gather, so
// no host wait packet, event query or fixed sequence is baked into the graph.
template <bool Scatter>
__global__ __launch_bounds__(threads) void direct_replay_kernel(GpuDirectParts parts, unsigned* message, GpuDirectIdentity id,
    GpuDirectScratch* scratch, const std::uint64_t* flag, GpuDirectError* error, std::uint64_t* produced, GpuReplayView replay) {
    const auto base = replay.gate[1];
    id.sequence += base;
    id.request = base + 1U;
    if constexpr (!Scatter)
        xport::wait_view({nullptr, flag, id.sequence, replay.gate, replay.abort, replay.budget});
    exchange_body<Scatter, true, true, true>(parts, message, id, scratch, nullptr, error,
                                             reinterpret_cast<unsigned long long*>(produced));
}

// The fused form of one replay pair (gpu_direct_pair_plan.hpp): each workgroup runs the replay scatter on its share
// of the TX parts, then the replay gather's bounded acquire and its share of the RX parts. Same bodies, scratch words,
// identity and header as the two launches of direct_replay_kernel; one launch. The host admits it only with no work
// between the two directions, disjoint message and destination, and a co-resident grid.
__global__ __launch_bounds__(threads) void direct_replay_fused_kernel(GpuDirectParts tx, GpuDirectParts rx, unsigned* source,
    unsigned* destination, GpuDirectIdentity id, GpuDirectScratch* scratch, const std::uint64_t* flag, GpuDirectError* error,
    std::uint64_t* produced, GpuReplayView replay) {
    const auto base = replay.gate[1];
    id.sequence += base;
    id.request = base + 1U;
    exchange_body<true, true, true, true>(tx, source, id, scratch, nullptr, error, reinterpret_cast<unsigned long long*>(produced));
    xport::wait_view({nullptr, flag, id.sequence, replay.gate, replay.abort, replay.budget});
    exchange_body<false, true, true, true>(rx, destination, id, scratch + 1, nullptr, error, nullptr);
}

template <bool Scatter, bool Vector, bool WaveRelease>
void launch_kernel(const GpuDirectParts& parts, void* message, const GpuDirectIdentity& id, GpuDirectScratch* scratch, const std::uint64_t* flag,
                   GpuDirectError* error, std::uint64_t* produced, hipStream_t stream, unsigned blocks) {
    hipLaunchKernelGGL(HIP_KERNEL_NAME(exchange_kernel<Scatter, Vector, WaveRelease>), dim3(blocks, parts.count), dim3(threads), 0, stream, parts,
                       static_cast<unsigned*>(message), id, scratch, reinterpret_cast<const unsigned long long*>(flag), error,
                       reinterpret_cast<unsigned long long*>(produced));
}
template <bool Scatter>
void launch(const GpuDirectParts& parts, void* message, const GpuDirectIdentity& id, GpuDirectScratch* scratch, const std::uint64_t* flag,
            GpuDirectError* error, std::uint64_t* produced, hipStream_t stream, [[maybe_unused]] bool wave_release = false) {
    if (!parts.count || parts.count > 8U || !message || reinterpret_cast<std::uintptr_t>(message) % 4U)
        throw std::invalid_argument("gpu-direct copy: parts");
    std::size_t largest = 0;
    for (unsigned j = 0; j < parts.count; ++j) {
        if (!parts.slot[j] || parts.offset[j] % 4U || (j + 1U < parts.count && parts.bytes[j] % 4U) || reinterpret_cast<std::uintptr_t>(parts.slot[j]) % 4U)
            throw std::invalid_argument("gpu-direct copy: every part but the last must be whole 4-byte words");
        largest = parts.bytes[j] > largest ? parts.bytes[j] : largest;
    }
    const bool vector = gpu_direct_vector_copy(parts, message);
    const std::size_t units = vector ? (largest + 15U) / 16U : (largest + 3U) / 4U; // accesses per part
    const std::size_t want = (units + threads - 1U) / threads;
    const unsigned blocks = static_cast<unsigned>(want < 1U ? 1U : want > max_blocks ? max_blocks : want);
    if constexpr (Scatter) {
        if (wave_release) {
            if (vector) launch_kernel<true, true, true>(parts, message, id, scratch, flag, error, produced, stream, blocks);
            else launch_kernel<true, false, true>(parts, message, id, scratch, flag, error, produced, stream, blocks);
        } else if (vector) launch_kernel<true, true, false>(parts, message, id, scratch, flag, error, produced, stream, blocks);
        else launch_kernel<true, false, false>(parts, message, id, scratch, flag, error, produced, stream, blocks);
    } else if (vector) launch_kernel<false, true, false>(parts, message, id, scratch, flag, error, produced, stream, blocks);
    else launch_kernel<false, false, false>(parts, message, id, scratch, flag, error, produced, stream, blocks);
    const auto status = hipGetLastError();
    if (status != hipSuccess) throw std::runtime_error(std::string("gpu-direct copy launch: ") + hipGetErrorString(status));
}

} // namespace

void enqueue_direct_epoch(std::uint64_t* gate, const std::uint64_t* mapped_ring, hipStream_t stream) {
    hipLaunchKernelGGL(direct_epoch_kernel, dim3(1), dim3(1), 0, stream, gate, mapped_ring);
    if (hipGetLastError() != hipSuccess) throw std::runtime_error("gpu-direct: replay epoch launch");
}

unsigned direct_replay_fused_blocks_per_mp() noexcept {
    int blocks = 0;
    if (hipOccupancyMaxActiveBlocksPerMultiprocessor(
            &blocks, reinterpret_cast<const void*>(&direct_replay_fused_kernel),
            static_cast<int>(threads), 0U) != hipSuccess || blocks <= 0) {
        (void)hipGetLastError();
        return 0U;
    }
    return static_cast<unsigned>(blocks);
}

void enqueue_direct_pair(const GpuDirectParts& tx, const GpuDirectParts& rx, const void* source, void* destination,
                         GpuDirectIdentity relative, GpuDirectScratch* scratch, std::uint64_t* produced,
                         const std::uint64_t* flag, GpuDirectError* error, GpuReplayView view, hipStream_t stream,
                         const std::function<void()>& independent, unsigned fused_limit) {
    if (!tx.count || tx.count > 8U || tx.count != rx.count || !source || !destination ||
        reinterpret_cast<std::uintptr_t>(source) % 16U || reinterpret_cast<std::uintptr_t>(destination) % 16U)
        throw std::invalid_argument("gpu-direct: unaligned replay pair");
    std::size_t largest = 0;
    for (unsigned j = 0; j < tx.count; ++j) {
        if (tx.bytes[j] != rx.bytes[j] || tx.bytes[j] % 16U || tx.offset[j] != rx.offset[j] || tx.offset[j] % 16U)
            throw std::invalid_argument("gpu-direct: replay requires symmetric vector parts");
        largest = std::max(largest, tx.bytes[j]);
    }
    const auto plan = gpu_direct_pair_plan(largest, tx.count, static_cast<bool>(independent),
                                           gpu_direct_ranges_overlap(source, destination, relative.bytes), fused_limit);
    const dim3 grid(plan.blocks, tx.count);
    if (plan.fused()) {
        hipLaunchKernelGGL(direct_replay_fused_kernel, grid, dim3(threads), 0, stream, tx, rx,
            static_cast<unsigned*>(const_cast<void*>(source)), static_cast<unsigned*>(destination), relative, scratch, flag,
            error, produced, view);
        if (hipGetLastError() != hipSuccess) throw std::runtime_error("gpu-direct: fused replay pair launch");
        return;
    }
    hipLaunchKernelGGL(direct_replay_kernel<true>, grid, dim3(threads), 0, stream, tx,
        static_cast<unsigned*>(const_cast<void*>(source)), relative, scratch, flag, error, produced, view);
    if (hipGetLastError() != hipSuccess) throw std::runtime_error("gpu-direct: replay scatter launch");
    if (independent) independent();
    hipLaunchKernelGGL(direct_replay_kernel<false>, grid, dim3(threads), 0, stream, rx,
        static_cast<unsigned*>(destination), relative, scratch + 1, flag, error, produced, view);
    if (hipGetLastError() != hipSuccess) throw std::runtime_error("gpu-direct: replay gather launch");
}

void enqueue_scatter(const GpuDirectParts& parts, const void* message, const GpuDirectIdentity& identity, GpuDirectScratch* scratch,
                     std::uint64_t* produced, hipStream_t stream, GpuDirectScatterFence fence) {
    launch<true>(parts, const_cast<void*>(message), identity, scratch, nullptr, nullptr, produced, stream,
                 fence == GpuDirectScatterFence::wave_release);
}
void enqueue_gather(const GpuDirectParts& parts, void* message, const GpuDirectIdentity& identity, GpuDirectScratch* scratch,
                    const std::uint64_t* flag, GpuDirectError* error, hipStream_t stream) {
    launch<false>(parts, message, identity, scratch, flag, error, nullptr, stream);
}
namespace {
// Read-path diagnostics: mode 0 copies (16-byte accesses), mode 1 only reads and sums, mode 2 copies and sums (the
// gather's work without the header).
__global__ __launch_bounds__(threads) void read_test_kernel(const uint4* __restrict__ src, uint4* __restrict__ dst, unsigned long long groups,
                                                            int mode, unsigned long long* sink) {
    unsigned long long sum = 0;
    for (unsigned long long g = static_cast<unsigned long long>(blockIdx.x) * threads + threadIdx.x; g < groups;
         g += static_cast<unsigned long long>(gridDim.x) * threads) {
        const uint4 v = src[g];
        if (mode != 1) dst[g] = v;
        if (mode != 0) {
            const unsigned long long i = 4U * g;
            sum += mix(v.x, i) + mix(v.y, i + 1U) + mix(v.z, i + 2U) + mix(v.w, i + 3U);
        }
    }
    if (mode != 0 && sum == 0x123456789ULL) *sink = sum; // keeps the reads live
}
} // namespace

void enqueue_read_test(const void* src, void* dst, std::size_t bytes, int mode, unsigned blocks, void* sink, hipStream_t stream) {
    if ((reinterpret_cast<std::uintptr_t>(src) | reinterpret_cast<std::uintptr_t>(dst)) % 16U)
        throw std::invalid_argument("gpu-direct read test: unaligned vector");
    hipLaunchKernelGGL(read_test_kernel, dim3(blocks), dim3(threads), 0, stream, static_cast<const uint4*>(src), static_cast<uint4*>(dst),
                       static_cast<unsigned long long>(bytes / 16U), mode, static_cast<unsigned long long*>(sink));
    const auto status = hipGetLastError();
    if (status != hipSuccess) throw std::runtime_error(std::string("gpu-direct read test launch: ") + hipGetErrorString(status));
}

const char* gpu_direct_error_text(std::uint32_t code) noexcept {
    switch (code) {
    case 1: return "the exchange had already failed on the host side";
    case 2: return "the received header is not a GPU-direct header (magic)";
    case 3: return "the peer sent a different sequence";
    case 4: return "the peer runs a different plan";
    case 5: return "the peer is on a different request";
    case 6: return "the peer sent a different collective (tag)";
    case 7: return "the peer sent a different layer";
    case 8: return "the peer sent a different size";
    case 9: return "the payload checksum differs (data corrupted in transit or not visible to the GPU)";
    case 10: return "the reserved header word is nonzero";
    default: return "unknown";
    }
}

} // namespace strix::dist
