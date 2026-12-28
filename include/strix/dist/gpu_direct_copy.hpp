#pragma once

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <functional>

namespace strix::dist {

// The parts of one exchange: part j is bytes [offset[j], offset[j] + bytes[j]) of the message and lives at
// slot[j] (a device pointer into stream j's arena). Every part but the last is whole 4-byte words; the last one's
// final word travels zero-padded, and the 64-byte header follows it (at the last part's bytes rounded up to 4).
struct GpuDirectParts {
    unsigned count = 0;
    void* slot[8] = {};
    std::size_t offset[8] = {};
    std::size_t bytes[8] = {};
};

// The identity of one exchange, carried in-band after the payload and checked by the receiver's GPU.
struct GpuDirectIdentity {
    std::uint64_t sequence = 0, plan = 0, request = 0, bytes = 0;
    std::uint32_t tag = 0, layer = 0;
};
inline constexpr std::uint64_t gpu_direct_header_magic = 0x31444750434e5953ULL; // "SYNCPGD1"
inline constexpr std::size_t gpu_direct_header_bytes = 64;
struct GpuDirectHeader {
    std::uint64_t magic, sequence, plan, request, bytes, checksum;
    std::uint32_t tag, layer;
    std::uint64_t reserved;
};
static_assert(sizeof(GpuDirectHeader) == gpu_direct_header_bytes);

// Wire v1 rounds to four bytes. A header may start four bytes past an
// eight-byte boundary, so only a local object has GpuDirectHeader alignment.
#if defined(__HIPCC__)
__host__ __device__
#endif
inline unsigned* gpu_direct_header_words(void* slot, std::size_t bytes) {
    return static_cast<unsigned*>(slot) + bytes / 4U + (bytes % 4U != 0U);
}
#if defined(__HIPCC__)
__host__ __device__
#endif
inline void gpu_direct_store_header(unsigned* wire, const GpuDirectHeader& header) {
    __builtin_memcpy(wire, &header, sizeof(header));
}
#if defined(__HIPCC__)
__host__ __device__
#endif
inline GpuDirectHeader gpu_direct_load_header(const unsigned* wire) {
    GpuDirectHeader header;
    __builtin_memcpy(&header, wire, sizeof(header));
    return header;
}

inline bool gpu_direct_vector_copy(const GpuDirectParts& parts, const void* message) {
    auto alignment = reinterpret_cast<std::uintptr_t>(message);
    for (unsigned j = 0; j < parts.count; ++j)
        alignment |= reinterpret_cast<std::uintptr_t>(parts.slot[j]) | parts.offset[j];
    return alignment % 16U == 0;
}

// Why a received exchange was refused, written by the gather kernel (host-mapped coherent memory) before it traps.
struct GpuDirectError {
    std::uint32_t code;      // 0 none; 1 host failure; 2 magic, 3 sequence, 4 plan, 5 request, 6 tag, 7 layer, 8 size, 9 checksum, 10 reserved
    std::uint32_t tag, layer, peer_tag, peer_layer;
    std::uint32_t pad;
    std::uint64_t sequence;
};
[[nodiscard]] const char* gpu_direct_error_text(std::uint32_t code) noexcept;

// Device scratch of one direction (checksum accumulation; reset by the kernel that consumes it).
struct GpuDirectScratch {
    unsigned long long sum;
    unsigned int blocks_done;
    unsigned int pad;
};

// How the scatter orders its slot stores before the `produced` record.
//   block_seq_cst  the earlier default (STRIX_DIST_GPU_SCATTER_FENCE=seq_cst): thread 0's wave of each block runs
//                  a system-scope seq_cst fence before the block is counted. The other waves of a block are not
//                  fenced, so `produced` alone does not order every slot store: the caller confirms the copy with the
//                  kernel's event before the slots are read.
//   wave_release   the default: every wave of every block completes its own stores (a release fence) before the
//                  block is counted, and the header's before `produced`. `produced` then follows every slot store of
//                  the launch. Neither form replaces the system-release event before DMA reads cached TX memory.
enum class GpuDirectScatterFence { block_seq_cst, wave_release };

// One launch: message -> slots, then the header (identity + checksum of every 4-byte word) after the last part.
// `produced` (host-mapped, may be null): the scatter's last block stores identity.sequence there after the header's
// fence (see GpuDirectScatterFence for what that record orders).
void enqueue_scatter(const GpuDirectParts& parts, const void* message, const GpuDirectIdentity& identity, GpuDirectScratch* scratch,
                     std::uint64_t* produced, hipStream_t stream, GpuDirectScatterFence fence = GpuDirectScatterFence::wave_release);
// One launch: slots -> message, then the received header is checked against `identity`, the checksum of the
// received words and the failure flag; any mismatch records the reason in `error` and traps (the stream's queue
// faults, so no later work runs on it and later HIP calls fail). `flag` is the exchange's 64-bit completion flag (failure
// value 0xffffffffffffffff).
void enqueue_gather(const GpuDirectParts& parts, void* message, const GpuDirectIdentity& identity, GpuDirectScratch* scratch,
                    const std::uint64_t* flag, GpuDirectError* error, hipStream_t stream);

// One device epoch load per graph, followed by scatter + bounded acquire/gather
// for each relative message. Gate, base and epoch are separate device words.
struct GpuReplayView {
    std::uint64_t* gate = nullptr;
    std::uint64_t* abort = nullptr;
    std::uint64_t budget = 0;
};
void enqueue_direct_epoch(std::uint64_t* gate, const std::uint64_t* mapped_ring, hipStream_t stream);
// Active co-resident workgroups per multiprocessor of the fused replay pair kernel on the current device (0 on failure).
[[nodiscard]] unsigned direct_replay_fused_blocks_per_mp() noexcept;
// `fused_limit` (0 = two launches): the largest co-resident grid, in workgroups, for which a pair without
// `independent` work and with disjoint source and destination records one fused launch (gpu_direct_pair_plan.hpp).
void enqueue_direct_pair(const GpuDirectParts& tx, const GpuDirectParts& rx, const void* source, void* destination,
                         GpuDirectIdentity relative, GpuDirectScratch* scratch, std::uint64_t* produced,
                         const std::uint64_t* flag, GpuDirectError* error, GpuReplayView view, hipStream_t stream,
                         const std::function<void()>& independent, unsigned fused_limit = 0);

// Diagnostics of the read path (not used by exchanges): mode 0 copy, 1 read + checksum only, 2 copy + checksum.
void enqueue_read_test(const void* src, void* dst, std::size_t bytes, int mode, unsigned blocks, void* sink, hipStream_t stream);

} // namespace strix::dist
