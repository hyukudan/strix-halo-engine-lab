#pragma once

// GFOLD-2 Zero-Barrier Producer-Consumer MoE Tile Queue.
//
// Original optimization #3 (superseding ROCm/plasm 302b89e GFOLD):
//   - Per-tile individual publication (`tile_ready[t] = seq`) instead of a
//     single global `done_flag`, so consumer waves/CTAs can start preexp /
//     FP4-quant and the first GEMM (up/gate) on tile 0 as soon as the router
//     closes that expert, without waiting for the tail of bucketing.
//   - Cache-line aligned (`alignas(128)`) slots and producer/consumer counter
//     blocks to eliminate false-sharing across SMs / CUs / CPU cores.
//   - Bounded polling with configurable `max_polls` (no unbounded spin-wait).
//   - 100% SDK-free on host (C++20 `std::atomic_ref`); native release/acquire
//     memory ordering on CUDA `sm_120a` (`st.release.gpu.global.u32` /
//     `ld.acquire.gpu.global.u32`) and HIP `gfx1151` (`__atomic_store_n` /
//     `__atomic_load_n`).

#include <cstddef>
#include <cstdint>

#if defined(__CUDA_ARCH__)
#define STRIX_GFOLD2_HD __host__ __device__
#define STRIX_GFOLD2_INLINE __forceinline__
#elif defined(__HIPCC__) || defined(__CUDACC__)
#include <atomic>
#define STRIX_GFOLD2_HD __host__ __device__
#define STRIX_GFOLD2_INLINE __forceinline__
#else
#include <atomic>
#define STRIX_GFOLD2_HD
#define STRIX_GFOLD2_INLINE inline
#endif

namespace strix::moe_core {

inline constexpr std::size_t kGfold2CacheLineBytes = 128U;
inline constexpr std::uint32_t kGfold2DefaultMaxPolls = 1000000U;

// Bitflags describing which pipeline stages have been published for a tile.
enum Gfold2StageFlag : std::uint32_t {
    kGfold2StageNone = 0U,
    kGfold2StageRouterClosed = 1U << 0U,
    kGfold2StagePreexpReady = 1U << 1U,
    kGfold2StageFp4QuantReady = 1U << 2U,
    kGfold2StageUpGateReady = 1U << 3U,
    kGfold2StageDownReady = 1U << 4U,
};

enum class Gfold2PollStatus : std::uint8_t {
    Ready = 0U,
    Timeout = 1U,
    OutOfRange = 2U,
};

struct Gfold2PollResult {
    Gfold2PollStatus status = Gfold2PollStatus::Timeout;
    std::uint32_t observed_seq = 0U;
    std::uint32_t polls = 0U;

    STRIX_GFOLD2_HD constexpr bool ready() const noexcept {
        return status == Gfold2PollStatus::Ready;
    }
};

// ---------------------------------------------------------------------------
// Low-level cross-backend memory ordering primitives (CUDA / HIP / Host C++20)
// ---------------------------------------------------------------------------

STRIX_GFOLD2_HD STRIX_GFOLD2_INLINE bool gfold2_seq_reached(
    std::uint32_t observed, std::uint32_t expected) noexcept {
    // Wrap-safe half-range comparison for monotonic uint32_t sequence numbers.
    return static_cast<std::int32_t>(observed - expected) >= 0;
}

STRIX_GFOLD2_HD STRIX_GFOLD2_INLINE void gfold2_store_release_u32(
    std::uint32_t* addr, std::uint32_t seq) noexcept {
#if defined(__CUDA_ARCH__)
    asm volatile("st.release.gpu.global.u32 [%0], %1;" ::"l"(addr), "r"(seq) : "memory");
#elif defined(__HIP_DEVICE_COMPILE__)
    __atomic_store_n(addr, seq, __ATOMIC_RELEASE);
#else
    std::atomic_ref<std::uint32_t>(*addr).store(seq, std::memory_order_release);
#endif
}

STRIX_GFOLD2_HD STRIX_GFOLD2_INLINE std::uint32_t gfold2_load_acquire_u32(
    const std::uint32_t* addr) noexcept {
#if defined(__CUDA_ARCH__)
    std::uint32_t v = 0U;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(addr) : "memory");
    return v;
#elif defined(__HIP_DEVICE_COMPILE__)
    return __atomic_load_n(const_cast<std::uint32_t*>(addr), __ATOMIC_ACQUIRE);
#else
    return std::atomic_ref<std::uint32_t>(*const_cast<std::uint32_t*>(addr))
        .load(std::memory_order_acquire);
#endif
}

STRIX_GFOLD2_HD STRIX_GFOLD2_INLINE std::uint32_t gfold2_load_relaxed_u32(
    const std::uint32_t* addr) noexcept {
#if defined(__CUDA_ARCH__)
    std::uint32_t v = 0U;
    asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(addr) : "memory");
    return v;
#elif defined(__HIP_DEVICE_COMPILE__)
    return __atomic_load_n(const_cast<std::uint32_t*>(addr), __ATOMIC_RELAXED);
#else
    return std::atomic_ref<std::uint32_t>(*const_cast<std::uint32_t*>(addr))
        .load(std::memory_order_relaxed);
#endif
}

STRIX_GFOLD2_HD STRIX_GFOLD2_INLINE void gfold2_store_relaxed_u32(
    std::uint32_t* addr, std::uint32_t value) noexcept {
#if defined(__CUDA_ARCH__)
    asm volatile("st.relaxed.gpu.global.u32 [%0], %1;" ::"l"(addr), "r"(value) : "memory");
#elif defined(__HIP_DEVICE_COMPILE__)
    __atomic_store_n(addr, value, __ATOMIC_RELAXED);
#else
    std::atomic_ref<std::uint32_t>(*addr).store(value, std::memory_order_relaxed);
#endif
}

STRIX_GFOLD2_HD STRIX_GFOLD2_INLINE std::uint32_t gfold2_fetch_add_relaxed_u32(
    std::uint32_t* addr, std::uint32_t delta) noexcept {
#if defined(__CUDA_ARCH__)
    return atomicAdd(addr, delta);
#elif defined(__HIP_DEVICE_COMPILE__)
    return __atomic_fetch_add(addr, delta, __ATOMIC_RELAXED);
#else
    return std::atomic_ref<std::uint32_t>(*addr).fetch_add(delta, std::memory_order_relaxed);
#endif
}

STRIX_GFOLD2_HD STRIX_GFOLD2_INLINE std::uint64_t gfold2_fetch_add_relaxed_u64(
    std::uint64_t* addr, std::uint64_t delta) noexcept {
#if defined(__CUDA_ARCH__)
    return static_cast<std::uint64_t>(
        atomicAdd(reinterpret_cast<unsigned long long*>(addr),
                  static_cast<unsigned long long>(delta)));
#elif defined(__HIP_DEVICE_COMPILE__)
    return __atomic_fetch_add(addr, delta, __ATOMIC_RELAXED);
#else
    return std::atomic_ref<std::uint64_t>(*addr).fetch_add(delta, std::memory_order_relaxed);
#endif
}

STRIX_GFOLD2_HD STRIX_GFOLD2_INLINE std::uint64_t gfold2_load_relaxed_u64(
    const std::uint64_t* addr) noexcept {
#if defined(__CUDA_ARCH__)
    std::uint64_t v = 0ULL;
    asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];" : "=l"(v) : "l"(addr) : "memory");
    return v;
#elif defined(__HIP_DEVICE_COMPILE__)
    return __atomic_load_n(const_cast<std::uint64_t*>(addr), __ATOMIC_RELAXED);
#else
    return std::atomic_ref<std::uint64_t>(*const_cast<std::uint64_t*>(addr))
        .load(std::memory_order_relaxed);
#endif
}

STRIX_GFOLD2_HD STRIX_GFOLD2_INLINE void gfold2_store_relaxed_u64(
    std::uint64_t* addr, std::uint64_t value) noexcept {
#if defined(__CUDA_ARCH__)
    asm volatile("st.relaxed.gpu.global.u64 [%0], %1;" ::"l"(addr), "l"(value) : "memory");
#elif defined(__HIP_DEVICE_COMPILE__)
    __atomic_store_n(addr, value, __ATOMIC_RELAXED);
#else
    std::atomic_ref<std::uint64_t>(*addr).store(value, std::memory_order_relaxed);
#endif
}

STRIX_GFOLD2_HD STRIX_GFOLD2_INLINE void gfold2_backoff_hint() noexcept {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    __nanosleep(32);
#elif defined(__HIP_DEVICE_COMPILE__)
    __builtin_amdgcn_s_sleep(1);
#elif defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
    // Keep host header 100% SDK-free; compiler intrinsic requires no extra header on MSVC.
    _mm_pause();
#elif defined(__x86_64__) || defined(__i386__)
    __asm__ __volatile__("pause" ::: "memory");
#elif defined(__aarch64__) || defined(__arm__)
    __asm__ __volatile__("yield" ::: "memory");
#endif
}

// ---------------------------------------------------------------------------
// Cache-line isolated slot & counter structures (128 B aligned, zero false-sharing)
// ---------------------------------------------------------------------------

struct alignas(kGfold2CacheLineBytes) Gfold2TileSlot {
    // Release/acquire publication word: ALWAYS written last by producer and
    // read first with acquire ordering by consumer.
    std::uint32_t ready_seq = 0U;
    std::uint32_t expert_id = 0U;
    std::uint32_t token_offset = 0U;
    std::uint32_t token_count = 0U;
    std::uint32_t stage_flags = kGfold2StageNone;
    std::uint32_t reserved[27]{};
};

static_assert(alignof(Gfold2TileSlot) == kGfold2CacheLineBytes,
              "Gfold2TileSlot must be 128-byte aligned");
static_assert(sizeof(Gfold2TileSlot) == kGfold2CacheLineBytes,
              "Gfold2TileSlot must occupy exactly one 128-byte cache line");

// Producer-owned progress counters (isolated cache line).
struct alignas(kGfold2CacheLineBytes) Gfold2ProducerState {
    std::uint32_t total_tiles = 0U;
    std::uint32_t router_tiles_closed = 0U;
    std::uint32_t last_published_tile = 0U;
    std::uint32_t last_published_seq = 0U;
    std::uint32_t reserved[28]{};
};

static_assert(alignof(Gfold2ProducerState) == kGfold2CacheLineBytes,
              "Gfold2ProducerState must be 128-byte aligned");
static_assert(sizeof(Gfold2ProducerState) == kGfold2CacheLineBytes,
              "Gfold2ProducerState must occupy exactly one 128-byte cache line");

// Overlap telemetry for preexp/FP4-quant and up/gate GEMM (isolated cache line).
struct alignas(kGfold2CacheLineBytes) Gfold2OverlapCounters {
    std::uint32_t preexp_fp4_started = 0U;
    std::uint32_t preexp_fp4_completed = 0U;
    std::uint32_t preexp_fp4_overlapped = 0U;
    std::uint32_t up_gate_started = 0U;
    std::uint32_t up_gate_completed = 0U;
    std::uint32_t up_gate_overlapped = 0U;
    std::uint32_t tile0_early_start = 0U;
    std::uint32_t poll_timeouts = 0U;
    std::uint64_t total_polls = 0ULL;
    std::uint64_t reserved[11]{};
};

static_assert(alignof(Gfold2OverlapCounters) == kGfold2CacheLineBytes,
              "Gfold2OverlapCounters must be 128-byte aligned");
static_assert(sizeof(Gfold2OverlapCounters) == kGfold2CacheLineBytes,
              "Gfold2OverlapCounters must occupy exactly one 128-byte cache line");

// Snapshot copy of queue telemetry for host inspection / logging.
struct Gfold2OverlapSnapshot {
    std::uint32_t total_tiles = 0U;
    std::uint32_t router_tiles_closed = 0U;
    std::uint32_t preexp_fp4_started = 0U;
    std::uint32_t preexp_fp4_completed = 0U;
    std::uint32_t preexp_fp4_overlapped = 0U;
    std::uint32_t up_gate_started = 0U;
    std::uint32_t up_gate_completed = 0U;
    std::uint32_t up_gate_overlapped = 0U;
    std::uint32_t tile0_early_start = 0U;
    std::uint32_t poll_timeouts = 0U;
    std::uint64_t total_polls = 0ULL;
};

// ---------------------------------------------------------------------------
// Non-owning queue view (lightweight descriptor for device kernels)
// ---------------------------------------------------------------------------

struct Gfold2TileQueueView {
    Gfold2ProducerState* producer = nullptr;
    Gfold2OverlapCounters* overlap = nullptr;
    Gfold2TileSlot* slots = nullptr;
    std::uint32_t capacity = 0U;

    STRIX_GFOLD2_HD constexpr bool valid() const noexcept {
        return producer != nullptr && overlap != nullptr && slots != nullptr && capacity > 0U;
    }

    STRIX_GFOLD2_HD STRIX_GFOLD2_INLINE void publish_tile_ready(
        std::uint32_t tile_idx, std::uint32_t seq) noexcept {
        if (!valid() || tile_idx >= capacity) return;
        gfold2_store_release_u32(&slots[tile_idx].ready_seq, seq);
        gfold2_store_relaxed_u32(&producer->last_published_tile, tile_idx);
        gfold2_store_relaxed_u32(&producer->last_published_seq, seq);
    }

    STRIX_GFOLD2_HD STRIX_GFOLD2_INLINE void publish_expert_tile(
        std::uint32_t tile_idx,
        std::uint32_t seq,
        std::uint32_t expert_id,
        std::uint32_t token_offset,
        std::uint32_t token_count,
        std::uint32_t stage_flags = kGfold2StageRouterClosed) noexcept {
        if (!valid() || tile_idx >= capacity) return;
        Gfold2TileSlot& s = slots[tile_idx];
        s.expert_id = expert_id;
        s.token_offset = token_offset;
        s.token_count = token_count;
        s.stage_flags = stage_flags;
        // Release store makes all payload fields visible to any consumer whose
        // acquire load observes `seq`.
        publish_tile_ready(tile_idx, seq);
        if ((stage_flags & kGfold2StageRouterClosed) != 0U) {
            gfold2_fetch_add_relaxed_u32(&producer->router_tiles_closed, 1U);
        }
    }

    STRIX_GFOLD2_HD STRIX_GFOLD2_INLINE std::uint32_t load_tile_ready(
        std::uint32_t tile_idx) const noexcept {
        if (!valid() || tile_idx >= capacity) return 0U;
        return gfold2_load_acquire_u32(&slots[tile_idx].ready_seq);
    }

    STRIX_GFOLD2_HD STRIX_GFOLD2_INLINE Gfold2PollResult poll_tile_ready_result(
        std::uint32_t tile_idx,
        std::uint32_t expected_seq,
        std::uint32_t max_polls = kGfold2DefaultMaxPolls) const noexcept {
        Gfold2PollResult res{};
        if (!valid() || tile_idx >= capacity) {
            res.status = Gfold2PollStatus::OutOfRange;
            return res;
        }
        const std::uint32_t* flag = &slots[tile_idx].ready_seq;
        for (std::uint32_t poll = 0U; poll < max_polls; ++poll) {
            const std::uint32_t obs = gfold2_load_acquire_u32(flag);
            res.observed_seq = obs;
            res.polls = poll + 1U;
            if (gfold2_seq_reached(obs, expected_seq)) {
                res.status = Gfold2PollStatus::Ready;
                gfold2_fetch_add_relaxed_u64(&overlap->total_polls,
                                             static_cast<std::uint64_t>(res.polls));
                return res;
            }
            if ((poll & 15U) == 15U) {
                gfold2_backoff_hint();
            }
        }
        res.status = Gfold2PollStatus::Timeout;
        gfold2_fetch_add_relaxed_u32(&overlap->poll_timeouts, 1U);
        gfold2_fetch_add_relaxed_u64(&overlap->total_polls,
                                     static_cast<std::uint64_t>(max_polls));
        return res;
    }

    STRIX_GFOLD2_HD STRIX_GFOLD2_INLINE bool poll_tile_ready(
        std::uint32_t tile_idx,
        std::uint32_t expected_seq,
        std::uint32_t max_polls = kGfold2DefaultMaxPolls,
        std::uint32_t* polls_out = nullptr) const noexcept {
        const Gfold2PollResult r = poll_tile_ready_result(tile_idx, expected_seq, max_polls);
        if (polls_out != nullptr) *polls_out = r.polls;
        return r.ready();
    }

    // Record start of preexp / FP4-quant stage for `tile_idx`.
    // If router has not yet closed all tiles, this stage overlapped bucketing.
    STRIX_GFOLD2_HD STRIX_GFOLD2_INLINE bool record_preexp_fp4_start(
        std::uint32_t tile_idx) noexcept {
        if (!valid()) return false;
        gfold2_fetch_add_relaxed_u32(&overlap->preexp_fp4_started, 1U);
        const std::uint32_t total = gfold2_load_relaxed_u32(&producer->total_tiles);
        const std::uint32_t closed = gfold2_load_relaxed_u32(&producer->router_tiles_closed);
        const bool overlapped = (total > 1U) && (closed < total);
        if (overlapped) {
            gfold2_fetch_add_relaxed_u32(&overlap->preexp_fp4_overlapped, 1U);
            if (tile_idx == 0U) {
                gfold2_store_relaxed_u32(&overlap->tile0_early_start, 1U);
            }
        }
        return overlapped;
    }

    STRIX_GFOLD2_HD STRIX_GFOLD2_INLINE void record_preexp_fp4_done() noexcept {
        if (!valid()) return;
        gfold2_fetch_add_relaxed_u32(&overlap->preexp_fp4_completed, 1U);
    }

    // Record start of first GEMM (up/gate) for `tile_idx`.
    // Counts overlap if router bucketing or preexp/FP4-quant tail is still running.
    STRIX_GFOLD2_HD STRIX_GFOLD2_INLINE bool record_up_gate_start(
        std::uint32_t tile_idx) noexcept {
        if (!valid()) return false;
        gfold2_fetch_add_relaxed_u32(&overlap->up_gate_started, 1U);
        const std::uint32_t total = gfold2_load_relaxed_u32(&producer->total_tiles);
        const std::uint32_t closed = gfold2_load_relaxed_u32(&producer->router_tiles_closed);
        const std::uint32_t preexp_done = gfold2_load_relaxed_u32(&overlap->preexp_fp4_completed);
        const bool overlapped = (total > 1U) && ((closed < total) || (preexp_done < total));
        if (overlapped) {
            gfold2_fetch_add_relaxed_u32(&overlap->up_gate_overlapped, 1U);
            if (tile_idx == 0U) {
                gfold2_store_relaxed_u32(&overlap->tile0_early_start, 1U);
            }
        }
        return overlapped;
    }

    STRIX_GFOLD2_HD STRIX_GFOLD2_INLINE void record_up_gate_done() noexcept {
        if (!valid()) return;
        gfold2_fetch_add_relaxed_u32(&overlap->up_gate_completed, 1U);
    }

    STRIX_GFOLD2_HD STRIX_GFOLD2_INLINE Gfold2OverlapSnapshot snapshot_overlap() const noexcept {
        Gfold2OverlapSnapshot s{};
        if (!valid()) return s;
        s.total_tiles = gfold2_load_relaxed_u32(&producer->total_tiles);
        s.router_tiles_closed = gfold2_load_relaxed_u32(&producer->router_tiles_closed);
        s.preexp_fp4_started = gfold2_load_relaxed_u32(&overlap->preexp_fp4_started);
        s.preexp_fp4_completed = gfold2_load_relaxed_u32(&overlap->preexp_fp4_completed);
        s.preexp_fp4_overlapped = gfold2_load_relaxed_u32(&overlap->preexp_fp4_overlapped);
        s.up_gate_started = gfold2_load_relaxed_u32(&overlap->up_gate_started);
        s.up_gate_completed = gfold2_load_relaxed_u32(&overlap->up_gate_completed);
        s.up_gate_overlapped = gfold2_load_relaxed_u32(&overlap->up_gate_overlapped);
        s.tile0_early_start = gfold2_load_relaxed_u32(&overlap->tile0_early_start);
        s.poll_timeouts = gfold2_load_relaxed_u32(&overlap->poll_timeouts);
        s.total_polls = gfold2_load_relaxed_u64(&overlap->total_polls);
        return s;
    }
};

// ---------------------------------------------------------------------------
// Fixed-capacity owning GFOLD-2 tile queue (host or shared/mapped arena)
// ---------------------------------------------------------------------------

template <std::size_t MaxTiles>
struct alignas(kGfold2CacheLineBytes) Gfold2TileQueue {
    static_assert(MaxTiles > 0U, "Gfold2TileQueue requires MaxTiles > 0");
    static constexpr std::size_t kCapacity = MaxTiles;

    Gfold2ProducerState producer{};
    Gfold2OverlapCounters overlap{};
    Gfold2TileSlot slots[MaxTiles]{};

    STRIX_GFOLD2_HD constexpr Gfold2TileQueueView view() noexcept {
        return Gfold2TileQueueView{
            &producer,
            &overlap,
            slots,
            static_cast<std::uint32_t>(MaxTiles),
        };
    }

    STRIX_GFOLD2_HD constexpr Gfold2TileQueueView view() const noexcept {
        return Gfold2TileQueueView{
            const_cast<Gfold2ProducerState*>(&producer),
            const_cast<Gfold2OverlapCounters*>(&overlap),
            const_cast<Gfold2TileSlot*>(slots),
            static_cast<std::uint32_t>(MaxTiles),
        };
    }

    STRIX_GFOLD2_HD STRIX_GFOLD2_INLINE void reset(
        std::uint32_t total_tiles = static_cast<std::uint32_t>(MaxTiles)) noexcept {
        const std::uint32_t clamped =
            total_tiles <= static_cast<std::uint32_t>(MaxTiles)
                ? total_tiles
                : static_cast<std::uint32_t>(MaxTiles);
        gfold2_store_relaxed_u32(&producer.total_tiles, clamped);
        gfold2_store_relaxed_u32(&producer.router_tiles_closed, 0U);
        gfold2_store_relaxed_u32(&producer.last_published_tile, 0U);
        gfold2_store_relaxed_u32(&producer.last_published_seq, 0U);

        gfold2_store_relaxed_u32(&overlap.preexp_fp4_started, 0U);
        gfold2_store_relaxed_u32(&overlap.preexp_fp4_completed, 0U);
        gfold2_store_relaxed_u32(&overlap.preexp_fp4_overlapped, 0U);
        gfold2_store_relaxed_u32(&overlap.up_gate_started, 0U);
        gfold2_store_relaxed_u32(&overlap.up_gate_completed, 0U);
        gfold2_store_relaxed_u32(&overlap.up_gate_overlapped, 0U);
        gfold2_store_relaxed_u32(&overlap.tile0_early_start, 0U);
        gfold2_store_relaxed_u32(&overlap.poll_timeouts, 0U);
        gfold2_store_relaxed_u64(&overlap.total_polls, 0ULL);

        for (std::size_t i = 0U; i < MaxTiles; ++i) {
            slots[i].expert_id = 0U;
            slots[i].token_offset = 0U;
            slots[i].token_count = 0U;
            slots[i].stage_flags = kGfold2StageNone;
            gfold2_store_release_u32(&slots[i].ready_seq, 0U);
        }
    }

    STRIX_GFOLD2_HD STRIX_GFOLD2_INLINE void publish_tile_ready(
        std::uint32_t tile_idx, std::uint32_t seq) noexcept {
        view().publish_tile_ready(tile_idx, seq);
    }

    STRIX_GFOLD2_HD STRIX_GFOLD2_INLINE void publish_expert_tile(
        std::uint32_t tile_idx,
        std::uint32_t seq,
        std::uint32_t expert_id,
        std::uint32_t token_offset,
        std::uint32_t token_count,
        std::uint32_t stage_flags = kGfold2StageRouterClosed) noexcept {
        view().publish_expert_tile(tile_idx, seq, expert_id, token_offset, token_count, stage_flags);
    }

    STRIX_GFOLD2_HD STRIX_GFOLD2_INLINE std::uint32_t load_tile_ready(
        std::uint32_t tile_idx) const noexcept {
        return view().load_tile_ready(tile_idx);
    }

    STRIX_GFOLD2_HD STRIX_GFOLD2_INLINE Gfold2PollResult poll_tile_ready_result(
        std::uint32_t tile_idx,
        std::uint32_t expected_seq,
        std::uint32_t max_polls = kGfold2DefaultMaxPolls) const noexcept {
        return view().poll_tile_ready_result(tile_idx, expected_seq, max_polls);
    }

    STRIX_GFOLD2_HD STRIX_GFOLD2_INLINE bool poll_tile_ready(
        std::uint32_t tile_idx,
        std::uint32_t expected_seq,
        std::uint32_t max_polls = kGfold2DefaultMaxPolls,
        std::uint32_t* polls_out = nullptr) const noexcept {
        return view().poll_tile_ready(tile_idx, expected_seq, max_polls, polls_out);
    }

    STRIX_GFOLD2_HD STRIX_GFOLD2_INLINE bool record_preexp_fp4_start(
        std::uint32_t tile_idx) noexcept {
        return view().record_preexp_fp4_start(tile_idx);
    }

    STRIX_GFOLD2_HD STRIX_GFOLD2_INLINE void record_preexp_fp4_done() noexcept {
        view().record_preexp_fp4_done();
    }

    STRIX_GFOLD2_HD STRIX_GFOLD2_INLINE bool record_up_gate_start(
        std::uint32_t tile_idx) noexcept {
        return view().record_up_gate_start(tile_idx);
    }

    STRIX_GFOLD2_HD STRIX_GFOLD2_INLINE void record_up_gate_done() noexcept {
        view().record_up_gate_done();
    }

    STRIX_GFOLD2_HD STRIX_GFOLD2_INLINE Gfold2OverlapSnapshot snapshot_overlap() const noexcept {
        return view().snapshot_overlap();
    }
};

}  // namespace strix::moe_core
