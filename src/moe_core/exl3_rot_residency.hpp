#pragma once
// Codes-scratch residency of the rotated W4A4 EXL3 source (moe_core/exl3_rot_source.hpp, exl3_rot::Pass::encode).
// Backend-neutral (no HIP): host-tested by tests/moe_core/exl3_rot_codes_residency_host_tests.cpp.
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace strix::moe_core::exl3_rot {

// Identity of one built Layer (build_layer), never reused in a process: the codes a pass encodes are a pure function of
// the layer's resident tables and steps, so the serial names them. 0 = no layer.
inline std::uint64_t next_layer_serial() noexcept {
    static std::atomic<std::uint64_t> serial{0};
    return serial.fetch_add(1U, std::memory_order_relaxed) + 1U;
}

// Which layer's codes the one codes scratch of a Pass holds, and on which stream they were enqueued. A pass of the same
// layer on the same stream (the chunks of a layer-major prefill group run back to back) reads them again instead of
// decoding and re-encoding the whole layer: the same bytes, since enqueue_codes is deterministic (same tables, steps,
// kernel), and the stream orders the earlier encode before every later read. Another layer or stream encodes; a failed
// encode holds nothing. Backend-neutral (host-tested).
struct CodesResidency {
    std::uint64_t layer{};  // Layer serial whose codes are in the scratch; 0 = none
    const void* stream{};   // the stream that enqueued them
    [[nodiscard]] constexpr bool holds(std::uint64_t serial, const void* s) const noexcept {
        return serial != 0U && layer == serial && stream == s;
    }
    constexpr void hold(std::uint64_t serial, const void* s) noexcept {
        layer = serial;
        stream = s;
    }
    constexpr void clear() noexcept {
        layer = 0U;
        stream = nullptr;
    }
};

// ---- Resident layer codes (opt-in): `capacity` slots of one layer's codes each, beside the one scratch, so the passes
// of a slotted layer never encode again (repeat prompts, later turns). A layer takes the first free slot the first time
// it is encoded (an engine primes them at load, in its layer order) and keeps it: slots are pinned, never evicted, since
// a layer-major sweep over more layers than slots would make any recency rule miss on every layer. The slot is bound to
// the stream that encoded it (as CodesResidency): a pass on another stream reads the scratch path instead, so no pass
// reads a slot before its encode is ordered before it. A failed encode frees its slot. The codes in a slot are the bytes
// the scratch would hold (the same enqueue_codes on the same tables and steps), so a slotted pass is bitwise the
// unslotted one.
struct CodesSlots {
    std::vector<std::uint64_t> layer;  // Layer serial per slot; 0 = free
    std::vector<const void*> stream;   // the stream that encoded it
    void reset(unsigned capacity) {
        layer.assign(capacity, 0U);
        stream.assign(capacity, nullptr);
    }
    [[nodiscard]] unsigned capacity() const noexcept { return static_cast<unsigned>(layer.size()); }
    [[nodiscard]] unsigned used() const noexcept {
        unsigned n = 0;
        for (const std::uint64_t l : layer) n += l != 0U ? 1U : 0U;
        return n;
    }
    // The slot holding layer `serial` encoded on stream s, or -1.
    [[nodiscard]] int find(std::uint64_t serial, const void* s) const noexcept {
        if (serial == 0U) return -1;
        for (std::size_t i = 0; i < layer.size(); ++i)
            if (layer[i] == serial && stream[i] == s) return static_cast<int>(i);
        return -1;
    }
    // Whether a free slot exists and `serial` does not already occupy a slot on any stream.
    [[nodiscard]] bool can_claim(std::uint64_t serial) const noexcept {
        if (serial == 0U) return false;
        bool has_free = false;
        for (const std::uint64_t l : layer) {
            if (l == serial) return false;
            if (l == 0U) has_free = true;
        }
        return has_free;
    }
    // A free slot for layer `serial` on stream s (held from now on), or -1 when every slot is taken or the layer already
    // holds a slot (of another stream: that pass takes the scratch path).
    [[nodiscard]] int claim(std::uint64_t serial, const void* s) noexcept {
        if (serial == 0U) return -1;
        for (const std::uint64_t l : layer)
            if (l == serial) return -1;
        for (std::size_t i = 0; i < layer.size(); ++i)
            if (layer[i] == 0U) {
                layer[i] = serial;
                stream[i] = s;
                return static_cast<int>(i);
            }
        return -1;
    }
    void drop(int slot) noexcept {
        if (slot < 0 || static_cast<std::size_t>(slot) >= layer.size()) return;
        layer[static_cast<std::size_t>(slot)] = 0U;
        stream[static_cast<std::size_t>(slot)] = nullptr;
    }
};

// The slot count request of an engine switch: unset / empty / "0" = off, a decimal count N (at most kCacheMaxLayers), or
// "auto" = as many layers as the memory guard admits. Anything else is rejected (ok = false).
inline constexpr unsigned kCacheAuto = 0xffffffffU;
inline constexpr unsigned kCacheMaxLayers = 4096U;
struct CacheRequest {
    bool ok;
    unsigned layers;  // 0 off, kCacheAuto, else N
};
[[nodiscard]] constexpr CacheRequest parse_cache_layers(const char* v) noexcept {
    if (v == nullptr || v[0] == '\0') return {true, 0U};
    if (v[0] == 'a' && v[1] == 'u' && v[2] == 't' && v[3] == 'o' && v[4] == '\0') return {true, kCacheAuto};
    unsigned n = 0;
    for (const char* p = v; *p != '\0'; ++p) {
        if (*p < '0' || *p > '9') return {false, 0U};
        n = n * 10U + static_cast<unsigned>(*p - '0');
        if (n > kCacheMaxLayers) return {false, 0U};
    }
    return {true, n};
}
// The memory guard: the reserve kept free after the slots, by default an eighth of the device memory and at least
// 4 GiB (an engine switch may set it), and the slots that fit: min(requested, candidate layers, (free - reserve) / bytes
// per layer); 0 when the free memory is at or below the reserve.
[[nodiscard]] constexpr std::uint64_t cache_reserve_default(std::uint64_t total_bytes) noexcept {
    const std::uint64_t floor = std::uint64_t{4} << 30U;
    return total_bytes / 8U > floor ? total_bytes / 8U : floor;
}
[[nodiscard]] constexpr unsigned cache_slots(unsigned requested, unsigned candidates, std::uint64_t layer_bytes, std::uint64_t free_bytes,
                                             std::uint64_t reserve_bytes) noexcept {
    if (requested == 0U || candidates == 0U || layer_bytes == 0U || free_bytes <= reserve_bytes) return 0U;
    const std::uint64_t fit = (free_bytes - reserve_bytes) / layer_bytes;
    const unsigned want = requested < candidates ? requested : candidates;
    return fit < want ? static_cast<unsigned>(fit) : want;
}

}  // namespace strix::moe_core::exl3_rot
