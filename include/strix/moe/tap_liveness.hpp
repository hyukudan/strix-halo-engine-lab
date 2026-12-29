#pragma once

#include <cstddef>
#include <cstdint>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define STRIX_TAP_HD __host__ __device__
#else
#define STRIX_TAP_HD
#endif

namespace strix::moe::tap_liveness {

using Bytes = std::uint64_t;
using Stage = std::uint32_t;
inline constexpr Bytes max_bytes = ~Bytes{0};

enum class Role { router, latent, up, down, shexp, taps, residual, lm_head };

struct Buffer {
    Role role;
    Stage start, end; // [start, end), including all consumers
    Bytes bytes;
    Bytes offset = 0;

    // Consumer stages are inclusive. Failure leaves the lifetime unchanged.
    STRIX_TAP_HD constexpr bool consume(Stage stage) noexcept {
        if (stage < start || stage == ~Stage{0} || end < start) return false;
        if (stage >= end) end = stage + 1;
        return true;
    }

    STRIX_TAP_HD constexpr bool active() const noexcept {
        return bytes != 0 && start < end;
    }
};

enum class Status { disjoint, valid_alias, conflict, invalid_interval, overflow };

struct Result {
    Status status;
    Bytes peak = 0; // required arena extent on success
    std::size_t first = 0, second = 0; // offending indices on conflict

    STRIX_TAP_HD constexpr bool ok() const noexcept {
        return status == Status::disjoint || status == Status::valid_alias;
    }
};

STRIX_TAP_HD constexpr bool concurrent(const Buffer& a, const Buffer& b) noexcept {
    return a.active() && b.active() && a.start < b.end && b.start < a.end;
}

// Empty lifetimes and zero-byte buffers reserve no storage.
template<std::size_t N>
STRIX_TAP_HD constexpr Result validate(const Buffer (&buffers)[N]) noexcept {
    Result result{Status::disjoint};
    for (std::size_t i = 0; i < N; ++i) {
        const auto& a = buffers[i];
        if (a.end < a.start) return {Status::invalid_interval, 0, i};
        if (!a.active()) continue;
        if (a.bytes > max_bytes - a.offset) return {Status::overflow, 0, i};
        const Bytes limit = a.offset + a.bytes;
        if (limit > result.peak) result.peak = limit;
        for (std::size_t j = 0; j < i; ++j) {
            const auto& b = buffers[j];
            if (!b.active() || b.offset >= limit || a.offset >= b.offset + b.bytes) continue;
            if (concurrent(a, b)) return {Status::conflict, 0, j, i};
            result.status = Status::valid_alias;
        }
    }
    return result;
}

// Greedy lowest-offset placement, initially in declaration order. If fragmentation
// leaves a gap above the live-byte bound, search other orders (worst case N!).
// In an optimal layout, visiting buffers by ascending offset and sliding each
// left cannot move any buffer right. Thus some order attains the minimum.
// Sizes are in bytes with no implicit padding. Input offsets are ignored and
// replaced only on success. Intended for small, fixed prefill plans.
template<std::size_t N>
STRIX_TAP_HD constexpr Result pack(Buffer (&buffers)[N]) noexcept {
    static_assert(N <= 8, "Exact packing is bounded to eight prefill buffers");
    Bytes lower = 0;
    std::size_t count = 0;
    for (std::size_t i = 0; i < N; ++i) {
        const auto& a = buffers[i];
        if (a.end < a.start) return {Status::invalid_interval, 0, i};
        if (!a.active()) continue;
        ++count;
        Bytes live = 0;
        for (const auto& b : buffers) {
            if (b.start <= a.start && a.start < b.end) {
                if (b.bytes > max_bytes - live) return {Status::overflow};
                live += b.bytes;
            }
        }
        if (live > lower) lower = live;
    }

    Bytes offsets[N]{}, best[N]{}, peaks[N + 1]{};
    bool placed[N]{};
    std::size_t next[N + 1]{}, order[N]{};
    std::size_t depth = 0;
    Bytes limit = max_bytes;
    bool found = count == 0;
    while (count != 0) {
        if (depth == count) {
            found = true;
            limit = peaks[depth];
            for (std::size_t i = 0; i < N; ++i) best[i] = offsets[i];
            if (limit == lower) break;
        }
        if (depth == count || next[depth] == N) {
            if (!depth) break;
            placed[order[--depth]] = false;
            continue;
        }
        const auto i = next[depth]++;
        const auto& a = buffers[i];
        if (placed[i] || !a.active()) continue;
        Bytes pos = 0;
        bool moved;
        do {
            moved = false;
            for (std::size_t j = 0; j < N; ++j) {
                if (!placed[j] || !concurrent(a, buffers[j])) continue;
                const Bytes end = offsets[j] + buffers[j].bytes;
                if (pos >= end || (pos <= offsets[j] && a.bytes <= offsets[j] - pos)) continue;
                pos = end;
                moved = true;
            }
        } while (moved);
        if (a.bytes > max_bytes - pos) continue;
        const Bytes end = pos + a.bytes;
        const Bytes peak = peaks[depth] > end ? peaks[depth] : end;
        if (found && peak >= limit) continue;
        offsets[i] = pos;
        placed[i] = true;
        order[depth] = i;
        peaks[++depth] = peak;
        next[depth] = 0;
    }
    if (!found) return {Status::overflow};
    for (std::size_t i = 0; i < N; ++i) buffers[i].offset = best[i];
    return validate(buffers);
}

} // namespace strix::moe::tap_liveness

#undef STRIX_TAP_HD
