#pragma once

#include <cstdint>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define STRIX_MOE_PLAN_HD __host__ __device__
#else
#define STRIX_MOE_PLAN_HD
#endif

namespace strix::moe {

enum class HiddenDemand : unsigned {
    none = 0, logits_last = 1, mtp_taps_3 = 2, prenorm_residual = 4, vision_merge = 8
};
enum class ActivationRep { fp32, fp16, bf16, q8_1 };

STRIX_MOE_PLAN_HD constexpr HiddenDemand operator|(HiddenDemand a, HiddenDemand b) noexcept {
    return static_cast<HiddenDemand>(static_cast<unsigned>(a) | static_cast<unsigned>(b));
}
STRIX_MOE_PLAN_HD constexpr bool has_demand(HiddenDemand mask, HiddenDemand bit) noexcept {
    return (static_cast<unsigned>(mask) & static_cast<unsigned>(bit)) != 0;
}

struct HiddenPlan {
    ActivationRep rep;
    std::uint64_t hidden_rows, prenorm_rows;
    unsigned tap_planes;
};

// Preserve the caller's representation. Vision needs all final rows including
// the last one. Pre-norm and taps are distinct captures, never implicit copies.
STRIX_MOE_PLAN_HD constexpr HiddenPlan resolve_hidden(
    HiddenDemand demand, ActivationRep rep, std::uint64_t rows) noexcept {
    return {rep, has_demand(demand, HiddenDemand::vision_merge) ? rows :
                     (rows && has_demand(demand, HiddenDemand::logits_last) ? 1U : 0U),
            has_demand(demand, HiddenDemand::prenorm_residual) ? rows : 0,
            rows && has_demand(demand, HiddenDemand::mtp_taps_3) ? 3U : 0U};
}

struct PrefillWindow {
    std::uint64_t offset{}, rows{};
};

// Pass the enclosing window's end as limit. Only the prompt tail may be
// short. A zero width denotes invalid geometry or end of iteration.
struct PrefillWindows {
    std::uint64_t outer{}, router{}, up_proj{};

    STRIX_MOE_PLAN_HD static constexpr PrefillWindow next(
        std::uint64_t offset, std::uint64_t limit, std::uint64_t width) noexcept {
        return {offset, offset >= limit ? 0 : (limit - offset < width ? limit - offset : width)};
    }
};

STRIX_MOE_PLAN_HD constexpr PrefillWindows plan_windows(
    std::uint64_t chunk, std::uint64_t alignment = 1) noexcept {
    const auto router = chunk < 4096 ? chunk : 4096;
    const auto up = router < 2048 ? router : 2048;
    if (!alignment || !chunk || chunk % alignment || router % alignment || up % alignment)
        return {};
    return {chunk, router, up};
}

enum class PrefillBackend { cuda, hip };
enum class PrefillRoute { direct_fp32, grouped_bf16 };
enum class PrefillStatus { ok, invalid, overflow };

struct PrefillShape {
    std::uint64_t tokens, hidden, latent, inter, shexp_inter, experts, top_k, chunk_window;
    bool has_mtp, use_fp16_state;
    PrefillBackend backend;
};

struct PrefillScratch {
    PrefillStatus status = PrefillStatus::invalid;
    std::uint64_t router{}, latent{}, up{}, down{}, shared_exp{}, taps{};
    std::uint64_t peak_bytes{}, disjoint_bytes{}, saved_bytes{};
};

namespace prefill_detail {
struct Bytes {
    bool overflow{};
    STRIX_MOE_PLAN_HD constexpr std::uint64_t mul(std::uint64_t a, std::uint64_t b) noexcept {
        if (b && a > UINT64_MAX / b) {
            overflow = true;
            return 0;
        }
        return a * b;
    }
    STRIX_MOE_PLAN_HD constexpr std::uint64_t add(std::uint64_t a, std::uint64_t b) noexcept {
        if (a > UINT64_MAX - b) {
            overflow = true;
            return 0;
        }
        return a + b;
    }
};
} // namespace prefill_detail

// Payload bytes for a single rank. Both backends can bind either layout.
// Excludes weights, allocator padding, kernel-private workspaces and caller-
// owned hidden outputs. Finish each router window (including combine) before
// advancing. Complete up/down for each inner window before reusing its slots.
// Shared expert may overlap routed work. Three taps survive the entire chunk.
STRIX_MOE_PLAN_HD constexpr PrefillScratch plan_prefill(
    PrefillShape s, PrefillRoute route = PrefillRoute::direct_fp32) noexcept {
    if (!s.hidden || !s.latent || !s.inter || !s.top_k || s.top_k > s.experts ||
        !s.chunk_window || (s.backend != PrefillBackend::cuda && s.backend != PrefillBackend::hip) ||
        (route != PrefillRoute::direct_fp32 && route != PrefillRoute::grouped_bf16))
        return {};
    PrefillScratch p{};
    p.status = PrefillStatus::ok;
    if (!s.tokens) return p;
    const auto w = plan_windows(s.chunk_window);
    const auto t = PrefillWindows::next(0, s.tokens, w.outer).rows;
    const auto r = PrefillWindows::next(0, t, w.router).rows;
    const auto u = PrefillWindows::next(0, r, w.up_proj).rows;
    const bool grouped = route == PrefillRoute::grouped_bf16;
    prefill_detail::Bytes b{};
    const auto slots = b.mul(u, s.top_k);
    const auto logits = b.mul(b.mul(r, s.experts), 4);
    const auto picks = b.mul(b.mul(r, s.top_k), 8); // id and weight
    p.router = b.add(logits, picks);
    if (grouped) {
        // Counts, offsets with sentinel, cursors and three permutation maps.
        const auto tables = b.add(b.mul(s.experts, 12), 4);
        p.router = b.add(p.router, b.add(tables, b.mul(slots, 12)));
    }
    const auto z = b.mul(b.mul(r, s.latent), 4);
    const auto projected = b.mul(b.mul(r, s.hidden), 4);
    p.latent = b.add(b.mul(z, 2), projected); // z, mixed, hidden projection
    const auto packed = grouped ? b.mul(b.mul(slots, s.latent), 2) : 0;
    p.up = b.add(packed, b.mul(b.mul(slots, s.inter), grouped ? 2 : 4));
    p.down = b.mul(b.mul(slots, s.latent), 4);
    if (s.shexp_inter)
        p.shared_exp = b.mul(b.mul(t, b.add(s.shexp_inter, s.hidden)), 4);
    const auto state = resolve_hidden(s.has_mtp ? HiddenDemand::mtp_taps_3 : HiddenDemand::none,
                                      s.use_fp16_state ? ActivationRep::fp16 : ActivationRep::fp32, t);
    if (state.tap_planes)
        p.taps = b.mul(b.mul(t, s.hidden), state.rep == ActivationRep::fp16 ? 6 : 12);

    const auto routed = b.add(b.add(p.router, p.latent), b.add(p.up, p.down));
    p.disjoint_bytes = b.add(routed, b.add(p.shared_exp, p.taps));
    // Router logits die before up. Reuse that range for up only. z dies
    // per inner slice after up. Mix that slice before reusing down, writing
    // into the corresponding consumed z rows. Down must coexist with up.
    p.saved_bytes = b.add(z, logits < p.up ? logits : p.up);
    if (b.overflow) {
        PrefillScratch failure{};
        failure.status = PrefillStatus::overflow;
        return failure;
    }
    p.peak_bytes = p.disjoint_bytes - p.saved_bytes;
    return p;
}

} // namespace strix::moe

#undef STRIX_MOE_PLAN_HD
