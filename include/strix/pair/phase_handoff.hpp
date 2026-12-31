#pragma once
// Shared phase-handoff contract for transitioning from prefill (solo, tensor, window ring, or layer stages)
// to decode (solo or tensor-parallel) across models. Host only, backend-neutral.
//
// Owns:
//   - Route selection (`choose`) reusing `strix::pair::ring::admits`
//   - Piece validation: bounds checking, no self-overlap, full coverage across ranks with zero gaps/overlaps
//   - Deterministic FNV-1a 64-bit handoff digest (`digest`) and mismatch refusal (`verify_digest`)
//   - Ordered decode transition (`enter_decode`): quiesce -> canonicalize -> slice(segments) -> activate_decode
//   - Ordered prefill transition (`enter_prefill`): quiesce -> activate_prefill
//
// Reuses `strix::pair::tp::Segment` and `strix::host_fnv` without replacing existing pair headers.
// Weight views remain separate from state pieces (`ExpertView`).
// Home: shared (host shared).
#include "strix/fnv.hpp"
#include "strix/pair/tp_layout.hpp"
#include "strix/pair/window_ring.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace strix::pair::handoff {

enum class Prefill : std::uint8_t { solo, tensor, ring, stages };
enum class Decode : std::uint8_t { solo, tensor };
enum class DecodeRoute : std::uint8_t { automatic, tensor, solo };
enum class Rule : std::uint8_t { replicated, segments, reset, drop };

struct Piece {
    std::string_view name;
    std::uint32_t layer = 0;
    Rule rule = Rule::replicated;
    std::uint32_t total_units = 0;   // full global unit count (required for Rule::segments)
    std::size_t unit_bytes = 0;      // bytes per head / channel / row
    std::vector<tp::Segment> keep;   // this rank's units, in local order (Rule::segments only)
};

struct Traits {
    std::uint32_t world = 2U;
    bool has_full_weights = true;
    bool supports_ring = true;
    bool supports_stages = false;
    bool supports_tensor_decode = true;
    bool supports_tensor_prefill = false;
    bool supports_shared_weights = false;
    bool supports_drafter = false;
};

struct Policy {
    Prefill preferred_prefill = Prefill::ring;
    Decode preferred_decode = Decode::tensor;
    DecodeRoute decode_route = DecodeRoute::tensor;  // preserves existing behavior; automatic picks tensor iff ring
    bool allow_shared_weights = true;
    bool allow_drafter = false;
};

struct Route {
    Prefill prefill = Prefill::solo;
    Decode decode = Decode::solo;
    bool shared_weights = false;
    bool drafter = false;

    [[nodiscard]] constexpr bool operator==(const Route&) const noexcept = default;
};

struct ExpertView {
    std::uint64_t base = 0;       // byte offset into the shared store
    std::uint32_t id_scale = 1U;  // e.g. 2 for TP2 (id' = 2 * id + rank)
    std::uint32_t id_offset = 0;  // e.g. rank for TP2
    std::uint32_t row_blocks = 0; // row pitch in 32-weight blocks (0 = compact)
};

struct Ops {
    std::function<void()> quiesce;
    std::function<void()> canonicalize;
    std::function<void()> activate_decode;
    std::function<void()> activate_prefill;
    std::function<void(const Piece&)> slice;  // invoked for each Rule::segments piece in list order
};

[[nodiscard]] inline tp::Segment contiguous_share(std::uint32_t total_units, std::uint32_t rank, std::uint32_t world) {
    if (world == 0U || rank >= world)
        throw std::invalid_argument("handoff: rank must be in [0, world) with world >= 1");
    if (total_units == 0U || total_units % world != 0U)
        throw std::invalid_argument("handoff: total_units must be positive and evenly divisible by world");
    const std::uint32_t count = total_units / world;
    return tp::Segment{rank * count, count};
}

[[nodiscard]] inline Route choose(std::size_t prompt, std::uint32_t width, const Traits& traits, const Policy& policy) {
    if (traits.world == 0U) throw std::invalid_argument("handoff: world must be at least 1");
    if (traits.world < 2U) {
        if (!traits.has_full_weights) throw std::invalid_argument("handoff: solo route requires full weights");
        return Route{Prefill::solo, Decode::solo, false, traits.supports_drafter && policy.allow_drafter};
    }

    Prefill prefill = Prefill::solo;
    if (policy.preferred_prefill == Prefill::ring && traits.supports_ring && traits.has_full_weights &&
        ring::admits(prompt, width, traits.world)) {
        prefill = Prefill::ring;
    } else if (policy.preferred_prefill == Prefill::stages && traits.supports_stages &&
               ring::admits(prompt, width, traits.world)) {
        prefill = Prefill::stages;
    } else if (policy.preferred_prefill == Prefill::tensor && traits.supports_tensor_prefill) {
        prefill = Prefill::tensor;
    } else if (traits.has_full_weights) {
        prefill = Prefill::solo;
    } else if (traits.supports_tensor_prefill) {
        prefill = Prefill::tensor;
    } else {
        throw std::invalid_argument("handoff: no valid prefill mode for given traits");
    }

    const bool want_tensor =
        policy.decode_route == DecodeRoute::automatic ? (prefill == Prefill::ring)
        : policy.decode_route == DecodeRoute::solo    ? false
                                                      : (policy.preferred_decode == Decode::tensor);
    Decode decode = Decode::solo;
    if (want_tensor && traits.supports_tensor_decode) {
        decode = Decode::tensor;
    } else if (traits.has_full_weights) {
        decode = Decode::solo;
    } else if (traits.supports_tensor_decode) {
        decode = Decode::tensor;
    } else {
        throw std::invalid_argument("handoff: no valid decode mode for given traits");
    }

    const bool shared_weights = decode == Decode::tensor && prefill != Prefill::tensor && traits.has_full_weights &&
                                traits.supports_shared_weights && policy.allow_shared_weights;
    const bool drafter = traits.supports_drafter && policy.allow_drafter;
    return Route{prefill, decode, shared_weights, drafter};
}

inline void validate_piece(const Piece& piece) {
    if (piece.name.empty()) throw std::invalid_argument("handoff: piece name must be non-empty");
    if (piece.rule != Rule::segments) {
        if (!piece.keep.empty())
            throw std::invalid_argument("handoff: non-segmented piece '" + std::string(piece.name) + "' must have empty keep");
        return;
    }
    if (piece.total_units == 0U)
        throw std::invalid_argument("handoff: segmented piece '" + std::string(piece.name) + "' requires total_units > 0");
    if (piece.unit_bytes == 0U)
        throw std::invalid_argument("handoff: segmented piece '" + std::string(piece.name) + "' requires unit_bytes > 0");

    std::vector<tp::Segment> sorted;
    sorted.reserve(piece.keep.size());
    for (const auto& seg : piece.keep) {
        if (seg.count == 0U)
            throw std::invalid_argument("handoff: zero-length segment in piece '" + std::string(piece.name) + "'");
        if (seg.global > piece.total_units || seg.count > piece.total_units - seg.global)
            throw std::invalid_argument("handoff: segment out of bounds in piece '" + std::string(piece.name) + "'");
        sorted.push_back(seg);
    }
    std::sort(sorted.begin(), sorted.end(), [](const tp::Segment& a, const tp::Segment& b) {
        return a.global < b.global || (a.global == b.global && a.count < b.count);
    });
    for (std::size_t i = 1; i < sorted.size(); ++i) {
        const std::uint32_t prev_end = sorted[i - 1].global + sorted[i - 1].count;
        if (sorted[i].global < prev_end)
            throw std::invalid_argument("handoff: overlapping local segments in piece '" + std::string(piece.name) + "'");
    }
}

// Validates that every rank lists matching pieces in the same order and that for every Rule::segments piece,
// the union of segments across all ranks covers [0, total_units) exactly once (zero gaps, zero overlaps).
inline void validate_coverage(std::span<const std::vector<Piece>> per_rank) {
    if (per_rank.empty()) throw std::invalid_argument("handoff: per_rank must be non-empty");
    const std::size_t count = per_rank[0].size();
    for (std::size_t r = 1; r < per_rank.size(); ++r) {
        if (per_rank[r].size() != count)
            throw std::invalid_argument("handoff: piece count mismatch across ranks");
    }

    for (std::size_t i = 0; i < count; ++i) {
        const Piece& ref = per_rank[0][i];
        validate_piece(ref);
        for (std::size_t r = 1; r < per_rank.size(); ++r) {
            const Piece& p = per_rank[r][i];
            validate_piece(p);
            if (p.name != ref.name || p.layer != ref.layer || p.rule != ref.rule || p.total_units != ref.total_units ||
                p.unit_bytes != ref.unit_bytes) {
                throw std::invalid_argument("handoff: piece metadata mismatch across ranks for '" + std::string(ref.name) + "'");
            }
        }
        if (ref.rule != Rule::segments) continue;

        std::vector<tp::Segment> all;
        for (const auto& rank_pieces : per_rank) {
            const auto& keep = rank_pieces[i].keep;
            all.insert(all.end(), keep.begin(), keep.end());
        }
        if (all.empty())
            throw std::invalid_argument("handoff: incomplete coverage (no segments) for piece '" + std::string(ref.name) + "'");

        std::sort(all.begin(), all.end(), [](const tp::Segment& a, const tp::Segment& b) {
            return a.global < b.global || (a.global == b.global && a.count < b.count);
        });
        std::uint32_t cursor = 0U;
        for (const auto& seg : all) {
            if (seg.global > cursor)
                throw std::invalid_argument("handoff: incomplete coverage (gap) in piece '" + std::string(ref.name) + "'");
            if (seg.global < cursor)
                throw std::invalid_argument("handoff: overlapping coverage across ranks in piece '" + std::string(ref.name) + "'");
            cursor += seg.count;
        }
        if (cursor != ref.total_units)
            throw std::invalid_argument("handoff: incomplete coverage (trailing gap) in piece '" + std::string(ref.name) + "'");
    }
}

[[nodiscard]] inline std::uint64_t digest(const Route& route, std::span<const Piece> pieces,
                                          std::size_t prompt_len = 0, std::uint32_t window_width = 0,
                                          std::uint64_t request_seq = 0, bool mtp = false) noexcept {
    std::uint64_t h = host_fnv::field(host_fnv::offset64, "STRIX_PHASE_HANDOFF_V1");
    h = host_fnv::byte(h, static_cast<unsigned char>(route.prefill));
    h = host_fnv::byte(h, static_cast<unsigned char>(route.decode));
    h = host_fnv::byte(h, route.shared_weights ? 1U : 0U);
    h = host_fnv::byte(h, route.drafter ? 1U : 0U);
    h = host_fnv::word(h, static_cast<std::uint64_t>(prompt_len));
    h = host_fnv::word(h, static_cast<std::uint64_t>(window_width));
    h = host_fnv::word(h, request_seq);
    h = host_fnv::byte(h, mtp ? 1U : 0U);
    h = host_fnv::word(h, static_cast<std::uint64_t>(pieces.size()));
    for (const auto& p : pieces) {
        h = host_fnv::field(h, p.name);
        h = host_fnv::word(h, static_cast<std::uint64_t>(p.layer));
        h = host_fnv::byte(h, static_cast<unsigned char>(p.rule));
        h = host_fnv::word(h, static_cast<std::uint64_t>(p.total_units));
        h = host_fnv::word(h, static_cast<std::uint64_t>(p.unit_bytes));
        h = host_fnv::word(h, static_cast<std::uint64_t>(p.keep.size()));
        for (const auto& seg : p.keep) {
            h = host_fnv::word(h, static_cast<std::uint64_t>(seg.global));
            h = host_fnv::word(h, static_cast<std::uint64_t>(seg.count));
        }
    }
    return h;
}

inline void verify_digest(std::uint64_t local, std::uint64_t peer) {
    if (local != peer) throw std::runtime_error("handoff: digest mismatch");
}

inline void enter_prefill(const Ops& ops) {
    if (ops.quiesce) ops.quiesce();
    if (ops.activate_prefill) ops.activate_prefill();
}

inline void enter_decode(const Route& route, std::span<const Piece> pieces, const Ops& ops,
                         std::optional<std::uint64_t> expected_digest = std::nullopt,
                         std::size_t prompt_len = 0, std::uint32_t window_width = 0,
                         std::uint64_t request_seq = 0, bool mtp = false) {
    if (expected_digest.has_value())
        verify_digest(digest(route, pieces, prompt_len, window_width, request_seq, mtp), *expected_digest);
    for (const auto& p : pieces) validate_piece(p);

    if (ops.quiesce) ops.quiesce();
    if (ops.canonicalize) ops.canonicalize();
    for (const auto& p : pieces) {
        if (p.rule == Rule::segments) {
            if (!ops.slice)
                throw std::invalid_argument("handoff: slice hook required for segmented piece '" + std::string(p.name) + "'");
            ops.slice(p);
        }
    }
    if (ops.activate_decode) ops.activate_decode();
}

}  // namespace strix::pair::handoff
