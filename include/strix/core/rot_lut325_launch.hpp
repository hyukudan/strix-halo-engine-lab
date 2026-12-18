#pragma once

#include "strix/core/rot_lut325.hpp"
#include "strix/numeric/declared.hpp"

namespace strix::core::rot_lut325 {

// Row-major [inputs, top_k]. Empty ids select the dense path. With no
// coefficients the caller gets individual projections (gate/up). With
// coefficients, reduce slots in order (down). Slot inputs are [R,top_k,K]
// instead of the usual gather from [R,K].
struct Routes {
    std::span<const std::uint32_t> ids{};
    std::span<const float> coefficients{};
    bool slot_inputs{};
};

struct Plan {
    unsigned top_k{}, input_rows{}, projections{}, panels{}, steps{};
    std::size_t x_floats{}, output_floats{}, scratch_floats{};
    [[nodiscard]] explicit constexpr operator bool() const noexcept { return steps != 0; }
};

// S is the Shape of an H64 pair format (strix/core/rot_lut_pair.hpp): the plans, launch structs and device
// schedules are those of every such format, and rot-lut325 names its own through the aliases below.
template <class S>
[[nodiscard]] constexpr Plan plan_for(S s, unsigned inputs, unsigned top_k = 0,
                                      bool slot_inputs = false, bool combine = false) noexcept {
    if (!s.bytes() || !inputs || inputs > kMaxInputs || top_k > s.experts ||
        (!top_k && (s.experts != 1 || slot_inputs || combine)) ||
        top_k > 65535U / inputs) return {};  // grid.y
    const auto slots = inputs * (top_k ? top_k : 1U);
    const auto rows = slot_inputs ? slots : inputs;
    const auto x = std::uint64_t{rows} * s.columns;
    const auto projected = std::uint64_t{slots} * s.rows;
    const auto scratch = x + (combine ? projected : 0U);
    if (scratch > SIZE_MAX / sizeof(float) || projected > SIZE_MAX / sizeof(float)) return {};
    return {top_k, rows, slots, s.rows / (kLanes / s.lanes()), s.groups() / s.lanes(),
            static_cast<std::size_t>(x), static_cast<std::size_t>(combine ? std::uint64_t{inputs} * s.rows : projected),
            static_cast<std::size_t>(scratch)};
}

template <class S>
[[nodiscard]] constexpr Plan plan_for(S shape, unsigned inputs, Routes routes) noexcept {
    if (!inputs || routes.ids.size() > 65535U || routes.ids.size() % inputs ||
        (!routes.coefficients.empty() && routes.coefficients.size() != routes.ids.size())) return {};
    return plan_for(shape, inputs, static_cast<unsigned>(routes.ids.size() / inputs),
                    routes.slot_inputs, !routes.coefficients.empty());
}
[[nodiscard]] constexpr Plan plan(Shape s, unsigned inputs, unsigned top_k = 0,
                                  bool slot_inputs = false, bool combine = false) noexcept {
    return plan_for(s, inputs, top_k, slot_inputs, combine);
}
[[nodiscard]] constexpr Plan plan(Shape shape, unsigned inputs, Routes routes) noexcept {
    return plan_for(shape, inputs, routes);
}

// All spans here refer to device memory. Upload an admitted View's bytes
// unchanged. The caller retains the buffers through stream completion.
// scratch holds the rotated inputs and, for combine, the slot projections.
template <class S>
struct BasicLaunch {
    S shape;
    unsigned inputs;
    std::span<const std::uint8_t> image;
    std::span<const float> x;
    std::span<float> output;
    std::span<float> scratch;
    Routes routes{};

    [[nodiscard]] Plan checked_plan() const noexcept {
        const auto p = plan_for(shape, inputs, routes);
        if (!p || image.size() != shape.bytes() || x.size() != p.x_floats ||
            output.size() != p.output_floats || scratch.size() < p.scratch_floats) return {};
        const auto aligned = [](const void* ptr, unsigned n) {
            return ptr && reinterpret_cast<std::uintptr_t>(ptr) % n == 0;
        };
        if (!aligned(image.data(), kAlignment) || !aligned(scratch.data(), 16) ||
            !aligned(x.data(), alignof(float)) || !aligned(output.data(), alignof(float)) ||
            (p.top_k && !aligned(routes.ids.data(), alignof(std::uint32_t))) ||
            (!routes.coefficients.empty() && !aligned(routes.coefficients.data(), alignof(float)))) return {};
        const auto overlaps = [](auto a, auto b) {
            if (a.empty() || b.empty()) return false;
            const auto u = reinterpret_cast<std::uintptr_t>(a.data());
            const auto v = reinterpret_cast<std::uintptr_t>(b.data());
            return u <= v ? v - u < a.size_bytes() : u - v < b.size_bytes();
        };
        for (auto dest : {output, scratch.first(p.scratch_floats)})
            if (overlaps(dest, image) || overlaps(dest, x) || overlaps(dest, routes.ids) ||
                overlaps(dest, routes.coefficients)) return {};
        return overlaps(output, scratch.first(p.scratch_floats)) ? Plan{} : p;
    }
};
using Launch = BasicLaunch<Shape>;

// Default gated activation of the integer walk: silu(gate) * up through
// the declared exponential, the same bits on the host and both devices.
STRIX_NUMERIC_HD inline float swiglu(float gate, float up) {
    return gate * numeric::declared_sigmoid(gate) * up;
}

// Gated activation of a family that clamps (moe::swiglu_clamp: the gate from
// above, up on both sides): moe::declared_math::swiglu_clamped at this limit,
// the one the device walks are instantiated for. A launch with another
// limit is refused.
inline constexpr float kSwigluClampLimit = 10.0F;

// Integer evaluation (kIntegerIdentity). All spans refer to device memory
// that stays live through stream completion.
// Input stage: x [rows, columns] -> codes [rows, columns], steps [rows, columns / 64].
struct StageA8Launch {
    unsigned rows{}, columns{};
    std::span<const float> x;
    std::span<std::int8_t> codes;
    std::span<float> steps;

    // Optional device CSR sentinel. Rows beyond begins[*count] are scratch.
    const std::uint32_t* begins{};
    const std::uint32_t* count{};

    [[nodiscard]] bool valid() const noexcept {
        if ((begins == nullptr) != (count == nullptr)) return false;
        if (!rows || rows > 65535U || !columns || columns % kGroup) return false;
        const auto n = std::uint64_t{rows} * columns;
        return n <= SIZE_MAX && x.size() == n && codes.size() == n && steps.size() == n / kGroup &&
               reinterpret_cast<std::uintptr_t>(x.data()) % alignof(float) == 0 &&
               reinterpret_cast<std::uintptr_t>(steps.data()) % alignof(float) == 0;
    }
};

// Pairs of one walk. Direct (count null): pair p reads expert experts[p]
// and input row rows[p], or row p (pair_inputs), or row zero. Expert-major
// (count set): the lists of moe_core/compact_route_plan.hpp, written on
// the same stream before the walk. Group g holds pairs begins[g] ..
// begins[g + 1) of expert experts[g], and rows[p] is the input row of
// pair p unless pair_inputs. groups bounds *count and is the launch
// extent. pairs is the number of output rows the lists can address.
struct PairList {
    const std::uint32_t* count{};
    const std::uint32_t* experts{};
    const std::uint32_t* begins{};
    const std::uint32_t* rows{};
    unsigned groups{}, pairs{};
    bool pair_inputs{};
    // Optional distinct destination indices in [0, pairs), one per live pair.
    const std::uint32_t* output_slots{};
    // Routing population before expert partitioning. Zero means all experts are local.
    unsigned routing_experts{};
    // Optional device count followed by M16 group indices, at most one per local expert.
    const std::uint32_t* short_groups{};

    [[nodiscard]] constexpr unsigned expected_pairs(unsigned local) const noexcept {
        return routing_experts > local ? static_cast<unsigned>(std::uint64_t{pairs} * local / routing_experts) : pairs;
    }
};

// Estimate multiplicity from the pair capacity, common to gate/up and down.
// Device-side compaction can leave fewer live pairs.
[[nodiscard]] constexpr bool prefer_m16(unsigned pairs, unsigned experts) noexcept {
    return pairs < 16ULL * experts;
}

inline constexpr unsigned kWmmaChunk = 32U;
inline constexpr int kDotBias = 0x4b400000;
inline constexpr float kDotBiasFloat = 12582912.0F;

// Direct walks have one pair per group. For compacted walks the host
// knows capacity only. Avoid reading back device counts to select a tile.
[[nodiscard]] constexpr bool split_candidate(bool compacted, unsigned expected_pairs, unsigned experts,
                                             unsigned lanes, bool pipeline) noexcept {
    return compacted && !pipeline && experts != 0U && lanes >= 2U && lanes <= 16U &&
           expected_pairs > std::uint64_t{kWmmaChunk} * experts;
}

// Bound the private prompt workspace independently of decode. A descriptor
// covers at most one WMMA tile, not an entire prompt window.
[[nodiscard]] constexpr unsigned prefill_window_rows(unsigned rows, unsigned cap = 256U) noexcept {
    const unsigned limit = cap == 512U || cap == 1024U || cap == 2048U || cap == 4096U ? cap : 256U;
    return rows < limit ? rows : limit;
}


// One walk of one bank (matrices == 1: raw projections) or of a gate and
// an up bank of the same shape (matrices == 2: the family's activation of
// both). out is [pairs, shape.rows]. chunk is 1, 4 or 32 (kWmmaChunk) and
// never changes a bit: 1 when most experts hold one pair, 4 for small
// grouped windows, 32 for tiled integer WMMA prefill/verify.
template <class S>
struct BasicWalkA8Launch {
    S shape;
    std::span<const std::uint8_t> tiles[2];
    unsigned input_rows{};
    std::span<const std::int8_t> codes;
    std::span<const float> steps;
    std::span<float> out;
    PairList pairs;
    unsigned chunk = 1;
    bool allow_imma = true;  // CUDA wide walk can retain its register panel for controlled comparisons.

    [[nodiscard]] bool valid(unsigned matrices) const noexcept {
        if (!shape.bytes() || !input_rows || (chunk != 1 && chunk != 4 && chunk != kWmmaChunk) || !matrices || matrices > 2)
            return false;
        for (unsigned m = 0; m < matrices; ++m)
            if (tiles[m].size() != shape.bytes() || reinterpret_cast<std::uintptr_t>(tiles[m].data()) % kAlignment)
                return false;
        const auto x = std::uint64_t{input_rows} * shape.columns;
        const auto y = std::uint64_t{pairs.pairs} * shape.rows;
        if (x > SIZE_MAX || y > SIZE_MAX || codes.size() != x || steps.size() != x / kGroup || out.size() != y) return false;
        if (reinterpret_cast<std::uintptr_t>(codes.data()) % 16 || reinterpret_cast<std::uintptr_t>(steps.data()) % alignof(float) ||
            reinterpret_cast<std::uintptr_t>(out.data()) % alignof(float)) return false;
        if (!pairs.experts || !pairs.groups || pairs.groups > 65535U || !pairs.pairs) return false;
        if (pairs.count ? !pairs.begins || (!pairs.rows && !pairs.pair_inputs) : pairs.groups != pairs.pairs) return false;
        // Without a row list a pair reads its own row, or the single input row.
        return pairs.rows || (pairs.pair_inputs ? input_rows >= pairs.pairs : input_rows == 1);
    }
};
using WalkA8Launch = BasicWalkA8Launch<Shape>;

// Ordered fold of a row's top_k pairs: out[r] = sum over k in slot order of
// coefficients[r, k] * projected[pair(r, k)], from +0 by FP32 FMA, plus optional
// shared[r] when non-null. inverse maps (r, k) to its pair (the expert-major lists);
// null means r * top_k + k.
struct CombineLaunch {
    unsigned rows{}, top_k{}, width{};
    std::span<const float> projected, coefficients;
    const std::uint32_t* inverse{};
    std::span<float> out;
    const float* shared{};

    [[nodiscard]] bool valid() const noexcept {
        if (!rows || rows > 65535U || !top_k || !width) return false;
        const auto pairs = std::uint64_t{rows} * top_k;
        return pairs * width <= SIZE_MAX && projected.size() == pairs * width && coefficients.size() == pairs &&
               out.size() == std::uint64_t{rows} * width;
    }
};

// Scatter expert-major pair outputs [max_pairs, width] back to original assignment slot indices (slots[p] = r * top_k + k),
// for active pairs p < begins[*group_count] (when group_count and begins are set, else all max_pairs).
struct ScatterPairsLaunch {
    unsigned max_pairs{}, width{};
    std::span<const float> projected;
    const std::uint32_t* slots{};
    const std::uint32_t* group_count{};
    const std::uint32_t* begins{};
    std::span<float> out;

    [[nodiscard]] bool valid() const noexcept {
        if (!max_pairs || max_pairs > 65535U || !width || !slots) return false;
        const auto n = std::uint64_t{max_pairs} * width;
        return n <= SIZE_MAX && projected.size() == n && out.size() >= n &&
               ((group_count == nullptr) == (begins == nullptr));
    }
};

// Expert-major compact route plan for pair walks over experts [first, end) (bank index = expert - first).
struct CompactPairsLaunch {
    const std::uint32_t* ids{};
    unsigned assignments{}, top_k{};
    unsigned first{}, end{};
    unsigned tile_rows{};  // 0 for one group per active expert, 32 or balanced 64 for WMMA tiles
    std::uint32_t* count{};
    std::uint32_t* experts{};
    std::uint32_t* begins{};
    std::uint32_t* rows{};
    std::uint32_t* slots{};
    std::uint32_t* inverse{};
    std::uint32_t* short_groups{};  // 64-row plan only, 1 + (end - first) words

    [[nodiscard]] bool valid() const noexcept {
        return (!short_groups || tile_rows == 64U) && ids && assignments && top_k && end > first && (end - first) <= 512U &&
               count && experts && begins && rows;
    }
};

// Default tile burst per wave for the integer walk, and a backend-neutral selector that trims the burst when a
// smaller value materially reduces CTA wave-tail quantization on the active device's CU/SM count (never hardcoded).
inline constexpr unsigned kWalkWaves = 4U;
inline constexpr unsigned kBurstTiles = 8U;

[[nodiscard]] constexpr unsigned select_walk_burst(unsigned panels, unsigned ksteps, unsigned groups,
                                                   unsigned cu_count, unsigned ctas_per_cu = 8U) noexcept {
    const unsigned max_burst = ksteps >= kBurstTiles ? 1U : kBurstTiles / ksteps;
    if (max_burst <= 1U || panels == 0U || groups == 0U || cu_count == 0U || ctas_per_cu == 0U) return max_burst;
    const unsigned cap = cu_count * ctas_per_cu;
    const auto grid_x_for = [&](unsigned b) noexcept { return 1U + (panels - 1U) / (kWalkWaves * b); };
    const unsigned base_ctas = grid_x_for(max_burst) * groups;
    if (base_ctas >= 4U * cap) return max_burst;
    unsigned best_b = max_burst;
    double best_waste = 2.0;
    for (unsigned b = max_burst; b >= 1U; --b) {
        const unsigned ctas = grid_x_for(b) * groups;
        const unsigned waves = (ctas + cap - 1U) / cap;
        const double waste = static_cast<double>(waves * cap - ctas) / static_cast<double>(waves * cap);
        // Require a meaningful reduction (> 2 percentage points) before shrinking burst.
        if (waste + 0.02 < best_waste) {
            best_waste = waste;
            best_b = b;
        }
    }
    return best_b;
}

// CPU counterpart for the gather and ordered combine with host spans.
void moe(View matrix, std::span<const float> x, unsigned inputs, Routes routes, std::span<float> output);

}  // namespace strix::core::rot_lut325
