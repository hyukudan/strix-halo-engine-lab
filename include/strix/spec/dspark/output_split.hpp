#pragma once
// Output-split (column-parallel) placement of a DSpark block drafter's dense linears over the ranks of a pair or group
// (backend-neutral plan, host only).
//
// A replicated drafter reads every dense weight on every rank for every drafted block. Here rank r of `world` owns the
// output rows [r * n, (r + 1) * n) of a split linear (n = outputs / world), computes only those outputs for all block
// rows, and a gather of the [rows][n] parts rebuilds the full [rows][outputs] activation on every rank (each part
// placed at its owner's column offset by a strided copy). The drafter declares the gather width it implements (its
// `gather_world`, e.g. one pair exchange of two halves); the plan admits the split only on a group of that size. Every output element is still one rank's complete dot product
// of its own weight row with the same input, in the kernel's own order, so the gathered activation is the replicated
// activation bit for bit: the drafts do not change, only where the weight bytes are read (and stored).
//
// Split sets (the drafter's linear kinds, in the DSpark order q, k, v, o, gate, up, down):
//   none  replicated (incumbent);
//   mlp   gate + up + down: gate/up halves feed the elementwise SwiGLU locally, one exchange of the activation half,
//         then one of the down half: 2 exchanges per layer;
//   all   mlp plus q and o: one exchange for q (attention stays replicated over the gathered q) and one for o:
//         4 exchanges per layer.
// k and v are never split: they are small, and the context append (k / v of every committed row) stays rank-local.
// Requirements: ranks that run every block pass in lockstep (no rank-local draft), the drafter's built-in linears
// (an external linear hook carries its own full matrices), output counts divisible by the group size.
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>

namespace strix::spec::dspark {
namespace output_split {

enum class Set : std::uint8_t { none, mlp, all };
enum Kind : std::uint32_t { q = 0, k, v, o, gate, up, down, kinds };

[[nodiscard]] constexpr const char* name(Set s) noexcept { return s == Set::all ? "all" : s == Set::mlp ? "mlp" : "none"; }

// unset / "" / "0" / "none" -> none; "1" / "all" -> all; "mlp" -> mlp. Anything else is refused (never silently off).
[[nodiscard]] inline Set parse(const char* raw, std::string_view lever_name) {
    if (raw == nullptr || raw[0] == '\0') return Set::none;
    const std::string_view v(raw);
    if (v == "0" || v == "none") return Set::none;
    if (v == "1" || v == "all") return Set::all;
    if (v == "mlp") return Set::mlp;
    throw std::invalid_argument(std::string(lever_name) + " must be 0, 1, all, mlp or none");
}

[[nodiscard]] constexpr bool splits(Set s, std::uint32_t kind) noexcept {
    if (s == Set::none) return false;
    if (kind == gate || kind == up || kind == down) return true;
    return s == Set::all && (kind == q || kind == o);
}

[[nodiscard]] constexpr std::uint32_t exchanges_per_layer(Set s) noexcept {
    return s == Set::all ? 4U : s == Set::mlp ? 2U : 0U;
}

struct Range {
    std::uint32_t first = 0, count = 0;
};
// The output rows rank `rank` of `world` owns (world 0 or 1: everything). outputs must be divisible by world.
[[nodiscard]] constexpr Range owned(std::uint32_t outputs, std::uint32_t rank, std::uint32_t world) noexcept {
    if (world <= 1U) return {0U, outputs};
    const std::uint32_t n = outputs / world;
    return {rank * n, n};
}

struct Resolution {
    Set set = Set::none;
    const char* reason = "off";
};
// The set one drafter instance takes. world: the ranks of the group; gather_world: the gather width the drafter
// implements; lockstep: every block pass runs on every rank with the same inputs (no slot-owner / rank-local draft);
// builtin: the drafter's own linears (no external linear hook); baseline: the master restores the incumbent.
[[nodiscard]] constexpr Resolution resolve(Set requested, std::uint32_t world, std::uint32_t gather_world, bool lockstep, bool builtin,
                                           bool baseline) noexcept {
    if (requested == Set::none) return {Set::none, "off"};
    if (baseline) return {Set::none, "baseline"};
    if (world <= 1U || world != gather_world) return {Set::none, "world"};
    if (!builtin) return {Set::none, "linear-hook"};
    if (!lockstep) return {Set::none, "rank-local-drafts"};
    return {requested, "split"};
}

// The pair's startup agreement word: both ranks must place the drafter alike, or one rank would wait in an exchange
// the other never issues. 0 = replicated.
[[nodiscard]] constexpr std::uint32_t agreement_word(Set s) noexcept {
    return s == Set::none ? 0U : 0x7032'0000U | static_cast<std::uint32_t>(s);
}

// Shape of one dense layer (outputs x inputs per kind) and its storage bytes per weight (e.g. MXFP8: 33 / 32).
struct LayerShape {
    std::uint64_t hidden = 0, q_width = 0, kv_width = 0, inter = 0;
};
[[nodiscard]] constexpr std::uint64_t kind_weights(const LayerShape& s, std::uint32_t kind) noexcept {
    switch (kind) {
    case q: return s.q_width * s.hidden;
    case k:
    case v: return s.kv_width * s.hidden;
    case o: return s.hidden * s.q_width;
    case gate:
    case up: return s.inter * s.hidden;
    case down: return s.hidden * s.inter;
    default: return 0U;
    }
}
// Weights one rank of a group of `world` reads (and stores) per layer and block pass under `s`.
[[nodiscard]] constexpr std::uint64_t rank_layer_weights(const LayerShape& sh, Set s, std::uint64_t world) noexcept {
    std::uint64_t n = 0;
    for (std::uint32_t kd = 0; kd < kinds; ++kd)
        n += splits(s, kd) && world > 1U ? kind_weights(sh, kd) / world : kind_weights(sh, kd);
    return n;
}
// Bytes one rank sends per layer and block pass in a group of `world` (each gather sends this rank's [rows][n] f32 part).
[[nodiscard]] constexpr std::uint64_t rank_layer_exchange_bytes(const LayerShape& sh, Set s, std::uint64_t rows,
                                                                std::uint64_t world) noexcept {
    if (world <= 1U) return 0U;
    std::uint64_t b = 0;
    if (splits(s, q)) b += rows * (sh.q_width / world) * 4U;
    if (splits(s, o)) b += rows * (sh.hidden / world) * 4U;
    if (splits(s, gate)) b += rows * (sh.inter / world) * 4U;  // the SwiGLU activation part
    if (splits(s, down)) b += rows * (sh.hidden / world) * 4U;
    return b;
}

}  // namespace output_split
}  // namespace strix::spec::dspark
