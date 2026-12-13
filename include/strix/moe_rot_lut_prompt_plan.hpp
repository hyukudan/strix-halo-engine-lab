#pragma once
// Routed-expert prompt rows on a bound rot-lut pack (rot-lut4-g32-v1 / rot-lut6-g32-v1): the plan of the binding that
// runs a full-T prompt step from the pack on the grouped FP16 WMMA tile of the K-quant prompt envelope
// (src/moe_core/hip_moe_rot_lut_f16_prefill.inc). Host side, any backend; the HIP kernels walk exactly this plan.
//
// Evaluation (the FP16 identity of strix/weight/formats/rot_lut_g32.hpp). The pack rows hold W R^T, so each consumer
// rotates its input once per 256-block (core/iu4r.hpp) and every weight operand is
//   fp16(float(level(code)) * tier_value(t))                         (one FP32 product, RNE to FP16)
// formed in registers (strix/weight/formats/rot_lut_fp16_register.hpp: the bits of the format's (tier, code) table)
// and staged into the tile's LDS weight plane. acc = wmma(a, b, acc) over the K16 planes in ascending K from +0, then
// the exact power-of-two unscale and one FP32 product by the row scale.
//
// Staging. A grouped tile advances K by 64 per step: step s covers K32 groups 2 (s % 4) and 2 (s % 4) + 1 of tile
// s / 4 of every weight row. A thread owns one weight column and, of each step, `groups_per_thread` consecutive groups
// (two on the 64-row tile, one on the 128-row tile where two threads share a column). Per group it reads the 16 bytes
// of code nibbles, (lut6) the 8 bytes of the high plane and the tile's tier word, all 4-byte aligned.
//
// Activation scale. The envelope scales a row by 2^s with peak * 2^s in [2^13, 2^14). The rotation is orthonormal
// over 256 values, so a rotated value is at most 16 x the peak: three more bits of headroom (kRotationHeadroom) keep
// every rotated, scaled value below 2^15, inside FP16. The scale stays a power of two and is undone exactly.
//
// Identity. The pack evaluation of prompt rows differs in bits from the stored-weight prompt step, so it is its own
// switch (kSwitch, default off) and its own identity (kIdentity): the engine folds it into the execution identity and
// the profile fingerprint that keys prefix and session caches, so states of the two forms never mix.
//
// Stored experts. Running prompt rows from the pack is necessary but not sufficient to drop the stored copies of the
// routed banks: stored_release_refusal lists every remaining reader. Nothing is released while it names one.
// Home: shared (backend-neutral MoE planning).
#include "strix/moe_prompt_pass_plan.hpp"
#include "strix/weight/formats/rot_lut_fp16_register.hpp"

#include <cstdint>
#include <string>
#include <string_view>

namespace strix::moe_rot_lut_prompt {

inline constexpr std::string_view kSwitch = "STRIX_ROT_LUT_PREFILL";
inline constexpr std::string_view kIdentity = "moe-rotlut-f16-prompt-v1";
inline constexpr int kRotationHeadroom = 3;          // 16 x peak * 2^(s - 3) < 2^15
inline constexpr unsigned kStep = 64U;               // K of one tile step
inline constexpr unsigned kStepsPerTile = weight::rot_lut::kTile / kStep;
inline constexpr unsigned kGroupsPerStep = kStep / weight::rot_lut::kGroup;
inline constexpr unsigned kMaxHidden = 2560U, kMaxIntermediate = 640U, kMaxTopK = 10U, kMaxExperts = 512U;

struct Geometry {
    unsigned hidden = 0, intermediate = 0, experts = 0, top_k = 0;
};

// Why a layer's prompt rows keep the stored experts (null: the pack evaluation takes them). Bits are the widths of
// the gate, up and down banks.
[[nodiscard]] constexpr const char* refusal(const Geometry& g, unsigned gate_bits, unsigned up_bits, unsigned down_bits) noexcept {
    const auto width = [](unsigned bits) { return bits == 4U || bits == 6U; };
    if (!width(gate_bits) || !width(up_bits) || !width(down_bits)) return "a bank is not rot-lut4 or rot-lut6";
    if (gate_bits != up_bits) return "gate and up banks of two widths";
    if (g.hidden == 0U || g.hidden % weight::rot_lut::kTile != 0U || g.hidden > kMaxHidden) return "hidden width outside the tile contract";
    if (g.intermediate == 0U || g.intermediate % weight::rot_lut::kTile != 0U || g.intermediate > kMaxIntermediate)
        return "intermediate width outside the tile contract";
    if (g.top_k == 0U || g.top_k > kMaxTopK || g.top_k > g.experts || g.experts > kMaxExperts) return "routes outside the tile contract";
    return nullptr;
}
// Row counts the envelope takes (its rows contract).
[[nodiscard]] constexpr bool rows_admitted(unsigned rows) noexcept { return rows >= 16U && rows % 8U == 0U; }

// Dispatch scope of the calling thread at a prompt step. A prompt walk runs its rows inside one reference scope
// (q6p::iu4::SuspendScope: every lossy site reads the stored weights), and the pack lookups of every other site answer
// nothing there. The pack prompt binding is the explicit exception for the routed step: the walk that opened the
// reference scope also declares it (hip_rot_lut::PromptWalkScope records the suspension depth of its rows), and the
// binding's own lookup is open at exactly that depth. A scope nested deeper (a golden replay) and a calibration tap
// keep it closed, as does a suspension no walk declared.
struct Scope {
    int suspend_depth = 0;  // q6p::iu4::suspend_depth of the thread
    int walk_depth = -1;    // suspension depth a prompt walk declared for its rows (-1: none)
    bool tap = false;       // a calibration tap is open
};
[[nodiscard]] constexpr bool lookup_open(const Scope& s) noexcept {
    return !s.tap && (s.suspend_depth == 0 || s.suspend_depth == s.walk_depth);
}

// One full-T prompt step of a layer as the binding sees it. `registered`: the layer's gate bank is in the pack
// (whatever the scope); the *_bits are the widths the binding's lookup answered (0: no answer).
struct Step {
    Geometry geometry{};
    unsigned rows = 0;
    bool registered = false;
    unsigned gate_bits = 0, up_bits = 0, down_bits = 0;
    bool tables = false;       // every answered bank holds its per-expert level tables
    bool route_prune = false;  // the route plan drops assignments (the envelope's own refusal)
    // The step is an A8 envelope union step (the default prompt organization of an A8 expert configuration, e.g. a
    // Q4_K file): its rows are the BF16 rows, routes and route weights of the envelope, which is all the pack pass
    // reads, so the binding takes it like an exact union step. Recorded for the receipt only.
    bool a8_union = false;
};
// The decision of a step: the pack takes it, or the incumbent selection keeps it. `decline` names why for the
// strix-decline/v1 row; null with `pack` false is the one silent case (the binding is off, or the layer is not in
// the pack). A bound layer the binding does not take always names its reason: a bypass is never silent.
struct Decision {
    bool pack = false;
    const char* decline = nullptr;
};
[[nodiscard]] constexpr Decision step_decision(bool binding_on, const Scope& scope, const Step& s) noexcept {
    if (!binding_on || !s.registered) return {};
    if (!lookup_open(scope))
        return {false, scope.tap ? "a calibration tap reads the stored experts" :
                                   "rows under a reference scope the prompt walk did not declare read the stored experts"};
    if (s.gate_bits == 0U || s.up_bits == 0U || s.down_bits == 0U) return {false, "the gate, up and down banks are not all bound"};
    if (!s.tables) return {false, "a bank holds no per-expert level tables"};
    if (const char* why = refusal(s.geometry, s.gate_bits, s.up_bits, s.down_bits)) return {false, why};
    if (!rows_admitted(s.rows)) return {false, "a step outside the envelope's row contract"};
    if (s.route_prune) return {false, "route prune"};
    return {true, nullptr};
}
// The scope facts a closed-lookup decline carries in its strix-decline/v1 row (empty for every other decline), so a
// device receipt names which reference scope held the rows: the suspension depth of the thread, the depth a prompt
// walk declared (-1: none) and the calibration tap.
[[nodiscard]] inline std::string scope_suffix(const Scope& s) {
    if (lookup_open(s)) return {};
    return " (suspend_depth=" + std::to_string(s.suspend_depth) + " walk_depth=" + std::to_string(s.walk_depth) +
           " tap=" + (s.tap ? "1" : "0") + ")";
}

// The envelope scratch is reserved once at setup for the slot layout of the run. The pack pass writes FP32 slot
// activations (8 bytes per slot value pair), so a run with the binding on reserves that layout even when the K-quant
// selection asked for the compact BF16 activation image (2 bytes): a compact reservation is smaller than the pack
// pass needs and every pack step would decline as "not reserved at setup". Stored layers of the same run still use
// the compact image inside the larger reservation.
[[nodiscard]] constexpr bool reserve_compact_activation(bool binding_on, bool compact_requested) noexcept {
    return compact_requested && !binding_on;
}

// The grouped tile of a pass: 128 rows once it averages 96 assignments per expert, else 64 (the envelope's rule).
// Tune bits of the tile types: 16 = the FP16 A image, 2 = the 128-row batch-major tile.
[[nodiscard]] constexpr unsigned tile_rows(unsigned rows, unsigned top_k, unsigned experts) noexcept {
    return moe_prompt_pass::tile_rows(rows, top_k, experts);
}
[[nodiscard]] constexpr unsigned tile_tune(unsigned rows, unsigned top_k, unsigned experts) noexcept {
    return tile_rows(rows, top_k, experts) == 128U ? 18U : 16U;
}
[[nodiscard]] constexpr unsigned groups_per_thread(unsigned tune) noexcept { return (tune & 2U) != 0U ? 1U : 2U; }

// Step s of a weight row: its tile and the K32 group that part `part` (0 .. threads per column - 1) reads q-th.
[[nodiscard]] constexpr unsigned step_tile(unsigned step) noexcept { return step / kStepsPerTile; }
[[nodiscard]] constexpr unsigned step_group(unsigned step, unsigned part, unsigned q) noexcept {
    return kGroupsPerStep * (step % kStepsPerTile) + part + q;
}
// Byte offsets inside a tile of group g's storage.
[[nodiscard]] constexpr std::uint32_t low_offset(unsigned group) noexcept { return 16U * group; }
template <unsigned Bits>
[[nodiscard]] constexpr std::uint32_t high_offset(unsigned group) noexcept {
    return weight::rot_lut::Storage<Bits>::low_bytes + 8U * group;
}
[[nodiscard]] constexpr unsigned tier_of(std::uint32_t tier_word, unsigned group) noexcept { return (tier_word >> (4U * group)) & 15U; }

// Exponent of the scale a rotated row is staged with, from the envelope's row exponent (peak * 2^s in [2^13, 2^14)).
[[nodiscard]] constexpr int staged_exponent(int row_exponent) noexcept { return row_exponent - kRotationHeadroom; }

// Launch grids of one pass of `rows` rows (x, y) and their thread counts.
struct Grid {
    unsigned x = 0, y = 0, threads = 0;
    [[nodiscard]] constexpr bool operator==(const Grid&) const noexcept = default;
};
struct Pass {
    unsigned tune = 0, cap = 0, batches = 0;
    Grid rotate_hidden;  // (H / 256, rows), one wave: the rotated FP16 image of every prompt row
    Grid gate_up;        // (I / (columns / 2), batches)
    Grid rotate_slots;   // (K * I / 256, rows), one wave: the rotated FP16 image of every slot's activation
    Grid down;           // (H / columns, batches)
};
[[nodiscard]] constexpr Pass pass(const Geometry& g, unsigned rows) noexcept {
    Pass p;
    p.tune = tile_tune(rows, g.top_k, g.experts);
    p.cap = tile_rows(rows, g.top_k, g.experts);
    const unsigned assignments = rows * g.top_k, bound = g.experts + (assignments + p.cap - 1U) / p.cap;
    p.batches = assignments < bound ? assignments : bound;
    const unsigned columns = 256U, threads = 32U * (p.cap * columns / 2048U);
    p.rotate_hidden = {g.hidden / weight::rot_lut::kTile, rows, 32U};
    p.gate_up = {g.intermediate / (columns / 2U), p.batches, threads};
    p.rotate_slots = {g.top_k * (g.intermediate / weight::rot_lut::kTile), rows, 32U};
    p.down = {g.hidden / columns, p.batches, threads};
    return p;
}

// Host statement of the weight staging: the 64 FP16 operands (ascending K) one weight column holds in the tile's LDS
// plane at step `step`, from the row's stored tiles. The device forms the same words per thread
// (moe_core/grouped_rot_lut_f16.hpp); `load` reads one little-endian 32-bit word.
template <unsigned Bits, class Load32>
inline void stage_step(const std::uint8_t* row, unsigned step, const weight::rot_lut::DeviceTable<Bits>& table, Load32 load,
                       std::uint16_t (&out)[kStep]) noexcept {
    using S = weight::rot_lut::Storage<Bits>;
    const std::uint8_t* tile = row + static_cast<std::size_t>(step_tile(step)) * S::tile_bytes;
    const std::uint32_t tiers = load(tile + S::tier_offset);
    for (unsigned q = 0; q < kGroupsPerStep; ++q) {
        const unsigned g = step_group(step, 0U, q);
        std::uint32_t low[4], high[2] = {0U, 0U};
        for (unsigned i = 0; i < 4U; ++i) low[i] = load(tile + low_offset(g) + 4U * i);
        if constexpr (Bits == 6U)
            for (unsigned i = 0; i < 2U; ++i) high[i] = load(tile + high_offset<Bits>(g) + 4U * i);
        for (unsigned i = 0; i < 4U; ++i) {
            const auto word = weight::rot_lut::fp16_group_word(low, high, i, tier_of(tiers, g), table);
            for (unsigned k = 0; k < 8U; ++k)
                out[32U * q + 8U * i + k] = static_cast<std::uint16_t>(word.w[k / 2U] >> (16U * (k % 2U)));
        }
    }
}

// What still reads the stored routed banks of a layer whose three banks are bound. The stored copies may be released
// only when every field is false.
struct StoredReaders {
    bool prompt_binding_off = true;      // kSwitch is off: every full-T prompt step reads the stored experts
    bool prompt_rows_outside = true;     // a prompt step outside rows_admitted (short tails) keeps the exact chain
    bool pack_dispatch_suspended = true; // golden replay / calibration tap rows read the reference weights
    bool layer_declines = true;          // a decode or prompt site of the layer recorded a decline to stored weights
};
[[nodiscard]] constexpr const char* stored_release_refusal(const StoredReaders& r) noexcept {
    return r.prompt_binding_off ? "prompt rows run the stored experts (the pack prompt binding is off)" :
           r.prompt_rows_outside ? "prompt steps outside the envelope's row contract run the stored experts" :
           r.pack_dispatch_suspended ? "reference replays and calibration taps read the stored experts" :
           r.layer_declines ? "a site of the layer declined to the stored experts" : nullptr;
}

static_assert(tile_tune(2048U, 8U, 256U) == 16U && tile_tune(4096U, 8U, 256U) == 18U);
static_assert(step_tile(3U) == 0U && step_tile(4U) == 1U && step_group(5U, 0U, 1U) == 3U && step_group(7U, 1U, 0U) == 7U);
static_assert(refusal({2048U, 512U, 256U, 8U}, 4U, 4U, 6U) == nullptr && refusal({2048U, 768U, 256U, 8U}, 4U, 4U, 4U) != nullptr &&
              refusal({2048U, 512U, 256U, 8U}, 4U, 6U, 4U) != nullptr && refusal({2048U, 384U, 256U, 8U}, 4U, 4U, 4U) != nullptr);

}  // namespace strix::moe_rot_lut_prompt
