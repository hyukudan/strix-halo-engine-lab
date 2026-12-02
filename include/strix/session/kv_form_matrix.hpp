#pragma once
// The KV form registry of every engine and backend: one table, data only (strix/session/kv_precision.hpp is the --kv
// toggle; strix/attn/kv_row_forms.hpp the one row codec every form uses; strix/attn/cache_shadow.hpp the group codecs).
//
// For each engine x backend the table states, per low-precision form (int8, int4, k8v4, nvfp4, nvfp4-rne):
//   State::device          a device writer and reader exist; `surfaces` lists where the form is used;
//   State::contract        the engine's cache geometry is bound to the shared row codec (host reference, host tests),
//                          the device writer / reader of this engine is not built yet: --kv refuses it with `pending`;
//   State::not_applicable  the form does not make sense on this cache (reason in the note);
//   State::no_engine       the engine has no build on this backend.
// Surfaces: write (prefill + decode writer), decode (decode attention reads the form), prefill (prefill attention reads
// the form; a BF16-master shadow keeps prefill on BF16 by design), paged (the paged pool holds the form), handoff (pair
// transfer / session hand-off carries the form).
//
// Tier defaults come from gate v2 receipts only (AGENTS.md FAST quality gate): EXACT is BF16 (native) KV bit-exact and
// refuses every lossy form; a form with no receipt on an engine is explicit-only there. caps() derives the --kv
// capability mask from the table; tests/kv_form_matrix_tests.cpp keeps it equal to each engine's own kKvCaps.
#include "strix/attn/kv_row_forms.hpp"
#include "strix/attn/kv_grouped_rows.hpp"
#include "strix/session/kv_precision.hpp"

#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>

namespace strix::session::kv_forms {
namespace kvp = ::strix::session::kv_precision;
namespace rf = ::strix::attn::kv_row_forms;

enum class Engine : std::uint8_t { qwen_flash, qwen27, inkling, minimax, glm, ds41, ernie, hy4, nemotron, gemma };
enum class Backend : std::uint8_t { hip, cuda };
enum class State : std::uint8_t { device, contract, not_applicable, no_engine };
enum class Gate : std::uint8_t { none, fail, turbo, fast_turbo };  // gate v2 verdict of the form on this engine/backend

inline constexpr unsigned write = 1U, decode = 2U, prefill = 4U, paged = 8U, handoff = 16U;
inline constexpr std::array<kvp::Precision, 5> kForms{kvp::Precision::int8, kvp::Precision::int4, kvp::Precision::k8v4,
                                                      kvp::Precision::nvfp4, kvp::Precision::nvfp4_rne};

[[nodiscard]] constexpr std::string_view engine_name(Engine e) noexcept {
    constexpr std::array<std::string_view, 10> n{"qwen-flash", "qwen-27b", "inkling", "minimax", "glm",
                                                 "ds41", "ernie", "hy4", "nemotron", "gemma"};
    return n[static_cast<std::size_t>(e)];
}
[[nodiscard]] constexpr std::string_view backend_name(Backend b) noexcept { return b == Backend::hip ? "hip" : "cuda"; }
[[nodiscard]] constexpr std::string_view state_name(State s) noexcept {
    return s == State::device ? "device" : s == State::contract ? "contract" : s == State::not_applicable ? "n/a" : "no-engine";
}
[[nodiscard]] constexpr std::string_view gate_name(Gate g) noexcept {
    return g == Gate::none ? "none" : g == Gate::fail ? "fail" : g == Gate::turbo ? "turbo" : "fast+turbo";
}
// The shared row form a --kv precision writes.
[[nodiscard]] constexpr rf::Form row_form(kvp::Precision p) noexcept {
    switch (p) {
        case kvp::Precision::int8: return rf::Form::kv8;
        case kvp::Precision::int4: return rf::Form::i4;
        case kvp::Precision::k8v4: return rf::Form::k8v4;
        case kvp::Precision::nvfp4: return rf::Form::fp4;
        case kvp::Precision::nvfp4_rne: return rf::Form::fp4_rne;
        default: return rf::Form::none;
    }
}
[[nodiscard]] constexpr std::size_t form_index(kvp::Precision p) noexcept {
    for (std::size_t i = 0; i < kForms.size(); ++i)
        if (kForms[i] == p) return i;
    return kForms.size();
}

struct Cell {
    State state = State::contract;
    unsigned surfaces = 0U;
    Gate gate = Gate::none;
    std::string_view note{};
};

struct Row {
    Engine engine;
    Backend backend;
    std::string_view caps_engine;      // the engine's kKvCaps name (receipts / refusals)
    kvp::Precision native;
    std::string_view native_form;      // empty: default_form(native)
    unsigned extra = 0U;               // supported precisions outside kForms (fp8, fp16) with a device path
    rf::Geometry geometry{};           // the stored attention row the forms apply to (one layer, one position)
    bool pair = false;                 // the engine runs as a two-node pair on this backend
    std::array<Cell, 5> cells{};       // kForms order
    kvp::Precision fast_default = kvp::Precision::bf16;   // tier defaults as the engine resolves them today
    kvp::Precision turbo_default = kvp::Precision::bf16;
    std::string_view int8_form{};      // the engine's int8 form identity when not kv-int8-tok-v1
    std::string_view fp8_form{};
    unsigned paged_only = 0U;          // format needs the paged storage binding
    unsigned fast_turbo_only = 0U;     // explicit forms also refused by the quality tier
    rf::Geometry compressed_geometry{}; // additional compressed attention row where the engine also has MLA
    bool capacity_only = false;        // tier candidates require a resident slot-capacity gain
    [[nodiscard]] constexpr const Cell& cell(kvp::Precision p) const { return cells[form_index(p)]; }
};

namespace detail {
inline constexpr std::string_view kPending = "device writer + reader pending (row codec bound: kv_row_forms.hpp)";
inline constexpr Cell C{State::contract, 0U, Gate::none, kPending};
inline constexpr Cell D(unsigned s, Gate g = Gate::none, std::string_view note = {}) { return {State::device, s, g, note}; }
inline constexpr Cell NA(std::string_view why) { return {State::not_applicable, 0U, Gate::none, why}; }
inline constexpr Cell NE{State::no_engine, 0U, Gate::none, "no engine build on this backend"};
inline constexpr std::array<Cell, 5> all_contract{C, C, C, C, C};
inline constexpr std::array<Cell, 5> none_built{NE, NE, NE, NE, NE};
// K8V4 on a K = V latent: one plane, read as a key -> the int8 form (kv_row_forms resolved_form).
inline constexpr Cell latent_k8v4{State::contract, 0U, Gate::none,
                                  "K = V latent: k8v4 resolves to the int8 latent (no separate value plane)"};
inline constexpr std::array<Cell, 5> latent_contract{C, C, latent_k8v4, C, C};
inline constexpr std::string_view kDs41Why =
    "model-defined KV: FP8 sliding ring (128 rows: no byte saving worth a requantisation) + FP4 compressed cache (already 4-bit)";
inline constexpr std::array<Cell, 5> ds41_cells{NA(kDs41Why), NA(kDs41Why), NA(kDs41Why), NA(kDs41Why), NA(kDs41Why)};
inline constexpr unsigned kShadowRead = write | decode;  // BF16 master + shadow: prefill reads BF16 by design
inline constexpr rf::Geometry heads(std::uint32_t kv_heads, std::uint32_t head_dim) {
    return {rf::Store::heads, kv_heads * head_dim, head_dim, 0U};
}
inline constexpr rf::Geometry latent(std::uint32_t lora, std::uint32_t rope) { return {rf::Store::latent, lora + rope, lora, rope}; }
}  // namespace detail

// clang-format off
inline constexpr std::array<Row, 20> kRows{{
    // Qwen Flash-Next (MoE, QSA sparse attention + GDN). HIP int8 = kv-int8-tok-v1 storage (no BF16 master): every read.
    {Engine::qwen_flash, Backend::hip, "qwen-hip", kvp::Precision::bf16, {}, 0U, detail::heads(2, 256), true,
     {detail::D(write | decode | prefill, Gate::none, "kv-int8-tok-v1 storage form (not the i8g16 shadow); turbo/fast default not gated"),
      detail::C, detail::C, detail::C, detail::C}},
    // FP16 target K/V (qwen-cuda-kv-fp16-rne-v1, bas3a: CUDA QSA windows and replay) is a device path outside kForms.
    {Engine::qwen_flash, Backend::cuda, "qwen-cuda", kvp::Precision::bf16, {}, kvp::bit(kvp::Precision::fp16), detail::heads(2, 256), false,
     detail::all_contract},
    // Qwen 27B dense: BF16 master + split-K shadow (kv4 / int4fast / nvfp4why receipts).
    {Engine::qwen27, Backend::hip, "qwen35-hip", kvp::Precision::bf16, {}, 0U, detail::heads(4, 256), true,
     {detail::D(detail::kShadowRead, Gate::fast_turbo, "kv-shadow-i8g16-v1, BF16 sink/recent 256/256; FAST default"),
      detail::D(detail::kShadowRead, Gate::turbo, "TURBO default (FAST fails 2 windows, KL 0.03)"),
      detail::D(detail::kShadowRead, Gate::fast_turbo, "K int8 / V int4: gate v2 PASS FAST+TURBO; explicit until a timing receipt beats int8 (FAST) / int4 (TURBO)"),
      detail::D(detail::kShadowRead, Gate::fail, "pow2 scale: fails TURBO (es8-b KL 0.062); opt-in"),
      detail::D(detail::kShadowRead, Gate::fail, "E4M3-RNE scale: fails the gate; opt-in")},
     kvp::Precision::int8, kvp::Precision::int4, "kv-shadow-i8g16-v1"},
    {Engine::qwen27, Backend::cuda, "qwen35-cuda-dense", kvp::Precision::bf16, {}, kvp::bit(kvp::Precision::fp8), detail::heads(4, 256), false,
     {detail::C,
      detail::D(detail::kShadowRead, Gate::none, "kv-shadow-i4g16-v1 shadow, explicit (no CUDA gate)"),
      detail::C,
      detail::D(detail::kShadowRead, Gate::none, "nvfp4_g16_row shadow, explicit (no CUDA gate)"),
      detail::D(detail::kShadowRead, Gate::none, "E4M3-RNE shadow, explicit")}},
    // Inkling2 mini: paged writer and prepared attention reader. HIP gate v2 (route=kv vs paged BF16, gfx1151, 36
    // held-out windows, 2,268 rows): int8 FAST+TURBO PASS (replay KL 0.0002), int4 / nvfp4 TURBO PASS only (FAST fails
    // 11 / 12 windows, flip ratio 2.83 / 2.97), fp8 FAST+TURBO PASS but slower than int8 (no packed decode body).
    // At 131,072 context BF16 admitted 20 slots, INT8 39, INT4 / NVFP4 64. Use the gated tier candidates
    // under resident memory pressure. At 4K the served INT8 timing trailed BF16, which also met the slot target.
    {Engine::inkling, Backend::hip, "inkling2-hip", kvp::Precision::bf16, {}, kvp::bit(kvp::Precision::fp8),
     detail::heads(8, 128), false,
     {detail::D(write | decode | prefill | paged, Gate::fast_turbo, "INT8 token heads; FAST capacity candidate"),
      detail::D(write | decode | prefill | paged, Gate::turbo, "INT4 groups of 16; TURBO capacity candidate"), detail::C,
      detail::D(write | decode | prefill | paged, Gate::turbo, "NVFP4 with power-of-two scales; TURBO explicit"), detail::C},
     kvp::Precision::int8, kvp::Precision::int4, {},
     attn::kv_grouped_rows::Fp8::identity, kvp::bit(kvp::Precision::fp8) | kvp::bit(kvp::Precision::int8) |
     kvp::bit(kvp::Precision::int4) | kvp::bit(kvp::Precision::nvfp4), kvp::bit(kvp::Precision::int8), {}, true},
    {Engine::inkling, Backend::cuda, "inkling2-cuda", kvp::Precision::bf16, {}, kvp::bit(kvp::Precision::fp8),
     detail::heads(8, 128), false,
     {detail::D(write | decode | prefill | paged, Gate::none, "INT8 token heads"),
      detail::D(write | decode | prefill | paged, Gate::none, "INT4 groups of 16"), detail::C,
      detail::D(write | decode | prefill | paged, Gate::none, "NVFP4 with power-of-two scales"), detail::C},
     kvp::Precision::bf16, kvp::Precision::bf16, {}, attn::kv_grouped_rows::Fp8::identity,
     kvp::bit(kvp::Precision::int8) | kvp::bit(kvp::Precision::int4) | kvp::bit(kvp::Precision::nvfp4)},
    // MiniMax M3.1: MSA BF16 K/V (4 x 128) + BF16 index keys (index keys keep their form: top-k selection input).
    {Engine::minimax, Backend::hip, "minimax-pair", kvp::Precision::bf16, {}, 0U, detail::heads(4, 128), true, detail::all_contract},
    {Engine::minimax, Backend::cuda, "minimax-pair", kvp::Precision::bf16, {}, 0U, detail::heads(4, 128), false, detail::all_contract},
    // GLM 5.3: MLA latent BF16 (kv_lora 512 + rope 64) + DSA index rows (keep their form).
    {Engine::glm, Backend::hip, "glm-pair", kvp::Precision::bf16, "bf16 (MLA latent)", 0U, detail::latent(512, 64), true, detail::latent_contract},
    {Engine::glm, Backend::cuda, "glm-pair", kvp::Precision::bf16, "bf16 (MLA latent)", 0U, detail::latent(512, 64), false, detail::latent_contract},
    // DeepSeek 4.1: the model defines its KV numerics.
    {Engine::ds41, Backend::hip, "deepseek41-pair", kvp::Precision::fp8, "ds41-fp8-ring+fp4-compressed (model-defined)", 0U,
     detail::latent(448, 64), true, detail::ds41_cells, kvp::Precision::fp8, kvp::Precision::fp8},
    {Engine::ds41, Backend::cuda, "deepseek41-rtx", kvp::Precision::fp8, "ds41-fp8-ring+fp4-compressed (model-defined)", 0U,
     detail::latent(448, 64), false, detail::ds41_cells, kvp::Precision::fp8, kvp::Precision::fp8},
    // ERNIE 5.5 has separate MLA (512 + 64) and HCA (448 + 64) cache layouts.
    {.engine = Engine::ernie, .backend = Backend::hip, .caps_engine = "ernie-hip",
     .native = kvp::Precision::bf16, .native_form = {}, .geometry = detail::latent(512, 64), .pair = true,
     .cells = detail::latent_contract, .compressed_geometry = detail::latent(448, 64)},
    {.engine = Engine::ernie, .backend = Backend::cuda, .caps_engine = "ernie-cuda",
     .native = kvp::Precision::bf16, .native_form = {}, .geometry = detail::latent(512, 64),
     .cells = detail::none_built, .compressed_geometry = detail::latent(448, 64)},
    // Hy4 flash: MLA latent BF16 ("bf16 latent", kv_lora 512 + rope 64).
    {Engine::hy4, Backend::hip, "hy4-hip", kvp::Precision::bf16, "bf16 latent", 0U, detail::latent(512, 64), true, detail::latent_contract},
    {Engine::hy4, Backend::cuda, "hy4-cuda", kvp::Precision::bf16, "bf16 latent", 0U, detail::latent(512, 64), false, detail::none_built},
    // gemma4 engine (Nemotron 3.5 Bolt E4B; Gemma = the same engine family): FP32 KV, FP16 and Int8G16 decode mirrors of
    // the global layers (decode_attention lever: g4-dattn-f1 / Int8G16).
    {Engine::nemotron, Backend::hip, "gemma4", kvp::Precision::fp32, {}, kvp::bit(kvp::Precision::fp16), detail::heads(2, 512), true,
      {detail::D(write | decode, Gate::turbo, "Int8G16 global decode mirror; TURBO defaults follow the timed decode_attention bands"),
      detail::C, detail::C, detail::C, detail::C}, kvp::Precision::fp32, kvp::Precision::fp32, "kv-shadow-i8g16-v1"},
    {Engine::nemotron, Backend::cuda, "gemma4-cuda", kvp::Precision::fp32, {}, 0U, detail::heads(2, 512), false, detail::none_built,
     kvp::Precision::fp32, kvp::Precision::fp32},
    {Engine::gemma, Backend::hip, "gemma4", kvp::Precision::fp32, {}, kvp::bit(kvp::Precision::fp16), detail::heads(2, 512), true,
      {detail::D(write | decode, Gate::turbo, "same timed TURBO bands as nemotron (gemma4)"),
      detail::C, detail::C, detail::C, detail::C}, kvp::Precision::fp32, kvp::Precision::fp32, "kv-shadow-i8g16-v1"},
    {Engine::gemma, Backend::cuda, "gemma4-cuda", kvp::Precision::fp32, {}, 0U, detail::heads(2, 512), false, detail::none_built,
     kvp::Precision::fp32, kvp::Precision::fp32},
}};
// clang-format on

[[nodiscard]] constexpr const Row& row(Engine e, Backend b) {
    for (const Row& r : kRows)
        if (r.engine == e && r.backend == b) return r;
    return kRows[0];  // unreachable for listed pairs (tests check every pair is listed)
}

// --kv capability of an engine/backend derived from the table: native + extra + every form with a device write+decode.
[[nodiscard]] constexpr unsigned device_mask(const Row& r) {
    unsigned mask = r.extra;
    for (std::size_t i = 0; i < kForms.size(); ++i)
        if (r.cells[i].state == State::device && (r.cells[i].surfaces & (write | decode)) == (write | decode))
            mask |= kvp::bit(kForms[i]);
    return mask;
}
[[nodiscard]] constexpr kvp::Caps caps(const Row& r, std::string_view unavailable = {}) {
    return kvp::Caps{r.caps_engine, r.native, device_mask(r), r.native_form, r.fp8_form, unavailable, r.int8_form};
}

// Why a --kv form is refused on this engine (empty when the form has a device path).
[[nodiscard]] inline std::string refusal_note(const Row& r, kvp::Precision p) {
    const std::size_t i = form_index(p);
    if (i == kForms.size() || r.cells[i].state == State::device) return {};
    return std::string(engine_name(r.engine)) + "/" + std::string(backend_name(r.backend)) + " " +
           std::string(kvp::word(p)) + ": " + std::string(state_name(r.cells[i].state)) + " (" + std::string(r.cells[i].note) + ")";
}

[[nodiscard]] constexpr kvp::Precision tier_candidate(const Row& r, profile::Name tier) {
    return tier == profile::Name::fast ? r.fast_default : tier == profile::Name::turbo ? r.turbo_default : r.native;
}

[[nodiscard]] constexpr kvp::Precision tier_default(const Row& r, profile::Name tier) {
    return r.capacity_only ? r.native : tier_candidate(r, tier);
}

// The resident loader decides whether this gated candidate admits more slots.
[[nodiscard]] inline std::optional<kvp::Resolution> capacity_candidate(
    Engine e, Backend b, profile::Name tier, const kvp::Request& request, bool pages) {
    const Row& r = row(e, b);
    const auto want = tier_candidate(r, tier);
    if (!r.capacity_only || request.given() || want == r.native || !caps(r).supports(want) ||
        (!pages && (r.paged_only & kvp::bit(want)) != 0U))
        return std::nullopt;
    const auto index = form_index(want);
    if (index == kForms.size()) return std::nullopt;
    const auto gate = r.cells[index].gate;
    if (gate != Gate::fast_turbo && (tier != profile::Name::turbo || gate != Gate::turbo))
        return std::nullopt;
    const auto active = caps(r);
    auto selected = kvp::resolve(tier, {}, active, kvp::TierDefault::resolved_by_levers);
    selected.precision = want;
    selected.form = active.form(want);
    selected.source = kvp::Source::capacity;
    return selected;
}

// Resolve --kv for an engine/backend through the table (engines without their own kKvCaps bind here). Refusals name the
// table state of the form; EXACT keeps native; lossy forms are explicit unless the row's tier defaults name them.
[[nodiscard]] inline kvp::Resolution resolve(Engine e, Backend b, profile::Name tier, const kvp::Request& request,
                                               bool pages = true) {
    const Row& r = row(e, b);
    auto active = caps(r);
    if (!pages) active.supported &= ~r.paged_only;
    if (request.value && !active.supports(*request.value)) {
        const auto why = (r.paged_only & kvp::bit(*request.value)) != 0U && !pages
            ? std::string("requires STRIX_INK_KV_PAGED=1") : refusal_note(r, *request.value);
        active.unavailable = why;
        return kvp::resolve(tier, request, active);  // throws the shared refusal with the table note
    }
    if (tier == profile::Name::quality && request.value && (r.fast_turbo_only & kvp::bit(*request.value))) {
        const auto native = kvp::resolve(tier, {}, active, kvp::TierDefault::resolved_by_levers);
        throw kvp::RequestError(std::string(r.caps_engine) + ": " + request.spelling + " " +
            std::string(kvp::word(*request.value)) + " requires --profile fast or --profile turbo; strix-kv: " + native.json());
    }
    const bool lacks_fp8_default = r.turbo_default == r.native && !active.supports(kvp::Precision::fp8);
    kvp::Resolution res = kvp::resolve(tier, request, active, lacks_fp8_default
        ? kvp::TierDefault::fp8_if_supported : kvp::TierDefault::resolved_by_levers);
    if (!request.given()) {
        const kvp::Precision want = tier_default(r, tier);
        if ((pages || r.paged_only == 0U) && want != r.native && active.supports(want)) {
            res.precision = want;
            res.source = tier == profile::Name::fast ? kvp::Source::fast_tier : kvp::Source::tier;
            res.form = std::string(active.form(want));
        } else if (want != r.native && !pages && (r.paged_only & kvp::bit(want)) != 0U) {
            res.note = std::string(profile::name(tier)) + " default " + std::string(kvp::word(want)) +
                       " needs the paged KV layout (switched off): native kept";
        }
        if (r.capacity_only && tier_candidate(r, tier) != r.native)
            res.note = "compact KV requires a resident capacity gain";
    }
    return res;
}

// One-call --kv binding for an engine main: removes --kv from argv, reads the tier word of --profile (default exact),
// resolves through the table and prints the "strix-kv:" receipt. Throws kvp::RequestError on a refused form.
inline kvp::Resolution bind_main(int& argc, char** argv, Engine e, Backend b) {
    const kvp::Request request = kvp::extract(argc, argv);
    const kvp::Resolution res = resolve(e, b, kvp::scan_tier(argc, argv), request);
    kvp::emit_receipt(res);
    return res;
}

}  // namespace strix::session::kv_forms
