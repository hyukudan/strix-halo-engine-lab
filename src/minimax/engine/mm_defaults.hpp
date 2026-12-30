#pragma once
#include <strix/weight/family.hpp>
// MiniMax M3.1 defaults-on resolver (optimizations are ON by default in code and are
// switched OFF, never the other way round). Host only, no HIP: the apps and the engine call apply() before they read
// any switch, and the CPU tests diff the explicit host configuration against the measured production receipt,
// with the new routed serve transport default checked separately.
//
// Optimizations and admission policies resolve ON unless their env names the off value.
// Unqualified admission cells select plain; the item receipt distinguishes policy from measured kernels.
// STRIX_MM_BASELINE=1 is the master switch: every item resolves to its off value (the path before the item); an
// explicit per-item value still wins in both modes. apply() exports each unset item's resolved value into the process
// environment, so the readers in the engine, the exchange modules and the dist layer see exactly what
// --print-effective-config prints.
#include "strix/weight/hybrid_rot_lut_overlay.hpp"
#include "strix/pair/regime.hpp"
#include <cstdint>
#include <cstddef>
#include <functional>
#include <map>
#include <optional>
#include <span>
#include <string>
#include <vector>
#include "strix/engine_profile.hpp"
#include "core/layer_set.hpp"
#include "strix/session/kv_precision.hpp"
#include "xport/split_frame.hpp"
#include "xport/exchange_format.hpp"
#include "xport/pair_exchange_adapter.hpp"


namespace strix::minimax::defaults {
// KV precision (--kv, strix/session/kv_precision.hpp): the BF16 K/V cache is the only KV path of this engine.
inline constexpr ::strix::session::kv_precision::Caps kKvCaps{"minimax-pair", ::strix::session::kv_precision::Precision::bf16, 0U, {}, {}, {}};

using Item = profile::DefaultItem;

inline constexpr const char* kBaselineEnv = "STRIX_MM_BASELINE";

std::span<const Item> items();

// Split-producer chunk frames (xport/split_frame.hpp): the lever row and its policy, resolved ONCE per process from
// STRIX_XPORT_SPLIT_ROWS (CLI and serve call it from print_or_apply, the engine reads the same cached value).
// Invalid text throws std::invalid_argument naming the variable. Not an Item: it has no on/off default value.
const lever::Decl& split_frame_row();
xport::SplitFramePolicy split_frame_policy();

// Startup parameter, independent of the baseline switch (async start itself is
// switched off by baseline). Zero restores unconditional grouped async start.
std::size_t pf_async_min_rows(const char* value);
inline bool pf_async_group(bool enabled, std::span<const std::size_t> rows, std::size_t minimum) {
    if (!enabled || rows.empty()) return false;
    for (const auto n : rows) if (n < minimum) return false;
    return true;
}

using Source = profile::DefaultSource;
struct Resolved {
    const Item* item = nullptr;
    std::string value;
    Source source = Source::on;
};

using Lookup = profile::Lookup;

// The decode exchange can be absent, loaded for later use, or active at startup.
// When a direct DeviceExchange (usb4gpu) is open, unset STRIX_MM_XFER defaults to off so decode routes through
// Communicator::device_exchange(); explicit STRIX_MM_XFER=on|load|off overrides.
enum class DecodeExchange { off, loaded, active };
DecodeExchange decode_exchange(const Lookup& env, bool direct_available = false);
xport::ExchangeFormat decode_wire_format(const Lookup& env, bool direct_available = false);  // decode_wire(env, direct_available).format
std::string_view decode_exchange_name(DecodeExchange mode);

bool baseline(const Lookup& env);                 // STRIX_MM_BASELINE set and not 0
std::vector<Resolved> resolve(const Lookup& env);  // pure: same order as items()

// FAST prefill profile (default-OFF governed rows, mm_profile_table.hpp). The one resolver of the bundle
// STRIX_MM_FAST_PREFILL and its members: the engine (prefill MSA attention), the session-cache identity, the effective
// config and the rank agreement all call it. Invalid member values throw std::invalid_argument naming the variable.
struct PrefillPolicy {
    std::map<std::string, std::string> canonical;  // expanded bundle switch and members (strix/fast_profile.hpp)
    bool fast_i4 = false;
    bool rotated_w4a4 = false;  // streamed g32 expert images, separate from transient g64 fast_i4
    strix::core::LayerSet iu4_layers;
    unsigned msa_flash = 0;                        // 0 exact in-block kernel, 1 one-term BF16, 2 two-term operands
    unsigned msa_flash_requested = 0;              // selected before static execution guards
    std::string msa_flash_layers;                  // layer set text the engine parses (builtin kMsaFlashLayers)
    std::string msa_flash_layers_requested;        // original layer syntax, for provenance only
    std::string msa_flash_asked;                   // "default", the explicit value, or "fast_prefill" (bundle)
    bool idx_wmma = false;                         // index projections on the shared FP16 WMMA core (prefill rows > 8)
    std::string idx_wmma_layers;                   // canonical ranges of its layer set (builtin kIdxWmmaLayers)
    std::string idx_wmma_asked;                    // "default" or the explicit value
    bool router_wmma = false;                      // STRIX_MM_PF_ROUTER_WMMA=1: FAST router product (mm-pf-router-wmma-v1)
    std::string router_wmma_layers;                // its layer set (builtin kRouterWmmaLayers), canonical ranges
    // STRIX_MM_DECODE_SP4 (mm_sp4_attn.hpp): "0", "1", "attn" or "head"; the decode SP4 image of attention / head.
    std::string decode_sp4 = "0";
    std::string decode_sp4_asked = "default";      // "default" or the explicit / profile value
    std::string policies;                          // named FAST policies that run, '+'-joined; empty: none
    std::string note;                              // why a bundle member does not run; empty: none
    std::vector<profile::Decline> declines;
    bool bundle_column = false;                    // the product profile's column applies the bundle members
    bool bundle_from_profile = false;              // ... and the switch is unset: the word selected the bundle
    // STRIX_TP2_EXCHANGE_FMT (shared trait, xport/exchange_format.hpp): an explicit f16 = named FAST policy
    // tp2-xchg-f16-v0 (throws under STRIX_MM_BASELINE=1); default f32 under EXACT/quality/standard/baseline, bf16 under
    // --profile fast and i8b64 under --profile turbo when the packed prefill route is eligible (STRIX_MM_PFX=on,
    // STRIX_MM_SERVE_PFX not 0; STRIX_TP2_WIRE_INT8=0 drops turbo back to bf16).
    strix::xport::ExchangeFormat exchange_fmt = strix::xport::ExchangeFormat::f32;
    std::string exchange_fmt_reason;
};
// STRIX_MINIMAX_XPORT_FMT (xport/pair_exchange_adapter.hpp, the per-engine switch of the shared pair adapter): the wire
// format of the TP2 prefill joins (the attention and the MoE partial of every layer), f32 | bf16 | i8b64 | i4b64,
// default f32 under EXACT/quality/standard/baseline, bf16 under --profile fast and i8b64 under --profile turbo (when
// PFX is eligible; STRIX_TP2_WIRE_INT8=0 drops turbo back to bf16). It selects the format the packed prefill route
// already runs, so a value has the policy, the cache identity and the rank fingerprint of the same value of
// STRIX_TP2_EXCHANGE_FMT (same kernels, same bits). bf16 needs --profile fast or turbo, the block formats turbo; a
// baseline refuses both.
inline constexpr strix::xport::PairWireBinding kPrefillWire{
    .engine = "minimax", .env = "STRIX_MINIMAX_XPORT_FMT", .formats = strix::xport::kPairJoinFormats};
// STRIX_MM_DECODE_WIRE_BF16 = 0 | 1 (unset: bf16 under --profile fast, i8b64 under --profile turbo, else f32;
// STRIX_TP2_WIRE_INT8=1 selects i8b64 under turbo and =0 drops turbo back to bf16): the wire format of the TP2 decode
// joins (the attention and the MoE half-sum of every layer through the decode exchanger), bound to the shared pair
// adapter (xport/pair_exchange_adapter.hpp).
inline constexpr strix::xport::PairWireBinding kDecodeWire{
    .engine = "minimax-decode", .env = "STRIX_MM_DECODE_WIRE_BF16",
    .formats = std::span<const strix::xport::PairWireCapability>(strix::xport::kPairJoinFormats, 2)};
inline constexpr std::string_view kDecodeWireIdentity = "minimax-decode-xjoin-bf16-rne-v1";
inline constexpr std::string_view kDecodeWireInt8Identity = "minimax-decode-xjoin-i8b64-maxabs-v1";
// The one resolution of the decode wire (startup check, engine binding, effective config). Throws
// std::invalid_argument for a value other than 0 / 1 and for an explicit 1 outside FAST / TURBO or under a baseline.
// When direct_available is true and the decode exchanger is off by default, profile-selected packed wires decline to f32
// while explicitly requested ones stay armed so the engine refuses them.
strix::xport::PairWire decode_wire(const Lookup& env, bool direct_available = false);
// The one request for the prefill wire format: the engine switch when it is set, else STRIX_TP2_EXCHANGE_FMT (nullptr:
// neither is set). Throws std::invalid_argument for a value the binding does not run, a tier or a baseline that does
// not admit it, and when the two switches name different formats.
// When direct_available is true and PFX is not explicitly enabled, profile-selected packed wires decline to nullptr (f32)
// while explicitly requested ones stay armed so the engine refuses them.
const char* prefill_wire_request(const Lookup& env, bool direct_available = false);
// Static execution guards, also used by the engine receipt after runtime control changes.
const char* msa_flash_decline_reason(bool rework, bool fused, unsigned layers);
PrefillPolicy prefill_policy(const Lookup& env, bool direct_available = false);
// Reference estimate using the shared pair rule and 8K FAST costs, extrapolated to rows. Assumes +41.6 GB/node
// for whole stage layers and 31 GB free; neither is a runtime measurement or pipeline qualification.
// Execution stays TP2: slices are fixed at load (engine.hip:89-91,1120-1131), with no pipeline implementation.
// The returned choice is diagnostic only and must never select the execution route.
strix::pair::PipelineChoice pair_pipeline_choice(std::uint64_t rows);
const profile::Engine& profile_engine();                 // tag "minimax-pair", table profile_table
profile::Resolution profile_resolution(const Lookup& env, std::optional<unsigned> rank = {}, bool direct_available = false);
// Post-transport reconciliation when a direct DeviceExchange is open: decline profile-selected packed decode/prefill
// wires to f32 (exporting their FP32 values and recording declines) when their exchange module is inactive. Explicitly
// requested packed wires are left untouched so Engine::agree_pair() still refuses them.
void decline_direct_profile_wires(bool direct_available, bool decode_xfer_active, bool prefill_pfx_active);
::strix::session::kv_precision::Resolution rank_kv_resolution(const ::strix::session::kv_precision::Request& request, const Lookup& env);
// Product profile (default|fast|quality|turbo) and TURBO weight toggle of strix-minimax-rank and strix-minimax-serve:
// print_or_apply() takes '--profile NAME' (a product name) and --turbo-weights / --turbo-weight-bits /
// --turbo-weights-pack from argv and exports them (STRIX_MM_PRODUCT_PROFILE, STRIX_TURBO_WEIGHTS*) before anything
// resolves, so both apps feed profile_resolution() the same values. The per-phase timing session is
// '--timing-profile NAME:PROMPT.u32:STEPS'; the old '--profile NAME:PROMPT.u32:STEPS' stays accepted with one notice.
inline constexpr const char* kProductProfileEnv = "STRIX_MM_PRODUCT_PROFILE";
// The product profile's column (shared resolver, profile_table, no environment) applies every member of the FAST bundle
// mm-fast-pf-v2 with its bundle value: 'fast' (qualified cells, gate PASS 8K + 32K) and 'turbo', which nests FAST (its
// pending proposals leave the FAST cells); default / quality never.
bool profile_column_selects_bundle(const Lookup& env);
// ... and the bundle switch (STRIX_MM_FAST_PREFILL) is unset: prefill_policy() then expands the bundle from the word
// (fast_profile::profile_switch), the same members, admission and prefill identity as the switch; nothing is exported.
// A set switch, "0" included, wins. With STRIX_MM_BASELINE=1 prefill_policy() refuses the word (exact baseline).
bool fast_profile_selects_bundle(const Lookup& env);
// The apps' own option loops call this: true when `a` is one of the options above (its value skipped). `timing`
// (rank only; nullptr in serve) receives a timing session spec ('--timing-profile', or the old '--profile' spelling).
bool product_option(const std::string& a, const std::function<std::string()>& next, std::string* timing);
// Cache / receipt identity of the active prefill policies; empty with every governed row at its builtin and the EXL3
// MoE format. This field's omission alone does not establish complete cache compatibility.
std::string prefill_identity(const Lookup& env);
// Numerical fields of the session-cache compatibility record: "prefill-policies" (prefill_identity, when non-empty) and
// "decode-wire" (decode_wire identity, when packed). Empty on the EXACT / FP32 path, so its records are unchanged.
std::map<std::string, std::string> session_cache_identity_fields(const Lookup& env);
inline constexpr char kInvariantOrderId[] = "mmx-pf-linear-s1-v1";
// STRIX_MM_PF_DENSE_TAIL_FIXED=1 (opt-in row of profile_table, read the same way by rank and serve; unset or 0 =
// library tails, other values throw): with the invariant order the dense MLP tails also take the fixed order. Throws
// when the effective order is adaptive (explicit or baseline) or with STRIX_MM_PREFILL_IDENTITY=fp32.
inline constexpr char kInvariantDenseTailOrderId[] = "mmx-pf-linear-s1-v2";
bool dense_tail_fixed(const Lookup& env);
// Identity of the invariant order: kInvariantOrderId, or kInvariantDenseTailOrderId with the dense tail lever.
std::string invariant_order_id(const Lookup& env);
// Effective STRIX_MMX_PF_ORDER: invariant by default, adaptive for the historical baseline or explicit selection.
std::string linear_order(const Lookup& env);
// Policy id of the index projection member for a canonical layer set ("minimax-index-proj-wmma-v1-l40-59").
std::string idx_wmma_policy(const std::string& layers);
// Rank agreement of the profile rows (strix::profile::check_peer over the process environment): both ranks call it at
// the same startup point with the control-channel byte exchange; a mismatch throws naming both fingerprints.
void check_peer(const std::function<void(const void*, void*, std::size_t)>& exchange);
void check_peer(const profile::Resolution& mine, const std::function<void(const void*, void*, std::size_t)>& exchange);

// Partial host receipt, not evidence of execution or asset compatibility. Records
// the engine's declared arithmetic and selected prefill route, without probing a
// device or assets. Runtime callers must supply measured identities/digests before
// emitting witness(); startup and effective_config() do not emit a witness.
profile::ExecutionReceipt host_receipt(const Lookup& env);

// Hybrid sidecar overlay (STRIX_HYBRID_ROT_LUT_PACK, strix/weight/hybrid_rot_lut_overlay.hpp): opt-in, off when unset.
// The shared resolver with this family's tier (STRIX_MM_PRODUCT_PROFILE) and baseline switch, for one rank and for the
// pair alike. apply() exports the tier the engine gates the pack with and records a tier decline.
strix::weight::hybrid_rot_lut::Resolution hybrid_rot_lut(const Lookup& env);

// The shared family multipliers this engine does not bind (strix/family_unbound_levers.hpp): a set
// STRIX_PAGED_KV_MODE or STRIX_ROT_LUT_PACK is refused by name (std::invalid_argument), a set STRIX_BLOCK_DRAFT_BURST
// or STRIX_PAGED_TRIGRAM_LOOKUP is one strix-decline/v1 line each. Empty when none is set. apply() records them.
std::string unbound_levers_text(const Lookup& env);

// Process environment, once per process: exports every unset item's resolved value (no overwrite) and prints one line
// when the baseline switch is on.
void apply();
// True when apply() exported `env` (the user did not set it): a default that cannot hold falls back with a notice
// instead of failing.
bool from_defaults(const char* env);
// A defaulted item that cannot hold on this load: re-export `value` (normally the item's off form) so receipts and
// cache identities name what runs, and print the reason. Throws if `env` was not exported by apply().
void decline_default(const char* env, const char* value, const std::string& reason);

// The USB4 transport names in session routes, whichever accepted spelling was requested
// (strix::dist::negotiated_transport(requested, direct_live, kRouteHost, kRouteGpu)).
inline constexpr const char* kRouteHost = "usb4-auto";
inline constexpr const char* kRouteGpu = "usb4gpu";

// The engine-shape options of the plain invocation (other options do not change the configuration).
struct Cli {
    std::string app = "rank";  // rank | serve
    std::string dspark_prior;  // explicit --dspark-prior, both apps
    std::string dspark_mode;  // explicit serve CLI, empty = resolver
    std::string transport = "usb4-auto";
    std::uint32_t slots = 8;
    std::uint64_t capacity = 8256;
    std::uint32_t max_rows = 4096;
    std::shared_ptr<const strix::weight::FamilyPlans> weight_plans{};
    std::optional<unsigned> rank{};
    std::string model_dir, dspark_dir;
    bool dspark_exl3 = false;
};
struct SessionConfig {
    bool enabled = true, disk = true;
    std::uint64_t ram_bytes = 0, disk_bytes = 0, max_parked = 8;
    std::string directory, reason, disk_reason, route;
};
// Cohort state is per-rank and shares the session RAM control. The caller
// binds these producer fields to the verified loader snapshot and executable.
std::map<std::string, std::string> cohort_cache_fields(const Cli&, const Lookup&, std::string pack_digest,
                                                       std::uint64_t route, std::uint64_t alignment, std::uint32_t step_rows);
std::uint64_t cohort_state_budget(const Lookup&, std::uint64_t cli_budget, std::uint64_t available = UINT64_MAX);

// Resolve the startup vote without measuring resources or touching storage.
// Runtime callers must set Cli::transport from the negotiated device exchange.
SessionConfig session_policy(const Cli&, const Lookup&, bool explicit_cli = false);
// Runtime admission measures memory/storage and may probe the cache directory.
// Effective-config inspection uses pure policy resolution instead.
// explicit_cli bypasses automatic qualification/switches (except unqualified direct serving), retaining resource checks
// and validating explicit_directory rather than the automatic cache path.
SessionConfig session_config(const Cli&, const Lookup&, std::uint64_t available = UINT64_MAX,
                             bool explicit_cli = false, const std::string& explicit_directory = "");
Cli parse_cli(const std::string& app, const std::vector<std::string>& args);  // args without argv[0]

// Explicit organization options carried by the USB4 startup negotiation.
std::uint16_t transport_capabilities(const std::string& transport, const Lookup& env);
// HTTP startup default before STRIX_MM_PFX=on|load|off is applied by pfx::open.
// Inspection supplies a lookup. Startup records the resolved flag in the process registry.
bool serve_pfx_default(const Cli& cli, const Lookup& inspection = {});
// The rank binary's default for the same module: on over USB4 outside baseline mode. One baseline rule with the
// server (STRIX_MM_BASELINE set and not 0, or STRIX_BASELINE=1), so a baseline arm never keeps the module loaded.
bool rank_pfx_default(std::string_view transport, const Lookup& inspection = {});

// Canonical text, one key=value per line: CLI shape, route/build switches, every item and resolved serve policy.
// Serve configuration validates scheduler and DSpark policy, independently of process environment export.
std::string effective_config(const Cli& cli, const Lookup& env);
inline constexpr const char* kPrintFlag = "--print-effective-config";
// Defaults of both entry points that are not items (transport timeouts, prefill table ring): ONE table.
// `serve == rank` unless serving needs another value, and then `serving_reason` says why; effective_config() prints
// every row (host.NAME=...) and the reason, so the server/CLI parity gate sees the same list on both sides.
struct HostDefault {
    const char* name;
    const char* rank;            // nullptr = left unset
    const char* serve;           // nullptr = left unset
    const char* serving_reason;  // nullptr when rank == serve
    bool optimization;           // true: not applied under STRIX_MM_BASELINE=1
};
std::span<const HostDefault> host_defaults();
// The value `app` ends with for one row: the explicit environment value, else the row default, else nullptr.
const char* host_default_value(const HostDefault& row, const std::string& app, const Lookup& env);
// setenv-if-unset of every row for `app` (rank | serve). An explicit value always wins.
void apply_host_defaults(const std::string& app);
// App entry: when argv holds kPrintFlag, apply() and print effective_config() of the invocation (no model, no GPU)
// and return true (the app exits 0); otherwise apply() and return false. Serve policy is validated
// on both paths before any transport/device/model work; rank invocations do not validate serve policy.
bool print_or_apply(const std::string& app, int argc, char** argv);
// The tier strix-minimax-rank and strix-minimax-serve resolve with no product profile word:
// models/minimax-m3.1-flash.toml presets.default.
inline constexpr const char* kImplicitProductProfile = "turbo";
// App entry, before print_or_apply(): exports kImplicitProductProfile as the product profile when the invocation
// names none (no '--profile' token, no inherited STRIX_MM_PRODUCT_PROFILE) and asks for no exact reference
// (--baseline, STRIX_MM_BASELINE, STRIX_BASELINE, STRIX_MM_PREFILL_IDENTITY=fp32). Returns whether it exported.
bool apply_implicit_profile(const std::string& app, int argc, char** argv);
// App entry, before ANY resolver reads the environment (rank: before the layer-cut arguments, whose pair identity runs
// prefill_policy()): exports the CLI words every resolver reads, '--profile NAME' / '--profile=NAME' (the CLI value
// wins over an inherited STRIX_MM_PRODUCT_PROFILE) and '--baseline'. print_or_apply() calls it too (idempotent), so the
// words reach the same values on every path. Returns whether it exported a product profile word.
bool export_cli_words(int argc, char** argv);

}  // namespace strix::minimax::defaults
