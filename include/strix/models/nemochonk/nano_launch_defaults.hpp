#pragma once

#include "strix/env_flags.hpp"
#include "strix/moe/b17_tile.hpp"

#include <charconv>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>

namespace strix::nemochonk::nano_launch {

inline moe::B17TileOptions read_b17_tile_options() {
    return {envcfg::flag("STRIX_NANO_MOE_BM32", false, EnvFlagMatch::exact),
            envcfg::flag("STRIX_NANO_MOE_BK64", false, EnvFlagMatch::exact)};
}

inline constexpr char default_profile[] = "turbo";

// All GGUF Nano decode routes select argmax, including the first prefill pick.
inline void check_greedy_option(std::string_view arg, int argc, const char* const* argv, int& i) {
    const auto eq = arg.find('=');
    const auto key = arg.substr(0, eq);
    if (key == "--top-p" || key == "--top-k" || key == "--seed" || key == "--min-p")
        throw std::invalid_argument("GGUF Nano is greedy-only and does not support " + std::string(key));
    if (key != "--temp" && key != "--temperature") return;
    std::string_view value;
    if (eq != arg.npos) value = arg.substr(eq + 1);
    else if (i + 1 < argc) value = argv[++i];
    if (!value.empty()) {
        double temp{};
        const auto end = value.data() + value.size();
        const auto parsed = std::from_chars(value.data(), end, temp);
        if (parsed.ec == std::errc{} && parsed.ptr == end && temp == 0.0) return;
    }
    throw std::invalid_argument("GGUF Nano is greedy-only for all slot counts. Use --temp 0 or omit " +
                                std::string(key));
}

struct HipQ8Policy {
    bool dense_t16;
    bool multi;
};

inline HipQ8Policy hip_q8_policy(std::string_view profile, bool wave32, bool gfx1151_wave32) {
    const bool turbo_wave32 = profile == "turbo" && wave32;
    const bool automatic = turbo_wave32 && gfx1151_wave32;
    return {turbo_wave32 && envcfg::nano_t16_q8_1(automatic),
            envcfg::flag("STRIX_NANO_MULTI_Q8_1", automatic)};
}

// The router removes each winner before the next pick. A single expert
// therefore has at most one hit per row, even across both mask words.
constexpr unsigned dedup128_rows = 8U;
constexpr bool hip_single_dedup128(unsigned rows, unsigned top_k, unsigned experts, bool wave32,
                                   std::size_t row_capacity, std::size_t router_slots,
                                   std::size_t unique_ids, std::size_t mask_words) {
    if (!wave32 || rows < 5U || rows > dedup128_rows || rows > row_capacity ||
        !top_k || top_k > experts || top_k > 128U / rows) return false;
    const unsigned slots = rows * top_k;
    return slots <= router_slots && slots <= unique_ids && 2U * slots <= mask_words;
}

constexpr unsigned dedup256_rows = 16U;
constexpr bool hip_single_dedup256(unsigned rows, unsigned top_k, unsigned experts, bool wave32,
                                   std::size_t row_capacity, std::size_t router_slots,
                                   std::size_t unique_ids, std::size_t mask_words) {
    if (!wave32 || rows <= dedup128_rows || rows > dedup256_rows || rows > row_capacity ||
        !top_k || top_k > experts || top_k > 16U) return false;
    const unsigned slots = rows * top_k;
    return slots <= router_slots && slots <= unique_ids && 4U * slots <= mask_words;
}

// Six has its own tile. Five and seven use compact X/Y with masked BM8.
constexpr bool hip_dense_bm8(unsigned remaining) {
    return remaining >= 8U || remaining == 5U || remaining == 7U;
}

// Verify packs two rows per slot. Only a full tile uses the dense T16 path.
constexpr unsigned t16_verify_slots = 8U;
constexpr bool dense_t16_multislot(unsigned slots, bool verify2) {
    return verify2 ? slots == t16_verify_slots : slots > t16_verify_slots;
}

constexpr bool dense_t16_q8_1(unsigned tokens, unsigned k, unsigned rows, bool dense_t16_decode,
                              std::size_t capacity) {
    return dense_t16_decode && tokens > 8U && tokens <= 16U && k != 0U && k % 128U == 0U && rows >= 16U &&
           capacity >= std::size_t(16U) * k + std::size_t(16U) * (k / 64U) * sizeof(float);
}

// Cache the override, never the first launch's width or current HIP device.
struct WidthPolicy {
    bool automatic;
    bool enabled;

    constexpr bool retile(unsigned bm, bool gfx1151) const {
        return gfx1151 && (bm == 1U || bm == 4U) && (automatic ? bm == 4U : enabled);
    }

    constexpr bool extra_overlap(unsigned rows, bool gfx1151) const {
        return automatic ? gfx1151 && (rows == 8U || rows == 16U) : enabled;
    }
};

inline WidthPolicy width_policy(const char* name) {
    const char* raw = envcfg::lookup_unrecorded(name);
    const bool automatic = !raw || !*raw;
    const bool enabled = envcfg::parse_flag(raw, false);
    envcfg::record(name, raw, automatic ? "auto" : (enabled ? "1" : "0"));
    return {automatic, enabled};
}

constexpr bool shared_ffn_overlap(unsigned rows, bool multislot, bool verify2, unsigned world,
                                  unsigned masked_width, bool enabled, bool extra_width) {
    return enabled && multislot && !verify2 && world == 1U && masked_width == 0U &&
           (rows == 4U || (extra_width && (rows == 1U || rows == 8U || rows == 16U)));
}

enum class Backend { hip, cuda };
inline constexpr unsigned base_chunk = 2048;
// Leave room for the screened head and first-prefill buffers.
inline constexpr std::uint64_t hip_headroom = 5ULL << 30;

constexpr unsigned prefill_chunk(Backend backend, unsigned world, unsigned ctx,
                                 std::uint64_t free_bytes, bool pinned, unsigned requested,
                                 bool gfx1151_wave32 = false) {
    if (pinned) return requested ? requested : 1U;
    unsigned chunk = base_chunk;
    if (world == 1) {
        if (backend == Backend::hip && free_bytes >= hip_headroom) chunk = 4096;
        if (backend == Backend::hip && gfx1151_wave32 && ctx >= 8192 && free_bytes >= (16ULL << 30))
            chunk = 8192;
        if (backend == Backend::cuda && free_bytes >= (12ULL << 30)) chunk = 8192;
    }
    return ctx == 0 ? 1U : (ctx < chunk ? ctx : chunk);
}

inline bool strict_flag(const char* name, const char* raw, bool fallback) {
    return envcfg::parse_strict_flag(name, raw, fallback);
}

inline void validate_exact(std::string_view profile, std::string_view dense = "bf16",
                           std::string_view head = "bf16") {
    if (profile != "exact") return;
    if (dense != "bf16")
        throw std::invalid_argument("--dense-fmt must be bf16 under --profile exact");
    if (head != "bf16")
        throw std::invalid_argument("--head-fmt must be bf16 under --profile exact");

    // Reject explicit requests even if the current backend or row count would mask them.
    for (const char* name : {"STRIX_NANO_MOE_Q8_1", "STRIX_NANO_MOE_DEDUP256_T16",
                             "STRIX_NANO_T8_Q8_1", "STRIX_NANO_T16_Q8_1",
                             "STRIX_NANO_MULTI_Q8_1", "STRIX_NANO_Q8_FAST", "STRIX_NANO_T16_FP8",
                             "STRIX_NANO_DENSE_IU4A4", "STRIX_NANO_FP8_FAST_ACCUM"}) {
        const char* raw = envcfg::lookup_unrecorded(name);
        if (strict_flag(name, raw, false))
            throw std::invalid_argument(std::string(name) + "=" + raw + " is disallowed under --profile exact");
    }
}

constexpr bool prefer_verify_split_kv(bool enabled, bool verify, unsigned rows, unsigned capacity) {
    return enabled && verify && rows >= 9U && rows <= 16U && rows <= capacity;
}

inline bool split_kv(std::string_view profile, const char* raw, bool wmma_decode) {
    const bool split = strict_flag("STRIX_NANO_SPLIT_KV", raw, profile == "fast" || profile == "turbo");
    if (profile == "exact" && split)
        throw std::invalid_argument("STRIX_NANO_SPLIT_KV=1 is disallowed under --profile exact (changes FP reduction order)");
    if (profile == "exact" && wmma_decode)
        throw std::invalid_argument("STRIX_NANO_WMMA_DECODE=1 is disallowed under --profile exact (FP16 activation rounding)");
    return split;
}

enum class AdaptiveSplits { automatic, on, off };

constexpr bool hip_adaptive_splits(std::string_view profile, unsigned concurrency, bool gfx1151_wave32,
                                   bool split_enabled, bool attention_override, AdaptiveSplits mode) {
    if (mode == AdaptiveSplits::off) return false;
    const bool eligible = gfx1151_wave32 && concurrency == 1U && split_enabled && !attention_override;
    if (mode == AdaptiveSplits::on && (!eligible || (profile != "fast" && profile != "turbo")))
        throw std::invalid_argument("--adaptive-splits needs fast/turbo gfx1151 C=1 split-KV without attention overrides");
    return eligible && (profile == "turbo" || mode == AdaptiveSplits::on);
}

// K=1 verifies two rows per slot. Exact admits at most eight rows.
struct MtpDefaults {
    bool discover;
    unsigned depth_if_loaded;
};

constexpr MtpDefaults mtp_defaults(std::string_view profile, unsigned slots, bool disabled,
                                   bool depth_set, unsigned depth) {
    const bool eligible = !disabled && slots > 0 && (profile != "exact" || slots <= 4) && (!depth_set || depth != 0) &&
                          (profile == "exact" || profile == "fast" || profile == "turbo");
    // Batched verification can reduce throughput even with high acceptance.
    // An explicit --mtp path still needs K=1 without a discovery request.
    const bool discover = eligible && (slots == 1U || depth_set);
    return {discover, disabled ? 0U : (eligible && !depth_set ? 1U : depth)};
}

// NanoCohortBackend supports multislot K=1 via split MTP draft/verify (default on for single-device HIP turbo).
inline constexpr bool http_multislot_k1_supported = true;

constexpr bool http_k1_default(bool hip_build, std::string_view profile, unsigned slots, bool no_mtp,
                               bool pair_mode) noexcept {
    return hip_build && profile == "turbo" && slots >= 2U && slots <= 4U && !no_mtp && !pair_mode;
}

inline void validate_http_mtp(unsigned slots, bool has_sidecar) {
    if (slots > 1U && has_sidecar && !http_multislot_k1_supported)
        throw std::invalid_argument("Nano multislot HTTP K=1 unsupported: no device drafts and only "
                                    "one row per lane for verify/commit; use --slots 1 for MTP "
                                    "or --target-only for multislot HTTP");
}

// Discovery limits only. Validate the selected sidecar before loading the model.
constexpr bool http_mtp_eligible(std::string_view profile, unsigned slots, bool disabled, bool multislot_k1) {
    // Single-device HIP turbo defaults K=1 on for --slots 2..4; STRIX_NANO_HTTP_K1=1 opts in otherwise.
    return slots <= 8U && mtp_defaults(profile, slots, disabled, multislot_k1, 1U).discover;
}

inline void validate_mtp_path(std::string_view profile, unsigned slots, unsigned depth, bool loaded) {
    if (depth && !loaded) throw std::invalid_argument("--mtp-draft requires an MTP sidecar");
    if (loaded && profile == "exact" && slots > 4U)
        throw std::invalid_argument("--mtp requires at most 4 exact slots");
}

inline void validate_drafts(std::string_view profile, unsigned slots, unsigned depth) {
    if (depth > 5) throw std::invalid_argument("--mtp-draft must be in [0, 5]");
    if (slots > 1 && depth > 1)
        throw std::invalid_argument("multiple requests support --mtp-draft 0 or 1");
    if (profile == "exact" && slots > (depth ? 4U : 8U))
        throw std::invalid_argument("--profile exact requires concurrent batch rows <= 8");
}

// Unified full-width solo-compute launch predicates shared by CLI and HTTP.
constexpr bool full_width_solo_compute(bool prefill_is_tp2, bool has_full_width_weights) noexcept {
    return !prefill_is_tp2 && has_full_width_weights;
}

struct FullWidthSoloDefaults {
    bool dsa_topk_flag = false;
    bool dsa_topk = false;
    bool dsa_selected_64 = false;
    bool moe_regw = false;
    bool moe_regw_fast_up16 = false;
};

inline FullWidthSoloDefaults resolve_full_width_solo_defaults(
    std::string_view profile,
    bool gfx1151_wave32,
    bool full_width_solo,
    unsigned concurrency,
    unsigned ctx,
    unsigned idx_top_k,
    unsigned local_attn_heads,
    unsigned head_dim,
    bool attn_scalar_override) {
    FullWidthSoloDefaults out{};
    const bool turbo_gfx1151 = (profile == "turbo") && gfx1151_wave32;
    const bool dsa_topk_default = turbo_gfx1151 && full_width_solo && concurrency == 1U &&
        local_attn_heads == 16U && head_dim == 256U && !attn_scalar_override;
    if (envcfg::flag("STRIX_NANO_DSA_TOPK", dsa_topk_default, EnvFlagMatch::exact)) {
        out.dsa_topk_flag = true;
        out.dsa_topk = ctx > idx_top_k;
        if (out.dsa_topk && (profile == "exact" || !full_width_solo || concurrency != 1U ||
            local_attn_heads != 16U || head_dim != 256U || !gfx1151_wave32 ||
            attn_scalar_override)) {
            throw std::invalid_argument(
                "STRIX_NANO_DSA_TOPK requires non-exact single-stream, full-width gfx1151 wave32 WMMA 16x256 prefill");
        }
    }
    out.dsa_selected_64 = out.dsa_topk && envcfg::nano_dsa_selected_64(turbo_gfx1151);
    out.moe_regw = envcfg::flag("STRIX_NANO_MOE_REGW",
        turbo_gfx1151 && full_width_solo, EnvFlagMatch::exact);
    out.moe_regw_fast_up16 = profile != "exact" &&
        envcfg::flag("STRIX_NANO_MOE_REGW_FAST_UP16", profile == "turbo", EnvFlagMatch::exact);
    if (out.moe_regw && profile == "exact")
        throw std::invalid_argument("STRIX_NANO_MOE_REGW is unqualified for --profile exact");
    return out;
}

constexpr bool regw_store_admitted(bool moe_regw, bool full_width_solo, bool rw_admits) noexcept {
    return moe_regw && full_width_solo && rw_admits;
}

constexpr bool w2_pair_sparse_eligible(bool decode_is_solo, unsigned concurrency,
                                       bool full_width_solo, bool tp2_moe) noexcept {
    return decode_is_solo && concurrency == 1U && full_width_solo && !tp2_moe;
}

constexpr bool rot_head_auto_enable(bool device_supported, bool rot_shape, bool full_width_solo,
                                    bool decode_is_solo, std::string_view profile,
                                    unsigned concurrency, bool head_is_iu4, bool use_external,
                                    unsigned mtp_draft, unsigned rot_max_drafts,
                                    bool batch_opt_in = false) noexcept {
    const bool batch = batch_opt_in && concurrency >= 2U && concurrency <= 8U && mtp_draft == 0U;
    return device_supported && rot_shape && full_width_solo && decode_is_solo &&
           profile == "turbo" && (concurrency == 1U || batch) && head_is_iu4 && !use_external &&
           mtp_draft <= rot_max_drafts;
}

// Shared ring prefill identity hash (FNV-1a 64-bit, matches strix::pair::layers::fnv).
struct RingIdentityInput {
    unsigned n_layers = 0U;
    unsigned hidden = 0U;
    unsigned experts = 0U;
    std::string_view profile;
    std::string_view dense_fmt;
    std::string_view head_fmt;
    std::string_view iu4a4_group_mode;
    bool split_kv = false;
    bool skip_indexer = false;
    bool dsa_topk = false;
    bool dsa_selected_64 = false;
    bool moe_regw = false;
    bool moe_regw_fast_up16 = false;
    bool moe_dedup256_t16 = false;
    bool use_mtp = false;
    unsigned window = 0U;
    std::uint64_t seq = 0U;
};

inline std::uint64_t ring_fnv(std::uint64_t hash, std::string_view text) noexcept {
    for (const auto c : text) {
        hash ^= static_cast<unsigned char>(c);
        hash *= 1099511628211ULL;
    }
    return hash;
}

inline std::uint64_t ring_fnv(std::uint64_t hash, std::span<const std::uint32_t> values) noexcept {
    for (const auto v : values) {
        hash ^= v;
        hash *= 1099511628211ULL;
    }
    return hash;
}

inline std::uint64_t compute_ring_identity(const RingIdentityInput& in,
                                           std::span<const std::uint32_t> prompt) {
    const std::string ring_spec =
        "nano-ring|L=" + std::to_string(in.n_layers) +
        "|H=" + std::to_string(in.hidden) +
        "|E=" + std::to_string(in.experts) +
        "|prof=" + std::string(in.profile) +
        "|dfmt=" + std::string(in.dense_fmt) +
        "|hfmt=" + std::string(in.head_fmt) +
        "|iu4a4_grp=" + std::string(in.iu4a4_group_mode) +
        "|split_kv=" + std::to_string(in.split_kv ? 1 : 0) +
        "|skip_idx=" + std::to_string(in.skip_indexer ? 1 : 0) +
        "|dsa_topk=" + std::to_string(in.dsa_topk ? 1 : 0) +
        "|dsa_sel64=" + std::to_string(in.dsa_selected_64 ? 1 : 0) +
        "|moe_regw=" + std::to_string(in.moe_regw ? 1 : 0) +
        "|moe_regw_f16=" + std::to_string(in.moe_regw_fast_up16 ? 1 : 0) +
        "|moe_dedup256_t16=" + std::to_string(in.moe_dedup256_t16 ? 1 : 0) +
        "|mtp=" + std::to_string(in.use_mtp ? 1 : 0) +
        "|W=" + std::to_string(in.window) +
        "|P=" + std::to_string(prompt.size()) +
        "|seq=" + std::to_string(in.seq);
    return ring_fnv(ring_fnv(14695981039346656037ULL, ring_spec), prompt);
}

} // namespace strix::nemochonk::nano_launch
