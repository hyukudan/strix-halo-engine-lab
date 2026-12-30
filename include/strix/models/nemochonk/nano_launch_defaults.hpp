#pragma once

#include "strix/env_flags.hpp"
#include "strix/moe/b17_tile.hpp"

#include <charconv>
#include <cstddef>
#include <cstdint>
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
    for (const char* name : {"STRIX_NANO_MOE_Q8_1", "STRIX_NANO_T8_Q8_1", "STRIX_NANO_T16_Q8_1",
                             "STRIX_NANO_MULTI_Q8_1", "STRIX_NANO_Q8_FAST", "STRIX_NANO_T16_FP8",
                             "STRIX_NANO_DENSE_IU4A4", "STRIX_NANO_FP8_FAST_ACCUM"}) {
        const char* raw = envcfg::lookup_unrecorded(name);
        if (strict_flag(name, raw, false))
            throw std::invalid_argument(std::string(name) + "=" + raw + " is disallowed under --profile exact");
    }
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

// NanoCohortBackend supports opt-in multislot K=1 (STRIX_NANO_HTTP_K1=1) via split MTP draft/verify.
inline constexpr bool http_multislot_k1_supported = true;

inline void validate_http_mtp(unsigned slots, bool has_sidecar) {
    if (slots > 1U && has_sidecar && !http_multislot_k1_supported)
        throw std::invalid_argument("Nano multislot HTTP K=1 unsupported: no device drafts and only "
                                    "one row per lane for verify/commit; use --slots 1 for MTP "
                                    "or --target-only for multislot HTTP");
}

// Discovery limits only. Validate the selected sidecar before loading the model.
constexpr bool http_mtp_eligible(std::string_view profile, unsigned slots, bool disabled, bool multislot_k1) {
    // STRIX_NANO_HTTP_K1=1 explicitly requests K=1 like CLI --mtp-draft 1.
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

} // namespace strix::nemochonk::nano_launch
