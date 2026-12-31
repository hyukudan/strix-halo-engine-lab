#pragma once

// HIP TUs: the runtime header must precede the std headers so <cstring> etc. get device overloads.

#include <cerrno>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

// The one place that reads switches, numbers and choices from the environment. Unset and empty always mean "use the
// default"; a number, byte count or choice that is set but not understood throws std::invalid_argument naming the
// variable instead of being silently read as some default (N=12x, MODE=Fast).
namespace strix {

namespace envcfg {

// For policies that have their own receipts (or none). Keep unset and empty
// distinct and leave caching to the caller.
inline const char* lookup_unrecorded(const char* name) noexcept {
#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable : 4996)
#endif
    return std::getenv(name);
#ifdef _MSC_VER
#pragma warning(pop)
#endif
}

}  // namespace envcfg

// Most flags compare the entire value. Some legacy readers compare only byte 0;
// keep that choice explicit ("0tail" and "1tail" otherwise change meaning).
enum class EnvFlagMatch { exact, first_character };

namespace detail {
inline bool env_flag_matches(const char* value, const char* flag, EnvFlagMatch match) {
    return value && (match == EnvFlagMatch::first_character ? value[0] == flag[0] : std::strcmp(value, flag) == 0);
}
[[noreturn]] inline void env_reject(const char* name, const char* value, const std::string& why) {
    throw std::invalid_argument(std::string(name) + "=" + value + ": " + why);
}
}  // namespace detail

// Unset and empty are ON; only "0" (or a leading '0' when selected) disables.
inline bool env_flag_default_on(const char* name, EnvFlagMatch match = EnvFlagMatch::exact) {
    return !detail::env_flag_matches(envcfg::lookup_unrecorded(name), "0", match);
}

// Unset and empty are OFF; only "1" (or a leading '1' when selected) enables.
inline bool env_flag_default_off(const char* name, EnvFlagMatch match = EnvFlagMatch::exact) {
    return detail::env_flag_matches(envcfg::lookup_unrecorded(name), "1", match);
}

// A number in [lo, hi]; unset or empty gives `fallback` (not range checked: a default may be a sentinel). Integers
// are decimal (no octal or hex surprises), floating point anything strtold reads; the whole value must parse.
template <class T>
T env_number(const char* name, T fallback, T lo = std::numeric_limits<T>::lowest(), T hi = std::numeric_limits<T>::max()) {
    static_assert(std::is_arithmetic_v<T> && !std::is_same_v<T, bool>, "env_number: arithmetic type");
    const char* value = envcfg::lookup_unrecorded(name);
    if (value == nullptr || value[0] == '\0') return fallback;
    if (std::isspace(static_cast<unsigned char>(value[0]))) detail::env_reject(name, value, "leading space");
    const auto range = [&] { return "out of range [" + std::to_string(lo) + ", " + std::to_string(hi) + "]"; };
    char* end = nullptr;
    errno = 0;
    if constexpr (std::is_floating_point_v<T>) {
        const long double v = std::strtold(value, &end);
        if (end == value || *end != '\0' || !std::isfinite(v)) detail::env_reject(name, value, "not a number");
        if (v < static_cast<long double>(lo) || v > static_cast<long double>(hi)) detail::env_reject(name, value, range());
        return static_cast<T>(v);
    } else if constexpr (std::is_signed_v<T>) {
        const long long v = std::strtoll(value, &end, 10);
        if (end == value || *end != '\0' || errno == ERANGE) detail::env_reject(name, value, "not an integer");
        if (v < static_cast<long long>(lo) || v > static_cast<long long>(hi)) detail::env_reject(name, value, range());
        return static_cast<T>(v);
    } else {
        if (value[0] == '-') detail::env_reject(name, value, "negative");
        const unsigned long long v = std::strtoull(value, &end, 10);
        if (end == value || *end != '\0' || errno == ERANGE) detail::env_reject(name, value, "not an integer");
        if (v < static_cast<unsigned long long>(lo) || v > static_cast<unsigned long long>(hi))
            detail::env_reject(name, value, range());
        return static_cast<T>(v);
    }
}

// A byte count: a decimal integer with an optional binary suffix K, M, G or T (also KB / KiB ...), in [lo, hi].
inline std::uint64_t env_bytes(const char* name, std::uint64_t fallback, std::uint64_t lo = 0,
                               std::uint64_t hi = std::numeric_limits<std::uint64_t>::max()) {
    const char* value = envcfg::lookup_unrecorded(name);
    if (value == nullptr || value[0] == '\0') return fallback;
    if (value[0] == '-' || std::isspace(static_cast<unsigned char>(value[0]))) detail::env_reject(name, value, "not a byte count");
    char* end = nullptr;
    errno = 0;
    const unsigned long long v = std::strtoull(value, &end, 10);
    if (end == value || errno == ERANGE) detail::env_reject(name, value, "not a byte count");
    unsigned shift = 0;
    switch (*end) {
    case '\0': break;
    case 'k': case 'K': shift = 10; ++end; break;
    case 'm': case 'M': shift = 20; ++end; break;
    case 'g': case 'G': shift = 30; ++end; break;
    case 't': case 'T': shift = 40; ++end; break;
    default: detail::env_reject(name, value, "not a byte count");
    }
    if (shift != 0U && (std::strcmp(end, "iB") == 0 || std::strcmp(end, "B") == 0)) end += std::strlen(end);
    if (*end != '\0') detail::env_reject(name, value, "not a byte count");
    if (shift != 0U && v > (std::numeric_limits<std::uint64_t>::max() >> shift)) detail::env_reject(name, value, "too large");
    const std::uint64_t bytes = static_cast<std::uint64_t>(v) << shift;
    if (bytes < lo || bytes > hi)
        detail::env_reject(name, value, "out of range [" + std::to_string(lo) + ", " + std::to_string(hi) + "] bytes");
    return bytes;
}

// The index of the value among `choices` (exact, case-sensitive); unset or empty gives `fallback`.
inline std::size_t env_choice(const char* name, std::size_t fallback, std::initializer_list<const char*> choices) {
    const char* value = envcfg::lookup_unrecorded(name);
    if (value == nullptr || value[0] == '\0') return fallback;
    std::size_t index = 0;
    std::string allowed;
    for (const char* choice : choices) {
        if (std::strcmp(value, choice) == 0) return index;
        allowed += (index++ == 0 ? "" : ", ") + std::string(choice);
    }
    detail::env_reject(name, value, "expected one of " + allowed);
}


// Cached, registered environment reads (R2-15). Call sites keep the result in a
// function-local `static const` so the process environment is scanned once per
// switch; every read is recorded so --print-effective-config can list the
// switches the run actually consulted and the value each one resolved to.
namespace envcfg {

struct Entry {
    std::string name;
    std::string value;  // resolved value as text ("1"/"0" for flags)
    bool set = false;   // variable present in the environment
};

inline std::mutex& registry_mutex() { static std::mutex m; return m; }
inline std::vector<Entry>& registry_entries() { static std::vector<Entry> v; return v; }
// Values a defaults applier exported into this process's environment (name -> value). A later read that sees the
// same value is that default, not a user setting: the effective config and the receipts' "set" list stay what the
// user asked for (a FAST arm reading an exported default must not differ from an exact run that never read it).
inline std::map<std::string, std::string>& exported_defaults() { static std::map<std::string, std::string> m; return m; }
inline bool user_set(const std::string& name, const char* raw) {  // registry_mutex held
    if (raw == nullptr) return false;
    const auto it = exported_defaults().find(name);
    return it == exported_defaults().end() || it->second != raw;
}

inline void record(const char* name, const char* raw, std::string resolved) {
    std::lock_guard<std::mutex> lock(registry_mutex());
    for (auto& e : registry_entries())
        if (e.name == name) { e.value = std::move(resolved); e.set = user_set(e.name, raw); return; }
    registry_entries().push_back(Entry{name, std::move(resolved), user_set(name, raw)});
}

// A defaults applier exported `value` for `name` (the user had not set it): later reads of that value record as default.
inline void note_default_export(const char* name, const char* value) {
    std::lock_guard<std::mutex> lock(registry_mutex());
    exported_defaults()[name] = value;
    for (auto& e : registry_entries())
        if (e.name == name && e.set) e.set = user_set(e.name, value);
}

// Snapshot of every switch read so far, in first-read order.
inline std::vector<Entry> registered() {
    std::lock_guard<std::mutex> lock(registry_mutex());
    return registry_entries();
}

// Line form for --print-effective-config: "env NAME VALUE (set|default)" per
// switch read so far, in first-read order.
inline std::string describe() {
    std::string out;
    for (const auto& e : registered())
        out += "env " + e.name + " " + e.value + (e.set ? " (set)\n" : " (default)\n");
    return out;
}

inline int boolean_value(const char* raw) {
    if (!raw || !*raw) return -1;
    const auto ieq = [](const char* a, const char* b) noexcept {
        while (*a != '\0' && *b != '\0') {
            unsigned char ca = static_cast<unsigned char>(*a);
            if (ca >= 'A' && ca <= 'Z') ca = static_cast<unsigned char>(ca - 'A' + 'a');
            if (ca != static_cast<unsigned char>(*b)) return false;
            ++a;
            ++b;
        }
        return *a == '\0' && *b == '\0';
    };
    if (ieq(raw, "1") || ieq(raw, "true") || ieq(raw, "on") || ieq(raw, "yes")) return true;
    if (ieq(raw, "0") || ieq(raw, "false") || ieq(raw, "off") || ieq(raw, "no")) return false;
    return -1;
}

// Preserve numeric prefix matching and legacy fallback for unrecognized values.
inline bool parse_flag(const char* raw, bool default_on, EnvFlagMatch match = EnvFlagMatch::first_character) {
    const int value = boolean_value(raw);
    if (value >= 0) return value != 0;
    return default_on ? !detail::env_flag_matches(raw, "0", match) : detail::env_flag_matches(raw, "1", match);
}

inline bool flag(const char* name, bool default_on, EnvFlagMatch match = EnvFlagMatch::first_character) {
    const char* raw = envcfg::lookup_unrecorded(name);
    const bool on = parse_flag(raw, default_on, match);
    record(name, raw, on ? "1" : "0");
    return on;
}

inline bool act_q8_1_t8_pair_scales() {
    static const bool enabled = flag("STRIX_ACT_Q8_1_T8_PAIR_SCALES", false);
    return enabled;
}

inline bool attn_alpha_skip() {
    static const bool enabled = flag("STRIX_ATTN_ALPHA_SKIP", false);
    return enabled;
}

inline bool attn_split_merge_share() {
    static const bool enabled = flag("STRIX_ATTN_SPLIT_MERGE_SHARE", false);
    return enabled;
}

inline bool nano_dsa_selected_64(bool default_on = false) {
    return envcfg::flag("STRIX_NANO_DSA_SELECTED_64", default_on, EnvFlagMatch::exact);
}

inline bool nano_ep2_graph_t8() {
    return flag("STRIX_NANO_EP2_GRAPH_T8", true);
}

inline bool nano_hc_x16_deferred() {
    static const bool enabled = flag("STRIX_NANO_HC_X16_DEFERRED", false, EnvFlagMatch::exact);
    return enabled;
}

inline bool moe_b17_up_readahead() {
    static const bool enabled = envcfg::flag("STRIX_MOE_B17_UP_READAHEAD", false, EnvFlagMatch::exact);
    return enabled;
}

inline bool moe_b17_w1_transpose() {
    static const bool enabled = envcfg::flag("STRIX_MOE_B17_W1_TRANSPOSE", false, EnvFlagMatch::exact);
    return enabled;
}

inline bool nano_t16_q8_1(bool default_on = false) {
    return flag("STRIX_NANO_T16_Q8_1", default_on, EnvFlagMatch::exact);
}

inline bool nano_pf_side_overlap() {
    constexpr auto name = "STRIX_NANO_PF_SIDE_OVERLAP";
    const char* raw = lookup_unrecorded(name);
    const bool on = detail::env_flag_matches(raw, "1", EnvFlagMatch::exact);
    // Avoid allocating a registry entry on the disabled path.
    if (on) record(name, raw, "1");
    return on;
}

inline bool nano_shortcut_overlap() {
    constexpr auto name = "STRIX_NANO_SHORTCUT_OVERLAP";
    const char* raw = lookup_unrecorded(name);
    const bool on = detail::env_flag_matches(raw, "1", EnvFlagMatch::exact);
    record(name, raw, on ? "1" : "0");
    return on;
}

inline bool nano_w2_nz_list() {
    return flag("STRIX_NANO_W2_NZ_LIST", false, EnvFlagMatch::exact);
}

inline bool nano_http_k1(bool default_on = false) {
    return flag("STRIX_NANO_HTTP_K1", default_on, EnvFlagMatch::exact);
}

inline bool nano_copy15_graph() {
    return envcfg::flag("STRIX_NANO_COPY15_GRAPH", false, EnvFlagMatch::exact);
}
inline bool nano_copy15_pool() {
    return envcfg::flag("STRIX_NANO_COPY15_POOL", false, EnvFlagMatch::exact);
}
inline bool nano_copy_views() {
    return envcfg::flag("STRIX_NANO_COPY_VIEWS", false, EnvFlagMatch::exact);
}
inline bool nano_copy15() {
    return envcfg::flag("STRIX_NANO_COPY15", false, EnvFlagMatch::exact);
}

inline bool nano_copy_ngram(unsigned depth = 1U) {
    return flag("STRIX_NANO_COPY_NGRAM", depth >= 1U);
}

inline bool nano_gdp_decode_ring() {
    return flag("STRIX_NANO_GDP_DECODE_RING", false);
}

inline bool nano_gdp_decode_wave_norm() {
    return flag("STRIX_NANO_GDP_DECODE_WAVE_NORM", false);
}

inline bool nano_gdp6_epilogue(bool default_on = false) {
    return envcfg::flag("STRIX_NANO_GDP6_EPILOGUE", default_on);
}

inline bool nano_gdp_fused() {
    return flag("STRIX_NANO_GDP_FUSED", false);
}

inline bool nano_gdp_fuse_verify() {
    return flag("STRIX_NANO_GDP_FUSE_VERIFY", true);
}

inline bool flash_w2_pair_sparse() {
    return flag("STRIX_FLASH_W2_PAIR_SPARSE", false);
}

inline bool nano_w2_pair_sparse() {
#if defined(__HIPCC__) || (defined(__CUDACC__) && !defined(__HIPCC__))
    constexpr bool default_on = true;
#else
    constexpr bool default_on = false;
#endif
    return flag("STRIX_NANO_W2_PAIR_SPARSE", default_on);
}

inline bool nano_union_cap() {
    return flag("STRIX_NANO_UNION_CAP", false, EnvFlagMatch::exact);
}

inline bool nano_ep2_route_filter() {
    return flag("STRIX_NANO_EP2_ROUTE_FILTER", false);
}

// Strict boolean switch: parses 1/true/on/yes and 0/false/off/no (ASCII case-insensitive),
// returns `default_value` when unset or empty, and throws std::invalid_argument on unknown values.
inline bool parse_strict_flag(const char* name, const char* raw, bool default_value) {
    if (raw == nullptr || raw[0] == '\0') return default_value;
    const int value = boolean_value(raw);
    if (value >= 0) return value != 0;
    detail::env_reject(name, raw, "expected boolean (1/0/true/false/on/off/yes/no)");
}

inline bool strict_flag(const char* name, bool default_value) {
    const char* raw = envcfg::lookup_unrecorded(name);
    const bool on = parse_strict_flag(name, raw, default_value);
    record(name, raw, on ? "1" : "0");
    return on;
}

inline bool nano_verify_split_kv() {
    return envcfg::flag("STRIX_NANO_VERIFY_SPLIT_KV", false, EnvFlagMatch::exact);
}

inline bool nano_gdp_beta_alpha_a4(bool default_on = false) {
    return envcfg::flag("STRIX_NANO_GDP_BETA_ALPHA_A4", default_on, EnvFlagMatch::exact);
}

inline bool nano_gdp6_single_a4() {
    return envcfg::flag("STRIX_NANO_GDP6_SINGLE_A4", false, EnvFlagMatch::exact);
}

// Integer switch: atoi of the value, `fallback` when unset (empty -> 0 like atoi).
inline int integer(const char* name, int fallback) {
    const char* raw = envcfg::lookup_unrecorded(name);
    const int v = raw ? std::atoi(raw) : fallback;
    record(name, raw, std::to_string(v));
    return v;
}

// Number in [lo, hi], strict (env_number: unset or empty gives `fallback`, anything else must parse whole and
// lie in range, or std::invalid_argument names the variable), recorded with the value it resolved to.
template <class T>
T number(const char* name, T fallback, T lo = std::numeric_limits<T>::lowest(), T hi = std::numeric_limits<T>::max()) {
    const T v = env_number<T>(name, fallback, lo, hi);
    record(name, envcfg::lookup_unrecorded(name), std::to_string(v));
    return v;
}

// Raw text switch (nullptr when unset), recorded for the effective config.
inline const char* text(const char* name) {
    const char* raw = envcfg::lookup_unrecorded(name);
    record(name, raw, raw ? raw : "");
    return raw;
}

// Choice switch: index of the value in `choices`, `fallback` when unset or unknown.
inline int choice(const char* name, std::initializer_list<const char*> choices, int fallback) {
    const char* raw = envcfg::lookup_unrecorded(name);
    int index = fallback, i = 0;
    if (raw)
        for (const char* c : choices) { if (std::strcmp(raw, c) == 0) { index = i; break; } ++i; }
    record(name, raw, std::to_string(index));
    return index;
}

// Experimental H3 schedules. Read once per process, with independent rollback.
inline bool h3_cuda_vae_residual_rms() {
    static const bool enabled = envcfg::flag("STRIX_H3_CUDA_VAE_RESIDUAL_RMS", false);
    return enabled;
}
inline bool h3_device_euler() {
    static const bool enabled = envcfg::flag("STRIX_H3_DEVICE_EULER", false);
    return enabled;
}
inline bool h3_graph_replay() {
    static const bool enabled = envcfg::flag("STRIX_H3_GRAPH_REPLAY", false);
    return enabled;
}
inline bool h3_direct_vt() {
    static const bool enabled = envcfg::flag("STRIX_H3_DIRECT_VT", false);
    return enabled;
}
inline bool h3_fuse_residual() {
    static const bool enabled = envcfg::flag("STRIX_H3_FUSE_RESIDUAL", false);
    return enabled;
}
inline bool h3_v_tile64() {
    static const bool enabled = envcfg::flag("STRIX_H3_V_TILE64", false);
    return enabled;
}
inline bool h3_te_expand_jit() {
    static const bool enabled = envcfg::flag("STRIX_H3_TE_EXPAND_JIT", false);
    return enabled;
}

}  // namespace envcfg
}  // namespace strix
