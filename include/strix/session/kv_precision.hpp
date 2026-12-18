#pragma once
// KV precision toggle shared by every engine: one CLI option `--kv native|fp32|fp16|bf16|fp8|int8|int4|nvfp4|k8v4|nvfp4-rne` and one
// serve-config key `kv = "..."` (kServeConfigOption expands the key to the same flag, so the binary's parser sees one spelling).
//
// Resolution (resolve()):
//   exact / fast / quality   the model's native KV precision (Caps::native).
//   turbo                    fp8 when the engine has an fp8 KV path, else the native precision with a note saying so
//                            (TierDefault::eight_bit_if_supported: fp8, else the engine's int8 form, else native).
//   explicit --kv X          wins over non-exact tier defaults. EXACT requires the engine's native KV.
//                            Refusals include a receipt for the effective tier and its native KV.
//   unsupported X            refused by name, with the precisions the engine does implement (Caps::unavailable gives the
//                            engine's own hint). Never replaced by another precision.
// No other input exists: no slot count, memory pressure or context length selects the precision, so it never switches
// silently. Every receipt prints Resolution::receipt() (text) or Resolution::json() (object); identity() ("kv=fp8") is the
// field cache keys and rank agreement carry.
//
// Precision names what the attention reads; the storage form identities are strix/kv_storage.hpp's (int8 =
// kv-int8-tok-v1, fp8 = kv-e4m3-tok-v1 unless the engine names its own form, e.g. a model-defined FP8 ring).
// Header-only, host-only.
#include "strix/attn/kv_nvfp4_rne.hpp"
#include "strix/engine_profile.hpp"
#include "strix/kv_storage.hpp"
#include "strix/lowprec/resolver.hpp"
#include "strix/serve/serve_config.hpp"

#include <array>
#include <cstdint>
#include <cstdio>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>

namespace strix::session::kv_precision {

struct RequestError : std::invalid_argument {
    using std::invalid_argument::invalid_argument;
};

// int4 / nvfp4: 4-bit KV forms (strix/attn/cache_shadow.hpp kv-shadow-i4g16-v1 and kv-nvfp4-g16-row-pow2-v1).
enum class Precision : std::uint8_t { fp32 = 0, fp16 = 1, bf16 = 2, fp8 = 3, int8 = 4, int4 = 5, nvfp4 = 6, k8v4 = 7, nvfp4_rne = 8 };
inline constexpr std::array<std::string_view, 9> kWords{"fp32", "fp16", "bf16", "fp8", "int8", "int4", "nvfp4", "k8v4", "nvfp4-rne"};
inline constexpr std::string_view kOption = "--kv";
inline constexpr serve::config_file::Option kServeConfigOption{"kv", "--kv", serve::config_file::Kind::value};

[[nodiscard]] constexpr std::string_view word(Precision p) noexcept { return kWords[static_cast<std::size_t>(p)]; }
[[nodiscard]] constexpr unsigned bit(Precision p) noexcept { return 1U << static_cast<unsigned>(p); }

// The KV word of a value; `native` is handled by the request (Request::native).
[[nodiscard]] constexpr std::optional<Precision> parse(std::string_view value) noexcept {
    for (std::size_t i = 0; i < kWords.size(); ++i)
        if (kWords[i] == value) return static_cast<Precision>(i);
    return std::nullopt;
}

// Default storage form identity of a precision (receipt only; an engine with its own form names it in Caps).
[[nodiscard]] constexpr std::string_view default_form(Precision p) noexcept {
    switch (p) {
        case Precision::fp32: return "f32";
        case Precision::fp16: return "f16";
        case Precision::bf16: return kv::name(kv::Form::bf16);
        case Precision::fp8: return kv::name(kv::Form::e4m3_token);
        case Precision::int8: return kv::name(kv::Form::int8_token);
        case Precision::int4: return "kv-shadow-i4g16-v1";
        case Precision::nvfp4: return kv::name(kv::Form::nvfp4_g16_row);
        case Precision::k8v4: return "kv-shadow-k8v4g16-v1";
        case Precision::nvfp4_rne: return attn::kv_nvfp4::rne_name;
    }
    return "?";
}

// What one engine (backend + model family) implements. The native precision is the model's; `supported` lists the
// other precisions this build has KV writers and readers for (the native one is always supported).
struct Caps {
    std::string_view engine;                 // refusal / receipt name, e.g. "qwen-hip"
    Precision native = Precision::bf16;
    unsigned supported = 0;                  // mask of bit(Precision) beyond the native one
    std::string_view native_form{};          // form identity of the native KV (empty: default_form(native))
    std::string_view fp8_form{};             // form identity of the fp8 path (empty: kv-e4m3-tok-v1)
    std::string_view unavailable{};          // engine hint appended to a refusal / turbo note (e.g. "use --kv int8")
    std::string_view int8_form{};            // form identity of the int8 path (empty: kv-int8-tok-v1)
    [[nodiscard]] constexpr bool supports(Precision p) const noexcept { return p == native || (supported & bit(p)) != 0U; }
    [[nodiscard]] constexpr std::string_view form(Precision p) const noexcept {
        if (p == native && !native_form.empty()) return native_form;
        if (p == Precision::fp8 && !fp8_form.empty()) return fp8_form;
        if (p == Precision::int8 && !int8_form.empty()) return int8_form;
        return default_form(p);
    }
    [[nodiscard]] std::string supported_text() const {
        std::string out;
        for (std::size_t i = 0; i < kWords.size(); ++i)
            if (supports(static_cast<Precision>(i))) out += (out.empty() ? "" : "|") + std::string(kWords[i]);
        return out;
    }
};

// What the command line (or the serve-config key, expanded to the same flag) asked for.
// Writer variant words: a --kv word that keeps a precision's storage layout and reader but names another writer / form
// identity. The engine table (session/kv_form_matrix.hpp kVariants, resolve_variant) admits or refuses each word.
struct VariantWord {
    std::string_view word;
    Precision precision;
};
inline constexpr std::array<VariantWord, 3> kVariantWords{{
    {"nvfp4-recip", Precision::nvfp4},
    {"nvfp4-mae-v1", Precision::nvfp4},
    {"fp8-e4m3", Precision::fp8},
}};

struct Request {
    std::optional<Precision> value;  // explicit precision
    bool native = false;             // explicit `--kv native`
    std::string spelling;            // the option that set it ("--kv", or an engine's legacy spelling)
    std::string variant;             // a kVariantWords word (value is its precision); empty for a plain precision
    [[nodiscard]] bool given() const noexcept { return value.has_value() || native; }
};

// Records one value. Throws on an unknown word or a second setting (two spellings of one setting included).
inline void set(Request& r, std::string_view value, std::string_view spelling = kOption) {
    if (r.given())
        throw RequestError(std::string(spelling) + ": the KV precision is already set by " + r.spelling);
    if (value == "native") r.native = true;
    else if (const auto p = parse(value)) r.value = *p;
    else {
        for (const auto& v : kVariantWords)
            if (v.word == value) {
                r.value = v.precision;
                r.variant = std::string(v.word);
                r.spelling = std::string(spelling);
                return;
            }
        throw RequestError(std::string(spelling) + " expects native|fp32|fp16|bf16|fp8|int8|int4|nvfp4|k8v4|nvfp4-rne|"
                           "nvfp4-recip|nvfp4-mae-v1|fp8-e4m3 (got '" + std::string(value) + "')");
    }
    r.spelling = std::string(spelling);
}

// Use the caller's argument reader so an operand that happens to spell --kv stays an operand.
template <class Next>
inline bool take(std::string_view arg, const Next& next, Request& r) {
    if (arg == kOption) {
        set(r, next());
        return true;
    }
    if (arg.starts_with("--kv=")) {
        set(r, arg.substr(kOption.size() + 1U));
        return true;
    }
    return false;
}

// `--kv VALUE` or `--kv=VALUE` at argv[i]: consumes it (advancing i over the value) and returns true.
inline bool take(int argc, const char* const* argv, int& i, Request& r) {
    return take(std::string_view(argv[i]), [&] {
        if (i + 1 >= argc) throw RequestError("--kv requires a value (native|fp32|fp16|bf16|fp8|int8|int4|nvfp4|k8v4|nvfp4-rne)");
        return argv[++i];
    }, r);
}

// Removes every --kv option from argv in place (argc shrinks; argv[argc] stays nullptr when it was), for an engine whose
// own parser runs afterwards. Stops at "--" (the arguments after it are not this binary's).
inline Request extract(int& argc, char** argv) {
    Request r;
    int out = 1;
    for (int i = 1; i < argc; ++i) {
        if (std::string_view(argv[i]) == "--") {
            while (i < argc) argv[out++] = argv[i++];
            break;
        }
        if (take(argc, argv, i, r)) continue;
        argv[out++] = argv[i];
    }
    if (out < argc) argv[out] = nullptr;
    argc = out;
    return r;
}

// The last tier word of a legacy main. A bare --profile can be a timing switch.
inline profile::Name scan_tier(int argc, const char* const* argv) {
    auto tier = profile::Name::standard;
    for (int i = 1; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        if (arg == "--") break;
        if (arg == "--profile" && i + 1 < argc && profile::is_name(argv[i + 1]))
            tier = profile::parse(argv[++i]);
        else if (arg.starts_with("--profile=") && profile::is_name(arg.substr(10U)))
            tier = profile::parse(arg.substr(10U));
    }
    return tier;
}

// lever: an engine's per-phase lever (its profile cell or its own option) selected the precision; the engine reports it.
// fast_tier: an engine's FAST default whose 8-bit form holds a FAST gate v2 receipt (named by the engine profile).
enum class Source : std::uint8_t { native = 0, tier = 1, explicit_option = 2, lever = 3, fast_tier = 4, capacity = 5, preset = 6 };
[[nodiscard]] constexpr std::string_view source_name(Source s) noexcept {
    switch (s) {
        case Source::native: return "native";
        case Source::tier: return "turbo-default";
        case Source::explicit_option: return "explicit";
        case Source::lever: return "lever";
        case Source::fast_tier: return "fast-default";
        case Source::capacity: return "resident-capacity";
        case Source::preset: return "model-preset";
    }
    return "?";
}

struct Resolution {
    std::string engine;
    profile::Name tier = profile::Name::standard;
    Precision precision = Precision::bf16;
    Precision native = Precision::bf16;
    Source source = Source::native;
    std::string form;   // storage form identity of `precision`
    std::string note;   // capability or per-phase detail
    [[nodiscard]] bool changes_output() const noexcept { return precision != native; }
    [[nodiscard]] std::string_view word() const noexcept { return kv_precision::word(precision); }
    [[nodiscard]] const char* tier_word() const noexcept {
        return tier == profile::Name::standard ? "exact" : profile::name(tier);
    }
    // Cache-key / rank-agreement field.
    [[nodiscard]] std::string identity() const {
        std::string out = "kv=" + std::string(word());
        // Writer variants share a precision word: their form identity enters the cache key (kv_form_matrix kVariants).
        if (form == kv::name(kv::Form::nvfp4_g16_paged) || form == kv::kNvfp4PagedRecipName ||
            form == kv::kFp8UnitName)
            out += "@" + form;
        return out;
    }
    // One receipt line: "kv=fp8 native=bf16 source=turbo-default form=kv-e4m3-tok-v1 tier=turbo[ note=...]".
    [[nodiscard]] std::string receipt() const {
        std::string out = identity() + " native=" + std::string(kv_precision::word(native)) + " source=" +
                          std::string(source_name(source)) + " form=" + form + " tier=" + tier_word();
        if (!note.empty()) out += " note=\"" + note + "\"";
        return out;
    }
    [[nodiscard]] std::string json() const {
        std::string out = "{\"precision\":" + profile::json_string(word()) + ",\"native\":" +
                          profile::json_string(kv_precision::word(native)) + ",\"source\":" +
                          profile::json_string(source_name(source)) + ",\"form\":" + profile::json_string(form) +
                          ",\"tier\":" + profile::json_string(tier_word()) +
                          ",\"changes_output\":" + (changes_output() ? "true" : "false");
        if (!note.empty()) out += ",\"note\":" + profile::json_string(note);
        return out + "}";
    }
};

// fp8_if_supported: turbo reads fp8 when the engine has it, else native with a note. eight_bit_if_supported: turbo reads
// the backend's 8-bit KV form, fp8 first, else int8 (a backend without FP8, e.g. gfx1151), else native with a note; an
// engine opts in once its int8 form holds a TURBO gate receipt. resolved_by_levers: the engine's lever table decides.
enum class TierDefault { fp8_if_supported, resolved_by_levers, eight_bit_if_supported };

// Shared binding for engines whose cache form is selected by a profile lever.
// The adapter supplies candidates admitted for its geometry, compiled bodies
// and complete-workload regime. A fixed image is resolved before state creation.
using ReadCandidate = lowprec::Candidate<lowprec::KvQReadContract>;
using ReadResolution = lowprec::Resolution<lowprec::KvQReadContract>;

[[nodiscard]] inline ReadResolution resolve_read(profile::Name tier, lowprec::DeviceCaps device,
                                                const ReadCandidate& reference,
                                                std::span<const ReadCandidate> candidates,
                                                const ReadCandidate* fixed_image = nullptr) noexcept {
    using lowprec::Tier;
    const auto resolved_tier = tier == profile::Name::turbo ? Tier::turbo :
                               tier == profile::Name::fast ? Tier::fast : Tier::exact;
    if (fixed_image) return lowprec::resolve_required(device, resolved_tier, reference, *fixed_image);
    return lowprec::resolve(device, resolved_tier, reference, candidates);
}

[[nodiscard]] constexpr std::string_view read_body_name(lowprec::Body body) noexcept {
    switch (body) {
        case lowprec::Body::native: return "native";
        case lowprec::Body::reference: return "reference";
        case lowprec::Body::dequant_bf16: return "dequant_bf16";
        case lowprec::Body::unavailable: return "unavailable";
    }
    return "unavailable";
}

[[nodiscard]] inline std::string read_receipt(const ReadResolution& read, kv::Form keys, kv::Form values,
                                             std::uint64_t bytes, std::uint64_t context, unsigned slots,
                                             std::string_view reason = {}, std::string_view schedule = {}) {
    return "strix-kv: {\"keys\":" + profile::json_string(kv::name(keys)) +
           ",\"values\":" + profile::json_string(kv::name(values)) +
           ",\"identity\":" + profile::json_string(read.identity()) +
           ",\"body\":" + profile::json_string(read_body_name(read.body)) +
           ",\"schedule\":" + profile::json_string(schedule) +
           ",\"bytes\":" + std::to_string(bytes) + ",\"context\":" + std::to_string(context) +
           ",\"slots\":" + std::to_string(slots) + ",\"reason\":" + profile::json_string(reason) + "}";
}

// Throws RequestError naming the engine, the request and what the engine implements.
inline Resolution resolve(profile::Name tier, const Request& request, const Caps& caps,
                          TierDefault policy = TierDefault::fp8_if_supported) {
    Resolution r;
    r.engine = std::string(caps.engine);
    r.tier = tier;
    r.native = caps.native;
    r.precision = caps.native;
    r.form = std::string(caps.form(caps.native));
    if (request.value) {
        const Precision want = *request.value;
        if (!caps.supports(want)) {
            std::string message = std::string(caps.engine) + ": " + request.spelling + " " +
                                  std::string(kv_precision::word(want)) + " refused: this engine has no " +
                                  std::string(kv_precision::word(want)) + " KV path (supported: " + caps.supported_text() +
                                  "; native " + std::string(kv_precision::word(caps.native)) + ")";
            if (!caps.unavailable.empty()) message += "; " + std::string(caps.unavailable);
            throw RequestError(message + "; strix-kv: " + r.json());
        }
        if (profile::arithmetic_base(tier) == profile::Name::standard && want != caps.native)
            throw RequestError(r.engine + ": " + request.spelling + " " +
                                        std::string(kv_precision::word(want)) +
                                        " refused: exact requires native KV; strix-kv: " + r.json());
        r.precision = want;
        r.source = Source::explicit_option;
    } else if (!request.native && tier == profile::Name::turbo && policy != TierDefault::resolved_by_levers) {
        if (caps.supports(Precision::fp8)) {
            r.precision = Precision::fp8;
            r.source = caps.native == Precision::fp8 ? Source::native : Source::tier;
        } else if (policy == TierDefault::eight_bit_if_supported && caps.supports(Precision::int8)) {
            r.precision = Precision::int8;
            r.source = caps.native == Precision::int8 ? Source::native : Source::tier;
        } else {
            r.note = "turbo default fp8 unavailable on this engine: native kept";
            if (!caps.unavailable.empty()) r.note += " (" + std::string(caps.unavailable) + ")";
        }
    }
    if (r.changes_output()) r.form = std::string(caps.form(r.precision));
    return r;
}

// A tier default (Source::tier) never makes a run fail: a route the 8-bit form does not reach keeps the native KV, and
// the receipt says why ("turbo int8 declined: <reason>"). An explicit request is never declined (the engine refuses it).
// Returns whether the resolution changed.
inline bool decline_tier_default(Resolution& r, std::string_view reason, const Caps& caps) {
    if (r.source != Source::tier || r.precision == r.native || reason.empty()) return false;
    const auto declined = kv_precision::word(r.precision);
    r.precision = r.native;
    r.source = Source::native;
    r.form = std::string(caps.form(r.native));
    if (!r.note.empty()) r.note += "; ";
    r.note += "turbo " + std::string(declined) + " declined: " + std::string(reason);
    return true;
}

// The receipt line every engine prints once per run: "strix-kv: {json}".
[[nodiscard]] inline std::string receipt_line(const Resolution& r) { return "strix-kv: " + r.json(); }

inline void emit_receipt(const Resolution& r, std::FILE* receipt = stderr) {
    std::fprintf(receipt, "%s\n%s\n", r.receipt().c_str(), receipt_line(r).c_str());
    std::fflush(receipt);
}

}  // namespace strix::session::kv_precision
