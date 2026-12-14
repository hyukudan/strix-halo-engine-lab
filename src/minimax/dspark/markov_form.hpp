#pragma once
// The DSpark Markov chain form and its candidate-set settings, resolved once for every MiniMax entry point (the rank CLI
// and the pair server). Host only, no HIP. resolve_markov() takes the caller's lookup (tests); process_markov() reads the
// process lever values at their registered read sites.
//
// Forms (drafter numerics; they change which tokens are proposed, never the target's verified output):
//   full: 7 x (one scan of this rank's half of W2 + one 8-byte candidate exchange) per drafted block (the former form);
//   cand: CandMarkov (markov_cand.hpp): top-C of each half + the |H| high-norm W2 rows, ONE payload exchange per block,
//         the chain on the device. Defaults C 4096 / |H| 8192 (offline: 0 acceptance changes on 1857 anchors);
//   ab:   rank CLI only, alternates full and cand per spec session (in-load ABA).
// STRIX_MM_MARKOV unset: cand, or full under the baseline master (the mm_defaults table exports the same values).
#include "strix/levers.hpp"

#include <charconv>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>

namespace strix::minimax::dspark {

enum class MarkovForm : std::uint8_t { full, cand, ab };

struct MarkovConfig {
    MarkovForm form = MarkovForm::cand;
    unsigned candidates = 4096;   // C: top-C per vocabulary half and block row (STRIX_MM_MARKOV_C)
    unsigned high_norm = 8192;    // |H|: rows of largest W2 norm (STRIX_MM_MARKOV_H)
    bool device_exchange = true;  // STRIX_MM_MARKOV_XCHG=device (default) | host (64 KiB control chunks)
    bool check = true;            // STRIX_MM_MARKOV_CHECK=0 skips the cross-rank chain hash
};

inline constexpr unsigned kMarkovSetLimit = 1U << 20U;

[[nodiscard]] inline unsigned parse_markov_count(const char* name, const char* value, unsigned fallback) {
    if (value == nullptr || *value == '\0') return fallback;
    const std::string_view text(value);
    unsigned out = 0;
    const auto parsed = std::from_chars(text.data(), text.data() + text.size(), out);
    if (parsed.ec != std::errc{} || parsed.ptr != text.data() + text.size() || out == 0U || out > kMarkovSetLimit)
        throw std::invalid_argument(std::string(name) + " must be a positive integer up to 1048576");
    return out;
}

[[nodiscard]] inline const char* markov_form_name(MarkovForm form) noexcept {
    return form == MarkovForm::full ? "full" : form == MarkovForm::cand ? "cand" : "ab";
}

// env: const char*(const char* name), nullptr when unset. allow_ab: the rank CLI's in-load alternation.
template <class Env>
[[nodiscard]] MarkovConfig resolve_markov(Env env, bool baseline, bool allow_ab) {
    MarkovConfig c;
    const char* form = env("STRIX_MM_MARKOV");
    const std::string_view f = form != nullptr && *form != '\0' ? std::string_view(form) : (baseline ? "full" : "cand");
    if (f == "full") c.form = MarkovForm::full;
    else if (f == "cand") c.form = MarkovForm::cand;
    else if (f == "ab" && allow_ab) c.form = MarkovForm::ab;
    else throw std::invalid_argument(allow_ab ? "STRIX_MM_MARKOV must be full, cand or ab" : "STRIX_MM_MARKOV must be full or cand");
    c.candidates = parse_markov_count("STRIX_MM_MARKOV_C", env("STRIX_MM_MARKOV_C"), c.candidates);
    c.high_norm = parse_markov_count("STRIX_MM_MARKOV_H", env("STRIX_MM_MARKOV_H"), c.high_norm);
    const char* xchg = env("STRIX_MM_MARKOV_XCHG");
    const std::string_view x = xchg != nullptr && *xchg != '\0' ? std::string_view(xchg) : "device";
    if (x != "device" && x != "host") throw std::invalid_argument("STRIX_MM_MARKOV_XCHG must be device or host");
    c.device_exchange = x == "device";
    const char* check = env("STRIX_MM_MARKOV_CHECK");
    c.check = check == nullptr || check[0] != '0';
    return c;
}

// The process values of the five switches (startup reads, after the mm_defaults table exported its values).
[[nodiscard]] inline MarkovConfig process_markov(bool baseline, bool allow_ab) {
    const char* const form = ::strix::levers::raw("STRIX_MM_MARKOV");
    const char* const candidates = ::strix::levers::raw("STRIX_MM_MARKOV_C");
    const char* const high_norm = ::strix::levers::raw("STRIX_MM_MARKOV_H");
    const char* const exchange = ::strix::levers::raw("STRIX_MM_MARKOV_XCHG");
    const char* const check = ::strix::levers::raw("STRIX_MM_MARKOV_CHECK");
    return resolve_markov([&](const char* name) -> const char* {
        const std::string_view n(name);
        return n == "STRIX_MM_MARKOV" ? form : n == "STRIX_MM_MARKOV_C" ? candidates : n == "STRIX_MM_MARKOV_H" ? high_norm :
               n == "STRIX_MM_MARKOV_XCHG" ? exchange : n == "STRIX_MM_MARKOV_CHECK" ? check : nullptr;
    }, baseline, allow_ab);
}

// The pair's startup agreement word for the served chain: both ranks must run the same form with the same exchange
// shape, or a drafted block would pair one rank's payload exchange with the other's 8-byte step exchanges. Exact
// encoding (C, |H| <= 2^20 use 21 bits): word 0 = cand bit 31 | device-exchange bit 30 | check bit 29 | C; word 1 = |H|.
// The full chain is {0, 0}: its exchanges do not depend on C / |H| / the exchange form.
[[nodiscard]] inline std::uint32_t markov_agreement_word(const MarkovConfig& c) noexcept {
    if (c.form != MarkovForm::cand) return 0U;
    return 0x80000000U | (c.device_exchange ? 0x40000000U : 0U) | (c.check ? 0x20000000U : 0U) |
           (c.candidates & 0x1fffffU);
}
[[nodiscard]] inline std::uint32_t markov_agreement_sets(const MarkovConfig& c) noexcept {
    return c.form == MarkovForm::cand ? c.high_norm : 0U;
}

// FNV-1a 64 over drafted ids: the served cross-rank chain check (one 8-byte exchange per draft call).
inline constexpr std::uint64_t kChainHashSeed = 14695981039346656037ULL;
[[nodiscard]] inline std::uint64_t chain_hash(std::uint64_t h, std::span<const std::uint32_t> ids) noexcept {
    for (const auto id : ids) h = (h ^ id) * 1099511628211ULL;
    return h;
}

}  // namespace strix::minimax::dspark
