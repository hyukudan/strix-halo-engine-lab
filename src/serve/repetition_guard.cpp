#include "strix/serve/repetition_guard.hpp"

#include <algorithm>
#include <array>
#include <stdexcept>

namespace strix::serve {
namespace {
constexpr std::size_t max_period = 128;
constexpr std::size_t min_repeats = 4;
constexpr std::size_t min_coverage = 48;

// Prefer abstention on markup, code, indentation and serialized data.
// Thinking delimiters separate prose and are not themselves markup evidence.
bool structured_text(std::string_view text) noexcept {
    if (text.starts_with("    ")) return true;
    while (!text.empty()) {
        const auto pos = text.find_first_of("\"[]{}()<>;=\\`\t");
        if (text.substr(0, pos).find("\n    ") != std::string_view::npos) return true;
        if (pos == std::string_view::npos) return false;
        text.remove_prefix(pos);
        if (text.starts_with("<think>")) text.remove_prefix(7);
        else if (text.starts_with("</think>")) text.remove_prefix(8);
        else return true;
    }
    return false;
}
}  // namespace

RepetitionMode repetition_mode(std::string_view word) {
    if (word == "off") return RepetitionMode::off;
    if (word == "observe") return RepetitionMode::observe;
    throw std::invalid_argument("loop guard requires off or observe");
}

RepetitionReport observe_repetition(std::span<const std::uint32_t> committed,
                                    std::string_view text, bool structured) noexcept {
    RepetitionReport report;
    report.tokens = committed.size();
    report.excluded = structured || structured_text(text);
    if (report.excluded || committed.size() < min_coverage) return report;

    // matched[p] counts consecutive equal pairs at distance p. An exact
    // periodic suffix covers p + matched[p] IDs, including the first copy.
    // Keep the longest run, preferring its fundamental period on ties.
    std::array<std::size_t, max_period + 1U> matched{};
    const auto limit = std::min(max_period, committed.size() / min_repeats);
    for (std::size_t i = 1; i < committed.size(); ++i) {
        for (std::size_t p = 1; p <= std::min(i, limit); ++p) {
            if (committed[i] != committed[i - p]) {
                matched[p] = 0;
                continue;
            }
            const auto coverage = p + ++matched[p];
            if (coverage < min_coverage || coverage < p * min_repeats) continue;
            if (coverage > report.coverage || (coverage == report.coverage && p < report.period)) {
                report.period = p;
                report.coverage = coverage;
                report.end = i + 1U;
            }
        }
    }
    return report;
}

Json RepetitionReport::json() const {
    return Json::Object{{"policy", "repetition-guard-v1"}, {"mode", "observe"},
                        {"status", excluded ? "structured-excluded" : period ? "periodic" : "clear"},
                        {"tokens", static_cast<std::uint64_t>(tokens)}, {"period", static_cast<std::uint64_t>(period)},
                        {"coverage", static_cast<std::uint64_t>(coverage)}, {"end", static_cast<std::uint64_t>(end)},
                        {"interventions", 0}};
}

}  // namespace strix::serve
