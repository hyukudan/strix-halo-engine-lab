#include "strix/serve/repetition_guard.hpp"

#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}
}  // namespace

int main() {
    using namespace strix::serve;
    require(repetition_mode("off") == RepetitionMode::off && repetition_mode("observe") == RepetitionMode::observe,
            "only OFF and OBSERVE");
    for (const unsigned period : {1U, 2U, 12U, 13U, 128U}) {
        const auto size = period < 12U ? 48U : period * 4U;
        std::vector<std::uint32_t> ids;
        for (unsigned i = 0; i < size; ++i) ids.push_back(i % period);
        const auto original = ids;
        const auto partial = std::span<const std::uint32_t>(ids).first(size - 1U);
        require(!observe_repetition(partial).period, "rejected tail cannot complete a cycle");
        const auto report = observe_repetition(ids, "<think>again</think>");
        require(report.period == period && report.coverage == size && report.end == size, "fundamental period");
        require(observe_repetition(ids).json().dump() == report.json().dump() && ids == original, "read-only and deterministic");
        ids.push_back(999U);
        require(observe_repetition(ids).end == size, "non-periodic ending retains the earlier run");
        ids[size / 2U] = 1000U;
        require(!observe_repetition(ids).period, "a mismatch breaks the run");
    }
    struct Document { const char* opening; const char* unit; const char* closing; };
    constexpr Document documents[] = {
        {"", "    emit(value);\n", ""}, {"", "if ready:\n    pass\n", ""},
        {"[", "{\"field\":0},", "{}]"}, {"\"", "a", "\""},
        {"<ul>", "<li>same</li>", "</ul>"}, {"def example():\n    ", "a", " = 1\n"}
    };
    for (const auto& doc : documents) {
        std::string text(doc.opening);
        for (int i = 0; i < 80; ++i) text += doc.unit;
        text += doc.closing;
        std::vector<std::uint32_t> ids;
        for (const char c : text) ids.push_back(static_cast<unsigned char>(c));
        require(observe_repetition(ids).period != 0U, "fixture is actually periodic");
        const auto report = observe_repetition(ids, text);
        require(report.excluded && !report.period, "structured repetition is excluded");
    }
    const std::vector<std::uint32_t> zeros(80U, 0U);
    require(observe_repetition(zeros, {}, true).excluded, "explicit structured route");
    require(!observe_repetition({}).period && !observe_repetition(std::span(zeros).first(40)).period,
            "empty and independent short requests have no inherited history");
    return 0;
}
