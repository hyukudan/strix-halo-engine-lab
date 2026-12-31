#include "deepseek41/serve/ds41_cohort.hpp"

#include <numeric>

namespace {
void check(bool ok) {
    if (!ok) throw std::runtime_error("DS41 Copy15 binding failed");
}

auto config(const char* value, unsigned ranks = 1U, bool context = true) {
    constexpr auto key = "STRIX_DS41_COPY15";
#ifdef _WIN32
    check(_putenv_s(key, value ? value : "") == 0);
#else
    check((value ? setenv(key, value, 1) : unsetenv(key)) == 0);
#endif
    strix::serve::CohortConfig c;
    c.context_draft = context;
    strix::deepseek41::serve::bind_ds41_copy15(c, ranks);
    return c.draft;
}
}

int main() {
    std::vector<std::uint32_t> prompt(31);
    std::iota(prompt.begin(), prompt.end(), 1U);
    for (unsigned i = 1; i < 16; ++i) prompt.push_back(i);
    std::vector<double> acc;
    const auto probe = [&](auto cfg) {
        strix::MtpContextDraft draft(cfg);
        draft.reset(prompt);
        return draft.begin_copy_cycle(16, 15, acc, 0.0);
    };
    const auto baseline = probe(strix::serve::CohortConfig::default_draft());
    for (auto cfg : {config(nullptr), config("0"), config("10"), config("1", 0), config("1", 1, false)}) {
        check(cfg.copy_edit && !cfg.copy_probe && probe(cfg) == baseline);
    }
    const auto enabled = config("1");
    check(enabled.copy_probe && enabled.copy_edit && enabled.copy_probe_cap == 15U);
    const auto rows = probe(enabled);
    check(rows.size() == 15 && std::equal(rows.begin(), rows.end(), prompt.begin() + 16));
    strix::MtpContextDraft draft(enabled);
    draft.reset(prompt);
    check(draft.begin_copy_cycle(16, 1, acc, 0.0, enabled.prior).empty() && acc.empty());
    const std::uint32_t correct[] = {17};
    draft.finish_cycle(correct, 0, 0);
    check(draft.begin_copy_cycle(17, 1, acc, 0.0, enabled.prior).size() == 1 && acc.front() > enabled.prior);
    draft.reset(prompt);
    check(draft.begin_copy_cycle(16, 1, acc, 0.0, enabled.prior).empty());
    draft.reset(prompt);
    check(draft.begin_copy_cycle(16, 1, acc, 0.0, 0.5).size() == 1);
    // Reject 17, then match the next suffix without overlapping the rejected span. Only row zero should lose confidence.
    draft.finish_cycle(std::span(prompt).subspan(1, 1), 1, 0);
    draft.finish_cycle(std::span(prompt).subspan(2, 15), 0, 0);
    check(draft.begin_copy_cycle(17, 2, acc, 0.0).size() == 2 &&
          acc[0] < enabled.prior && acc[1] == enabled.prior);
    draft.reset(prompt);
    const std::uint32_t stops[] = {19};
    check(draft.begin_copy_cycle(16, 2, acc, 0.0).size() == 2);
    draft.discard_copy_selection();
    check(draft.begin_copy_cycle_view(16, 15, acc, 0.0, -1.0, stops).size() == 3 && acc.size() == 3);
    const std::uint32_t emitted[] = {17, 99};
    draft.finish_cycle(emitted, 2, 1);
    check(draft.begin_copy_cycle(99, 15, acc, 0.0).empty());
    draft.reset({});
    check(draft.begin_copy_cycle(16, 15, acc, 0.0).empty());
}
