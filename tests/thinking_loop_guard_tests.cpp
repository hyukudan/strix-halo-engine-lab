#include "thinking_loop_guard.hpp"
#include "strix/serve/job_sampling.hpp"
#include "strix/serve/logit_transform_selection.hpp"
#include <stdexcept>

using strix::serve::ThinkingLoopGuard;
static void check(bool ok) {
    if (!ok) throw std::runtime_error("thinking loop guard invariant");
}

int main() {
    using namespace strix::serve;
    using strix::profile::Name;
    check(!thinking_guard_enabled(Name::standard, nullptr));
    for (auto tier : {Name::fast, Name::turbo}) {
        check(thinking_guard_enabled(tier, nullptr));
        check(!thinking_guard_enabled(tier, "1"));
    }
    check(effort_level("minimal") == 25 && effort_level("medium") == 62 && effort_level("none") == 0);
    check(effort_level("100") == 100 && !effort_level("101") && !effort_level("0"));
    for (double temperature : {0., 0.6}) {
        SamplingParameters params;
        params.temperature = temperature;
        if (!temperature) check(!make_job_sampler(params, strix::TokenSamplerOptions{}));
        params.history = std::make_shared<ThinkingLoopGuard>(2, 1, nullptr);
        auto sampler = make_job_sampler(params, strix::TokenSamplerOptions{});
        LogitTransformSelection select(LogitTransform{1., 0., 1., {{2, -100.}}}, {1}, sampler);
        const float row[] = {100.F, 0.F, 1.F};
        check(select.select(row) == 0 && select.select(row) == 2);
        select.discard();
        check(params.history->patch().force == UINT32_MAX);
        check(select.select(row) == 0);
        select.seal()->publish();
        check(params.history->patch().force == 2);
        auto fresh = params.history->fresh(10);
        check(fresh->patch().force == UINT32_MAX);
        check(select.select(row) == 2 && select.select(row) == 0);
        select.seal()->publish();
        check(!params.history->preview());
    }
    constexpr unsigned close = 128822;
    for (unsigned p = 1; p <= 128; ++p) {
        ThinkingLoopGuard guard(close, 0, {});
        const auto trigger = p + std::max(24U, 2 * p);
        for (unsigned j = 0; j < trigger + 16; ++j) {
            check(guard.patch().force == UINT32_MAX);
            guard.commit(j % p);
        }
        check(guard.patch().force == close);
        guard.commit(close);
        check(std::string_view(guard.closure_reason()) == "exact_loop");
        for (unsigned j = 0; j < 256; ++j) guard.commit(1);
        check(!guard.patch().size && guard.patch().force == UINT32_MAX);
    }
    check(ThinkingLoopGuard::budget(16384, 75) == 8192);
    check(ThinkingLoopGuard::budget(16384, 100) == 14336);
    check(ThinkingLoopGuard::budget(64, 1) == 32);
    check(ThinkingLoopGuard::budget(1024, 75, 12) == 12);
    auto metrics = std::make_shared<strix::serve::LoopMetrics>();
    ThinkingLoopGuard state(close, 100, metrics, {79});
    for (unsigned i = 0; i < 75; ++i) state.commit(i);
    check(!state.patch().size && state.uniq4() == 1.F);
    for (unsigned i = 75; i < 80; ++i) state.commit(i);
    auto patch = state.patch();
    check(patch.size == 1 && patch.entries[0].token == close && patch.entries[0].delta > 0.63F);
    auto preview = state.preview();
    for (unsigned i = 80; i < 100; ++i) preview->commit(i);
    check(preview->patch().force == close && metrics->thinking == 80 && state.patch().force == UINT32_MAX);
    state.commit(close);
    check(!state.preview());
    state.commit(7);
    check(metrics->answer == 1 && metrics->interventions > 0);
    ThinkingLoopGuard collapse(close, 0, {});
    unsigned rng = 1;
    for (unsigned i = 0; i < 239; ++i) {
        rng = rng * 1664525U + 1013904223U;
        collapse.commit(rng >> 31);
    }
    check(collapse.uniq4() < 0.42F && collapse.patch().force == close);
    for (unsigned i = 0; i < 300; ++i) collapse.commit(i);
    check(collapse.uniq4() == 1.F && collapse.patch().force == UINT32_MAX);
}
