#include "thinking_loop_guard.hpp"
#include "strix/serve/job_sampling.hpp"
#include "strix/serve/logit_transform_selection.hpp"
#include <stdexcept>
#include <cstring>

using strix::serve::ThinkingLoopGuard;
static void check(bool ok) {
    if (!ok) throw std::runtime_error("thinking loop guard invariant");
}

static void rechecks() {
    constexpr unsigned close = 256;
    const auto bytes = [](unsigned id) { return std::string(1, static_cast<char>(id)); };
    auto make = [&](unsigned threshold = 3) {
        return ThinkingLoopGuard(close, 0, {}, {}, {'\n', '.'}, {}, bytes, threshold);
    };
    const auto feed = [](strix::SamplingHistory& guard, std::string_view text) {
        for (char c : text) guard.commit(static_cast<unsigned char>(c));
    };
    const auto boost = [](const auto& guard) {
        const auto patch = guard.patch();
        check(patch.size <= 17);
        float value = 0;
        for (unsigned i = 0; i < patch.size; ++i)
            if (patch.entries[i].token == close) {
                check(!value);
                value = patch.entries[i].delta;
            }
        return value;
    };

    auto genuine = make();
    feed(genuine, "Solve x = 2.\nWait, x + 3 = 5.\nActually, return new_value + 7.\n");
    check(!boost(genuine) && genuine.patch().force == UINT32_MAX);
    feed(genuine, "Wait...\nActually...\nLet me verify 8.\nHold on.\nRe-check.\n");
    check(!boost(genuine) && genuine.patch().force == UINT32_MAX);
    feed(genuine, "Let me check nextValue.\nDouble-check.\nLet's verify.\n");
    check(!boost(genuine) && genuine.patch().force == UINT32_MAX);

    auto loop = make();
    feed(loop, "Wait... Really? Yes!\n\n");
    check(!boost(loop));
    feed(loop, "  ACTUALLY, still true.\n");
    check(!boost(loop));
    feed(loop, "Let me double-check the result.");
    check(boost(loop) == 4.F);
    feed(loop, "\nHold on, same conclusion!");
    check(boost(loop) == 8.F);
    feed(loop, "\nLet's verify again");
    check(!boost(loop) && loop.patch().force == UINT32_MAX);
    auto preview = loop.preview();
    preview->commit('?');
    check(preview->patch().force == close && loop.patch().force == UINT32_MAX);
    loop.commit('.');
    check(loop.patch().force == close);
    loop.commit(close);
    check(std::string_view(loop.closure_reason()) == "recheck_plateau");
    feed(loop, "Wait.\nActually.\nRe-check.\nHold on.\nLet me check.");
    check(!loop.patch().size && loop.patch().force == UINT32_MAX);

    auto code = make(2);
    feed(code, "We wait.\nWaiting.\nActuallyUseful.\n```cpp\nWait.\nActually.\nLet me check.\nHold on.\n");
    check(!code.patch().size && code.patch().force == UINT32_MAX);
    feed(code, "```\nRe-check.\nDouble-check.");
    check(boost(code) == 4.F);
    auto off = make(0);
    feed(off, "Wait.\nActually.\nHold on.\nRe-check.\nLet me verify.");
    check(!boost(off) && off.patch().force == UINT32_MAX);
}

static void guard_v3() {
    constexpr unsigned close = 9999;
    constexpr strix::serve::ThinkGuardPolicy v3{true, true, true};
    const auto paragraph = [](auto& guard, unsigned length) {
        for (unsigned i = 0; i < length; ++i) guard.commit(i == 15 ? 42U : i);
    };
    for (unsigned copies : {1U, 2U}) {
        ThinkingLoopGuard guard(close, 0, {}, {}, {42}, {}, {}, 3, v3);
        for (unsigned n = 0; n < copies; ++n) paragraph(guard, 20);
        check(guard.live());
        guard.commit(close);
        check(guard.live() && guard.preview());
        paragraph(guard, 16);
        const auto patch = guard.patch();
        check(patch.force == UINT32_MAX && patch.size == copies - 1);
        if (patch.size) check(patch.entries[0].token == 16 && patch.entries[0].delta == -40.F);
        const unsigned remaining = copies == 2 ? 1024 : 1008;
        for (unsigned i = 0; i < remaining; ++i) {
            check(guard.live());
            guard.commit(500 + i);
        }
        check(!guard.live() && !guard.preview() && !guard.patch().size);
    }
    ThinkingLoopGuard loop(close, 0, {}, {}, {}, {}, {}, 3, v3);
    for (unsigned i = 0; i < 500 && loop.patch().force != close; ++i)
        loop.commit(i % 100 == 50 ? i + 100 : i % 100);
    check(loop.patch().force == close);
    loop.commit(close);
    check(std::string_view(loop.closure_reason()) == "paragraph_loop");
    auto distinct = loop.fresh(10000);
    for (unsigned i = 0; i < 2000; ++i) {
        distinct->commit(i);
        check(distinct->patch().force == UINT32_MAX && !distinct->patch().size);
    }
    ThinkingLoopGuard incumbent(close, 0, {}, {}, {42});
    ThinkingLoopGuard off(close, 0, {}, {}, {42}, {}, {}, 3, {});
    for (unsigned i = 0; i < 400; ++i) {
        const auto id = i == 350 ? close : i == 250 ? 42U : 100 + i % 100;
        incumbent.commit(id);
        off.commit(id);
        const auto a = incumbent.patch(), b = off.patch();
        check(std::memcmp(&a, &b, sizeof a) == 0);
        if (i == 120) check(a.size == 1 && a.entries[0].delta < -40.F);
    }
}

int main() {
    guard_v3();
    rechecks();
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
    {
        // Closing mid-fence must reset fence state so fenced code in the answer stays unpenalized.
        const ThinkGuardPolicy v3{true, true, true};
        const auto bytes = [](unsigned tok) -> std::string { return tok == 900 ? "```" : tok == 901 ? "." : "a"; };
        const unsigned span[] = {10,11,12,13,14,15,16,17,901,18,19,20,21,22,23,24,25,26};
        ThinkingLoopGuard mid(close, 0, {}, {901}, {901}, {}, bytes, 3, v3);
        mid.commit(900); // open fence inside thinking
        mid.commit(close);
        mid.commit(900); // open fence in answer
        for (int rep = 0; rep < 3; ++rep) for (unsigned t : span) mid.commit(t);
        check(!mid.patch().size);
        // fresh() must preserve unlimited (0) budget.
        auto unlimited = mid.fresh(16384);
        for (unsigned i = 0; i < 9000; ++i) unlimited->commit(1000 + i);
        check(unlimited->patch().force == UINT32_MAX);
    }
}
