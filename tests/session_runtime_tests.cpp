#include "session_replay/legacy_reference.hpp"
#include <condition_variable>
#include <cstdlib>
#include <future>
#include <new>
#include <thread>

// Test-only allocation fault injection: when session_test_fail_after >= 0, the allocation it counts down to throws
// std::bad_alloc once (0 = the next allocation on this thread).
thread_local int session_test_fail_after = -1;
void* operator new(std::size_t bytes) {
    if (session_test_fail_after >= 0 && session_test_fail_after-- == 0) throw std::bad_alloc();
    if (auto* p = std::malloc(bytes ? bytes : 1)) return p;
    throw std::bad_alloc();
}
// Out of line, so the compiler does not pair an inlined free() with a visible operator new (mismatched-new-delete).
#if defined(_MSC_VER)
__declspec(noinline)
#else
__attribute__((noinline))
#endif
void session_test_free(void* p) noexcept { std::free(p); }
void* operator new[](std::size_t bytes) { return ::operator new(bytes); }
void operator delete(void* p) noexcept { session_test_free(p); }
void operator delete(void* p, std::size_t) noexcept { ::operator delete(p); }
void operator delete[](void* p) noexcept { ::operator delete(p); }
void operator delete[](void* p, std::size_t) noexcept { ::operator delete(p); }

using namespace session_fixture;
namespace {
// A fault-injection model for the mixed result contract. Production families
// supply native planners; this fixture deliberately reuses the scripted state.
struct MixedFixture final : ss::Engine {
    FakeEngine model;
    bool lane_error = false, nonfinite = false;
    std::function<void()> after_first;
    void prefill(std::span<const std::uint32_t> t,ss::KvHandle& h) override {model.prefill(t,h);}
    ss::StepResult decode(ss::KvHandle& h,const ss::SamplerState& s) override {return model.decode(h,s);}
    ss::Capabilities caps() const override {auto c=model.caps();c.mixed_advance=true;return c;}
    strix::profile::ExecutionReceipt receipt() const override {return model.receipt();}
    std::vector<ss::AdvanceResult> advance(std::span<const ss::AdvanceItem> items) override {
        std::vector<ss::AdvanceResult> results;
        for(std::size_t i=0;i<items.size();++i){const auto& item=items[i];ss::AdvanceResult r;
            r.output.before={model.store.consumed(item.state),model.store.pending(item.state)};
            if(item.cancelled && item.cancelled()) {r.output.after=r.output.before;r.output.rng_draws=item.sampler.rng_draws;r.output.finish=ss::FinishReason::cancelled;}
            else {
                const auto before=r.output.before;model.prefill(item.prompt,item.state);r.input_tokens=item.prompt.size();
                r.output=model.decode(item.state,item.sampler);r.output.before=before;
                if(lane_error && i==0){r.error="injected lane failure after commit";r.nonfinite=nonfinite;}
            }
            results.push_back(std::move(r));if(i==0 && after_first)after_first();
        }return results;
    }
};
sv::SessionHooks mixed_hooks() {
    sv::SessionHooks h;h.schedule=[](std::span<const sv::SessionView> views){sv::SessionWork w{sv::SessionPhase::mixed,{},{}};
        for(std::size_t i=0;i<views.size();++i) { w.lanes.push_back(i); }
        return std::vector<sv::SessionWork>{w};};return h;
}
}
int main() {
    try {
        {
            // Embedding-row prevalidation across the steps of a lane (session::EmbedPrevalidation): a step scans only
            // the prompt ids added since the last one, with the outcome of a scan of the whole prompt.
            ss::EmbedInterner interner;
            const auto span_of = [&](std::uint8_t digest, std::uint32_t count) {
                ss::EmbedRows rows; rows.digest[0] = digest; rows.rows = count; rows.width = 2;
                rows.data.assign(static_cast<std::size_t>(count) * 2U, 0x3f80);
                return interner.intern(rows);
            };
            const auto first = span_of(1, 3), second = span_of(2, 2);
            const auto table = std::make_shared<const ss::EmbedTable>(std::vector<ss::EmbedLease>{first});
            const auto wider = std::make_shared<const ss::EmbedTable>(std::vector<ss::EmbedLease>{first, second});
            const std::shared_ptr<const ss::EmbedTable> none;
            // Outcome of the incumbent whole-prompt scan: empty when admitted, else the refusal text.
            const auto full = [](const std::vector<std::uint32_t>& ids, const std::shared_ptr<const ss::EmbedTable>& t) {
                try { if (t) t->validate(ids); else ss::reject_embed_ids(ids); }
                catch (const std::invalid_argument& error) { return std::string(error.what()); }
                return std::string();
            };
            const auto step = [](ss::EmbedPrevalidation& seen, const std::vector<std::uint32_t>& ids,
                                 const std::shared_ptr<const ss::EmbedTable>& t) {
                try { seen.admit(ids, t); }
                catch (const std::invalid_argument& error) { return std::string(error.what()); }
                return std::string();
            };
            ss::EmbedPrevalidation seen;
            std::vector<std::uint32_t> prompt{10, ss::embed_id(first.handle(), 0), ss::embed_id(first.handle(), 1), 11};
            // First step: the whole prompt. An unchanged prompt is not scanned again.
            CHECK(step(seen, prompt, table).empty() && seen.validated() == 4 && seen.scanned() == 4);
            for (int repeat = 0; repeat < 100; ++repeat) CHECK(step(seen, prompt, table).empty());
            CHECK(seen.validated() == 4 && seen.scanned() == 4);
            // Append: only the new ids are scanned.
            prompt.insert(prompt.end(), {12, ss::embed_id(first.handle(), 2), 13});
            CHECK(step(seen, prompt, table).empty() && seen.validated() == 7 && seen.scanned() == 7);
            // An invalid id in the suffix is refused with the whole-scan text, validates nothing and is refused again.
            auto bad_row = prompt; bad_row.push_back(ss::embed_id(first.handle(), 3));   // row outside the 3-row span
            CHECK(!full(bad_row, table).empty() && step(seen, bad_row, table) == full(bad_row, table));
            CHECK(seen.validated() == 7 && seen.scanned() == 8);
            CHECK(step(seen, bad_row, table) == full(bad_row, table) && seen.validated() == 7 && seen.scanned() == 9);
            auto bad_handle = prompt; bad_handle.push_back(ss::embed_id(second.handle(), 0));  // not in this table
            CHECK(!full(bad_handle, table).empty() && step(seen, bad_handle, table) == full(bad_handle, table));
            CHECK(full(bad_handle, table) != full(bad_row, table) && seen.validated() == 7);
            // The refused suffix does not hide the valid prompt: it is still admitted without a new scan.
            const auto scanned = seen.scanned();
            CHECK(step(seen, prompt, table).empty() && seen.scanned() == scanned);
            // Table change: everything is checked against the new table, and that table's result is the answer.
            CHECK(step(seen, bad_handle, wider).empty() && seen.validated() == 8 && seen.scanned() == scanned + 8);
            CHECK(step(seen, bad_handle, table) == full(bad_handle, table));           // back: the old table refuses it
            CHECK(step(seen, bad_handle, none) == full(bad_handle, none) && !full(bad_handle, none).empty());
            CHECK(seen.validated() == 8);                                               // still the wider table's rows
            CHECK(step(seen, bad_handle, wider).empty());
            // Reset (the lane replaced its prompt): the next step scans from the first id, even at the same length.
            auto replaced = bad_handle; replaced[0] = ss::embed_id(second.handle(), 1);
            const auto before_reset = seen.scanned();
            seen.reset();
            CHECK(seen.validated() == 0 && step(seen, replaced, wider).empty() && seen.scanned() == before_reset + 8);
            seen.reset();
            replaced[0] = ss::embed_id(second.handle(), 2);                             // outside the 2-row span
            CHECK(step(seen, replaced, wider) == full(replaced, wider) && !full(replaced, wider).empty() &&
                  seen.validated() == 0);
            // A shorter prompt is not a suffix of what was checked: it is scanned whole.
            ss::EmbedPrevalidation shrink;
            CHECK(step(shrink, prompt, table).empty() && shrink.scanned() == 7);
            const std::vector<std::uint32_t> shorter{ss::embed_id(second.handle(), 0), 5};
            CHECK(step(shrink, shorter, table) == full(shorter, table) && !full(shorter, table).empty());
            CHECK(shrink.scanned() == 9 && shrink.validated() == 7);
            // No table: text is admitted, a virtual id in the suffix is refused as by reject_embed_ids.
            ss::EmbedPrevalidation text;
            std::vector<std::uint32_t> words{1, 2, 3};
            CHECK(step(text, words, none).empty() && text.scanned() == 3);
            words.push_back(4);
            CHECK(step(text, words, none).empty() && text.scanned() == 4);
            words.push_back(ss::embed_id(first.handle(), 0));
            CHECK(step(text, words, none) == full(words, none) && !full(words, none).empty() && text.validated() == 4);
            // Every step of a growing prompt agrees with the whole scan, for valid and invalid growth alike.
            std::uint32_t state = 12345;
            const auto next = [&] { state = state * 1664525U + 1013904223U; return state >> 8; };
            for (int trial = 0; trial < 200; ++trial) {
                ss::EmbedPrevalidation lane;
                std::vector<std::uint32_t> ids;
                const auto& bound = trial % 3 == 0 ? none : trial % 3 == 1 ? table : wider;
                std::size_t offered = 0;
                for (int grow = 0; grow < 12; ++grow) {
                    auto candidate = ids;
                    for (std::uint32_t n = next() % 4U; n != 0; --n) {
                        const auto roll = next() % 16U;
                        candidate.push_back(roll == 0 ? ss::embed_id(second.handle(), next() % 3U)
                                            : roll < 4 ? ss::embed_id(first.handle(), next() % 4U) : next() % 1000U);
                    }
                    offered += candidate.size() - ids.size();
                    const auto expected = full(candidate, bound);
                    CHECK(step(lane, candidate, bound) == expected);
                    if (expected.empty()) ids = std::move(candidate);  // a refused step leaves the lane's prompt as it was
                    CHECK(lane.validated() == ids.size());
                }
                // Each step paid for its own suffix only, never for the prompt behind it.
                CHECK(lane.scanned() == offered);
            }
        }
        {
            // Open prompt (GenerationJob::prompt_tail): prefill starts on the ids that are final, the runtime never
            // treats the prompt as complete before its tail is, and chunks and output equal the complete prompt's.
            struct ScriptedTail final : sv::PromptTail {
                std::vector<std::uint32_t> all;
                std::size_t released = 0, step = 0;
                int waits = 0, polls = 0;
                bool take(std::vector<std::uint32_t>& prompt, bool wait) override {
                    if (wait) { ++waits; released = std::min(all.size(), released + step); } else ++polls;
                    if (prompt.size() > released) throw std::logic_error("prompt ahead of its tail");
                    prompt.insert(prompt.end(), all.begin() + static_cast<std::ptrdiff_t>(prompt.size()),
                                  all.begin() + static_cast<std::ptrdiff_t>(released));
                    return released == all.size();
                }
            };
            const std::vector<std::uint32_t> prompt{10, 11, 12, 13, 14, 15, 16};
            const auto sliced = [](FakeEngine& e) {
                auto h = runtime_hooks(e);
                h.schedule = [](std::span<const sv::SessionView> views) {
                    std::vector<sv::SessionWork> out;
                    for (std::size_t i = 0; i < views.size(); ++i) {
                        const std::size_t left = views[i].job.prompt.size() - views[i].prompt_offset;
                        if (left) out.push_back({sv::SessionPhase::prefill, {i}, {std::min<std::size_t>(2, left)}});
                        else out.push_back({sv::SessionPhase::decode, {i}, {}});
                    }
                    return out;
                };
                return h;
            };
            ss::Policy off; off.enabled = false;
            FakeEngine whole; sv::GenerationQueue whole_q;
            sv::SessionRuntime whole_r(whole_q, whole, whole.store, off, sliced(whole));
            const auto reference = execute(whole_r, whole_q, job(prompt));
            CHECK(reference.error.empty() && whole.suffixes.size() == 4 && whole.suffixes.back() == std::vector<std::uint32_t>({16}));
            for (const std::size_t head : {std::size_t{0}, std::size_t{1}, std::size_t{3}, std::size_t{6}})
                for (const std::size_t step : {std::size_t{1}, std::size_t{3}, std::size_t{7}}) {
                    FakeEngine e; sv::GenerationQueue q;
                    sv::SessionRuntime r(q, e, e.store, off, sliced(e));
                    auto tail = std::make_shared<ScriptedTail>();
                    tail->all = prompt; tail->released = head; tail->step = step;
                    auto j = job(std::vector<std::uint32_t>(prompt.begin(), prompt.begin() + static_cast<std::ptrdiff_t>(head)));
                    j.prompt_tail = tail;
                    const auto open = execute(r, q, std::move(j));
                    CHECK(open.error.empty() && open.ids == reference.ids && open.stats.finish == reference.stats.finish);
                    CHECK(e.suffixes == whole.suffixes && open.stats.prompt_tokens == prompt.size());
                    CHECK(tail->released == prompt.size() && tail->waits > 0);
                }
            // With a cache the lookup decides on the whole prompt: the tail is settled at admission.
            FakeEngine cached; sv::GenerationQueue cached_q;
            sv::SessionRuntime cached_r(cached_q, cached, cached.store, {}, runtime_hooks(cached));
            const auto cold = execute(cached_r, cached_q, job(prompt));
            auto tail = std::make_shared<ScriptedTail>();
            tail->all = prompt; tail->released = 2; tail->step = 2;
            auto j = job({10, 11});
            j.prompt_tail = tail;
            const auto warm = execute(cached_r, cached_q, std::move(j));
            CHECK(cold.error.empty() && warm.error.empty() && warm.ids == cold.ids && tail->polls == 0);
            CHECK(warm.stats.prompt_tokens == prompt.size() && warm.stats.cached_tokens > 2);
            // A failing tail fails only its request.
            struct FailingTail final : sv::PromptTail {
                bool take(std::vector<std::uint32_t>&, bool wait) override {
                    if (wait) throw std::runtime_error("tokenizer failed");
                    return false;
                }
            };
            FakeEngine f; sv::GenerationQueue fq;
            sv::SessionRuntime fr(fq, f, f.store, off, sliced(f));
            auto bad = job({10, 11, 12});
            bad.prompt_tail = std::make_shared<FailingTail>();
            const auto failed = execute(fr, fq, std::move(bad));
            CHECK(failed.error.find("tokenizer failed") != std::string::npos);
            CHECK(execute(fr, fq, job(prompt)).ids == reference.ids);
        }
        {
            FakeEngine e; sv::GenerationQueue q;
            sv::SessionRuntime r(q, e, e.store, {}, runtime_hooks(e));
            auto cold = execute(r, q, job());
            CHECK(cold.error.empty() && cold.ids == std::vector<std::uint32_t>({65, 66, 0}));
            CHECK(cold.stats.finish == "stop" && cold.stats.cached_tokens == 0 && e.releases == 1);
            CHECK(r.cache_entries() == 1 && e.captures == 1);
            auto j = job({10, 11, 12, 13}); j.cache_retention = sv::CacheRetention::no_store;
            const auto captures = e.captures;
            auto warm = execute(r, q, j);
            CHECK(warm.error.empty() && warm.stats.cached_tokens == 3);
            CHECK(e.suffixes.back() == std::vector<std::uint32_t>({13}));
            CHECK(e.captures == captures + 1 && r.cache_entries() == 1); // restore rollback capture only
            CHECK(e.restores == 1 && e.physical[0].rows.empty());
            auto mismatch = execute(r, q, job({20, 21}));
            CHECK(mismatch.stats.cached_tokens == 0 && e.initializes == 3);
        }
        {
            FakeEngine e; sv::GenerationQueue q; ss::Policy p; p.enabled = false;
            sv::SessionRuntime r(q, e, e.store, p, runtime_hooks(e));
            auto a = execute(r, q, job()); auto b = execute(r, q, job());
            CHECK(a.error.empty() && b.stats.cached_tokens == 0 && e.captures == 0 && e.restores == 0);
        }
        {
            FakeEngine e; sv::GenerationQueue q;
            sv::SessionRuntime r(q, e, e.store, {}, runtime_hooks(e));
            auto j = job(); j.cache_retention = sv::CacheRetention::no_store;
            CHECK(execute(r, q, j).error.empty()); CHECK(e.captures == 0 && r.cache_entries() == 0);
            CHECK(execute(r, q, job()).error.empty());
            e.fail_restore = true;
            auto bad = execute(r, q, job());
            CHECK(!bad.error.empty() && bad.stats.cached_tokens == 0 && bad.ids.empty());
            e.fail_restore = false;
            CHECK(execute(r, q, job()).error.empty());
        }
        {
            FakeEngine e; sv::GenerationQueue q; e.bad_capture = true;
            sv::SessionRuntime r(q, e, e.store, {}, runtime_hooks(e));
            CHECK(!execute(r, q, job()).error.empty()); CHECK(r.cache_entries() == 0 && e.releases == 1);
            e.bad_capture = false; CHECK(execute(r, q, job()).error.empty());
        }
        {
            FakeEngine e; sv::GenerationQueue q; auto h = runtime_hooks(e);
            ss::Policy p; p.enabled = false;
            sv::SessionRuntime r(q, e, e.store, p, h);
            auto a = q.submit(job({10}, 2)); auto b = q.submit(job({20}, 2));
            r.step(); CHECK(r.live() == 2 && e.batch_calls == 0);
            r.step(); auto x = drain(a); auto y = drain(b);
            CHECK(x.ids == y.ids && x.ids == std::vector<std::uint32_t>({65, 66}));
            CHECK(x.stats.finish == "length" && e.batch_calls == 1 && e.releases == 2);
            CHECK(x.stats.engine_extra != y.stats.engine_extra); // distinct physical slots
            CHECK(execute(r, q, job()).error.empty());
        }
        {
            FakeEngine e; e.script = {65, 0, 66}; e.width = 3;
            sv::GenerationQueue q; ss::Policy p; p.enabled = false;
            auto h = runtime_hooks(e);
            h.receipt = [&e](const sv::SessionView& v, sv::GenerationStats&) {
                CHECK(e.store.pending(v.state) == 0U); CHECK(e.store.consumed(v.state) == 4);
                CHECK(e.physical[v.state.slot].outputs == 2 && e.physical[v.state.slot].draws == 2);
                CHECK(e.physical[v.state.slot].rows == std::vector<std::uint32_t>({10, 11, 12, 65}));
            };
            sv::SessionRuntime r(q, e, e.store, p, h);
            auto j = job(); j.sampling.temperature = 1; j.sampling.seeded = true; j.sampling.seed = 77;
            auto out = execute(r, q, j);
            CHECK(out.error.empty() && out.ids == std::vector<std::uint32_t>({65, 0}) && e.rolled_back == 1);
            CHECK(e.allowances == std::vector<std::uint32_t>({3}));
        }
        {
            FakeEngine e; sv::GenerationQueue q; ss::Policy p; p.enabled = false;
            sv::SessionRuntime r(q, e, e.store, p, runtime_hooks(e));
            auto last = execute(r, q, job({}, 0)); CHECK(!last.error.empty());
            CHECK(execute(r, q, job({10}, 3)).stats.finish == "stop");
            CHECK(execute(r, q, job({10}, 2)).stats.finish == "length");
            e.limits.max_context = 4; // use a new runtime for effective limits
        }
        {
            FakeEngine e; e.limits.max_context = 4;
            sv::GenerationQueue q; ss::Policy p; p.enabled = false;
            sv::SessionRuntime r(q, e, e.store, p, runtime_hooks(e));
            auto out = execute(r, q, job());
            CHECK(out.error.empty() && out.ids.size() == 1 && out.stats.finish == "context" && e.allowances.back() == 1);
            CHECK(execute(r, q, job({1, 2, 3, 4, 5})).stats.error_status == 400);
        }
        {
            FakeEngine e; sv::GenerationQueue q; ss::Policy p; p.enabled = false;
            sv::SessionRuntime r(q, e, e.store, p, runtime_hooks(e));
            auto a = q.submit(job()); a->cancel(); r.step(); CHECK(drain(a).stats.finish == "cancelled");
            auto b = q.submit(job()); r.step(); b->cancel(); r.step();
            CHECK(drain(b).stats.finish == "cancelled" && e.releases == 1);
            auto c = q.submit(job()); r.step(); r.shutdown(); r.step();
            CHECK(drain(c).stats.finish == "cancelled" && e.releases == 2);
        }
        {
            FakeEngine e; e.fail_release = true; sv::GenerationQueue q; ss::Policy p; p.enabled = false;
            sv::SessionRuntime r(q, e, e.store, p, runtime_hooks(e));
            auto bad = execute(r, q, job()); CHECK(!bad.error.empty() && bad.ids.size() == 3 && bad.stats.generated_tokens == 3);
            CHECK(execute(r, q, job()).error.empty()); // quarantined slot 0, use slot 1
            auto held = e.store.acquire(); // sole reusable slot exhausted by external holder
            CHECK(!execute(r, q, job()).error.empty()); e.store.release(held);
            CHECK(execute(r, q, job()).error.empty());
        }
        for (int mode = 1; mode <= 5; ++mode) {
            FakeEngine e; e.malformed = mode; sv::GenerationQueue q; ss::Policy p; p.enabled = false;
            sv::SessionRuntime r(q, e, e.store, p, runtime_hooks(e));
            CHECK(!execute(r, q, job()).error.empty() && e.releases == 1);
            e.malformed = 0; CHECK(execute(r, q, job()).error.empty());
        }
        {
            FakeEngine e; sv::GenerationQueue q; ss::Policy p; p.enabled = false;
            auto h = runtime_hooks(e); h.receipt = [](const sv::SessionView&, sv::GenerationStats&) { throw 7; };
            sv::SessionRuntime r(q, e, e.store, p, h);
            auto out = execute(r, q, job()); CHECK(!out.error.empty() && out.stats.generated_tokens == 3 && out.ids.size() == 3);
            CHECK(e.releases == 1);
        }
        // cx-revcache10 HIGH 1: the runtime's own failure reports. A receipt hook that throws (mode 0) or a release
        // that throws (mode 1, slot quarantined): from that point every host allocation fails in turn (N = 0, 1, ...;
        // one-shot), including the allocation of the failure message itself. The request ends exactly once and as a
        // failure (nonempty error), never as a success, and a slot whose release failed is never reused.
        for (int mode = 0; mode < 2; ++mode) {
            bool more = true;
            for (int n = 0; more; ++n) {
                CHECK(n < 10000);
                FakeEngine e; e.fail_release = mode == 1;
                sv::GenerationQueue q; ss::Policy p; p.enabled = false;
                auto h = runtime_hooks(e);
                bool armed = false; // the first request only
                h.receipt = [&armed, mode, n](const sv::SessionView&, sv::GenerationStats&) {
                    if (armed) return;
                    armed = true;
                    session_test_fail_after = n;
                    if (mode == 0) throw 7;
                };
                sv::SessionRuntime r(q, e, e.store, p, h);
                auto ticket = q.submit(job());
                bool escaped_open = false;
                for (int k = 0; k < 20; ++k) {
                    try { r.step(); }
                    catch (const std::bad_alloc&) {
                        const auto s = q.snapshot();
                        if (s.running || s.queued) escaped_open = true;
                    }
                    const auto s = q.snapshot();
                    if (!s.running && !s.queued) break;
                }
                more = session_test_fail_after < 0;
                session_test_fail_after = -1;
                CHECK(!escaped_open); // an allocation failure never escapes before the request has ended
                const auto totals = q.snapshot();
                CHECK(totals.failed == 1 && totals.completed == 0 && totals.cancelled == 0 && !totals.running);
                const auto out = drain(ticket);
                CHECK(!out.error.empty()); // a failure whose message could not be allocated is still a failure
                if (mode == 1) {
                    const auto next = execute(r, q, job()); // slot 1
                    if (!next.error.empty())
                        throw std::runtime_error("release loop n=" + std::to_string(n) + ": " + next.error);
                    auto held = e.store.acquire(); // the only other slot is the quarantined one
                    CHECK(!execute(r, q, job()).error.empty()); e.store.release(held);
                }
            }
        }
        {
            FakeEngine e; sv::GenerationQueue q;
            auto h = runtime_hooks(e); h.schedule = [](std::span<const sv::SessionView>) -> std::vector<sv::SessionWork> { throw 7; };
            sv::SessionRuntime r(q, e, e.store, {}, h);
            CHECK(!execute(r, q, job()).error.empty() && e.releases == 1);
        }
        {
            FakeEngine e; sv::GenerationQueue q;
            sv::SessionRuntime r(q, e, e.store, {}, runtime_hooks(e));
            for (unsigned n = 0; n < 7; ++n) {
                auto j = job();
                if (n == 0) j.sampling.top_p = 0.5;
                if (n == 1) j.sampling.top_k = 2;
                if (n == 2) j.sampling.min_p = 0.1;
                if (n == 3) j.ngram_draft = false;
                if (n == 4) j.session = "named";
                if (n == 5) { auto c = std::make_shared<sv::ConstraintSpec>(); c->thinking.emplace(); j.constraint = c; }
                if (n == 6) { auto c = std::make_shared<sv::ConstraintSpec>(); c->logprobs = true; j.constraint = c; }
                CHECK(execute(r, q, j).stats.error_status == 400);
            }
            CHECK(e.initializes == 0 && e.captures == 0);
        }
        {
            FakeEngine e; auto state = e.store.acquire(); auto ids = std::vector<std::uint32_t>{10, 11};
            e.prefill(ids, state);
            auto snapshot = std::make_shared<ss::PrefixSnapshot>();
            snapshot->identity = runtime_hooks(e).identity; snapshot->state = e.store.capture(state);
            snapshot->attention_frontier = snapshot->recurrent_frontier = 2;
            ss::PrefixCache cache; CHECK(cache.admit(snapshot));
            auto identity = snapshot->identity;
            CHECK(cache.lookup(ids, identity));
            identity.profile = "different"; CHECK(!cache.lookup(ids, identity));
            identity = snapshot->identity; identity.state_format = "different"; CHECK(!cache.lookup(ids, identity));
            identity = snapshot->identity; identity.model = "different"; CHECK(!cache.lookup(ids, identity));
            identity = snapshot->identity; identity.ranks = 2; CHECK(!cache.lookup(ids, identity));
            snapshot->state.pending = 12; CHECK(!cache.admit(snapshot));
            snapshot->state.pending.reset(); snapshot->state.ranks[0].owner.reset(); CHECK(!cache.admit(snapshot));
            e.store.release(state);
        }
        {
            FakeEngine e; e.pending_prefill = true; sv::GenerationQueue q;
            sv::SessionRuntime r(q, e, e.store, {}, runtime_hooks(e));
            CHECK(execute(r, q, job()).error.empty());
            CHECK(r.cache_entries() == 0 && e.captures == 0); // pending anchors never snapshotted
        }
        {
            FakeEngine e; e.width = 1; sv::GenerationQueue q; ss::Policy p; p.enabled = false;
            auto h = runtime_hooks(e);
            h.initial_allowance = [](const sv::GenerationJob&) { return 1U; };
            unsigned phases = 0;
            h.continuation = [&](const sv::SessionView& v, ss::FinishReason why) -> std::optional<sv::SessionContinuation> {
                CHECK(why == ss::FinishReason::length && v.rng_draws == 1 && e.store.pending(v.state) == 65U);
                ++phases; return sv::SessionContinuation{{90, 91}, {0}, 2};
            };
            h.receipt = [&](const sv::SessionView& v, sv::GenerationStats&) {
                CHECK(v.rng_draws == 3 && e.physical[v.state.slot].draws == 3);
                CHECK(e.physical[v.state.slot].rows == std::vector<std::uint32_t>({10, 11, 12, 65, 90, 91, 66}));
            };
            sv::SessionRuntime r(q, e, e.store, p, h);
            auto j = job(); j.sampling.temperature = 1;
            const auto out = execute(r, q, j);
            CHECK(out.error.empty() && out.ids == std::vector<std::uint32_t>({65, 66, 0}) && phases == 1);
            CHECK(out.stats.prompt_tokens == 5 && e.suffixes.back() == std::vector<std::uint32_t>({90, 91}));
        }
        {
            FakeEngine e; sv::GenerationQueue q; ss::Policy p; p.enabled = false;
            e.malformed = 2; e.malformed_slot = 0;
            sv::SessionRuntime r(q, e, e.store, p, runtime_hooks(e));
            auto a = q.submit(job()); auto b = q.submit(job()); r.step(); r.step();
            CHECK(!drain(a).error.empty()); auto valid = drain(b);
            CHECK(valid.error.empty() && valid.ids == std::vector<std::uint32_t>({65, 66, 0}));
        }
        {
            FakeEngine e; e.width = 1; sv::GenerationQueue q; ss::Policy p; p.enabled = false;
            sv::SessionRuntime r(q, e, e.store, p, runtime_hooks(e));
            auto j = job(); j.sampling.temperature = 1;
            auto a = q.submit(j); auto b = q.submit(j);
            r.step(); r.step(); a->cancel(); r.step(); r.step();
            auto x = drain(a); auto y = drain(b);
            CHECK(x.ids.size() == 1 && x.stats.finish == "cancelled");
            CHECK(y.ids.size() == 3 && y.error.empty() && e.batch_calls == 1);
            auto c = q.submit(job()); r.step(); r.step(); e.fail_decode = true; r.step();
            auto failed = drain(c); CHECK(!failed.error.empty() && failed.ids.size() == 1 && failed.stats.generated_tokens == 1);
        }
        {
            FakeEngine e; sv::GenerationQueue q; ss::Policy p; p.enabled = false;
            sv::SessionRuntime r(q, e, e.store, p, runtime_hooks(e));
            auto a = q.submit(job()); r.step();
            e.during_decode = [&] { a->cancel(); };
            r.step(); auto out = drain(a);
            CHECK(out.ids.size() == 3 && out.stats.generated_tokens == 3 && out.stats.finish == "cancelled");
        }
        {
            FakeEngine e; sv::GenerationQueue q;
            std::shared_ptr<sv::GenerationTicket> a, b;
            {
                sv::SessionRuntime r(q, e, e.store, {}, runtime_hooks(e));
                a = q.submit(job()); r.step(); b = q.submit(job());
            }
            CHECK(drain(a).stats.finish == "cancelled" && drain(b).stats.finish == "cancelled" && e.releases == 1);
        }
        {
            FakeEngine e; sv::GenerationQueue q; auto h = runtime_hooks(e);
            h.schedule = [](std::span<const sv::SessionView> views) {
                sv::SessionWork prefill{sv::SessionPhase::prefill, {}, {}}, decode{sv::SessionPhase::decode, {}, {}};
                for (std::size_t i = 0; i < views.size(); ++i) {
                    if (views[i].prompt_offset < views[i].job.prompt.size()) {
                        prefill.lanes.push_back(i); prefill.chunks.push_back(2);
                    } else decode.lanes.push_back(i);
                }
                std::vector<sv::SessionWork> out;
                if (!prefill.lanes.empty()) out.push_back(std::move(prefill));
                if (!decode.lanes.empty()) out.push_back(std::move(decode));
                return out;
            };
            h.checkpoint = [](const sv::SessionView& v) { return v.prompt_offset == 2; };
            sv::SessionRuntime r(q, e, e.store, {}, h);
            auto a = q.submit(job({10, 11, 12, 13})); auto b = q.submit(job({20, 21, 22, 23}));
            r.step(); CHECK(a->progress().prefilled_tokens == 2 && b->progress().prefilled_tokens == 2);
            r.step(); CHECK(a->progress().phase == sv::GenerationPhase::decode);
            r.step(); CHECK(drain(a).error.empty() && drain(b).error.empty());
            CHECK(e.batch_prefills == 2 && e.batch_calls == 1 && r.cache_entries() == 2);
            CHECK(e.suffixes == std::vector<std::vector<std::uint32_t>>({{10, 11}, {20, 21}, {12, 13}, {22, 23}}));
        }
        {
            FakeEngine e; sv::GenerationQueue q; auto h = runtime_hooks(e);
            h.schedule = [](std::span<const sv::SessionView>) {
                return std::vector<sv::SessionWork>{{sv::SessionPhase::prefill, {0, 0}, {1, 1}}};
            };
            sv::SessionRuntime r(q, e, e.store, {}, h);
            CHECK(!execute(r, q, job()).error.empty() && e.suffixes.empty() && e.releases == 1);
        }
        {
            FakeEngine e; sv::GenerationQueue q; auto h = runtime_hooks(e); bool first = true;
            h.checkpoint = [&](const sv::SessionView&) {
                if (first) { first = false; throw std::runtime_error("checkpoint callback failed"); }
                return true;
            };
            sv::SessionRuntime r(q, e, e.store, {}, h);
            CHECK(!execute(r, q, job()).error.empty() && e.releases == 1);
            CHECK(execute(r, q, job()).error.empty());
        }
        {
            FakeEngine e; e.width = 1; sv::GenerationQueue q; auto h = runtime_hooks(e);
            h.initial_allowance = [](const sv::GenerationJob&) { return 1U; };
            h.continuation = [](const sv::SessionView&, ss::FinishReason) -> std::optional<sv::SessionContinuation> { throw 7; };
            sv::SessionRuntime r(q, e, e.store, {}, h);
            auto out = execute(r, q, job());
            CHECK(!out.error.empty() && out.ids == std::vector<std::uint32_t>({65}) && out.stats.generated_tokens == 1 && e.releases == 1);
        }
        {
            MixedFixture e;e.lane_error=true;sv::GenerationQueue q;ss::Policy p;p.enabled=false;
            sv::SessionRuntime runtime(q,e,e.model.store,p,mixed_hooks());
            auto a=q.submit(job()),b=q.submit(job());runtime.step();
            const auto failed=drain(a),peer=drain(b);
            CHECK(failed.error.find("injected lane failure")!=std::string::npos &&
                failed.ids==std::vector<std::uint32_t>({65,66,0}) && failed.stats.generated_tokens==3);
            CHECK(peer.error.empty() && peer.ids==failed.ids && e.model.releases==2);
            CHECK(runtime.cache_stats().nonfinite_lanes==0);
        }
        {
            MixedFixture e;e.lane_error=true;e.nonfinite=true;sv::GenerationQueue q;ss::Policy p;p.enabled=false;
            sv::SessionRuntime runtime(q,e,e.model.store,p,mixed_hooks());
            auto a=q.submit(job()),b=q.submit(job());runtime.step();
            CHECK(!drain(a).error.empty() && drain(b).error.empty());
            CHECK(runtime.cache_stats().nonfinite_lanes==1);  // the generic result reaches the shared purge
        }
        {
            MixedFixture e;sv::GenerationQueue q;ss::Policy p;p.enabled=false;
            sv::SessionRuntime runtime(q,e,e.model.store,p,mixed_hooks());
            auto a=q.submit(job()),b=q.submit(job());e.after_first=[&]{b->cancel();};runtime.step();
            CHECK(drain(a).error.empty());const auto cancelled=drain(b);
            CHECK(cancelled.ids.empty() && cancelled.stats.finish=="cancelled" && e.model.suffixes.size()==1);
        }
        {
            // Critical host memory pressure declines NEW retention only; the reply is unchanged and retention resumes
            // when the pressure falls.
            FakeEngine e; sv::GenerationQueue q;
            auto level = strix::host_memory::Pressure::critical;
            auto h = runtime_hooks(e); h.memory_pressure = [&level] { return level; };
            unsigned attempts = 0;
            h.checkpoint = [&](const sv::SessionView&) { ++attempts; return true; };
            sv::SessionRuntime r(q, e, e.store, {}, h);
            const auto hot = execute(r, q, job());
            CHECK(hot.error.empty() && hot.ids == std::vector<std::uint32_t>({65, 66, 0}));
            CHECK(r.cache_entries() == 0 && e.captures == 0 && r.cache_stats().pressure_refused == 1 && attempts == 0);
            level = strix::host_memory::Pressure::warning;
            CHECK(execute(r, q, job()).ids == hot.ids && r.cache_entries() == 1 && r.cache_stats().pressure_refused == 1);
            CHECK(attempts == 1);
        }
        {
            // A prompt predicate may already fork a complete device stream.
            // Critical pressure must win before that work or its exceptions.
            FakeEngine e; sv::GenerationQueue q;
            auto h = runtime_hooks(e);
            h.memory_pressure = [] { return strix::host_memory::Pressure::critical; };
            h.prompt_restart_cache = true;
            unsigned attempts = 0;
            h.prompt_checkpoint = [&](const sv::SessionView&, sv::SessionCheckpoint) -> bool {
                ++attempts;
                throw std::runtime_error("unexpected physical prefix fork");
            };
            sv::SessionRuntime r(q, e, e.store, {}, h);
            const auto response = execute(r, q, job());
            CHECK(response.error.empty() && response.ids == std::vector<std::uint32_t>({65, 66, 0}));
            CHECK(attempts == 0U && e.captures == 0 && r.cache_entries() == 0 && r.cache_stats().pressure_refused > 0);
        }
        {
            // Non-finite logits on a lane purge every cached state on its prompt path (the entry it restored from and
            // the checkpoint it stored on the way), keep unrelated entries, and retain nothing more for the lane.
            FakeEngine e; sv::GenerationQueue q;
            bool poison = false; sv::SessionRuntime* owner = nullptr;
            auto h = runtime_hooks(e);
            const auto receipt = h.receipt;
            h.receipt = [&, receipt](const sv::SessionView& v, sv::GenerationStats& s) {
                if (poison) owner->purge_nonfinite(v.state);
                receipt(v, s);
            };
            sv::SessionRuntime r(q, e, e.store, {}, h); owner = &r;
            CHECK(execute(r, q, job({20, 21})).error.empty() && execute(r, q, job()).error.empty() && r.cache_entries() == 2);
            poison = true;
            const auto bad = execute(r, q, job({10, 11, 12, 13}));
            CHECK(bad.stats.cached_tokens == 3);  // it restored from the {10,11,12} entry
            const auto stats = r.cache_stats();
            CHECK(stats.nonfinite_lanes == 1 && stats.nonfinite_purged >= 1 && r.cache_entries() == 1);
            poison = false;
            CHECK(execute(r, q, job({20, 21, 22})).stats.cached_tokens == 2);  // the unrelated entry survived
            CHECK(execute(r, q, job({10, 11, 12, 14})).stats.cached_tokens == 0);  // the poisoned path is gone
            bool stale = false;
            try { r.purge_nonfinite(ss::KvHandle{}); } catch (const std::invalid_argument&) { stale = true; }
            CHECK(stale);
        }
        {
            // Named sessions require explicit family validation, for both forms.
            FakeEngine e; sv::GenerationQueue q; ss::Policy p; p.enabled=false;
            sv::SessionRuntime ordinary(q,e,e.store,p,runtime_hooks(e));
            auto j=job();j.session_id="named";
            CHECK(execute(ordinary,q,j).stats.error_status==400 && e.initializes==0);
            auto h=runtime_hooks(e);unsigned validations=0;
            h.validate_session=[&](const sv::GenerationJob& request) {
                ++validations;
                if(request.session!="allowed" || !request.session_id.empty())
                    throw std::invalid_argument("family session identifier refused");
            };
            sv::SessionRuntime named(q,e,e.store,p,h);
            j=job();j.session="allowed";
            CHECK(execute(named,q,j).error.empty() && validations>=1);
            const auto acquired=e.initializes;
            j.session_id="conflicting";
            CHECK(execute(named,q,j).stats.error_status==400 && e.initializes==acquired);
        }
        {
            // One unfinished prompt prevents taking the next FIFO head. This
            // exercises native one-open-prefill admission without row slicing.
            FakeEngine e;sv::GenerationQueue q;ss::Policy p;p.enabled=false;
            auto h=runtime_hooks(e);
            h.can_admit=[](std::span<const sv::SessionView> live) {
                return std::none_of(live.begin(),live.end(),[](const auto& v){return v.prompt_offset<v.job.prompt.size();});
            };
            sv::SessionRuntime runtime(q,e,e.store,p,h);
            auto a=q.submit(job()),b=q.submit(job());
            runtime.step();
            CHECK(runtime.live()==1 && q.snapshot().queued==1 && q.snapshot().running==1 && e.initializes==1);
            runtime.step();
            CHECK(q.snapshot().queued==0 && e.initializes==2);
            runtime.step();
            CHECK(drain(a).error.empty() && drain(b).error.empty());
        }
        {
            // A blocked head is retained during the wait. wake_control neither
            // needs a generation nor runs its callback under the queue lock.
            FakeEngine e;sv::GenerationQueue q;ss::Policy p;p.enabled=false;
            auto h=runtime_hooks(e);bool allow=false;
            std::mutex mutex;std::condition_variable cv;bool idle=false;
            unsigned idles=0,controls=0,stops=0;
            h.can_admit=[&](std::span<const sv::SessionView>){return allow;};
            h.idle_interval=std::chrono::hours(1);
            h.idle=[&]{std::lock_guard lock(mutex);++idles;idle=true;cv.notify_one();};
            h.stopped=[&]{++stops;};
            q.set_idle_control([&]{CHECK(q.snapshot().queued==1);++controls;allow=true;});
            sv::SessionRuntime runtime(q,e,e.store,p,h);
            auto ticket=q.submit(job());
            std::exception_ptr failure;
            std::thread owner([&]{try{runtime.run();}catch(...){failure=std::current_exception();}});
            {std::unique_lock lock(mutex);cv.wait(lock,[&]{return idle;});}
            CHECK(q.snapshot().queued==1 && e.initializes==0);
            q.wake_control();
            bool done=false;std::vector<std::uint32_t> ids;
            while(!done){const auto part=ticket->wait(std::chrono::seconds(5),done,false);
                ids.insert(ids.end(),part.begin(),part.end());if(!done && part.empty())break;}
            runtime.shutdown();owner.join();
            if(failure)std::rethrow_exception(failure);
            CHECK(done && ticket->error().empty() && ids.size()==3 && controls==1 && stops==1 && idles<=3);
        }
        {
            // Force the exact empty-take / submission / idle-wait boundary.
            // The old separate has_queued_work() observation is demonstrably
            // true here, but this newly queued request was never inadmissible.
            FakeEngine e;sv::GenerationQueue q;ss::Policy p;p.enabled=false;
            auto h=runtime_hooks(e);h.idle=[]{};h.idle_interval=std::chrono::hours(1);
            sv::SessionRuntime runtime(q,e,e.store,p,h);
            bool blocked=true;
            CHECK(!q.take(false,sv::QueueSelection::fifo,{},{},{},{},&blocked));
            auto ticket=q.submit(job()); // forced arrival after failed take
            CHECK(q.has_queued_work() && !blocked);
            auto waited=std::async(std::launch::async,[&]{
                q.wait_for_work_until(std::chrono::steady_clock::now()+std::chrono::hours(1),!blocked);
            });
            const bool woke=waited.wait_for(std::chrono::seconds(5))==std::future_status::ready;
            if(!woke)q.shutdown(); // bounded cleanup on regression, never polling
            waited.get();CHECK(woke);
            for(unsigned n=0;n<4;++n)runtime.step();
            const auto out=drain(ticket);CHECK(out.error.empty() && out.ids.size()==3);
            // A real inadmissible head is observed under selection's lock.
            ticket=q.submit(job());blocked=false;
            CHECK(!q.take(false,sv::QueueSelection::fifo,[](const auto&){return false;},{},{},{},&blocked) && blocked);
            ticket->cancel();
            // Control callback re-enters the queue, proving outside-lock dispatch.
            unsigned controls=0;q.set_idle_control([&]{CHECK(q.snapshot().queued==1);++controls;});
            q.wake_control();
            q.wait_for_work_until(std::chrono::steady_clock::now()+std::chrono::hours(1),!blocked);
            CHECK(controls==1 && q.snapshot().queued==1);
            CHECK(!q.take(false,sv::QueueSelection::fifo,{},{},{},{},&blocked) && !blocked);
            CHECK(drain(ticket).stats.finish=="cancelled");
            q.shutdown();
            q.wait_for_work_until(std::chrono::steady_clock::now()+std::chrono::hours(1),false);
        }
        {
            // An initially empty timed owner wakes for a generation submission,
            // even with a long idle deadline. No request-triggered control hack.
            FakeEngine e;sv::GenerationQueue q;ss::Policy p;p.enabled=false;
            auto h=runtime_hooks(e);std::mutex mutex;std::condition_variable cv;bool waiting=false;
            h.idle_interval=std::chrono::hours(1);
            h.idle=[&]{std::lock_guard lock(mutex);waiting=true;cv.notify_one();};
            sv::SessionRuntime runtime(q,e,e.store,p,h);std::exception_ptr failure;
            std::thread owner([&]{try{runtime.run();}catch(...){failure=std::current_exception();}});
            {std::unique_lock lock(mutex);cv.wait(lock,[&]{return waiting;});}
            auto ticket=q.submit(job());bool done=false;std::vector<std::uint32_t> ids;
            while(!done){const auto part=ticket->wait(std::chrono::seconds(5),done,false);
                ids.insert(ids.end(),part.begin(),part.end());if(!done && part.empty())break;}
            runtime.shutdown();owner.join();if(failure)std::rethrow_exception(failure);
            CHECK(done && ids.size()==3 && ticket->error().empty());
        }
        {
            // A service with no generation requests still processes bounded
            // control work and its shutdown lifecycle, sleeping between wakes.
            FakeEngine e;sv::GenerationQueue q;ss::Policy p;p.enabled=false;
            auto h=runtime_hooks(e);std::mutex mutex;std::condition_variable cv;
            unsigned idles=0,commands=0,stops=0;bool pending=false;
            h.idle_interval=std::chrono::hours(1);
            h.idle=[&]{std::lock_guard lock(mutex);++idles;
                if(pending){CHECK(q.try_begin_external_work());++commands;q.finish_external_work();pending=false;}
                cv.notify_one();};
            h.stopped=[&]{++stops;};
            q.set_idle_control([&]{std::lock_guard lock(mutex);pending=true;});
            sv::SessionRuntime runtime(q,e,e.store,p,h);
            std::exception_ptr failure;
            std::thread owner([&]{try{runtime.run();}catch(...){failure=std::current_exception();}});
            {std::unique_lock lock(mutex);cv.wait(lock,[&]{return idles==1;});}
            q.wake_control();
            {std::unique_lock lock(mutex);cv.wait(lock,[&]{return commands==1;});}
            CHECK(q.begin_drain() && q.drained() && !q.try_begin_external_work());
            runtime.shutdown();owner.join();if(failure)std::rethrow_exception(failure);
            CHECK(idles==2 && stops==1 && e.initializes==0);
        }
        {
            FakeEngine e;sv::GenerationQueue q;auto h=runtime_hooks(e);unsigned stops=0;
            h.idle=[]{throw std::runtime_error("idle protocol failed");};h.stopped=[&]{++stops;};
            sv::SessionRuntime runtime(q,e,e.store,{},h);bool failed=false;
            try{runtime.run();}catch(const std::runtime_error&){failed=true;}
            CHECK(failed && q.stopping() && stops==1);
            runtime.run();CHECK(stops==1);
        }
        {
            // Opt-in native ticket protocol: authoritative receipt replacement,
            // deferred FIFO ownership, generation checks and final drain turn.
            FakeEngine e;e.limits.owner_control=true;sv::GenerationQueue q;
            ss::Policy p;p.enabled=false;p.store=false;
            sv::SessionHooks h;unsigned turns=0;bool drained=false;
            h.native_validate=[](const auto&){};h.disable_native_cache=true;
            h.drain_native_on_shutdown=true;h.native_drained=[&]{return drained;};
            h.control_turn=[&](sv::SessionRuntime&){++turns;drained=true;};
            sv::SessionRuntime r(q,e,e.store,p,h);
            CHECK(!r.cache_owner() && r.cache_entries()==0 && !r.unpin_turn_cache("none"));
            auto j=job();j.ngram_draft=true; // belongs to native ABI, not scalar SamplerState
            auto cancelled=q.submit(j);cancelled->cancel();
            auto ticket=q.submit(j);CHECK(r.reserve_fifo());
            CHECK(drain(cancelled).stats.finish=="cancelled");
            const auto head=r.reservation();CHECK(head && r.reserve(sv::QueueSelection::fifo) && r.reservation()==head);
            const auto taken_time=head->started;
            auto lease=r.activate(0,true);CHECK(lease.taken.started==taken_time);
            r.notify_admitted(lease.state);
            const sv::GenerationProgress progress{sv::GenerationPhase::prefill,1,0,3};
            r.publish_progress(lease.state,progress);CHECK(ticket->progress()==progress);
            const std::uint32_t id=65;CHECK(r.publish(lease.state,std::span(&id,1)));
            sv::GenerationStats stats;stats.generated_tokens=1;stats.engine_extra={{"native","{\"preserved\":true}"}};
            r.complete_native(lease.state,stats);
            CHECK(r.ticket_cancelled(lease.state));
            CHECK(ticket->stats().generated_tokens==1 && ticket->stats().engine_extra==stats.engine_extra);
            bool stale=false;try{r.complete_native(lease.state,{});}catch(const std::invalid_argument&){stale=true;}CHECK(stale);
            q.shutdown();r.run();CHECK(turns==1 && drained);
        }
        {
            FakeEngine e;sv::GenerationQueue q;auto h=runtime_hooks(e);h.disable_native_cache=true;
            bool refused=false;try{sv::SessionRuntime r(q,e,e.store,{},h);}catch(const std::invalid_argument&){refused=true;}
            CHECK(refused); // no generic route may opt out of its ownership contract
        }
        {
            FakeEngine e;sv::GenerationQueue q;auto h=runtime_hooks(e);
            h.serial_queue_protocol=true;
            bool refused=false;
            try{sv::SessionRuntime r(q,e,e.store,{},h);}catch(const std::invalid_argument&){refused=true;}
            CHECK(refused); // serial accounting cannot opt a scalar engine into native ownership
        }
        {
            // A nonblocking reservation cannot implement CUDA's original idle
            // take(true): the owner would spin. The opt-in wait must use that
            // SAME take and dispatch control callbacks outside the queue lock.
            FakeEngine e; e.limits.owner_control = true; sv::GenerationQueue q;
            ss::Policy p; p.enabled = false; p.store = false;
            sv::SessionHooks h; h.native_validate = [](const auto&) {};
            h.disable_native_cache = true;
            std::atomic<unsigned> turns{0};
            h.control_turn = [&](sv::SessionRuntime& r) {
                ++turns;
                if (!r.reserve_fifo(true)) return;
                const auto lease = r.activate(0, true);
                r.complete_native(lease.state, {});
                q.shutdown();
            };
            sv::SessionRuntime r(q, e, e.store, p, h);
            // Deterministic stepping may never block, even if a native planner
            // asks for the run() idle contract.
            CHECK(r.step(false) && turns == 1 && !r.reservation());
            std::exception_ptr failure;
            // A control wake is the only
            // queued work. Its callback submits while outside the queue lock.
            unsigned controls = 0;
            q.set_idle_control([&] { ++controls; CHECK(q.submit(job())); });
            std::thread owner([&] { try { r.run(); } catch (...) { failure = std::current_exception(); } });
            q.wake_control();
            owner.join(); if (failure) std::rethrow_exception(failure);
            CHECK(controls == 1 && turns == 3 && q.snapshot().completed == 1);
        }
        {
            // Taken deferred work is independent of logical/native capacity.
            // Checks stay active under NDEBUG via the fixture's CHECK macro.
            FakeEngine e; e.limits.owner_control = true; e.limits.max_slots = 1;
            sv::GenerationQueue q;
            ss::Policy p; p.enabled = false; p.store = false;
            sv::SessionHooks h; h.disable_native_cache = true;
            h.control_turn = [](sv::SessionRuntime&) {};
            unsigned validated = 0;
            bool reject = false;
            h.native_validate = [&](const auto&) { ++validated; if (reject) throw std::runtime_error("native admission refusal"); };
            sv::SessionRuntime r(q, e, e.store, p, h);
            std::vector<std::shared_ptr<sv::GenerationTicket>> tickets;
            std::vector<sv::PendingSession> pending;
            for (unsigned i = 0; i < 7; ++i) {
                tickets.push_back(q.submit(job({10, 11, i + 12})));
                CHECK(r.reserve_fifo());
                const auto submitted = r.reservation()->submitted, started = r.reservation()->started;
                const auto id = r.hold_reservation(); pending.push_back(id);
                CHECK(r.inspect(id).submitted == submitted && r.inspect(id).started == started);
                CHECK(!r.reservation() && r.live() == 0 && r.pending_count() == i + 1);
            }
            CHECK(e.initializes == 0 && e.releases == 0 && !r.cache_owner());
            const auto* borrowed = &r.inspect(pending[1]);
            const auto started = borrowed->started, submitted = borrowed->submitted;
            reject = true;
            bool refused = false;
            try { (void)r.promote(pending[1]); } catch (const std::runtime_error&) { refused = true; }
            CHECK(refused && r.pending_count() == 7 && e.initializes == 0 && &r.inspect(pending[1]) == borrowed);
            reject = false;
            const auto lane = r.promote(pending[1]);
            CHECK(&lane.taken == borrowed && lane.taken.started == started && lane.taken.submitted == submitted);
            CHECK(r.live() == 1 && r.pending_count() == 6 && r.pending_cancelled(pending[1]));
            refused = false;
            try { (void)r.promote(pending[2]); } catch (const std::runtime_error&) { refused = true; }
            CHECK(refused && r.pending_count() == 6 && validated == 2);
            // Foreign pending handles are refused before validation/accounting.
            FakeEngine peer; peer.limits.owner_control = true;
            sv::GenerationQueue pq;
            sv::SessionHooks ph; ph.disable_native_cache = true; ph.control_turn = [](sv::SessionRuntime&) {};
            sv::SessionRuntime pr(pq, peer, peer.store, p, ph);
            for (auto operation : {0, 1, 2}) {
                refused = false;
                try {
                    if (operation == 0) (void)pr.inspect(pending[2]);
                    else if (operation == 1) (void)pr.promote(pending[2]);
                    else pr.refuse_pending(pending[2]);
                } catch (const std::invalid_argument&) { refused = true; }
                CHECK(refused && peer.initializes == 0 && pq.snapshot().completed == 0);
            }
            CHECK(pr.pending_cancelled(pending[2]));
            r.notify_admitted(lane.state);
            CHECK(tickets[1]->wait_admission(std::chrono::milliseconds(0)));
            sv::GenerationProgress progress; progress.prefilled_tokens = 2;
            r.publish_progress(lane.state, progress);
            CHECK(tickets[1]->progress().prefilled_tokens == 2);
            const std::array<std::uint32_t, 2> ids{31, 32};
            CHECK(r.publish(lane.state, ids));
            sv::GenerationStats stats; stats.prompt_tokens = 3; stats.generated_tokens = 2; stats.cycles = 8;
            r.complete_native(lane.state, stats);
            CHECK(q.snapshot().generated_tokens == 2 && q.snapshot().completed == 1 && r.live() == 0);
            const auto reused = r.promote(pending[2]);
            CHECK(reused.state.slot == lane.state.slot && reused.state != lane.state);
            for (auto operation : {0, 1, 2, 3, 4}) {
                refused = false;
                try {
                    if (operation == 0) (void)r.inspect(lane.state);
                    else if (operation == 1) (void)r.publish(lane.state, ids);
                    else if (operation == 2) r.notify_admitted(lane.state);
                    else if (operation == 3) r.publish_progress(lane.state, progress);
                    else r.complete_native(lane.state, stats);
                } catch (const std::invalid_argument&) { refused = true; }
                CHECK(refused && q.snapshot().completed == 1);
            }
            CHECK(r.ticket_cancelled(lane.state));
            r.complete_native(reused.state, {});
            tickets[0]->cancel(); CHECK(r.pending_cancelled(pending[0]));
            stats = {}; stats.prompt_tokens = 3; stats.finish = "cancelled";
            r.refuse_pending(pending[0], stats);
            refused = false;
            try { r.refuse_pending(pending[0], stats); } catch (const std::invalid_argument&) { refused = true; }
            CHECK(refused && r.pending_count() == 4 && q.snapshot().cancelled == 1);
            r.shutdown(); CHECK(!r.step());
            CHECK(r.pending_count() == 0 && r.live() == 0 && q.snapshot().running == 0);
            CHECK(q.snapshot().completed + q.snapshot().cancelled + q.snapshot().failed == 7);
        }
        {
            // Destruction settles active, pending and the single reservation.
            FakeEngine e; e.limits.owner_control = true; sv::GenerationQueue q;
            ss::Policy p; p.enabled = false; p.store = false;
            sv::SessionHooks h; h.disable_native_cache = true; h.native_validate = [](const auto&) {};
            h.control_turn = [](sv::SessionRuntime&) {};
            {
                sv::SessionRuntime r(q, e, e.store, p, h);
                for (unsigned i = 0; i < 4; ++i) CHECK(q.submit(job()));
                CHECK(r.reserve_fifo()); const auto a = r.hold_reservation(); (void)r.promote(a);
                CHECK(r.reserve_fifo()); (void)r.hold_reservation();
                CHECK(r.reserve_fifo()); (void)r.hold_reservation();
                CHECK(r.reserve_fifo());
            }
            CHECK(q.snapshot().running == 0 && q.snapshot().cancelled == 4 && e.releases == 1);
        }
        {
            // An escaping native turn may have several unactivated candidates
            // and a live peer. Cleanup must finish each original ticket once.
            FakeEngine e; e.limits.owner_control = true; sv::GenerationQueue q;
            ss::Policy p; p.enabled = false; p.store = false;
            sv::SessionHooks h; h.disable_native_cache = true; h.native_validate = [](const auto&) {};
            h.drain_native_on_shutdown = true; h.native_drained = [] { return false; };
            ss::KvHandle active;
            sv::SessionRuntime* owner = nullptr;
            unsigned failures = 0;
            h.failed = [&] {
                ++failures;
                sv::GenerationStats stats; stats.prompt_tokens = 3; stats.generated_tokens = 2; stats.cycles = 17;
                owner->complete_native(active, stats, "native primary failure");
            };
            h.control_turn = [&](sv::SessionRuntime& r) {
                for (unsigned i = 0; i < 5; ++i) {
                    CHECK(r.reserve_fifo()); const auto id = r.hold_reservation();
                    if (i == 0) active = r.promote(id).state;
                }
                CHECK(r.publish(active, std::array<std::uint32_t, 2>{71, 72}));
                throw std::runtime_error("native primary failure");
            };
            sv::SessionRuntime r(q, e, e.store, p, h); owner = &r;
            for (unsigned i = 0; i < 5; ++i) CHECK(q.submit(job()));
            bool failed = false;
            try { r.run(); } catch (const std::runtime_error& error) { failed = std::string(error.what()) == "native primary failure"; }
            CHECK(failed && failures == 1 && r.pending_count() == 0 && r.live() == 0 && e.releases == 1);
            CHECK(q.snapshot().running == 0 && q.snapshot().failed == 5 && q.snapshot().generated_tokens == 2);
        }
        {
            // Embedding rows on the native routes. FakeEngine advertises the capability but keeps the base
            // bind_embeds, which refuses a table: the injected bind failure.
            FakeEngine e; e.limits.owner_control = true; e.limits.embed_rows = true; e.limits.max_slots = 1;
            sv::GenerationQueue q;
            ss::Policy p; p.enabled = false; p.store = false;
            sv::SessionHooks h; h.disable_native_cache = true;
            h.control_turn = [](sv::SessionRuntime&) {};
            h.native_validate = [](const auto&) {};
            sv::SessionRuntime r(q, e, e.store, p, h);
            ss::EmbedInterner interner;
            ss::EmbedRows rows; rows.digest[0] = 9; rows.rows = 2; rows.width = 2; rows.data.assign(4, 0x3f80);
            const auto lease = interner.intern(rows);
            const auto table = std::make_shared<const ss::EmbedTable>(std::vector<ss::EmbedLease>{lease});
            const std::vector<std::uint32_t> ids{10, ss::embed_id(lease.handle(), 0), ss::embed_id(lease.handle(), 1)};
            const auto refused_as = [](auto&& call) {
                try { call(); } catch (const std::invalid_argument&) { return 1; } catch (const std::exception&) { return 2; }
                return 0;
            };
            // activate: a virtual id without a table is refused although native validation accepted the job
            auto bare = q.submit(job(ids)); CHECK(r.reserve_fifo());
            CHECK(refused_as([&] { (void)r.activate(0, true); }) == 1);
            CHECK(r.reservation() && r.live() == 0 && e.initializes == 0);
            r.refuse({}, "virtual id without a table"); CHECK(drain(bare).error == "virtual id without a table");
            // activate: the bind fails after the lease exists; the lease returns and the request is still refusable
            auto bound = job(ids); bound.embeds = table;
            auto failing = q.submit(bound); CHECK(r.reserve_fifo());
            for (unsigned attempt = 1; attempt <= 6; ++attempt) {
                CHECK(refused_as([&] { (void)r.activate(0, true); }) == 1);
                CHECK(r.reservation() && r.live() == 0);
                CHECK(e.initializes == attempt && e.releases == attempt);
            }
            r.refuse({}, "bind refused"); CHECK(drain(failing).error == "bind refused");
            // the only slot is free again
            auto text = q.submit(job()); CHECK(r.reserve_fifo());
            const auto lane = r.activate(0, true); CHECK(r.live() == 1);
            r.complete(lane.state, {}, 0); CHECK(r.live() == 0 && drain(text).error.empty());
            // promote: the same two cases; the pending entry survives the failure
            auto pending_bare = q.submit(job(ids)); CHECK(r.reserve_fifo());
            const auto a = r.hold_reservation();
            const auto before_bare = e.initializes;
            CHECK(refused_as([&] { (void)r.promote(a); }) == 1 && r.pending_count() == 1 && r.live() == 0);
            CHECK(e.initializes == before_bare);
            r.refuse_pending(a, {}, "virtual id without a table"); CHECK(drain(pending_bare).error == "virtual id without a table");
            auto pending_bound = q.submit(bound); CHECK(r.reserve_fifo());
            const auto b = r.hold_reservation();
            const auto before_bound = e.releases;
            for (unsigned attempt = 1; attempt <= 6; ++attempt) {
                CHECK(refused_as([&] { (void)r.promote(b); }) == 1 && r.pending_count() == 1 && r.live() == 0);
                CHECK(e.releases == before_bound + attempt);
            }
            r.refuse_pending(b, {}, "bind refused"); CHECK(drain(pending_bound).error == "bind refused");
            auto last = q.submit(job()); CHECK(r.reserve_fifo());
            const auto c = r.hold_reservation();
            const auto promoted = r.promote(c); CHECK(r.live() == 1 && r.pending_count() == 0);
            r.complete(promoted.state, {}, 0); CHECK(drain(last).error.empty());
            CHECK(q.snapshot().running == 0 && q.snapshot().queued == 0);
        }
        {
            // Native hooks cannot bypass the engine's embed capability, with or without a table.
            FakeEngine e; e.limits.owner_control = true; e.limits.embed_rows = false;
            sv::GenerationQueue q;
            ss::Policy p; p.enabled = false; p.store = false;
            sv::SessionHooks h; h.disable_native_cache = true;
            h.control_turn = [](sv::SessionRuntime&) {};
            h.native_validate = [](const auto&) {};
            sv::SessionRuntime r(q, e, e.store, p, h);
            ss::EmbedInterner interner;
            ss::EmbedRows rows; rows.rows = 1; rows.width = 1; rows.data = {0x3f80};
            const auto lease = interner.intern(rows);
            const auto table = std::make_shared<const ss::EmbedTable>(std::vector<ss::EmbedLease>{lease});
            for (const bool with_table : {false, true}) for (const bool pending : {false, true}) {
                auto request = job({ss::embed_id(lease.handle(), 0)});
                if (with_table) request.embeds = table;
                auto ticket = q.submit(request); CHECK(r.reserve_fifo());
                const auto held = pending ? r.hold_reservation() : sv::PendingSession{};
                bool refused = false;
                try { if (pending) (void)r.promote(held); else (void)r.activate(0, true); }
                catch (const std::invalid_argument&) { refused = true; }
                CHECK(refused && e.initializes == 0 && e.releases == 0 && r.live() == 0);
                if (pending) r.refuse_pending(held, {}, "unsupported embeds");
                else r.refuse({}, "unsupported embeds");
                CHECK(drain(ticket).error == "unsupported embeds");
            }
            CHECK(q.snapshot().running == 0 && r.pending_count() == 0);
        }
        std::cout << "session runtime checks passed\n";
        return 0;
    } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
