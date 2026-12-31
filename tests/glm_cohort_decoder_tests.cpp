// GLM served through the shared multi-request decoder (src/glm/serve/glm_cohort_decoder.hpp) on a fake GLM engine:
// - every request's ids equal its run alone (greedy), at 1 / 2 / 4 / 8 requests, with the MTP drafter chain (kmax 3)
//   and without drafts (plain steps), and drafts are verified and accepted on the drafted route;
// - prompts are prefilled in the lead's chunks (calls start at multiples of the chunk, `last` only on the final one);
//   with the solo-prefill policy (default) a prompt read while no other lane decodes is ONE whole call (the rank CLI's
//   geometry, admitted to the FAST ladder with the CLI's call rows), a prompt read beside decoding lanes keeps the
//   chunks to its end, and every request's ids still equal its solo run;
// - on a two-rank pair (ReplicatedCohort + follow_cohort over an in-memory link) both ranks' engines receive exactly
//   the same calls in the same order and every request's ids still equal its solo run.
#include "glm/serve/glm_cohort_decoder.hpp"
#include "strix/dist/transport.hpp"
#include "strix/exec/linear_workspace.hpp"
#include "strix/serve/forward_graphs.hpp"
#include "strix/serve/cohort_decode.hpp"
#include "strix/serve/cohort_lane_store.hpp"
#include "strix/serve/replicated_cohort.hpp"
#include "strix/serve/step_planner.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <deque>
#include <functional>
#include <iostream>
#include <memory>
#include <mutex>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace {

namespace gs = strix::glm::serve;
namespace sv = strix::serve;

int failures = 0;
void check(bool value, const std::string& label) {
    if (!value) {
        ++failures;
        std::cerr << "FAIL: " << label << '\n';
    }
}

constexpr std::uint32_t kVocab = 97;

// The target: the next id depends only on the slot's own context (batch invariant by construction).
std::uint32_t next_id(const std::vector<std::uint32_t>& ctx) {
    const std::uint32_t a = ctx.empty() ? 0U : ctx.back();
    const auto parity = static_cast<std::uint32_t>(ctx.size() % 2U);
    return (a * 5U + 1U + parity * (a % 2U)) % kVocab;
}
// The drafter: the target's id, wrong on every third context length.
std::uint32_t guess(const std::vector<std::uint32_t>& ctx) {
    const std::uint32_t t = next_id(ctx);
    return ctx.size() % 3U == 0U ? (t + 1U) % kVocab : t;
}

// Fake engine with the EngineOps surface the adapter uses; logs every call (the pair test compares both ranks).
struct FakeGlm {
    explicit FakeGlm(std::uint32_t slots, std::uint32_t chunk) : ctx(slots), spec(slots), chunk_rows(chunk), pending_(slots) {}
    std::vector<std::vector<std::uint32_t>> ctx;  // per slot: committed tokens (prompt, then kept rows)
    std::vector<gs::SlotSpec> spec;
    std::uint32_t chunk_rows;
    std::vector<gs::WireRow> staged;
    std::vector<std::string> log;
    unsigned draft_batches = 0, target_rows = gs::kMaxRows;
    std::uint64_t accepted_drafts = 0, prefill_calls = 0, last_flags = 0, step_calls = 0, verify_calls = 0;
    bool chunk_ok = true;
    // Solo-prefill policy bound (CohortDecoderConfig::solo_whole_prompt): a call longer than the chunk is admitted only
    // as the prompt's final call (a solo prompt, or a solo suffix after a restore), starting at a chunk multiple.
    bool allow_whole = false;
    std::uint64_t whole_calls = 0;
    std::vector<bool> closed = std::vector<bool>(ctx.size(), false);  // per slot: a whole call ended its prompt

    void note(const std::string& s) { log.push_back(s); }
    void reset(std::uint32_t slot) {
        note("reset " + std::to_string(slot));
        ctx.at(slot).clear();
        spec.at(slot) = {};
        closed.at(slot) = false;
    }
    std::uint32_t append_prompt(std::uint32_t slot, std::span<const std::uint32_t> tokens, std::uint64_t pos0) {
        if (pos0 != ctx.at(slot).size()) throw std::logic_error("prefill at a wrong position");
        if (closed.at(slot)) chunk_ok = false;  // a prompt call after the whole call
        if (chunk_rows != 0U && tokens.size() > chunk_rows) {
            if (!allow_whole || pos0 % chunk_rows != 0U) chunk_ok = false;
            ++whole_calls;
            closed[slot] = true;
        } else if (chunk_rows != 0U && pos0 % chunk_rows != 0U) {
            chunk_ok = false;
        }
        ++prefill_calls;
        ctx[slot].insert(ctx[slot].end(), tokens.begin(), tokens.end());
        return next_id(ctx[slot]);
    }
    std::uint32_t prefill(std::uint32_t slot, std::span<const std::uint32_t> tokens, std::uint64_t pos0) {
        note("prefill " + std::to_string(slot) + " " + std::to_string(pos0) + " " + std::to_string(tokens.size()));
        spec.at(slot) = {};
        return append_prompt(slot, tokens, pos0);
    }
    std::uint32_t prefill_mtp(std::uint32_t slot, std::span<const std::uint32_t> tokens, std::uint64_t pos0, bool last) {
        note("prefill_mtp " + std::to_string(slot) + " " + std::to_string(pos0) + " " + std::to_string(tokens.size()) +
             (last ? " last" : ""));
        spec.at(slot) = {};
        const std::uint32_t y0 = append_prompt(slot, tokens, pos0);
        if (last) {
            ++last_flags;
            seed(slot, y0);
        }
        return y0;
    }
    void seed(std::uint32_t slot, std::uint32_t pending) {
        auto& st = spec[slot];
        st = {};
        st.seeded = true;
        st.p = ctx[slot].size();
        auto c = ctx[slot];
        c.push_back(pending);
        st.drafts.push_back(guess(c));
        st.conf.push_back(0.7F);
    }
    std::vector<std::uint32_t> step(std::span<const gs::WireRow> rows) {
        if (rows.size() > target_rows) throw std::logic_error("step exceeds the physical row budget");
        ++step_calls;
        std::string s = "step";
        std::vector<std::uint32_t> out;
        for (std::size_t r = 0; r < rows.size(); ++r) {
            if (r != 0U && rows[r].slot <= rows[r - 1U].slot) throw std::logic_error("step rows not in slot order");
            auto& c = ctx.at(rows[r].slot);
            if (rows[r].pos != c.size()) throw std::logic_error("step row at a wrong position");
            c.push_back(rows[r].token);
            out.push_back(next_id(c));
            spec[rows[r].slot] = {};
            s += " " + std::to_string(rows[r].slot) + ":" + std::to_string(rows[r].token);
        }
        note(s);
        return out;
    }
    [[nodiscard]] const gs::SlotSpec& spec_state(std::uint32_t slot) const { return spec.at(slot); }
    std::uint32_t spec_draft(std::uint32_t slot) {
        note("spec_draft " + std::to_string(slot));
        auto& st = spec.at(slot);
        if (!st.seeded || st.disabled || st.drafts.empty()) throw std::logic_error("spec_draft: no chain");
        // the chain's context: committed rows, the pending token (the one before the first draft), the drafts so far
        auto c = ctx[slot];
        c.push_back(pending_.at(slot));
        c.insert(c.end(), st.drafts.begin(), st.drafts.end());
        st.drafts.push_back(guess(c));
        st.conf.push_back(0.6F);
        return st.drafts.back();
    }
    void spec_draft_batch(std::span<const std::uint32_t> slots) {
        if (slots.size() < 2 || !std::ranges::is_sorted(slots) || std::ranges::adjacent_find(slots) != slots.end())
            throw std::logic_error("draft batch must contain distinct slots in ascending order");
        ++draft_batches;
        note("draft batch " + std::to_string(slots.size()));
        for (const auto slot : slots) (void)spec_draft(slot);
    }
    gs::SpecStageOut spec_stage(std::span<const gs::WireRow> rows) {
        if (rows.size() > target_rows) throw std::logic_error("verify exceeds the physical row budget");
        ++verify_calls;
        std::string s = "verify";
        gs::SpecStageOut out;
        for (std::size_t r = 0; r < rows.size(); ++r) {
            if (r != 0U && rows[r].slot < rows[r - 1U].slot) throw std::logic_error("verify windows not in slot order");
            const bool head = r == 0U || rows[r].slot != rows[r - 1U].slot;
            auto c = ctx.at(rows[r].slot);
            if (head && rows[r].pos != c.size()) throw std::logic_error("verify window at a wrong position");
            if (!head && rows[r].pos != rows[r - 1U].pos + 1U) throw std::logic_error("verify rows not consecutive");
            // the window's rows up to this one
            std::size_t h = r;
            while (h != 0U && rows[h - 1U].slot == rows[r].slot) --h;
            for (std::size_t k = h; k <= r; ++k) c.push_back(rows[k].token);
            out.id.push_back(next_id(c));
            out.flag.push_back(0U);
            if (tamper) tamper(r, out.id.back(), out.flag.back());
            s += " " + std::to_string(rows[r].slot) + ":" + std::to_string(rows[r].token);
        }
        staged.assign(rows.begin(), rows.end());
        note(s);
        return out;
    }
    void spec_keep(std::uint32_t slot, std::uint32_t row0, std::uint64_t p, std::uint32_t kept,
                   std::span<const std::uint32_t> cu) {
        note("keep " + std::to_string(slot) + " " + std::to_string(row0) + " " + std::to_string(kept) + " " +
             std::to_string(cu.size()));
        auto& c = ctx.at(slot);
        if (p != c.size() || row0 + kept > staged.size() || staged[row0].slot != slot)
            throw std::logic_error("keep of a wrong window");
        for (std::uint32_t j = 0; j < kept; ++j) c.push_back(staged[row0 + j].token);
        accepted_drafts += kept - 1U;
        spec[slot] = {};
        if (cu.empty()) return;
        if (cu.size() != kept) throw std::logic_error("catch-up pairs != kept rows");
        pending_.at(slot) = cu.back();
        seed(slot, cu.back());
    }
    unsigned keep_batches = 0;
    void spec_keep_batch(std::span<const gs::SpecKeep> keeps) {
        unsigned rows = 0;
        for (std::size_t i = 0; i < keeps.size(); ++i) {
            const auto& k = keeps[i];
            if (i != 0 && k.slot <= keeps[i - 1].slot) throw std::logic_error("catch-up batch not in slot order");
            rows += k.keep;
            spec_keep(k.slot, k.row0, k.pos, k.keep, k.catch_up);
        }
        if (rows > gs::kMaxRows) throw std::logic_error("catch-up batch exceeds the verify budget");
        if (keeps.size() > 1) ++keep_batches;
    }
    std::vector<std::uint32_t> pending_;
    // Scripted verify output (flag tests): called per verify row, by its index in the call, to replace the id / flag.
    std::function<void(std::size_t, std::uint32_t&, std::uint32_t&)> tamper;
};

// prefill_mtp's seed records the pending token for spec_draft's context
struct Engine : FakeGlm {
    using FakeGlm::FakeGlm;
    std::uint32_t prefill_mtp(std::uint32_t slot, std::span<const std::uint32_t> tokens, std::uint64_t pos0, bool last) {
        const std::uint32_t y0 = FakeGlm::prefill_mtp(slot, tokens, pos0, last);
        if (last) pending_.at(slot) = y0;
        return y0;
    }
};

template <class Base>
struct DeferredContext : Base {
    using Base::Base;
    using Base::staged;
    using Base::ctx;
    using Base::pending_;
    struct Capture {
        gs::WireRow row;
        std::uint32_t successor;
    };
    std::vector<Capture> saved;
    std::uint64_t retained_rows = 0, reseed_rows = 0;

    void keep_deferred_draft_context(const gs::WireRow& row, std::uint32_t index, std::size_t destination) {
        if (staged.at(index) != row) throw std::logic_error("wrong verify row retained");
        this->spec_keep(row.slot, index, row.pos, 1U, {});
        if (destination >= saved.size()) saved.resize(destination + 1U);
        saved[destination] = {row, next_id(ctx.at(row.slot))};
        ++retained_rows;
        this->note("stash " + std::to_string(row.slot) + " " + std::to_string(row.pos));
    }

    void reseed_draft_context(std::uint32_t slot, std::size_t source, std::uint64_t pos,
                             std::span<const std::uint32_t> tokens) {
        const auto& context = ctx.at(slot);
        if (pos + tokens.size() != context.size()) throw std::logic_error("stale draft frontier");
        for (std::size_t i = 0; i < tokens.size(); ++i) {
            const auto& image = saved.at(source + i);
            if (image.row.slot != slot || image.row.pos != pos + i ||
                image.row.token != context.at(static_cast<std::size_t>(pos) + i) || image.successor != tokens[i])
                throw std::logic_error("reseed used the wrong retained row");
        }
        pending_.at(slot) = tokens.back();
        this->seed(slot, tokens.back());
        reseed_rows += tokens.size();
        this->note("reseed " + std::to_string(slot) + " " + std::to_string(pos) + " " + std::to_string(tokens.size()));
    }
};
using DeferredEngine = DeferredContext<Engine>;

// The grouped prompt pass (EngineOps::prefill_mtp_group): one call for several whole prompts; each member's state and
// seed are those of its prefill_mtp(slot, prompt, 0, last) (the engine contract), so ids must still equal solo runs.
struct GroupEngine : Engine {
    using Engine::Engine;
    std::uint64_t group_calls = 0, grouped_members = 0, group_rows = 0, max_rows = 64;
    bool supported = true, member_ok = true;
    [[nodiscard]] bool prefill_group_supported() const { return supported; }
    [[nodiscard]] std::uint64_t prefill_group_rows() const { return max_rows; }
    void prefill_mtp_group(std::span<const std::uint32_t> slots, std::span<const std::span<const std::uint32_t>> prompts,
                           std::span<std::uint32_t> firsts) {
        std::string s = "group";
        std::uint64_t rows = 0;
        for (std::size_t i = 0; i < slots.size(); ++i) {
            s += " " + std::to_string(slots[i]) + ":" + std::to_string(prompts[i].size());
            if (!ctx.at(slots[i]).empty() || (chunk_rows != 0U && prompts[i].size() > chunk_rows)) member_ok = false;
            rows += prompts[i].size();
        }
        note(s);
        if (rows > max_rows) member_ok = false;
        ++group_calls;
        grouped_members += slots.size();
        group_rows += rows;
        for (std::size_t i = 0; i < slots.size(); ++i) firsts[i] = Engine::prefill_mtp(slots[i], prompts[i], 0U, true);
    }
};

std::vector<std::uint32_t> solo(const sv::CohortRequest& r) {
    std::vector<std::uint32_t> c = r.prompt, out;
    while (out.size() < r.max_tokens) {
        const std::uint32_t t = next_id(c);
        out.push_back(t);
        c.push_back(t);
        if (std::ranges::find(r.stop, t) != r.stop.end()) break;
    }
    return out;
}

std::vector<sv::CohortRequest> requests(std::uint32_t count) {
    std::vector<sv::CohortRequest> out;
    for (std::uint32_t i = 0; i < count; ++i) {
        sv::CohortRequest r;
        r.id = 100U + i;
        const std::uint32_t len = 3U + (i * 7U) % 19U;
        for (std::uint32_t k = 0; k < len; ++k) r.prompt.push_back((i * 13U + k * 5U) % kVocab);
        r.max_tokens = 24U + (i * 17U) % 40U;
        if (i % 3U == 2U) r.stop = {(i * 7U) % kVocab};
        r.retain = false;
        out.push_back(r);
    }
    return out;
}

void check_results(const std::vector<sv::CohortResult>& res, const std::vector<sv::CohortRequest>& reqs,
                   const std::string& name) {
    check(res.size() == reqs.size(), name + ": every request finished");
    for (const auto& r : res) {
        const auto it = std::ranges::find_if(reqs, [&](const sv::CohortRequest& q) { return q.id == r.id; });
        check(it != reqs.end() && r.error.empty(), name + ": request " + std::to_string(r.id) + " ran (" + r.error + ")");
        if (it != reqs.end()) check(r.ids == solo(*it), name + ": request " + std::to_string(r.id) + " ids == solo");
    }
}

gs::CohortDecoderConfig config(std::uint32_t kmax, std::uint32_t chunk, bool eager = true) {
    gs::CohortDecoderConfig c;
    c.eager_drafts = eager;
    c.slots = 8;
    c.capacity = 4096;
    c.mtp = kmax != 0U;
    c.kmax = kmax;
    c.prefill_chunk = chunk;
    return c;
}

void run_single(std::uint32_t n, std::uint32_t kmax, std::uint32_t chunk, bool eager = true, bool solo_whole = true) {
    const std::string name = "single n=" + std::to_string(n) + " kmax=" + std::to_string(kmax) + " chunk=" +
                             std::to_string(chunk) + (eager ? " eager" : " lazy") + (solo_whole ? "" : " chunked");
    std::cerr << name << '\n';
    Engine eng(8, chunk);
    eng.allow_whole = solo_whole;
    auto cc = config(kmax, chunk, eager);
    cc.solo_whole_prompt = solo_whole;
    auto backend = gs::make_glm_cohort(eng, cc);
    sv::CohortDecoder dec(*backend, gs::glm_cohort_scheduling(cc));
    const auto reqs = requests(n);
    for (const auto& r : reqs) dec.submit(r);
    dec.run();
    check_results(dec.take_finished(), reqs, name);
    check(eng.chunk_ok, name + ": prefill calls start at multiples of the chunk and read at most one chunk");
    if (kmax != 0U) {
        check(eng.last_flags == n, name + ": one `last` prefill call per prompt");
        check(eng.verify_calls != 0U, name + ": the drafted route verifies windows");
        if (n <= 2U) check(eng.accepted_drafts != 0U, name + ": drafts are accepted");
    } else {
        check(eng.verify_calls == 0U && eng.step_calls != 0U, name + ": no drafter: plain steps only");
    }
}

// In-memory two-rank transport: whole messages, in order, per direction.
struct Wire {
    std::mutex m;
    std::condition_variable cv;
    std::deque<std::vector<std::byte>> q[2];
    bool aborted = false;
};

class QueueTransport final : public strix::dist::Transport {
public:
    QueueTransport(std::shared_ptr<Wire> wire, int rank) : wire_(std::move(wire)), rank_(rank) {}
    void send(std::span<const std::byte> message) override {
        std::lock_guard lock(wire_->m);
        if (wire_->aborted) throw std::runtime_error("link aborted");
        wire_->q[1 - rank_].emplace_back(message.begin(), message.end());
        wire_->cv.notify_all();
    }
    void receive(std::span<std::byte> message) override {
        std::unique_lock lock(wire_->m);
        wire_->cv.wait(lock, [&] { return wire_->aborted || !wire_->q[rank_].empty(); });
        if (wire_->q[rank_].empty()) throw std::runtime_error("link aborted");
        auto got = std::move(wire_->q[rank_].front());
        wire_->q[rank_].pop_front();
        if (got.size() != message.size()) throw std::runtime_error("message size mismatch");
        std::memcpy(message.data(), got.data(), got.size());
    }
    void exchange(std::span<const std::byte> out, std::span<std::byte> in) override {
        send(out);
        receive(in);
    }
    [[nodiscard]] std::string name() const override { return "test-queue"; }
    [[nodiscard]] bool supports_peer_abort() const noexcept override { return true; }
    void abort(const std::string&) override {
        std::lock_guard lock(wire_->m);
        wire_->aborted = true;
        wire_->cv.notify_all();
    }

private:
    std::shared_ptr<Wire> wire_;
    int rank_;
};

constexpr std::size_t kShard = (kVocab + 1U) / 2U;

std::array<float, 2U * kShard> sample_scores(std::uint32_t top) {
    std::array<float, 2U * kShard> scores{};
    scores.fill(-10.0F);
    scores[top] = 2.0F;
    scores[(top + 9U) % kVocab] = 1.8F;
    return scores;
}

struct ScoredEngine : GroupEngine {
    ScoredEngine(std::uint32_t slots, QueueTransport& wire, bool lead, std::uint32_t chunk = 32U)
        : GroupEngine(slots, chunk), link(wire), selecting(lead) {}

    QueueTransport& link;
    bool selecting, device_candidate = true;
    sv::PairScoreRows gather;
    std::vector<gs::WireRow> retained;
    std::vector<std::uint32_t> ids;
    std::vector<float> shard;
    std::span<const float> scores;
    std::uint32_t max_retained = 0, batches = 0, max_batched = 0, reseeded = 0;

    gs::SpecStageOut spec_stage(std::span<const gs::WireRow> rows) {
        auto out = FakeGlm::spec_stage(rows);
        ids = out.id;
        return out;
    }
    void begin_cohort_scores(std::size_t rows, std::size_t scored) {
        retained.resize(rows);
        shard.assign(scored * kShard, 0.0F);
        max_retained = std::max(max_retained, static_cast<std::uint32_t>(rows));
    }
    void save_cohort_pass(std::uint32_t offset, std::uint32_t rows, std::span<const sv::ScoreRowCopy> copies) {
        std::ranges::copy(std::span(staged).first(rows), retained.begin() + offset);
        for (const auto& copy : copies) {
            for (std::uint32_t i = 0; i < copy.rows; ++i) {
                const auto row = sample_scores(ids.at(copy.source + i));
                const auto slice = std::span(row).subspan(selecting ? 0U : kShard, kShard);
                auto dest = std::span(shard).subspan((copy.destination + i) * kShard, kShard);
                std::ranges::copy(slice, dest.begin());
            }
        }
    }
    void finish_cohort_scores() {
        // A frame deliberately ends inside a vocabulary row.
        scores = gather.gather(shard, kShard, true, selecting, 37U, [&](auto send, auto receive) {
            link.exchange(std::as_bytes(send), std::as_writable_bytes(receive));
        });
    }
    [[nodiscard]] std::uint32_t cohort_vocabulary() const { return kVocab; }
    [[nodiscard]] std::span<const float> cohort_score_row(std::uint32_t row) const {
        return scores.subspan(row * 2U * kShard, kVocab);
    }
    [[nodiscard]] bool cohort_device_sampling() const { return device_candidate; }
    void sample_cohort_windows(std::span<sv::CohortSampleWindow> windows) {
        if (!selecting) throw std::logic_error("follower must not select from a lead-only score image");
        ++batches;
        max_batched = std::max(max_batched, static_cast<std::uint32_t>(windows.size()));
        for (auto& window : windows) {
            // Host stand-in for the device's compact prefix reply. No counters belong to the fake selector.
            for (std::size_t r = 0;; ++r) {
                const bool proposed = r < window.drafts.size();
                const auto position = window.position + r;
                const auto row = cohort_score_row(window.lane + static_cast<std::uint32_t>(r));
                strix::TokenDraft proposal;
                if (proposed) {
                    const double mass = 1.0;
                    proposal.position = position;
                    proposal.token = window.drafts[r];
                    proposal.distribution = strix::make_token_distribution_from_probabilities(
                        std::span(&proposal.token, 1U), std::span(&mass, 1U));
                }
                auto pick = window.sampler->decide_uncounted(row, position, proposed ? &proposal : nullptr);
                const bool stop = std::ranges::find(window.stop, pick.token) != window.stop.end();
                if (!proposed || !pick.accepted || stop) {
                    if (window.sampler->coupled()) pick = strix::TokenDecision{pick.token};
                    window.result = {static_cast<std::uint32_t>(r + 1U), pick};
                    break;
                }
            }
        }
    }
    std::uint32_t sample_cohort_first(std::uint32_t slot, std::uint32_t greedy, strix::TokenSampler& sampler,
                                      std::uint64_t position) {
        const auto row = sample_scores(greedy);
        const auto logits = std::span(row).subspan(selecting ? 0U : kShard, kShard);
        const auto result = sv::decide_pair_window(selecting, kShard, kVocab, selecting ? &sampler : nullptr,
            position, {}, 1U, [&](auto) { return logits; },
            [&](auto send, auto receive) { link.exchange(std::as_bytes(send), std::as_writable_bytes(receive)); },
            [&](auto send, auto receive) { link.exchange(std::as_bytes(send), std::as_writable_bytes(receive)); });
        const auto token = result.tokens.at(0);
        if (token != greedy) {
            ++reseeded;
            seed(slot, token);
            pending_.at(slot) = token;
        }
        note("sample first " + std::to_string(slot) + " " + std::to_string(token));
        return token;
    }
    void spec_keep_batch(std::span<const gs::SpecKeep> keeps) {
        if (keeps.front().retained_pass_end == 0U) {
            FakeGlm::spec_keep_batch(keeps);
            return;
        }
        staged.swap(retained);
        FakeGlm::spec_keep_batch(keeps);
        staged.swap(retained);
        for (const auto& keep : keeps)
            note("sample commit " + std::to_string(keep.slot) + " " + std::to_string(keep.catch_up.back()));
    }
};

std::vector<std::uint32_t> solo_sampled(const sv::CohortRequest& request) {
    strix::TokenSampler sampler(request.sampling, request.sampler_options);
    auto context = request.prompt;
    std::vector<std::uint32_t> output;
    while (output.size() < request.max_tokens) {
        const auto row = sample_scores(next_id(context));
        const auto token = sampler.decide(std::span(row).first(kVocab), context.size(), nullptr).token;
        output.push_back(token);
        context.push_back(token);
        if (std::ranges::find(request.stop, token) != request.stop.end()) break;
    }
    return output;
}

void run_sampled_pair(std::uint32_t n, strix::SampledAcceptance acceptance, bool device_candidate = true) {
    const std::string name = "scored pair n=" + std::to_string(n) +
        (acceptance == strix::SampledAcceptance::coupled ? " coupled" : " rejection") +
        (device_candidate ? " device fixture" : " host fallback");
    std::cerr << name << '\n';
    auto wire = std::make_shared<Wire>();
    QueueTransport t0(wire, 0), t1(wire, 1);
    ScoredEngine e0(n, t0, true), e1(n, t1, false);
    e0.device_candidate = e1.device_candidate = device_candidate;
    auto cc = config(3U, 32U);
    cc.slots = n;
    cc.lane_spec = sv::PairLaneSpec::speculate;
    cc.batch_mtp = true;
    cc.sparse_drafts = true;
    cc.sampled_windows = true;
    auto b0 = gs::make_glm_cohort(e0, cc);
    auto b1 = gs::make_glm_cohort(e1, cc);
    sv::ReplicaOptions options;
    options.collective_reads = true;
    options.window_scores_on_lead = true;
    std::string follower_error;
    std::thread follower([&] {
        try {
            (void)sv::follow_cohort(*b1, t1, options);
        } catch (const std::exception& e) {
            follower_error = e.what();
        }
    });

    auto reqs = requests(n);
    for (std::size_t i = 0; i < reqs.size(); ++i) {
        if (i % 5U == 4U) continue;  // greedy and sampled windows share a physical pass
        auto& r = reqs[i];
        r.sampling = {0.6F, 2U, 1.0F, 0.0F, i + 41U};
        r.sampler_options.acceptance = acceptance;
        if (!device_candidate && acceptance == strix::SampledAcceptance::coupled)
            r.sampler_options.force_reject_row = 0U;
        if (i % 3U == 1U) r.stop = {next_id(r.prompt)};
    }
    std::vector<sv::CohortResult> results;
    try {
        sv::ReplicatedCohort rep(*b0, t0, options);
        auto schedule = gs::glm_cohort_scheduling(cc);
        schedule.max_draft_by_live.assign(n, 2U);
        sv::CohortDecoder dec(rep, std::move(schedule));
        for (const auto& r : reqs) dec.submit(r);
        dec.run();
        results = dec.take_finished();
        rep.close();
    } catch (const std::exception& e) {
        check(false, name + ": rank 0 threw " + e.what());
        t0.abort("rank 0 failed");
    }
    follower.join();
    check(follower_error.empty(), name + ": rank 1 finished cleanly (" + follower_error + ")");
    check(results.size() == reqs.size(), name + ": every request finished");
    for (const auto& result : results) {
        const auto& r = reqs.at(static_cast<std::size_t>(result.id - 100U));
        check(result.error.empty() && !result.ids.empty(), name + ": request succeeded (" + result.error + ")");
        if (r.sampling.temperature == 0.0F)
            check(result.ids == solo(r), name + ": greedy ids match the reference");
        else if (acceptance == strix::SampledAcceptance::coupled)
            check(result.ids == solo_sampled(r), name + ": seeded sampled ids match serial sampling");
    }
    check(e0.log == e1.log && e0.ctx == e1.ctx, name + ": logits and commit inputs replayed on both ranks");
    check((e0.batches != 0U) == device_candidate && e1.batches == 0U, name + ": only rank 0 submits batched selection");
    if (n > gs::kMaxRows) {
        check(e0.max_retained > gs::kMaxRows, name + ": scores retained across physical passes");
        const bool batch_enabled = strix::envcfg::flag("STRIX_SERVE_BATCH_SAMPLED_WINDOWS", true);
        check((e0.max_batched > 1U) == (device_candidate && batch_enabled), name + ": A/B flag controls the selector's submission width");
        check(e0.reseeded > 0U && e0.reseeded == e1.reseeded, name + ": the sampled prompt token reseeds both ranks");
    }
}

// Returns the messages rank 1 handled. local = the served options (commit / release ride in the next call's frame).
std::uint64_t run_pair(std::uint32_t n, std::uint32_t kmax, bool local = true, bool eager = true, bool batch = false,
                       sv::PairLaneSpec lane_spec = sv::PairLaneSpec::legacy, bool pressure = false,
                       bool price_seeded_drafts = false) {
    const std::string name = "pair n=" + std::to_string(n) + " kmax=" + std::to_string(kmax) + (local ? " local" : " flush") +
                             (eager ? " eager" : " lazy");
    std::cerr << name << '\n';
    auto wire = std::make_shared<Wire>();
    QueueTransport t0(wire, 0), t1(wire, 1);
    const bool wide = lane_spec != sv::PairLaneSpec::legacy;
    const auto slots = wide ? n : 8U;
    Engine e0(slots, 4), e1(slots, 4);
    e0.allow_whole = e1.allow_whole = true;
    auto cc = config(kmax, 4, eager);
    cc.slots = slots;
    cc.lane_spec = lane_spec;
    cc.mtp = cc.mtp || wide;
    cc.batch_mtp = batch;
    cc.sparse_drafts = batch;
    cc.price_seeded_drafts = price_seeded_drafts;
    auto b0 = gs::make_glm_cohort(e0, cc);
    auto b1 = gs::make_glm_cohort(e1, cc);
    sv::ReplicaOptions options;
    options.local_ops = local;
    options.collective_reads = true;
    std::string follower_error;
    std::uint64_t messages = 0;
    std::thread follower([&] {
        try {
            messages = sv::follow_cohort(*b1, t1, options);
        } catch (const std::exception& e) {
            follower_error = e.what();
        }
    });
    std::vector<sv::CohortResult> res;
    auto reqs = requests(n);
    if (wide || pressure) for (auto& req : reqs) req.stop.clear();
    if (pressure) {
        reqs[0].prompt.assign(2U, 1U);
        reqs[0].max_tokens = 3U;
        reqs[1].prompt.assign(16U, 2U);
        reqs[1].max_tokens = 5U;
        reqs[2].prompt.assign(2U, 3U);
        reqs[2].max_tokens = 10U;
    }
    try {
        sv::ReplicatedCohort rep(*b0, t0, options);
        auto schedule = gs::glm_cohort_scheduling(cc);
        if (pressure) {
            schedule.admission = sv::QueueSelection::short_first;
            schedule.memory_budget = 26U;
            schedule.position_bytes = 1U;
        }
        if (lane_spec == sv::PairLaneSpec::speculate)
            check(sv::max_draft_for_live(schedule, n) != 0U, name + ": live-width cap permits drafts");
        sv::CohortDecoder dec(rep, std::move(schedule));
        const auto first = wide ? 0U : reqs.size() / 2;
        for (std::size_t i = 0; i < first; ++i) dec.submit(reqs[i]);
        if (pressure) dec.step();
        else if (!wide) for (int i = 0; i < 3; ++i) dec.step();
        for (std::size_t i = first; i < reqs.size(); ++i) dec.submit(reqs[i]);
        if (lane_spec == sv::PairLaneSpec::speculate) {
            bool drafted_at_width = false;
            for (unsigned step = 0; step < 512 && !drafted_at_width; ++step) {
                const auto before = e0.accepted_drafts;
                dec.step();
                drafted_at_width = dec.live() == n && e0.last_flags == n && e0.accepted_drafts > before;
            }
            check(drafted_at_width, name + ": accepted drafts while all lanes were decoding");
        }
        dec.run();
        res = dec.take_finished();
        if (pressure)
            check(dec.preemptions() == 1U && dec.recomputed_kv_rows() > 2U,
                  name + ": byte pressure replays committed decode rows on both ranks");
        if (wide) check(dec.peak_live() == n, name + ": reached requested live width");
        rep.close();
    } catch (const std::exception& e) {
        check(false, name + ": rank 0 threw " + e.what());
        t0.abort("rank 0 failed");
    }
    follower.join();
    check(follower_error.empty(), name + ": rank 1 finished cleanly (" + follower_error + ")");
    if (lane_spec == sv::PairLaneSpec::plain)
        check(e0.verify_calls == 0U && e0.step_calls > 0U, name + ": plain steps only");
    check_results(res, reqs, name);
    check(e0.log == e1.log, name + ": both ranks' engines made the same calls in the same order (" +
                                std::to_string(e0.log.size()) + " vs " + std::to_string(e1.log.size()) + ")");
    if (kmax != 0U) check(e0.accepted_drafts != 0U, name + ": drafts are accepted on the pair");
    if (batch && n > 1U) check(e0.keep_batches > 0 && e0.keep_batches == e1.keep_batches,
                     name + ": both ranks use the batched keep path");
    return messages;
}

template<class Ops>
std::vector<std::string> run_deferred_context_pair(sv::DraftContextPolicy policy) {
    constexpr std::uint32_t slots = 8U;
    auto cc = config(3U, 64U);
    cc.lane_spec = sv::PairLaneSpec::speculate;
    cc.lane_spec_regime = true;
    cc.batch_mtp = true;
    cc.draft_context = policy;
    auto schedule = gs::glm_cohort_scheduling(cc);
    schedule.exact_schedule = true;
    schedule.learn_cost = false;
    check(sv::max_draft_for_live(schedule, 4U) != 0U &&
          sv::max_draft_for_live(schedule, 5U) == 0U, "GLM pair retains the four-lane draft regime");

    Ops lead(slots, 64U), peer(slots, 64U);
    auto lead_backend = gs::make_glm_cohort(lead, cc);
    auto peer_backend = gs::make_glm_cohort(peer, cc);
    auto wire = std::make_shared<Wire>();
    QueueTransport t0(wire, 0), t1(wire, 1);
    sv::ReplicaOptions options;
    options.local_ops = true;
    options.collective_reads = true;
    std::string follower_error;
    std::thread follower([&] {
        try {
            (void)sv::follow_cohort(*peer_backend, t1, options);
        } catch (const std::exception& e) {
            follower_error = e.what();
            t1.abort(follower_error);
        }
    });
    try {
        sv::ReplicatedCohort pair(*lead_backend, t0, options);
        sv::CohortDecoder dec(pair, std::move(schedule));
        auto reqs = requests(slots);
        for (std::size_t i = 0; i < reqs.size(); ++i) {
            reqs[i].stop.clear();
            reqs[i].max_tokens = i < 4U ? 5U : 28U;
            dec.submit(reqs[i]);
        }
        dec.run();
        pair.close();
        check_results(dec.take_finished(), reqs, "draft-context pair");
        check(dec.peak_live() == slots && lead.accepted_drafts > 0U, "pair ran wide and verified drafts after shrinking");
    } catch (const std::exception& e) {
        check(false, std::string("deferred context lead: ") + e.what());
        t0.abort(e.what());
    }
    follower.join();
    check(follower_error.empty(), "deferred context peer: " + follower_error);
    check(lead.log == peer.log, "deferred context produced identical pair call order");
    if constexpr (requires { lead.retained_rows; }) {
        if (policy.rows_per_slot != 0U)
            check(lead.retained_rows > lead.reseed_rows && lead.reseed_rows > 0U,
                  "continuing lanes replay retained rows and completed lanes discard them");
        else
            check(lead.retained_rows == 0U && lead.reseed_rows == 0U, "OFF does no retention or reseed");
    }
    return lead.log;
}

// The pair's sampled capability admits the deferred draft context for its greedy lanes (G09b): sampled lanes run
// scored rounds (their tapes are always settled), greedy lanes defer while the cohort is wider than the draft regime.
// Greedy ids equal solo, coupled sampled ids equal serial sampling, both ranks make the same calls.
void deferred_context_sampled_pair() {
    using ScoredDeferred = DeferredContext<ScoredEngine>;
    constexpr std::uint32_t slots = 8U;
    const auto policy = sv::DraftContextPolicy::resolve(4U, true, true, true, slots, 64U, 16384U);
    check(policy.rows_per_slot != 0U && std::string_view(policy.reason) == "admitted-greedy-lanes",
          "sampled capability admits the tape for greedy lanes");
    auto cc = config(3U, 64U);
    cc.lane_spec = sv::PairLaneSpec::speculate;
    cc.lane_spec_regime = true;
    cc.batch_mtp = true;
    cc.sampled_windows = true;
    cc.draft_context = policy;
    auto schedule = gs::glm_cohort_scheduling(cc);
    schedule.exact_schedule = true;
    schedule.learn_cost = false;
    auto wire = std::make_shared<Wire>();
    QueueTransport t0(wire, 0), t1(wire, 1);
    ScoredDeferred lead(slots, t0, true, 64U), peer(slots, t1, false, 64U);
    auto lead_backend = gs::make_glm_cohort(lead, cc);
    auto peer_backend = gs::make_glm_cohort(peer, cc);
    sv::ReplicaOptions options;
    options.local_ops = true;
    options.collective_reads = true;
    options.window_scores_on_lead = true;
    std::string follower_error;
    std::thread follower([&] {
        try {
            (void)sv::follow_cohort(*peer_backend, t1, options);
        } catch (const std::exception& e) {
            follower_error = e.what();
            t1.abort(follower_error);
        }
    });
    auto reqs = requests(slots);
    for (std::size_t i = 0; i < reqs.size(); ++i) {
        auto& r = reqs[i];
        r.stop.clear();
        if (i < 2U) {  // sampled, short: the cohort then runs six greedy lanes, wider than the four-lane regime
            r.sampling = {0.6F, 2U, 1.0F, 0.0F, i + 41U};
            r.sampler_options.acceptance = strix::SampledAcceptance::coupled;
            r.max_tokens = 5U;
        } else {
            r.max_tokens = i < 4U ? 12U : 28U;  // then four greedy lanes draft again and replay their tapes
        }
    }
    std::vector<sv::CohortResult> results;
    try {
        sv::ReplicatedCohort pair(*lead_backend, t0, options);
        sv::CohortDecoder dec(pair, std::move(schedule));
        for (const auto& r : reqs) dec.submit(r);
        dec.run();
        results = dec.take_finished();
        pair.close();
    } catch (const std::exception& e) {
        check(false, std::string("sampled deferred context lead: ") + e.what());
        t0.abort(e.what());
    }
    follower.join();
    check(follower_error.empty(), "sampled deferred context peer: " + follower_error);
    check(results.size() == reqs.size(), "sampled deferred context: every request finished");
    for (const auto& result : results) {
        const auto& r = reqs.at(static_cast<std::size_t>(result.id - 100U));
        check(result.error.empty(), "sampled deferred context: request succeeded (" + result.error + ")");
        if (r.sampling.temperature == 0.0F) check(result.ids == solo(r), "sampled deferred context: greedy ids match solo");
        else check(result.ids == solo_sampled(r), "sampled deferred context: coupled sampled ids match serial sampling");
    }
    check(lead.log == peer.log && lead.ctx == peer.ctx, "sampled deferred context: identical pair calls and commits");
    check(lead.retained_rows > 0U && lead.reseed_rows > 0U, "greedy lanes deferred and replayed beside sampled capability");
}

// Opt-in per-request lookup in the GLM cohort (G09a): the shared lane drafter continues or replaces the MTP chain's
// proposal; ids stay the target's greedy picks, both ranks replay the same windows, each lane indexes only its own
// request. Returns the drafted / accepted totals.
std::pair<std::uint64_t, std::uint64_t> run_lookup_pair(bool lookup) {
    const std::string name = std::string("lookup pair ") + (lookup ? "on" : "off");
    auto cc = config(3U, 4U);
    cc.context_lookup = lookup;
    auto schedule = gs::glm_cohort_scheduling(cc);
    check(schedule.context_draft == lookup, name + ": scheduling binds the lookup switch");
    auto wire = std::make_shared<Wire>();
    QueueTransport t0(wire, 0), t1(wire, 1);
    Engine e0(8U, 4U), e1(8U, 4U);
    auto b0 = gs::make_glm_cohort(e0, cc);
    auto b1 = gs::make_glm_cohort(e1, cc);
    sv::ReplicaOptions options;
    options.local_ops = true;
    options.collective_reads = true;
    std::string follower_error;
    std::thread follower([&] {
        try {
            (void)sv::follow_cohort(*b1, t1, options);
        } catch (const std::exception& e) {
            follower_error = e.what();
        }
    });
    auto reqs = requests(6U);
    std::vector<sv::CohortResult> res;
    try {
        sv::ReplicatedCohort rep(*b0, t0, options);
        sv::CohortDecoder dec(rep, std::move(schedule));
        for (const auto& r : reqs) dec.submit(r);
        dec.run();
        res = dec.take_finished();
        rep.close();
    } catch (const std::exception& e) {
        check(false, name + ": rank 0 threw " + e.what());
        t0.abort("rank 0 failed");
    }
    follower.join();
    check(follower_error.empty(), name + ": rank 1 finished cleanly (" + follower_error + ")");
    check_results(res, reqs, name);
    check(e0.log == e1.log && e0.ctx == e1.ctx, name + ": both ranks made the same calls and commits");
    std::pair<std::uint64_t, std::uint64_t> totals{};
    for (const auto& r : res) {
        totals.first += r.drafted;
        totals.second += r.accepted;
    }
    return totals;
}

void cohort_lookup() {
    const auto off = run_lookup_pair(false);
    const auto on = run_lookup_pair(true);
    check(off != on, "the lookup drafter changes the proposed windows (and only them)");
    std::cerr << "lookup pair drafted/accepted off " << off.first << "/" << off.second << " on " << on.first << "/"
              << on.second << '\n';
}

void deferred_draft_context() {
    constexpr auto admitted = sv::DraftContextPolicy::resolve(4U, true, true, false, 8U, 4096U, 16384U);
    static_assert(admitted.rows_per_slot == 256U && admitted.defers(5U) && !admitted.defers(4U));
    static_assert(sv::DraftContextPolicy::resolve(0U, true, true, false, 8U, 4096U, 16384U).rows_per_slot == 0U);
    static_assert(sv::DraftContextPolicy::resolve(4U, false, true, false, 8U, 4096U, 16384U).rows_per_slot == 0U);
    static_assert(sv::DraftContextPolicy::resolve(4U, true, false, false, 8U, 4096U, 16384U).rows_per_slot == 0U);
    // The sampled capability admits the tape (greedy lanes defer; sampled lanes never do).
    static_assert(sv::DraftContextPolicy::resolve(4U, true, true, true, 8U, 4096U, 16384U).rows_per_slot == 256U);
    static_assert(sv::DraftContextPolicy::resolve(4U, true, true, false, 4U, 4096U, 16384U).rows_per_slot == 0U);
    const auto incumbent = run_deferred_context_pair<Engine>({});
    check(run_deferred_context_pair<DeferredEngine>({}) == incumbent,
          "GLM draft-context OFF executes the incumbent call trace byte for byte");
    (void)run_deferred_context_pair<DeferredEngine>(admitted);
    deferred_context_sampled_pair();
    cohort_lookup();

    // Check bounded storage without making the engine fixture generate beyond the context.
    sv::DraftContextTape tape(2U, {1U, 1U, "admitted"});
    const std::array pass{1U};
    unsigned replays = 0;
    const auto replay = [&](std::uint32_t slot, std::size_t offset, std::uint64_t first,
                            std::span<const std::uint32_t> tokens) {
        check(slot == 1U && offset == 1U && first == 19U && tokens.size() == 1U && tokens[0] == 3U,
              "fallback reseeds the intact slot strip");
        ++replays;
    };
    check(tape.begin(2U, pass, replay), "wide cohort can defer in a one-lane physical pass");
    tape.append(1U, 19U, 3U, [&](std::size_t offset) { check(offset == 1U, "capture uses the slot strip"); });
    check(!tape.begin(2U, pass, replay) && replays == 1U && !tape.pending(1U),
          "full strip falls back and settles before the next verify");
}

void group_short_boundary() {
    for (const auto length : {256U, 257U}) {
        GroupEngine eng(8U, 512U);
        eng.max_rows = 512U;
        const auto cc = config(3U, 512U);
        auto backend = gs::make_glm_cohort(eng, cc);
        auto schedule = gs::glm_cohort_scheduling(cc);
        schedule.prompt_group = sv::PrefillGroupPolicy::from_env(
            [](const char* key) { return std::string_view(key) == "STRIX_SERVE_PREFILL_GROUP" ? "auto" : ""; },
            schedule.prompt_group.mode, schedule.prompt_group.short_rows);
        sv::CohortDecoder dec(*backend, std::move(schedule));
        auto reqs = requests(2U);
        for (auto& req : reqs) {
            req.prompt.resize(length, 17U);
            req.max_tokens = 3U;
            dec.submit(req);
        }
        dec.run();
        check_results(dec.take_finished(), reqs, "GLM 256-row group boundary");
        check(eng.group_calls == (length == 256U ? 1U : 0U),
              "GLM auto groups two 256-row prompts and declines 257");
    }
}

// Grouped prompt admission: requests that are ready together share one prefill_mtp_group call (STRIX_SERVE_PREFILL_GROUP
// auto); ids equal solo runs; every member is a whole prompt of at most one chunk; explicit off = no group call;
// an engine without the grouped MTP bootstrap reports one member (no grouping).
void run_group(std::uint32_t n, std::uint32_t chunk, bool on, bool supported = true) {
    const std::string name = "group n=" + std::to_string(n) + " chunk=" + std::to_string(chunk) + (on ? " on" : " off") +
                             (supported ? "" : " unsupported");
    std::cerr << name << '\n';
    GroupEngine eng(8, chunk);
    eng.supported = supported;
    eng.allow_whole = true;
    const auto cc = config(3U, chunk);
    auto backend = gs::make_glm_cohort(eng, cc);
    auto sched = gs::glm_cohort_scheduling(cc);
    check(sched.prompt_group.groups(), name + ": grouping is on by default for eligible GLM prefill");
    check(sched.prompt_group.short_rows == gs::kGroupShortRows, name + ": the GLM short-prompt limit");
    const auto cap = backend->prompt_group_capacity();
    check(cap.for_schedule(false, true).burst_rows == 0U, name + ": default scheduling keeps the old group window");
    check(cap.for_schedule(false, true, true, 512U).burst_rows == (supported ? std::min<std::uint64_t>(cap.rows, 512U) : 0U),
          name + ": only the exact chunked MTP bootstrap offers a burst");
    sched.prompt_group.explicit_mode = true;
    if (!on) sched.prompt_group.mode = sv::PrefillGroupPolicy::Mode::off;
    sv::CohortDecoder dec(*backend, std::move(sched));
    const auto reqs = requests(n);
    for (const auto& r : reqs) dec.submit(r);
    dec.run();
    check_results(dec.take_finished(), reqs, name);
    check(eng.chunk_ok, name + ": solo prefill calls start at multiples of the chunk");
    check(eng.member_ok, name + ": a group member is a fresh whole prompt of one chunk within the pass rows");
    check(eng.last_flags == n, name + ": one seeded bootstrap per prompt");
    const bool expect = on && supported && n >= 2U;
    if (expect) check(eng.group_calls != 0U && eng.grouped_members >= 2U * eng.group_calls, name + ": prompts ran grouped");
    else check(eng.group_calls == 0U, name + ": no group call");
    std::cerr << "  group calls " << eng.group_calls << ", members " << eng.grouped_members << ", prefill calls "
              << eng.prefill_calls << std::endl;
}

// The grouped pass on the pair: rank 1 replays the same group call (ReplicatedCohort / follow_cohort).
void run_group_pair(std::uint32_t n, bool packed_mtp = false) {
    const std::string name = "group pair n=" + std::to_string(n) + (packed_mtp ? " packed MTP" : "");
    std::cerr << name << '\n';
    auto wire = std::make_shared<Wire>();
    QueueTransport t0(wire, 0), t1(wire, 1);
    GroupEngine e0(8, 16), e1(8, 16);
    auto cc = config(3U, 16U);
    cc.batch_mtp = packed_mtp;
    auto b0 = gs::make_glm_cohort(e0, cc);
    auto b1 = gs::make_glm_cohort(e1, cc);
    sv::ReplicaOptions options;
    options.local_ops = true;
    options.collective_reads = true;
    std::string follower_error;
    std::thread follower([&] {
        try {
            (void)sv::follow_cohort(*b1, t1, options);
        } catch (const std::exception& e) {
            follower_error = e.what();
        }
    });
    std::vector<sv::CohortResult> res;
    const auto reqs = requests(n);
    try {
        sv::ReplicatedCohort rep(*b0, t0, options);
        auto sched = gs::glm_cohort_scheduling(cc);
        sv::CohortDecoder dec(rep, std::move(sched));
        for (const auto& r : reqs) dec.submit(r);
        dec.run();
        res = dec.take_finished();
        rep.close();
    } catch (const std::exception& e) {
        check(false, name + ": rank 0 threw " + e.what());
        t0.abort("rank 0 failed");
    }
    follower.join();
    check(follower_error.empty(), name + ": rank 1 finished cleanly (" + follower_error + ")");
    check_results(res, reqs, name);
    check(e0.group_calls != 0U, name + ": prompts ran grouped on the pair");
    check(e0.log == e1.log, name + ": both ranks made the same calls (group calls included)");
    if (packed_mtp) {
        check(e0.keep_batches > 0, name + ": catch-up used multiple slots");
        if (n == 2U)
            check(e0.draft_batches > 0, name + ": a proposal depth extended both chains in one call");
    }
    else check(e0.draft_batches == 0, name + ": the reference extends chains individually");
}

}  // namespace

// Prompt pacing (glm_cohort_scheduling): the lead's PrefillInterleave base owes ONE decode round per prompt chunk, so
// after a prompt pass of 400 ms and one 80 ms decode round the next waiting prompt runs in the very next step (with
// the decode pass of the decoding lane). The shared default share 1 would still owe 320 ms there (4 more rounds).
void run_pacing() {
    const std::string name = "pacing";
    std::cerr << name << '\n';
    const auto cfg = gs::glm_cohort_scheduling(config(3U, 512U));
    check(cfg.prompt_share == 0.0, name + ": GLM scheduling owes no decode time per prompt ms (one round per chunk)");
    for (const auto lane_spec : {sv::PairLaneSpec::legacy, sv::PairLaneSpec::plain, sv::PairLaneSpec::speculate}) {
        auto admission = config(3U, 512U);
        admission.lane_spec = lane_spec;
        check(gs::glm_cohort_scheduling(admission).admission == sv::QueueSelection::short_first,
              name + ": GLM cohort defaults to short-first admission");
        check(gs::glm_cohort_scheduling(admission, false).admission == sv::QueueSelection::fifo,
              name + ": GLM cohort honors the short-first opt-out");
    }
    check(cfg.max_draft_by_live == std::vector<std::uint32_t>{3U, 3U, 2U, 1U, 0U, 0U, 0U, 0U},
          name + ": draft depth = the lane's share of the 8-row step's spare rows (kmax 3), none past the G2 rule");
    check(gs::glm_cohort_scheduling(config(1U, 512U)).max_draft_by_live[1] == 1U, name + ": depth never exceeds kmax");
    auto sparse = config(3U, 512U);
    sparse.sparse_drafts = true;
    check(gs::glm_cohort_scheduling(sparse).max_draft_by_live == std::vector<std::uint32_t>{3U, 3U, 2U, 1U, 1U, 1U, 1U, 0U},
          name + ": spare rows can be used at five to seven lanes without dropping anchors");
    const sv::StepLane lanes[2] = {{0U, false, 0U, 0U, 0U, 0U, true}, {1U, true, 33U, 1U, 0U, 0U, true}};
    const auto admits_after_one_round = [&](double share) {
        sv::StepPlanner planner;
        sv::StepLimits limits;
        limits.prompt_share = share;
        (void)planner.plan(lanes, limits);
        planner.account(400.0, 80.0, 0.0, 33U);  // a 33-row prompt pass, then one decode round of the other lane
        const auto plan = planner.plan(lanes, limits);
        const bool decodes = plan.decode_lanes.size() == 1U && plan.decode_lanes[0] == 0U;
        return decodes && plan.prompt.size() == 1U && plan.prompt[0].lane == 1U;
    };
    check(admits_after_one_round(cfg.prompt_share), name + ": the next prompt runs after one decode round");
    check(!admits_after_one_round(1.0), name + ": (contrast) a share of 1 holds it while 320 ms are owed");
}

void retained_target_catchup_uses_drafter_capacity() {
    const std::vector<gs::SpecKeep> keeps{{0U, 0U, 0U, 5U, {}, 40U}, {1U, 5U, 0U, 4U, {}, 40U},
                                         {2U, 9U, 0U, 3U, {}, 40U}, {3U, 40U, 0U, 1U, {}, 80U}};
    std::vector<std::uint32_t> passed;
    sv::for_each_keep_pass(std::span<const gs::SpecKeep>(keeps), true, 64U, 8U,
        [](const auto&) { throw std::logic_error("unexpected single keep"); },
        [&](std::span<const gs::SpecKeep> pass) {
            passed.push_back(static_cast<std::uint32_t>(pass.size()));
        });
    check(passed == std::vector<std::uint32_t>{1U, 2U, 1U},
          "wide retained scores keep their target boundaries and fit the native MTP workspace");
}

void wide_target() {
    constexpr std::uint32_t slots = 64U, width = 8U, rows = slots * width;
    for (const bool lookahead : {false, true}) {
        for (const auto cap : {gs::kMaxRows, rows}) {
            FakeGlm native(slots, 0U);
            native.target_rows = cap;
            gs::CohortDecoderConfig cfg;
            cfg.slots = slots;
            cfg.capacity = 32U;
            cfg.mtp = true;
            cfg.kmax = width - 1U;
            cfg.batch_mtp = true;
            cfg.draft_lookahead = lookahead;
            cfg.lane_spec = sv::PairLaneSpec::speculate;
            cfg.step_rows = cap;
            gs::GlmCohortDecoder decoder(native, cfg);
            std::vector<strix::session::SlotRows> windows;
            std::vector<std::uint32_t> tokens, expected, pick(rows), keep(slots, width);
            for (std::uint32_t slot = 0; slot < slots; ++slot) {
                const std::uint32_t prompt[] = {slot % kVocab};
                auto next = decoder.prefill_slot_first(slot, prompt, true);
                std::vector<std::uint32_t> ctx{prompt[0]};
                windows.push_back({slot, width});
                for (std::uint32_t row = 0; row < width; ++row) {
                    tokens.push_back(next);
                    ctx.push_back(next);
                    next = next_id(ctx);
                    expected.push_back(next);
                }
            }
            std::vector<sv::CohortProposal> proposals;
            for (std::uint32_t slot = 0; slot < slots; ++slot) proposals.push_back({slot, width - 1U});
            for (std::uint32_t first = 0; first < slots;) {
                const auto count = std::min(slots - first, decoder.max_mixed_round_rows() / width);
                const auto batch = std::span(windows).subspan(first, count);
                const auto input = std::span(tokens).subspan(first * width, count * width);
                const auto output = std::span(pick).subspan(first * width, count * width);
                decoder.stage_slot_rows(batch, input, output);
                decoder.commit_slot_rows(batch, input, std::span(keep).first(count));
                check(decoder.proposal_round_is_local(std::span(proposals).subspan(first, count)) == lookahead,
                      "GLM lookahead makes the next full-depth offer a local read");
                const auto work = decoder.mixed_slot_work();
                check(work.physical_rows == count * width && work.passes == count * width / cap && work.max_pass_rows == cap,
                      "GLM target stages every window in the admitted physical passes");
                first += count;
            }
            check(native.verify_calls == rows / cap && pick == expected, "GLM C64x8 wide and split picks equal solo");
            for (const auto& ctx : native.ctx) check(ctx.size() == width + 1U, "GLM wide window commits the slot frontier");
        }
    }
}

// A non-finite flag inside a verify window the decoder trims (stop id, cancel) before that row: the rows before the first
// flag commit cleanly and the same on both ranks (flags are merged), a keep that reaches a flagged row is still the request
// abort (as plain greedy), and nothing changes for a finite window. Both the legacy and the wide cohort.
struct FlagLane {
    std::vector<std::uint32_t> tokens, ids, flags;  // window inputs (x0, drafts), scripted verify ids and flags
    std::uint32_t keep = 0;                         // the decoder's keep (the stop id / cancel trim)
};
enum class Flagged { clean, aborted, kept_past };
struct FlagResult {
    Flagged kind = Flagged::clean;
    std::vector<std::size_t> frontier;  // per lane: committed context length of the engine
    std::vector<std::uint64_t> position;
    std::vector<std::string> log;
};

FlagResult flag_window(bool wide, const std::vector<FlagLane>& lanes) {
    const auto n = static_cast<std::uint32_t>(lanes.size());
    FakeGlm eng(8U, 0U);
    gs::CohortDecoderConfig cfg;
    cfg.slots = 8U;
    cfg.capacity = 64U;
    cfg.mtp = true;
    cfg.kmax = 3U;
    if (wide) {
        cfg.batch_mtp = true;
        cfg.lane_spec = sv::PairLaneSpec::speculate;
        cfg.draft_lookahead = true;
    }
    gs::GlmCohortDecoder decoder(eng, cfg);
    std::vector<strix::session::SlotRows> windows;
    std::vector<std::uint32_t> tokens, keep, pick;
    std::vector<std::uint32_t> scripted_id, scripted_flag;
    for (std::uint32_t i = 0; i < n; ++i) {
        const std::uint32_t prompt[] = {3U + i};
        (void)decoder.prefill_slot_first(i, prompt, true);
        windows.push_back({i, static_cast<std::uint32_t>(lanes[i].tokens.size())});
        tokens.insert(tokens.end(), lanes[i].tokens.begin(), lanes[i].tokens.end());
        scripted_id.insert(scripted_id.end(), lanes[i].ids.begin(), lanes[i].ids.end());
        scripted_flag.insert(scripted_flag.end(), lanes[i].flags.begin(), lanes[i].flags.end());
        keep.push_back(lanes[i].keep);
    }
    pick.resize(tokens.size());
    eng.tamper = [&](std::size_t row, std::uint32_t& id, std::uint32_t& flag) {
        id = scripted_id.at(row);
        flag = scripted_flag.at(row);
    };
    FlagResult out;
    decoder.stage_slot_rows(windows, tokens, pick);
    try {
        decoder.commit_slot_rows(windows, tokens, keep);
    } catch (const std::runtime_error&) {
        out.kind = Flagged::aborted;
    } catch (const std::logic_error&) {
        out.kind = Flagged::kept_past;
    }
    for (std::uint32_t i = 0; i < n; ++i) {
        out.frontier.push_back(eng.ctx.at(i).size());
        out.position.push_back(decoder.position(i));
    }
    out.log = eng.log;
    return out;
}

void flagged_prefix_after_stop() {
    // x0 = 7 then drafts 42, 43; the target repeats them (ids 42, 43, then a bonus 99): a full greedy window of 3 rows
    const std::vector<std::uint32_t> in3{7U, 42U, 43U}, id3{42U, 43U, 99U};
    for (const bool wide : {false, true}) {
        const std::string w = wide ? "wide: " : "legacy: ";
        const auto same = [&](const std::string& name, const FlagResult& r, Flagged kind, std::size_t committed) {
            check(r.kind == kind, w + name + ": outcome");
            if (kind == Flagged::clean && !r.frontier.empty())
                check(r.frontier[0] == 1U + committed && r.position[0] == 1U + committed, w + name + ": committed rows");
        };
        // the audit's case: inputs [7, 42], target [42, 17], flags [0, 1], stop id 42 at row 0 (keep 1)
        same("stop before the flagged row 1", flag_window(wide, {{{7U, 42U}, {42U, 17U}, {0U, 1U}, 1U}}), Flagged::clean, 1U);
        same("flag at row 1, stop at row 1 (keep 2)", flag_window(wide, {{in3, id3, {0U, 1U, 0U}, 2U}}), Flagged::aborted, 0U);
        same("flag at row 2 after a stop at row 1", flag_window(wide, {{in3, id3, {0U, 0U, 1U}, 2U}}), Flagged::clean, 2U);
        same("flag at row 2, keep 3 reaches it", flag_window(wide, {{in3, id3, {0U, 0U, 1U}, 3U}}), Flagged::aborted, 0U);
        same("flag at row 1, keep 3 passes it", flag_window(wide, {{in3, id3, {0U, 1U, 0U}, 3U}}), Flagged::aborted, 0U);
        same("flag at row 0, keep 1", flag_window(wide, {{in3, id3, {1U, 0U, 0U}, 1U}}), Flagged::aborted, 0U);
        same("flag at row 0, cancel (keep 0)", flag_window(wide, {{in3, id3, {1U, 0U, 0U}, 0U}}), Flagged::clean, 0U);
        same("flag at row 1, cancel (keep 0)", flag_window(wide, {{in3, id3, {0U, 1U, 0U}, 0U}}), Flagged::clean, 1U);
        same("flag at row 1, stop at row 0, three drafts", flag_window(wide,
            {{{7U, 42U, 43U, 44U}, {42U, 43U, 44U, 99U}, {0U, 1U, 0U, 1U}, 1U}}), Flagged::clean, 1U);
        // a rejected draft ends the greedy window at row 1 (ids 42, 43 vs the input 50): a flag beyond it is not needed
        const std::vector<std::uint32_t> rej{7U, 42U, 50U};
        same("rejected draft, flag beyond the window", flag_window(wide, {{rej, id3, {0U, 0U, 1U}, 2U}}), Flagged::clean, 2U);
        same("rejected draft, stop before the flagged row 1", flag_window(wide, {{rej, id3, {0U, 1U, 0U}, 1U}}), Flagged::clean, 1U);
        same("rejected draft, keep reaches the flagged row", flag_window(wide, {{rej, id3, {0U, 1U, 0U}, 2U}}), Flagged::aborted, 0U);
        same("rejected draft, keep past the greedy window (finite)", flag_window(wide, {{rej, id3, {0U, 0U, 0U}, 3U}}),
             Flagged::kept_past, 0U);
        // finite windows are untouched: every keep up to the greedy window commits the greedy rows
        for (std::uint32_t keep = 0; keep <= 3U; ++keep)
            same("finite window keep " + std::to_string(keep), flag_window(wide, {{in3, id3, {0U, 0U, 0U}, keep}}), Flagged::clean, 3U);
        // a second lane of the same pass is unaffected by the cut lane: it commits its full window and keeps drafting
        const auto two = flag_window(wide, {{in3, id3, {0U, 1U, 0U}, 1U}, {in3, id3, {0U, 0U, 0U}, 3U}});
        check(two.kind == Flagged::clean && two.frontier[0] == 2U && two.frontier[1] == 4U, w + "two lanes: the cut lane does not hold its neighbour");
        check(std::ranges::none_of(two.log, [](const std::string& l) { return l == "spec_draft 0"; }),
              w + "two lanes: a cut lane drafts nothing");
        check(std::ranges::any_of(two.log, [](const std::string& l) { return l.starts_with("spec_draft 1") || l.starts_with("draft batch"); }),
              w + "two lanes: the finite lane still drafts");
        // an aborting neighbour still fails the pass
        const auto bad = flag_window(wide, {{in3, id3, {0U, 1U, 0U}, 1U}, {in3, id3, {0U, 0U, 1U}, 3U}});
        check(bad.kind == Flagged::aborted, w + "two lanes: a kept flagged row of one lane aborts the pass");
    }
}

static void graph_binding() {
    struct Row { unsigned slot; std::uint64_t pos; };
    struct Segment { unsigned slot, n_rep, cur, row0, n; };
    struct Verify { unsigned slot, n_rep, cur; const Segment* seg; unsigned nseg; };
    const Row consecutive[] = {{2U, 8U}, {2U, 9U}};
    const Row shifted[] = {{2U, 32U}, {2U, 33U}};
    const Row disjoint[] = {{2U, 8U}, {2U, 10U}};
    sv::SpecLayoutKey<4U> first, second;
    first.bind(std::span<const Row>(consecutive), static_cast<const Verify*>(nullptr));
    second.bind(std::span<const Row>(shifted), static_cast<const Verify*>(nullptr));
    check(first == second, "forward layout admits dynamic absolute positions");
    second.bind(std::span<const Row>(disjoint), static_cast<const Verify*>(nullptr));
    check(first != second, "forward layout distinguishes the same-slot sequential kernel");
    Segment segments[] = {{0U, 1U, 0U, 0U, 1U}, {2U, 1U, 1U, 1U, 1U}};
    const Verify verify{0U, 0U, 0U, segments, 2U};
    first.bind(std::span<const Row>(consecutive), &verify);
    second.bind(std::span<const Row>(consecutive), &verify);
    check(first == second, "segmented forward layout compares equal for the same replay banks");
    segments[1].cur = 0U;
    second.bind(std::span<const Row>(consecutive), &verify);
    check(first != second, "segmented forward layout includes each replay bank");
    const auto epoch = sv::launch_epoch();
    std::atomic<unsigned> knob{0U};
    sv::set_launch_knob(knob, 3U);
    check(sv::launch_epoch() == epoch + 1U && knob.load() == 3U, "launch setter publishes a new graph epoch");
}

static void linear_workspace() {
    using Workspace = strix::exec::LinearWorkspace;
    Workspace workspace;
    int first = 0, second = 0;
    unsigned prepare_count = 0, release_count = 0;
    const auto prepare = [&] { ++prepare_count; };
    const auto release = [&](void*) { ++release_count; };
    const auto poison = []() -> void* { throw std::runtime_error("allocator failure"); };
    workspace.grow(32U, Workspace::Replacement::release_first, prepare, [&] { return &first; }, release);
    workspace.recording(true);
    workspace.grow(32U, Workspace::Replacement::release_first, prepare, poison, release);
    bool refused = false;
    try {
        workspace.grow(64U, Workspace::Replacement::release_first, prepare, poison, release);
    } catch (const std::runtime_error&) {
        refused = true;
    }
    workspace.recording(false);
    check(refused && prepare_count == 1U && release_count == 0U && workspace.generation() == 1U,
          "workspace refuses even to prepare graph-time growth");
    try {
        workspace.grow(64U, Workspace::Replacement::allocate_first, prepare, poison, release);
        check(false, "failed workspace reservation propagates");
    } catch (const std::runtime_error&) {
        check(workspace.data() == &first && workspace.bytes() == 32U && workspace.generation() == 1U,
              "failed reservation retains the original image");
    }
    try {
        workspace.grow(64U, Workspace::Replacement::release_first, prepare, poison, release);
        check(false, "failed workspace growth propagates");
    } catch (const std::runtime_error&) {
        check(workspace.data() == nullptr && workspace.bytes() == 0U && workspace.generation() == 2U,
              "failed eager growth invalidates the released image");
    }
    workspace.grow(64U, Workspace::Replacement::release_first, prepare, [&] { return &second; }, release);
    check(workspace.data() == &second && workspace.bytes() == 64U && workspace.generation() == 3U && release_count == 1U,
          "retry publishes the new image and its generation");
}

void seeded_draft_pricing() {
    sv::CohortConfig plan;
    plan.max_draft = 3U;
    plan.prior = {30.0, 11.0, 2.5, 0.0};
    sv::configure_pair_lane_spec(plan, 8U, 8U, 8U, 0.0, 11.0, true);
    check(plan.max_draft_by_live[3] == 1U, "G2 C4 uses the catch-up seed in one R8 verify");
    check(plan.max_draft_by_live[7] == 0U, "G2 C8 prefers anchors to two R8 verifies");
    sv::configure_pair_lane_spec(plan, 8U, 16U, 8U, 0.0, 11.0, true);
    check(plan.max_draft_by_live[7] == 1U, "G2 C8 admits a draft when R16 fits one verify");

    plan.accept_prior = 0.05;
    sv::configure_pair_lane_spec(plan, 8U, 16U, 8U, 0.0, 11.0, true);
    check(plan.max_draft_by_live[7] == 0U, "G2 does not buy low-acceptance drafts");
    sv::configure_pair_lane_spec(plan, 8U, 16U, 8U, 0.0, 11.0);
    check(plan.max_draft_by_live[7] != 0U, "G2 incumbent permits its positive-depth arm");

    std::array<double, 16> warm_prices{};
    warm_prices[7] = 100.0;
    warm_prices[15] = 104.99;
    plan.prior.measured_verify_ms = warm_prices;
    sv::configure_pair_lane_spec(plan, 8U, 16U, 8U, 0.0, 11.0, true);
    check(plan.max_draft_by_live[7] == 1U, "G2 uses supplied width cost and admits any positive gain");
}

void cohort_mtp_lookup_and_legacy_modes() {
    // Bug 1: GLM C1 served MTP depth reaches 3 (R=4) with the 2.4 ms MTP step prior and default catch-up seed pricing.
    {
        check(strix::glm::spec::kSeededMtpStepMs == 2.4F, "GLM MTP step prior constant matches 2.4 ms");
        auto cc = config(3U, 512U);
        cc.lane_spec = sv::PairLaneSpec::speculate;
        cc.batch_mtp = true;
        cc.lane_spec_regime = true;
        check(cc.price_seeded_drafts, "CohortDecoderConfig defaults price_seeded_drafts ON");
        const auto sched = gs::glm_cohort_scheduling(cc);
        check(sched.max_draft == 3U && sched.max_draft_by_live[0] == 3U,
              "GLM C1 served MTP depth is 3 (R=4), not capped at 2");
        check(sched.max_draft_by_live == std::vector<std::uint32_t>{3U, 2U, 1U, 1U, 0U},
              "GLM regime depth table matches 2.4 ms step + catch-up seed pricing");
        cc.price_seeded_drafts = false;
        const auto unseeded = gs::glm_cohort_scheduling(cc);
        check(unseeded.max_draft_by_live[0] == 3U,
              "GLM C1 reaches depth 3 with 2.4 ms MTP step prior even when catch-up seed pricing is off");
    }

    // Bug 2: context lookup defaults ON when spec_arbiter && adaptive, with explicit off switch and C1 cap up to 7
    // without inflating MTP drafting beyond kmax.
    {
        const auto def_on = gs::resolve_glm_cohort_lookup(nullptr, true, true, 3U, false);
        check(def_on.asked && !def_on.explicit_env && def_on.enabled, "lookup defaults ON with arbiter + adaptive");
        const auto empty_on = gs::resolve_glm_cohort_lookup("", true, true, 3U, false);
        check(empty_on.asked && !empty_on.explicit_env && empty_on.enabled, "lookup empty env uses default ON");
        const auto exp_off = gs::resolve_glm_cohort_lookup("0", true, true, 3U, false);
        check(!exp_off.asked && exp_off.explicit_env && !exp_off.enabled, "lookup=0 explicitly disables");
        const auto no_arb = gs::resolve_glm_cohort_lookup(nullptr, false, true, 3U, false);
        check(!no_arb.asked && !no_arb.enabled, "lookup defaults OFF when spec_arbiter is off");
        const auto no_adp = gs::resolve_glm_cohort_lookup(nullptr, true, false, 3U, false);
        check(!no_adp.asked && !no_adp.enabled, "lookup defaults OFF when adaptive is off");
        const auto rej = gs::resolve_glm_cohort_lookup(nullptr, true, true, 3U, true);
        check(rej.asked && !rej.explicit_env && !rej.enabled, "lookup declined for rejection-sampled windows");
        const auto exp_rej = gs::resolve_glm_cohort_lookup("1", true, true, 3U, true);
        check(exp_rej.asked && exp_rej.explicit_env && !exp_rej.enabled, "explicit lookup=1 reports decline on rejection");
        const auto no_draft = gs::resolve_glm_cohort_lookup(nullptr, true, true, 0U, false);
        check(!no_draft.enabled, "lookup disabled when kmax == 0");

        auto cc = config(3U, 512U);
        cc.lane_spec = sv::PairLaneSpec::speculate;
        cc.batch_mtp = true;
        cc.lane_spec_regime = true;
        cc.context_lookup = true;
        check(gs::kMaxLookupDrafts == 7U, "GLM HIP max_lookup_drafts == 7");
        check(gs::cohort_lookup_draft_cap(cc) == 7U, "C1 lookup cap reaches 7 within 8-row verify_multi");
        const auto lk_sched = gs::glm_cohort_scheduling(cc);
        check(lk_sched.context_draft && lk_sched.max_draft == 7U && lk_sched.max_draft_by_live[0] == 7U,
              "GLM cohort lookup opens C1 copy-draft window to 7");
        check(lk_sched.max_draft_by_live == std::vector<std::uint32_t>{7U, 2U, 1U, 1U, 0U},
              "lookup widens only C1 without changing C2..C8");

        Engine eng(8U, 4U);
        cc.prefill_chunk = 4U;
        auto dec = gs::GlmCohortDecoder<Engine>(eng, cc);
        check(dec.max_slot_window() == 8U, "decoder max_slot_window accepts 8 rows (1 + 7 lookup drafts)");
        const std::vector<std::uint32_t> prompt{1U, 2U, 3U, 4U};
        (void)dec.prefill_slot_first(0U, prompt, true);
        std::vector<std::uint32_t> mtp_tokens;
        std::vector<double> mtp_probs;
        dec.propose_slot(0U, 7U, mtp_tokens, mtp_probs);
        check(mtp_tokens.size() == 3U, "propose_slot still caps MTP speculation at kmax=3 even with room=7");

        auto narrow = cc;
        narrow.step_rows = 4U;
        check(gs::cohort_lookup_draft_cap(narrow) == 3U, "lookup cap respects step_rows - 1");
        auto off_drafts = cc;
        off_drafts.kmax = 0U;
        check(gs::cohort_lookup_draft_cap(off_drafts) == 0U, "lookup cap is 0 when kmax == 0");
    }

    // Bug 3: unset STRIX_GLM_SERVE_LANE_SPEC stays legacy for --selftest / --serial / --import-listen / --import-gate,
    // while explicit 1 / plain stay explicit so the caller still rejects them.
    {
        check(gs::resolve_glm_lane_spec(nullptr, true, true, false) == sv::PairLaneSpec::speculate,
              "default env serves lane_spec=speculate in normal mode");
        check(gs::resolve_glm_lane_spec(nullptr, true, true, true) == sv::PairLaneSpec::legacy,
              "default env stays legacy for selftest/serial/import-listen/import-gate");
        check(gs::resolve_glm_lane_spec("", true, true, true) == sv::PairLaneSpec::legacy,
              "empty env stays legacy for legacy-only modes");
        check(gs::resolve_glm_lane_spec("1", true, true, true) == sv::PairLaneSpec::speculate,
              "explicit STRIX_GLM_SERVE_LANE_SPEC=1 stays speculate for rejection");
        check(gs::resolve_glm_lane_spec("plain", true, true, true) == sv::PairLaneSpec::plain,
              "explicit STRIX_GLM_SERVE_LANE_SPEC=plain stays plain for rejection");
        check(gs::resolve_glm_lane_spec("0", true, true, true) == sv::PairLaneSpec::legacy,
              "explicit STRIX_GLM_SERVE_LANE_SPEC=0 stays legacy");
    }
}

struct RetentionEngine : GroupEngine {
    using GroupEngine::GroupEngine;
    bool allow_store = true;
    bool wmma = false;
    std::uint64_t wmma_min = 0;
    std::vector<bool> arithmetic;
    unsigned media_calls = 0;
    mutable std::uint32_t selection_lanes = 0;
    bool select_turbo_prefill(std::uint64_t total, unsigned, bool, std::uint32_t lanes, std::uint32_t) const {
        selection_lanes = lanes;
        return wmma && total >= wmma_min;
    }
    void prefill_mtp_group(std::span<const std::uint32_t> slots, std::span<const std::span<const std::uint32_t>> prompts,
                           std::span<std::uint32_t> firsts) {
        arithmetic.push_back(strix::glm::pf::wmma_x::profile_enabled());
        GroupEngine::prefill_mtp_group(slots, prompts, firsts);
    }
    std::uint64_t bound_request = 0;
    void bind_cohort_slot(std::uint32_t, std::uint64_t request, std::span<const std::uint32_t>) {
        bound_request = request;
    }
    static std::uint64_t prefix_state_bound(std::uint64_t rows) { return rows * sizeof(std::uint32_t); }
    bool prefix_store_allowed(std::uint64_t) const { return allow_store; }
    std::vector<std::uint8_t> state_bytes_upto(std::uint32_t slot, std::uint64_t rows) {
        if (rows != ctx.at(slot).size()) throw std::logic_error("snapshot at a wrong frontier");
        std::vector<std::uint8_t> bytes(ctx[slot].size() * sizeof(std::uint32_t));
        std::memcpy(bytes.data(), ctx[slot].data(), bytes.size());
        return bytes;
    }
    void restore_state(std::uint32_t slot, const std::vector<std::uint8_t>& bytes, std::uint64_t rows) {
        if (bytes.size() != prefix_state_bound(rows)) throw std::logic_error("snapshot size");
        ctx.at(slot).resize(static_cast<std::size_t>(rows));
        std::memcpy(ctx[slot].data(), bytes.data(), bytes.size());
    }
    std::uint32_t cohort_prefill(std::uint32_t slot, std::span<const std::uint32_t> tokens,
                                 std::uint64_t pos, bool last, bool mtp) {
        ++media_calls;
        arithmetic.push_back(strix::glm::pf::wmma_x::profile_enabled());
        return mtp ? Engine::prefill_mtp(slot, tokens, pos, last) : Engine::prefill(slot, tokens, pos);
    }
};

void prefill_arithmetic_by_slot() {
    using Purpose = sv::CohortBackend::LaneStatePurpose;
    constexpr unsigned chunk = 4096U;
    auto cfg = config(3U, chunk);
    cfg.capacity = 65536U;
    RetentionEngine engine(cfg.slots, chunk);
    engine.max_rows = 2U * chunk;
    engine.wmma = true;
    engine.wmma_min = 1024U;
    auto backend = gs::make_glm_cohort(engine, cfg);
    const std::vector<std::uint32_t> a(chunk, 3U), b(chunk, 7U), short_prompt(32U, 1U);
    const sv::CohortPrompt group[]{{2U, a}, {5U, b}};
    backend->prefill_group(group);
    check(engine.selection_lanes == 2U && engine.arithmetic == std::vector<bool>{true} && engine.group_calls == 1U,
          "the group uses its physical lane count and a single WMMA scope");
    for (const auto& member : group) {
        check(backend->prefill_top(member.lane) == next_id(engine.ctx[member.lane]) &&
              !backend->capture_lane(member.lane, chunk, Purpose::prompt).owner,
              "each grouped WMMA slot has its own first token and declines ordinary prefix storage");
    }
    engine.arithmetic.clear();
    const sv::CohortPrompt mixed[]{{2U, short_prompt}, {5U, b}};
    backend->prefill_group(mixed);
    check(engine.arithmetic == std::vector<bool>{false, true} && engine.group_calls == 1U &&
          engine.ctx[2] == short_prompt && engine.ctx[5] == b, "a short member keeps its own arithmetic");
    engine.wmma = false;
    backend->prefill_group(group);
    check(!engine.arithmetic.back() && backend->capture_lane(5U, chunk, Purpose::prompt).owner,
          "a new exact group clears the slot's previous WMMA identity");
    engine.arithmetic.clear();
    for (unsigned i = 0; i < 8U; ++i) {
        if (i < 4U) {
            engine.wmma = i == 0U;
            backend->prefill_scoped(0U, a, i == 0U, 4U * chunk);
        }
        engine.wmma = i != 0U;
        backend->prefill_scoped(1U, b, i == 0U, 8U * chunk);
        check(!strix::glm::pf::wmma_x::profile_enabled(), "cohort prefill leaves no WMMA scope behind");
    }
    check(engine.arithmetic == std::vector<bool>{true,false,true,false,true,false,true,false,false,false,false,false} &&
          engine.ctx[0].size() == 4U * chunk && engine.ctx[1].size() == 8U * chunk && engine.chunk_ok,
          "interleaved 16K and 32K prompts keep their original decisions over every chunk");
}

void prompt_retention_and_media_binding() {
    for (const bool mtp : {false, true}) {
        RetentionEngine engine(64U, 4U), cold(64U, 4U);
        gs::CohortDecoderConfig cfg;
        cfg.slots = 64U;
        cfg.capacity = 128U;
        cfg.prefill_chunk = 4U;
        cfg.solo_whole_prompt = false;  // the incumbent chunk geometry (solo_prefill_parity covers the solo regime)
        cfg.mtp = mtp;
        cfg.lane_spec = sv::PairLaneSpec::plain;
        cfg.media = true;
        auto backend = gs::make_glm_cohort(engine, cfg);
        auto reference = gs::make_glm_cohort(cold, cfg);
        check(backend->lane_state_supported() && !backend->decode_rows_reusable(), "prompt-only trunk retention");
        check(backend->lane_restore_alignment() == 4U && backend->prompt_group_capacity().members == 1U,
              "chunk-aligned restores and media prompts keep independent splice calls");
        sv::CohortRetention retention;
        retention.identity = {"toy-glm", "exact", "glm-prompt-trunk-v1", 1U};
        retention.policy.max_entries = 4U;
        retention.policy.max_bytes = 4096U;
        sv::CohortLaneStore home(*backend, retention);
        sv::CohortRequest first;
        first.id = 41U;
        first.prompt = {1U, 2U, 3U, 4U, 5U, 6U, 7U, 8U};
        backend->bind_lane(63U, first.id, {});
        check(engine.bound_request == first.id, "media request id reaches its physical slot (including slot 63)");
        check(home.admit(63U, first) == 0U, "cold prompt misses the shared home");
        backend->prefill(63U, first.prompt, true);
        home.prompt_read(63U, first, first.prompt);
        home.retire(63U, first, first.prompt, true);
        backend->release(63U);
        auto next = first;
        next.id = 42U;
        next.prompt.insert(next.prompt.end(), {9U, 10U});
        const auto restored = home.admit(0U, next);
        check(restored == 8U, "shared home restores the immutable trunk into a different slot");
        backend->prefill(0U, std::span(next.prompt).subspan(static_cast<std::size_t>(restored)), false);
        reference->prefill(0U, next.prompt, true);
        check(engine.ctx[0] == cold.ctx[0] && engine.spec[0].drafts == cold.spec[0].drafts && engine.chunk_ok,
              "restored suffix and MTP bootstrap equal the cold prompt");
        check(engine.media_calls == 3U, "each prompt chunk dispatches through the media binding");
        const auto before = engine.ctx[1];
        check(!backend->restore_lane(1U, {}, 8U) && engine.ctx[1] == before,
              "missing snapshot declines before mutation");
        engine.allow_store = false;
        check(!backend->capture_lane(63U, 8U, sv::CohortBackend::LaneStatePurpose::prompt).owner,
              "host pressure refuses an aligned snapshot");
        engine.allow_store = true;
        check(!backend->capture_lane(0U, 10U, sv::CohortBackend::LaneStatePurpose::prompt).owner,
              "unaligned prompt frontiers do not capture state");
        // The decoder's own selection keeps a WMMA-arithmetic trunk out of the exact-identity home.
        engine.wmma = true;
        backend->prefill(2U, first.prompt, true);
        check(!backend->capture_lane(2U, 8U, sv::CohortBackend::LaneStatePurpose::prompt).owner,
              "a WMMA-prefilled trunk declines capture at the decoder boundary");
        check(cfg.slots == 64U && engine.selection_lanes == 1U,
              "a lone prompt asks for the single-lane prefill row in a 64-slot cohort (capacity is not a lane)");
        engine.wmma = false;
        backend->prefill(3U, first.prompt, true);
        check(backend->capture_lane(3U, 8U, sv::CohortBackend::LaneStatePurpose::prompt).owner != nullptr,
              "the same aligned frontier captures under the exact arithmetic");

        cfg.prefix_mode_key = true;
        auto keyed = gs::make_glm_cohort(engine, cfg);
        sv::CohortLaneStore modes(*keyed, retention);
        for (const bool wmma : {true, false}) {
            engine.wmma = wmma;
            // Deliberately predict the other mode. Scheduling determines the stored identity.
            first.prefill_variant = wmma ? std::string_view{} : gs::kWmmaPrefixVariant;
            check(modes.admit(4U, first) == 0U, "same length leaves a suffix to prefill");
            keyed->prefill(4U, first.prompt, true);
            modes.prompt_read(4U, first, first.prompt);
            modes.retire(4U, first, first.prompt, true);
            keyed->release(4U);
            if (wmma) {
                check(modes.admit(5U, next) == 0U, "exact lookup misses a WMMA snapshot");
                modes.retire(5U, next, {}, false);
                keyed->release(5U);
            }
        }
        for (const bool wmma : {false, true}) {
            next.prefill_variant = wmma ? gs::kWmmaPrefixVariant : std::string_view{};
            engine.wmma = !wmma;
            check(modes.admit(6U, next) == 8U, "same tokens coexist under both arithmetic profiles");
            keyed->prefill(6U, std::span(next.prompt).subspan(8U), false);
            check(engine.arithmetic.back() == wmma, "restored suffix keeps the snapshot arithmetic");
            modes.retire(6U, next, next.prompt, false);
            keyed->release(6U);
        }
    }
}

void prompt_retention_unaligned_capture() {
    for (const bool solo_whole : {false, true}) {
        for (const bool mtp : {false, true}) {
            constexpr std::uint32_t chunk = 4U;
            RetentionEngine engine(8U, chunk);
            engine.allow_whole = solo_whole;
            gs::CohortDecoderConfig cfg;
            cfg.slots = 8U;
            cfg.capacity = 128U;
            cfg.prefill_chunk = chunk;
            cfg.solo_whole_prompt = solo_whole;
            cfg.mtp = mtp;
            cfg.kmax = mtp ? 3U : 0U;
            cfg.batch_mtp = mtp;
            cfg.lane_spec = sv::PairLaneSpec::plain;
            auto backend = gs::make_glm_cohort(engine, cfg);

            sv::CohortRetention retention;
            retention.identity = {"toy-glm", "exact", "glm-prompt-trunk-v1", 1U};
            retention.policy.max_entries = 8U;
            retention.policy.max_bytes = 4096U;
            sv::CohortLaneStore home(*backend, retention);

            auto sched = gs::glm_cohort_scheduling(cfg);
            sched.lane_home = &home;
            sv::CohortDecoder dec(*backend, sched);

            // 11 tokens with chunk 4: not a multiple of chunk, so capture pauses at aligned boundary 8.
            sv::CohortRequest first;
            first.id = 101U;
            first.prompt = {1U, 2U, 3U, 4U, 5U, 6U, 7U, 8U, 9U, 10U, 11U};
            first.max_tokens = 5U;
            dec.submit(first);
            dec.run();
            auto res = dec.take_finished();
            check(res.size() == 1U && res[0].error.empty() && res[0].restored == 0U && res[0].ids == solo(first),
                  "unaligned prompt (11 tokens, chunk 4): cold run produces exact ids");
            check(home.stats().checkpoints == 1U && home.stats().capture_failed == 0U &&
                  dec.burst_prefix_checkpoints() == 0U && engine.chunk_ok,
                  "unaligned prompt captures at aligned boundary 8 without capture_failed");

            // Follow-up of 13 tokens sharing the first 11 tokens: restores 8 rows and captures at aligned boundary 12.
            sv::CohortRequest second = first;
            second.id = 102U;
            second.prompt.insert(second.prompt.end(), {12U, 13U});
            dec.submit(second);
            dec.run();
            res = dec.take_finished();
            check(res.size() == 1U && res[0].error.empty() && res[0].restored == 8U && res[0].ids == solo(second),
                  "follow-up hits aligned 8-token prefix and produces identical ids");
            check(home.stats().hits == 1U && home.stats().restored_rows == 8U &&
                  home.stats().checkpoints == 2U && home.stats().capture_failed == 0U && engine.chunk_ok,
                  "follow-up restores 8 rows and captures new aligned boundary 12");

            // Second follow-up of 15 tokens sharing the first 13 tokens: restores 12 rows.
            sv::CohortRequest third = second;
            third.id = 103U;
            third.prompt.insert(third.prompt.end(), {14U, 15U});
            dec.submit(third);
            dec.run();
            res = dec.take_finished();
            check(res.size() == 1U && res[0].error.empty() && res[0].restored == 12U && res[0].ids == solo(third),
                  "second follow-up hits aligned 12-token prefix and produces identical ids");
            check(home.stats().hits == 2U && home.stats().restored_rows == 20U &&
                  home.stats().capture_failed == 0U && engine.chunk_ok,
                  "second follow-up restores 12 rows without capture_failed");

            // 12 tokens with chunk 4 (GLM prefill_emits_first()==true, so prompt_rows==12 is chunk-aligned):
            // captures all 12 rows naturally via home_boundary without double capture.
            sv::CohortRequest req12;
            req12.id = 105U;
            req12.prompt = {31U, 32U, 33U, 34U, 35U, 36U, 37U, 38U, 39U, 40U, 41U, 42U};
            req12.max_tokens = 4U;
            const auto before_cp = home.stats().checkpoints;
            dec.submit(req12);
            dec.run();
            res = dec.take_finished();
            check(res.size() == 1U && res[0].error.empty() && res[0].restored == 0U && res[0].ids == solo(req12),
                  "12-token prompt runs cleanly with exact ids");
            check(home.stats().checkpoints == before_cp + 1U && home.stats().capture_failed == 0U && engine.chunk_ok,
                  "12-token prompt captures aligned checkpoint once");

            // Follow-up sharing req12 + 2 tokens restores all 12 rows.
            sv::CohortRequest req14 = req12;
            req14.id = 106U;
            req14.prompt.insert(req14.prompt.end(), {43U, 44U});
            dec.submit(req14);
            dec.run();
            res = dec.take_finished();
            check(res.size() == 1U && res[0].error.empty() && res[0].restored == 12U &&
                      res[0].ids == solo(req14),
                  "follow-up to 12-token prompt restores expected 12-row aligned prefix");

            // Chat with stable_prefix=4 and unaligned 11-token prompt captures BOTH 4 (root) and 8 (aligned boundary).
            sv::CohortRequest req_root;
            req_root.id = 107U;
            req_root.prompt = {51U, 52U, 53U, 54U, 55U, 56U, 57U, 58U, 59U, 60U, 61U};
            req_root.stable_prefix = 4U;
            req_root.max_tokens = 4U;
            const auto before_root_cp = home.stats().checkpoints;
            dec.submit(req_root);
            dec.run();
            res = dec.take_finished();
            check(res.size() == 1U && res[0].error.empty() && res[0].ids == solo(req_root) &&
                      home.stats().checkpoints == before_root_cp + 2U && home.stats().capture_failed == 0U &&
                      engine.chunk_ok,
                  "stable_prefix=4 with 11-token prompt captures both root=4 and aligned boundary=8");

            // Different chat sharing only system prompt hits 4; follow-up of same chat hits 8.
            sv::CohortRequest req_sys;
            req_sys.id = 108U;
            req_sys.prompt = {51U, 52U, 53U, 54U, 81U, 82U, 83U};
            req_sys.max_tokens = 4U;
            dec.submit(req_sys);
            dec.run();
            res = dec.take_finished();
            check(res.size() == 1U && res[0].error.empty() && res[0].restored == 4U && res[0].ids == solo(req_sys),
                  "sibling chat hits 4-token system root");

            sv::CohortRequest req_cont = req_root;
            req_cont.id = 109U;
            req_cont.prompt.insert(req_cont.prompt.end(), {62U, 63U});
            dec.submit(req_cont);
            dec.run();
            res = dec.take_finished();
            check(res.size() == 1U && res[0].error.empty() && res[0].restored == 8U && res[0].ids == solo(req_cont),
                  "follow-up turn hits 8-token aligned boundary despite stable_prefix=4");

            // Prompt shorter than one chunk (3 tokens): no aligned boundary, no capture_failed.
            sv::CohortRequest short_req;
            short_req.id = 104U;
            short_req.prompt = {21U, 22U, 23U};
            short_req.max_tokens = 4U;
            dec.submit(short_req);
            dec.run();
            res = dec.take_finished();
            check(res.size() == 1U && res[0].error.empty() && res[0].restored == 0U && res[0].ids == solo(short_req),
                  "prompt shorter than one chunk runs cleanly with exact ids");
            check(home.stats().capture_failed == 0U && engine.chunk_ok,
                  "prompt shorter than one chunk incurs no capture_failed");
        }
    }
}


// Solo-prefill parity (strix/serve/solo_prefill.hpp) on the GLM cohort route.
struct LadderEngine : GroupEngine {
    using GroupEngine::GroupEngine;
    // The FAST ladder of the fake: pf_wmma is measured only in the CLI geometry (call rows 0 = the engine's own
    // max-rows calls), one lane, prompts of at least wmma_min rows; any other call rows is "outside measured
    // execution: chunk" (rank_defaults::report_prefill_wmma).
    bool fast = true;
    std::uint64_t wmma_min = 16U;
    mutable std::vector<std::uint32_t> asked_rows;
    std::vector<bool> arithmetic;
    bool select_turbo_prefill(std::uint64_t total, unsigned, bool, std::uint32_t lanes, std::uint32_t rows) const {
        asked_rows.push_back(rows);
        return fast && lanes == 1U && rows == 0U && total >= wmma_min;
    }
    std::uint32_t prefill_mtp(std::uint32_t slot, std::span<const std::uint32_t> tokens, std::uint64_t pos0, bool last) {
        arithmetic.push_back(strix::glm::pf::wmma_x::profile_enabled());
        return GroupEngine::prefill_mtp(slot, tokens, pos0, last);
    }
    std::uint32_t prefill(std::uint32_t slot, std::span<const std::uint32_t> tokens, std::uint64_t pos0) {
        arithmetic.push_back(strix::glm::pf::wmma_x::profile_enabled());
        return GroupEngine::prefill(slot, tokens, pos0);
    }
};

void solo_prefill_policy() {
    using sv::PrefillRegime;
    // The measured GLM shape: a 31,258-token prompt, chunk 512, a 36,864-position slot.
    constexpr sv::SoloPrefill on{512U, 36864U, true}, off{512U, 36864U, false}, whole{0U, 36864U, true};
    static_assert(on.binds() && !off.binds() && !whole.binds());
    static_assert(on.regime(31258U, 31258U) == PrefillRegime::solo, "a whole opening call is the solo regime");
    static_assert(on.regime(512U, 31258U) == PrefillRegime::interleaved, "a piece beside decoders is interleaved");
    static_assert(off.regime(31258U, 31258U) == PrefillRegime::interleaved, "the off switch keeps every prompt chunked");
    static_assert(whole.regime(1U, 31258U) == PrefillRegime::solo, "chunk 0: whole prompts as before");
    static_assert(on.admission_rows(PrefillRegime::solo) == 0U && on.admission_rows(PrefillRegime::interleaved) == 512U,
                  "the ladder sees the CLI's whole-prompt call rows only in the solo regime");
    static_assert(on.call_rows(PrefillRegime::solo, 0U, 31258U) == 31258U, "solo: the whole piece in one engine call");
    static_assert(on.call_rows(PrefillRegime::interleaved, 0U, 31258U) == 512U &&
                  on.call_rows(PrefillRegime::interleaved, 700U, 30000U) == 324U, "interleaved: up to the next chunk multiple");
    static_assert(on.prompt_slice() == 36864U && off.prompt_slice() == 512U && whole.prompt_slice() == 36864U);
    static_assert(on.call_chunk(36864U) == 36864U && off.call_chunk(36864U) == 512U);
    static_assert(on.piece_rule().align == 256U && off.piece_rule().align == 512U &&
                  sv::SoloPrefill{513U, 36864U, true}.piece_rule().align == 1U);
    static_assert(!sv::SoloPrefill{36864U, 36864U, true}.binds() &&
                  sv::SoloPrefill{36864U, 36864U, true}.regime(1U, 2U) == PrefillRegime::solo,
                  "a chunk that holds the slot: whole calls anyway");
    static_assert(std::string_view(sv::prefill_regime_name(PrefillRegime::solo)) == "solo");

    // The shared binder: whole-slot slices, chunk pieces beside decoding lanes, accepted by the decoder's checks.
    sv::CohortConfig bound;
    bound.prompt_share = 0.0;
    sv::bind_solo_prefill(bound, on);
    check(bound.prompt_slice == 36864U && bound.prompt_slice_decoding == 512U && bound.prompt_share == 0.0,
          "solo binder: a whole-slot slice while nothing decodes, chunk pieces beside decoding lanes");
    bool valid = true;
    try {
        sv::validate_prompt_pieces(bound, on.piece_rule(), on.call_chunk(bound.prompt_slice));
    } catch (const std::exception&) {
        valid = false;
    }
    check(valid, "solo binder: the bounded pieces pass the shared decoder's validation");
    sv::CohortConfig chunked;
    sv::bind_solo_prefill(chunked, off);
    check(chunked.prompt_slice == 512U && chunked.prompt_slice_decoding == 0U,
          "STRIX_SERVE_SOLO_WHOLE_PROMPT=0: one chunk per slice, as before");
    sv::CohortConfig no_chunk;
    sv::bind_solo_prefill(no_chunk, whole);
    check(no_chunk.prompt_slice == 36864U && no_chunk.prompt_slice_decoding == 0U, "chunk 0: whole prompts");

    // The GLM scheduling binds it from the decoder config.
    auto cc = config(3U, 512U);
    cc.capacity = 36864U;
    const auto sched = gs::glm_cohort_scheduling(cc);
    check(sched.prompt_slice == 36864U && sched.prompt_slice_decoding == 512U && sched.prompt_share == 0.0,
          "GLM cohort: solo prompts in the CLI geometry, the 512 chunk only beside decoding lanes");
    cc.solo_whole_prompt = false;
    const auto legacy = gs::glm_cohort_scheduling(cc);
    check(legacy.prompt_slice == 512U && legacy.prompt_slice_decoding == 0U, "GLM cohort off switch: the incumbent slices");
}

// The decoder's regime per prompt: what reaches the engine and the ladder, and that every regime ends in the same
// context (EXACT: the fake's ids are a function of the context only; the GLM EXACT cores give one bit pattern for any
// call rows, X3 == TM16, so only the schedule differs).
void solo_prefill_decoder() {
    constexpr std::uint32_t chunk = 4U;
    const std::vector<std::uint32_t> prompt = [] {
        std::vector<std::uint32_t> p(37U);
        for (std::uint32_t i = 0; i < p.size(); ++i) p[i] = (i * 11U + 3U) % kVocab;
        return p;
    }();
    auto cfg = config(3U, chunk);
    cfg.capacity = 128U;
    LadderEngine whole_eng(cfg.slots, chunk), split(cfg.slots, chunk), cold(cfg.slots, chunk);
    whole_eng.allow_whole = split.allow_whole = true;
    auto backend = gs::make_glm_cohort(whole_eng, cfg);
    auto split_backend = gs::make_glm_cohort(split, cfg);
    // Solo HTTP prefill (no other lane decodes: the scheduler hands the whole prompt): one engine call, admitted to
    // pf_wmma with the CLI's call rows, the whole call inside the WMMA scope.
    backend->prefill_request(0U, prompt, true, sv::CohortPrefillScope{.prompt_rows = prompt.size(), .final = true});
    check(whole_eng.prefill_calls == 1U && whole_eng.whole_calls == 1U && whole_eng.chunk_ok,
          "solo prefill: the whole prompt in ONE engine call (the rank CLI's geometry)");
    check(whole_eng.asked_rows == std::vector<std::uint32_t>{0U} && whole_eng.arithmetic == std::vector<bool>{true},
          "solo prefill: the ladder is asked with the CLI's call rows and admits pf_wmma in FAST");
    check(!strix::glm::pf::wmma_x::profile_enabled(), "solo prefill leaves no WMMA scope behind");
    check(backend->prefill_top(0U) == next_id(prompt), "solo prefill: the first id of the whole prompt");
    // Concurrent HTTP prefill (another lane decodes: the scheduler hands pieces): the ladder is asked with the chunk
    // and declines (the measured regime is the CLI's), every engine call is one chunk at a chunk multiple, also when
    // the decoders finish and the rest of the prompt arrives in one piece.
    const auto piece = std::span(prompt).first(2U * chunk);
    split_backend->prefill_request(0U, piece, true, sv::CohortPrefillScope{.prompt_rows = prompt.size(), .final = false});
    split_backend->prefill_request(0U, std::span(prompt).subspan(piece.size()), false,
                                   sv::CohortPrefillScope{.prompt_rows = prompt.size(), .final = true});
    check(split.asked_rows == std::vector<std::uint32_t>{chunk} &&
          std::ranges::none_of(split.arithmetic, [](bool w) { return w; }),
          "interleaved prefill: the ladder sees the chunk and keeps the exact cores");
    check(split.prefill_calls == (prompt.size() + chunk - 1U) / chunk && split.whole_calls == 0U && split.chunk_ok,
          "interleaved prefill: chunk calls to the prompt's end, also for a whole remainder");
    check(split_backend->prefill_top(0U) == backend->prefill_top(0U) && split.ctx[0] == whole_eng.ctx[0],
          "both regimes end in the same context and first id");
    // EXACT (the ladder admits nothing): the solo regime still runs one call; the arithmetic stays exact.
    cold.fast = false;
    cold.allow_whole = true;
    auto exact_backend = gs::make_glm_cohort(cold, cfg);
    exact_backend->prefill_request(3U, prompt, true, sv::CohortPrefillScope{.prompt_rows = prompt.size(), .final = true});
    check(cold.prefill_calls == 1U && cold.arithmetic == std::vector<bool>{false} && cold.ctx[3] == whole_eng.ctx[0],
          "EXACT solo prefill: one call on the exact cores, the same context");
    // The off switch: every prompt in chunks, as before, and the ladder sees the chunk.
    auto off_cfg = cfg;
    off_cfg.solo_whole_prompt = false;
    LadderEngine legacy(cfg.slots, chunk);
    auto legacy_backend = gs::make_glm_cohort(legacy, off_cfg);
    legacy_backend->prefill_request(0U, prompt, true, sv::CohortPrefillScope{.prompt_rows = prompt.size(), .final = true});
    check(legacy.whole_calls == 0U && legacy.chunk_ok && legacy.asked_rows == std::vector<std::uint32_t>{chunk} &&
          legacy.ctx[0] == whole_eng.ctx[0], "STRIX_SERVE_SOLO_WHOLE_PROMPT=0: chunked calls, the chunk at the ladder");
    // A restored prefix: the suffix's opening call decides its geometry (whole suffix: one call; arithmetic exact).
    using Purpose = sv::CohortBackend::LaneStatePurpose;
    struct Store : LadderEngine {
        using LadderEngine::LadderEngine;
        static std::uint64_t prefix_state_bound(std::uint64_t rows) { return rows * sizeof(std::uint32_t); }
        static bool prefix_store_allowed(std::uint64_t) { return true; }
        std::vector<std::uint8_t> state_bytes_upto(std::uint32_t slot, std::uint64_t rows) {
            std::vector<std::uint8_t> bytes(static_cast<std::size_t>(rows) * sizeof(std::uint32_t));
            std::memcpy(bytes.data(), ctx.at(slot).data(), bytes.size());
            return bytes;
        }
        void restore_state(std::uint32_t slot, const std::vector<std::uint8_t>& bytes, std::uint64_t rows) {
            ctx.at(slot).resize(static_cast<std::size_t>(rows));
            std::memcpy(ctx[slot].data(), bytes.data(), bytes.size());
        }
    };
    Store store(cfg.slots, chunk);
    store.allow_whole = true;
    store.fast = false;
    auto store_backend = gs::make_glm_cohort(store, cfg);
    const auto head = std::span(prompt).first(8U * chunk);
    store_backend->prefill_request(1U, head, true, sv::CohortPrefillScope{.prompt_rows = head.size(), .final = true});
    const auto image = store_backend->capture_lane(1U, head.size(), Purpose::prompt);
    check(image.owner != nullptr, "an aligned EXACT solo prompt is retained");
    const auto before = store.prefill_calls;
    check(store_backend->restore_lane(2U, image, head.size()), "the retained trunk restores into another slot");
    store_backend->prefill_request(2U, std::span(prompt).subspan(head.size()), false,
                                   sv::CohortPrefillScope{.prompt_rows = prompt.size(), .final = true});
    check(store.prefill_calls == before + 1U && store.chunk_ok && store.ctx[2] == whole_eng.ctx[0] &&
          store_backend->prefill_top(2U) == backend->prefill_top(0U),
          "a restored solo suffix: one call, the cold prompt's context and first id");
}

// The shared scheduler end to end: a lone long prompt is ONE engine call; a long prompt admitted while another lane
// decodes runs in chunks; every request's ids equal its solo run.
void solo_prefill_schedule() {
    constexpr std::uint32_t chunk = 4U;
    auto cc = config(0U, chunk);
    cc.capacity = 256U;
    sv::CohortRequest lone;
    lone.id = 7U;
    for (std::uint32_t k = 0; k < 41U; ++k) lone.prompt.push_back((k * 3U + 1U) % kVocab);
    lone.max_tokens = 6U;
    lone.retain = false;
    {
        LadderEngine eng(8U, chunk);
        eng.allow_whole = true;
        auto backend = gs::make_glm_cohort(eng, cc);
        sv::CohortDecoder dec(*backend, gs::glm_cohort_scheduling(cc));
        dec.submit(lone);
        dec.run();
        const auto res = dec.take_finished();
        check(res.size() == 1U && res[0].error.empty() && res[0].ids == solo(lone), "lone prompt: ids == solo run");
        check(eng.prefill_calls == 1U && eng.whole_calls == 1U && eng.chunk_ok &&
              eng.asked_rows == std::vector<std::uint32_t>{0U} && eng.arithmetic == std::vector<bool>{true},
              "lone prompt (no other lane decodes): one whole call in the CLI regime, pf_wmma admitted");
    }
    {
        LadderEngine eng(8U, chunk);
        eng.allow_whole = true;
        auto backend = gs::make_glm_cohort(eng, cc);
        sv::CohortDecoder dec(*backend, gs::glm_cohort_scheduling(cc));
        sv::CohortRequest decoding;
        decoding.id = 3U;
        decoding.prompt = {5U, 6U, 7U};
        decoding.max_tokens = 48U;
        decoding.retain = false;
        dec.submit(decoding);
        for (int i = 0; i < 3; ++i) dec.step();  // the short request is decoding
        const auto calls_before = eng.prefill_calls;
        eng.asked_rows.clear();
        dec.submit(lone);
        dec.run();
        const auto res = dec.take_finished();
        check(res.size() == 2U && std::ranges::all_of(res, [&](const sv::CohortResult& r) {
                  return r.error.empty() && r.ids == solo(r.id == lone.id ? lone : decoding);
              }), "concurrent prompt: every request's ids == its solo run");
        check(eng.prefill_calls - calls_before >= (lone.prompt.size() + chunk - 1U) / chunk && eng.chunk_ok &&
              eng.asked_rows == std::vector<std::uint32_t>{chunk},
              "concurrent prompt (another lane decodes): chunk calls for latency, the chunk at the ladder (declined)");
    }
}

int main() {
    try {
        solo_prefill_policy();
        solo_prefill_decoder();
        solo_prefill_schedule();
        prefill_arithmetic_by_slot();
        prompt_retention_and_media_binding();
        prompt_retention_unaligned_capture();
        seeded_draft_pricing();
        cohort_mtp_lookup_and_legacy_modes();
        (void)run_pair(4U, 3U, true, true, true, sv::PairLaneSpec::speculate, false, true);
        deferred_draft_context();
        group_short_boundary();
        graph_binding();
        linear_workspace();
        wide_target();
        flagged_prefix_after_stop();
        retained_target_catchup_uses_drafter_capacity();
        run_pacing();
        run_sampled_pair(1U, strix::SampledAcceptance::coupled);
        run_sampled_pair(16U, strix::SampledAcceptance::coupled);
        run_sampled_pair(16U, strix::SampledAcceptance::rejection);
        run_sampled_pair(16U, strix::SampledAcceptance::coupled, false);
        run_sampled_pair(16U, strix::SampledAcceptance::rejection, false);
        for (const auto n : {1U, 2U, 4U, 8U, 16U, 32U, 64U}) {
            (void)run_pair(n, 3U, true, true, true, sv::PairLaneSpec::speculate);
            (void)run_pair(n, 0U, true, true, false, sv::PairLaneSpec::plain);
        }
        (void)run_pair(7U, 3U, true, true, true);
        (void)run_pair(3U, 0U, true, true, false, sv::PairLaneSpec::legacy, true);
        (void)run_pair(7U, 3U, true, false, true);
        for (const std::uint32_t n : {1U, 2U, 4U, 8U}) {
            run_single(n, 3U, 0U);
            run_single(n, 3U, 4U);
            run_single(n, 0U, 4U);
            run_single(n, 3U, 4U, false);
            run_single(n, 3U, 4U, true, false);
        }
        for (const std::uint32_t n : {1U, 2U, 4U, 8U}) {
            run_group(n, 16U, true);
            run_group(n, 0U, true);
            run_group(n, 16U, false);
            run_group(n, 16U, true, false);
        }
        for (const std::uint32_t n : {2U, 8U}) run_group_pair(n);
        for (const std::uint32_t n : {2U, 4U, 8U, 16U}) run_group_pair(n, true);
        {   // Distinct grouped-prefill decline reasons.
            struct ReasonEngine : GroupEngine {
                using GroupEngine::GroupEngine;
                unsigned pipeline = 2U;
                [[nodiscard]] unsigned prefill_pipeline() const { return pipeline; }
            };
            ReasonEngine re(4U, 128U);
            re.supported = false;
            gs::CohortDecoderConfig media_cfg{4U, 128U, true};
            media_cfg.media = true;
            gs::GlmCohortDecoder<ReasonEngine> media_dec(re, media_cfg);
            check(std::string_view(media_dec.prefill_group_capacity().reason) == "glm-group-media", "group decline reason: media");
            gs::GlmCohortDecoder<ReasonEngine> no_mtp_dec(re, {4U, 128U, false});
            check(std::string_view(no_mtp_dec.prefill_group_capacity().reason) == "glm-group-no-mtp", "group decline reason: no-mtp");
            gs::GlmCohortDecoder<ReasonEngine> p2_dec(re, {4U, 128U, true});
            check(std::string_view(p2_dec.prefill_group_capacity().reason) == "glm-group-pipeline-2", "group decline reason: pipeline-2");
            re.pipeline = 1U;
            gs::GlmCohortDecoder<ReasonEngine> unsup_dec(re, {4U, 128U, true});
            check(std::string_view(unsup_dec.prefill_group_capacity().reason) == "glm-group-engine-unsupported", "group decline reason: engine-unsupported");
        }
        for (const std::uint32_t n : {1U, 4U, 8U}) {
            const auto local = run_pair(n, 3U);
            const auto flush = run_pair(n, 3U, false);
            // the commit's engine work rides in the next call: no commit message per drafted step
            check(local < flush, "pair n=" + std::to_string(n) + ": local commits send fewer messages (" +
                                     std::to_string(local) + " vs " + std::to_string(flush) + ")");
            // eager drafts: the stage call keeps the greedy rows and drafts the next step on both ranks, so a drafted
            // step sends one message (no propose, no empty round); ids equal either way
            const auto lazy = run_pair(n, 3U, true, false);
            check(local < lazy, "pair n=" + std::to_string(n) + ": eager drafts send fewer messages (" +
                                    std::to_string(local) + " vs " + std::to_string(lazy) + ")");
            std::cerr << "  messages: eager " << local << ", lazy " << lazy << ", flush " << flush << std::endl;
            (void)run_pair(n, 0U);
        }
    } catch (const std::exception& e) {
        std::cerr << "FAIL: exception " << e.what() << '\n';
        return 1;
    }
    if (failures != 0) {
        std::cerr << failures << " failure(s)\n";
        return 1;
    }
    std::cout << "glm cohort decoder tests: PASS\n";
    return 0;
}
