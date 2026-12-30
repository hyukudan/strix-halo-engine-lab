// ERNIE pair session protocol (include/strix/ernie/pair_session.hpp), host only: a fake device on each rank and an in-memory
// byte link. Checks greedy ids through the lead / follow loops, the per-request position reset, stop / length / context /
// cancel finishes, the sampled path (the follower returns the whole vocabulary row in frames, the lead decides), the
// refusal of a prompt at the context limit, the prompt windows of the shared layer pipeline, and the single option parser /
// resolver.
#include "strix/ernie/pair_speculation.hpp"
#include "strix/ernie/serve_slots.hpp"
#include "strix/exec/route_counters.hpp"
#include "strix/pair/gather_link.hpp"
#include "strix/pair/lane_overlap.hpp"
#include "strix/pair/wire_mode.hpp"
#include "strix/serve/logit_transform_selection.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <exception>
#include <iostream>
#include <memory>
#include <mutex>
#include <numeric>
#include <sstream>
#include <thread>
#include <tuple>
#include <vector>

namespace pr = strix::ernie::pair;

namespace {
int failures = 0;
void check(bool ok, const std::string& what) {
    if (!ok) {
        ++failures;
        std::cerr << "FAIL: " << what << '\n';
    }
}

template <class F>
bool rejects(F&& call) {
    try {
        call();
    } catch (const std::exception&) {
        return true;
    }
    return false;
}

void check_biased_pick(std::span<const float> logits, std::uint32_t winner, std::uint32_t rival) {
    strix::serve::LogitTransformSelection select({0, 0, 1, {{rival, 1.5}}}, {});
    check(pr::first_argmax(logits) == winner && select.select(logits) == rival,
          "finite scores flip to the biased runner-up");
}

struct Channel {
    std::mutex m;
    std::condition_variable cv;
    // Keep the byte-stream semantics, including reads crossing frames.
    // A deque of individual bytes makes full vocabulary frames allocate
    // thousands of tiny blocks under the Windows standard library.
    std::deque<std::vector<std::byte>> frames;
    std::size_t offset = 0, available = 0;
    bool closed = false;
};
class MemLink {
    std::shared_ptr<Channel> out_, in_;
    bool verified_ = false;
public:
    MemLink(std::shared_ptr<Channel> out, std::shared_ptr<Channel> in, bool verified = false)
        : out_(std::move(out)), in_(std::move(in)), verified_(verified) {}
    // An in-process link loses nothing; false (the default) keeps the acknowledged bulk framing of the other tests.
    [[nodiscard]] bool verifies_delivery() const noexcept { return verified_; }
    void send(std::span<const std::byte> message) {
        {
            const std::lock_guard lock(out_->m);
            if (out_->closed) throw std::runtime_error("follower link closed");
            if (message.empty()) return;
            out_->frames.emplace_back(message.begin(), message.end());
            out_->available += message.size();
        }
        out_->cv.notify_all();
    }
    void receive(std::span<std::byte> message) {
        std::unique_lock lock(in_->m);
        in_->cv.wait(lock, [&] { return in_->closed || in_->available >= message.size(); });
        if (in_->available < message.size()) throw std::runtime_error("follower link closed");
        while (!message.empty()) {
            const auto& frame = in_->frames.front();
            const auto n = std::min(message.size(), frame.size() - in_->offset);
            std::memcpy(message.data(), frame.data() + in_->offset, n);
            message = message.subspan(n);
            in_->available -= n;
            in_->offset += n;
            if (in_->offset == frame.size()) {
                in_->frames.pop_front();
                in_->offset = 0;
            }
        }
    }
    void exchange(std::span<const std::byte> out, std::span<std::byte> in) {
        send(out);
        receive(in);
    }
    void abort(const std::string&) {
        {
            const std::scoped_lock lock(in_->m, out_->m);
            in_->closed = out_->closed = true;
        }
        in_->cv.notify_all();
        out_->cv.notify_all();
    }
};

constexpr unsigned kVocab = 40000;  // above the 16,384-float logits frame: the reply moves in three frames

// The fake model: the seam rows carry the fed id and its position (two floats per row of the window seam, kFlatFloats per
// decode row); the follower's logits peak at a token that is a function of the last row, so the ids are known in closed form.
std::uint32_t model_next(std::uint32_t last_id, unsigned position_of_last) { return (last_id * 7U + position_of_last + 3U) % kVocab; }

constexpr std::size_t kFakeRowBytes = 2U * sizeof(float);   // window seam rows of the fake: {id, position}
using Layers = strix::pair::layers::StageOps;

struct LeadDevice {
    pr::StepInfo step;
    unsigned resets = 0;
    std::vector<float> seam, window_rows;
    std::vector<unsigned> window_starts;
    std::vector<unsigned> rewinds;
    std::uint32_t grouped_calls = 0U;
    std::uint32_t fail_group_call = 0U;  // > 0: that lead_group call throws (a stage-0 failure between two cohorts)
    void reset() { ++resets; }
    void select_slot(unsigned) {}
    void rewind(unsigned position) { rewinds.push_back(position); }
    void read_embedding(std::uint32_t id, std::span<float> row) { row.front() = static_cast<float>(id); }
    std::shared_ptr<strix::pair::PipeStaging> make_staging(std::size_t) { return nullptr; }
    Layers stage_ops(unsigned, unsigned base = 0U) {
        Layers ops;
        ops.row_bytes = kFakeRowBytes;
        ops.forward = [this, base](std::span<const std::uint32_t> ids, const strix::pair::layers::Window& w, bool head) {
            check(!head, "rank 0 never runs the head");
            window_starts.push_back(base + w.start);
            window_rows.assign(std::size_t{w.rows} * 2U, 0.0F);
            for (unsigned r = 0; r < w.rows; ++r) {
                window_rows[std::size_t{r} * 2U] = static_cast<float>(ids[r]);
                window_rows[std::size_t{r} * 2U + 1U] = static_cast<float>(base + w.start + r);
            }
        };
        ops.seam = [this](strix::pair::PipeFrame& f, bool save, std::size_t bytes) {
            check(save && bytes == window_rows.size() * sizeof(float), "rank 0 only saves its window rows");
            std::memcpy(f.payload.data(), window_rows.data(), bytes);
        };
        ops.fence = [] {};
        return ops;
    }
    unsigned widest_step = 0;  // widest decode / verify step in ONE lead_rows call (batched verify window)
    std::span<const float> lead_rows(std::span<const std::uint32_t> ids, const pr::StepInfo& info) {
        step = info;
        check(ids.size() == info.rows, "lead_rows: one id per row");
        widest_step = std::max(widest_step, info.rows);
        seam.assign(std::size_t{info.rows} * pr::kFlatFloats, 0.0F);
        for (unsigned r = 0; r < info.rows; ++r) {
            seam[std::size_t{r} * pr::kFlatFloats] = static_cast<float>(ids[r]);
            seam[std::size_t{r} * pr::kFlatFloats + 1U] = static_cast<float>(info.position + r);
        }
        return seam;
    }
    std::span<const float> lead_group(std::span<const strix::session::SlotBook::Group> plan,
                                      std::span<const std::uint32_t> ids) {
        if (++grouped_calls == fail_group_call) throw std::runtime_error("injected stage-0 failure");
        seam.assign(ids.size() * pr::kFlatFloats, 0.0F);
        for (const auto& g : plan) {
            for (unsigned r = 0; r < g.rows; ++r) {
                const auto offset = std::size_t{g.row0 + r} * pr::kFlatFloats;
                seam[offset] = static_cast<float>(ids[g.row0 + r]);
                seam[offset + 1U] = static_cast<float>(g.pos0 + r);
            }
        }
        return seam;
    }
};
struct FollowDevice {
    pr::StepInfo step;
    explicit FollowDevice(std::uint32_t repeat = 0U) : period(repeat) {}
    std::uint32_t period;
    unsigned resets = 0, heads = 0, id_steps = 0;  // id_steps: greedy verify windows (follow_ids)
    unsigned final_windows = 0U;
    std::uint32_t grouped_calls = 0U;
    std::vector<unsigned> positions;   // window starts of the prompt, then the position of each decode row
    std::vector<unsigned> rewinds;
    std::vector<float> in_rows, last_logits;
    std::vector<std::uint32_t> prompt_seen;
    std::vector<std::uint32_t> state, last_state;
    std::vector<std::uint64_t> row_hashes, last_hashes;
    void select_slot(unsigned lane) {
        if (lane != active_slot) {
            std::swap(state, lane_states.at(active_slot));
            std::swap(row_hashes, lane_hashes.at(active_slot));
            active_slot = lane;
            std::swap(state, lane_states.at(active_slot));
            std::swap(row_hashes, lane_hashes.at(active_slot));
        }
    }
    unsigned active_slot = 0;
    std::array<std::vector<std::uint32_t>, pr::kServeSlots> lane_states;
    std::array<std::vector<std::uint64_t>, pr::kServeSlots> lane_hashes;
    void reset() {
        ++resets;
        if (!state.empty()) {
            last_state = std::move(state);
            last_hashes = std::move(row_hashes);
            state.clear();
            row_hashes.clear();
        }
    }
    void rewind(unsigned position) {
        rewinds.push_back(position);
        if (period) {
            state.resize(position);
            row_hashes.resize(position);
        }
    }
    std::shared_ptr<strix::pair::PipeStaging> make_staging(std::size_t) { return nullptr; }
    void peak(std::uint32_t id, unsigned pos, std::vector<float>& logits) {
        logits.assign(kVocab, 0.0F);
        const auto best = period ? (id + 1U) % period : model_next(id, pos);
        logits[best] = 10.0F;
        logits[(best + 1U) % kVocab] = 9.0F;  // the runner-up the sampled test picks
    }
    unsigned prompt_ids = 0U, prompt_scores = 0U;
    bool expect_scores = false;
    Layers stage_ops(unsigned, bool scores, unsigned base = 0U) {
        expect_scores = scores;
        Layers ops;
        ops.row_bytes = kFakeRowBytes;
        ops.forward = [this, base](std::span<const std::uint32_t> ids, const strix::pair::layers::Window& w, bool head) {
            positions.push_back(base + w.start);
            prompt_seen.insert(prompt_seen.end(), ids.begin(), ids.end());
            check(in_rows.size() == std::size_t{w.rows} * 2U, "the window's rows were loaded before the forward");
            check(!period || state.size() == base + w.start, "a prompt window starts at the lane's frontier");
            for (unsigned r = 0; r < w.rows; ++r)
                check(in_rows[std::size_t{r} * 2U] == static_cast<float>(ids[r]) &&
                      in_rows[std::size_t{r} * 2U + 1U] == static_cast<float>(base + w.start + r),
                      "seam row = token and position");
            if (head) {
                ++heads;
                const auto last = std::size_t{w.rows - 1U} * 2U;
                peak(static_cast<std::uint32_t>(in_rows[last]), static_cast<unsigned>(in_rows[last + 1U]), last_logits);
            }
            if (period) {
                state.insert(state.end(), ids.begin(), ids.end());
                row_hashes.resize(state.size());
                if (head) row_hashes.back() = logit_hash(last_logits);
            }
        };
        ops.seam = [this](strix::pair::PipeFrame& f, bool save, std::size_t bytes) {
            check(!save, "rank 1 only loads");
            in_rows.resize(bytes / sizeof(float));
            std::memcpy(in_rows.data(), f.payload.data(), bytes);
        };
        ops.fence = [] {};
        return ops;
    }
    std::span<const float> head_logits() {
        check(expect_scores, "ID-only prompt requested host logits");
        ++prompt_scores;
        return last_logits;
    }
    std::uint32_t prompt_token() {
        check(!expect_scores, "scored prompt skipped host logits");
        ++prompt_ids;
        return pr::first_argmax(last_logits);
    }
    // Like the HIP rank: the head on every row of the step, logits [rows][vocab].
    void follow_rows(const pr::StepInfo& h, std::span<const float> seam, std::vector<float>& logits) {
        step = h;
        check(seam.size() == std::size_t{h.rows} * pr::kFlatFloats, "the step's seam is one contiguous window");
        logits.clear();
        std::vector<float> row;
        for (unsigned r = 0; r < h.rows; ++r) {
            positions.push_back(h.position + r);
            ++heads;
            const auto at = std::size_t{r} * pr::kFlatFloats;
            const auto id = static_cast<std::uint32_t>(seam[at]);
            peak(id, static_cast<unsigned>(seam[at + 1U]), row);
            if (period) {
                check(state.size() == h.position + r, "verify rows follow the state frontier");
                state.push_back(id);
                row_hashes.push_back(logit_hash(row));
            }
            logits.insert(logits.end(), row.begin(), row.end());
        }
    }
    void follow_final(const pr::StepInfo& h, std::span<const float> seam, std::span<std::uint32_t> ids,
                      std::vector<float>& last) {
        ++final_windows;
        std::vector<float> logits;
        follow_rows(h, seam, logits);
        for (std::size_t r = 0; r < ids.size(); ++r)
            ids[r] = pr::first_argmax(std::span<const float>(logits).subspan(r * kVocab, kVocab));
        last.assign(logits.end() - kVocab, logits.end());
    }
    // Greedy verify: the same rows, only the ids (the device argmax of the HIP rank).
    void follow_ids(const pr::StepInfo& h, std::span<const float> seam, std::span<std::uint32_t> ids) {
        check(ids.size() == h.rows, "follow_ids takes one id per row");
        ++id_steps;
        std::vector<float> logits;
        follow_rows(h, seam, logits);
        const auto vocab = logits.size() / h.rows;
        for (unsigned r = 0; r < h.rows; ++r)
            ids[r] = pr::first_argmax(std::span<const float>(logits).subspan(std::size_t{r} * vocab, vocab));
    }
    void follow_group(std::span<const strix::session::SlotBook::Group> plan, std::span<const pr::ServeGroup> groups,
                      std::span<const float> seam, pr::ServeReply& reply) {
        ++grouped_calls;
        reply.ids.resize(seam.size() / pr::kFlatFloats);
        reply.scores.resize(plan.size());
        std::vector<float> logits;
        for (std::size_t i = 0; i < plan.size(); ++i) {
            const auto& g = plan[i];
            select_slot(g.slot);
            const auto rows = seam.subspan(std::size_t{g.row0} * pr::kFlatFloats, std::size_t{g.rows} * pr::kFlatFloats);
            check(static_cast<std::uint32_t>(rows[1]) == g.pos0, "grouped peers agree on each lane position");
            follow_rows({0U, g.pos0, g.rows, strix::exec::Phase::verify}, rows, logits);
            for (std::uint32_t r = 0; r < g.rows; ++r)
                reply.ids[g.row0 + r] = pr::first_argmax(std::span(logits).subspan(std::size_t{r} * kVocab, kVocab));
            if (groups[i].scores != 0U) reply.scores[i].assign(logits.end() - kVocab, logits.end());
        }
    }

    static std::uint64_t logit_hash(std::span<const float> scores) {
        std::uint64_t hash = 14695981039346656037ULL;
        for (const float score : scores) {
            hash ^= std::bit_cast<std::uint32_t>(score);
            hash *= 1099511628211ULL;
        }
        return hash;
    }
};

struct Pair {
    std::shared_ptr<Channel> a = std::make_shared<Channel>(), b = std::make_shared<Channel>();
    MemLink lead{a, b}, follower{b, a};
    LeadDevice lead_device;
    FollowDevice follow_device;
    std::uint64_t served = 0;
    std::exception_ptr peer_error;
    explicit Pair(pr::FollowerDraft draft = {}, std::uint32_t period = 0U, std::uint32_t slots = 0U, bool grouped = false,
                  std::vector<pr::FollowerDraft> slot_drafts = {}, bool verified = false,
                  pr::FollowerDraftLanes draft_lanes = {}, bool resume = false)
        : lead(a, b, verified), follower(b, a, verified), follow_device(period),
          thread([this, draft = std::move(draft), slots, grouped, each = std::move(slot_drafts),
                  lanes = std::move(draft_lanes), resume] {
              try {
                  if (slots) {
                      const bool together = static_cast<bool>(lanes);
                      pr::agree_cohort(follower, 1U, slots, pr::kContextLimit, grouped, !each.empty(), 0U, together,
                                       resume);
                      served = pr::follow_cohort(follow_device, follower, slots, draft, pr::kContextLimit,
                                                 grouped, !each.empty(), each, lanes, resume);
                  } else {
                      served = pr::follow(follow_device, follower, draft);
                  }
              } catch (...) {
                  peer_error = std::current_exception();
                  follower.abort({});
              }
          }) {}
    std::thread thread;
    ~Pair() {
        if (!thread.joinable()) return;
        lead.abort({});
        thread.join();
        if (peer_error) {
            try {
                std::rethrow_exception(peer_error);
            } catch (const std::exception& e) {
                std::cerr << "follower: " << e.what() << '\n';
            }
        }
    }
    void finish(bool cohort = false) {
        if (cohort) pr::send_value(lead, pr::CohortCommand{pr::CohortOp::done, 0U});
        else pr::lead_done(lead);
        thread.join();
        if (peer_error) std::rethrow_exception(peer_error);
    }
};

std::vector<std::uint32_t> expected(std::vector<std::uint32_t> prompt, unsigned count) {
    std::vector<std::uint32_t> ids;
    std::uint32_t last = prompt.back();
    unsigned position = static_cast<unsigned>(prompt.size()) - 1U;
    for (unsigned i = 0; i < count; ++i) {
        last = model_next(last, position);
        ids.push_back(last);
        position = i == 0U ? static_cast<unsigned>(prompt.size()) : position + 1U;
    }
    return ids;
}

// overlap: the serve binding's form (strix/pair/lane_overlap.hpp): lane i+1 is issued before lane i's id is read when
// lane i is overlappable (greedy; the odd lanes here), the follower serves the commands in arrival order.
void interleaved_cohort(bool overlap, bool grouped = false) {
    constexpr std::uint32_t lanes = 8U, period = 31U;
    using Slot = pr::PairSlot<LeadDevice, MemLink>;
    std::vector<std::pair<std::uint32_t, std::uint32_t>> draft_committed;
    pr::FollowerDraft draft;
    if (grouped) {
        draft.start = [](std::uint32_t rows) { return rows != 0U; };
        draft.keep = [&](std::uint32_t start, std::uint32_t rows) { draft_committed.emplace_back(start, rows); };
    }
    Pair p(std::move(draft), period, lanes, grouped);
    pr::agree_cohort(p.lead, 0U, lanes, pr::kContextLimit, grouped);
    strix::pair::layers::LayerDecodeRound layout(lanes, pr::kContextLimit);
    strix::pair::layers::CohortLayers payload(pr::layer_link(p.lead), false);
    std::array<pr::LeadRequest, lanes> requests{};
    std::array<std::optional<Slot>, lanes> slots{};
    std::array<std::uint32_t, lanes> last{};
    for (std::uint32_t lane = 0; lane < lanes; ++lane) {
        auto& request = requests[lane];
        request.chat = lane;
        request.max_tokens = 5U;
        request.final_logits = lane % 2U == 0U;
        slots[lane].emplace(p.lead_device, p.lead, request, grouped && lane == 0U, lane);
        const std::vector<std::uint32_t> prompt(lane + 2U, lane + 1U);
        last[lane] = slots[lane]->prefill_slot_first(lane, prompt, true);
        check(last[lane] == lane + 2U, "cohort prefill returns each lane's first id");
    }
    std::size_t overlapped = 0;
    for (std::uint32_t round = 0; round < 4U; ++round) {
        std::array<std::uint32_t, lanes> tops{}, ids{};
        if (grouped) {
            const std::array<std::uint32_t, lanes> members{7, 3, 0, 1, 4, 6, 5, 2};
            if (round == 0U) {
                const std::array<std::uint32_t, 2> duplicate{7, 7};
                bool refused = false;
                try {
                    pr::lead_group_decode(p.lead_device, p.lead, payload, layout, duplicate,
                        std::span(ids).first(2), std::span(tops).first(2),
                        [&](std::uint32_t lane) -> Slot& { return slots[lane].value(); });
                } catch (const std::invalid_argument&) { refused = true; }
                check(refused && p.lead_device.grouped_calls == 0U, "duplicate slot refused before device work");
            }
            for (std::size_t i = 0; i < members.size(); ++i) ids[i] = last[members[i]];
            std::array<std::uint32_t, lanes> packed{};
            pr::lead_group_decode(p.lead_device, p.lead, payload, layout, members, ids, packed,
                [&](std::uint32_t lane) -> Slot& { return slots[lane].value(); });
            for (std::size_t i = 0; i < members.size(); ++i) tops[members[i]] = packed[i];
        } else {
            overlapped += strix::pair::overlap_two_stage_lanes(
            lanes,
            [&](std::size_t lane) {
                ids[lane] = last[lane];
                slots[lane]->issue_decode(std::span(ids).subspan(lane, 1U));
            },
            [&](std::size_t lane) {
                slots[lane]->finish_decode(std::span(ids).subspan(lane, 1U), std::span(tops).subspan(lane, 1U));
            },
            [&](std::size_t lane) { return slots[lane]->decode_overlappable(); }, overlap);
        }
        for (std::uint32_t lane = 0; lane < lanes; ++lane) {
            const std::uint32_t top = tops[lane];
            check(top == lane + round + 3U, "interleaved verify uses the lane's position and id");
            if (requests[lane].final_logits) {
                std::vector<float> logits(kVocab);
                slots[lane]->read_slot_logits(0U, logits);
                check(pr::first_argmax(logits) == top, "interleaved scored response keeps the lane's logits");
            }
            last[lane] = top;
        }
    }
    // Odd lanes are greedy (overlappable); lanes 1, 3 and 5 are followed by another lane: 3 per round.
    check(overlapped == (overlap ? 3U * 4U : 0U), "greedy lanes overlap, sampled lanes run serially");
    for (std::uint32_t lane = 0; lane < lanes; ++lane) slots[lane]->release_slot(lane);
    // Reuse one lane after all previous requests have ended, with a different prompt length.
    const std::vector<std::uint32_t> fresh{28U};
    slots[3].emplace(p.lead_device, p.lead, requests[3], false, 3U);
    check(slots[3]->prefill_slot_first(3U, fresh, true) == 29U, "released lane starts a fresh prompt");
    slots[3]->release_slot(3U);
    p.finish(true);
    check(p.served == lanes * 5U + 1U, "follower completed eight live requests and a reused lane");
    check(p.lead_device.grouped_calls == (grouped ? 4U : 0U) &&
          p.follow_device.grouped_calls == p.lead_device.grouped_calls,
          "one grouped forward per rank and round");
    if (grouped)
        check(draft_committed == std::vector<std::pair<std::uint32_t, std::uint32_t>>{
                  {0U, 2U}, {2U, 1U}, {3U, 1U}, {4U, 1U}, {5U, 1U}},
              "grouped rounds advance the live model drafter only on its own lane");
}

// Two-cohort rotation of the packed decode round (pr::PairDecodeShapes, shared strix/pair/lane_overlap.hpp) over the
// loopback pair: the follower is unchanged and serves the cohorts' commands in arrival order.
struct CohortRig {
    static constexpr std::uint32_t kLanes = 8U, kPeriod = 63U;
    using Slot = pr::PairSlot<LeadDevice, MemLink>;
    std::uint32_t kept = 0U;
    Pair p;
    strix::pair::layers::LayerDecodeRound layout{kLanes, pr::kContextLimit};
    strix::pair::layers::CohortLayers payload;
    std::array<pr::LeadRequest, kLanes> requests{};
    std::array<std::optional<Slot>, kLanes> slots{};
    std::array<std::uint32_t, kLanes> last{};

    static pr::FollowerDraft draft(std::uint32_t& kept) {
        pr::FollowerDraft d;
        d.start = [](std::uint32_t rows) { return rows != 0U; };
        d.keep = [&kept](std::uint32_t, std::uint32_t rows) { kept += rows; };
        return d;
    }
    // scored: bit `lane` = the lane reads its final scores. Prompts of lane * 5 + 2 rows: unbalanced contexts.
    explicit CohortRig(std::uint32_t scored, bool live_lane0 = false, bool one_way = true)
        : p(draft(kept), kPeriod, kLanes, true, {}, one_way), payload(pr::layer_link(p.lead), one_way) {
        pr::agree_cohort(p.lead, 0U, kLanes, pr::kContextLimit, true);
        for (std::uint32_t lane = 0; lane < kLanes; ++lane) {
            auto& request = requests[lane];
            request.chat = lane;
            request.max_tokens = 12U;
            request.final_logits = ((scored >> lane) & 1U) != 0U;
            slots[lane].emplace(p.lead_device, p.lead, request, live_lane0 && lane == 0U, lane);
            const std::vector<std::uint32_t> prompt(lane * 5U + 2U, lane + 1U);
            last[lane] = slots[lane]->prefill_slot_first(lane, prompt, true);
        }
    }
    pr::DecodeShapeStep step(pr::PairDecodeShapes& shapes, std::vector<std::uint32_t> members,
                             const std::string& what) {
        std::vector<std::uint32_t> ids, top(members.size(), 0U);
        for (const auto lane : members) ids.push_back(last[lane]);
        const auto out = shapes.decode(p.lead_device, p.lead, payload, layout, members, ids, top,
                                       [&](std::uint32_t lane) -> Slot& { return slots[lane].value(); },
                                       [&](std::uint32_t lane) { p.lead_device.select_slot(lane); });
        for (std::size_t i = 0; i < members.size(); ++i) {
            const auto lane = members[i];
            check(top[i] == (last[lane] + 1U) % kPeriod, what + ": the packed round's id for every row");
            if (requests[lane].final_logits) {
                std::vector<float> logits(kVocab);
                slots[lane]->read_slot_logits(0U, logits);
                check(pr::first_argmax(logits) == top[i], what + ": a scored lane keeps its own logits");
            }
            last[lane] = top[i];
        }
        return out;
    }
    void close() {
        for (std::uint32_t lane = 0; lane < kLanes; ++lane)
            if (slots[lane]) slots[lane]->release_slot(lane);
        p.finish(true);
    }
};

void rotated_cohorts() {
    using strix::pair::DecodeShape;
    const std::vector<std::uint32_t> all{7, 3, 0, 1, 4, 6, 5, 2};
    {  // forced rotation, greedy lanes: two packed rounds per step on both ranks, then early finishes
        CohortRig rig(0U);
        pr::PairDecodeShapes shapes(pr::DecodeShapeMode::rotated, true);
        for (int round = 0; round < 3; ++round) {
            const auto s = rig.step(shapes, all, "rotated C8");
            check(s.shape == DecodeShape::rotated && s.passes == 2U && s.max_pass_rows == 4U, "C8 runs as 4 + 4");
        }
        check(rig.p.lead_device.grouped_calls == 6U, "two packed rounds per step on the lead");
        rig.slots[1]->release_slot(1U);  // early finishes (EOS / cancel) between steps
        rig.slots[1].reset();
        rig.slots[6]->release_slot(6U);
        rig.slots[6].reset();
        auto s = rig.step(shapes, {7, 3, 0, 4, 5, 2}, "rotated C6");
        check(s.shape == DecodeShape::rotated && rig.p.lead_device.grouped_calls == 8U, "C6 after two finishes");
        s = rig.step(shapes, {0, 4, 5}, "rotated C3");
        check(s.shape == DecodeShape::rotated && s.max_pass_rows == 2U && rig.p.lead_device.grouped_calls == 9U,
              "C3: one packed pair first, the lone lane's own decode last");
        s = rig.step(shapes, {4, 5}, "rotated C2");
        check(s.shape == DecodeShape::rotated && rig.p.lead_device.grouped_calls == 9U, "C2: two one-row cohorts");
        rig.close();
        check(rig.p.follow_device.grouped_calls == 9U, "the follower ran every packed round in arrival order");
    }
    {  // an acknowledged payload (the transport does not verify delivery) keeps the packed round
        CohortRig rig(0U, false, false);
        pr::PairDecodeShapes shapes(pr::DecodeShapeMode::rotated, true);
        const auto s = rig.step(shapes, all, "acked C8");
        check(s.shape == DecodeShape::grouped && shapes.kept_grouped("acked-payload") == 1U,
              "rotation needs one-way payload sends");
        rig.close();
    }
    {  // grouped (the default) is the incumbent packed round: one pass, no timing, no refusal
        CohortRig rig(0U);
        pr::PairDecodeShapes shapes(pr::DecodeShapeMode::grouped, true);
        const auto s = rig.step(shapes, all, "grouped C8");
        check(s.shape == DecodeShape::grouped && s.passes == 1U && !s.kept_grouped &&
                  shapes.meter().first.samples() == 0U && rig.p.lead_device.grouped_calls == 1U,
              "grouped mode = lead_group_decode");
        rig.close();
    }
    {  // scores: the first cohort's reply must be ids only; the second may carry score frames
        CohortRig rig(0x55U);  // even lanes scored
        pr::PairDecodeShapes shapes(pr::DecodeShapeMode::rotated, true);
        auto s = rig.step(shapes, all, "scored C8");
        check(s.shape == DecodeShape::grouped && shapes.kept_grouped("scored-reply") == 1U,
              "scored lanes in both cohorts keep the packed round");
        s = rig.step(shapes, {1, 3, 5, 7, 6}, "one scored lane");
        check(s.shape == DecodeShape::rotated, "a greedy cohort goes first, the scored one last");
        rig.close();
    }
    {  // a live drafter lane alone is not overlappable: it goes second; not invariant: never leaves the packed round
        CohortRig rig(0U, true);
        pr::PairDecodeShapes shapes(pr::DecodeShapeMode::rotated, true);
        auto s = rig.step(shapes, {0, 1}, "live C2");
        check(s.shape == DecodeShape::rotated, "the live lane's own decode runs last");
        pr::PairDecodeShapes strict(pr::DecodeShapeMode::rotated, false);
        s = rig.step(strict, all, "not invariant");
        check(s.shape == DecodeShape::grouped && strict.kept_grouped("rows-not-invariant") == 1U,
              "without the row contract the step stays packed");
        rig.close();
        check(rig.kept != 0U, "the follower advanced the live lane's drafter");
    }
    {  // auto: unmeasured, then the fits (a flat clock: two passes cost more) keep grouped; seeded state-bound fits rotate
        CohortRig rig(0U);
        double now = 0.0;
        pr::PairDecodeShapes shapes(pr::DecodeShapeMode::automatic, true, [&now] { return now += 1.0; }, 8U, 3U);
        for (int round = 0; round < 5; ++round) (void)rig.step(shapes, all, "auto C8");
        check(shapes.kept_grouped("unmeasured") == 3U && shapes.kept_grouped("predicted-grouped") == 2U,
              "auto waits for its own samples, then keeps grouped when two passes cost more");
        pr::PairDecodeShapes seeded(pr::DecodeShapeMode::automatic, true, [&now] { return now += 1.0; }, 8U, 3U);
        const strix::pair::StageDecodeCost stage{.fixed_ms = 0.1, .per_row_ms = 0.0, .per_state_ms = 1.0};
        for (const std::size_t rows : {2U, 3U, 4U, 5U, 6U, 7U, 8U, 4U}) {
            const double state = 20.0 * static_cast<double>(rows) + static_cast<double>(rows * rows);
            seeded.meter().first.add(rows, state, stage.ms(rows, state));
            seeded.meter().last.add(rows, state, stage.ms(rows, state));
            seeded.meter().record(DecodeShape::grouped, 2.0 * stage.ms(rows, state), 2.0 * stage.ms(rows, state),
                                  2.0 * stage.ms(rows, state));
        }
        const auto s = rig.step(seeded, all, "auto seeded");
        check(s.shape == DecodeShape::rotated && seeded.meter().total(DecodeShape::rotated).rounds == 1U,
              "state-bound measured stages rotate");
        check(seeded.describe().find("rotated{rounds=1") != std::string::npos, "the receipt line names the rounds");
        rig.close();
    }
    {  // failure between the two cohorts: the caller aborts the pair; a fresh pair retries the same requests
        std::array<std::uint32_t, CohortRig::kLanes> before{};
        {
            CohortRig rig(0U);
            before = rig.last;
            rig.p.lead_device.fail_group_call = 2U;
            pr::PairDecodeShapes shapes(pr::DecodeShapeMode::rotated, true);
            bool threw = false;
            try {
                std::vector<std::uint32_t> ids, top(all.size());
                for (const auto lane : all) ids.push_back(rig.last[lane]);
                (void)shapes.decode(rig.p.lead_device, rig.p.lead, rig.payload, rig.layout, all, ids, top,
                    [&](std::uint32_t lane) -> CohortRig::Slot& { return rig.slots[lane].value(); },
                    [](std::uint32_t) {});
            } catch (const std::runtime_error&) { threw = true; }
            check(threw && rig.p.lead_device.grouped_calls == 2U, "the second cohort's stage-0 failure propagates");
            rig.p.lead.abort({});  // the binder's abort: the follower leaves its loop
        }
        CohortRig retry(0U);
        check(retry.last == before, "the retried pair starts from the same prompts");
        pr::PairDecodeShapes shapes(pr::DecodeShapeMode::rotated, true);
        const auto s = retry.step(shapes, all, "retry C8");
        check(s.shape == DecodeShape::rotated, "the retry rotates");
        bool refused = false;
        try {
            (void)retry.step(shapes, {2, 2, 3, 4}, "duplicate");
        } catch (const std::invalid_argument&) { refused = true; }
        check(refused && retry.p.lead_device.grouped_calls == 2U, "a duplicate lane is refused before device work");
        retry.close();
    }
}

void round_offer_budget() {
    struct Slots {
        bool model_ready(std::uint32_t) const { return true; }
        void propose(std::uint32_t lane, std::uint32_t anchor, std::uint32_t depth, std::vector<std::uint32_t>& ids) {
            ids.assign(depth, lane * 10U + anchor);
        }
    } slots;
    pr::PairDraft<Slots> draft(slots, strix::ernie::dspark_declaration.id, 4U, 3U);
    const std::array<strix::serve::CohortProposal, 4> lanes{{
        {.lane = 0U, .room = 2U, .pending = 1U}, {.lane = 1U, .room = 2U, .pending = 2U},
        {.lane = 2U, .room = 2U, .pending = 3U}, {.lane = 3U, .room = 2U, .pending = 4U}}};
    for (const auto start : {0U, 2U}) {
        draft.propose_round(lanes);
        for (std::uint32_t lane = 0; lane < lanes.size(); ++lane) {
            std::vector<std::uint32_t> ids;
            std::vector<double> probabilities;
            draft.propose(lane, 2U, ids, probabilities);
            const auto count = lane == start ? 2U : lane == start + 1U ? 1U : 0U;
            check(ids == std::vector<std::uint32_t>(count, lane * 10U + lanes[lane].pending),
                  "fixed-block draft budget rotates without borrowing another lane's candidates");
        }
    }
}

template <class Refusal, class Lead, class Follow>
bool pair_refuses(Lead lead, Follow follow);

// draft_lanes on the lead's binding: with a slot that drafts its lanes together, PairDraft::propose_round offers every lane
// the ids of the lane-by-lane round (same rotation, same depths), calls the slot once per round with two or more drafting
// lanes, and counts one launch of the draft_lanes route per such round (no capture, no replay); a lone drafting lane keeps
// its own chain call and counts nothing.
void round_offer_lanes() {
    struct Slots {
        bool together = false;
        std::uint32_t lone = 0U, rounds = 0U;
        std::vector<std::uint32_t> widths;
        bool model_ready(std::uint32_t) const { return true; }
        void propose(std::uint32_t lane, std::uint32_t anchor, std::uint32_t depth, std::vector<std::uint32_t>& ids) {
            ++lone;
            ids.resize(depth);
            for (std::uint32_t d = 0; d < depth; ++d) ids[d] = lane * 1000U + anchor * 10U + d;
        }
        [[nodiscard]] bool lanes_draft() const { return together; }
        void propose_lanes(std::span<const pr::LaneProposal> lanes) {
            ++rounds;
            widths.push_back(static_cast<std::uint32_t>(lanes.size()));
            for (const auto& lane : lanes) {
                lane.out->resize(lane.depth);
                for (std::uint32_t d = 0; d < lane.depth; ++d) (*lane.out)[d] = lane.lane * 1000U + lane.anchor * 10U + d;
            }
        }
    };
    namespace ex = strix::exec;
    for (const auto concurrency : {1U, 2U, 4U, 8U}) {
        const auto budget = pr::serve_verify_rows(concurrency) - concurrency;
        Slots solo, joint;
        joint.together = true;
        pr::PairDraft<Slots> one(solo, strix::ernie::dspark_declaration.id, concurrency, budget);
        pr::PairDraft<Slots> many(joint, strix::ernie::dspark_declaration.id, concurrency, budget);
        check(!one.lanes_draft() && many.lanes_draft(), "lanes_draft follows the slot");
        ex::RouteCounters counters;
        std::uint64_t multi = 0;
        for (std::uint32_t round = 0; round < 6U; ++round) {
            std::vector<strix::serve::CohortProposal> lanes;
            for (std::uint32_t lane = 0; lane < concurrency; ++lane)
                lanes.push_back({.lane = lane, .room = 1U + (lane + round) % 7U, .position = 40U + lane,
                                 .pending = 3U + lane + round});
            if (concurrency > 2U) lanes[1].room = 0U;  // a lane without room drafts in neither form
            {
                const ex::RouteCounterScope count(&counters);
                one.propose_round(lanes);
                const auto before = joint.rounds;
                many.propose_round(lanes);
                multi += joint.rounds - before;
            }
            for (std::uint32_t lane = 0; lane < concurrency; ++lane) {
                std::vector<std::uint32_t> a, b;
                std::vector<double> pa, pb;
                one.propose(lane, 7U, a, pa);
                many.propose(lane, 7U, b, pb);
                check(a == b, "draft_lanes offers the lane-by-lane ids at C" + std::to_string(concurrency));
            }
        }
        const auto& lane_route = counters.graphs[static_cast<std::size_t>(ex::GraphRoute::draft_lanes)];
        check(many.lane_rounds() == multi && one.lane_rounds() == 0U, "lane rounds count the multi-lane passes");
        check(lane_route.launches == multi && lane_route.captures == 0U && lane_route.replays == 0U,
              "draft_lanes route: one launch per multi-lane pass, no capture or replay");
        check(std::ranges::all_of(joint.widths, [](std::uint32_t w) { return w >= 2U; }), "a multi-lane pass has two lanes");
        if (concurrency == 1U) check(multi == 0U && joint.lone == 6U, "C1 keeps the one-lane chain call");
        else check(multi == 6U, "every round at C" + std::to_string(concurrency) + " drafts its lanes together");
    }
}

// The propose_round wire (draft_lanes negotiated on both ranks): one message carries the proposals of a round's lanes
// and the follower's lane hook sees exactly the lane, embedding rows (the noise row on the lane's first proposal only),
// anchor and position each WindowOp::propose would have handed that lane's hook, with the same ids back.
void propose_round_wire() {
    using Slot = pr::PairSlot<LeadDevice, MemLink>;
    constexpr std::uint32_t period = 113U;
    const auto hidden = static_cast<std::size_t>(strix::ernie::draft_data::dims::hidden);
    struct Seen {
        std::uint32_t lane, anchor, position;
        std::size_t floats;
        float row, noise;
        bool operator==(const Seen&) const = default;
    };
    const auto fake = [hidden](std::vector<Seen>& seen, std::uint32_t lane, std::span<const float> embedding,
                               std::uint32_t anchor, std::uint32_t position, std::span<std::uint32_t> ids) {
        const float noise = embedding.size() > hidden ? embedding[hidden] : -1.0F;
        seen.push_back({lane, anchor, position, embedding.size(), embedding[0], noise});
        for (std::size_t d = 0; d < ids.size(); ++d)
            ids[d] = static_cast<std::uint32_t>((anchor * 13U + position * 7U + lane + d + (noise >= 0.0F ? 500U : 0U)) %
                                                period);
    };
    for (const auto width : {2U, 4U, 8U}) {
        const auto run = [&](bool together, std::vector<Seen>& seen, std::uint32_t& hook_calls) {
            std::vector<pr::FollowerDraft> drafts(width);
            for (std::uint32_t lane = 0; lane < width; ++lane) {
                drafts[lane].start = [](std::uint32_t prompt) { return prompt != 0U; };
                drafts[lane].keep = [](std::uint32_t, std::uint32_t) {};
                drafts[lane].propose = [&, lane](std::span<const float> e, std::uint32_t anchor, std::uint32_t position,
                                                 std::span<std::uint32_t> ids) { fake(seen, lane, e, anchor, position, ids); };
            }
            pr::FollowerDraftLanes hook;
            if (together)
                hook = [&](std::span<const pr::DraftLane> lanes) {
                    ++hook_calls;
                    for (const auto& lane : lanes) fake(seen, lane.lane, lane.embedding, lane.anchor, lane.position, lane.ids);
                };
            Pair pair({}, period, width, true, std::move(drafts), false, hook);
            pr::agree_cohort(pair.lead, 0U, width, pr::kContextLimit, true, true, 0U, together);
            std::vector<pr::LeadRequest> requests(width);
            std::vector<std::optional<Slot>> slots(width);
            std::vector<std::uint32_t> first(width);
            for (std::uint32_t lane = 0; lane < width; ++lane) {
                requests[lane].chat = lane;
                requests[lane].max_tokens = 40U;
                slots[lane].emplace(pair.lead_device, pair.lead, requests[lane], true, lane);
                const std::vector<std::uint32_t> prompt(2U + lane % 3U, 11U + lane);
                first[lane] = slots[lane]->prefill_slot_first(lane, prompt, true);
            }
            std::vector<std::vector<std::uint32_t>> out;
            for (std::uint32_t round = 0; round < 3U; ++round) {
                std::vector<pr::ProposeLane> wire;
                std::vector<float> embeddings;
                std::vector<std::uint32_t> depths;
                for (std::uint32_t lane = round % 2U; lane < width; ++lane) {  // round 1 leaves lane 0 out
                    depths.push_back(1U + (lane + round) % 7U);
                    if (together) wire.push_back(slots[lane]->stage_proposal(first[lane] + round, depths.back(), embeddings));
                    else slots[lane]->propose(first[lane] + round, depths.back(), out.emplace_back());
                }
                if (together) {
                    std::vector<std::uint32_t> ids(std::accumulate(depths.begin(), depths.end(), std::size_t{0}));
                    pr::lead_propose_round(pair.lead, wire, embeddings, ids);
                    std::size_t at = 0;
                    for (const auto depth : depths) {
                        out.emplace_back(ids.begin() + static_cast<std::ptrdiff_t>(at),
                                         ids.begin() + static_cast<std::ptrdiff_t>(at + depth));
                        at += depth;
                    }
                }
            }
            for (std::uint32_t lane = 0; lane < width; ++lane) slots[lane]->release_slot(lane);
            pair.finish(true);
            return out;
        };
        std::vector<Seen> seen_one, seen_many;
        std::uint32_t calls_one = 0, calls_many = 0;
        const auto one = run(false, seen_one, calls_one);
        const auto many = run(true, seen_many, calls_many);
        check(one == many, "propose_round returns the WindowOp::propose ids at width " + std::to_string(width));
        check(seen_one == seen_many, "the lane hook sees each lane's WindowOp::propose inputs");
        check(calls_one == 0U && calls_many == 3U, "one hook call per propose_round");
        check(static_cast<std::size_t>(std::ranges::count_if(seen_many, [&](const Seen& s) { return s.floats == 2U * hidden; })) ==
                  width,
              "the noise row travels once per lane");
    }
    // The hello carries draft_lanes: a pair with it on one rank only refuses before any request.
    check(pair_refuses<std::runtime_error>(
              [&](MemLink& link) { pr::agree_cohort(link, 0U, 4U, pr::kContextLimit, true, true, 0U, true); },
              [&](MemLink& link) { pr::agree_cohort(link, 1U, 4U, pr::kContextLimit, true, true, 0U, false); }),
          "both ranks refuse draft_lanes on one rank only");
    check(!pair_refuses<std::runtime_error>(
              [&](MemLink& link) { pr::agree_cohort(link, 0U, 4U, pr::kContextLimit, true, true, 0U, true); },
              [&](MemLink& link) { pr::agree_cohort(link, 1U, 4U, pr::kContextLimit, true, true, 0U, true); }),
          "draft_lanes on both ranks agrees");
    // A propose_round that does not match the lane's state (no noise row on its first proposal) is refused by rank 1.
    {
        std::vector<pr::FollowerDraft> drafts(2U);
        std::vector<Seen> seen;
        for (std::uint32_t lane = 0; lane < 2U; ++lane) {
            drafts[lane].start = [](std::uint32_t prompt) { return prompt != 0U; };
            drafts[lane].keep = [](std::uint32_t, std::uint32_t) {};
            drafts[lane].propose = [&, lane](std::span<const float> e, std::uint32_t anchor, std::uint32_t position,
                                             std::span<std::uint32_t> ids) { fake(seen, lane, e, anchor, position, ids); };
        }
        std::uint32_t calls = 0;
        Pair pair({}, period, 2U, true, std::move(drafts), false, [&](std::span<const pr::DraftLane>) { ++calls; });
        pr::agree_cohort(pair.lead, 0U, 2U, pr::kContextLimit, true, true, 0U, true);
        pr::LeadRequest request;
        request.max_tokens = 8U;
        Slot slot(pair.lead_device, pair.lead, request, true, 0U);
        const std::vector<std::uint32_t> prompt{11U, 12U};
        const auto anchor = slot.prefill_slot_first(0U, prompt, true);
        const std::array<pr::ProposeLane, 1> wire{{{0U, 2U, anchor, 0U}}};
        const std::vector<float> row(hidden, 1.0F);
        std::vector<std::uint32_t> ids(2U);
        bool refused = false;
        try {
            pr::lead_propose_round(pair.lead, wire, row, ids);
        } catch (const std::runtime_error&) {
            refused = true;
        }
        pair.thread.join();
        check(refused && pair.peer_error && calls == 0U, "rank 1 refuses a propose_round without the lane's noise row");
        pair.peer_error = nullptr;
    }
}

void grouped_verify_identity() {
    using Slot = pr::PairSlot<LeadDevice, MemLink>;
    constexpr std::uint32_t period = 113U;
    for (const auto width : {1U, 2U, 4U, 8U, 16U, 32U}) {
        std::vector<std::uint32_t> frontier(width), calls(width), committed(width);
        std::vector<pr::FollowerDraft> drafts(width);
        for (std::uint32_t lane = 0; lane < width; ++lane) {
            drafts[lane].start = [](std::uint32_t prompt) { return prompt != 0U; };
            drafts[lane].keep = [&, lane](std::uint32_t position, std::uint32_t count) {
                check(position == committed[lane], "grouped draft commits its own frontier");
                committed[lane] += count;
            };
            drafts[lane].propose = [&, lane](std::span<const float>, std::uint32_t anchor, std::uint32_t position,
                                             std::span<std::uint32_t> ids) {
                check(position == committed[lane], "grouped proposal sees its own committed rows");
                ++calls[lane];
                ids[0] = (anchor + 1U) % period;
                if (ids.size() > 1U) ids[1] = (anchor + 3U) % period; // a rejected suffix
            };
        }
        Pair pair({}, period, width, true, std::move(drafts));
        pr::agree_cohort(pair.lead, 0U, width, pr::kContextLimit, true, true);
        strix::pair::layers::CohortLayers payload(pr::layer_link(pair.lead), false);
        strix::session::SlotBook windows;
        windows.configure(width, pr::kContextLimit, pr::serve_verify_rows(width));
        std::vector<pr::LeadRequest> requests(width);
        std::vector<std::optional<Slot>> slots(width);
        const auto slot_for = [&](std::uint32_t lane) -> Slot& { return slots.at(lane).value(); };
        std::vector<std::vector<std::uint32_t>> emitted(width);
        for (std::uint32_t lane = 0; lane < width; ++lane) {
            auto& request = requests[lane];
            request.chat = lane;
            request.max_tokens = 40U;
            request.final_logits = lane % 3U == 0U;
            slots[lane].emplace(pair.lead_device, pair.lead, request, true, lane);
            const std::vector<std::uint32_t> prompt(2U + lane % 3U, 11U + lane);
            frontier[lane] = static_cast<std::uint32_t>(prompt.size());
            emitted[lane].push_back(slot_for(lane).prefill_slot_first(lane, prompt, true));
        }
        for (std::uint32_t round = 0; round < width; ++round) {
            std::vector<strix::session::SlotRows> groups;
            std::vector<std::uint32_t> ids;
            for (std::uint32_t lane = 0; lane < width; ++lane) {
                const auto anchor = emitted[lane].back();
                const bool offer = lane == round;
                ids.push_back(anchor);
                if (offer) {
                    std::vector<std::uint32_t> offer_ids;
                    slot_for(lane).propose(anchor, 2U, offer_ids);
                    ids.insert(ids.end(), offer_ids.begin(), offer_ids.end());
                }
                groups.push_back({lane, offer ? 3U : 1U});
            }
            std::vector<std::uint32_t> top(ids.size()), keep(width, 1U);
            pr::lead_group_verify(pair.lead_device, pair.lead, payload, windows, groups, ids, top, slot_for);
            std::size_t offset = 0;
            for (std::uint32_t lane = 0; lane < width; ++lane) {
                if (groups[lane].rows == 3U) {
                    check(top[offset] == ids[offset + 1U] && top[offset + 1U] != ids[offset + 2U],
                          "grouped verify accepts the first offer and rejects the second");
                    keep[lane] = 2U;
                }
                if (requests[lane].final_logits) {
                    std::vector<float> scores(kVocab);
                    slot_for(lane).read_slot_logits(0U, scores);
                    check(pr::first_argmax(scores) == top[offset + groups[lane].rows - 1U], "grouped score lane");
                }
                for (std::size_t r = 0; r < keep[lane]; ++r) emitted[lane].push_back(top[offset + r]);
                offset += groups[lane].rows;
            }
            pr::lead_group_commit(pair.lead_device, pair.lead, windows, keep, slot_for);
        }
        for (std::uint32_t lane = 0; lane < width; ++lane) slot_for(lane).release_slot(lane);
        pair.finish(true);
        for (std::uint32_t lane = 0; lane < width; ++lane) {
            check(calls[lane] == 1U && committed[lane] == frontier[lane] + emitted[lane].size() - 1U,
                  "every lane ran its model draft and advanced only by the committed prefix");
            for (std::size_t i = 0; i < emitted[lane].size(); ++i)
                check(emitted[lane][i] == (12U + lane + i) % period, "grouped speculative IDs equal the solo oracle");
        }
        check(pair.lead_device.grouped_calls == width && pair.follow_device.grouped_calls == width,
              "each grouped verify used one target pass per rank");
    }
}

// ---- prefix reuse of the layer pair (CohortOp::resume) ---------------------------------------------------------------
std::string peer_message(const std::exception_ptr& error) {
    if (!error) return {};
    try {
        std::rethrow_exception(error);
    } catch (const std::exception& e) {
        return e.what();
    }
}

// The certified prefix rule shared by one node and the pair: common prefix, the last prompt row left to the prefill,
// cut to the compressor group.
void retained_prefix_rule() {
    const auto k = pr::kPoolRows;
    std::vector<std::uint32_t> retained(3U * k + 5U);
    for (std::size_t i = 0; i < retained.size(); ++i) retained[i] = static_cast<std::uint32_t>(i * 7U + 1U);
    auto prompt = retained;
    prompt.push_back(9U);
    check(pr::retained_prefix_rows(retained, prompt) == 3U * k, "a longer prompt keeps the aligned retained rows");
    check(pr::retained_prefix_rows(retained, std::span(prompt).first(3U * k)) == 2U * k,
          "the last prompt row is always prefilled (an exact group boundary drops one group)");
    check(pr::retained_prefix_rows(retained, std::span(prompt).first(3U * k + 1U)) == 3U * k,
          "a prompt one row past a group keeps the whole group");
    prompt[k + 3U] ^= 1U;
    check(pr::retained_prefix_rows(retained, prompt) == k, "a divergent row cuts to the group below it");
    prompt[2U] ^= 1U;
    check(pr::retained_prefix_rows(retained, prompt) == 0U, "a divergence in the first group keeps nothing");
    check(pr::retained_prefix_rows({}, prompt) == 0U && pr::retained_prefix_rows(retained, {}) == 0U,
          "an empty record or prompt keeps nothing");
    // A drafting lane leaves the drafter's window (the last kDraftWindowRows prompt rows) to the suffix.
    const auto w = pr::kDraftWindowRows;
    check(pr::draft_preserving_rows(3U * k, 3U * k + w + 1U) == 3U * k, "a suffix longer than the draft window keeps all");
    check(pr::draft_preserving_rows(3U * k, 3U * k + 5U) == (3U * k + 5U - w) / k * k,
          "a short suffix gives back the groups the draft window needs");
    check(pr::draft_preserving_rows(3U * k, w) == 0U, "a prompt within the draft window keeps nothing");
    for (std::uint64_t rows = 1U; rows < 6U * k; rows += 7U) {
        const auto kept = pr::draft_preserving_rows(4U * k, rows);
        check(kept % k == 0U && kept <= 4U * k && (kept == 0U || rows - kept >= w), "draft-preserving rows stay aligned");
    }
}

// Lane 1 serves a prompt and a reply, then the next turn (the prompt, the reply and new rows) resumes on both ranks at the
// aligned retained prefix: only the suffix crosses the link and runs the pipeline, the follower rewinds instead of
// resetting, its lane history equals the cold history of the new prompt, and the ids are the cold ids.
void pair_prefix_resume() {
    constexpr std::uint32_t lanes = 2U, period = 31U, lane = 1U;
    using Slot = pr::PairSlot<LeadDevice, MemLink>;
    Pair p({}, period, lanes, false, {}, false, {}, true);
    pr::agree_cohort(p.lead, 0U, lanes, pr::kContextLimit, false, false, 0U, false, true);
    std::vector<std::uint32_t> first_prompt(2U * pr::kPoolRows + 44U);
    for (std::size_t i = 0; i < first_prompt.size(); ++i) first_prompt[i] = static_cast<std::uint32_t>((i * 5U + 2U) % period);
    pr::LeadRequest request;
    request.max_tokens = 64U;
    std::vector<std::uint32_t> committed = first_prompt;
    {
        Slot slot(p.lead_device, p.lead, request, false, lane);
        std::uint32_t id = slot.prefill_slot_first(lane, first_prompt, true);
        check(id == (first_prompt.back() + 1U) % period, "cold prompt: the follower's first id");
        for (int step = 0; step < 6; ++step) {
            std::array<std::uint32_t, 1> in{id}, top{};
            slot.decode_slots({}, in, top);
            committed.push_back(id);
            id = top[0];
        }
        check(slot.committed_rows() == committed.size(), "the lead's lane frontier counts the prompt and decode rows");
        slot.release_slot(lane);
    }
    const auto resets = p.follow_device.resets, lead_resets = p.lead_device.resets;
    // The next turn: the whole conversation so far, then new rows.
    auto next = committed;
    for (std::uint32_t i = 0; i < 40U; ++i) next.push_back((i * 3U + 1U) % period);
    const auto base = static_cast<std::uint32_t>(pr::retained_prefix_rows(committed, next));
    check(base == 2U * pr::kPoolRows, "the next turn keeps the aligned rows of the prompt and reply");
    const auto starts = p.lead_device.window_starts.size();
    std::uint32_t id = 0U;
    {
        Slot slot(p.lead_device, p.lead, request, false, lane);
        id = slot.resume_slot_first(std::span(next).subspan(base), base);
        check(id == (next.back() + 1U) % period, "resumed prompt: the cold first id");
        check(slot.committed_rows() == next.size(), "the resumed lane's frontier is the whole prompt");
        std::array<std::uint32_t, 1> in{id}, top{};
        slot.decode_slots({}, in, top);
        check(top[0] == (id + 1U) % period, "a decode after the resume continues the cold ids");
        slot.release_slot(lane);
    }
    p.finish(true);
    check(p.follow_device.resets == resets && p.lead_device.resets == lead_resets, "a resume resets neither rank");
    check(!p.lead_device.rewinds.empty() && p.lead_device.rewinds.back() == base &&
          std::ranges::find(p.follow_device.rewinds, base) != p.follow_device.rewinds.end(),
          "both ranks rewind the lane to the retained rows");
    check(p.lead_device.window_starts.size() == starts + 1U && p.lead_device.window_starts.back() == base,
          "only the suffix runs the prompt pipeline, from the retained position");
    check(p.follow_device.state.size() >= next.size() &&
          std::equal(next.begin(), next.end(), p.follow_device.state.begin()),
          "the follower's lane history is the new prompt (retained rows + suffix)");
}

// The follower refuses a resume it cannot certify (more rows than the lane kept, or a launch that did not negotiate it).
void pair_prefix_resume_refused(bool negotiated) {
    constexpr std::uint32_t lanes = 2U;
    using Slot = pr::PairSlot<LeadDevice, MemLink>;
    Pair p({}, 31U, lanes, false, {}, false, {}, negotiated);
    pr::agree_cohort(p.lead, 0U, lanes, pr::kContextLimit, false, false, 0U, false, negotiated);
    pr::LeadRequest request;
    request.max_tokens = 4U;
    const std::vector<std::uint32_t> prompt(pr::kPoolRows + 9U, 3U);
    bool lead_failed = false;
    try {
        Slot slot(p.lead_device, p.lead, request, false, 0U);
        (void)slot.resume_slot_first(std::span(prompt).subspan(pr::kPoolRows), pr::kPoolRows);
    } catch (const std::exception&) {
        lead_failed = true;
    }
    if (p.thread.joinable()) p.thread.join();
    const auto message = peer_message(p.peer_error);
    p.peer_error = {};
    check(lead_failed, "the lead's resume fails when the follower refuses it");
    check(negotiated ? message.find("retained") != std::string::npos : message.find("not negotiated") != std::string::npos,
          "the follower names the refused resume: " + message);
}

// A launch where only one rank keeps prefixes is refused at the hello.
void pair_prefix_resume_hello() {
    auto a = std::make_shared<Channel>(), b = std::make_shared<Channel>();
    MemLink lead(a, b), follower(b, a);
    std::exception_ptr peer;
    std::thread t([&] {
        try {
            pr::agree_cohort(follower, 1U, 2U, pr::kContextLimit, false, false, 0U, false, false);
        } catch (...) {
            peer = std::current_exception();
        }
    });
    bool refused = false;
    try {
        pr::agree_cohort(lead, 0U, 2U, pr::kContextLimit, false, false, 0U, false, true);
    } catch (const std::runtime_error& e) {
        refused = std::string(e.what()).find("--prefix-cache") != std::string::npos;
    }
    t.join();
    check(refused && peer, "a prefix-cache mismatch between the ranks is refused by both");
}

// The model drafter of a resumed lane: the resume hook (not start) decides, and only the suffix rows are kept.
void pair_prefix_resume_drafter(bool hook) {
    constexpr std::uint32_t lanes = 2U, period = 31U;
    using Slot = pr::PairSlot<LeadDevice, MemLink>;
    std::vector<std::pair<std::uint32_t, std::uint32_t>> starts, resumes, keeps;
    pr::FollowerDraft draft;
    draft.start = [&](std::uint32_t rows) { starts.emplace_back(rows, 0U); return rows != 0U; };
    draft.keep = [&](std::uint32_t at, std::uint32_t rows) { keeps.emplace_back(at, rows); };
    if (hook) draft.resume = [&](std::uint32_t rows, std::uint32_t base) { resumes.emplace_back(rows, base); return true; };
    Pair p(std::move(draft), period, lanes, false, {}, false, {}, true);
    pr::agree_cohort(p.lead, 0U, lanes, pr::kContextLimit, false, false, 0U, false, true);
    pr::LeadRequest request;
    request.max_tokens = 4U;
    std::vector<std::uint32_t> prompt(pr::kPoolRows + 20U);
    for (std::size_t i = 0; i < prompt.size(); ++i) prompt[i] = static_cast<std::uint32_t>(i % period);
    {
        Slot slot(p.lead_device, p.lead, request, true, 0U);
        (void)slot.prefill_slot_first(0U, prompt, true);
        check(slot.model_ready(), "the cold request starts the model drafter");
        slot.set_live(false);
        slot.release_slot(0U);
    }
    prompt.push_back(5U);
    bool ready = false;
    {
        Slot slot(p.lead_device, p.lead, request, true, 0U);
        (void)slot.resume_slot_first(std::span(prompt).subspan(pr::kPoolRows), pr::kPoolRows);
        ready = slot.model_ready();
        slot.set_live(false);
        slot.release_slot(0U);
    }
    p.finish(true);
    const auto rows = static_cast<std::uint32_t>(prompt.size());
    if (hook) {
        check(ready && resumes == std::vector<std::pair<std::uint32_t, std::uint32_t>>{{rows, pr::kPoolRows}} &&
                  !keeps.empty() && keeps.back() == std::pair<std::uint32_t, std::uint32_t>{pr::kPoolRows, rows - pr::kPoolRows},
              "a resumed lane starts its drafter through the resume hook and keeps the suffix rows");
    } else {
        check(!ready && resumes.empty(), "a drafter without a resume hook stays off for a resumed lane");
    }
}

void greedy_and_reset() {
    Pair p;
    const std::vector<std::uint32_t> prompt{11, 22, 33, 44, 55};
    std::vector<std::uint32_t> ids;
    pr::LeadRequest request;
    request.prompt = prompt;
    request.max_tokens = 6;
    request.publish = [&](std::span<const std::uint32_t> t) { ids.insert(ids.end(), t.begin(), t.end()); return true; };
    const auto first = pr::lead_generate(p.lead_device, p.lead, request);
    check(first.generated == 6 && first.finish == "length", "greedy length finish");
    check(ids == expected(prompt, 6), "greedy ids equal the model's closed form");
    // A second request restarts at position 0 on both ranks (the first step's header position is 0).
    ids.clear();
    request.chat = 1;
    const std::vector<std::uint32_t> other{7, 8};
    request.prompt = other;
    request.max_tokens = 4;
    const auto second = pr::lead_generate(p.lead_device, p.lead, request);
    check(second.generated == 4 && ids == expected(other, 4), "second request ids");
    p.finish();
    check(p.served == 10, "follower served 6 + 4 steps");
    const std::vector<unsigned> want{0, 5, 6, 7, 8, 9, 0, 2, 3, 4};
    check(p.follow_device.positions == want, "positions reset to 0 per request, then prompt rows, then one per row");
    check(p.lead_device.resets == 2 && p.follow_device.resets >= 2, "both ranks reset per request");
}

void pair_sparse_phase() {
    using strix::exec::Phase;
    for (const bool verify : {false, true}) {
        Pair p;
        const std::vector<std::uint32_t> prompt(pr::kDenseIndexRows, 2U);
        pr::LeadRequest request;
        request.prompt = prompt;
        request.max_tokens = 4U;
        if (verify) {
            pr::PairSlot slot(p.lead_device, p.lead, request, false);
            const auto first = slot.prefill_slot_first(0U, prompt, true);
            const std::array window{first, first + 1U};
            std::array<unsigned, 2> picks{};
            slot.stage_slot_window(0U, window, picks);
            slot.commit_slot_window(0U, window, 0U);
            slot.release_slot(0U);
        } else {
            request.max_tokens = 2U;
            const auto result = pr::lead_generate(p.lead_device, p.lead, request);
            check(result.generated == 2U, "the second generated ID consumes the first sparse row");
        }
        p.finish();
        for (const auto& step : {p.lead_device.step, p.follow_device.step})
            check(step.position == 2176U && step.phase == (verify ? Phase::verify : Phase::decode) &&
                      step.rows == (verify ? 2U : 1U) && !step.first(),
                  "both layer-pair ranks distinguish sparse serial decode and verification from prompt");
    }
}

// A prompt longer than one window: the shared pipeline runs it as windows of the requested width, the head only on the
// last window, then one decode row per id. Another width gives other windows and the same ids.
void windowed_prompt() {
    constexpr unsigned kTail = 44U;  // rows of the last window
    std::vector<std::uint32_t> prompt(std::size_t{3U} * pr::kAttentionPiece + kTail);
    for (std::size_t i = 0; i < prompt.size(); ++i) prompt[i] = static_cast<std::uint32_t>((i * 37U + 11U) % kVocab);
    for (const unsigned window : {128U, 256U, pr::kMaxRows}) {
        Pair p;
        std::vector<std::uint32_t> ids;
        pr::LeadRequest request;
        request.prompt = prompt;
        request.max_tokens = 4;
        request.window = window;
        request.publish = [&](std::span<const std::uint32_t> t) { ids.insert(ids.end(), t.begin(), t.end()); return true; };
        const auto r = pr::lead_generate(p.lead_device, p.lead, request);
        check(r.finish == "length" && r.generated == 4 && ids == expected(prompt, 4), "windowed prompt ids equal the closed form");
        p.finish();
        std::vector<unsigned> starts;
        for (unsigned at = 0; at < prompt.size(); at += window) starts.push_back(at);
        check(p.lead_device.window_starts == starts, "rank 0 runs the windows in prompt order");
        auto want = starts;
        for (unsigned i = 0; i < 3U; ++i) want.push_back(static_cast<unsigned>(prompt.size()) + i);
        check(p.follow_device.positions == want, "windows of the width, then one row per id");
        check(p.follow_device.heads == 4U, "the head runs on the last prompt window and the decode rows");
        check(p.follow_device.prompt_seen == prompt, "rank 1 saw the prompt ids window by window");
    }
}

void windows_and_identity() {
    Pair p;
    pr::LeadRequest request;
    const std::vector<std::uint32_t> prompt{1, 2, 3};
    request.prompt = prompt;
    request.max_tokens = 2;
    for (const unsigned bad : {0U, 100U, pr::kMaxRows + pr::kAttentionPiece}) {
        request.window = bad;
        bool refused = false;
        try { (void)pr::lead_generate(p.lead_device, p.lead, request); } catch (const std::invalid_argument&) { refused = true; }
        check(refused, "window " + std::to_string(bad) + " refused before any traffic");
    }
    p.finish();
    check(p.follow_device.positions.empty(), "a refused window reached no step on the follower");
    const std::vector<std::uint32_t> other{1, 2, 4};
    check(pr::prompt_identity(prompt, 2048U) != pr::prompt_identity(other, 2048U), "identity differs per prompt");
    check(pr::prompt_identity(prompt, 2048U) != pr::prompt_identity(prompt, 1024U), "identity differs per window width");
    check(pr::prompt_identity(prompt, 2048U) == pr::prompt_identity(prompt, 2048U), "identity is stable");
    // Bit-exact with the private formula the session carried before the shared pipeline_identity (same seam words).
    for (const std::uint32_t width : {128U, 2048U}) {
        namespace layers = ::strix::pair::layers;
        const std::uint32_t cuts[] = {0U, pr::kCut, pr::kLayers};
        const auto before = layers::fnv(
            layers::fnv(layers::fnv(14695981039346656037ULL, "ernie55|43|" + std::to_string(width)),
                        std::span<const std::uint32_t>(cuts)),
            std::span<const std::uint32_t>(prompt));
        check(pr::prompt_identity(prompt, width) == before, "identity equals the pre-trunk formula");
    }
    const auto p0 = pr::placement(0U), p1 = pr::placement(1U);
    check(p0.cuts == std::vector<std::uint32_t>{0U, 22U, 43U} && p1.cuts == p0.cuts && p0.embeds() && p1.head(),
          "pair placement is the spec cut 22 of 43 layers");
    std::size_t at = 0;
    const std::vector<std::string> costs{"--window-costs", "1024:300.5,2048:520"};
    pr::Settings s;
    check(pr::take_pair_option(costs, at, s) && s.window_costs.size() == 2U && s.window_costs[1].rows == 2048U &&
              s.window_costs[0].half_ms == 300.5,
          "--window-costs parses through the shared parser");
    for (const std::string bad : {"100:1", "1024:0", "1024", "-128:2", "16384:1"}) {
        std::size_t i = 0;
        pr::Settings t;
        bool refused = false;
        const std::vector<std::string> args{"--window-costs", bad};
        try { (void)pr::take_pair_option(args, i, t); } catch (const std::invalid_argument&) { refused = true; }
        check(refused, "--window-costs " + bad + " refused");
    }
}

void stop_context_cancel() {
    Pair p;
    const std::vector<std::uint32_t> prompt{1, 2, 3};
    const auto three = expected(prompt, 3);
    std::vector<std::uint32_t> ids;
    pr::LeadRequest request;
    request.prompt = prompt;
    request.max_tokens = 20;
    const std::vector<std::uint32_t> stops{three[2]};
    request.stops = stops;
    request.publish = [&](std::span<const std::uint32_t> t) { ids.insert(ids.end(), t.begin(), t.end()); return true; };
    auto r = pr::generate(p.lead_device, p.lead, request);
    check(r.finish == "stop" && r.generated == 3 && ids == three, "stop token published and ends the request");
    // cancelled after two ids
    ids.clear();
    request.stops = {};
    request.publish = [&](std::span<const std::uint32_t> t) { ids.insert(ids.end(), t.begin(), t.end()); return ids.size() < 2; };
    r = pr::generate(p.lead_device, p.lead, request);
    check(r.finish == "cancelled" && r.generated == 2, "cancel ends after the refusing publish");
    // Cancel from the prompt's first pick before there is any decode seam row.
    ids.clear();
    request.publish = [&](std::span<const std::uint32_t> t) { ids.assign(t.begin(), t.end()); return false; };
    r = pr::generate(p.lead_device, p.lead, request);
    check(r.finish == "cancelled" && r.generated == 1 && ids.front() == three.front(),
          "cancel from the prefill pick");
    // the reply is cut at the context limit (the request's --ctx)
    request.context = 127U;
    std::vector<std::uint32_t> big(100, 5);
    request.prompt = big;
    request.max_tokens = 60;
    request.publish = [&](std::span<const std::uint32_t>) { return true; };
    r = pr::generate(p.lead_device, p.lead, request);
    check(r.finish == "context" && r.generated == 127U - 100U, "reply cut at the context limit");
    // a prompt at the limit, an empty prompt and a zero reply are refused with no traffic
    const auto steps_before = p.follow_device.positions.size();
    big.assign(127U, 5);
    request.prompt = big;
    r = pr::generate(p.lead_device, p.lead, request);
    check(r.finish == "context" && r.generated == 0, "prompt at the limit refused");
    request.prompt = {};
    r = pr::generate(p.lead_device, p.lead, request);
    check(r.finish == "context" && r.generated == 0, "empty prompt refused");
    request.prompt = prompt;
    request.max_tokens = 0;
    r = pr::generate(p.lead_device, p.lead, request);
    check(r.generated == 0, "zero reply refused");
    p.finish();
    check(p.follow_device.positions.size() == steps_before, "refused requests reached no step on the follower");
}

void sampled() {
    Pair p;
    const std::vector<std::uint32_t> prompt{9, 9, 9};
    std::vector<std::uint32_t> ids;
    std::vector<std::uint64_t> positions;
    std::size_t width = 0;
    pr::LeadRequest request;
    request.prompt = prompt;
    request.max_tokens = 3;
    request.sample = [&](std::span<const float> logits, std::uint64_t position) {
        width = logits.size();
        positions.push_back(position);
        return pr::first_argmax(logits) + 1U;  // the runner-up id: the lead decided, not the follower
    };
    request.publish = [&](std::span<const std::uint32_t> t) { ids.insert(ids.end(), t.begin(), t.end()); return true; };
    const auto r = pr::generate(p.lead_device, p.lead, request, "auto");
    p.finish();
    check(r.generated == 3 && width == kVocab, "the whole vocabulary row reached the lead");
    const auto first = model_next(9U, 2U) + 1U;
    const auto second = model_next(first, 3U) + 1U;
    const auto third = model_next(second, 4U) + 1U;
    check(ids == std::vector<std::uint32_t>{first, second, third}, "each sampled token was fed to the next decode row");
    check(positions == std::vector<std::uint64_t>({3, 4, 5}), "sampler positions are the decided token's absolute position");
}

void verify_rollback() {
    std::vector<unsigned> committed;
    pr::FollowerDraft draft;
    draft.start = [](std::uint32_t prompt) { return prompt != 0U; };
    draft.keep = [&](std::uint32_t position, std::uint32_t keep) { committed.push_back(position + keep); };
    draft.propose = [](std::span<const float> embedding, std::uint32_t anchor, std::uint32_t position,
                       std::span<std::uint32_t> ids) {
        check(embedding.front() == static_cast<float>(anchor), "the anchor embedding crosses the pair link");
        ids.front() = model_next(anchor, position) + 1U;  // deliberately wrong
    };
    Pair p(std::move(draft));
    const std::vector<std::uint32_t> prompt{11, 22, 33};
    pr::LeadRequest request;
    request.prompt = prompt;
    request.max_tokens = 3U;
    pr::PairSlot slot(p.lead_device, p.lead, request, true);
    const auto anchor = slot.prefill_slot_first(0U, prompt, true);
    check(slot.model_ready(), "follower negotiated a model arm");
    std::vector<std::uint32_t> draft_ids;
    slot.propose(anchor, 1U, draft_ids);
    const std::uint32_t candidates[]{anchor, draft_ids.front()};
    std::uint32_t picks[2]{};
    slot.stage_slot_window(0U, candidates, picks);
    check(picks[0] != candidates[1], "the verifier rejects the wrong draft");
    slot.commit_slot_window(0U, candidates, 1U);
    slot.decode_slots({}, std::span(picks).first(1U), std::span(picks).last(1U));
    slot.release_slot(0U);
    p.finish();
    check(picks[1] == expected(prompt, 3U).back(), "the first decode after rewind matches plain ids");
    check(p.lead_device.rewinds == std::vector<unsigned>{4U} && p.follow_device.rewinds == p.lead_device.rewinds,
          "both ranks discard the same tail");
    check(committed == std::vector<unsigned>({3U, 4U, 5U}), "only committed target rows reach the model arm");
    check(p.follow_device.id_steps == 2U, "greedy verify windows take the ids in one follow_ids call each");
}

// Sampled lanes of the served cohort: the verify protocol carries the last row's scores; the live command retires the
// follower's model arm once.
void verify_scores_and_live() {
    std::vector<unsigned> committed;
    std::vector<bool> lives;
    pr::FollowerDraft draft;
    draft.start = [](std::uint32_t prompt) { return prompt != 0U; };
    draft.keep = [&](std::uint32_t position, std::uint32_t keep) { committed.push_back(position + keep); };
    draft.propose = [](std::span<const float>, std::uint32_t anchor, std::uint32_t position, std::span<std::uint32_t> ids) {
        ids.front() = model_next(anchor, position);
    };
    draft.live = [&](bool live) { lives.push_back(live); };
    Pair p(std::move(draft));
    const std::vector<std::uint32_t> prompt{11, 22, 33};
    pr::LeadRequest request;
    request.prompt = prompt;
    request.max_tokens = 4U;
    request.final_logits = true;
    pr::PairSlot slot(p.lead_device, p.lead, request, true);
    const auto first = slot.prefill_slot_first(0U, prompt, true);
    check(slot.final_logits_supported() && slot.logit_width() > first, "the prompt's last-row scores reached the lead");
    std::vector<float> scores(slot.logit_width());
    slot.read_slot_logits(0U, scores);
    check_biased_pick(scores, first, (first + 1U) % kVocab);
    std::vector<std::uint32_t> draft_ids;
    slot.propose(first, 1U, draft_ids);
    const std::uint32_t window[]{first, draft_ids.front()};
    std::uint32_t picks[2]{};
    slot.stage_slot_window(0U, window, picks);
    slot.read_slot_logits(0U, scores);
    check(pr::first_argmax(scores) == picks[1], "the window's last-row scores reach the lead");
    slot.commit_slot_window(0U, window, 2U);
    slot.set_live(false);
    slot.set_live(false);  // once
    check(!slot.model_ready(), "a retired arm is not offered again");
    slot.decode_slots({}, std::span(picks).last(1U), std::span(picks).first(1U));
    slot.read_slot_logits(0U, scores);
    check(pr::first_argmax(scores) == picks[0], "a decode row's scores reach the lead");
    slot.release_slot(0U);
    check(rejects([&] { slot.read_slot_logits(0U, scores); }) &&
              rejects([&] { slot.read_slot_window_logits(0U, 0U, scores); }), "released layer pair forgets its scores");
    p.finish();
    check(lives == std::vector<bool>{false}, "the follower retired its model arm once");
    check(committed == std::vector<unsigned>({3U, 5U}), "a retired arm sees no further commits");
    check(p.follow_device.id_steps == 0U && p.follow_device.final_windows == 1U, "final-only verify returns one row");
}

void replay_final_window() {
    Pair p({}, 7U);
    pr::LeadRequest request;
    request.max_tokens = 8U;
    request.final_logits = true;
    pr::PairSlot slot(p.lead_device, p.lead, request, false);
    const std::uint32_t prompt[]{1U, 2U};
    const std::uint32_t window[]{slot.prefill_slot_first(0U, prompt, true), 4U, 5U};
    std::array<std::uint32_t, 3> compact{}, complete{};
    std::vector<float> last(kVocab), replay(kVocab);
    slot.stage_slot_window(0U, window, compact);
    slot.read_slot_logits(0U, last);
    check(rejects([&] { slot.read_slot_window_logits(0U, 1U, replay); }), "final-only reply has exactly one row");
    slot.commit_slot_window(0U, window, 0U);
    check(rejects([&] { slot.read_slot_logits(0U, replay); }), "discarded final row cannot be read");
    slot.stage_slot_window(0U, window, complete, true);
    for (std::uint32_t r = 0; r < complete.size(); ++r) {
        slot.read_slot_window_logits(0U, r, replay);
        check(pr::first_argmax(replay) == compact[r], "all raw verify ids agree with complete replay");
    }
    check(complete == compact && std::memcmp(last.data(), replay.data(), last.size() * sizeof(float)) == 0,
          "compact final row and complete verify window are byte-identical after rollback");
    slot.commit_slot_window(0U, window, 3U);
    slot.release_slot(0U);
    p.finish();
    check(p.follow_device.final_windows == 1U, "all-row command bypasses final-only readback");
}

void recycled_pair_scores() {
    Pair p({}, 8U);
    std::vector<float> logits(kVocab);
    for (const auto mode : {2U, 1U, 0U, 1U, 2U}) {
        pr::LeadRequest request;
        request.max_tokens = 3U;
        request.final_logits = mode != 0U;
        pr::PairSlot slot(p.lead_device, p.lead, request, false);
        strix::serve::LogitTransformSelection select({0, 0, 1, {{6U, 1.5}}}, {4U});
        const auto choose = [&](unsigned pick) {
            if (!mode) {
                check(rejects([&] { slot.read_slot_logits(0U, logits); }), "plain layer request has no logits");
                return pick;
            }
            slot.read_slot_logits(0U, logits);
            check(pr::first_argmax(logits) == pick, "the current layer row supplies the raw winner");
            if (mode == 2U) return pick;
            const auto biased = select.select(logits);
            select.seal()->publish();
            return biased;
        };
        std::vector<unsigned> ids{choose(slot.prefill_slot_first(0U, std::array{mode == 1U ? 4U : 0U}, true))};
        while (ids.size() < request.max_tokens) {
            unsigned next = 0;
            slot.decode_slots({}, std::span(ids).last(1U), std::span(&next, 1U));
            ids.push_back(choose(next));
        }
        check(mode == 1U ? ids == std::vector{6U, 7U, 0U} && select.selected() == 3U :
                           ids == std::vector{1U, 2U, 3U}, "recycled layer decisions match the full-row oracle");
        slot.release_slot(0U);
        check(rejects([&] { slot.read_slot_logits(0U, logits); }), "release hides the previous layer row");
    }
    p.finish();
    check(p.served == 15U && p.follow_device.last_state == std::vector{0U, 1U, 2U},
          "layer follower retains only the current request's committed inputs");
}

void greedy_verify_wire_identity() {
    // The served resident slot opens the same verify wire with or without final scores.
    const std::vector<std::uint32_t> prompt{0, 1, 2, 3};
    const auto run = [&](bool scores) {
        Pair p({}, 5U);
        pr::LeadRequest request;
        request.max_tokens = 12U;
        request.final_logits = scores;
        pr::PairSlot slot(p.lead_device, p.lead, request, false);
        std::vector ids{slot.prefill_slot_first(0U, prompt, true)};
        if (!scores) {
            std::vector<float> out(kVocab);
            check(rejects([&] { slot.read_slot_logits(0U, out); }), "ID-only layer pair refuses a score read");
        }
        while (ids.size() < request.max_tokens) {
            std::uint32_t next = 0;
            slot.decode_slots({}, std::span(ids).last(1), std::span(&next, 1));
            ids.push_back(next);
        }
        check(scores ? slot.logit_width() == kVocab : slot.logit_width() == 0U, "only the score arm receives logits");
        slot.release_slot(0U);
        p.finish();
        check(p.follow_device.id_steps == (scores ? 0U : request.max_tokens - 1U), "wire selects score or id head");
        check(p.follow_device.prompt_scores == (scores ? 1U : 0U) &&
              p.follow_device.prompt_ids == (scores ? 0U : 1U), "prompt reads exactly one id or one score row");
        return std::tuple{ids, p.follow_device.last_state, p.follow_device.last_hashes};
    };
    check(run(false) == run(true), "ID-only and full-score verify preserve every id, state row and logit hash");
}

void missing_model_arm() {
    Pair p;
    const std::vector<std::uint32_t> prompt{11, 22, 33};
    std::vector<std::uint32_t> ids;
    pr::LeadRequest request;
    request.prompt = prompt;
    request.max_tokens = 20U;
    request.context = 9U;
    request.publish = [&](std::span<const std::uint32_t> tokens) {
        ids.insert(ids.end(), tokens.begin(), tokens.end());
        return true;
    };
    const auto result = pr::generate(p.lead_device, p.lead, request);
    p.finish();
    check(result.finish == "context" && result.generated == 6U && ids == expected(prompt, 6U),
          "missing model weights keep the lookup lane and the context limit");
    check(result.speculation.find("\"lookup_only\":true") != std::string::npos, "lookup fallback in the lane receipt");
}

void default_arms_identity(float temperature = 0.0F) {
    constexpr std::uint32_t period = 8U;
    std::uint32_t proposals = 0;
    pr::FollowerDraft hooks;
    hooks.start = [](std::uint32_t prompt) { return prompt && prompt <= 120U; };
    hooks.keep = [](std::uint32_t, std::uint32_t) {};
    hooks.propose = [&](std::span<const float>, std::uint32_t anchor, std::uint32_t,
                        std::span<std::uint32_t> ids) {
        ++proposals;
        for (auto& id : ids) {
            anchor = (anchor + 1U) % period;
            id = anchor;
        }
        if (ids.size() > 1U) ids[1] = (ids[1] + 1U) % period;  // reject after an accepted prefix
    };
    Pair serial({}, period), automatic(std::move(hooks), period);
    std::vector<std::uint32_t> prompt(32U);
    for (std::uint32_t i = 0; i < prompt.size(); ++i) prompt[i] = i % period;
    auto run = [&](Pair& p, std::vector<std::uint32_t>& ids, bool off) {
        pr::LeadRequest req;
        req.prompt = prompt;
        req.max_tokens = 106U;
        if (temperature > 0.0F)
            req.sampling = {.temperature = temperature, .top_k = 2, .top_p = 0.98F, .min_p = 0.1F, .seed = 37};
        req.publish = [&](std::span<const std::uint32_t> tokens) {
            ids.insert(ids.end(), tokens.begin(), tokens.end());
            return true;
        };
        return off ? pr::generate(p.lead_device, p.lead, req, "off") : pr::generate(p.lead_device, p.lead, req);
    };
    std::vector<std::uint32_t> want, actual;
    const auto reference = run(serial, want, true);
    const auto selected = run(automatic, actual, false);
    serial.finish();
    automatic.finish();
    check(want == actual && selected.generated == reference.generated, "default arms preserve every serial id");
    check(serial.follow_device.last_state == automatic.follow_device.last_state,
          "default arms preserve committed input state after rejection and the compressor boundary");
    check(serial.follow_device.last_hashes == automatic.follow_device.last_hashes,
          "default arms preserve the bits of the committed logits");
    check(selected.speculation.find("\"arms\":2") != std::string::npos && proposals != 0U,
          "the selector exercises the model arm");
    check(automatic.lead_device.widest_step > 1U && serial.lead_device.widest_step <= 1U,
          "a verify window runs as ONE forward of k rows on the lead rank (ids and bits equal the serial steps)");
    if (temperature == 0.0F) check(selected.speculation.find(" | lookup passes ") != std::string::npos &&
              selected.speculation.find(" | lookup passes 0 ") == std::string::npos,
          "the shared selector runs the lookup arm");
    check(pr::verify_room(126U) == 2U && pr::verify_room(127U) == 1U && pr::verify_room(128U) == pr::kVerifyRows,
          "verification respects each compressor group");
}

// The adaptive selector uses measured wall-clock costs. Test the actual model frontier
// independently of which arm wins a short synthetic decode on a loaded CI runner.
void draft_frontier() {
    struct Slot {
        unsigned calls = 0;
        bool model_ready() const { return true; }
        void propose(std::uint32_t anchor, std::uint32_t depth, std::vector<std::uint32_t>& out) {
            ++calls;
            out.assign(depth, anchor);
        }
    } slot;
    namespace er = strix::ernie;
    constexpr std::uint64_t last = er::draft_data::drafter::policy::context_positions - er::dspark_declaration.block;
    pr::PairDraft<Slot> automatic(slot, "auto");
    const auto arms = automatic.chain_arms(0U, 7U, last);
    const auto it = std::find_if(arms.begin(), arms.end(), [](const auto& arm) {
        return arm.name == er::dspark_declaration.id;
    });
    check(it != arms.end() && it->chain && it->available, "auto declares the bounded DSpark arm");
    if (it == arms.end() || !it->chain || !it->available) return;
    check(it->available(last - 1U, 2U) && it->available(last, 2U) &&
          !it->available(last + 1U, 2U) && !it->available(last, 1U),
          "DSpark availability honors the actual context frontier and verify width");
    std::vector<std::uint32_t> out;
    it->chain->draft({}, 1U, out);
    check(slot.calls == 1U && out == std::vector<std::uint32_t>{7U}, "last legal position still drafts");
    const std::uint32_t emitted[]{8U};
    it->chain->accept(emitted);
    it->chain->draft({}, 1U, out);
    check(slot.calls == 1U && out.empty(), "crossing the frontier declines without sending a proposal or retaining stale ids");

    pr::PairDraft<Slot> explicit_model(slot, er::dspark_declaration.id);
    auto* chain = explicit_model.chain_drafter(0U, 9U, last + 1U);
    check(chain != nullptr, "explicit DSpark has a chain binding");
    if (chain) {
        out.push_back(99U);
        chain->draft({}, 1U, out);
        check(slot.calls == 1U && out.empty(), "explicit DSpark also declines past its frontier");
    }
}

struct CohortDevice {
    using Group = strix::session::SlotBook::Group;
    std::vector<std::vector<std::uint32_t>> history;
    std::uint32_t active = 0U, max_group = 0U, widest_verify = 0U;
    explicit CohortDevice(std::uint32_t slots) : history(slots) {}
    void select_slot(std::uint32_t lane) { active = lane; }
    void reset() { history.at(active).clear(); }
    void rewind(std::uint32_t rows) { history.at(active).resize(rows); }
    void read_embedding(std::uint32_t id, std::span<float> row) { row.front() = static_cast<float>(id); }
    std::size_t image_bytes(std::uint32_t rows) const { return std::size_t{rows} * sizeof(std::uint32_t); }
    std::vector<std::byte> capture_image(std::uint32_t lane, std::uint32_t rows) {
        const auto bytes = std::as_bytes(std::span(history.at(lane)).first(rows));
        return {bytes.begin(), bytes.end()};
    }
    void restore_image(std::uint32_t lane, std::uint32_t, std::uint32_t rows, std::span<const std::byte> bytes) {
        auto& target = history.at(lane);
        target.resize(rows);
        std::memcpy(target.data(), bytes.data(), rows * sizeof(target.front()));
    }
    void local_groups(std::span<const Group> plan, std::span<const pr::ServeGroup> groups,
                      std::span<const std::uint32_t> ids, bool prompt, bool final, pr::ServeReply& reply) {
        std::vector<std::uint32_t> tops;
        for (const auto& g : plan)
            for (std::uint32_t row = 0; row < g.rows; ++row)
                tops.push_back(append(g, row, ids[g.row0 + row]));
        head(plan, groups, tops, prompt, final, reply);
    }
private:
    std::uint32_t append(const Group& g, std::uint32_t row, std::uint32_t id) {
        auto& lane = history.at(g.slot);
        const auto pos = g.pos0 + row;
        if (lane.size() != pos) throw std::logic_error("leader slot position mismatch");
        const auto value = ((lane.empty() ? 0U : lane.back()) + id + 5U * pos + 7U) % 97U;
        lane.push_back(value);
        return value;
    }
    void head(std::span<const Group> plan, std::span<const pr::ServeGroup> groups,
              const std::vector<std::uint32_t>& tops, bool prompt, bool final, pr::ServeReply& reply) {
        const auto width = static_cast<std::uint32_t>(plan.size());
        if (prompt) max_group = std::max(max_group, width);
        else widest_verify = std::max(widest_verify, width);
        reply.ids.clear();
        reply.scores.resize(plan.size());
        if (!final) return;
        if (!prompt) reply.ids = tops;
        for (std::size_t i = 0; i < plan.size(); ++i) {
            const auto top = tops[plan[i].row0 + plan[i].rows - 1U];
            if (prompt) reply.ids.push_back(top);
            if (groups[i].scores) {
                constexpr auto vocab = static_cast<std::size_t>(strix::ernie::draft_data::dims::vocab);
                const auto rows = !prompt && groups[i].scores == 2U ? plan[i].rows : 1U;
                reply.scores[i].assign(rows * vocab, -100.0F);
                for (auto r = 0U; r < rows; ++r) {
                    const auto id = tops[plan[i].row0 + plan[i].rows - rows + r];
                    reply.scores[i][r * vocab + id] = 0.5F;
                    reply.scores[i][r * vocab + (id + 1U) % 97U] = -0.25F;
                }
            }
        }
    }
};

void reused_local_scores() {
    namespace sv = strix::serve;
    using Slots = pr::LocalSlots<CohortDevice>;
    pr::Settings settings;
    settings.context = 384U;
    settings.draft = "off";
    CohortDevice device(3U);
    auto slots = std::make_unique<Slots>(device, settings, 3U);
    auto* const local = slots.get();
    sv::FixedKvCohort<Slots> batch(std::move(slots), settings.context, pr::kServeRows, 3U);
    std::vector<float> out(local->logit_width());
    const std::array a{4U, 1U}, b{2U, 5U}, c{6U, 3U};
    const std::array prompts{sv::CohortPrompt{1U, b, true}, sv::CohortPrompt{2U, c, true},
                             sv::CohortPrompt{0U, a, true}};
    for (auto round = 0U; round < 3U; ++round) {
        const auto scored = round % 2U ? 1U : 2U;
        for (auto lane = 0U; lane < 3U; ++lane)
            batch.bind_lane(lane, 3U * round + lane, std::array{lane == scored ? 1U : 0U});
        batch.prefill_group(prompts);
        for (auto i = 0U; i < prompts.size(); ++i) {
            const auto lane = prompts[i].lane;
            if (lane == scored) {
                const auto pick = batch.prefill_top(lane);
                check_biased_pick(batch.read_final_logits(lane), pick, (pick + 1U) % 97U);
                check(rejects([&] { local->read_slot_logits(0U, i, out); }), "score row requires the owning lane");
            } else {
                check(rejects([&] { (void)batch.read_final_logits(lane); }) &&
                          rejects([&] { local->read_slot_logits(i, out); }),
                      "an ID-only group cannot reuse a scored index");
            }
        }
        // The middle group is logical lane 1 or 2 and its token starts at offset 3.
        const std::array groups{sv::CohortGroup{0U, 3U, false}, sv::CohortGroup{scored, 1U, true},
                                sv::CohortGroup{3U - scored, 2U, false}};
        const std::array tokens{3U, 2U, 1U, 4U, 6U, 7U};
        std::array<unsigned, tokens.size()> top{};
        batch.verify(groups, tokens, top);
        check_biased_pick(batch.read_final_logits(scored), top[3], (top[3] + 1U) % 97U);
        check(rejects([&] { (void)batch.read_final_logits(0U); }) &&
                  rejects([&] { (void)batch.read_final_logits(3U - scored); }), "mixed verify keeps ID rows blind");
        batch.commit_or_abort(std::array{1U, 1U, 0U});
        for (const auto& member : prompts) batch.release(member.lane);
        check(rejects([&] { local->read_slot_logits(scored, 1U, out); }), "release invalidates a retained score row");
    }
    batch.bind_lane(0U, 10U, std::array{2U});
    batch.prefill(0U, a, true);
    std::array<unsigned, 2> top{};
    batch.verify(std::array{sv::CohortGroup{0U, 2U, true}}, b, top);
    for (auto row = 0U; row < top.size(); ++row)
        check_biased_pick(batch.read_row_logits(0U, row), top[row], (top[row] + 1U) % 97U);
    batch.discard_verify();
    check(rejects([&] { local->read_slot_window_logits(0U, 0U, out); }), "discard invalidates tentative rows");
    batch.release(0U);
}

void sparse_prompt_frontier() {
    namespace sv = strix::serve;
    using Slots = pr::LocalSlots<CohortDevice>;
    static_assert(pr::kDenseIndexRows == 2176U);
    pr::Settings settings;
    settings.context = 4096U;
    settings.draft = "off";
    CohortDevice device(2U);
    auto slots = std::make_unique<Slots>(device, settings, 2U);
    auto* const local = slots.get();
    sv::FixedKvCohort<Slots> batch(std::move(slots), settings.context, pr::kServeRows, 2U);
    batch.bind_lane(0U, 1U, std::array{0U});
    std::vector<unsigned> prompt(pr::kDenseIndexRows, 4U);
    batch.prefill(0U, prompt, true);
    std::array<unsigned, pr::kVerifyRows> window{}, top{};
    window.fill(2U);
    for (auto i = 0U; i < pr::kPoolRows; i += pr::kVerifyRows) {
        batch.verify(std::array{sv::CohortGroup{0U, pr::kVerifyRows, false}}, window, top);
        batch.commit(std::array{pr::kVerifyRows});
        prompt.insert(prompt.end(), window.begin(), window.end());
    }
    check(batch.lane_reuse_limit(0U) == pr::kDenseIndexRows &&
              rejects([&] { (void)local->capture_slot_state(0U, prompt.size(), sv::CohortBackend::LaneStatePurpose::prompt); }),
          "a sparse decode window cannot become part of a prompt image");
    for (const auto purpose : {sv::CohortBackend::LaneStatePurpose::resume, sv::CohortBackend::LaneStatePurpose::view}) {
        const auto snapshot = batch.capture_lane(0U, prompt.size(), purpose);
        const auto before = device.history.at(1U);
        check(!batch.restore_lane(1U, snapshot, prompt.size()) && device.history.at(1U) == before &&
                  rejects([&] { (void)local->encode_slot_state(snapshot); }),
              "non-prompt snapshots cannot relabel sparse decode rows on restore or export");
        check(batch.restore_lane(1U, snapshot, pr::kDenseIndexRows) &&
                  device.history.at(1U).size() == pr::kDenseIndexRows,
              "an aligned prompt-equivalent prefix of a view remains restorable");
        batch.release(1U);
    }
    batch.capture(0U, prompt);
    prompt.push_back(1U);
    check(batch.restore(0U, prompt) == pr::kDenseIndexRows && device.history.front().size() == pr::kDenseIndexRows,
          "replay starts at the first phase-dependent row");
    batch.prefill(0U, std::span(prompt).subspan(pr::kDenseIndexRows), false);
    check(batch.lane_reuse_limit(0U) == prompt.size(), "genuine sparse prompt rows remain reusable");
    const auto image = batch.capture_lane(0U, prompt.size(), sv::CohortBackend::LaneStatePurpose::prompt);
    auto encoded = local->encode_slot_state(image);
    const auto layout = local->slot_state_layout();
    check(layout.find(pr::kIndexPolicy) != std::string::npos, "stored state binds index policy");
    auto prior = strix::session::state_image::decode(std::as_bytes(std::span(encoded)), layout);
    prior.layout = "ernie-kv-v1|" + settings.model + "|" + std::to_string(settings.context) + "|local";
    const auto bytes = strix::session::state_image::encode(prior);
    encoded.resize(bytes.size());
    std::memcpy(encoded.data(), bytes.data(), bytes.size());
    check(rejects([&] { (void)local->decode_slot_state(std::move(encoded)); }), "refuse images from the old index policy");
}

void served_local_groups() {
    namespace sv = strix::serve;
    using Slots = pr::LocalSlots<CohortDevice>;
    constexpr std::uint32_t slots = 3U, context = 384U;
    CohortDevice front(slots), reference(1U);
    {
        pr::Settings settings;
        settings.context = context;
        settings.draft = "off";
        auto adapter = std::make_unique<Slots>(front, settings, slots);
        auto* const bound = adapter.get();
        sv::FixedKvCohort<Slots> batch(std::move(adapter), context, pr::kServeRows, slots);
        sv::FixedKvCohort<Slots> solo(std::make_unique<Slots>(reference, settings, 1U), context, pr::kServeRows, 1U);
        const std::vector<std::uint32_t> left(pr::kPoolRows + 3U, 31U);
        const std::array right{61U, 16U, 4U, 42U, 60U}, third{5U, 9U, 7U, 4U, 12U};
        const std::array prompts{sv::CohortPrompt{0U, left, true}, sv::CohortPrompt{1U, right, true},
                                 sv::CohortPrompt{2U, third, true}};
        batch.prefill_group(prompts);
        const std::array groups{sv::CohortGroup{0U, 3U, false}, sv::CohortGroup{1U, 1U, true},
                                sv::CohortGroup{2U, 2U, false}};
        const std::array tokens{14U, 22U, 28U, 24U, 35U, 63U};
        const std::array keep{1U, 1U, 0U};
        std::array<std::uint32_t, tokens.size()> batch_top{}, solo_top{};
        std::array<std::uint32_t, prompts.size()> first{};
        for (const auto& p : prompts) first[p.lane] = batch.prefill_top(p.lane);
        batch.verify(groups, tokens, batch_top);
        const auto logits = batch.read_final_logits(1U);
        const std::vector<float> batch_logits(logits.begin(), logits.end());
        check(batch.verify_work().passes == 1U && batch.verify_work().physical_rows == tokens.size(), "one batched verify");
        batch.commit_or_abort(keep);
        const auto image = batch.capture_lane(0U, left.size() + 1U, sv::CohortBackend::LaneStatePurpose::prompt);
        auto encoded = bound->encode_slot_state(image);
        const auto decoded = bound->decode_slot_state(std::move(encoded));
        batch.release(2U);
        check(batch.restore_lane(2U, decoded, pr::kPoolRows), "restore immutable state in another slot");
        batch.prefill(2U, std::span(left).subspan(pr::kPoolRows), false);

        std::size_t offset = 0U;
        for (std::size_t i = 0; i < groups.size(); ++i) {
            solo.prefill(0U, prompts[i].tokens, true);
            check(first[i] == solo.prefill_top(0U), "batch first id equals solo");
            if (i == 0U) check(batch.prefill_top(2U) == solo.prefill_top(0U), "imported state equals cold first id");
            const sv::CohortGroup solo_group{0U, groups[i].rows, groups[i].reads_scores};
            solo.verify(std::span(&solo_group, 1U), std::span(tokens).subspan(offset, groups[i].rows),
                        std::span(solo_top).subspan(offset, groups[i].rows));
            if (i == 1U) {
                const auto expected = solo.read_final_logits(0U);
                check(expected.size() == batch_logits.size() &&
                      std::memcmp(expected.data(), batch_logits.data(), expected.size_bytes()) == 0, "sampled logits bitwise solo");
            }
            solo.commit_or_abort(std::span(keep).subspan(i, 1U));
            const auto lane = static_cast<std::uint32_t>(i);
            if (lane != 2U) check(front.history[lane] == reference.history[0U], "committed history matches solo");
            offset += groups[i].rows;
        }
        check(batch_top == solo_top, "all verify ids match solo");
        std::vector<std::uint32_t> extended = left;
        extended.insert(extended.end(), {14U, 91U});
        batch.capture(0U, std::span(extended).first(extended.size() - 1U));
        check(batch.restore(0U, extended) == pr::kPoolRows, "resident prefix leaves a prompt tail");
        batch.prefill(0U, std::span(extended).subspan(pr::kPoolRows), false);
        solo.prefill(0U, extended, true);
        check(batch.prefill_top(0U) == solo.prefill_top(0U) && front.history[0U] == reference.history[0U],
              "resident state equals cold");
        check(front.max_group == 3U && front.widest_verify == 3U, "three lanes share a physical group");
        bound->close();
    }
}

void prefill_group_geometry() {
    namespace sv = strix::serve;
    using PairSlot = pr::PairSlot<LeadDevice, MemLink>;
    constexpr std::uint32_t slots = 8U, rows = 350U, context = 512U;
    LeadDevice lead;
    MemLink link(std::make_shared<Channel>(), std::make_shared<Channel>());
    pr::LeadRequest request;
    sv::FixedKvCohort<PairSlot> pair(std::make_unique<PairSlot>(lead, link, request, false), context, pr::kVerifyRows, 1U);
    const auto refusal = pair.prompt_group_capacity();
    check(refusal.members == 0U && std::string_view(refusal.reason) == "ernie-pair-single-prompt-executor",
          "ERNIE pair advertises the executor's single-prompt limit");

    using LocalSlots = pr::LocalSlots<CohortDevice>;
    CohortDevice device(slots);
    pr::Settings settings;
    settings.context = context;
    auto policy = sv::PrefillGroupPolicy::from_env([](std::string_view name) {
        return name == "STRIX_SERVE_PREFILL_GROUP_ROWS" ? std::string("8192") : std::string{};
    }, sv::PrefillGroupPolicy::Mode::automatic, pr::kMaxRows + 1U);
    auto local = std::make_unique<LocalSlots>(device, settings, slots, pr::FollowerDraft{}, true,
                                             std::vector<pr::FollowerDraft>{}, policy.requested_grouping());
    const LocalSlots incumbent(device, settings, slots);
    sv::FixedKvCohort<LocalSlots> cohort(std::move(local), context, pr::kServeRows, slots);
    std::array<sv::GroupCandidate, slots> candidates{};
    for (std::uint32_t slot = 0; slot < slots; ++slot)
        candidates[slot] = {slot, rows, slot, cohort.prompt_route_class(rows)};
    const auto capacity = cohort.prompt_group_capacity();
    const auto ordinary = incumbent.prefill_group_capacity();
    check(!ordinary.burst_requires_group_request && !ordinary.burst_requires_admission &&
              capacity.rows == ordinary.rows && capacity.member_rows == ordinary.member_rows,
          "the implicit route keeps the incumbent prompt geometry");
    check(capacity.for_schedule(false, false, true, policy.max_rows).burst_rows == 0U &&
              capacity.for_schedule(false, true, false, policy.max_rows).burst_rows == 0U &&
              capacity.for_schedule(false, true, true, policy.max_rows).burst_rows == policy.max_rows,
          "ERNIE cold burst honors the explicit environment row budget and its off switch");
    check(sv::plan_prefill_group(candidates, policy, {}, 1.0, capacity).size() == slots,
          "ERNIE single-rank groups eight 350-row prompts at a budget of 8192");
    policy.max_rows = sv::PrefillGroupPolicy::kDefaultMaxRows;
    check(sv::plan_prefill_group(candidates, policy, {}, 1.0, capacity).size() == 1U,
          "ERNIE single-rank keeps the default group budget");
}

void served_concurrency() {
    namespace sv = strix::serve;
    using Slots = pr::LocalSlots<CohortDevice>;
    constexpr std::uint32_t context = 128U;
    struct LaneRun {
        bool hook = false;
        std::uint64_t hook_calls = 0, lane_rounds = 0, launches = 0, captures = 0;
    };
    const auto run = [&](const pr::Settings& settings, std::uint32_t concurrency, std::uint32_t first,
                         std::uint32_t count, bool sampled = true, LaneRun* lanes = nullptr) {
        CohortDevice device(concurrency);
        const bool model = settings.draft == strix::ernie::dspark_declaration.id;
        const auto row_limit = pr::serve_verify_rows(concurrency);
        std::vector<pr::FollowerDraft> drafts(model ? concurrency : 0U);
        for (std::size_t lane = 0; lane < drafts.size(); ++lane) {
            drafts[lane].start = [](std::uint32_t prompt) { return prompt != 0U; };
            drafts[lane].keep = [](std::uint32_t, std::uint32_t) {};
            drafts[lane].propose = [&, lane](std::span<const float>, std::uint32_t anchor, std::uint32_t position,
                                              std::span<std::uint32_t> ids) {
                const auto& history = device.history[lane];
                check(position == history.size(), "local draft reads its committed slot");
                auto previous = history.back();
                for (std::size_t d = 0; d < ids.size(); ++d) {
                    const auto pos = position + static_cast<std::uint32_t>(d);
                    ids[d] = (previous + anchor + 5U * pos + 7U) % 97U;
                    previous = anchor = ids[d];
                }
            };
        }
        pr::FollowerDraftLanes lane_hook;
        if (lanes && lanes->hook) {
            // the shared pass of a draft_lanes follower: every lane's ids from its own committed slot
            lane_hook = [&, hooks = drafts](std::span<const pr::DraftLane> drafting) {
                ++lanes->hook_calls;
                check(drafting.size() >= 2U, "a lane pass carries two or more lanes");
                for (const auto& lane : drafting) hooks.at(lane.lane).propose(lane.embedding, lane.anchor, lane.position, lane.ids);
            };
        }
        auto adapter = std::make_unique<Slots>(device, settings, concurrency, pr::FollowerDraft{}, false, std::move(drafts),
                                               false, std::move(lane_hook));
        auto& slots = *adapter;
        pr::PairDraft<Slots>* binding = nullptr;
        sv::FixedKvCohort<Slots> backend(std::move(adapter), context, row_limit, concurrency);
        auto config = pr::cohort_config(context, settings.draft, settings.draft_depth, concurrency, model);
        if (model) {
            auto lanes_binding = std::make_unique<pr::PairDraft<Slots>>(slots, settings.draft, concurrency,
                                                                       row_limit - concurrency);
            binding = lanes_binding.get();
            backend.bind_lanes(std::move(lanes_binding));
            config.prior = {.fixed_ms = 100.0, .row_ms = 0.0};  // fake device pricing
            config.learn_cost = false;
            config.round_arms.enabled = false;
        }
        config.prompt_group.max_members = concurrency;
        sv::CohortDecoder decoder(backend, config);
        for (std::uint32_t id = first; id < first + count; ++id) {
            sv::CohortRequest request;
            request.id = id;
            request.prompt = {3U + id, 19U + id, 5U, 7U + id};
            request.max_tokens = 11U;
            request.reuse = request.retain = false;
            request.traits = {id % 2U};
            if (sampled && id % 2U) {
                request.sampling.temperature = 0.75;
                request.sampling.seed = 155U + id;
            }
            decoder.submit(std::move(request));
        }
        strix::exec::RouteCounters counters;
        {
            const strix::exec::RouteCounterScope count_routes(&counters);
            decoder.run();
        }
        if (lanes) {
            const auto& route = counters.graphs[static_cast<std::size_t>(strix::exec::GraphRoute::draft_lanes)];
            lanes->lane_rounds = binding ? binding->lane_rounds() : 0U;
            lanes->launches = route.launches;
            lanes->captures = route.captures + route.replays;
        }
        auto results = decoder.take_finished();
        std::ranges::sort(results, {}, &sv::CohortResult::id);
        check(results.size() == count, "scheduler completes the requested concurrency");
        if (concurrency > 1U)
            check(device.max_group == concurrency && device.widest_verify == concurrency,
                  "scheduler groups prompts and target verify to the configured concurrency");
        return results;
    };
    for (const auto* tier : {"exact", "fast", "turbo"}) {
        pr::Settings settings;
        std::vector<std::string> flags{"--profile", tier};
        pr::resolve_profile(flags, settings, [](const char*) -> const char* { return nullptr; });
        settings.context = context;
        settings.draft = "off";
        settings.draft_depth = 0U;
        for (const auto concurrency : {1U, 2U, 4U, 8U, 16U, 32U}) {
            const auto grouped = run(settings, concurrency, 1U, concurrency);
            for (const auto& result : grouped) {
                const auto solo = run(settings, 1U, static_cast<std::uint32_t>(result.id), 1U);
                check(result.error.empty() && result.ids == solo.at(0U).ids && result.ids.size() == 11U,
                      "scheduler output matches every solo request including seeded sampling");
            }
        }
    }
    pr::Settings plain;
    plain.context = context;
    plain.draft = "off";
    plain.draft_depth = 0U;
    auto model = plain;
    model.draft = strix::ernie::dspark_declaration.id;
    model.draft_depth = pr::kVerifyRows - 1U;
    const auto drafted = run(model, 32U, 1U, 32U, false);
    std::size_t draft_lanes = 0;
    for (const auto& result : drafted) {
        const auto solo = run(plain, 1U, static_cast<std::uint32_t>(result.id), 1U, false);
        check(result.error.empty() && result.ids == solo.at(0U).ids && result.ids.size() == 11U,
              "local grouped DSpark equals solo");
        if (result.drafted != 0U) ++draft_lanes;
    }
    check(draft_lanes > 1U, "local grouped DSpark rotates proposals beyond the first slot");
    // draft_lanes (STRIX_ERNIE_LANE_SPEC=1 with the lane hook): the same ids as solo and as the lane-by-lane drafter,
    // every multi-lane round through the hook, counted on the draft_lanes route; C1 never takes it.
    for (const auto concurrency : {1U, 2U, 4U, 8U}) {
        LaneRun off, on;
        on.hook = true;
        const auto by_lane = run(model, concurrency, 1U, concurrency, false, &off);
        const auto together = run(model, concurrency, 1U, concurrency, false, &on);
        const auto at = "C" + std::to_string(concurrency);
        check(by_lane.size() == together.size(), "draft_lanes completes every request at " + at);
        for (std::size_t i = 0; i < std::min(by_lane.size(), together.size()); ++i) {
            const auto solo = run(plain, 1U, static_cast<std::uint32_t>(together[i].id), 1U, false);
            check(together[i].error.empty() && together[i].ids == solo.at(0U).ids &&
                      together[i].ids == by_lane[i].ids && together[i].drafted == by_lane[i].drafted,
                  "draft_lanes equals solo and the lane-by-lane drafter at " + at);
        }
        check(off.hook_calls == 0U && off.lane_rounds == 0U && off.launches == 0U,
              "without the lane hook no round drafts its lanes together at " + at);
        check(on.captures == 0U && on.launches == on.lane_rounds && on.hook_calls == on.lane_rounds,
              "draft_lanes counts one launch per lane pass at " + at);
        if (concurrency == 1U) check(on.lane_rounds == 0U, "C1 never takes the lane pass");
        else check(on.lane_rounds > 0U, "draft_lanes is exercised at " + at);
    }
}

void native_rank_layout() {
    pr::RankOptions lead{.context = pr::kContextLimit}, follow = lead;
    check(pr::resolve_rank_layout(lead, follow).layout == pr::RankLayout::tensor, "checkpoint pair defaults to TP");
    ++follow.context;
    check(pr::resolve_rank_layout(lead, follow).layout == pr::RankLayout::layer_cut, "different context keeps layer cut");
    follow.context = lead.context;
    follow.tensor_supported = false;
    check(pr::resolve_rank_layout(lead, follow).layout == pr::RankLayout::layer_cut, "a cut-only request keeps both ranks on the cut");
    bool refused = false;
    lead.layout = pr::RankLayout::tensor;
    try { (void)pr::resolve_rank_layout(lead, follow); } catch (const std::invalid_argument&) { refused = true; }
    check(refused, "explicit TP refuses a cut-only pair");
    follow.tensor_supported = true;
    follow.layout = pr::RankLayout::layer_cut;
    refused = false;
    try { (void)pr::resolve_rank_layout(lead, follow); } catch (const std::invalid_argument&) { refused = true; }
    check(refused, "conflicting explicit layouts fail before loading");
    lead.layout = follow.layout = pr::RankLayout::automatic;
    lead.speculate = true;
    follow.wide_prefill = follow.channel = false;

    const auto to_follow = std::make_shared<Channel>(), to_lead = std::make_shared<Channel>();
    MemLink a(to_follow, to_lead), b(to_lead, to_follow);
    std::array<pr::RankOptions, 2> plans;
    const std::vector<std::uint32_t> input{2U, 0U, 9U};
    std::vector<std::uint32_t> prompt;
    unsigned generate = 0;
    bool accepted = false, ended = false;
    std::exception_ptr failure;
    std::jthread other([&] {
        try {
            plans[1] = pr::agree_rank_layout(b, 1U, follow);
            accepted = pr::receive_tp_prompt(b, 0U, follow.context, prompt, generate);
            ended = !pr::receive_tp_prompt(b, 1U, follow.context, prompt, generate);
        } catch (...) {
            failure = std::current_exception();
            b.abort("test follower failed");
        }
    });
    try {
        plans[0] = pr::agree_rank_layout(a, 0U, lead);
        pr::send_tp_prompt(a, 0U, input, 11U);
        pr::lead_done(a);
    } catch (...) {
        a.abort("test lead failed");
        throw;
    }
    other.join();
    if (failure) std::rethrow_exception(failure);
    for (const auto& plan : plans)
        check(plan.layout == pr::RankLayout::tensor && plan.speculate && !plan.split_head && !plan.wide_prefill && !plan.channel,
              "peer options agree on wire and leader's draft mode");
    check(accepted && ended && prompt == input && generate == 11U, "TP frames lead-only tokens and clean shutdown");

    pr::send_tp_prompt(a, 0U, input, 4U);
    refused = false;
    try { (void)pr::receive_tp_prompt(b, 0U, 6U, prompt, generate); } catch (const std::runtime_error&) { refused = true; }
    check(refused, "TP rejects out-of-context peer prompts before reading the payload");
}

// Both rank sides of one agreement over the in-memory pair; true when both refused with `Refusal`.
template <class Refusal, class Lead, class Follow>
bool pair_refuses(Lead lead, Follow follow) {
    const auto to_follow = std::make_shared<Channel>(), to_lead = std::make_shared<Channel>();
    MemLink a(to_follow, to_lead), b(to_lead, to_follow);
    bool lead_refused = false, follow_refused = false;
    {
        std::jthread other([&] {
            try { follow(b); } catch (const Refusal&) { follow_refused = true; } catch (...) {}
        });
        try { lead(a); } catch (const Refusal&) { lead_refused = true; } catch (...) {}
    }
    return lead_refused && follow_refused;
}

// The explicit E4M3 projection value as one prompt program on both ranks: CLI layout hello (layer cut and TP) and the
// HTTP layer pair's cohort agreement read the same word from the same resolved settings.
void prompt_program_pair() {
    const auto parse = [](std::vector<std::string> args) {
        pr::Settings s;
        pr::resolve_profile(args, s, [](const char*) -> const char* { return nullptr; });
        return s;
    };
    const auto incumbent = parse({"--profile", "fast"});
    const auto dense = parse({"--profile", "fast", "--prompt-e4m3-f16", "1"});
    const auto dense_turbo = parse({"--profile", "turbo", "--prompt-e4m3-f16", "1"});
    const auto word = strix::pair::prompt_program_word("e4m3-prompt-f16-v1");
    check(pr::prompt_program(incumbent) == 0U && pr::prompt_program(parse({"--profile", "exact"})) == 0U &&
          pr::prompt_program(parse({"--profile", "fast", "--decoded-tile", "1"})) == 0U,
          "defaults, EXACT and decoded_tile keep the incumbent prompt program word");
    check(word != 0U && pr::prompt_program(dense) == word && pr::prompt_program(dense_turbo) == word,
          "the explicit value carries its declared identity word in FAST and TURBO");
    auto routed = incumbent;
    routed.prefill_iu4 = {4U, 4U};
    const auto routed_word = pr::prompt_program(routed);
    check(routed.approximate_prefill() && routed_word != 0U && routed_word != word,
          "W4A4 cannot share the incumbent or E4M3 prefill identity");
    auto combined = dense;
    combined.prefill_iu4 = routed.prefill_iu4;
    const auto combined_word = pr::prompt_program(combined);
    check(combined_word != word && combined_word != routed_word, "the prompt program includes both arithmetic choices");
    routed.prefill_iu4.down = 0U;
    check(pr::prompt_program(routed) != routed_word, "the W4A4 down mask participates in the identity");
    routed.prefill_iu4 = {8U, 8U};
    check(pr::prompt_program(routed) != routed_word, "different routed layers cannot share a W4A4 program");
    {
        const auto env = [](const char* key) -> const char* {
            return std::string_view(key) == "STRIX_ERNIE_PROMPT_E4M3_F16" ? "1" : nullptr;
        };
        std::vector<std::string> args{"--profile", "fast"};
        pr::Settings s;
        pr::resolve_profile(args, s, env);
        check(pr::prompt_program(s) == word, "environment and option spell the same program");
    }

    pr::RankOptions lead{.context = pr::kContextLimit, .prompt_program = word}, follow = lead;
    check(pr::resolve_rank_layout(lead, follow).layout == pr::RankLayout::tensor &&
          pr::resolve_rank_layout(lead, follow).prompt_program == word, "equal programs keep TP eligible");
    follow.prompt_program = 0U;
    for (const auto layout : {pr::RankLayout::automatic, pr::RankLayout::layer_cut, pr::RankLayout::tensor}) {
        lead.layout = follow.layout = layout;
        bool refused = false;
        try { (void)pr::resolve_rank_layout(lead, follow); } catch (const std::invalid_argument&) { refused = true; }
        check(refused, "a pair with different prompt programs is refused in every layout");
    }
    lead.layout = follow.layout = pr::RankLayout::automatic;
    lead.tensor_supported = false;
    follow.prompt_program = word;
    check(pr::resolve_rank_layout(lead, follow).layout == pr::RankLayout::layer_cut,
          "a cut-only rank falls back to the layer cut with the same program");
    lead.tensor_supported = true;

    std::array<pr::RankOptions, 2> plans;
    (void)pair_refuses<std::invalid_argument>([&](MemLink& link) { plans[0] = pr::agree_rank_layout(link, 0U, lead); },
                                              [&](MemLink& link) { plans[1] = pr::agree_rank_layout(link, 1U, follow); });
    for (const auto& plan : plans)
        check(plan.layout == pr::RankLayout::tensor && plan.prompt_program == word, "the hello carries the program word");
    auto other = follow;
    other.prompt_program = 0U;
    check(pair_refuses<std::invalid_argument>([&](MemLink& link) { (void)pr::agree_rank_layout(link, 0U, lead); },
                                                  [&](MemLink& link) { (void)pr::agree_rank_layout(link, 1U, other); }),
          "both ranks refuse a hello with another program before loading");

    constexpr std::uint32_t slots = 4U;
    check(!pair_refuses<std::runtime_error>(
              [&](MemLink& link) { pr::agree_cohort(link, 0U, slots, pr::kContextLimit, true, false, word); },
              [&](MemLink& link) { pr::agree_cohort(link, 1U, slots, pr::kContextLimit, true, false, word); }),
          "the HTTP layer pair accepts one program on both ranks");
    check(pair_refuses<std::runtime_error>(
              [&](MemLink& link) { pr::agree_cohort(link, 0U, slots, pr::kContextLimit, false, false, word); },
              [&](MemLink& link) { pr::agree_cohort(link, 1U, slots, pr::kContextLimit); }),
          "the HTTP layer pair refuses different programs on the two ranks");
    bool legacy = true;
    (void)pair_refuses<std::runtime_error>(
        [&](MemLink& link) { pr::agree_cohort(link, 0U, slots, pr::kContextLimit); },
        [&](MemLink& link) {
            const std::array<std::uint32_t, 3> before{pr::kRequestProtocol, slots, pr::kContextLimit};
            std::array<std::uint32_t, 3> seen{};
            pr::receive_value(link, seen);
            pr::send_value(link, before);
            legacy = seen == before;
        });
    check(legacy, "the incumbent program sends the same cohort bytes as before");

    // The arithmetic word of the hello: the prompt program plus the resolved prefill tiles and the rot-lut pack tag.
    const auto& plain = incumbent;  // inspect the resolved profile used in the hello
    check(pr::pair_arithmetic(plain) != pr::prompt_program(plain) &&
          pr::profile_json(plain).find(pr::kIndexPolicy) != std::string::npos,
          "even an untiled rank must identify phase-aware sparse decode");
    auto tile = plain;
    tile.decoded_tile = true;
    auto tile_index = tile;
    tile_index.index_bf16 = true;
    auto index_only = plain;
    index_only.index_bf16 = true;
    const auto packed = pr::pair_arithmetic(plain, "rot-lut6-g32-v1@0123456789abcdef");
    const std::array words{pr::pair_arithmetic(tile), pr::pair_arithmetic(tile_index), packed,
                           pr::pair_arithmetic(plain, "rot-lut6-g32-v1@fedcba9876543210"),
                           pr::pair_arithmetic(tile, "rot-lut6-g32-v1@0123456789abcdef")};
    for (std::size_t a = 0; a < words.size(); ++a) {
        check(words[a] != pr::pair_arithmetic(plain), "a tile or a pack is never the incumbent word");
        for (std::size_t b = a + 1U; b < words.size(); ++b)
            check(words[a] != words[b], "decoded_tile, index_bf16 and the pack tag each change the arithmetic word");
    }
    check(pr::pair_arithmetic(index_only) == pr::pair_arithmetic(plain), "index_bf16 without decoded_tile runs the incumbent rows");
    check(pr::prompt_program(tile) == 0U, "decoded_tile keeps the incumbent prompt program word");
    for (const auto& [mine, peer] : {std::pair{tile, plain}, std::pair{tile_index, tile}}) {
        auto offer_lead = lead, offer_follow = follow;
        offer_lead.prompt_program = pr::pair_arithmetic(mine);
        offer_follow.prompt_program = pr::pair_arithmetic(peer);
        check(pair_refuses<std::invalid_argument>(
                  [&](MemLink& link) { (void)pr::agree_rank_layout(link, 0U, offer_lead); },
                  [&](MemLink& link) { (void)pr::agree_rank_layout(link, 1U, offer_follow); }),
              "ranks with different prefill tiles refuse the layout hello before loading");
    }
    check(pair_refuses<std::runtime_error>(
              [&](MemLink& link) { pr::agree_cohort(link, 0U, slots, pr::kContextLimit, true, false, 0U); },
              [&](MemLink& link) { pr::agree_cohort(link, 1U, slots, pr::kContextLimit, true, false, packed); }),
          "a rot-lut pack bound on rank 1 alone is refused by the HTTP layer pair");
    check(!pair_refuses<std::runtime_error>(
              [&](MemLink& link) { pr::agree_cohort(link, 0U, slots, pr::kContextLimit, true, false, packed); },
              [&](MemLink& link) { pr::agree_cohort(link, 1U, slots, pr::kContextLimit, true, false, packed); }),
          "the same pack on both ranks is accepted");
}

void options() {
    const auto parse = [](std::vector<std::string> args) {
        pr::Settings s;
        pr::resolve_profile(args, s, [](const char*) -> const char* { return nullptr; });
        for (std::size_t i = 0; i < args.size(); ++i)
            if (!pr::take_pair_option(args, i, s)) throw std::invalid_argument("unknown " + args[i]);
        return s;
    };
    const auto s = parse({"--rank", "1", "--model", "/m", "--port", "5000", "--ctx", "100"});
    check(s.rank == 1 && s.model == "/m" && s.port == 5000 && s.context == 100 && s.context_given, "parse");
    const auto d = parse({});
    check(pr::draft_mode(d, "0") == "off" && pr::draft_mode(parse({"--draft", "dspark"}), "off") == "off" &&
          pr::draft_mode(parse({"--no-mtp"}), nullptr) == "off" && pr::draft_mode(d, nullptr) == "auto",
          "CLI and serve share the draft stop switch before loading");
    check(d.window == pr::kDefaultWindow, "default prompt window");
    check(d.product.profile == strix::profile::Name::fast && !d.decoded_tile && d.greedy_id_only &&
          d.draft_depth == pr::kVerifyRows - 1U, "FAST defaults");
    for (const char* tier : {"exact", "fast", "turbo"}) {
        const auto baseline = parse({"--profile", tier});
        const auto group = parse({"--profile", tier, "--hca-group-sweep", "1"});
        const auto compact = parse({"--profile", tier, "--compact-head", "1"});
        const auto off = parse({"--profile", tier, "--hca-group-sweep", "0", "--compact-head", "0"});
        check(!baseline.schedule.hca_group_sweep && !baseline.schedule.compact_head &&
              !off.schedule.hca_group_sweep && !off.schedule.compact_head, "device schedules need explicit opt-in");
        check(group.schedule.hca_group_sweep && !group.schedule.compact_head &&
              compact.schedule.compact_head && !compact.schedule.hca_group_sweep,
              "independent HCA and compact head schedule controls");
        const auto identity = [](const pr::Settings& settings, std::string_view key) {
            const auto& entry = *settings.product.find(key);
            return strix::profile::declared_identity(entry.lever->identity, entry.value);
        };
        check(pr::profile_json(group).find(R"("hca_group_sweep":{"value":"1")") != std::string::npos &&
              pr::profile_json(compact).find(R"("compact_head":{"value":"1")") != std::string::npos &&
              identity(group, "hca_group_sweep") == "ernie-hca-group-sweep-v1" &&
              identity(compact, "compact_head") == "ernie-compact-head-v1",
              "resolved device schedules report explicit values with versioned identities");
    }
    // The ID wire is an exact schedule (the follower picks the first maximum of the same score row): on in every tier,
    // with the option and the environment as its off switches.
    check(pr::Settings{}.greedy_id_only && parse({"--profile", "exact"}).greedy_id_only &&
          parse({"--profile", "turbo"}).greedy_id_only, "greedy requests take the ID wire in EXACT, FAST and TURBO");
    for (const char* tier : {"exact", "fast", "turbo"})
        check(!parse({"--profile", tier, "--greedy-id-only", "0"}).greedy_id_only &&
              parse({"--profile", tier, "--greedy-id-only", "0"}).product.find("greedy_id_only")->status ==
                  strix::profile::Status::off, "--greedy-id-only 0 restores the score wire");
    {
        const auto env = [](const char* key) -> const char* {
            return std::string_view(key) == "STRIX_ERNIE_GREEDY_ID_ONLY" ? "0" : nullptr;
        };
        std::vector<std::string> args{"--profile", "fast"};
        pr::Settings from_env;
        pr::resolve_profile(args, from_env, env);
        check(!from_env.greedy_id_only, "STRIX_ERNIE_GREEDY_ID_ONLY=0 restores the score wire");
        std::vector<std::string> cli{"--profile", "fast", "--greedy-id-only", "1"};
        pr::resolve_profile(cli, from_env, env);
        check(from_env.greedy_id_only, "the option overrides the environment");
    }
    check(parse({"--profile", "exact"}).product.profile == strix::profile::Name::standard, "explicit EXACT");
    const auto fast = parse({"--profile=fast"});
    check(!fast.decoded_tile && fast.product.find("decoded_tile")->status == strix::profile::Status::pending,
          "FAST leaves an unqualified candidate off");
    // The prefill tiles are FAST / TURBO cells of the table (value 1, provisional). The shared ladder rule runs a
    // lossy cell only where a timing receipt of this engine covers the regime: with none registered every tier keeps
    // the checkpoint-order prefill and records the decline, and the benchmark opt-in (--allow-pending, or
    // STRIX_ERNIE_PROFILE_ALLOW_PENDING=1) runs all three to collect that receipt. EXACT never runs them.
    constexpr const char* kTiles[] = {"decoded_tile", "prompt_e4m3_f16", "index_bf16"};
    constexpr const char* kTileOptions[] = {"--decoded-tile", "--prompt-e4m3-f16", "--index-bf16"};
    constexpr const char* kTileEnv[] = {"STRIX_DECODED_TILE", "STRIX_ERNIE_PROMPT_E4M3_F16", "STRIX_ERNIE_HIP_INDEX_BF16"};
    const auto tile_values = [](const pr::Settings& tier) {
        return std::array{tier.decoded_tile, tier.prompt_e4m3_f16, tier.index_bf16};
    };
    constexpr std::array all_on{true, true, true}, all_off{false, false, false};
    static_assert(std::size(strix::ernie::kProfileRows) >= 3U);
    for (std::size_t i = 0; i < std::size(kTiles); ++i) {
        const auto& row = strix::ernie::kProfileRows[i];
        using strix::profile::Name;
        check(row.name == kTiles[i] && row.env == kTileEnv[i] && row.option == kTileOptions[i] && row.builtin == "0" &&
              row.off == "0" && row.value[static_cast<unsigned>(Name::standard)].empty() &&
              row.value[static_cast<unsigned>(Name::fast)] == "1" && row.value[static_cast<unsigned>(Name::turbo)].empty() &&
              row.provisional[static_cast<unsigned>(Name::fast)] && row.provisional[static_cast<unsigned>(Name::turbo)] &&
              !row.provisional[static_cast<unsigned>(Name::standard)] && !row.ready[static_cast<unsigned>(Name::fast)] &&
              row.kind == strix::profile::Kind::bit_changing,
              std::string(kTiles[i]) + ": EXACT cell empty, FAST cell 1 (TURBO nests it), provisional, off switch 0");
    }
    const auto exact = parse({"--profile", "exact"});
    check(tile_values(exact) == all_off && !exact.approximate_prefill() && exact.product.declines().empty(),
          "EXACT runs the checkpoint-order prefill and asks for nothing else");
    const auto turbo_default = parse({"--profile", "turbo"});
    for (const auto* tier : {&fast, &turbo_default, &d}) {
        check(tile_values(*tier) == all_off && !tier->approximate_prefill() && pr::prompt_program(*tier) == 0U,
              "without a timing receipt FAST, TURBO and the default profile keep the checkpoint-order prefill");
        const auto declines = tier->product.declines();
        check(declines.size() == std::size(kTiles), "every unmeasured tile cell is a recorded decline");
        for (std::size_t i = 0; i < std::size(kTiles) && i < declines.size(); ++i)
            check(tier->product.find(kTiles[i])->status == strix::profile::Status::pending && declines[i].lever == kTiles[i] &&
                  declines[i].requested == "1" && declines[i].effective == "0" &&
                  declines[i].reason.find("unmeasured regime") != std::string::npos,
                  std::string(kTiles[i]) + " is declined by the ladder rule, by name");
    }
    for (const char* tier : {"fast", "turbo"}) {
        const auto bench = parse({"--profile", tier, "--allow-pending"});
        check(tile_values(bench) == all_on && bench.approximate_prefill() && bench.product.allow_pending &&
              pr::prompt_program(bench) == strix::pair::prompt_program_word("e4m3-prompt-f16-v1") &&
              bench.product.fingerprint() != parse({"--profile", tier}).product.fingerprint(),
              "the benchmark opt-in runs the three prefill tiles as one arm with its own identity");
        for (const char* name : kTiles)
            check(bench.product.find(name)->value == "1" && bench.product.qualification() != "qualified",
                  std::string(name) + " runs unqualified under the benchmark opt-in");
        const auto env = [](const char* key) -> const char* {
            return std::string_view(key) == "STRIX_ERNIE_PROFILE_ALLOW_PENDING" ? "1" : nullptr;
        };
        std::vector<std::string> args{"--profile", tier};
        pr::Settings from_env;
        pr::resolve_profile(args, from_env, env);
        check(tile_values(from_env) == all_on, "STRIX_ERNIE_PROFILE_ALLOW_PENDING=1 is the same opt-in");
        for (std::size_t i = 0; i < std::size(kTiles); ++i) {
            auto expected = all_on;
            expected[i] = false;
            const auto off = parse({"--profile", tier, "--allow-pending", kTileOptions[i], "0"});
            check(tile_values(off) == expected && off.product.find(kTiles[i])->status == strix::profile::Status::off,
                  std::string(kTileOptions[i]) + " 0 switches only that tile off");
            const auto off_env = [&](const char* key) -> const char* {
                if (std::string_view(key) == "STRIX_ERNIE_PROFILE_ALLOW_PENDING") return "1";
                return std::string_view(key) == kTileEnv[i] ? "0" : nullptr;
            };
            std::vector<std::string> env_args{"--profile", tier};
            pr::Settings env_off;
            pr::resolve_profile(env_args, env_off, off_env);
            check(tile_values(env_off) == expected, std::string(kTileEnv[i]) + "=0 switches only that tile off");
        }
    }
    for (std::size_t i = 0; i < std::size(kTiles); ++i) {
        auto expected = all_off;
        expected[i] = true;
        const auto one = parse({"--profile", "fast", kTileOptions[i], "1"});
        check(tile_values(one) == expected && one.product.find(kTiles[i])->status == strix::profile::Status::explicit_cli,
              std::string("an explicit ") + kTileOptions[i] + " 1 runs that tile alone");
        for (const auto& args : {std::vector<std::string>{"--profile", "exact", kTileOptions[i], "1"},
                                 std::vector<std::string>{"--profile", "exact", "--allow-pending", kTileOptions[i], "1"}}) {
            bool refused = false;
            try { (void)parse(args); } catch (const std::invalid_argument&) { refused = true; }
            check(refused, std::string("EXACT refuses ") + kTileOptions[i] + " 1");
        }
        check(tile_values(parse({"--profile", "exact", kTileOptions[i], "0"})) == all_off &&
              tile_values(parse({"--profile", "exact", "--allow-pending"})) == all_off,
              "EXACT accepts the explicit off value and the opt-in changes nothing there");
    }
    {
        check(pr::prefill_ladder_fallback_notice(exact).empty(),
              "EXACT emits no provisional-ladder fallback notice");
        for (const auto* tier : {&fast, &turbo_default, &d}) {
            const auto notice = pr::prefill_ladder_fallback_notice(*tier);
            check(!notice.empty() && notice.find('\n') == std::string::npos &&
                      notice.find("checkpoint-order prefill sweeps") != std::string::npos &&
                      notice.find("decoded_tile") != std::string::npos &&
                      notice.find("prompt_e4m3_f16") != std::string::npos &&
                      notice.find("index_bf16") != std::string::npos &&
                      notice.find("grouped MXFP4") != std::string::npos &&
                      notice.find("--allow-pending") != std::string::npos &&
                      notice.find("STRIX_ERNIE_PROFILE_ALLOW_PENDING=1") != std::string::npos &&
                      notice.find("--decoded-tile 1") != std::string::npos,
                  "FAST/TURBO empty-ladder fallback emits a clear diagnostic pointing to --allow-pending and explicit flags");
        }
        check(pr::prefill_ladder_fallback_notice(parse({"--profile", "fast", "--allow-pending"})).empty() &&
              pr::prefill_ladder_fallback_notice(parse({"--profile", "turbo", "--allow-pending"})).empty(),
              "--allow-pending suppresses the empty-ladder fallback notice");
        check(pr::prefill_ladder_fallback_notice(
                  parse({"--profile", "fast", "--decoded-tile", "1", "--prompt-e4m3-f16", "1", "--index-bf16", "1"}))
                  .empty() &&
              pr::prefill_ladder_fallback_notice(
                  parse({"--profile", "fast", "--decoded-tile", "0", "--prompt-e4m3-f16", "0", "--index-bf16", "0"}))
                  .empty(),
              "explicitly overriding all provisional prefill tiles suppresses the fallback notice");
        const auto partial = pr::prefill_ladder_fallback_notice(parse({"--profile", "fast", "--decoded-tile", "1"}));
        check(!partial.empty() && partial.find("checkpoint-order prefill sweeps") == std::string::npos &&
                  partial.find("prompt_e4m3_f16") != std::string::npos &&
                  partial.find("index_bf16") != std::string::npos &&
                  partial.find("decoded_tile") == std::string::npos,
              "partial explicit override reports only the remaining unmeasured provisional tiles");
    }
    {
        const auto env = [](const char* key) -> const char* {
            const std::string_view name(key);
            return name == "STRIX_DECODED_TILE" || name == "STRIX_ERNIE_HIP_INDEX_BF16" ? "1" : nullptr;
        };
        std::vector<std::string> args{"--profile", "fast", "--allow-pending", "--decoded-tile", "0", "--index-bf16", "0"};
        pr::Settings resolved;
        pr::resolve_profile(args, resolved, env);
        check(!resolved.decoded_tile && !resolved.index_bf16 &&
                  resolved.product.find("decoded_tile")->status == strix::profile::Status::off &&
                  resolved.product.find("index_bf16")->status == strix::profile::Status::off,
              "explicit CLI off overrides exported tile flags in the Settings handed to TpRank");
    }
    {
        // A route that keeps the incumbent rows declines the cells a tier column admitted as provisional (the state a
        // registered timing receipt produces); explicit requests and the benchmark opt-in are never declined.
        auto route = parse({"--profile", "fast"});
        for (auto& entry : route.product.entries)
            if (std::ranges::find(kTiles, entry.lever->name) != std::end(kTiles)) {
                entry.status = strix::profile::Status::provisional;
                entry.value = "1";
            }
        route.decoded_tile = route.prompt_e4m3_f16 = route.index_bf16 = true;
        std::ostringstream log;
        check(pr::decline_provisional_prefill(route, "test route keeps the incumbent rows", log) &&
              tile_values(route) == all_off && !route.approximate_prefill() && pr::prompt_program(route) == 0U &&
              log.str().find("strix-decline/v1 lever=STRIX_DECODED_TILE requested=1 effective=0 origin=backend") != std::string::npos &&
              log.str().find("lever=STRIX_ERNIE_PROMPT_E4M3_F16") != std::string::npos &&
              log.str().find("lever=STRIX_ERNIE_HIP_INDEX_BF16") != std::string::npos &&
              route.product.json().find("test route keeps the incumbent rows") != std::string::npos,
              "an admitted provisional default is declined once per cell and runs the incumbent rows");
        std::ostringstream quiet;
        auto asked = parse({"--profile", "fast", "--decoded-tile", "1", "--prompt-e4m3-f16", "1", "--index-bf16", "1"});
        check(!pr::decline_provisional_prefill(asked, "test route", quiet) && tile_values(asked) == all_on,
              "an explicit tile request is never declined as a provisional default");
        auto bench = parse({"--profile", "fast", "--allow-pending"});
        check(!pr::decline_provisional_prefill(bench, "test route", quiet) && tile_values(bench) == all_on,
              "the benchmark opt-in is the operator's choice");
        auto plain = parse({"--profile", "fast"});
        check(!pr::decline_provisional_prefill(plain, "test route", quiet) && quiet.str().empty(),
              "a cell the ladder already declined has nothing left to decline");
    }
    const auto sweep = parse({"--profile", "fast", "--decoded-tile", "1", "--expert-grouping", "0"});
    check(sweep.decoded_tile && !sweep.expert_grouping, "explicit FAST candidate with grouped experts off");
    const auto dense = parse({"--profile", "fast", "--prompt-e4m3-f16", "1"});
    check(dense.prompt_e4m3_f16 && dense.approximate_prefill() && !dense.decoded_tile && dense.expert_grouping &&
          dense.product.fingerprint() != fast.product.fingerprint(), "standalone E4M3 tile has a separate prompt identity");
    check(!parse({"--profile", "turbo"}).prompt_e4m3_f16 && !fast.prompt_e4m3_f16,
          "built-in presets retain the current projection until a timing receipt covers the regime");
    try {
        (void)parse({"--profile", "exact", "--prompt-e4m3-f16", "1"});
        check(false, "EXACT refuses the E4M3 operand change");
    } catch (const std::invalid_argument&) {}
    const auto turbo = parse({"--profile", "turbo", "--expert-pack", "x.pack", "--draft-depth=2", "--greedy-id-only", "1"});
    check(turbo.expert_pack == "x.pack" && turbo.draft_depth == 2U && turbo.greedy_id_only && !turbo.decoded_tile,
          "TURBO keeps the exact path with explicit verified draft depth and checked pack path");
    {
        const auto env = [](const char* key) -> const char* {
            if (std::string_view(key) == "STRIX_ERNIE_DRAFT_DEPTH") return "3";
            if (std::string_view(key) == "STRIX_DECODED_TILE") return "1";
            return nullptr;
        };
        std::vector<std::string> args{"--profile", "fast", "--decoded-tile", "0"};
        pr::Settings from_env;
        pr::resolve_profile(args, from_env, env);
        check(!from_env.decoded_tile && from_env.draft_depth == 3U, "CLI overrides environment, unset CLI honours environment");
    }
    check(d.draft == "auto" && !d.draft_given && parse({"--draft", "off"}).draft_given, "shared draft mode parser");
    check(parse({"--prefill-window", "1024"}).window == 1024U, "prefill window parsed");
    // --window-costs: measured half-window ms per width -> the shared two-stage selector per prompt; none -> the fixed width
    const auto wc = parse({"--prefill-window", "2048", "--window-costs", "512:900,1024:1500,2048:2800"});
    check(wc.window_costs.size() == 3U && wc.window_costs[1].rows == 1024U && wc.window_costs[1].half_ms == 1500.0, "window costs parsed");
    // 2K: 512 -> 5 x 900 = 4500, 1024 -> 3 x 1500 = 4500 (tie keeps the first), 2048 -> 2 x 2800 = 5600
    check(pr::prompt_window(wc, 2048U) == 512U, "2K prompt takes the cheapest flow shop");
    // 8K: 17 x 900 = 15300, 9 x 1500 = 13500, 5 x 2800 = 14000
    check(pr::prompt_window(wc, 8192U) == 1024U, "8K prompt takes the cheapest flow shop");
    check(pr::prompt_window(d, 8192U) == pr::kDefaultWindow, "no costs: the fixed window");
    check(d.rank == 2 && d.port == pr::kDefaultPort && d.context == pr::kContextLimit && !d.context_given, "defaults live in Settings");
    for (const auto& bad : std::vector<std::vector<std::string>>{{"--rank", "2"}, {"--rank", "x"}, {"--rank", "-1"}, {"--ctx", "1048577"}, {"--ctx", "1"},
                                                                  {"--ctx", "0"}, {"--draft", "bogus"}, {"--prefill-window", "0"}, {"--prefill-window", "100"}, {"--prefill-window", "8320"}, {"--window-costs", "1000:5"}, {"--window-costs", "1024"}, {"--window-costs", "1024:0"}, {"--port", "0"}, {"--port", "70000"}, {"--model"}}) {
        bool refused = false;
        try { (void)parse(bad); } catch (const std::invalid_argument&) { refused = true; }
        check(refused, "refused: " + bad[0]);
    }
    for (const auto& bad : std::vector<std::vector<std::string>>{
             {"--profile", "exact", "--decoded-tile", "1"}, {"--expert-pack", "x.pack"}, {"--draft-depth", "8"},
             {"--greedy-id-only", "yes"}, {"--hca-group-sweep", "-1"}, {"--compact-head", "2"},
             {"--profile", "fast", "--profile", "exact"}}) {
        bool bad_profile = false;
        try { (void)parse(bad); } catch (const std::invalid_argument&) { bad_profile = true; }
        check(bad_profile, "refused: " + bad[0]);
    }
    bool refused = false;
    try { pr::resolve_settings(parse({"--rank", "0"})); } catch (const std::invalid_argument&) { refused = true; }
    check(refused, "resolve: model required");
    refused = false;
    try { pr::resolve_settings(parse({"--model", "/m"})); } catch (const std::invalid_argument&) { refused = true; }
    check(refused, "resolve: rank required");
    pr::resolve_settings(parse({"--rank", "0", "--model", "/m"}));
    check(pr::first_argmax(std::vector<float>{1.0F, 3.0F, 3.0F, 2.0F}) == 1U, "first maximum wins ties");
}
void tp_direct_route_and_device_prefill() {
    using strix::pair::GatherRoute;
    using strix::pair::select_route;
    // Default (host-only, unset): channel. Explicit STRIX_TP_CHANNEL=0 on host-only: staged.
    check(pr::tp_channel_requested(false, nullptr) && select_route(false, pr::tp_channel_requested(false, nullptr)) == GatherRoute::channel,
          "host-only default keeps channel route");
    check(!pr::tp_channel_requested(false, "0") && select_route(false, pr::tp_channel_requested(false, "0")) == GatherRoute::staged,
          "host-only STRIX_TP_CHANNEL=0 selects staged route");
    // Direct DeviceExchange (usb4gpu): unset or 0 selects device_direct; explicit 1 still selects channel.
    check(!pr::tp_channel_requested(true, nullptr) && select_route(true, pr::tp_channel_requested(true, nullptr)) == GatherRoute::device_direct,
          "usb4gpu with unset STRIX_TP_CHANNEL selects device_direct");
    check(!pr::tp_channel_requested(true, "0") && select_route(true, pr::tp_channel_requested(true, "0")) == GatherRoute::device_direct,
          "usb4gpu with STRIX_TP_CHANNEL=0 selects device_direct");
    check(pr::tp_channel_requested(true, "1") && select_route(true, pr::tp_channel_requested(true, "1")) == GatherRoute::channel,
          "usb4gpu with explicit STRIX_TP_CHANNEL=1 still selects channel");

    // Layer-cut prefill_two_stage forwards bind_staging() and piece() on a device-capable link.
    struct HostStaging final : strix::pair::PipeStaging {
        std::vector<std::byte> buf;
        explicit HostStaging(std::size_t n) : buf(n) {}
        std::span<std::byte> resize(std::size_t n) override { buf.resize(n); return buf; }
        void copy(bool, std::size_t, void*, std::size_t) override {}
        void seal(std::size_t) override {}
        void await_piece(std::size_t) override {}
        void received_piece(std::size_t, std::size_t) override {}
        void finish_receive() override {}
    };
    struct DeviceMemLink {
        MemLink inner;
        bool agreed_crc_elided = false;
        int bind_calls = 0;
        int piece_calls = 0;
        [[nodiscard]] bool verifies_delivery() const noexcept { return inner.verifies_delivery(); }
        [[nodiscard]] bool crc_elided() const noexcept { return agreed_crc_elided; }
        void send(std::span<const std::byte> d) { inner.send(d); }
        void receive(std::span<std::byte> d) { inner.receive(d); }
        void bind_staging(strix::pair::PipeStaging&) { ++bind_calls; }
        bool piece(bool, strix::pair::PipeStaging&, std::size_t, std::size_t) {
            ++piece_calls;
            return false;  // fall back to send/receive after recording the hook
        }
    };
    const std::vector<std::uint32_t> prompt{1U, 2U, 3U, 4U};
    const auto make_ops = [](unsigned rank) {
        strix::pair::layers::StageOps ops;
        ops.row_bytes = 64U;
        ops.forward = [](std::span<const std::uint32_t>, const strix::pair::layers::Window&, bool) {};
        ops.seam = [rank](strix::pair::PipeFrame& f, bool save, std::size_t bytes) {
            if (save) std::memset(f.payload.data(), int(0x5A + rank), bytes);
        };
        ops.fence = [] {};
        return ops;
    };
    const auto id = pr::prompt_identity(prompt, 4U);
    {
        auto ab = std::make_shared<Channel>(), ba = std::make_shared<Channel>();
        DeviceMemLink link0{MemLink{ab, ba}}, link1{MemLink{ba, ab}};
        std::thread follower([&] {
            (void)strix::pair::layers::prefill_two_stage(
                pr::placement(1U), prompt, 4U, id, link1, make_ops(1U), {},
                [] { return std::make_shared<HostStaging>(4U * 64U); });
        });
        (void)strix::pair::layers::prefill_two_stage(
            pr::placement(0U), prompt, 4U, id, link0, make_ops(0U), {},
            [] { return std::make_shared<HostStaging>(4U * 64U); });
        follower.join();
        check(link0.bind_calls > 0 && link1.bind_calls > 0 && link0.piece_calls > 0 && link1.piece_calls > 0,
              "prefill_two_stage binds staging and invokes piece() on device-capable links");
    }
    // E1: prefill_two_stage honors agreed crc_elided() over local verifies_delivery() (e.g. usb4gpu with
    // STRIX_PAIR_LINK_DEVICE_CRC=0 on either rank keeps seam CRC even when the host link verifies delivery).
    for (const bool device_crc_peer : {false, true}) {
        const auto agreed = strix::pair::agreed_link(
            strix::pair::TransferMode::one_way, true, true, true, device_crc_peer);
        check(agreed.crc_elided == device_crc_peer, "agreed_link elides seam CRC only when device CRC is agreed");
        auto ab = std::make_shared<Channel>(), ba = std::make_shared<Channel>();
        DeviceMemLink link0{MemLink{ab, ba, true}, agreed.crc_elided};
        DeviceMemLink link1{MemLink{ba, ab, true}, agreed.crc_elided};
        std::atomic<int> crc_calls0{0}, crc_calls1{0};
        const auto make_crc = [](std::atomic<int>& counter) {
            return [&counter](std::span<const std::byte> data) -> std::uint32_t {
                ++counter;
                std::uint32_t h = 0x811c9dc5U;
                for (const auto b : data) h = (h ^ static_cast<std::uint8_t>(b)) * 16777619U;
                return h;
            };
        };
        std::thread follower([&] {
            (void)strix::pair::layers::prefill_two_stage(
                pr::placement(1U), prompt, 4U, id, link1, make_ops(1U), {},
                [] { return std::make_shared<HostStaging>(4U * 64U); },
                "test prefill stopped", 0U, make_crc(crc_calls1));
        });
        (void)strix::pair::layers::prefill_two_stage(
            pr::placement(0U), prompt, 4U, id, link0, make_ops(0U), {},
            [] { return std::make_shared<HostStaging>(4U * 64U); },
            "test prefill stopped", 0U, make_crc(crc_calls0));
        follower.join();
        if (device_crc_peer) {
            check(crc_calls0.load() == 0 && crc_calls1.load() == 0,
                  "prefill_two_stage elides seam CRC when crc_elided() is agreed true");
        } else {
            check(crc_calls0.load() > 0 && crc_calls1.load() > 0,
                  "prefill_two_stage keeps seam CRC when crc_elided() is false despite verifies_delivery()==true");
        }
    }
}

}  // namespace

int main() {
    try {
        greedy_and_reset();
        interleaved_cohort(false);
        interleaved_cohort(true);
        interleaved_cohort(false, true);
        rotated_cohorts();
        round_offer_budget();
        round_offer_lanes();
        propose_round_wire();
        grouped_verify_identity();
        stop_context_cancel();
        windowed_prompt();
        pair_sparse_phase();
        windows_and_identity();
        sampled();
        verify_rollback();
        verify_scores_and_live();
        replay_final_window();
        recycled_pair_scores();
        greedy_verify_wire_identity();
        missing_model_arm();
        default_arms_identity();
        default_arms_identity(0.6F);
        default_arms_identity(1.0F);
        draft_frontier();
        options();
        native_rank_layout();
        prompt_program_pair();
        served_local_groups();
        reused_local_scores();
        sparse_prompt_frontier();
        prefill_group_geometry();
        served_concurrency();
        retained_prefix_rule();
        pair_prefix_resume();
        pair_prefix_resume_refused(true);
        pair_prefix_resume_refused(false);
        pair_prefix_resume_hello();
        pair_prefix_resume_drafter(true);
        pair_prefix_resume_drafter(false);
        tp_direct_route_and_device_prefill();
    } catch (const std::exception& e) {
        std::cerr << "FAIL: exception " << e.what() << '\n';
        return 1;
    }
    if (failures) return 1;
    std::cout << "ernie_pair_session_tests PASS\n";
    return 0;
}
