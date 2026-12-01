// ERNIE pair session protocol (include/strix/ernie/pair_session.hpp), host only: a fake device on each rank and an in-memory
// byte link. Checks greedy ids through the lead / follow loops, the per-request position reset, stop / length / context /
// cancel finishes, the sampled path (the follower returns the whole vocabulary row in frames, the lead decides), the
// refusal of a prompt at the context limit, the prompt windows of the shared layer pipeline, and the single option parser /
// resolver.
#include "strix/ernie/pair_speculation.hpp"
#include "strix/ernie/serve_slots.hpp"
#include "strix/pair/lane_overlap.hpp"

#include <algorithm>
#include <bit>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <exception>
#include <iostream>
#include <memory>
#include <mutex>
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

struct Channel {
    std::mutex m;
    std::condition_variable cv;
    std::deque<std::byte> bytes;
    bool closed = false;
};
class MemLink {
    std::shared_ptr<Channel> out_, in_;
public:
    MemLink(std::shared_ptr<Channel> out, std::shared_ptr<Channel> in) : out_(std::move(out)), in_(std::move(in)) {}
    void send(std::span<const std::byte> message) {
        {
            const std::lock_guard lock(out_->m);
            if (out_->closed) throw std::runtime_error("follower link closed");
            out_->bytes.insert(out_->bytes.end(), message.begin(), message.end());
        }
        out_->cv.notify_all();
    }
    void receive(std::span<std::byte> message) {
        std::unique_lock lock(in_->m);
        in_->cv.wait(lock, [&] { return in_->closed || in_->bytes.size() >= message.size(); });
        if (in_->bytes.size() < message.size()) throw std::runtime_error("follower link closed");
        for (auto& b : message) { b = in_->bytes.front(); in_->bytes.pop_front(); }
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
    unsigned resets = 0;
    std::vector<float> seam, window_rows;
    std::vector<unsigned> window_starts;
    std::vector<unsigned> rewinds;
    std::uint32_t grouped_calls = 0U;
    void reset() { ++resets; }
    void rewind(unsigned position) { rewinds.push_back(position); }
    void read_embedding(std::uint32_t id, std::span<float> row) { row.front() = static_cast<float>(id); }
    std::shared_ptr<strix::pair::PipeStaging> make_staging(std::size_t) { return nullptr; }
    Layers stage_ops(unsigned) {
        Layers ops;
        ops.row_bytes = kFakeRowBytes;
        ops.forward = [this](std::span<const std::uint32_t> ids, const strix::pair::layers::Window& w, bool head) {
            check(!head, "rank 0 never runs the head");
            window_starts.push_back(w.start);
            window_rows.assign(std::size_t{w.rows} * 2U, 0.0F);
            for (unsigned r = 0; r < w.rows; ++r) {
                window_rows[std::size_t{r} * 2U] = static_cast<float>(ids[r]);
                window_rows[std::size_t{r} * 2U + 1U] = static_cast<float>(w.start + r);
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
        ++grouped_calls;
        seam.assign(ids.size() * pr::kFlatFloats, 0.0F);
        for (const auto& g : plan) {
            const auto offset = std::size_t{g.row0} * pr::kFlatFloats;
            seam[offset] = static_cast<float>(ids[g.row0]);
            seam[offset + 1U] = static_cast<float>(g.pos0);
        }
        return seam;
    }
};
struct FollowDevice {
    explicit FollowDevice(std::uint32_t repeat = 0U) : period(repeat) {}
    std::uint32_t period;
    unsigned resets = 0, heads = 0, id_steps = 0;  // id_steps: greedy verify windows (follow_ids)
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
    std::array<std::vector<std::uint32_t>, 8> lane_states;
    std::array<std::vector<std::uint64_t>, 8> lane_hashes;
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
    Layers stage_ops(unsigned) {
        Layers ops;
        ops.row_bytes = kFakeRowBytes;
        ops.forward = [this](std::span<const std::uint32_t> ids, const strix::pair::layers::Window& w, bool head) {
            positions.push_back(w.start);
            prompt_seen.insert(prompt_seen.end(), ids.begin(), ids.end());
            check(in_rows.size() == std::size_t{w.rows} * 2U, "the window's rows were loaded before the forward");
            for (unsigned r = 0; r < w.rows; ++r)
                check(in_rows[std::size_t{r} * 2U] == static_cast<float>(ids[r]) &&
                      in_rows[std::size_t{r} * 2U + 1U] == static_cast<float>(w.start + r), "seam row = token and position");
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
    std::span<const float> head_logits() { return last_logits; }
    // Like the HIP rank: the head on every row of the step, logits [rows][vocab].
    void follow_rows(const pr::StepInfo& h, std::span<const float> seam, std::vector<float>& logits) {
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
        reply.ids.resize(plan.size());
        reply.scores.resize(plan.size());
        std::vector<float> logits;
        for (const auto& g : plan) {
            select_slot(g.slot);
            const auto rows = seam.subspan(std::size_t{g.row0} * pr::kFlatFloats, pr::kFlatFloats);
            check(static_cast<std::uint32_t>(rows[1]) == g.pos0, "grouped peers agree on each lane position");
            follow_rows({0U, g.pos0, 1U, false}, rows, logits);
            reply.ids[g.row0] = pr::first_argmax(logits);
            if (groups[g.row0].scores != 0U) reply.scores[g.row0] = logits;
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
    explicit Pair(pr::FollowerDraft draft = {}, std::uint32_t period = 0U, std::uint32_t slots = 0U, bool grouped = false)
        : follow_device(period), thread([this, draft = std::move(draft), slots, grouped] {
              try {
                  if (slots) {
                      pr::agree_cohort(follower, 1U, slots, pr::kContextLimit, grouped);
                      served = pr::follow_cohort(follow_device, follower, slots, draft, pr::kContextLimit, grouped);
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
    check(pr::first_argmax(scores) == first, "the prompt scores pick the first id");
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
    p.finish();
    check(lives == std::vector<bool>{false}, "the follower retired its model arm once");
    check(committed == std::vector<unsigned>({3U, 5U}), "a retired arm sees no further commits");
    check(p.follow_device.id_steps == 0U, "sampled verify keeps every row's scores (follow_rows)");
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
        while (ids.size() < request.max_tokens) {
            std::uint32_t next = 0;
            slot.decode_slots({}, std::span(ids).last(1), std::span(&next, 1));
            ids.push_back(next);
        }
        check(scores ? slot.logit_width() == kVocab : slot.logit_width() == 0U, "only the score arm receives logits");
        slot.release_slot(0U);
        p.finish();
        check(p.follow_device.id_steps == (scores ? 0U : request.max_tokens - 1U), "wire selects score or id head");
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

void default_arms_identity() {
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
    check(want == actual && selected.generated == reference.generated, "default arms preserve every greedy id");
    check(serial.follow_device.last_state == automatic.follow_device.last_state,
          "default arms preserve committed input state after rejection and the compressor boundary");
    check(serial.follow_device.last_hashes == automatic.follow_device.last_hashes,
          "default arms preserve the bits of the committed logits");
    check(selected.speculation.find("\"arms\":2") != std::string::npos && proposals != 0U,
          "the selector exercises the model arm");
    check(automatic.lead_device.widest_step > 1U && serial.lead_device.widest_step <= 1U,
          "a verify window runs as ONE forward of k rows on the lead rank (ids and bits equal the serial steps)");
    check(selected.speculation.find(" | lookup passes ") != std::string::npos &&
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
                reply.scores[i].assign(strix::ernie::draft_data::dims::vocab, -100.0F);
                reply.scores[i][top] = 0.5F;
                reply.scores[i][(top + 1U) % 97U] = -0.25F;
            }
        }
    }
};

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

void served_concurrency() {
    namespace sv = strix::serve;
    using Slots = pr::LocalSlots<CohortDevice>;
    constexpr std::uint32_t context = 128U;
    const auto run = [&](const pr::Settings& settings, std::uint32_t concurrency, std::uint32_t first, std::uint32_t count) {
        CohortDevice device(concurrency);
        sv::FixedKvCohort<Slots> backend(std::make_unique<Slots>(device, settings, concurrency),
                                        context, pr::kServeRows, concurrency);
        auto config = pr::cohort_config(context, "off", 0U);
        config.prompt_group.max_members = concurrency;
        sv::CohortDecoder decoder(backend, config);
        for (std::uint32_t id = first; id < first + count; ++id) {
            sv::CohortRequest request;
            request.id = id;
            request.prompt = {3U + id, 19U + id, 5U, 7U + id};
            request.max_tokens = 11U;
            request.reuse = request.retain = false;
            request.traits = {id % 2U};
            if (id % 2U) {
                request.sampling.temperature = 0.75;
                request.sampling.seed = 155U + id;
            }
            decoder.submit(std::move(request));
        }
        decoder.run();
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
        for (const auto concurrency : {1U, 2U, 4U, 8U, 16U}) {
            const auto grouped = run(settings, concurrency, 1U, concurrency);
            for (const auto& result : grouped) {
                const auto solo = run(settings, 1U, static_cast<std::uint32_t>(result.id), 1U);
                check(result.error.empty() && result.ids == solo.at(0U).ids && result.ids.size() == 11U,
                      "scheduler output matches every solo request including seeded sampling");
            }
        }
    }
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
    check(d.product.profile == strix::profile::Name::fast && !d.decoded_tile && !d.greedy_id_only &&
          d.draft_depth == pr::kVerifyRows - 1U, "FAST defaults");
    check(parse({"--profile", "exact"}).product.profile == strix::profile::Name::standard, "explicit EXACT");
    const auto fast = parse({"--profile=fast"});
    check(!fast.decoded_tile && fast.product.find("decoded_tile")->status == strix::profile::Status::pending,
          "FAST leaves an unqualified candidate off");
    const auto sweep = parse({"--profile", "fast", "--decoded-tile", "1", "--expert-grouping", "0"});
    check(sweep.decoded_tile && !sweep.expert_grouping, "explicit FAST candidate with grouped experts off");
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
             {"--greedy-id-only", "yes"}, {"--profile", "fast", "--profile", "exact"}}) {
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
}  // namespace

int main() {
    try {
        greedy_and_reset();
        interleaved_cohort(false);
        interleaved_cohort(true);
        interleaved_cohort(false, true);
        stop_context_cancel();
        windowed_prompt();
        windows_and_identity();
        sampled();
        verify_rollback();
        verify_scores_and_live();
        greedy_verify_wire_identity();
        missing_model_arm();
        default_arms_identity();
        draft_frontier();
        options();
        served_local_groups();
        served_concurrency();
    } catch (const std::exception& e) {
        std::cerr << "FAIL: exception " << e.what() << '\n';
        return 1;
    }
    if (failures) return 1;
    std::cout << "ernie_pair_session_tests PASS\n";
    return 0;
}
