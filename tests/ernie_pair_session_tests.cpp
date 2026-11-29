// ERNIE pair session protocol (include/strix/ernie/pair_session.hpp), host only: a fake device on each rank and an in-memory
// byte link. Checks greedy ids through the lead / follow loops, the per-request position reset, stop / length / context /
// cancel finishes, the sampled path (the follower returns the whole vocabulary row in frames, the lead decides), the
// refusal of a prompt at the context limit, the prompt windows of the shared layer pipeline, and the single option parser /
// resolver.
#include "strix/ernie/pair_speculation.hpp"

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
    std::span<const float> lead_rows(std::span<const std::uint32_t> ids, const pr::StepInfo& info) {
        seam.assign(std::size_t{info.rows} * pr::kFlatFloats, 0.0F);
        for (unsigned r = 0; r < info.rows; ++r) {
            seam[std::size_t{r} * pr::kFlatFloats] = static_cast<float>(ids[r]);
            seam[std::size_t{r} * pr::kFlatFloats + 1U] = static_cast<float>(info.position + r);
        }
        return seam;
    }
};
struct FollowDevice {
    explicit FollowDevice(std::uint32_t repeat = 0U) : period(repeat) {}
    std::uint32_t period;
    unsigned resets = 0, heads = 0;
    std::vector<unsigned> positions;   // window starts of the prompt, then the position of each decode row
    std::vector<unsigned> rewinds;
    std::vector<float> in_rows, last_logits;
    std::vector<std::uint32_t> prompt_seen;
    std::vector<std::uint32_t> state, last_state;
    std::vector<std::uint64_t> row_hashes, last_hashes;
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
    void follow_rows(const pr::StepInfo& h, std::span<const float> seam, std::vector<float>& logits) {
        check(seam.size() >= std::size_t{h.rows} * pr::kFlatFloats, "one seam row per step row");
        std::vector<float> row;
        logits.clear();
        for (unsigned r = 0; r < h.rows; ++r) {  // a verify window in one call: logits of every row, rows in order
            positions.push_back(h.position + r);
            ++heads;
            const auto at = std::size_t{r} * pr::kFlatFloats;
            const auto id = static_cast<std::uint32_t>(seam[at]);
            check(static_cast<unsigned>(seam[at + 1U]) == h.position + r, "seam row r is position + r");
            peak(id, h.position + r, row);
            if (period) {
                check(state.size() == h.position + r, "verify rows follow the state frontier");
                state.push_back(id);
                row_hashes.push_back(logit_hash(row));
            }
            logits.insert(logits.end(), row.begin(), row.end());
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
    explicit Pair(pr::FollowerDraft draft = {}, std::uint32_t period = 0U)
        : follow_device(period), thread([this, draft = std::move(draft)] {
              try {
                  served = pr::follow(follow_device, follower, draft);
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
    void finish() {
        pr::lead_done(lead);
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
    constexpr std::uint64_t last = er::draft_data::speculation::context_positions - er::dspark_declaration.block;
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

void options() {
    const auto parse = [](std::vector<std::string> args) {
        pr::Settings s;
        for (std::size_t i = 0; i < args.size(); ++i)
            if (!pr::take_pair_option(args, i, s)) throw std::invalid_argument("unknown " + args[i]);
        return s;
    };
    const auto s = parse({"--rank", "1", "--model", "/m", "--port", "5000", "--ctx", "100"});
    check(s.rank == 1 && s.model == "/m" && s.port == 5000 && s.context == 100 && s.context_given, "parse");
    const auto d = parse({});
    check(d.window == pr::kDefaultWindow, "default prompt window");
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
        stop_context_cancel();
        windowed_prompt();
        windows_and_identity();
        sampled();
        verify_rollback();
        missing_model_arm();
        default_arms_identity();
        draft_frontier();
        options();
    } catch (const std::exception& e) {
        std::cerr << "FAIL: exception " << e.what() << '\n';
        return 1;
    }
    if (failures) return 1;
    std::cout << "ernie_pair_session_tests PASS\n";
    return 0;
}
