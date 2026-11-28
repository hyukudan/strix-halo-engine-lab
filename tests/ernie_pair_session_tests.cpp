// ERNIE pair session protocol (include/strix/ernie/pair_session.hpp), host only: a fake device on each rank and an in-memory
// byte link. Checks greedy ids through the lead / follow loops, the per-request position reset, stop / length / context /
// cancel finishes, the sampled path (the follower returns the whole vocabulary row in frames, the lead decides), the
// refusal of a prompt at the context limit, the prompt windows of the shared layer pipeline, and the single option parser /
// resolver.
#include "strix/ernie/pair_session.hpp"

#include <condition_variable>
#include <cstring>
#include <deque>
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
};
class MemLink {
    std::shared_ptr<Channel> out_, in_;
public:
    MemLink(std::shared_ptr<Channel> out, std::shared_ptr<Channel> in) : out_(std::move(out)), in_(std::move(in)) {}
    void send(std::span<const std::byte> message) {
        {
            const std::lock_guard lock(out_->m);
            out_->bytes.insert(out_->bytes.end(), message.begin(), message.end());
        }
        out_->cv.notify_all();
    }
    void receive(std::span<std::byte> message) {
        std::unique_lock lock(in_->m);
        in_->cv.wait(lock, [&] { return in_->bytes.size() >= message.size(); });
        for (auto& b : message) { b = in_->bytes.front(); in_->bytes.pop_front(); }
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
    void reset() { ++resets; }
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
    unsigned resets = 0, heads = 0;
    std::vector<unsigned> positions;   // window starts of the prompt, then the position of each decode row
    std::vector<float> in_rows, last_logits;
    std::vector<std::uint32_t> prompt_seen;
    void reset() { ++resets; }
    std::shared_ptr<strix::pair::PipeStaging> make_staging(std::size_t) { return nullptr; }
    void peak(std::uint32_t id, unsigned pos, std::vector<float>& logits) {
        logits.assign(kVocab, 0.0F);
        const auto best = model_next(id, pos);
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
        positions.push_back(h.position);
        ++heads;
        const auto last = std::size_t{h.rows - 1U} * pr::kFlatFloats;
        peak(static_cast<std::uint32_t>(seam[last]), static_cast<unsigned>(seam[last + 1U]), logits);
    }
};

struct Pair {
    std::shared_ptr<Channel> a = std::make_shared<Channel>(), b = std::make_shared<Channel>();
    MemLink lead{a, b}, follower{b, a};
    LeadDevice lead_device;
    FollowDevice follow_device;
    std::uint64_t served = 0;
    std::thread thread{[this] { served = pr::follow(follow_device, follower); }};
    ~Pair() { if (thread.joinable()) { pr::lead_done(lead); thread.join(); } }
    void finish() { pr::lead_done(lead); thread.join(); }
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
    auto r = pr::lead_generate(p.lead_device, p.lead, request);
    check(r.finish == "stop" && r.generated == 3 && ids == three, "stop token published and ends the request");
    // cancelled after two ids
    ids.clear();
    request.stops = {};
    request.publish = [&](std::span<const std::uint32_t> t) { ids.insert(ids.end(), t.begin(), t.end()); return ids.size() < 2; };
    r = pr::lead_generate(p.lead_device, p.lead, request);
    check(r.finish == "cancelled" && r.generated == 2, "cancel ends after the refusing publish");
    // Cancel from the prompt's first pick before there is any decode seam row.
    ids.clear();
    request.publish = [&](std::span<const std::uint32_t> t) { ids.assign(t.begin(), t.end()); return false; };
    r = pr::lead_generate(p.lead_device, p.lead, request);
    check(r.finish == "cancelled" && r.generated == 1 && ids.front() == three.front(),
          "cancel from the prefill pick");
    // the reply is cut at the context limit (the request's --ctx)
    request.context = 127U;
    std::vector<std::uint32_t> big(100, 5);
    request.prompt = big;
    request.max_tokens = 60;
    request.publish = [&](std::span<const std::uint32_t>) { return true; };
    r = pr::lead_generate(p.lead_device, p.lead, request);
    check(r.finish == "context" && r.generated == 127U - 100U, "reply cut at the context limit");
    // a prompt at the limit, an empty prompt and a zero reply are refused with no traffic
    const auto steps_before = p.follow_device.positions.size();
    big.assign(127U, 5);
    request.prompt = big;
    r = pr::lead_generate(p.lead_device, p.lead, request);
    check(r.finish == "context" && r.generated == 0, "prompt at the limit refused");
    request.prompt = {};
    r = pr::lead_generate(p.lead_device, p.lead, request);
    check(r.finish == "context" && r.generated == 0, "empty prompt refused");
    request.prompt = prompt;
    request.max_tokens = 0;
    r = pr::lead_generate(p.lead_device, p.lead, request);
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
    const auto r = pr::lead_generate(p.lead_device, p.lead, request);
    p.finish();
    check(r.generated == 3 && width == kVocab, "the whole vocabulary row reached the lead");
    const auto first = model_next(9U, 2U) + 1U;
    const auto second = model_next(first, 3U) + 1U;
    const auto third = model_next(second, 4U) + 1U;
    check(ids == std::vector<std::uint32_t>{first, second, third}, "each sampled token was fed to the next decode row");
    check(positions == std::vector<std::uint64_t>({3, 4, 5}), "sampler positions are the decided token's absolute position");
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
    check(parse({"--prefill-window", "1024"}).window == 1024U, "prefill window parsed");
    check(d.rank == 2 && d.port == pr::kDefaultPort && d.context == pr::kContextLimit && !d.context_given, "defaults live in Settings");
    for (const auto& bad : std::vector<std::vector<std::string>>{{"--rank", "2"}, {"--rank", "x"}, {"--rank", "-1"}, {"--ctx", "1048577"}, {"--ctx", "1"},
                                                                  {"--ctx", "0"}, {"--prefill-window", "0"}, {"--prefill-window", "100"}, {"--prefill-window", "8320"}, {"--port", "0"}, {"--port", "70000"}, {"--model"}}) {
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
        options();
    } catch (const std::exception& e) {
        std::cerr << "FAIL: exception " << e.what() << '\n';
        return 1;
    }
    if (failures) return 1;
    std::cout << "ernie_pair_session_tests PASS\n";
    return 0;
}
