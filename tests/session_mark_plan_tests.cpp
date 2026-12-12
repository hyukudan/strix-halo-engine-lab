// Shared prompt-state mark plan (include/strix/session/mark_plan.hpp):
// 1. without a root it returns exactly the previous CUDA Qwen capture points (reference copied below), exhaustively;
// 2. every plan is ascending, unique, block-aligned, above the restore, at most the end mark; the root mark is
//    strictly inside the root prefix;
// 3. no-model replay: conversations sharing a system + tools prefix, a token-exact checkpoint store with the same
//    restore rule as the CUDA Qwen cache (longest checkpoint whose prefix and boundary token match, at most n - 2);
//    restored tokens per request with and without the root mark.
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <iterator>
#include <limits>
#include <string>
#include <vector>

#include "strix/cuda/qwen_prefix_plan.hpp"
#include "strix/session/mark_plan.hpp"
#include "strix/serve/message_starts.hpp"
#include "strix/serve/prefix_mark_options.hpp"

namespace {

using Marks = std::vector<std::uint64_t>;

void check(bool ok, const std::string& why) {
    if (!ok) throw std::runtime_error(why);
}

// The capture points before the shared plan (include/strix/cuda/qwen_prefix_plan.hpp at c14e1ed1d).
Marks reference_points(std::uint64_t tokens, std::uint32_t block, std::uint64_t restored, std::uint64_t stride) {
    const std::uint64_t limit = tokens >= 2 ? tokens - 2 : 0;
    const auto last = limit / block * block;
    Marks points;
    if (last <= restored) return points;
    if (stride) {
        for (auto p = (restored / stride + 1) * stride; p < last; p += stride) points.push_back(p);
    }
    points.push_back(last);
    return points;
}

strix::session::MarkPlanRequest request(std::uint64_t tokens, std::uint64_t restored, std::uint32_t block,
                                        std::uint64_t stride, std::uint64_t root) {
    strix::session::MarkPlanRequest r;
    r.tokens = tokens;
    r.restored = restored;
    r.block = block;
    r.stride = stride;
    r.root = root;
    r.tail = 2;
    return r;
}

void no_root_equals_reference() {
    for (const std::uint32_t block : {4U, 8U}) {
        for (std::uint64_t stride = 0; stride <= 24; stride += block) {
            for (std::uint64_t tokens = 0; tokens <= 90; ++tokens) {
                for (std::uint64_t restored = 0; restored <= tokens; ++restored) {
                    const auto want = reference_points(tokens, block, restored, stride);
                    check(strix::session::plan_marks(request(tokens, restored, block, stride, 0)) == want,
                          "shared plan without root differs from the previous points");
                    check(strix::cuda::qwen_prefix::capture_points(tokens, block, restored, stride) == want,
                          "CUDA capture_points without root differs from the previous points");
                }
            }
        }
    }
}

void plan_properties() {
    std::uint64_t with_root = 0;
    for (const std::uint32_t block : {4U, 8U}) {
        for (std::uint64_t stride = 0; stride <= 24; stride += block) {
            for (std::uint64_t tokens = 0; tokens <= 70; ++tokens) {
                for (std::uint64_t restored = 0; restored <= tokens; ++restored) {
                    const auto base = reference_points(tokens, block, restored, stride);
                    for (std::uint64_t root = 0; root <= tokens + 2; ++root) {
                        const auto marks = strix::session::plan_marks(request(tokens, restored, block, stride, root));
                        check(std::is_sorted(marks.begin(), marks.end()) &&
                                  std::adjacent_find(marks.begin(), marks.end()) == marks.end(), "marks not ascending/unique");
                        for (const auto m : marks)
                            check(m % block == 0 && m > restored && m + 2 <= tokens, "mark not aligned / above restore / within limit");
                        // the plan is the previous points plus at most the root mark
                        Marks extra;
                        std::set_difference(marks.begin(), marks.end(), base.begin(), base.end(), std::back_inserter(extra));
                        check(std::includes(marks.begin(), marks.end(), base.begin(), base.end()), "a previous point was dropped");
                        check(extra.size() <= 1, "more than one extra mark");
                        const auto rm = strix::session::root_mark(root, tokens, block, 2);
                        if (!extra.empty()) {
                            ++with_root;
                            check(extra[0] == rm && rm < root, "extra mark is not the root mark strictly inside the root");
                        }
                        if (rm > restored && !base.empty()) check(std::binary_search(marks.begin(), marks.end(), rm), "root mark missing");
                    }
                }
            }
        }
    }
    check(with_root > 0, "no plan used a root mark");
    check(strix::session::root_mark(6000, 9000, 256, 2) == 5888, "root 6000 / block 256");
    check(strix::session::root_mark(6144, 9000, 256, 2) == 5888, "aligned root stays strictly inside");
    check(strix::session::root_mark(6000, 5000, 256, 2) == 4864, "root clipped to the restore limit");
    check(strix::session::root_mark(0, 9000, 256, 2) == 0 && strix::session::root_mark(200, 9000, 256, 2) == 0, "no root");
    bool threw = false;
    try { (void)strix::session::plan_marks(request(40, 0, 0, 0, 0)); } catch (const std::invalid_argument&) { threw = true; }
    check(threw, "block 0 accepted");
    threw = false;
    try { (void)strix::session::plan_marks(request(40, 0, 4, 6, 0)); } catch (const std::invalid_argument&) { threw = true; }
    check(threw, "stride not a multiple of block accepted");
}

// Token-exact checkpoint store with the CUDA Qwen restore rule.
struct Store {
    struct Checkpoint {
        std::vector<std::uint32_t> prefix;  // tokens [0, p)
        std::uint32_t boundary = 0;         // token p (recorded by checkpoints with a draft head)
    };
    std::vector<Checkpoint> checkpoints;

    std::uint64_t restore(const std::vector<std::uint32_t>& prompt) const {
        const auto limit = strix::session::mark_limit(prompt.size(), 2);
        std::uint64_t best = 0;
        for (const auto& c : checkpoints) {
            const auto p = c.prefix.size();
            if (p <= best || p > limit || prompt[p] != c.boundary) continue;
            if (std::equal(c.prefix.begin(), c.prefix.end(), prompt.begin())) best = p;
        }
        return best;
    }
    void capture(const std::vector<std::uint32_t>& prompt, std::uint64_t p) {
        for (const auto& c : checkpoints)
            if (c.prefix.size() == p && std::equal(c.prefix.begin(), c.prefix.end(), prompt.begin())) return;
        Checkpoint c;
        c.prefix.assign(prompt.begin(), prompt.begin() + static_cast<std::ptrdiff_t>(p));
        c.boundary = prompt[p];
        checkpoints.push_back(std::move(c));
    }
};

struct ReplayResult {
    std::uint64_t prompt_tokens = 0, restored_tokens = 0, first_turn_restored = 0, marks = 0;
};

// `conversations` conversations, `turns` turns each, all starting with the same `system` tokens; the turns of all
// conversations interleave (agent sub-sessions). User and reply ids are private to each conversation.
ReplayResult replay(bool root_on, std::uint64_t system, std::uint32_t conversations, std::uint32_t turns,
                    std::vector<std::uint64_t>* per_request = nullptr) {
    constexpr std::uint32_t block = 256;
    constexpr std::uint64_t stride = 16384, user = 1500, reply = 800;
    Store store;
    ReplayResult out;
    std::vector<std::vector<std::uint32_t>> history(conversations);
    std::uint32_t next_id = 1000000;
    for (auto& h : history)
        for (std::uint64_t i = 0; i < system; ++i) h.push_back(static_cast<std::uint32_t>(i + 1));
    for (std::uint32_t t = 0; t < turns; ++t) {
        for (std::uint32_t c = 0; c < conversations; ++c) {
            auto& h = history[c];
            for (std::uint64_t i = 0; i < user; ++i) h.push_back(next_id++);
            auto prompt = h;
            prompt.push_back(7);  // generation prompt tokens: assistant header
            prompt.push_back(8);
            const auto restored = store.restore(prompt);
            const auto marks = strix::session::plan_marks(request(prompt.size(), restored, block, stride, root_on ? system : 0));
            for (const auto m : marks) store.capture(prompt, m);
            out.prompt_tokens += prompt.size();
            out.restored_tokens += restored;
            out.marks += marks.size();
            if (t == 0) out.first_turn_restored += restored;
            if (per_request) per_request->push_back(restored);
            h.push_back(7);
            h.push_back(8);
            for (std::uint64_t i = 0; i < reply; ++i) h.push_back(next_id++);
        }
    }
    return out;
}

void sibling_replay() {
    for (const std::uint64_t system : {6000ULL, 20000ULL}) {
        std::vector<std::uint64_t> off_requests, on_requests;
        const auto off = replay(false, system, 4, 3, &off_requests);
        const auto on = replay(true, system, 4, 3, &on_requests);
        for (std::size_t i = 0; i < off_requests.size(); ++i)
            check(on_requests[i] >= off_requests[i], "the root mark restored fewer tokens for some request");
        // first turns of conversations 2..4 restore the root: (S - 1) rounded down to 256
        const auto root = strix::session::root_mark(system, system + 1502, 256, 2);
        check(on.first_turn_restored == 3 * root, "siblings did not resume at the root mark");
        std::printf("mark-plan replay: system=%llu conversations=4 turns=3 prompt_tokens=%llu restored root_off=%llu "
                    "root_on=%llu (re-read %llu -> %llu, first turns %llu -> %llu) marks %llu -> %llu\n",
                    static_cast<unsigned long long>(system), static_cast<unsigned long long>(on.prompt_tokens),
                    static_cast<unsigned long long>(off.restored_tokens), static_cast<unsigned long long>(on.restored_tokens),
                    static_cast<unsigned long long>(off.prompt_tokens - off.restored_tokens),
                    static_cast<unsigned long long>(on.prompt_tokens - on.restored_tokens),
                    static_cast<unsigned long long>(off.first_turn_restored),
                    static_cast<unsigned long long>(on.first_turn_restored),
                    static_cast<unsigned long long>(off.marks), static_cast<unsigned long long>(on.marks));
    }
}

void bounded_marks() {
    constexpr std::uint64_t k = 1024;
    auto r = request(165 * k, 0, 256, 16 * k, 12 * k + 1);
    const auto end = 165 * k - 256;
    const std::array<std::uint64_t, 4> joiners{96 * k, 96 * k, 0, end + 256};
    r.joiners = joiners;
    r.max_intermediate = 0;
    check(strix::session::plan_marks(r) == Marks{12 * k, 96 * k, end}, "165K limit 0: root, joiner and end");
    r.max_intermediate = 2;
    check(strix::session::plan_marks(r) == Marks{12 * k, 64 * k, 96 * k, 128 * k, end},
          "165K limit 2: deepest distinct ladder rungs plus mandatory cuts");
    r.restored = 64 * k;
    check(strix::session::plan_marks(r) == Marks{96 * k, 128 * k, end}, "restored rungs cannot consume slots");
    r.joiners = {}; // the waiter cancelled before capture
    check(strix::session::plan_marks(r) == Marks{128 * k, end}, "cancelled joiner no longer requires a mark");
    r = request(std::numeric_limits<std::uint64_t>::max(), 0, 1, std::uint64_t{1} << 63, 0);
    const auto huge = r.tokens - r.tail;
    check(strix::session::plan_marks(r) == Marks{r.stride, huge}, "grid iteration handles the last uint64 rung");
    r.max_intermediate = 2;
    check(strix::session::plan_marks(r) == Marks{r.stride, huge}, "bounded ladder cannot overflow");
}

void message_rewind() {
    using strix::serve::message_start;
    const strix::serve::MessageStartIdentity identity{"fixture-v1", "conversation"};
    const auto encode = [](std::string_view text) {
        std::vector<std::uint32_t> ids;
        for (std::size_t i = 0; i < text.size(); ++i) {
            if (text.substr(i).starts_with("ab")) { ids.push_back(1000); ++i; }
            else if (i == 0 && text.substr(i).starts_with("xy")) { ids.push_back(2000); ++i; }
            else ids.push_back(static_cast<unsigned char>(text[i]));
        }
        return ids;
    };
    check(!message_start("!ab!", encode("!ab!"), "!a", identity, identity, encode), "token straddles the byte edge");
    check(!message_start("!xy!", encode("!xy!"), "!", identity, identity, encode), "independent suffix changes IDs");
    check(!message_start("!xy!", encode("!xy!"), "#", identity, identity, encode), "prefix bytes differ");
    const std::string_view text = "rootheld|ask A|reply A|ask B|";
    const auto prompt = encode(text);
    const auto cut = message_start(text, prompt, "rootheld", identity, identity, encode);
    check(cut == 8, "independent halves match an exact aligned cut");
    check(!message_start(text, prompt, "rootheld", identity, {"fixture-v2", "conversation"}, encode), "template mismatch");
    check(!message_start(text, prompt, "rootheld", identity, {"fixture-v1", "other"}, encode), "salt mismatch");
    auto r = request(prompt.size(), 0, 4, 4, 0);
    const std::array<std::uint32_t, 1> starts{*cut};
    r.message_starts = starts;
    r.max_intermediate = 1;
    const auto marks = strix::session::plan_marks(r);
    check(marks == Marks{8, 24}, "message rewind shares the intermediate cap");
    Store store;
    for (const auto p : marks) store.capture(prompt, p);
    const auto rotated = encode("rootheld|ask B|reply B|ask C|");
    check(store.restore(rotated) == 8, "rotating the window restores the common committed rows");
    const auto changed_edge = encode("rootheld!ask B|reply B|ask C|");
    check(store.restore(changed_edge) == 0, "changed lookahead token refuses restore");
    const auto moved = encode("held|ask B|reply B|ask C|");
    check(store.restore(moved) == 0, "rotating the leading bytes does not rebase a cached snapshot");
}

void guarded_replay() {
    using strix::session::plan_marks;
    constexpr std::uint64_t block = 2048U, last = 6U * block;
    auto r = request(last + 64U, 0U, block, 2U * block, 0U);
    r.tail = 1U;
    r.max_intermediate = 1U;
    const auto incumbent = plan_marks(r);
    check(incumbent == Marks{4U * block, last}, "incumbent ladder changed");
    const std::array<std::uint32_t, 6U> seams{10003U, 12289U, 10004U, 10003U, 0U, UINT32_MAX};
    r.message_starts = seams;
    r.replay_tail = 64U;
    const auto guarded = plan_marks(r);
    check(guarded == Marks{5U * block, last}, "lookahead on the first rewritten token is unsafe");
    std::vector<std::uint32_t> prompt(r.tokens, 1U);
    Store old, current;
    for (const auto p : incumbent) old.capture(prompt, p);
    for (const auto p : guarded) current.capture(prompt, p);
    check(old.restore(prompt) == last && current.restore(prompt) == last, "guard displaced the deepest endpoint");
    prompt[last] = 2U;
    check(old.restore(prompt) == 4U * block && current.restore(prompt) == 5U * block,
          "guard must recover more of a rewritten prompt at the same mark count");
    prompt[5U * block] = 2U;
    check(current.restore(prompt) == 0U, "guard relaxed the exact boundary-token comparison");

    r.stride = 0U;
    r.max_intermediate = 2U;
    check(plan_marks(r) == Marks{4U * block, 5U * block, last}, "verified seams snap back and deduplicate");
    r.restored = 4U * block;
    check(plan_marks(r) == guarded, "no replay below the restored frontier");
    r.restored = 0U;
    r.replay_grid = 2U * block;
    check(plan_marks(r) == Marks{4U * block, last}, "narrower capture schedule admitted a new chunk boundary");
    r.replay_grid = 0U;
    r.max_intermediate = 0U;
    check(plan_marks(r) == Marks{last}, "zero budget must keep only required marks");
    r.max_intermediate.reset();
    check(plan_marks(r) == Marks{last}, "unbounded policy changed");
    r.max_intermediate = 1U;
    r.replay_tail = UINT64_MAX;
    check(plan_marks(r) == Marks{last}, "a short prompt underflowed");
    r.replay_grid = block + 1U;
    bool threw = false;
    try { (void)plan_marks(r); } catch (const std::invalid_argument&) { threw = true; }
    check(threw, "invalid replay grid admitted");
    r = request(UINT64_MAX, 0U, 1U, 0U, 0U);
    r.max_intermediate = 1U;
    r.replay_tail = 64U;
    check(plan_marks(r) == Marks{UINT64_MAX - 65U, UINT64_MAX - 2U}, "overflow at the last frontier");

    // Compare with a direct search over the two match contracts, with and without a lookahead token.
    for (unsigned n = 0U; n <= 63U; ++n)
        for (unsigned tail = 1U; tail <= 68U; ++tail)
            for (const unsigned step : {4U, 8U, 12U})
                for (const unsigned restored : {0U, 4U, 20U})
                    for (const unsigned lookahead : {0U, 1U}) {
                        r = request(n, restored, 4U, 0U, 0U);
                        r.max_intermediate = 1U;
                        r.replay_tail = tail;
                        r.replay_grid = step;
                        r.replay_lookahead = lookahead != 0U;
                        Marks want;
                        const auto end = n > 2U ? (n - 2U) / 4U * 4U : 0U;
                        unsigned best = 0U;
                        for (auto p = step; p < n; p += step)
                            if (p > restored && p < end && p + tail + lookahead <= n) best = p;
                        // A coincident guard and endpoint require just the endpoint.
                        if (best && !(end % step == 0U && end + tail + lookahead <= n)) want.push_back(best);
                        if (end > restored) want.push_back(end);
                        check(plan_marks(r) == want, "guard differs from exhaustive search");
                    }
}

void rendering_budget() {
    using strix::serve::verified_message_starts;
    using Cuts = std::vector<std::uint32_t>;
    const std::array<std::optional<std::uint32_t>, 6U> cuts{{{}, 19U, 16U, 16U, 8U, 4U}};
    std::size_t next = 0U;
    const auto render = [&] { return cuts.at(next++); };
    check(verified_message_starts(7U, 2U, 4U, false, render) == Cuts{8U, 16U} && next == 5U,
          "off must retain the old aligned search");
    next = 0U;
    check(verified_message_starts(7U, 2U, 4U, true, render) == Cuts{19U} && next == 2U,
          "guarded search did not cap template work or dropped a verified seam");
    next = 0U;
    check(verified_message_starts(7U, 0U, 4U, true, render).empty() &&
          verified_message_starts(7U, 1U, 0U, true, render).empty() &&
          verified_message_starts(1U, 1U, 4U, true, render).empty() && !next,
          "inactive plans need no partial renderings");
}

void capture_schedule() {
    using strix::cuda::qwen_prefix::capture_points;
    const std::array<std::uint32_t, 4U> seams{19U, 28U, 39U, 66U};
    for (unsigned n = 0U; n <= 128U; ++n)
        for (const auto stride : {0U, 4U, 8U, 20U, 48U})
            for (const auto start : {0U, 4U, 16U, 68U})
                for (const auto guard : {1U, 8U, 64U, 500U}) {
                    const auto grid = capture_points(n, 4U, start, stride, 31U);
                    const auto selected = capture_points(n, 4U, start, stride, 31U, 2U, seams, guard);
                    check(std::includes(grid.begin(), grid.end(), selected.begin(), selected.end()),
                          "guard introduced a prefill stop");
                    check(grid.empty() || (!selected.empty() && selected.back() == grid.back()),
                          "guard displaced the original endpoint");
                    check(selected.size() <= 4U, "guard exceeded root, end and intermediate budget");
                }
    check(capture_points(64U, 4U, 0U, 8U, 0U, 1U, {}, 8U) == Marks{48U, 60U},
          "the latest existing stop strictly before the mutable suffix");
    check(capture_points(64U, 4U, 0U, 8U, 0U, 1U, {}, 8U, false) == Marks{56U, 60U},
          "the latest existing stop covering just the stable rows");
}

void option_parsing() {
    using strix::serve::parse_prefix_intermediate_limit;
    check(parse_prefix_intermediate_limit("0") == 0 && parse_prefix_intermediate_limit("2") == 2, "zero is an explicit limit");
    for (const auto bad : {"", "-1", "2x", "18446744073709551616"}) {
        bool threw = false;
        try { (void)parse_prefix_intermediate_limit(bad); }
        catch (const std::invalid_argument&) { threw = true; }
        check(threw, "invalid intermediate limit");
    }
}

}  // namespace

int main() {
    try {
        no_root_equals_reference();
        plan_properties();
        sibling_replay();
        bounded_marks();
        message_rewind();
        guarded_replay();
        rendering_budget();
        capture_schedule();
        option_parsing();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "session mark plan tests FAILED: %s\n", e.what());
        return 1;
    }
    std::printf("session mark plan tests passed\n");
    return 0;
}
