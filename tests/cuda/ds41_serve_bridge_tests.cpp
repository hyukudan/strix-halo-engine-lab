#include "strix/deepseek41/serve/cuda_batch_forward.hpp"
#include "strix/env_flags.hpp"
#include "strix/serve/engine.hpp"
#include "strix/serve/cohort_burst_scheduler.hpp"
#include "strix/serve/bpe_tokenizer.hpp"
#include <cstdlib>
#include <iostream>
#include <thread>

namespace sv = strix::serve;
using Bridge = strix::deepseek41::serve::CudaBatchForward;
static void check(bool condition) {
    if (!condition) throw std::runtime_error("CUDA bridge contract failed");
}
std::shared_ptr<const sv::BpeTokenizer> byte_tokenizer() {  // bytes, no merges: one token per byte; the chat specials
    std::vector<std::string> tokens;
    std::vector<std::int32_t> types;
    int extra = 0;
    for (int b = 0; b < 256; ++b) {
        int cp = b;
        const bool direct = (b >= '!' && b <= '~') || (b >= 0xA1 && b <= 0xAC) || (b >= 0xAE && b <= 0xFF);
        if (!direct) cp = 256 + extra++;
        std::string s;
        if (cp < 0x80) s.push_back(static_cast<char>(cp));
        else { s.push_back(static_cast<char>(0xC0 | (cp >> 6))); s.push_back(static_cast<char>(0x80 | (cp & 0x3F))); }
        tokens.push_back(s);
        types.push_back(1);
    }
    for (const char* special : {"<|endoftext|>", "<|im_start|>", "<|im_end|>"}) { tokens.push_back(special); types.push_back(3); }
    for (const char* special : {"<tool_call>", "</tool_call>", "<think>", "</think>"}) { tokens.push_back(special); types.push_back(4); }
    return sv::BpeTokenizer::from_parts(std::move(tokens), std::move(types), {}, "qwen35");
}

// Deterministic next-id function. The next input must match the preceding
// committed output, including after a wrong draft and after slot reuse.
static void test_draft_batch() {
    Bridge bridge;
    bridge.slots = 8;
    unsigned calls = 0, singles = 0;
    bridge.draft_batch = [&](std::span<const Bridge::DraftRequest> requests) {
        ++calls;
        std::vector<Bridge::Draft> out;
        for (auto r : requests) {
            check(r.token == 100U + r.sequence && r.depth == 1U + r.sequence % 2U);
            auto& d = out.emplace_back();
            for (unsigned j = 0; j <= r.depth; ++j) d.tokens[j] = r.token + j;
        }
        return out;
    };
    bridge.draft = [&](unsigned, unsigned, unsigned, auto&, auto&) { ++singles; };
    for (unsigned width : {4U, 8U}) {
        std::vector<sv::CohortProposal> lanes;
        for (unsigned i = width; i; --i) {
            auto& p = lanes.emplace_back();
            p.lane = i - 1U;
            p.pending = 100U + p.lane;
            p.room = 1U + p.lane % 2U;
        }
        bridge.propose_round(lanes);
        std::vector<unsigned> ids;
        std::vector<double> prob;
        for (auto p : lanes) {
            bridge.propose(p, ids, prob);
            check(ids.size() == p.room && ids.back() == p.pending + p.room);
            check(prob.size() == p.room && prob.front() == 0.5);
        }
        bridge.propose(lanes.front(), ids, prob);
    }
    check(calls == 2 && singles == 2);
}

static void test_lookup_and_chain_arms() {
    // DS41-2: CudaBatchForward enables context_draft by default (when STRIX_MTP != 0) and wires lane_chain_arms().
    // 1. Lookup-only (draft == nullptr): a repeating pattern in the prompt produces lookup drafts and accepted tokens.
    {
        Bridge b;
        b.slots = 1;
        b.rows = 6;
        b.chunk = 8;
        const std::vector<unsigned> pattern = {10, 11, 12, 13, 14, 15, 16, 17};
        std::size_t pos = 0;
        b.ingest = [&](unsigned, Bridge::Ids ids, bool first, Bridge::Ids, bool) {
            if (first) pos = 0;
            pos += ids.size();
            return pattern[pos % pattern.size()];
        };
        b.forward = [&](std::span<const Bridge::Group> groups, Bridge::Ids ids, std::span<unsigned> top) {
            check(groups.size() == 1U);
            for (unsigned j = 0; j < groups[0].rows; ++j) {
                check(ids[j] == pattern[(pos + j) % pattern.size()]);
                top[j] = pattern[(pos + j + 1U) % pattern.size()];
            }
        };
        b.keep = [&](Bridge::Ids kept) { pos += kept[0]; };

        sv::GenerationQueue q;
        sv::GenerationJob job;
        for (unsigned rep = 0; rep < 3; ++rep) job.prompt.insert(job.prompt.end(), pattern.begin(), pattern.end());
        job.max_tokens = 24;
        auto ticket = q.submit(std::move(job));
        std::thread worker([&] { b.run(q); });
        std::vector<unsigned> out;
        bool done = false;
        while (!done) {
            auto part = ticket->wait(std::chrono::seconds(2), done);
            out.insert(out.end(), part.begin(), part.end());
        }
        q.shutdown();
        worker.join();
        check(ticket->error().empty() && out.size() == 24U);
        for (std::size_t i = 0; i < out.size(); ++i) check(out[i] == pattern[i % pattern.size()]);
        check(ticket->stats().proposed > 0U && ticket->stats().accepted > 0U);
    }
    // 2. With draft bound: lane_chain_arms() exposes both dspark and lookup arms.
    {
        Bridge b;
        b.slots = 1;
        b.rows = 6;
        b.chunk = 8;
        unsigned next = 0;
        b.ingest = [&](unsigned, Bridge::Ids ids, bool, Bridge::Ids, bool) { return next = ids.back() + 1U; };
        b.forward = [&](std::span<const Bridge::Group> groups, Bridge::Ids ids, std::span<unsigned> top) {
            for (unsigned j = 0; j < groups[0].rows; ++j) top[j] = ids[j] + 1U;
        };
        b.keep = [&](Bridge::Ids kept) { next += kept[0]; };
        b.draft = [&](unsigned, unsigned anchor, unsigned room, auto& ids, auto& probs) {
            for (unsigned j = 1; j <= room; ++j) { ids.push_back(anchor + j); probs.push_back(0.95); }
        };
        bool saw_arms = false;
        sv::GenerationQueue q;
        sv::GenerationJob job;
        job.prompt = {1, 2, 3, 4, 1, 2, 3, 4};
        job.max_tokens = 6;
        auto ticket = q.submit(std::move(job));
        std::thread worker([&] {
            b.run(q, [&] {
                const auto arms = b.lane_chain_arms(0U, 5U, 8U);
                saw_arms = arms.size() == 2U && arms[0].name == "dspark" && arms[1].name == "lookup";
            });
        });
        bool done = false;
        while (!done) (void)ticket->wait(std::chrono::seconds(2), done);
        q.shutdown();
        worker.join();
        check(saw_arms && ticket->error().empty());

        // 3. Re-running the same bridge with no_spec = true clears stale lanes_binding and disables BOTH DSpark and lookup.
        unsigned draft_calls = 0;
        b.no_spec = true;
        b.draft = [&](unsigned, unsigned anchor, unsigned room, auto& ids, auto& probs) {
            ++draft_calls;
            for (unsigned j = 1; j <= room; ++j) { ids.push_back(anchor + j); probs.push_back(0.95); }
        };
        check(!b.device_drafts() && !b.proposes_in_round());
        bool cleared_arms = false;
        sv::GenerationQueue q2;
        sv::GenerationJob job2;
        const std::vector<unsigned> pattern = {10, 11, 12, 13, 14, 15, 16, 17};
        for (unsigned rep = 0; rep < 3; ++rep) job2.prompt.insert(job2.prompt.end(), pattern.begin(), pattern.end());
        job2.max_tokens = 12;
        auto ticket2 = q2.submit(std::move(job2));
        std::thread worker2([&] {
            b.run(q2, [&] { cleared_arms = b.lane_chain_arms(0U, 5U, 8U).empty(); });
        });
        bool done2 = false;
        while (!done2) (void)ticket2->wait(std::chrono::seconds(2), done2);
        q2.shutdown();
        worker2.join();
        check(cleared_arms && draft_calls == 0U && ticket2->stats().proposed == 0U && ticket2->error().empty());
    }
    // 4. STRIX_MTP=0 disables BOTH DSpark and lookup even when draft is bound and no_spec == false.
    {
        struct ScopedMtpOff {
            std::string prev;
            bool had_prev = false;
            ScopedMtpOff() {
                if (const char* v = strix::envcfg::lookup_unrecorded("STRIX_MTP")) {
                    had_prev = true;
                    prev = v;
                }
#ifdef _WIN32
                _putenv_s("STRIX_MTP", "0");
#else
                setenv("STRIX_MTP", "0", 1);
#endif
            }
            ~ScopedMtpOff() {
#ifdef _WIN32
                _putenv_s("STRIX_MTP", had_prev ? prev.c_str() : "");
#else
                if (had_prev) setenv("STRIX_MTP", prev.c_str(), 1);
                else unsetenv("STRIX_MTP");
#endif
            }
        } mtp_off;

        Bridge b;
        b.slots = 1;
        b.rows = 6;
        b.chunk = 8;
        unsigned next = 0, draft_calls = 0;
        b.ingest = [&](unsigned, Bridge::Ids ids, bool, Bridge::Ids, bool) { return next = ids.back() + 1U; };
        b.forward = [&](std::span<const Bridge::Group> groups, Bridge::Ids ids, std::span<unsigned> top) {
            for (unsigned j = 0; j < groups[0].rows; ++j) top[j] = ids[j] + 1U;
        };
        b.keep = [&](Bridge::Ids kept) { next += kept[0]; };
        b.draft = [&](unsigned, unsigned anchor, unsigned room, auto& ids, auto& probs) {
            ++draft_calls;
            for (unsigned j = 1; j <= room; ++j) { ids.push_back(anchor + j); probs.push_back(0.95); }
        };
        check(!b.device_drafts() && !b.proposes_in_round());
        bool no_arms = false;
        sv::GenerationQueue q;
        sv::GenerationJob job;
        const std::vector<unsigned> pattern = {10, 11, 12, 13, 14, 15, 16, 17};
        for (unsigned rep = 0; rep < 3; ++rep) job.prompt.insert(job.prompt.end(), pattern.begin(), pattern.end());
        job.max_tokens = 12;
        auto ticket = q.submit(std::move(job));
        std::thread worker([&] {
            b.run(q, [&] { no_arms = b.lane_chain_arms(0U, 5U, 8U).empty(); });
        });
        bool done = false;
        while (!done) (void)ticket->wait(std::chrono::seconds(2), done);
        q.shutdown();
        worker.join();
        check(no_arms && draft_calls == 0U && ticket->stats().proposed == 0U && ticket->error().empty());
    }
}

int main(int argc, char**) {
    test_draft_batch();
    test_lookup_and_chain_arms();
    sv::WindowPrice price;
    check(!price.admit(8, 15, true) && price.admit(8, 16, true));
    price.observe(true, 0.1, 16);
    check(!price.admit(8, 16, false));
    price.observe(false, 0.1, 8);
    check(price.admit(8, 16, false));
    Bridge b;
    b.slots = 4;
    b.rows = 16;
    b.chunk = 4;
    std::array<unsigned, 4> next{};
    std::vector<Bridge::Group> staged;
    unsigned width = 0, pieces = 0, drafts = 0;
    b.ingest = [&](unsigned i, Bridge::Ids ids, bool first, Bridge::Ids, bool) {
        if (!first) ++pieces;
        return next[i] = argc > 1 ? 'A' : ids.back() + 1;
    };
    b.forward = [&](std::span<const Bridge::Group> groups, Bridge::Ids ids, std::span<unsigned> top) {
        staged.assign(groups.begin(), groups.end());
        width = std::max(width, unsigned(groups.size()));
        unsigned at = 0;
        for (auto g : groups) {
            check(ids[at] == next[g.lane]);
            for (unsigned j = 0; j < g.rows; ++j, ++at) top[at] = ids[at] + 1;
        }
    };
    b.keep = [&](Bridge::Ids kept) {
        for (unsigned i = 0; i < kept.size(); ++i) next[staged[i].lane] += kept[i];
    };
    if (argc > 1) {
        b.listen(byte_tokenizer(), "127.0.0.1", 0, "test", 1);
        return 0;
    }
    b.draft = [&](unsigned lane, unsigned anchor, unsigned room, auto& ids, auto& probs) {
        check(anchor == next[lane]);
        ++drafts;
        for (unsigned j = 1; j <= room; ++j) {
            ids.push_back(anchor + j + unsigned(j == 2));
            probs.push_back(0.99);
        }
    };
    unsigned batches = 0;
    b.draft_batch = [&](std::span<const Bridge::DraftRequest> requests) {
        ++batches;
        std::vector<Bridge::Draft> result;
        for (auto r : requests) {
            check(r.token == next[r.sequence]);
            auto& d = result.emplace_back();
            for (unsigned j = 0; j <= r.depth; ++j) d.tokens[j] = r.token + j + unsigned(j == 2);
            d.confidence.fill(5.0F);
        }
        return result;
    };
    // Check a fresh packed prompt transaction separately from long tiled prompts.
    b.reset = [&](unsigned lane) { next[lane] = lane + 1; };
    const unsigned a[] = {1, 2, 3}, c[] = {2, 3};
    const sv::CohortPrompt group[] = {{0, a}, {1, c}};
    b.prefill_group(group);
    check(b.prefill_top(0) == 4 && b.prefill_top(1) == 4);
    width = 0;
    // A cached request resumes at a sealed tile and still runs its suffix.
    b.lookup = [](unsigned, Bridge::Ids prompt) { return prompt.front() == 20 ? 4U : 0U; };
    sv::GenerationQueue q;
    std::vector<std::shared_ptr<sv::GenerationTicket>> jobs;
    for (unsigned i = 0; i < 7; ++i) {
        sv::GenerationJob job;
        job.prompt.assign(9, i * 10);
        job.max_tokens = i + 5;
        jobs.push_back(q.submit(std::move(job)));
    }
    std::thread worker([&] { b.run(q); });
    for (unsigned i = 0; i < jobs.size(); ++i) {
        std::vector<unsigned> out;
        bool done = false;
        while (!done) {
            auto part = jobs[i]->wait(std::chrono::seconds(2), done);
            out.insert(out.end(), part.begin(), part.end());
        }
        check(jobs[i]->stats().cached_tokens == (i == 2 ? 4U : 0U));
        check(jobs[i]->stats().prompt_tokens == 9);
        check(jobs[i]->error().empty() && out.size() == i + 5);
        for (unsigned j = 0; j < out.size(); ++j) check(out[j] == i * 10 + j + 1);
    }
    q.shutdown();
    worker.join();
    std::cout << "width=" << width << " continuations=" << pieces << " drafts=" << drafts << std::endl;
    check(width > 1 && pieces && batches);
    bool refused = false;
    try { b.commit({}); } catch (const std::logic_error&) { refused = true; }
    check(refused);
}
