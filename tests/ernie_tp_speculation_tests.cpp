// ERNIE tensor-parallel pair decode with the drafter (include/strix/ernie/tp_speculation.hpp), host only: a fake TP device
// on each rank (it keeps its committed rows and refuses a window at the wrong position) and an in-memory symmetric swap.
// Checks: the drafted decode emits the ids of the plain greedy rounds (drafts with a rejected tail included), both ranks
// end every request at the same committed position after the same verify passes, rank 1 rewinds exactly like rank 0, and
// a second request on the same devices starts from a reset.
#include "strix/ernie/checkpoint.hpp"
#include "strix/ernie/tp_prefill_plan.hpp"
#include "strix/ernie/tp_serve.hpp"
#include "strix/ernie/tp_speculation.hpp"
#include "strix/spec/dspark/dspark_block_forward.hpp"
#include "strix/serve/logit_transform_selection.hpp"

#include <algorithm>
#include <array>
#include <condition_variable>
#include <deque>
#include <exception>
#include <iostream>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace pr = strix::ernie::pair;
namespace pround = strix::spec::pair_round;

namespace {
int failures = 0;
void check(bool ok, const std::string& what) {
    if (!ok) {
        ++failures;
        std::cerr << "FAIL: " << what << '\n';
    }
}

template <class Step>
bool refuses(Step&& step) {
    try {
        step();
    } catch (const std::exception&) {
        return true;
    }
    return false;
}

void checkpoint_consumer_coverage() {
    namespace ernie = strix::ernie;
    auto inventory = ernie::checkpoint_schema_inventory();
    const auto lead = ernie::tp_checkpoint_read_policy(0U, true);
    const auto follower = ernie::tp_checkpoint_read_policy(1U, true);
    const auto plain = ernie::tp_checkpoint_read_policy(0U, false);
    std::size_t drafter_tensors = 0;
    for (const auto& [name, tensor] : inventory.tensors) {
        const bool drafter = name.starts_with(ernie::dspark_declaration.tensors);
        drafter_tensors += drafter;
        if (!lead.has_consumer(tensor)) throw std::runtime_error("TP with drafter: no consumer for " + name);
        if (follower.has_consumer(tensor) != !drafter || plain.has_consumer(tensor) != !drafter)
            check(false, "TP target-only consumer disagrees for " + name);
    }
    check(drafter_tensors != 0 && drafter_tensors < inventory.tensors.size(), "schema includes target and drafter");
    std::cout << "TP checkpoint consumers: tensors=" << inventory.tensors.size() << " drafter=" << drafter_tensors << '\n';

    // Exercise the real read that failed on device, with one BF16 element from the schema's norm tensor.
    constexpr auto feature_norm = "model.mtp.feature_norm.weight";
    constexpr std::array bits{std::byte{0x00}, std::byte{0x3f}};  // 0.5 in little-endian BF16
    inventory.tensors.at(feature_norm).payload = {strix::weight::memory_source(bits, "tp-norm"), {0, bits.size()}};
    const ernie::CheckpointWeights weights(std::move(inventory), lead);
    float gain = 0.0F;
    weights.read(feature_norm, std::span(&gain, 1));
    check(gain == 0.5F, "TP drafter reads feature_norm");
}

constexpr std::uint32_t kPeriod = 8U;
std::uint32_t next_of(std::uint32_t id) { return (id + 1U) % kPeriod; }  // the fake model: greedy id after a row

// One rank's TP device: the rows it holds (the attention cache) and the passes it ran.
struct FakeTp {
    std::vector<std::uint32_t> rows;
    std::uint64_t passes = 0, rewinds = 0, resets = 0;
    // Deliberately retain a previous row on the ID path, as a device with reusable storage might.
    std::vector<std::uint32_t> scores;
    bool scored = false, corrupt_prompt = false, corrupt_verify = false;
    void request_scores(bool on) { scored = on; }
    void read_scores(std::uint32_t row, std::span<float> out) const {
        std::ranges::fill(out, -1.0F);
        out[scores.at(row)] = 1.0F;
        out[next_of(scores.at(row))] = 0.0F;
    }
    void reset() {
        rows.clear();
        ++resets;
    }
    std::uint32_t step(std::span<const std::uint32_t> ids, unsigned position, strix::exec::Phase phase) {
        check(phase == strix::exec::Phase::prefill, "TP prompt must use prefill phase");
        if (position != rows.size() || ids.empty()) throw std::logic_error("fake tp: prompt at the wrong position");
        rows.insert(rows.end(), ids.begin(), ids.end());
        ++passes;
        const auto pick = next_of(ids.back());
        if (scored) scores.assign(1U, pick);
        return corrupt_prompt ? next_of(pick) : pick;
    }
    void step_rows(std::span<const std::uint32_t> ids, unsigned position, std::span<std::uint32_t> top) {
        if (position != rows.size()) throw std::logic_error("fake tp: window at the wrong position");
        for (std::size_t i = 0; i < ids.size(); ++i) top[i] = next_of(ids[i]);
        if (corrupt_verify) top.back() = next_of(top.back());
        if (scored) scores.assign(top.begin(), top.end());
        rows.insert(rows.end(), ids.begin(), ids.end());
        ++passes;
    }
    void rewind(unsigned position) {
        if (position > rows.size()) throw std::logic_error("fake tp: rewind past the rows");
        rows.resize(position);
        ++rewinds;
    }
    void read_embedding(std::uint32_t, std::span<float> row) { std::fill(row.begin(), row.end(), 0.0F); }
};

void draft_after_prefill(std::uint32_t prompt_rows) {
    namespace ernie = strix::ernie;
    constexpr auto window = static_cast<std::uint32_t>(ernie::draft_data::attention::sliding_window);
    const auto first = prompt_rows - std::min(prompt_rows, window);
    const std::vector<std::uint32_t> prompt(prompt_rows, 3U);
    FakeTp target;
    struct DraftDevice {
        std::pair<unsigned, unsigned> projected;
        void append_context(unsigned first_row, unsigned rows) { projected = {first_row, rows}; }
        void run_block(std::span<const std::uint32_t>, unsigned position) {
            check(position == projected.first + projected.second, "draft block follows the projected context");
        }
        std::uint32_t select(unsigned, std::uint32_t prev) { return next_of(prev); }
    } device{};
    const auto& policy = ernie::dspark_block_policy;
    strix::spec::dspark::BlockForwardBinding binding(
        device, policy, static_cast<unsigned>(ernie::draft_data::drafter::policy::context_positions));
    pr::FollowerDraft hooks;
    hooks.start = [&](std::uint32_t rows) {
        check(rows == prompt_rows && target.rows.empty(), "attach the drafter before prefill");
        binding.reset(first);
        return true;
    };
    hooks.keep = [&](std::uint32_t position, std::uint32_t rows) {
        check(position == 0U && rows == prompt_rows && target.rows == prompt, "commit after the target prefills");
        binding.committed(position + rows - first, first);
    };
    hooks.propose = [&](std::span<const float>, std::uint32_t anchor, std::uint32_t position, std::span<std::uint32_t> ids) {
        check(position == prompt_rows && anchor == next_of(prompt.back()), "the first greedy id anchors the next row");
        strix::spec::ParallelBlockDrafter drafter(policy, binding);
        drafter.start(anchor, position);
        std::vector<std::uint32_t> out;
        drafter.draft({}, static_cast<std::uint32_t>(ids.size()), out);
        std::ranges::copy(out, ids.begin());
    };
    pr::TpSlot slot(target, {}, std::move(hooks), true);
    const auto anchor = slot.prefill_slot_first(0U, prompt, true);
    std::vector<std::uint32_t> ids;
    slot.propose(anchor, 1U, ids);
    check(ids == std::vector{next_of(anchor)}, "first DSpark proposal after TP prefill");
    check(device.projected == std::pair{first, prompt_rows - first}, "project exactly the retained prompt taps");
}

// The symmetric swap of two in-process ranks.
struct Swap {
    std::mutex m;
    std::condition_variable cv;
    std::deque<std::vector<std::uint8_t>> box[2];
    bool closed = false;
    void close() {
        std::lock_guard lock(m);
        closed = true;
        cv.notify_all();
    }
    pround::Exchange side(unsigned rank) {
        return [this, rank](const std::uint8_t* mine, std::uint8_t* peer) {
            std::unique_lock lock(m);
            if (closed) throw std::runtime_error("swap closed");
            box[1U - rank].emplace_back(mine, mine + pround::kMessageBytes);
            cv.notify_all();
            cv.wait(lock, [&] { return closed || !box[rank].empty(); });
            if (box[rank].empty()) throw std::runtime_error("swap closed");
            std::copy(box[rank].front().begin(), box[rank].front().end(), peer);
            box[rank].pop_front();
        };
    }
};

struct Run {
    std::vector<std::uint32_t> ids;
    pr::LeadResult lead;
    pround::FollowResult follow;
    bool agree = false;
};

Run run(FakeTp& r0, FakeTp& r1, std::span<const std::uint32_t> prompt, std::uint32_t tokens, pr::FollowerDraft draft,
        std::string_view mode) {
    Swap swap;
    Run out;
    strix::receipt::TargetWitness lead, peer;
    std::exception_ptr failed;
    std::thread follower([&] {
        try {
            out.follow = pr::tp_follow(r1, swap.side(1U), prompt, &peer);
        } catch (...) {
            failed = std::current_exception();
            swap.close();
        }
    });
    pr::LeadRequest request;
    request.prompt = prompt;
    request.max_tokens = tokens;
    request.context = 4096U;
    request.publish = [&](std::span<const std::uint32_t> t) {
        out.ids.insert(out.ids.end(), t.begin(), t.end());
        return true;
    };
    try {
        out.lead = pr::tp_generate(r0, swap.side(0U), std::move(draft), request, mode, pr::kVerifyRows - 1U, &lead);
    } catch (...) {
        swap.close();
        follower.join();
        throw;
    }
    follower.join();
    if (failed) std::rethrow_exception(failed);
    out.agree = lead.digest(out.ids.size(), out.lead.finish) == peer.digest(out.follow.committed + 1U, "length");
    return out;
}

void drafted_equals_plain() {
    std::vector<std::uint32_t> prompt(40U);
    for (std::uint32_t i = 0; i < prompt.size(); ++i) prompt[i] = (i * 5U) % kPeriod;
    constexpr std::uint32_t tokens = 90U;
    std::vector<std::uint32_t> want{next_of(prompt.back())};
    while (want.size() < tokens) want.push_back(next_of(want.back()));

    FakeTp a0, a1;
    const auto plain = run(a0, a1, prompt, tokens, {}, "off");
    check(plain.agree && plain.ids == want, "plain TP rounds emit the greedy ids");
    check(a0.rows == a1.rows && a0.passes == a1.passes, "plain: both ranks hold the same rows after the same passes");

    std::uint32_t proposals = 0, kept = 0;
    pr::FollowerDraft hooks;
    hooks.start = [](std::uint32_t prompt_rows) { return prompt_rows != 0U; };
    hooks.keep = [&](std::uint32_t, std::uint32_t keep) { kept += keep; };
    hooks.propose = [&](std::span<const float>, std::uint32_t anchor, std::uint32_t, std::span<std::uint32_t> ids) {
        ++proposals;
        for (auto& id : ids) id = anchor = next_of(anchor);
        if (ids.size() > 2U && proposals % 3U == 0U) ids[2] = next_of(ids[2]);  // a rejected tail: rank 1 must rewind too
    };
    FakeTp b0, b1;
    const auto drafted = run(b0, b1, prompt, tokens, std::move(hooks), strix::ernie::dspark_declaration.id);
    check(drafted.agree && drafted.ids == want, "drafted TP decode emits the plain greedy ids");
    check(proposals > 0U && kept == b0.rows.size(), "the drafter kept the prompt and all accepted verify rows");
    check(b0.rows == b1.rows, "drafted: both ranks hold the same rows");
    check(b0.passes == b1.passes && b0.rewinds == b1.rewinds && b0.rewinds > 0U,
          "drafted: rank 1 ran the same passes and rewinds as rank 0");
    check(b0.passes < a0.passes, "drafted: fewer TP passes than the plain rounds");
    check(drafted.follow.passes + 1U == b1.passes, "rank 1 replayed every verify pass of the leader");

    // A second request on the same devices: both reset, same result.
    const auto again = run(b0, b1, prompt, 20U, {}, "off");
    check(again.agree && again.ids == std::vector<std::uint32_t>(want.begin(), want.begin() + 20), "second request after a reset");
    check(b0.resets == 2U && b1.resets == 2U && b0.rows == b1.rows, "second request: both ranks reset once more");
}

void agreement_requires_outputs() {
    using strix::receipt::compare_tokens;
    const std::array ids{1U, 2U, 3U};
    const auto short_ids = std::span(ids).first(2U);
    check(compare_tokens(ids, ids).equal() && !compare_tokens(ids, short_ids).equal() &&
              !compare_tokens(short_ids, ids).equal() && !compare_tokens(ids, std::array{1U, 2U, 0U}).equal(),
          "a complete identical reference is required in both length directions");
    check(!compare_tokens({}, {}).equal() && std::string_view(compare_tokens(ids, {}).verdict()) == "NO-REFERENCE",
          "a smoke run has no equality claim");
    FakeTp a, b;
    check(run(a, b, ids, 1U, {}, "off").agree, "a prompt alone supplies independent picks");
    b.corrupt_prompt = true;
    check(!run(a, b, ids, 1U, {}, "off").agree && a.rows == b.rows, "a wrong prompt pick breaks rank agreement");
    b.corrupt_prompt = false;
    b.corrupt_verify = true;
    check(!run(a, b, ids, 8U, {}, "off").agree && a.rows == b.rows,
          "identical positions and inputs cannot hide wrong target picks");
    strix::receipt::TargetWitness trace;
    check(refuses([&] { (void)trace.digest(0U, "length"); }), "uninitialized witnesses cannot agree");
    trace.prefill(ids, 4U);
    trace.verify(ids, ids);
    check(refuses([&] { (void)trace.digest(1U, "length"); }), "an unresolved verify cannot certify a rank");
    auto peer = trace;
    trace.commit(0U);
    peer.commit(1U);
    check(trace.digest(1U, "length") != peer.digest(1U, "length"), "different keep counts break agreement");
    check(trace.digest(1U, "length") != trace.digest(2U, "length") &&
              trace.digest(1U, "length") != trace.digest(1U, "stop"),
          "the final length and finish reason participate in agreement");
}

void rollback_boundaries() {
    for (const auto position : {120U, 127U, 128U, 2175U, 2176U, 2177U}) {
        for (auto rows = 1U; rows <= pr::verify_room(position); ++rows) {
            for (auto keep = 0U; keep <= rows; ++keep) {
                FakeTp device;
                device.rows.assign(position, 3U);
                pr::TpTarget target(device, position);
                std::vector<std::uint32_t> top, ids(rows, 5U);
                check(refuses([&] { target.commit(0U); }), "discard requires a live stage");
                target.verify(ids, top);
                check(refuses([&] { target.verify(ids, top); }) && refuses([&] { target.commit(rows + 1U); }),
                      "refuse nested verify and excessive keep without losing the live stage");
                target.commit(keep);
                check(target.position() == position + keep && target.staged() == 0U &&
                          device.rows.size() == position + keep && device.rewinds == (keep < rows ? 1U : 0U),
                      "every legal keep restores the logical frontier");
                target.verify(std::array{2U}, top);
                target.commit(1U);
                check(device.rows.back() == 2U && top == std::vector{3U} &&
                          std::ranges::count(device.rows, 5U) == keep,
                      "the next row overwrites the rejected suffix");
            }
        }
    }
}

// The pair's host channel between two in-process ranks (the prompt frames of the served TP pair).
struct Pipe {
    std::mutex m;
    std::condition_variable cv;
    std::deque<std::byte> box[2];
    bool closed = false;
    struct End {
        Pipe* pipe;
        unsigned rank;
        void send(std::span<const std::byte> bytes) {
            std::lock_guard lock(pipe->m);
            pipe->box[1U - rank].insert(pipe->box[1U - rank].end(), bytes.begin(), bytes.end());
            pipe->cv.notify_all();
        }
        void receive(std::span<std::byte> bytes) {
            std::unique_lock lock(pipe->m);
            auto& mine = pipe->box[rank];
            pipe->cv.wait(lock, [&] { return pipe->closed || mine.size() >= bytes.size(); });
            if (mine.size() < bytes.size()) throw std::runtime_error("pipe closed");
            std::copy_n(mine.begin(), bytes.size(), bytes.begin());
            mine.erase(mine.begin(), mine.begin() + static_cast<std::ptrdiff_t>(bytes.size()));
        }
        void abort(const char*) {
            std::lock_guard lock(pipe->m);
            pipe->closed = true;
            pipe->cv.notify_all();
        }
    };
    End end(unsigned rank) { return {this, rank}; }
};

using ServedSlots = pr::TpServeSlots<FakeTp, Pipe::End>;

// The served TP pair: one resident lane behind the shared cohort on rank 0, tp_serve_follow on rank 1. Consecutive
// requests of one server run as native TP requests and emit the ids of plain greedy decode on both ranks' rows.
void served_pair(std::string_view mode, bool drafted) {
    constexpr std::uint32_t context = 4096U;
    const std::vector<std::vector<std::uint32_t>> prompts{{1U, 2U, 3U, 4U, 5U}, {7U, 0U, 6U}, {2U}};
    const std::array<std::uint32_t, 3> budgets{33U, 1U, 20U};
    Swap swap;
    Pipe pipe;
    FakeTp r0, r1;
    auto lead_host = pipe.end(0U), follow_host = pipe.end(1U);
    std::uint64_t followed = 0;
    std::exception_ptr failed;
    std::thread follower([&] {
        try {
            followed = pr::tp_serve_follow(r1, follow_host, swap.side(1U), context);
        } catch (...) {
            failed = std::current_exception();
            swap.close();
        }
    });
    std::vector<std::vector<std::uint32_t>> got(prompts.size());
    std::vector<std::string> errors;
    std::uint32_t proposals = 0;
    try {
        pr::FollowerDraft hooks;
        if (drafted) {
            hooks.start = [](std::uint32_t rows) { return rows != 0U; };
            hooks.keep = [](std::uint32_t, std::uint32_t) {};
            hooks.propose = [&](std::span<const float>, std::uint32_t anchor, std::uint32_t, std::span<std::uint32_t> ids) {
                ++proposals;
                for (auto& id : ids) id = anchor = next_of(anchor);
                if (ids.size() > 1U && proposals % 2U == 0U) ids[1] = next_of(ids[1]);  // a rejected tail on both ranks
            };
        }
        auto slots = std::make_unique<ServedSlots>(r0, lead_host, swap.side(0U), std::move(hooks), std::string(mode), context, false);
        auto* const resident = slots.get();
        check(resident->mode() == mode && !resident->final_logits_supported() &&
              std::string_view(ServedSlots::prefill_group_refusal()) == "ernie-tp-single-prompt-executor",
              "the served TP provider reports its mode, score policy and prompt executor");
        strix::serve::FixedKvCohort<ServedSlots> backend(std::move(slots), context, pr::kVerifyRows, 1U);
        backend.bind_lanes(std::make_unique<pr::PairDraft<ServedSlots>>(*resident, mode));
        strix::serve::CohortDecoder decoder(backend, pr::cohort_config(context, mode, drafted ? pr::kVerifyRows - 1U : 0U));
        for (std::size_t i = 0; i < prompts.size(); ++i) {
            strix::serve::CohortRequest request;
            request.prompt = prompts[i];
            request.max_tokens = budgets[i];
            request.context_tokens = context - static_cast<std::uint32_t>(prompts[i].size());
            request.traits = {0U};  // the greedy ID policy of the served route
            request.sampler_options.acceptance = strix::SampledAcceptance::coupled;
            request.publish = [&got, i](std::span<const std::uint32_t> t) {
                got[i].insert(got[i].end(), t.begin(), t.end());
                return true;
            };
            request.reuse = request.retain = false;
            decoder.submit(std::move(request));
        }
        decoder.run();
        for (const auto& result : decoder.take_finished())
            if (!result.error.empty()) errors.push_back(result.error);
        check(resident->requests() == prompts.size(), "every request was framed to rank 1 once");
    } catch (...) {
        swap.close();
        lead_host.abort("test");
        follower.join();
        throw;
    }  // leaving the scope destroyed the provider, which sent the done header
    follower.join();
    if (failed) std::rethrow_exception(failed);
    check(errors.empty(), "served TP requests finish without an error" + (errors.empty() ? std::string() : ": " + errors.front()));
    for (std::size_t i = 0; i < prompts.size(); ++i) {
        std::vector<std::uint32_t> want{next_of(prompts[i].back())};
        while (want.size() < budgets[i]) want.push_back(next_of(want.back()));
        check(got[i] == want, "served TP request " + std::to_string(i) + " emits the plain greedy ids");
    }
    check(followed == prompts.size(), "rank 1 followed every request and left on the done header");
    check(r0.rows == r1.rows && r0.passes == r1.passes && r0.rewinds == r1.rewinds,
          "served TP: both ranks hold the same rows after the same passes and rewinds");
    check(r0.resets == prompts.size() && r1.resets == prompts.size(), "each request starts from a reset pair");
    check(!drafted || (proposals > 0U && r0.rewinds > 0U), "the drafted served request verified and rejected proposals");
}

// Run the actual served adapter over both channels. A discarded window can be
// followed by another verify, or by the end message if its lane was released.
void served_discard(bool break_link) {
    constexpr std::uint32_t context = 4096U;
    Swap swap;
    Pipe pipe;
    FakeTp r0, r1;
    auto host = pipe.end(0U), peer = pipe.end(1U);
    std::uint64_t followed = 0;
    std::exception_ptr failed;
    std::thread follower([&] {
        try {
            followed = pr::tp_serve_follow(r1, peer, swap.side(1U), context);
        } catch (...) {
            failed = std::current_exception();
            swap.close();
            peer.abort("failed");
        }
    });
    try {
        std::vector<std::pair<unsigned, unsigned>> taps;
        pr::FollowerDraft draft;
        draft.start = [](unsigned) { return true; };
        draft.keep = [&](unsigned pos, unsigned keep) { taps.emplace_back(pos, keep); };
        auto slots = std::make_unique<ServedSlots>(r0, host, swap.side(0U), std::move(draft), "auto", context, true);
        auto* const resident = slots.get();
        strix::serve::FixedKvCohort<ServedSlots> batch(std::move(slots), context, pr::kVerifyRows, 1U);
        std::vector<float> logits(resident->logit_width());
        std::array<unsigned, 3> top{};
        const std::array group{strix::serve::CohortGroup{0U, 3U, true}};
        const std::vector<unsigned> prompt(128U, 1U);
        batch.bind_lane(0U, 1U, std::array{2U});
        batch.prefill(0U, prompt, true);
        check(batch.read_final_logits(0U)[2] == 1.0F, "scored TP prompt reads the current head");
        batch.verify(group, std::array{2U, 5U, 6U}, top);
        check(batch.read_row_logits(0U, 2U)[7] == 1.0F, "scored TP verify reads the chosen row");
        if (break_link) {
            swap.close();  // no acknowledgement of the pending commit
            batch.discard_verify();
            check(refuses([&] { batch.release(0U); }) && !resident->healthy() &&
                      refuses([&] { (void)resident->prefill_slot_first(0U, prompt, true); }),
                  "a lost end message still poisons the pair");
        } else {
            batch.discard_verify();
            check(resident->healthy() && r0.rows == prompt && taps.back() == std::pair{128U, 0U} &&
                      refuses([&] { resident->read_slot_logits(0U, logits); }),
                  "discard restores the target, taps and score availability");
            batch.verify(group, std::array{2U, 3U, 4U}, top);
            check(top == std::array{3U, 4U, 5U}, "continue after a discarded window");
            batch.commit(std::array{2U});
            batch.verify(group, std::array{4U, 7U, 1U}, top);
            batch.release(0U);
            batch.commit(std::array{3U});  // release overrides the intended keep
            check(resident->healthy() && r0.rows.size() == 130U && taps.back() == std::pair{130U, 0U} &&
                      refuses([&] { resident->read_slot_logits(0U, logits); }),
                  "release carries the pending discard to the follower with end");
            const auto biased = [&](std::uint64_t request) {
                batch.bind_lane(0U, request, std::array{1U});
                batch.prefill(0U, std::array{3U, 4U}, true);
                strix::serve::LogitTransformSelection select({0, 0, 1, {{6U, 1.5}}}, {3U, 4U});
                const auto initial = batch.read_final_logits(0U);
                std::vector<unsigned> selected{select.select(initial)};
                check(pr::first_argmax(initial) == 5U && selected.front() == 6U,
                      "the biased TP prompt flips the current raw winner");
                select.seal()->publish();
                const std::array serial{strix::serve::CohortGroup{0U, 1U, true}};
                for (unsigned i = 0; i < 2; ++i) {
                    batch.verify(serial, std::span(selected).last(1U), std::span(top).first(1U));
                    selected.push_back(select.select(batch.read_row_logits(0U, 0U)));
                    auto receipt = select.seal();
                    batch.commit(std::array{1U});
                    receipt->publish();
                }
                check(select.selected() == 3U && selected == std::vector{6U, 7U, 0U} &&
                          r0.rows == std::vector{3U, 4U, 6U, 7U},
                      "TP transformed decisions and committed inputs match the full-row oracle");
                batch.release(0U);
            };
            biased(2U);
            batch.bind_lane(0U, 3U, std::array{0U});
            batch.prefill(0U, std::array{6U}, true);
            check(batch.prefill_top(0U) == 7U && refuses([&] { (void)batch.read_final_logits(0U); }) &&
                      refuses([&] { resident->read_slot_window_logits(0U, 0U, logits); }),
                  "a recycled ID lane cannot read the last scored request");
            batch.release(0U);
            biased(4U);
            batch.bind_lane(0U, 5U, std::array{2U});
            batch.prefill(0U, std::array{6U}, true);
            check(batch.read_final_logits(0U)[7] == 1.0F, "scored after bias gets fresh TP logits");
            batch.release(0U);
            check(resident->healthy() && resident->requests() == 5U, "valid discard preserves serving readiness");
        }
    } catch (...) {
        swap.close();
        host.abort("test");
        follower.join();
        throw;
    }
    follower.join();
    if (break_link) {
        check(failed != nullptr, "the follower also fails closed on uncertain transport");
        return;
    }
    if (failed) std::rethrow_exception(failed);
    check(followed == 5U && r0.rows == r1.rows && r1.rows == std::vector{6U} &&
              r0.rewinds == 3U && r1.rewinds == r0.rewinds && r1.passes == r0.passes,
          "both ranks follow exactly the same rollback, continuation and reset sequence");
}

// The wide prefill piece plan: the row bound, its off value, and the attention pieces every plan keeps.
void prefill_piece_plan() {
    static_assert(pr::kTpPrefillRows == 1024U && pr::kTpPrefillRowsIncumbent == 128U && pr::kTpStepRows == 16U);
    static_assert(pr::kTpPrefillRows % pr::kAttentionPiece == 0U);
    // The widest join row of a layer: top-k latent rows plus one half of the shared GLU (10 x 2048 + 1024 values).
    constexpr std::size_t row_values = 10U * 2048U + 1024U;
    static_assert(pr::tp_prefill_wire_values(128U, row_values) == 2752512U);
    static_assert(pr::tp_prefill_wire_values(1024U, row_values) * sizeof(std::uint16_t) == 44040192U);  // one join message
    static_assert(pr::tp_prefill_wire_bytes(1024U, row_values) == 528482304U);  // join buffers of a rank
    static_assert(pr::tp_prefill_wire_bytes(128U, row_values) == 66060288U);
    for (const long long rows : {128LL, 256LL, 512LL, 1024LL})
        check(pr::tp_prefill_rows(rows) == static_cast<unsigned>(rows), "whole attention pieces up to 1024 are accepted");
    for (const long long rows : {0LL, 16LL, 127LL, 192LL, 1000LL, 1152LL, 2048LL, -128LL}) {
        bool refused = false;
        try { (void)pr::tp_prefill_rows(rows); } catch (const std::invalid_argument&) { refused = true; }
        check(refused, "STRIX_ERNIE_TP_PREFILL_ROWS=" + std::to_string(rows) + " is refused");
    }
    const auto plan = [](std::size_t prompt, unsigned cap, bool wide_prefill) {
        std::vector<unsigned> pieces;
        const bool wide = pr::tp_prefill_wide(prompt, wide_prefill);
        for (std::size_t at = 0; at < prompt;) {
            pieces.push_back(pr::tp_prefill_piece(prompt - at, wide ? cap : pr::kTpStepRows, wide));
            at += pieces.back();
        }
        return pieces;
    };
    using Pieces = std::vector<unsigned>;
    check(plan(63U, 1024U, true) == Pieces{16U, 16U, 16U, 15U} && plan(300U, 1024U, false).size() == 19U,
          "short prompts and the small schedule keep 16-row steps");
    check(plan(64U, 1024U, true) == Pieces{64U} && plan(127U, 1024U, true) == Pieces{127U} && plan(128U, 1024U, true) == Pieces{128U},
          "a prompt within one attention piece is one step at either bound");
    check(plan(136U, 1024U, true) == Pieces{128U, 8U} && plan(1024U, 1024U, true) == Pieces{1024U} &&
          plan(1100U, 1024U, true) == Pieces{1024U, 76U} && plan(2700U, 1024U, true) == Pieces{1024U, 1024U, 640U, 12U},
          "wide steps are whole attention pieces; the tail is one piece of its own");
    for (const std::size_t prompt : {64U, 100U, 128U, 136U, 777U, 1024U, 1100U, 2700U, 8191U}) {
        // 128 restores the incumbent sequence: min(128, remaining) at every step.
        Pieces incumbent;
        for (std::size_t at = 0; at < prompt; at += incumbent.back())
            incumbent.push_back(static_cast<unsigned>(std::min<std::size_t>(128U, prompt - at)));
        check(plan(prompt, 128U, true) == incumbent, "STRIX_ERNIE_TP_PREFILL_ROWS=128 restores the incumbent prompt steps");
        for (const unsigned cap : {256U, 512U, 1024U}) {
            std::size_t rows = 0;
            for (const auto piece : plan(prompt, cap, true)) {
                check(piece != 0U && piece <= cap && (piece % pr::kAttentionPiece == 0U || piece < pr::kAttentionPiece),
                      "every step is whole attention pieces or one short tail");
                rows += piece;
            }
            check(rows == prompt, "the steps cover the prompt once");
        }
    }
}

void served_pair_contract() {
    Swap swap;
    Pipe pipe;
    FakeTp device;
    auto host = pipe.end(0U);
    {
        ServedSlots slots(device, host, swap.side(0U), {}, "off", 16U, false);
        const std::vector<std::uint32_t> prompt{1U, 2U};
        slots.allocate_slots(1U);
        check(refuses([&] { slots.allocate_slots(2U); }), "the tensor pair serves one lane");
        check(refuses([&] { (void)slots.prefill_slot_first(1U, prompt, true); }), "lane 1 is refused");
        check(refuses([&] { slots.bind_slot(0U, 0U, std::array{2U}); }) && refuses([&] { slots.bind_slot(0U, 0U, std::array{3U}); }),
              "score rows need the whole head; an unknown score policy is refused");
        slots.bind_slot(0U, 0U, std::array{0U});
        check(refuses([&] { (void)slots.prefill_slot_first(0U, std::vector<std::uint32_t>(16U, 1U), true); }) &&
              refuses([&] { (void)slots.prefill_slot_first(0U, {}, true); }), "a prompt outside the context is refused");
        check(slots.max_slot_window() == pr::kVerifyRows && !slots.model_ready(0U) && slots.requests() == 0U &&
              pipe.box[1].empty(), "refused calls frame nothing to rank 1");
        slots.release_slot(0U);  // nothing open: no message
        check(pipe.box[1].empty(), "releasing an idle lane sends nothing");
        check(slots.healthy(), "refused arguments leave the pair healthy");
    }
    check(pipe.box[1].size() == sizeof(pr::RequestHeader), "shutdown sends exactly the done header");
    {
        struct BrokenTp : FakeTp {
            std::uint32_t step(std::span<const std::uint32_t>, unsigned, strix::exec::Phase) {
                throw std::runtime_error("injected TP device failure");
            }
        } broken_device;
        Pipe broken;
        auto broken_host = broken.end(0U);
        pr::TpServeSlots<BrokenTp, Pipe::End> slots(broken_device, broken_host, {}, {}, "off", 16U, false);
        slots.bind_slot(0U, 0U, std::array{0U});
        check(slots.healthy() && refuses([&] { (void)slots.prefill_slot_first(0U, std::array{1U, 2U}, true); }) &&
                  !slots.healthy(), "a TP device exception permanently clears readiness");
        const auto framed = broken.box[1].size();
        check(refuses([&] { (void)slots.prefill_slot_first(0U, std::array{1U, 2U}, true); }) &&
                  !slots.healthy() && broken.box[1].size() == framed,
              "a failed TP pair refuses later prompts without framing more work");
    }
    {
        // Readiness: an aborted pair is unhealthy for good, refuses the next prompt and frames nothing at shutdown.
        Pipe broken;
        auto broken_host = broken.end(0U);
        {
            ServedSlots slots(device, broken_host, swap.side(0U), {}, "off", 16U, false);
            const std::vector<std::uint32_t> prompt{1U, 2U};
            check(slots.healthy(), "a fresh pair is healthy");
            slots.abort();
            slots.abort();
            check(!slots.healthy() && refuses([&] { (void)slots.prefill_slot_first(0U, prompt, true); }) && !slots.healthy(),
                  "an aborted pair reports unhealthy and refuses the next prompt");
        }
        check(broken.box[1].empty(), "a failed pair sends no done header");
    }
    Pipe::End follow = pipe.end(1U);
    std::vector<std::uint32_t> prompt;
    unsigned budget = 0;
    check(!pr::receive_tp_prompt(follow, 0U, 16U, prompt, budget), "rank 1 reads the done header and leaves");
}
}  // namespace

int main() {
    try {
        checkpoint_consumer_coverage();
        draft_after_prefill(56U);
        draft_after_prefill(2048U);
        drafted_equals_plain();
        agreement_requires_outputs();
        rollback_boundaries();
        served_pair("off", false);
        served_pair(strix::ernie::dspark_declaration.id, true);
        served_pair_contract();
        served_discard(false);
        served_discard(true);
        prefill_piece_plan();
    } catch (const std::exception& e) {
        std::cerr << "FAIL: exception " << e.what() << '\n';
        return 1;
    }
    if (failures) return 1;
    std::cout << "ernie_tp_speculation_tests PASS\n";
    return 0;
}
