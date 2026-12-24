// Shared MTP chain glue (strix/spec/mtp_chain.hpp) against a fake engine whose "device" is host memory: checks the lazy
// catch-up bookkeeping (position / successor token / hidden row pairing of every mtp_forward call, chunking, carry hidden of
// chain steps, accept() after a partial verify) without any GPU, and that the device-fed chain (engine feed hooks) issues the
// same calls and proposes the same ids as the host-fed chain with at most one synchronizing read per draft.
#include "strix/spec/mtp/mtp_chain.hpp"
#include "strix/spec/draft/draft_reference.hpp"
#include "strix/spec/mtp/mtp_window_schedule.hpp"
#include "strix/spec/mtp/mtp_frontier_ring.hpp"
#include "strix/spec/verify/device_window_accept.hpp"
#include "strix/spec/verify/greedy_prefix.hpp"
#include "strix/spec/mtp/mtp_chain.hpp"
#include "strix/spec/draft/draft_reference.hpp"
#include "strix/spec/mtp/mtp_depth_policy.hpp"
#include "strix/spec/resident_runtime.hpp"
#include "strix/qwen35/hip_engine.hpp"

#include <cstdio>
#include <cstdlib>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <functional>
#include <memory>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace sp = strix::spec;

#define MC_CHECK(c, ...) do { if (!(c)) { std::fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); std::fprintf(stderr, __VA_ARGS__); std::fprintf(stderr, "\n"); std::exit(1); } } while (0)

namespace {
void resident_mtp_depth_policy() {
    MC_CHECK(!sp::parse_mtp_depth_policy("").fixed() && !sp::parse_mtp_depth_policy("adaptive").fixed(),
             "adaptive is the default depth policy");
    for (std::uint32_t n = 1; n <= 8; ++n) {
        const auto policy = sp::parse_mtp_depth_policy("fixed:" + std::to_string(n));
        MC_CHECK(policy.fixed() && policy.fixed_depth == n, "fixed depth %u parses", n);
        MC_CHECK(policy.cap(0U) == 0U && policy.cap(n - 1U) == n - 1U && policy.cap(n + 1U) == n,
                 "fixed depth %u respects the admission limit", n);
    }
    for (const auto* invalid : {"fixed", "fixed:", "fixed:0", "fixed:9", "fixed:03", "fixed:+3", "fixed:3 ",
                                "adaptive:3", " fixed:3"}) {
        try {
            (void)sp::parse_mtp_depth_policy(invalid);
            MC_CHECK(false, "accepted invalid depth policy %s", invalid);
        } catch (const std::invalid_argument& error) {
            MC_CHECK(std::string_view(error.what()).starts_with(sp::mtp_depth_policy_env),
                     "invalid policy diagnoses the switch");
        }
    }

    // A bundle depth fills its verify window: the option parser refuses a window with candidate depth < rows - 1,
    // which turned depths 2, 4, 5 and 6 into serial decode.
    for (std::uint32_t d = 1U; d <= 7U; ++d) {
        const auto rows = sp::fixed_depth_window_rows(d), admitted = sp::fixed_depth_admitted(d);
        MC_CHECK(rows == 2U || rows == 4U || rows == 8U, "depth %u verifies in a shared window (rows %u)", d, rows);
        MC_CHECK(rows >= d + 1U && rows / 2U < d + 1U, "depth %u takes the smallest window holding it", d);
        MC_CHECK(admitted == rows - 1U && admitted >= d, "depth %u fills its %u-row window (admitted %u)", d, rows,
                 admitted);
    }
    MC_CHECK(sp::fixed_depth_admitted(0U) == 0U, "depth 0 keeps the adaptive window set");
    MC_CHECK(sp::fixed_depth_admitted(2U) == 3U && sp::fixed_depth_admitted(5U) == 7U, "2 -> 3 and 5 -> 7");

    // Production bundle depth: a capped target default (Qwen4: 1) yields to fixed:N without the profile key.
    const auto adaptive_policy = sp::parse_mtp_depth_policy("adaptive");
    const auto fixed3 = sp::parse_mtp_depth_policy("fixed:3"), fixed8 = sp::parse_mtp_depth_policy("fixed:8");
    MC_CHECK(sp::bundle_draft_depth(1U, false, 0U, adaptive_policy) == 1U, "adaptive keeps the target default depth");
    MC_CHECK(sp::bundle_draft_depth(1U, false, 0U, fixed3) == 3U, "fixed:3 lifts a capped target default to 3");
    MC_CHECK(fixed3.cap(sp::bundle_draft_depth(1U, false, 0U, fixed3)) == 3U, "the runtime cap then keeps depth 3");
    MC_CHECK(sp::bundle_draft_depth(1U, false, 0U, fixed8) == 7U, "fixed:8 stops at the 8-row window");
    MC_CHECK(sp::bundle_draft_depth(1U, false, 2U, fixed3) == 2U, "an explicit profile depth wins over the policy");
    MC_CHECK(sp::bundle_draft_depth(1U, true, 0U, fixed3) == 0U, "profile adaptive drops the cap");
    MC_CHECK(sp::bundle_draft_depth(0U, false, 0U, fixed3) == 0U, "an uncapped target keeps the bundle depth set");
    MC_CHECK(sp::bundle_draft_depth(0U, false, 1U, adaptive_policy) == 1U,
             "an explicit profile depth applies to an uncapped target (its off switch)");
    MC_CHECK(sp::bundle_draft_depth(0U, false, 1U, adaptive_policy, true) == 1U, "and to a served one");
    MC_CHECK(sp::bundle_draft_depth(1U, false, 0U, adaptive_policy, true) == 0U,
             "a served command keeps the bundle depth and its 2/4/8 window set");
    MC_CHECK(sp::bundle_draft_depth(1U, false, 2U, adaptive_policy, true) == 2U, "an explicit depth wins when served");
    MC_CHECK(sp::bundle_draft_depth(1U, false, 0U, fixed3, true) == 3U, "a fixed policy wins when served");
    MC_CHECK(sp::device_handoff_default(adaptive_policy) && sp::device_handoff_default(fixed3) &&
             !sp::device_handoff_default(adaptive_policy, true),
             "the reconcile handoff defaults on under any depth policy and off under YaRN");

    // The injected backend enqueues dependent slot operations; only a synchronization runs them and makes their
    // replies visible. The chain's step decisions are the runtime's own (sp::mtp_draft_chain_after_step, the
    // body of HipMtpRuntime::chain_after_step), driven by the runtime's loop (sp::run_resident_draft_chain_steps).
    // cut_at: the keep test stops the chain after that step (0: never).
    const auto run = [](sp::MtpDepthPolicy policy, std::uint32_t limit, bool has_cut = true,
                        std::uint32_t cut_at = 0) {
        const auto depth = policy.cap(limit);
        std::vector<std::function<void()>> queue;
        std::vector<std::uint32_t> slots(depth + 1U, 0);
        slots.front() = 50;
        std::string order;
        sp::MtpDraftChainSteps steps;
        steps.policy = policy;
        steps.requested = steps.depth = depth;
        const auto synchronize = [&] {
            order += 'S';
            for (const auto& operation : queue) operation();
            queue.clear();
        };
        sp::run_resident_draft_chain_steps([&] {
            if (steps.stop || steps.k >= steps.requested) return false;
            order += 'D';
            queue.push_back([&, k = steps.k] { slots[k + 1U] = slots[k] + 1U; });
            return true;
        }, [&] {
            return sp::mtp_draft_chain_after_step(steps, has_cut, [&](std::uint32_t k) {
                synchronize();
                MC_CHECK(slots[k + 1U] == 51U + k, "a step wait makes reply %u visible", k);
            }, [&](std::uint32_t k) { return cut_at == 0U || k + 1U < cut_at; });
        });
        if (policy.fixed() && depth)
            MC_CHECK(slots.back() == 0U, "fixed drafting has no visible reply before verification");
        order += 'V';
        synchronize();
        MC_CHECK(slots[steps.depth] == 50U + steps.depth, "consecutive device slots feed the verifier");
        return order + std::to_string(steps.depth);
    };
    const auto fixed = sp::parse_mtp_depth_policy("fixed:3");
    MC_CHECK(run(fixed, 7) == "DDDVS3", "fixed chain submits all drafts before the verify boundary");
    MC_CHECK(run(fixed, 2) == "DDVS2" && run(fixed, 0) == "VS0", "budget caps the fixed chain");
    MC_CHECK(run(fixed, 7, true, 1) == "DDDVS3", "a fixed chain never consults the cut");
    MC_CHECK(run({}, 3) == "DSDSDVS3", "adaptive chain still observes intermediate replies");
    MC_CHECK(run({}, 3, false) == "DDDVS3", "adaptive chain without a cut is sync-free");
    MC_CHECK(run({}, 4, true, 2) == "DSDSVS2", "adaptive cut stops the chain at its step");
}

// Startup admission (validate_mtp_cli, CLI and HTTP): every policy x diagnostic combination, with the message
// naming each explicit value; adaptive admits every diagnostic.
void mtp_depth_policy_admission() {
    const auto refusal = [](const char* policy, const char* top2, const char* batch_verify) -> std::string {
        try {
            sp::require_mtp_depth_policy_admissible(sp::parse_mtp_depth_policy(policy), top2, batch_verify);
            return {};
        } catch (const std::invalid_argument& error) {
            return error.what();
        }
    };
    const char* const top2_values[] = {nullptr, "0", "1", ""};
    const char* const batch_values[] = {nullptr, "0", "1", "2", "3"};
    for (const char* policy : {"", "adaptive", "fixed:1", "fixed:3", "fixed:8"}) {
        for (const char* top2 : top2_values) {
            for (const char* batch : batch_values) {
                const bool fixed = sp::parse_mtp_depth_policy(policy).fixed();
                const bool t = sp::mtp_draft_top2_requested(top2), b = sp::mtp_draft_batch_verify_requested(batch);
                const auto message = refusal(policy, top2, batch);
                MC_CHECK(message.empty() == !(fixed && (t || b)), "admission of %s top2=%s batch=%s", policy,
                         top2 ? top2 : "(unset)", batch ? batch : "(unset)");
                if (message.empty()) continue;
                MC_CHECK(message.starts_with(std::string(sp::mtp_depth_policy_env) + "=" + policy),
                         "refusal names the explicit policy: %s", message.c_str());
                MC_CHECK((message.find(std::string(sp::mtp_draft_top2_env) + "=") != std::string::npos) == t &&
                             (message.find(std::string(sp::mtp_draft_batch_verify_env) + "=") !=
                              std::string::npos) == b,
                         "refusal names exactly the requested diagnostics: %s", message.c_str());
            }
        }
    }
    MC_CHECK(sp::mtp_draft_top2_requested("") && !sp::mtp_draft_top2_requested("0") &&
                 !sp::mtp_draft_batch_verify_requested("3") && sp::mtp_draft_batch_verify_requested("2"),
             "predicates follow the runtime switches");
    MC_CHECK(refusal("fixed:4", "1", "2") ==
                 "STRIX_MTP_DEPTH_POLICY=fixed:4 excludes the draft readback diagnostics STRIX_MTP_DRAFT_TOP2=1, "
                 "STRIX_MTP_DRAFT_BATCH_VERIFY=2: unset them or use STRIX_MTP_DEPTH_POLICY=adaptive",
             "refusal text");
}

constexpr unsigned kH = 4;
struct FakeRows {
    const std::uint32_t* top = nullptr;
    const float* hidden_post = nullptr;
    const float* hidden_pre = nullptr;
};
struct FakeMtpOut {
    const std::uint32_t* top = nullptr;
    const float* hidden_post = nullptr;
    const float* hidden_pre = nullptr;
};
struct Call {
    std::vector<std::uint32_t> tokens;
    std::vector<float> hidden0;  // first element of each hidden row
    unsigned pos0 = 0;
    bool want_top = false;
};
struct Cfg { unsigned hidden = kH; };
struct FakeEngine {
    using Rows = FakeRows;
    using MtpOut = FakeMtpOut;
    Cfg cfg;
    std::vector<Call> calls;
    std::vector<float> out_h;       // mtp hidden_post rows of the last call: row r first element = 1000 + call index * 10 + r
    std::vector<std::uint32_t> out_top;
    const Cfg& config() const { return cfg; }
    FakeMtpOut mtp_forward(const std::uint32_t* t, const float* hidden, unsigned rows, unsigned pos0, bool want_top) {
        Call c;
        c.tokens.assign(t, t + rows);
        for (unsigned r = 0; r < rows; ++r) c.hidden0.push_back(hidden[r * kH]);
        c.pos0 = pos0;
        c.want_top = want_top;
        calls.push_back(c);
        out_h.assign(rows * kH, 0.0F);
        out_top.assign(rows, 0);
        for (unsigned r = 0; r < rows; ++r) {
            out_h[r * kH] = 1000.0F + float(calls.size()) * 10.0F + float(r);
            out_top[r] = 500U + unsigned(calls.size()) * 10U + r;  // prediction of the call's row r
        }
        return {out_top.data(), out_h.data(), out_h.data()};
    }
    void read_top(const FakeRows& o, unsigned rows, std::uint32_t* host) const { std::memcpy(host, o.top, rows * 4U); }
};
struct HostDev {
    static float* alloc(FakeEngine&, std::size_t n) { return new float[n](); }
    static void release(FakeEngine&, float* p) { delete[] p; }
    static void copy(FakeEngine&, float* d, const float* s, std::size_t n) { std::memcpy(d, s, n * sizeof(float)); }
};

void joined_residual_chain() {
    struct JoinedEngine : FakeEngine {
        std::array<float, kH> first_join{};
        bool saw_carry = false;
        FakeMtpOut mtp_forward(const std::uint32_t* tokens, const float* hidden, unsigned rows, unsigned pos0, bool) {
            constexpr std::array embedding{1.0F, 0.0F}, gain{1.0F, 1.0F};
            constexpr std::array hidden_matrix{2.0F, 0.0F, 0.0F, 4.0F};
            constexpr std::array embed_matrix{0.0F, 2.0F, 3.0F, 0.0F};
            out_h.resize(std::size_t{rows} * kH);
            out_top.resize(rows);
            for (unsigned r = 0; r < rows; ++r) {
                const auto offset = std::size_t{r} * kH;
                const std::span<const float> previous(hidden + offset, kH);
                auto joined = std::span(out_h).subspan(offset, kH);
                sp::mtp_join_bf16_reference(previous, embedding, gain, gain, hidden_matrix, embed_matrix, 0.5F,
                                            joined);
                if (pos0 + r == 0) std::ranges::copy(joined, first_join.begin());
                else saw_carry = std::ranges::equal(previous, first_join);
                out_top[r] = tokens[r] + static_cast<std::uint32_t>(joined[0] > 1.0F);
            }
            return {out_top.data(), out_h.data(), out_h.data()};
        }
    } engine;
    sp::MtpChain<JoinedEngine, HostDev> chain(engine, true, 3, 8);
    constexpr std::array residual{1.0F, 0.0F, 0.0F, 1.0F};
    constexpr std::uint32_t prompt = 9;
    chain.observe_prefill({nullptr, nullptr, residual.data()}, 1, &prompt, 10);
    std::vector<std::uint32_t> ids;
    chain.draft({}, 2, ids);
    MC_CHECK((engine.first_join == std::array{2.0F, 3.0F, 0.0F, 7.0F}),
             "MTP projects each residual stream and adds the projected embedding");
    MC_CHECK(engine.saw_carry && ids == std::vector<std::uint32_t>({11, 12}),
             "MTP feeds its joined streams and previous proposal into the next draft row");
}
// The same fake with the device-feed hooks: the feed is host memory; a step's input id comes from a slot unless given.
struct FakeFedEngine : FakeEngine {
    static constexpr std::uint32_t kMtpFeedSlots = 64;
    std::uint32_t feed[kMtpFeedSlots]{};
    unsigned feed_reads = 0;
    FakeMtpOut mtp_step_fed(const std::uint32_t* in_host, std::uint32_t in_slot, std::uint32_t out_slot, const float* hidden,
                            std::uint32_t pos, bool want_top) {
        const std::uint32_t t = in_host ? *in_host : feed[in_slot];
        const FakeMtpOut o = mtp_forward(&t, hidden, 1, pos, want_top);
        if (want_top) feed[out_slot] = o.top[0];
        return o;
    }
    void mtp_feed_put(std::uint32_t slot, const std::uint32_t* top) { feed[slot] = *top; }
    void mtp_feed_read(std::uint32_t n, std::uint32_t* host) {
        ++feed_reads;
        std::memcpy(host, feed, n * 4U);
    }
};
static_assert(!sp::MtpFeedEngine<FakeEngine> && sp::MtpFeedEngine<FakeFedEngine>, "feed hook detection");
// The fed fake with the runner-up hook: a slot's runner-up is its id + 1000 (wherever the id came from).
struct FakeRuEngine : FakeFedEngine {
    std::uint32_t feed2[kMtpFeedSlots]{};
    FakeMtpOut mtp_step_fed(const std::uint32_t* in_host, std::uint32_t in_slot, std::uint32_t out_slot, const float* hidden,
                            std::uint32_t pos, bool want_top) {
        const FakeMtpOut o = FakeFedEngine::mtp_step_fed(in_host, in_slot, out_slot, hidden, pos, want_top);
        if (want_top) feed2[out_slot] = feed[out_slot] + 1000U;
        return o;
    }
    void mtp_feed_put(std::uint32_t slot, const std::uint32_t* top) {
        feed[slot] = *top;
        feed2[slot] = *top + 1000U;
    }
    void mtp_feed_read2(std::uint32_t n, std::uint32_t* host, std::uint32_t* host2) {
        mtp_feed_read(n, host);
        std::memcpy(host2, feed2, n * 4U);
    }
};
static_assert(sp::MtpRunnerUpEngine<FakeRuEngine> && !sp::MtpRunnerUpEngine<FakeFedEngine>, "runner-up hook detection");
// The same fake with the KV-only rows hook: rows outside the trailing `outputs` get poisoned outputs (NaN hidden, a top id
// no other row produces), so any read of them changes a later call's hidden operand or a proposal.
struct FakeKvEngine : FakeEngine {
    using FakeEngine::mtp_forward;
    std::vector<std::pair<unsigned, bool>> kv_calls;  // (outputs, want_top) of every 6-argument call
    unsigned kv_only_rows = 0;
    FakeMtpOut mtp_forward(const std::uint32_t* t, const float* hidden, unsigned rows, unsigned pos0, bool want_top, unsigned outputs) {
        const FakeMtpOut o = mtp_forward(t, hidden, rows, pos0, want_top);
        kv_calls.emplace_back(outputs, want_top);
        for (unsigned r = 0; r + std::min(outputs, rows) < rows; ++r) {
            out_h[r * kH] = std::numeric_limits<float>::quiet_NaN();
            out_top[r] = 0xBADu;
            ++kv_only_rows;
        }
        return o;
    }
};
static_assert(!sp::MtpKvRowsEngine<FakeEngine> && sp::MtpKvRowsEngine<FakeKvEngine>, "KV-only rows hook detection");

// The fed fake with the verify pre-launch hooks: the async read snapshots the slots into staging (what the device copy
// sees in stream order); the wait returns that snapshot. `order` records a (async read), l (launch), w (wait).
struct FakePreEngine : FakeFedEngine {
    std::uint32_t staging[kMtpFeedSlots]{};
    std::string order;
    void mtp_feed_read_async(std::uint32_t n) {
        std::memcpy(staging, feed, n * 4U);
        order += 'a';
    }
    void mtp_feed_wait(std::uint32_t n, std::uint32_t* host) {
        ++feed_reads;
        std::memcpy(host, staging, n * 4U);
        order += 'w';
    }
};
static_assert(sp::MtpPrelaunchEngine<FakePreEngine> && !sp::MtpPrelaunchEngine<FakeFedEngine>, "pre-launch hook detection");
// The HIP Qwen 3.5 engine binds the device feed (declarations only: checkable without a HIP toolchain); its chain then reads
// the ids once per draft (the FakeFedEngine read counts below are the contract it implements). No pre-launch hooks yet.
static_assert(sp::MtpFeedEngine<strix::qwen35::HipEngine> && !sp::MtpPrelaunchEngine<strix::qwen35::HipEngine>,
              "HIP engine device-feed hooks");

// Pre-launch bookkeeping of one scenario run: launches, drafts whose launched ids differ from the returned ones, falls back.
struct PreLog {
    unsigned launches = 0, mismatches = 0, fallbacks = 0, prefix_mismatches = 0;
};

// One scripted sequence (flush chunks, chain steps, catch-up, copy prefixes, drafts without a flush, a k past the feed);
// returns every proposed id in order and the chain's synchronizing reads per draft (max). pre: every draft goes through
// draft_prelaunch with a launch that resolves the feed the way the verify's device gather does (slots read in stream
// order behind the draft), then overwrites those slots (later device work) before the chain waits for its ids.
template <class Eng>
std::vector<std::uint32_t> scenario(Eng& e, std::uint64_t& max_reads_per_draft, bool& fed, PreLog* pre = nullptr) {
    sp::MtpChain<Eng, HostDev> chain(e, false, 3, 8);
    fed = chain.device_feed();
    std::vector<std::uint32_t> all, out;
    max_reads_per_draft = 0;
    auto draft = [&](std::vector<std::uint32_t> prefix, std::uint32_t k) {
        const auto r0 = chain.host_reads();
        if (pre) {
            std::vector<std::uint32_t> launched;
            unsigned calls = 0;
            const sp::PrelaunchFn launch = [&](std::span<const std::uint32_t> pfx, const sp::DraftFeed& f) {
                ++calls;
                if constexpr (requires { e.order; }) e.order += 'l';
                if (!std::equal(pfx.begin(), pfx.end(), prefix.begin(), prefix.end())) ++pre->prefix_mismatches;
                launched.clear();
                for (std::uint32_t j = 0; j < f.k; ++j) {
                    if constexpr (requires { e.feed[0]; }) {
                        launched.push_back(f.slot[j] == sp::DraftFeed::kHost ? f.host_id[j] : e.feed[f.slot[j]]);
                        if (f.slot[j] != sp::DraftFeed::kHost) e.feed[f.slot[j]] = 0xDEADU;
                    }
                }
            };
            if (chain.draft_prelaunch(prefix, k, out, launch)) {
                pre->launches += calls;
                if (calls != 1 || launched != out) ++pre->mismatches;
            } else {
                if (calls != 0) ++pre->mismatches;
                ++pre->fallbacks;
                chain.draft(prefix, k, out);
            }
        } else {
            chain.draft(prefix, k, out);
        }
        max_reads_per_draft = std::max<std::uint64_t>(max_reads_per_draft, chain.host_reads() - r0);
        all.insert(all.end(), out.begin(), out.end());
        all.push_back(0xFFFFFFFFu);
    };
    auto verify_accept = [&](std::vector<std::uint32_t> emitted, float h) {
        std::vector<float> vh(emitted.size() * kH, 0.0F);
        for (std::size_t i = 0; i < emitted.size(); ++i) vh[i * kH] = h + float(i);
        FakeRows vr;
        vr.hidden_post = vr.hidden_pre = vh.data();
        chain.observe_verify(vr, static_cast<std::uint32_t>(emitted.size()));
        chain.accept(emitted);
    };
    const std::uint32_t prompt[5] = {11, 12, 13, 14, 15};
    std::vector<float> hid(5 * kH, 0.0F);
    for (unsigned i = 0; i < 5; ++i) hid[i * kH] = 10.0F * float(i);
    FakeRows pf;
    pf.hidden_post = pf.hidden_pre = hid.data();
    chain.observe_prefill(pf, 5, prompt, 99);
    draft({}, 4);              // flush 3 + 2 rows, 3 chain steps
    verify_accept({out[0], 77}, 100.0F);
    draft({}, 1);              // flush only
    verify_accept({out[0], 78, 79}, 200.0F);
    draft({8, 9}, 3);          // flush, 2 prefix steps, 2 chain steps
    draft({}, 2);              // no flush: draft 0 is the host d1, its step reads it by value
    draft({5}, 1);             // no flush, one prefix step, no chain step
    verify_accept({41}, 300.0F);
    draft({}, 70);             // k + 1 past the feed: host path
    return all;
}

// Long-prompt feed (SpecEngine::prefill_big) and K/V-only catch-up (MtpKvEngine): a fake whose outputs depend only on the
// row's position and input token, and which logs every MTP K/V write (position, successor token, hidden row).
struct KvWrite {
    unsigned pos;
    std::uint32_t token;
    float hidden0;
    bool operator==(const KvWrite&) const = default;
};
struct PosEngine {
    using Rows = FakeRows;
    using MtpOut = FakeMtpOut;
    Cfg cfg;
    std::vector<KvWrite> writes;
    std::vector<std::pair<unsigned, unsigned>> full_calls;  // (pos0, rows) of every mtp_forward
    unsigned head_calls = 0;
    std::vector<float> out_h;
    std::vector<std::uint32_t> out_top;
    const Cfg& config() const { return cfg; }
    void log(const std::uint32_t* t, const float* hidden, unsigned rows, unsigned pos0) {
        for (unsigned r = 0; r < rows; ++r) writes.push_back({pos0 + r, t[r], hidden[r * kH]});
    }
    FakeMtpOut mtp_forward(const std::uint32_t* t, const float* hidden, unsigned rows, unsigned pos0, bool want_top) {
        log(t, hidden, rows, pos0);
        full_calls.emplace_back(pos0, rows);
        head_calls += want_top ? 1U : 0U;
        out_h.assign(rows * kH, 0.0F);
        out_top.assign(rows, 0);
        for (unsigned r = 0; r < rows; ++r) {
            out_h[r * kH] = 2000.0F + float(pos0 + r) + 0.25F * float(t[r] % 4U);
            out_top[r] = 7000U + 3U * (pos0 + r) + t[r] % 5U;
        }
        return {want_top ? out_top.data() : nullptr, out_h.data(), out_h.data()};
    }
    void read_top(const FakeRows& o, unsigned rows, std::uint32_t* host) const { std::memcpy(host, o.top, rows * 4U); }
};
struct PosKvEngine : PosEngine {
    unsigned kv_rows = 0;
    void mtp_kv(const std::uint32_t* t, const float* hidden, unsigned rows, unsigned pos0) {
        log(t, hidden, rows, pos0);
        kv_rows += rows;
    }
};
struct PosRowsEngine : PosEngine {
    using PosEngine::mtp_forward;
    FakeMtpOut mtp_forward(const std::uint32_t* t, const float* hidden, unsigned rows, unsigned pos0,
                           bool want_top, unsigned outputs) {
        MC_CHECK(outputs == static_cast<unsigned>(want_top), "the narrowed MTP pass reads at most one row");
        if (sp::mtp_row_plan(rows, outputs, true).kv_only == rows) {
            log(t, hidden, rows, pos0);
            return {};  // no top or hidden output to read
        }
        return PosEngine::mtp_forward(t, hidden, rows, pos0, want_top);
    }
};
struct PosDev {
    template <class E> static float* alloc(E&, std::size_t n) { return new float[n](); }
    template <class E> static void release(E&, float* p) { delete[] p; }
    template <class E> static void copy(E&, float* d, const float* s, std::size_t n) { std::memcpy(d, s, n * sizeof(float)); }
};
static_assert(!sp::MtpKvEngine<FakeEngine> && !sp::MtpKvEngine<PosEngine> && sp::MtpKvEngine<PosKvEngine>, "kv hook detection");

struct FeedResult {
    std::vector<KvWrite> writes;
    std::vector<std::pair<unsigned, unsigned>> full_calls;
    std::vector<std::uint32_t> drafts;
    std::uint64_t rows = 0, kv_calls = 0, calls = 0;
    std::uint64_t calls0 = 0, kv0 = 0, rows0 = 0;  // after the prompt, before the first draft (the exe's spec[] snapshot)
    unsigned heads0 = 0;
};
// P prompt rows fed as windows of `win` rows (win = 0: one observe_prefill of all rows = prefill_big), then a draft of 4,
// one accept of 3 rows and a second draft (decode catch-up after the prompt).
template <class Eng>
FeedResult feed(unsigned P, unsigned win, bool kv, unsigned chunk = 3U, unsigned ring = 8U) {
    Eng e;
    sp::MtpChain<Eng, PosDev> chain(e, false, chunk, ring);
    chain.set_kv_catchup(kv);
    std::vector<std::uint32_t> prompt(P);
    std::vector<float> hid(std::size_t(P) * kH, 0.0F);
    for (unsigned i = 0; i < P; ++i) {
        prompt[i] = 100U + (i * 37U) % 91U;
        hid[std::size_t(i) * kH] = float(i) + 0.5F;
    }
    const std::uint32_t anchor = 4242;
    FakeRows pf;
    pf.hidden_post = pf.hidden_pre = hid.data();
    if (win == 0) {
        chain.observe_prefill(pf, P, prompt.data(), anchor);
    } else {
        for (unsigned p = 0; p < P; p += win) {
            const unsigned r = std::min(win, P - p);
            FakeRows w;
            w.hidden_post = w.hidden_pre = hid.data() + std::size_t(p) * kH;
            chain.observe_prefill(w, r, prompt.data() + p, p + r == P ? anchor : prompt[p + r]);
        }
    }
    FeedResult res;
    res.calls0 = chain.calls();
    res.kv0 = chain.kv_calls();
    res.rows0 = chain.rows();
    res.heads0 = e.head_calls;
    std::vector<std::uint32_t> out;
    chain.draft({}, 4, out);
    res.drafts = out;
    std::vector<float> vh(3 * kH, 0.0F);
    for (unsigned i = 0; i < 3; ++i) vh[i * kH] = 900.0F + float(i);
    FakeRows vr;
    vr.hidden_post = vr.hidden_pre = vh.data();
    chain.observe_verify(vr, 3);
    chain.accept(std::vector<std::uint32_t>{out[0], 61, 62});
    chain.draft({}, 3, out);
    res.drafts.insert(res.drafts.end(), out.begin(), out.end());
    res.writes = e.writes;
    res.full_calls = e.full_calls;
    res.rows = chain.rows();
    res.kv_calls = chain.kv_calls();
    res.calls = chain.calls();
    return res;
}
// The K/V each position ends with = its LAST write (chain steps write speculative rows that a later flush overwrites).
std::vector<KvWrite> final_kv(const std::vector<KvWrite>& w) {
    std::vector<KvWrite> last;
    for (const auto& x : w) {
        if (x.pos >= last.size()) last.resize(x.pos + 1, KvWrite{~0U, 0, 0.0F});
        last[x.pos] = x;
    }
    return last;
}
}  // namespace


// MTP round (MtpRoundEngine): MtpChain::draft_round over several chains gives each chain the ids its own draft() gives,
// with one pass per catch-up chunk / depth step and one id read. The fake is a function of (id, position, hidden).
struct PureEngine : FakeEngine {
    static std::uint32_t top_of(std::uint32_t t, std::uint32_t pos, float h) {
        return (t * 31U + pos * 7U + static_cast<std::uint32_t>(h)) % 1000U;
    }
    static float hid_of(std::uint32_t t, std::uint32_t pos, float h) { return std::fmod(h * 0.5F + float(t) + float(pos), 997.0F); }
    FakeMtpOut mtp_forward(const std::uint32_t* t, const float* hidden, unsigned rows, unsigned pos0, bool) {
        out_h.assign(rows * kH, 0.0F);
        out_top.assign(rows, 0);
        for (unsigned r = 0; r < rows; ++r) {
            out_top[r] = top_of(t[r], pos0 + r, hidden[r * kH]);
            out_h[r * kH] = hid_of(t[r], pos0 + r, hidden[r * kH]);
        }
        ++passes;
        return {out_top.data(), out_h.data(), out_h.data()};
    }
    struct MtpSlotRow {
        std::uint32_t slot = 0, pos = 0, host_id = 0;
        const std::uint32_t* dev_id = nullptr;
        const float* hidden = nullptr;
        float* hidden_out = nullptr;
        std::uint32_t* top_out = nullptr;
    };
    static constexpr std::uint32_t kMtpRoundFeed = 256;
    std::uint32_t round_feed[kMtpRoundFeed]{};
    unsigned passes = 0, round_reads = 0, max_rows = 0;
    void mtp_slot_rows(const MtpSlotRow* rows, std::uint32_t n, bool) {
        std::vector<std::uint32_t> top(n);
        std::vector<float> h(n);
        for (std::uint32_t r = 0; r < n; ++r) {  // inputs first, then outputs
            const std::uint32_t id = rows[r].dev_id ? *rows[r].dev_id : rows[r].host_id;
            top[r] = top_of(id, rows[r].pos, rows[r].hidden[0]);
            h[r] = hid_of(id, rows[r].pos, rows[r].hidden[0]);
        }
        for (std::uint32_t r = 0; r < n; ++r) {
            if (rows[r].top_out) *rows[r].top_out = top[r];
            if (rows[r].hidden_out) { std::fill(rows[r].hidden_out, rows[r].hidden_out + kH, 0.0F); rows[r].hidden_out[0] = h[r]; }
        }
        ++passes;
        max_rows = std::max(max_rows, n);
    }
    std::uint32_t* mtp_round_feed() { return round_feed; }
    void mtp_round_read(std::uint32_t n, std::uint32_t* host) { ++round_reads; std::memcpy(host, round_feed, n * 4U); }
};
struct PureDev {
    static float* alloc(PureEngine&, std::size_t n) { return new float[n](); }
    static void release(PureEngine&, float* p) { delete[] p; }
    static void copy(PureEngine&, float* d, const float* s, std::size_t n) { std::memcpy(d, s, n * sizeof(float)); }
};
static_assert(sp::MtpRoundEngine<PureEngine> && !sp::MtpRoundEngine<FakeEngine>, "round hook detection");
void round_drafts_equal_lane_drafts() {
    using Chain = sp::MtpChain<PureEngine, PureDev>;
    PureEngine round_e, lane_e;
    constexpr unsigned kLanes = 3;
    std::vector<std::unique_ptr<Chain>> rc, lc;
    for (unsigned i = 0; i < kLanes; ++i) {
        rc.push_back(std::make_unique<Chain>(round_e, false, 4, 64));
        lc.push_back(std::make_unique<Chain>(lane_e, false, 4, 64));
    }
    for (unsigned i = 0; i < kLanes; ++i) {  // prompts of 3, 5, 7 rows
        const unsigned rows = 3 + 2 * i;
        std::vector<std::uint32_t> tok(rows);
        std::vector<float> hid(rows * kH, 0.0F);
        for (unsigned r = 0; r < rows; ++r) { tok[r] = 10 + i * 5 + r; hid[r * kH] = float(i * 100 + r); }
        FakeRows pf;
        pf.hidden_post = pf.hidden_pre = hid.data();
        rc[i]->observe_prefill(pf, rows, tok.data(), 50 + i);
        lc[i]->observe_prefill(pf, rows, tok.data(), 50 + i);
    }
    const std::uint32_t slots[kLanes] = {0, 1, 2};
    for (unsigned round = 0; round < 4; ++round) {
        const std::uint32_t k[kLanes] = {3, round % 2 ? 1U : 4U, round == 2 ? 0U : 2U};
        std::vector<std::vector<std::uint32_t>> out(kLanes);
        Chain* chains[kLanes] = {rc[0].get(), rc[1].get(), rc[2].get()};
        const unsigned passes0 = round_e.passes;
        MC_CHECK(Chain::draft_round(round_e, chains, slots, k, out), "the round drafts");
        MC_CHECK(round_e.passes - passes0 <= 1 + 4 + 3, "one pass per chunk and per depth step (%u)", round_e.passes - passes0);
        // Retry before any verify rows are committed. The depth steps must
        // never replace the catch-up hidden row in either draft path.
        auto retry = out;
        MC_CHECK(Chain::draft_round(round_e, chains, slots, k, retry) && retry == out,
                 "round %u: a discarded draft retries at the committed hidden row", round);
        for (unsigned i = 0; i < kLanes; ++i) {
            std::vector<std::uint32_t> ref, again;
            if (k[i] != 0) {
                lc[i]->draft({}, k[i], ref);
                lc[i]->draft({}, k[i], again);
                MC_CHECK(again == ref, "round %u lane %u: host retry changed proposals", round, i);
            }
            MC_CHECK(out[i] == ref, "round %u lane %u: round drafts == lane drafts", round, i);
            // the verify keeps the first draft and a target id: both chains see the same commit
            if (k[i] == 0) continue;
            std::vector<float> vh(2 * kH, 0.0F);
            vh[0] = float(round * 10 + i);
            vh[kH] = float(round * 10 + i + 1);
            FakeRows v;
            v.hidden_post = v.hidden_pre = vh.data();
            const std::uint32_t emitted[2] = {ref[0], 7U + round};
            rc[i]->observe_verify(v, 2);
            lc[i]->observe_verify(v, 2);
            rc[i]->accept(emitted);
            lc[i]->accept(emitted);
        }
    }
    MC_CHECK(round_e.round_reads == 8 && round_e.max_rows <= 4, "one id read per round, chunks within rows_max");
    std::printf("mtp round: drafts equal per lane over 4 rounds, %u passes\n", round_e.passes);
}
namespace {

void resident_window_schedule() {
    using namespace strix::spec;
    const MtpResidentWindowLimits limits{3U,4U,60U,64U,true};
    if (!mtp_resident_window_fits(4U,limits) || !mtp_resident_window_fits(2U,limits) ||
        mtp_resident_window_fits(8U,limits) || mtp_resident_window_fits(3U,limits))
        throw std::runtime_error("resident target admitted the wrong physical owner");
    if (mtp_resident_window_fits(4U,{2U,4U,60U,64U,true}) ||
        mtp_resident_window_fits(4U,{3U,3U,60U,64U,true}) ||
        mtp_resident_window_fits(4U,{3U,4U,61U,64U,true}) ||
        mtp_resident_window_fits(4U,{3U,4U,65U,64U,true}) ||
        mtp_resident_window_fits(4U,{3U,4U,60U,64U,false}))
        throw std::runtime_error("resident target exceeded draft, budget, context or lineage limits");

    // Host-scalar programs: the decision equals the old whole-key rule (frontier included).
    const MtpWindowGraphKey key{4U,128U,64U,17U,18U,2U,{31U,32U,33U,34U,35U},
        MtpWindowFrontierSource::host_scalars,0U,0U};
    const MtpWindowFrontier frontier{60U,7U,42U};
    const MtpWindowGraphInstall installed{key,frontier};
    using Action=MtpWindowGraphAction;
    if (mtp_window_graph_action(false,nullptr,key,frontier)!=Action::eager ||
        mtp_window_graph_action(true,nullptr,key,frontier)!=Action::capture ||
        mtp_window_graph_action(true,&installed,key,frontier)!=Action::replay)
        throw std::runtime_error("MTP graph capture and replay selection differs");
    auto changed=key;
    auto moved=frontier;
    const auto rejects_replay=[&] {
        if (mtp_window_graph_action(true,&installed,changed,moved)!=Action::eager)
            throw std::runtime_error("MTP graph reused an executable for a changed binding or frontier");
        changed=key; moved=frontier;
    };
    ++changed.rows; rejects_replay();
    ++changed.capacity; rejects_replay();
    ++changed.execution; rejects_replay();
    ++changed.kernel_plan; rejects_replay();
    ++changed.vocabulary_rows; rejects_replay();
    ++changed.allocation_generation; rejects_replay();
    ++changed.bindings[2]; rejects_replay();
    ++moved.position; rejects_replay();
    ++moved.pending; rejects_replay();
    ++moved.continuation_epoch; rejects_replay();
    // A host-scalar key naming a packet is malformed: never captured.
    changed.frontier_packet=64U; changed.frontier_packet_generation=1U;
    if (mtp_window_graph_action(true,nullptr,changed,frontier)!=Action::eager)
        throw std::runtime_error("MTP host-scalar graph admitted a packet binding");
    changed=key;

    // Packet programs read the frontier on the device: replay across advancing frontiers.
    auto packet=key;
    packet.frontier_source=MtpWindowFrontierSource::continuation_packet;
    packet.frontier_packet=4096U; packet.frontier_packet_generation=9U;
    const MtpWindowGraphInstall packet_installed{packet,frontier};
    for (const MtpWindowFrontier next : {frontier,MtpWindowFrontier{57U,8U,43U},MtpWindowFrontier{0U,0U,0U}}) {
        if (mtp_window_graph_action(true,&packet_installed,packet,next)!=Action::replay)
            throw std::runtime_error("MTP packet graph recaptured or ran eager at an advanced frontier");
    }
    if (mtp_window_graph_action(true,&packet_installed,packet,MtpWindowFrontier{61U,0U,0U})!=Action::eager ||
        mtp_window_graph_action(true,nullptr,packet,MtpWindowFrontier{64U,0U,0U})!=Action::eager)
        throw std::runtime_error("MTP packet graph ran rows past the captured capacity");
    auto stale=packet; ++stale.frontier_packet_generation;
    auto moved_packet=packet; moved_packet.frontier_packet+=8U;
    if (mtp_window_graph_action(true,&packet_installed,stale,frontier)!=Action::eager ||
        mtp_window_graph_action(true,&packet_installed,moved_packet,frontier)!=Action::eager ||
        mtp_window_graph_action(true,&installed,packet,frontier)!=Action::eager ||
        mtp_window_graph_action(true,&packet_installed,key,frontier)!=Action::eager)
        throw std::runtime_error("MTP graph replayed across a packet lifetime or frontier source");
    auto invalid=packet;
    invalid.frontier_packet_generation=0U;
    if (mtp_window_graph_action(true,nullptr,invalid,frontier)!=Action::eager)
        throw std::runtime_error("MTP packet graph admitted a packet without a generation");
    invalid=packet; invalid.frontier_packet=4097U;
    if (mtp_window_graph_action(true,nullptr,invalid,frontier)!=Action::eager)
        throw std::runtime_error("MTP packet graph admitted a misaligned packet");
    invalid=packet; invalid.frontier_packet=0U;
    if (mtp_window_graph_action(true,nullptr,invalid,frontier)!=Action::eager)
        throw std::runtime_error("MTP packet graph admitted a missing packet");

    // Device-frontier programs read advancing positions/tokens from an owner-managed device buffer.
    auto device_frontier=key;
    device_frontier.frontier_source=MtpWindowFrontierSource::device_frontier;
    device_frontier.frontier_packet=8192U; device_frontier.frontier_packet_generation=3U;
    const MtpWindowGraphInstall df_installed{device_frontier,frontier};
    for (const MtpWindowFrontier next : {frontier,MtpWindowFrontier{0U,1U,0U},MtpWindowFrontier{59U,9U,0U},MtpWindowFrontier{60U,11U,0U}}) {
        if (mtp_window_graph_action(true,&df_installed,device_frontier,next)!=Action::replay)
            throw std::runtime_error("MTP device-frontier graph recaptured or ran eager at an advanced frontier");
    }
    if (mtp_window_graph_action(true,&df_installed,device_frontier,MtpWindowFrontier{61U,0U,0U})!=Action::eager ||
        mtp_window_graph_action(true,nullptr,device_frontier,MtpWindowFrontier{64U,0U,0U})!=Action::eager)
        throw std::runtime_error("MTP device-frontier graph ran rows past the captured capacity");
    auto df_stale=device_frontier; ++df_stale.frontier_packet_generation;
    auto df_moved=device_frontier; df_moved.frontier_packet+=8U;
    if (mtp_window_graph_action(true,&df_installed,df_stale,frontier)!=Action::eager ||
        mtp_window_graph_action(true,&df_installed,df_moved,frontier)!=Action::eager ||
        mtp_window_graph_action(true,&df_installed,packet,frontier)!=Action::eager ||
        mtp_window_graph_action(true,&df_installed,key,frontier)!=Action::eager)
        throw std::runtime_error("MTP device-frontier graph replayed across a frontier lifetime or source change");
    auto df_bad=device_frontier; df_bad.frontier_packet_generation=0U;
    if (mtp_window_graph_action(true,nullptr,df_bad,frontier)!=Action::eager)
        throw std::runtime_error("MTP device-frontier graph admitted a missing generation");
    df_bad=device_frontier; df_bad.frontier_packet=8193U;
    if (mtp_window_graph_action(true,nullptr,df_bad,frontier)!=Action::eager)
        throw std::runtime_error("MTP device-frontier graph admitted a misaligned frontier buffer");

    const std::array<std::uint32_t,3> proposals{2U,3U,4U};
    const std::array<std::uint32_t,4> reject{9U,3U,4U,5U}, partial{2U,9U,4U,5U}, accept{2U,3U,4U,5U};
    const std::array<std::uint32_t,1> eos{3U};
    if (greedy_verified_rows(proposals,reject,4U)!=1U ||
        greedy_verified_rows(proposals,partial,4U)!=2U ||
        greedy_verified_rows(proposals,accept,4U)!=4U ||
        greedy_verified_rows(proposals,accept,4U,eos)!=2U)
        throw std::runtime_error("resident target kept a rejected or stopped suffix");
}

// Resident windows whose PLE n-gram lookup collects the draft words mid-window, before the target fence.
// The drafter's mapped words still hold the previous chain until its readiness completes. The device
// acceptance and the target embeddings read the device draft words; the host batch inputs are the
// collected words. Cycle 1 accepts no draft, cycle 2 accepts one: the host must then agree with the
// device continuation packet (STRIX_MTP_CONTINUATION on) and every row the device plan keeps must be an
// accepted draft of the host inputs (off: HipMtpTargetHidden::accept_verified_prefix).
struct ResidentDrafter {
    std::vector<std::uint32_t> mapped;   // host-visible draft words (the draft head reply)
    std::vector<std::uint32_t> device;   // the chain's words on the drafter stream
    std::vector<std::uint32_t> host;     // chain_finish's copy (the greedy runtime's candidates)
    unsigned waits = 0;
    void submit(std::vector<std::uint32_t> words) { device = std::move(words); }
    void ready() { ++waits; mapped = device; }
    std::span<const std::uint32_t> collect() { host = mapped; return host; }
};
struct ResidentCycleOutcome {
    bool continuation_agrees = false;
    bool prefix_rows_accepted = false;
    std::uint32_t device_keep = 0;
};
ResidentCycleOutcome resident_cycle(ResidentDrafter& drafter, strix::spec::MtpResidentDraftCollection& collection,
    bool wait, std::uint64_t position, std::uint32_t pending, std::vector<std::uint32_t> drafts,
    const std::vector<std::uint32_t>& selected, std::uint64_t epoch, strix::GdnRowSpanControl& bank) {
    using namespace strix::spec;
    const auto rows = static_cast<std::uint32_t>(selected.size());
    const std::uint32_t budget = 256U;
    drafter.submit(std::move(drafts));
    collection.open();
    const auto take = [&] {
        return collection.take(rows - 1U, [&] { if (wait) drafter.ready(); }, [&] { return drafter.collect(); });
    };
    // PLE rows step (resident_row_tokens), then the completion hook (set_completed_inputs): one collection.
    const auto ple = take();
    if (!wait) drafter.ready(); // the target fence publishes the words only after the window completed
    const auto inputs = take();
    if (ple.data() != inputs.data() || !collection.collected())
        throw std::runtime_error("MTP resident collection is not single-shot");
    const DeviceWindowStops stops{nullptr, 0U};
    const auto device = plan_device_window_packet(position, epoch, pending, rows - 1U, rows, budget, bank,
        [&](std::size_t r) { return std::pair<std::uint32_t, std::uint32_t>{drafter.device[r], selected[r]}; }, stops);
    const auto verified = static_cast<std::uint32_t>(greedy_verified_rows(inputs, selected, rows));
    const DeviceWindowAcceptPlan host{position + verified, selected[verified - 1U], verified - 1U,
        strix::recur::commit_gdn_slot_prefix(bank, verified), verified == budget};
    ResidentCycleOutcome out;
    out.continuation_agrees = mtp_continuation_agrees(device, {host, epoch, host.next_position - 1U}, true);
    out.device_keep = device.plan.commit.pending_rows;
    out.prefix_rows_accepted = true;
    for (std::uint32_t r = 1; r < out.device_keep; ++r)
        out.prefix_rows_accepted = out.prefix_rows_accepted && inputs[r - 1U] == selected[r - 1U];
    bank = device.plan.commit;
    return out;
}

void resident_window_draft_collection() {
    // Depth 3, rows 4. Cycle 1 at 512: draft 0 rejected. Cycle 2 at 513: draft 0 accepted.
    const auto run = [](bool wait) {
        ResidentDrafter drafter;
        drafter.mapped = {900U, 901U, 902U}; // the previous chain's words
        strix::spec::MtpResidentDraftCollection collection;
        strix::GdnRowSpanControl bank{};
        const auto first = resident_cycle(drafter, collection, wait, 512U, 10U, {11U, 12U, 13U},
            {20U, 21U, 22U, 23U}, 1U, bank);
        const auto second = resident_cycle(drafter, collection, wait, 513U, 20U, {30U, 31U, 32U},
            {30U, 40U, 41U, 42U}, 2U, bank);
        return std::pair{first, second};
    };
    const auto fixed = run(true);
    if (!fixed.first.continuation_agrees || !fixed.first.prefix_rows_accepted || fixed.first.device_keep != 1U ||
        !fixed.second.continuation_agrees || !fixed.second.prefix_rows_accepted || fixed.second.device_keep != 2U)
        throw std::runtime_error("MTP resident window host inputs disagree with the device drafts");
    // Negative control: a collection that does not wait reads the previous chain. Cycle 1 hides it (no
    // draft is accepted on either side); cycle 2 reproduces both production failures.
    const auto stale = run(false);
    if (!stale.first.continuation_agrees || !stale.first.prefix_rows_accepted || stale.second.device_keep != 2U ||
        stale.second.continuation_agrees || stale.second.prefix_rows_accepted)
        throw std::runtime_error("MTP resident stale-collection control did not reproduce the defect");
    // A changed draft count is refused.
    strix::spec::MtpResidentDraftCollection collection;
    collection.open();
    std::vector<std::uint32_t> short_words{1U};
    bool refused = false;
    try {
        (void)collection.take(3U, [] {}, [&] { return std::span<const std::uint32_t>(short_words); });
    } catch (const std::logic_error&) { refused = true; }
    if (!refused) throw std::runtime_error("MTP resident collection admitted a changed draft count");
}

// The resident verify window defaults ON; OFF under YaRN and under the baseline resolution.
void resident_window_default() {
    using strix::spec::mtp_resident_window_default_on;
    if (!mtp_resident_window_default_on(false, false) || mtp_resident_window_default_on(true, false) ||
        mtp_resident_window_default_on(false, true) || mtp_resident_window_default_on(true, true))
        throw std::runtime_error("MTP resident window default differs from on / YaRN off / baseline off");
    if (strix::spec::MtpBaselineInput::baseline()) throw std::runtime_error("MTP baseline input defaults on");
    strix::spec::MtpBaselineInput::publish(true);
    const bool published = strix::spec::MtpBaselineInput::baseline();
    strix::spec::MtpBaselineInput::publish(false);
    if (!published || strix::spec::MtpBaselineInput::baseline())
        throw std::runtime_error("MTP baseline input publication is not read back");
}

void mtp_frontier_ring_schedule() {
    using namespace strix::spec;
    // Flag defaults on; explicit 0 turns it off, 1/unset keeps it on.
    MC_CHECK(strix::envcfg::parse_flag(nullptr, true, strix::EnvFlagMatch::exact) &&
             strix::envcfg::parse_flag("1", true, strix::EnvFlagMatch::exact) &&
             !strix::envcfg::parse_flag("0", true, strix::EnvFlagMatch::exact),
             "MTP frontier ring flag parsing");

    // Slot index wraps modulo kMtpFrontierRingDepth including across UINT64_MAX.
    for (std::uint64_t c = 0; c < 12U; ++c)
        MC_CHECK(mtp_frontier_ring_slot_index(c) == (c & kMtpFrontierRingMask), "ring slot index %llu", (unsigned long long)c);
    MC_CHECK(mtp_frontier_ring_slot_index(UINT64_MAX) == kMtpFrontierRingMask &&
             mtp_frontier_ring_slot_index(UINT64_MAX + 1ULL) == 0U, "ring slot index wrap");

    // Single captured graph replays across: cycle 1 (no packet), alternating continuation_slots[0]/[1],
    // device_token0 fallback, ring wrap-around, mismatched continuation fallback, and eager interruption.
    MtpFrontierRing ring{};
    std::array<MtpContinuationPacket, 2> continuation_slots{};
    std::uint64_t host_cursor = 0U;
    std::optional<MtpWindowGraphInstall> installed;
    constexpr std::uint32_t kDepth = 3U;
    constexpr std::uint64_t kCapacity = (1ULL << 32U) + 1024U;
    const auto make_key = [&](std::uint32_t vocab_rows) {
        return MtpWindowGraphKey{kDepth, vocab_rows, kCapacity, 17U, 18U, 2U,
            {31U, 32U, reinterpret_cast<std::uintptr_t>(&ring.active.token0), 0U, 0U},
            MtpWindowFrontierSource::continuation_packet,
            reinterpret_cast<std::uintptr_t>(&ring), 1U};
    };

    const auto run_cycle = [&](std::uint32_t vocab_rows, std::uint64_t pos0, std::uint32_t fallback_tok,
                               MtpContinuationRead cont, const std::uint32_t* dev_tok,
                               MtpWindowGraphAction expected_action) {
        const auto key = make_key(vocab_rows);
        const MtpWindowFrontier frontier{pos0, dev_tok ? 0U : fallback_tok, cont.epoch};
        const auto action = mtp_window_graph_action(true, installed ? &*installed : nullptr, key, frontier);
        MC_CHECK(action == expected_action, "unexpected frontier ring graph action");
        if (action == MtpWindowGraphAction::capture) installed = MtpWindowGraphInstall{key, frontier};
        if (action == MtpWindowGraphAction::capture || action == MtpWindowGraphAction::replay) {
            const auto idx = mtp_frontier_ring_slot_index(host_cursor);
            ring.slots[idx] = make_mtp_frontier_ring_slot(pos0, fallback_tok, kDepth, cont, dev_tok);
            resolve_mtp_frontier_ring(ring);
            ++host_cursor;
        }
        MC_CHECK(host_cursor == ring.device_cursor, "host/device frontier ring cursor diverged");
    };

    // Cycle 1: post-prefill, no continuation packet yet -> captures unified ring graph.
    const std::uint64_t base = (1ULL << 32U) + 100U;
    run_cycle(128U, base, 41U, {}, nullptr, MtpWindowGraphAction::capture);
    MC_CHECK(ring.active.matched == 0U && ring.active.token0 == 41U &&
             ring.active.positions[0] == base && ring.active.positions[1] == base + 1U &&
             ring.active.positions[2] == base + 2U, "cycle 1 fallback resolution");

    // Cycle 2: continuation slot[0] with epoch UINT64_MAX -> replays same graph!
    continuation_slots[0] = {{base + 3U, 77U, 1U, {2U, 1U}, false}, UINT64_MAX, base + 2U};
    run_cycle(128U, base + 2U, 77U,
        MtpContinuationRead{&continuation_slots[0], UINT64_MAX, 77U, {2U, 1U}},
        nullptr, MtpWindowGraphAction::replay);
    MC_CHECK(ring.active.matched == 1U && ring.active.token0 == 77U &&
             ring.active.positions[0] == base + 2U && ring.active.positions[2] == base + 4U,
             "cycle 2 continuation slot[0] replay");

    // Cycle 3: continuation slot[1] with epoch 1 (different packet address!) -> replays same graph!
    continuation_slots[1] = {{base + 7U, 88U, 3U, {4U, 0U}, false}, 1U, base + 6U};
    run_cycle(128U, base + 6U, 88U,
        MtpContinuationRead{&continuation_slots[1], 1U, 88U, {4U, 0U}},
        nullptr, MtpWindowGraphAction::replay);
    MC_CHECK(ring.active.matched == 1U && ring.active.token0 == 88U &&
             ring.active.positions[0] == base + 6U && ring.active.positions[2] == base + 8U,
             "cycle 3 continuation slot[1] replay");

    // Cycle 4: device_seed.input without continuation packet -> replays same graph!
    const std::uint32_t dev_token_word = 95U;
    run_cycle(128U, base + 9U, 12U, {}, &dev_token_word, MtpWindowGraphAction::replay);
    MC_CHECK(ring.active.matched == 0U && ring.active.token0 == 95U &&
             ring.active.positions[0] == base + 9U && ring.active.positions[2] == base + 11U,
             "cycle 4 device token fallback replay");

    // Cycle 5 (wraps ring cursor 4 -> slot 0): stale epoch/bank/terminal continuation falls back cleanly!
    continuation_slots[0] = {{base + 13U, 55U, 1U, {2U, 1U}, false}, 2U, base + 12U};
    run_cycle(128U, base + 12U, 55U,
        MtpContinuationRead{&continuation_slots[0], 999U, 55U, {2U, 1U}}, // wrong epoch
        nullptr, MtpWindowGraphAction::replay);
    MC_CHECK(ring.active.matched == 0U && ring.active.token0 == 55U &&
             ring.active.positions[0] == base + 12U && ring.active.positions[2] == base + 14U,
             "cycle 5 wrap-around mismatched continuation fallback");

    // Cycle 6: eager fallback (vocab grew) must NOT advance host_cursor or device_cursor.
    const auto saved_cursor = host_cursor;
    run_cycle(256U, base + 15U, 60U,
        MtpContinuationRead{&continuation_slots[0], 2U, 60U, {2U, 1U}},
        nullptr, MtpWindowGraphAction::eager);
    MC_CHECK(host_cursor == saved_cursor && ring.device_cursor == saved_cursor,
             "eager cycle advanced ring cursor");

    // Cycle 7: out-of-capacity frontier runs eager and keeps cursors aligned.
    run_cycle(128U, kCapacity - 2U, 61U, {}, nullptr, MtpWindowGraphAction::eager);
    MC_CHECK(host_cursor == saved_cursor && ring.device_cursor == saved_cursor,
             "out-of-capacity cycle advanced ring cursor");

    // Cycle 8: resuming replay after eager cycles continues at the exact next slot.
    continuation_slots[0] = {{base + 17U, 62U, 1U, {2U, 0U}, false}, 3U, base + 16U};
    run_cycle(128U, base + 16U, 62U,
        MtpContinuationRead{&continuation_slots[0], 3U, 62U, {2U, 0U}},
        nullptr, MtpWindowGraphAction::replay);
    MC_CHECK(ring.active.matched == 1U && ring.active.token0 == 62U &&
             ring.active.positions[0] == base + 16U && host_cursor == saved_cursor + 1U,
             "cycle 8 resume replay after eager");

    // Depth clamping above kMtpFrontierMaxPositions never overflows active.positions.
    MtpResolvedFrontier clamped{};
    resolve_mtp_frontier_slot(make_mtp_frontier_ring_slot(50U, 9U, kMtpFrontierMaxPositions + 7U), clamped);
    MC_CHECK(clamped.token0 == 9U && clamped.matched == 0U &&
             clamped.positions[0] == 50U &&
             clamped.positions[kMtpFrontierMaxPositions - 1U] == 50U + kMtpFrontierMaxPositions - 1U,
             "depth clamping");
}

} // namespace

int main() {
    // The top flag alone is insufficient. A teacher can read just the hidden
    // output, or it can leave the whole singleton to the cache writer.
    static_assert(sp::mtp_row_plan(1, 0, true).use_rows && sp::mtp_row_plan(1, 0, true).kv_only == 1);
    static_assert(!sp::mtp_row_plan(1, 1, true).use_rows && !sp::mtp_row_plan(1, ~0U, true).use_rows);
    static_assert(!sp::mtp_row_plan(1, 0, false).use_rows && sp::mtp_row_plan(1, 0, false).kv_only == 0);
    static_assert(sp::mtp_row_plan(8, 1, true).kv_only == 7 && sp::mtp_row_plan(8, ~0U, true).kv_only == 0);
    static_assert(!sp::mtp_row_plan(8, 0, false).use_rows && sp::mtp_row_plan(8, 0, false).kv_only == 0);
    resident_window_schedule();
    mtp_frontier_ring_schedule();
    resident_window_draft_collection();
    resident_window_default();
    resident_mtp_depth_policy();
    mtp_depth_policy_admission();
    {
        // The first eight teacher rows flush one at a time, including the
        // closing positions of two groups of four. Keep the ninth for output.
        const auto full = feed<PosEngine>(9U, 4U, false, 1U, 8U);
        const auto cached = feed<PosRowsEngine>(9U, 4U, false, 1U, 8U);
        MC_CHECK(cached.rows0 == 8U && !cached.full_calls.empty() && cached.full_calls.front().first == 8U,
                 "singleton teacher ran an unused output or lost the output row");
        MC_CHECK(full.writes == cached.writes && full.drafts == cached.drafts,
                 "singleton teacher changed a cache write or draft");
    }
    for (const auto rows : {128U, 512U, 1024U, 2048U, 4096U}) {
        const auto full = feed<PosEngine>(rows, 64U, false, 16U, 512U);
        const auto kv = feed<PosKvEngine>(rows, 64U, true, 16U, 512U);
        const auto narrowed = feed<PosRowsEngine>(rows, 64U, true, 16U, 512U);
        const auto flushed = ((rows - 1U) / 512U) * 512U;
        MC_CHECK(full.rows0 == flushed && full.calls0 == flushed / 16U && full.heads0 == 0U && narrowed.heads0 == 0U,
                 "prompt %u: only committed rows, no draft head before the first draft", rows);
        MC_CHECK(full.writes == kv.writes && full.drafts == kv.drafts &&
                 narrowed.writes == kv.writes && narrowed.drafts == kv.drafts,
                 "prompt %u: forced flushes preserve every K/V input and draft", rows);
    }
    round_drafts_equal_lane_drafts();
    joined_residual_chain();
    FakeEngine e;
    sp::MtpChain<FakeEngine, HostDev> chain(e, false, 3, 8);  // chunk 3 rows, ring 8
    // prefill: positions 0..4 with hidden first-element 10*pos, tokens 11..15, anchor 99 follows position 4
    const std::uint32_t prompt[5] = {11, 12, 13, 14, 15};
    std::vector<float> hid(5 * kH, 0.0F);
    for (unsigned i = 0; i < 5; ++i) hid[i * kH] = 10.0F * float(i);
    FakeRows pf;
    pf.hidden_post = pf.hidden_pre = hid.data();
    chain.observe_prefill(pf, 5, prompt, 99);
    MC_CHECK(e.calls.empty(), "lazy: nothing before the first draft");

    std::vector<std::uint32_t> out;
    chain.draft({}, 2, out);
    // flush: successors 12,13,14 | 15,99 at positions 0..4; the last chunk wants the top
    MC_CHECK(e.calls.size() == 2 + 1, "flush chunks 3+2 then one chain step: got %zu calls", e.calls.size());
    MC_CHECK(e.calls[0].pos0 == 0 && e.calls[0].tokens == std::vector<std::uint32_t>({12, 13, 14}) && !e.calls[0].want_top, "chunk 0");
    MC_CHECK(e.calls[0].hidden0 == std::vector<float>({0.0F, 10.0F, 20.0F}), "chunk 0 hidden rows");
    MC_CHECK(e.calls[1].pos0 == 3 && e.calls[1].tokens == std::vector<std::uint32_t>({15, 99}) && e.calls[1].want_top, "chunk 1");
    MC_CHECK(e.calls[1].hidden0 == std::vector<float>({30.0F, 40.0F}), "chunk 1 hidden rows");
    // d1 = prediction of the last flushed row (call 2, row 1) = 500 + 20 + 1; step feeds d1 at position 5 with carry = that row's hidden
    MC_CHECK(out.size() == 2 && out[0] == 521U, "first draft token is the last flushed row's prediction (%u)", out.empty() ? 0U : out[0]);
    MC_CHECK(e.calls[2].pos0 == 5 && e.calls[2].tokens == std::vector<std::uint32_t>({521}) && e.calls[2].want_top, "chain step");
    MC_CHECK(e.calls[2].hidden0[0] == 1000.0F + 20.0F + 1.0F, "carry = last flushed row hidden (%g)", double(e.calls[2].hidden0[0]));
    MC_CHECK(out[1] == 530U, "second draft = chain step prediction (%u)", out[1]);

    // verify of [anchor 99, 521, 530] accepted 2 rows: emitted = {521, 77}; the next draft catches up positions 5..6 (not 7)
    std::vector<float> vh(3 * kH, 0.0F);
    vh[0] = 100.0F; vh[kH] = 110.0F; vh[2 * kH] = 120.0F;
    FakeRows vr;
    vr.hidden_post = vr.hidden_pre = vh.data();
    chain.observe_verify(vr, 3);
    const std::uint32_t emitted[2] = {521, 77};
    chain.accept(emitted);
    const auto before = e.calls.size();
    chain.draft({}, 1, out);
    MC_CHECK(e.calls.size() == before + 1 && out.size() == 1, "one catch-up call, no chain step for k = 1");
    MC_CHECK(e.calls[before].pos0 == 5 && e.calls[before].tokens == std::vector<std::uint32_t>({521, 77}), "catch-up overwrites the speculative position");
    MC_CHECK(e.calls[before].hidden0 == std::vector<float>({100.0F, 110.0F}), "catch-up hidden rows are the verify rows");
    // prefix (copy tokens) is consumed by the chain: only the last step's prediction is used
    chain.draft(std::vector<std::uint32_t>({8, 9}), 1, out);
    const auto n = e.calls.size();
    MC_CHECK(e.calls[n - 2].pos0 == 7 && e.calls[n - 2].tokens[0] == 8 && !e.calls[n - 2].want_top, "prefix step 1 (no top)");
    MC_CHECK(e.calls[n - 1].pos0 == 8 && e.calls[n - 1].tokens[0] == 9 && e.calls[n - 1].want_top, "prefix step 2 (top)");
    MC_CHECK(out.size() == 1 && out[0] == 500U + unsigned(n) * 10U, "draft after a prefix = last prefix step prediction");
    // ring overflow flushes in order
    chain.reset();
    std::vector<float> big(20 * kH, 1.0F);
    std::vector<std::uint32_t> toks(20, 3);
    FakeRows br;
    br.hidden_post = br.hidden_pre = big.data();
    e.calls.clear();
    chain.observe_prefill(br, 20, toks.data(), 4);
    MC_CHECK(!e.calls.empty() && e.calls[0].pos0 == 0, "ring full forces an in-order flush from position 0");

    // device feed == host feed: same mtp calls (tokens, hidden rows, positions, want_top) and the same proposals
    FakeEngine he;
    FakeFedEngine fe;
    std::uint64_t host_reads = 0, fed_reads = 0;
    bool host_fed = true, fed_fed = false;
    const auto hp = scenario(he, host_reads, host_fed);
    const auto fp = scenario(fe, fed_reads, fed_fed);
    MC_CHECK(!host_fed && fed_fed, "feed detection: host %d fed %d", int(host_fed), int(fed_fed));
    MC_CHECK(hp == fp, "device-fed proposals differ from host-fed (%zu vs %zu ids)", hp.size(), fp.size());
    MC_CHECK(he.calls.size() == fe.calls.size(), "call count %zu vs %zu", he.calls.size(), fe.calls.size());
    for (std::size_t i = 0; i < he.calls.size(); ++i)
        MC_CHECK(he.calls[i].tokens == fe.calls[i].tokens && he.calls[i].hidden0 == fe.calls[i].hidden0 &&
                     he.calls[i].pos0 == fe.calls[i].pos0 && he.calls[i].want_top == fe.calls[i].want_top,
                 "call %zu differs", i);
    MC_CHECK(fed_reads == 70, "the k = 70 draft falls back to one read per position (max %llu)", (unsigned long long)fed_reads);
    MC_CHECK(host_reads == 70, "host path reads once per position (max %llu)", (unsigned long long)host_reads);
    // KV-only rows == every row computed: same calls, same proposals; flush chunks pass outputs 0, the final chunk 1
    {
        FakeEngine pe;
        FakeKvEngine ke;
        std::uint64_t pr = 0, kr = 0;
        bool pfed = false, kfed = false;
        const auto pp = scenario(pe, pr, pfed);
        const auto kp = scenario(ke, kr, kfed);
        MC_CHECK(pp == kp, "KV-only proposals differ (%zu vs %zu ids)", pp.size(), kp.size());
        MC_CHECK(pe.calls.size() == ke.calls.size(), "KV-only call count %zu vs %zu", pe.calls.size(), ke.calls.size());
        for (std::size_t i = 0; i < pe.calls.size(); ++i)
            MC_CHECK(pe.calls[i].tokens == ke.calls[i].tokens && pe.calls[i].hidden0 == ke.calls[i].hidden0 &&
                         pe.calls[i].pos0 == ke.calls[i].pos0 && pe.calls[i].want_top == ke.calls[i].want_top,
                     "KV-only call %zu differs (a poisoned row was read)", i);
        bool saw_none = false;
        for (const auto& [outputs, want_top] : ke.kv_calls) {
            MC_CHECK(outputs == (want_top ? 1U : 0U), "flush chunk outputs %u with want_top %d", outputs, int(want_top));
            saw_none = saw_none || outputs == 0U;
        }
        MC_CHECK(!ke.kv_calls.empty() && saw_none && ke.kv_only_rows > 0U, "KV-only hook engaged (%zu calls, %u rows)",
                 ke.kv_calls.size(), ke.kv_only_rows);
    }
    std::uint64_t fed_small = 0;
    {
        FakeFedEngine f2;
        sp::MtpChain<FakeFedEngine, HostDev> c2(f2, false, 3, 8);
        FakeRows p2;
        p2.hidden_post = p2.hidden_pre = hid.data();
        c2.observe_prefill(p2, 5, prompt, 99);
        c2.draft({}, 6, out);
        fed_small = c2.host_reads();
        MC_CHECK(f2.feed_reads == 1 && fed_small == 1, "a fed draft of 6 reads once (%u)", f2.feed_reads);
        const auto input = f2.calls[f2.calls.size() - 5U];
        const auto retry_step = f2.calls.size();
        c2.draft({}, 3, out);
        MC_CHECK(f2.calls[retry_step].pos0 == input.pos0 && f2.calls[retry_step].tokens == input.tokens &&
                     f2.calls[retry_step].hidden0 == input.hidden0, "device retry restores both id and hidden row");
        c2.set_device_feed(false);
        const auto before_off = c2.host_reads();
        c2.draft({}, 3, out);
        MC_CHECK(!c2.device_feed() && c2.host_reads() - before_off == 2, "rollback: host reads per step");
    }
    {  // long prompt: one observe_prefill of every row (prefill_big) == 32-row windows (prefill), call for call
        const unsigned P = 77;
        const auto a = feed<PosEngine>(P, 32, false), b = feed<PosEngine>(P, 0, false), c = feed<PosEngine>(P, 5, false);
        MC_CHECK(a.writes == b.writes && a.full_calls == b.full_calls && a.drafts == b.drafts, "prefill_big feed != windows feed");
        MC_CHECK(a.writes == c.writes && a.drafts == c.drafts, "window size changes the feed");
        // every prompt position is written once with its successor (tokens[i + 1], anchor for the last) and its own hidden
        const auto kvw = final_kv(a.writes);
        for (unsigned i = 0; i < P; ++i)
            MC_CHECK(kvw[i].pos == i && kvw[i].hidden0 == float(i) + 0.5F && kvw[i].token == (i + 1 < P ? 100U + ((i + 1) * 37U) % 91U : 4242U),
                     "prompt row %u: pos %u token %u hidden %.2f", i, kvw[i].pos, kvw[i].token, double(kvw[i].hidden0));
        // K/V-only catch-up: the same K/V per position, the same drafts; full calls only where an output is read
        const auto k = feed<PosKvEngine>(P, 0, true), kw = feed<PosKvEngine>(P, 32, true);
        MC_CHECK(final_kv(k.writes) == kvw && k.drafts == a.drafts, "kv catch-up changed the MTP K/V or the drafts");
        MC_CHECK(final_kv(kw.writes) == kvw && kw.drafts == a.drafts, "kv catch-up (windows) changed the K/V or the drafts");
        MC_CHECK(k.rows == a.rows && k.kv_calls > 0, "kv catch-up rows %llu vs %llu, kv calls %llu", (unsigned long long)k.rows,
                 (unsigned long long)a.rows, (unsigned long long)k.kv_calls);
        // counter split (kitfix 11-19, device d0): calls() counts full mtp_forward calls only; a K/V-only chunk counts in
        // kv_calls(). Full catch-up calls == kv run calls + kv-only calls, in total and in the decode window after the prompt
        // (the first draft flushes the residual ring: its non-final chunks are K/V-only), with the same rows.
        MC_CHECK(a.kv_calls == 0 && k.calls + k.kv_calls == a.calls && kw.calls + kw.kv_calls == a.calls,
                 "counter split: full %llu vs kv %llu + kv-only %llu", (unsigned long long)a.calls, (unsigned long long)k.calls,
                 (unsigned long long)k.kv_calls);
        MC_CHECK((k.calls - k.calls0) + (k.kv_calls - k.kv0) == a.calls - a.calls0 && k.rows - k.rows0 == a.rows - a.rows0 &&
                     k.kv_calls - k.kv0 > 0,
                 "decode window: full %llu vs kv %llu + kv-only %llu", (unsigned long long)(a.calls - a.calls0),
                 (unsigned long long)(k.calls - k.calls0), (unsigned long long)(k.kv_calls - k.kv0));
        unsigned prompt_full = 0;  // full calls that cover prompt rows: only the final chunk of the first draft's flush
        for (const auto& fc : k.full_calls) prompt_full += fc.first < P ? 1U : 0U;
        MC_CHECK(prompt_full == 1, "kv catch-up: %u full calls over the prompt (want 1)", prompt_full);
        unsigned inc_full = 0;
        for (const auto& fc : a.full_calls) inc_full += fc.first < P ? 1U : 0U;
        const unsigned forced = (P - 1) / 8, rest = P - 8 * forced;  // ring-full flushes of 8 rows (3 calls), then the draft's
        MC_CHECK(inc_full == forced * 3 + (rest + 2) / 3, "incumbent: %u full calls over the prompt (want %u)", inc_full,
                 forced * 3 + (rest + 2) / 3);
        // rollback: an engine with the hook but kv off issues exactly the incumbent calls
        const auto off = feed<PosKvEngine>(P, 0, false);
        MC_CHECK(off.writes == a.writes && off.full_calls == a.full_calls && off.drafts == a.drafts && off.kv_calls == 0, "kv off != incumbent");
        // an engine without the hook ignores the switch
        const auto nohook = feed<PosEngine>(P, 0, true);
        MC_CHECK(nohook.writes == a.writes && nohook.full_calls == a.full_calls && nohook.kv_calls == 0, "kv switch without hook");
        // default: K/V-only catch-up ON where the engine has the hook (device gate passed), the incumbent calls without it
        PosKvEngine ek;
        PosEngine ep;
        const sp::MtpChain<PosKvEngine, PosDev> dk(ek, false, 3, 8);
        const sp::MtpChain<PosEngine, PosDev> dp(ep, false, 3, 8);
        MC_CHECK(dk.kv_catchup() && !dp.kv_catchup(), "default kv catch-up: hook %d no-hook %d", int(dk.kv_catchup()), int(dp.kv_catchup()));
    }
    // verify pre-launch == device feed: same mtp calls, same proposals; the launched verify's ids (feed slots resolved at
    // launch) are exactly the drafted ids, the ids are read from the copy queued BEFORE the launch, one launch per draft.
    {
        FakePreEngine pe;
        PreLog log;
        std::uint64_t pre_reads = 0;
        bool pre_fed = false;
        const auto pp = scenario(pe, pre_reads, pre_fed, &log);
        MC_CHECK(pre_fed && pp == fp, "pre-launch proposals differ from device-fed (%zu vs %zu ids)", pp.size(), fp.size());
        MC_CHECK(pe.calls.size() == fe.calls.size(), "pre-launch call count %zu vs %zu", pe.calls.size(), fe.calls.size());
        for (std::size_t i = 0; i < fe.calls.size() && i < pe.calls.size(); ++i)
            MC_CHECK(fe.calls[i].tokens == pe.calls[i].tokens && fe.calls[i].hidden0 == pe.calls[i].hidden0 &&
                         fe.calls[i].pos0 == pe.calls[i].pos0 && fe.calls[i].want_top == pe.calls[i].want_top,
                     "pre-launch call %zu differs", i);
        MC_CHECK(log.mismatches == 0 && log.prefix_mismatches == 0, "launched ids differ from the drafts (%u, prefix %u)",
                 log.mismatches, log.prefix_mismatches);
        MC_CHECK(log.launches == 5 && log.fallbacks == 1, "5 pre-launched drafts + the k = 70 fallback (%u, %u)", log.launches,
                 log.fallbacks);
        // drafts 1-3 read (a l w), draft 4 (k = 2, no flush) reads (a l w), draft 5 (one prefix step) reads (a l w)
        MC_CHECK(pe.order == "alwalwalwalwalw", "async read before launch before wait (%s)", pe.order.c_str());
        // k = 1 without a flush or a prefix: draft 0 is the host d1, nothing to read; the launch gets it as a host row
        FakePreEngine p3;
        sp::MtpChain<FakePreEngine, HostDev> c3(p3, false, 3, 8);
        FakeRows p3r;
        p3r.hidden_post = p3r.hidden_pre = hid.data();
        c3.observe_prefill(p3r, 5, prompt, 99);
        c3.draft({}, 1, out);  // flush
        const auto d1 = out[0];
        sp::DraftFeed seen;
        const sp::PrelaunchFn grab = [&](std::span<const std::uint32_t>, const sp::DraftFeed& f) { seen = f; };
        p3.order.clear();
        MC_CHECK(c3.draft_prelaunch({}, 1, out, grab) && out.size() == 1 && out[0] == d1, "k = 1 pre-launch draft");
        MC_CHECK(seen.k == 1 && seen.slot[0] == sp::DraftFeed::kHost && seen.host_id[0] == d1 && p3.order.empty(),
                 "k = 1 host row, no read (%s)", p3.order.c_str());
        c3.set_device_feed(false);
        MC_CHECK(!c3.draft_prelaunch({}, 2, out, grab), "no device feed: pre-launch declined");
        FakeFedEngine f4;
        sp::MtpChain<FakeFedEngine, HostDev> c4(f4, false, 3, 8);
        MC_CHECK(!c4.draft_prelaunch({}, 2, out, grab), "engine without the pre-launch hooks: declined");
    }
    {  // token tree: the accepted path's verify rows (0, 2, 4) are caught up, not rows 0..2
        FakeEngine et;
        sp::MtpChain<FakeEngine, HostDev> ct(et, false, 3, 8);
        ct.observe_prefill(pf, 5, prompt, 99);
        ct.draft({}, 2, out);
        std::vector<float> th(5 * kH, 0.0F);
        for (unsigned i = 0; i < 5; ++i) th[i * kH] = 100.0F + 10.0F * float(i);
        FakeRows tr;
        tr.hidden_post = tr.hidden_pre = th.data();
        ct.observe_verify(tr, 5);
        const auto b0 = et.calls.size();
        const std::uint32_t bad_path[3] = {0, 1, 5}, bad_emitted[3] = {701, 702, 703};
        bool rejected = false;
        try {
            ct.accept_path(bad_emitted, bad_path);
        } catch (const std::invalid_argument&) {
            rejected = true;
        }
        MC_CHECK(rejected, "tree path outside the verification window is refused");
        const std::uint32_t path[3] = {0, 2, 4}, temitted[3] = {601, 602, 603};
        ct.accept_path(temitted, path);
        ct.draft({}, 1, out);
        MC_CHECK(et.calls.size() == b0 + 1 && et.calls[b0].tokens == std::vector<std::uint32_t>({601, 602, 603}), "tree catch-up tokens");
        MC_CHECK(et.calls[b0].hidden0 == std::vector<float>({100.0F, 120.0F, 140.0F}), "tree catch-up hidden = path rows");
        const std::uint32_t lin[2] = {0, 1}, lemitted[2] = {604, 605};  // a linear path = one copy, as accept()
        ct.observe_verify(tr, 5);
        ct.accept_path(lemitted, lin);
        const auto b1 = et.calls.size();
        ct.draft({}, 1, out);
        MC_CHECK(et.calls[b1].hidden0 == std::vector<float>({100.0F, 110.0F}), "linear path hidden");
        MC_CHECK(ct.runner_ups().empty(), "no runner-up hook: no runner-ups");
    }
    {  // runner-ups ride with the ids: flushed d1 (slot 0), copy-prefix prediction (slot 1), chain steps, host d1 reuse
        FakeRuEngine er;
        sp::MtpChain<FakeRuEngine, HostDev> cr(er, false, 3, 8);
        cr.observe_prefill(pf, 5, prompt, 99);
        auto aligned = [&](const char* what) {
            const auto ru = cr.runner_ups();
            MC_CHECK(ru.size() == out.size(), "%s: %zu runner-ups for %zu drafts", what, ru.size(), out.size());
            for (std::size_t j = 0; j < out.size(); ++j)
                MC_CHECK(ru[j] == out[j] + 1000U, "%s: runner-up %zu = %u for draft %u", what, j, ru[j], out[j]);
        };
        cr.draft({}, 4, out);
        aligned("flush + chain");
        cr.draft({}, 2, out);
        aligned("host d1, no flush");
        cr.draft(std::vector<std::uint32_t>({8, 9}), 3, out);
        aligned("copy prefix");
        cr.set_device_feed(false);
        cr.draft({}, 2, out);
        MC_CHECK(cr.runner_ups().empty(), "host-fed draft: no runner-ups");
    }
    {  // Every forced prefill chunk can wait, with the same frontier, inputs and output-bearing tail.
        for (const unsigned count : {9U, 16U, 17U, 24U, 25U}) {
            FakeEngine eager, lazy;
            sp::MtpChain<FakeEngine, HostDev> baseline(eager, false, 4, 8), deferred(lazy, false, 4, 8);
            std::vector<std::uint32_t> tokens(count);
            std::vector<float> hidden(count * kH);
            for (unsigned i = 0; i < count; ++i) {
                tokens[i] = i + 100;
                hidden[i * kH] = float(i + 1);
            }
            MC_CHECK(deferred.defer_prompt(count), "prompt fits staging");
            for (auto* c : {&baseline, &deferred}) {
                c->observe_prefill({nullptr, hidden.data(), nullptr}, count - 1, tokens.data(), tokens.back());
                c->observe_prefill({nullptr, hidden.data() + (count - 1) * kH, nullptr}, 1, &tokens.back(), 333);
                MC_CHECK(c->mtp_position() == count, "complete teacher frontier");
            }
            MC_CHECK(!eager.calls.empty() && lazy.calls.empty(), "only eager runs during prefill");
            deferred.settle_prompt();
            deferred.settle_prompt();
            MC_CHECK(lazy.calls.size() == eager.calls.size(), "replay forced chunks once");
            std::vector<std::uint32_t> eager_ids, lazy_ids;
            baseline.draft({}, 3, eager_ids);
            deferred.draft({}, 3, lazy_ids);
            MC_CHECK(eager_ids == lazy_ids && eager.calls.size() == lazy.calls.size(), "replay proposals");
            for (std::size_t i = 0; i < eager.calls.size(); ++i) {
                const auto& a = eager.calls[i];
                const auto& b = lazy.calls[i];
                MC_CHECK(a.tokens == b.tokens && a.hidden0 == b.hidden0 && a.pos0 == b.pos0 &&
                         a.want_top == b.want_top, "replay contents and call boundaries at %zu", i);
            }
        }
    }
    std::puts("spec_mtp_chain_tests: PASS");
    return 0;
}
