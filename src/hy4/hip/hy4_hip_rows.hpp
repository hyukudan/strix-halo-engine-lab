#pragma once
// Hy4-flash verify rows (host side): the contract of Forward::forward_rows / commit_rows, the cache-ring rewind replay,
// and the binding of the shared speculative layer (strix::spec BlockDrafter + Arbiter + BlockSpeculator through
// EngineVerifyTarget) over any forward with that contract.
//
// forward_rows(tokens[R]), 1 <= R <= kMaxVerifyRows: rows r = 0 .. R-1 at positions p0 + r in ONE pass, each row
// bitwise equal to what step(tokens[r]) gives at that position (class BASE: the same q8_rows FP32 forms with Rows = R,
// the same per-row A8 probe / down, attention per row at its own position). commit_rows(k), 0 <= k <= R: keep the first
// k rows (position p0 + k, token history cut); the device rows of the rejected positions are rewritten by the next pass
// before any read, which holds when every ring is sized for the verify rows (check_rewind below replays it).
// Home: src/hy4 (binding: Hy4 positions / rings data); the controller, proposer and Arbiter are shared (strix::spec).
#include "hy4/hip/hy4_hip_forward.hpp"
#include "hy4/hip/hy4_hip_plan.hpp"
#include "hy4/hy4_speculation.hpp"
#include "strix/decode_head_rows.hpp"
#include "strix/env_flags.hpp"
#include "strix/profile/decline.hpp"
#include "strix/spec/selector/arm_selector.hpp"
#include "strix/spec/selector/chain_arm.hpp"
#include "strix/spec/block/block_chain.hpp"
#include "strix/spec/block_parallel.hpp"
#include "strix/spec/cost/miss_budget_controller.hpp"
#include "strix/spec/lookup/suffix_tail.hpp"
#include "strix/spec/verify/chained_verify.hpp"
#include "strix/spec/verify/greedy_continuation.hpp"
#include "strix/spec/mtp/mtp_chain.hpp"
#include "strix/spec/verify/pair_round.hpp"
#include "strix/spec/selector/probe_policy.hpp"
#include "strix/session/slot_book.hpp"
#include "strix/token_sampling.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <iostream>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace strix::hy4::hipbind::rows {

// One slot's list and verification window. A packed pass may hold more rows:
// the Q8 projections and device greedy each run in narrow windows.
inline constexpr std::uint32_t kMaxVerifyRows = ::strix::decode::kQ8WindowRows;
inline constexpr std::uint32_t kMaxServeSlots = 64;
// Keep at least one full window beyond the live anchors.
[[nodiscard]] constexpr std::uint32_t serve_verify_rows(std::uint32_t slots) {
    return std::max(kMaxVerifyRows, slots + kMaxVerifyRows - 1U);
}
// Seeds of the speculative decode (the record route, strix-hy4-rows --mtp): the verify-pass byte model's bandwidth (GB/s)
// and the chain's stated confidence, the host oracle's prose conditionals P(run >= k) .714 .452 .197 .133 .034 .017.
inline constexpr double kVerifySeedGbps = 207.0;
inline constexpr double kVerifySeedInt4Gbps = 265.0;
inline constexpr std::array<double, 6> kChainSurvival{0.714, 0.633, 0.436, 0.675, 0.256, 0.5};
// DFly2 block arm seeds (estimated for the Q8_0 drafter and FAST head, refined online):
// flush = one block pass (embedding, 5 draft layers, the head over the rows), step = one correction slot.
// DFly2 v4.1 (split W_h/W_e logit correction, MALL-cached W_e + graphed tail) is nearly flat in k.
inline constexpr double kDflySeedStepMs = draft_data::block_step_ms, kDflySeedFlushMs = draft_data::block_flush_ms;
inline constexpr double kDflyV41SeedStepMs = 0.05, kDflyV41SeedFlushMs = 5.0;
inline constexpr double kDflyProbeMinTokens = draft_data::block_probe_min_tokens;
inline constexpr double kDflyProbeMinTokensPair = draft_data::block_probe_min_tokens_pair;
inline constexpr double kDflyV41ProbeMinTokens =
    ::strix::model_data::hy4_1_flash_int4::drafter::policy::block_probe_min_tokens;
inline constexpr double kDflyV41ProbeMinTokensPair =
    ::strix::model_data::hy4_1_flash_int4::drafter::policy::block_probe_min_tokens_pair;
// The selector's DFly2 arm starts from this stated confidence (conditional survival by depth, BlockDrafter::
// seed_chain_survival): without it the arm's Arbiter opens depth one frontier probe at a time and a probe episode measures
// only that cold start (measured code workload: 6 probe passes at 2.67 tokens / pass vs 3.88 for DFly2 alone). Flat 0.80 =
// the offline think acceptance E(7) 4.121 (1 + sum c^d, d = 1..7); code E(7) 4.637 is c ~0.86. The arm is probed
// only past kDflyProbeMinTokens (think / code regimes), where this prior holds; online counts refine it.
inline constexpr std::array<double, 7> kDflySurvival{0.80, 0.80, 0.80, 0.80, 0.80, 0.80, 0.80};
// Routed experts of a verify window in the shared A8 union rows form (each distinct expert read once, rows bitwise == the
// per-row loop). Off switch: STRIX_HY4_ROWS_EXPERT_UNION=0.
inline bool expert_union_enabled() {
    return strix::envcfg::flag("STRIX_HY4_ROWS_EXPERT_UNION", true);
}

// TP2 split verify head for greedy passes (each rank projects vocab/2 rows and exchanges 8 B/row finite picks).
// Off switch: STRIX_HY4_TP_VERIFY_SPLIT_HEAD=0 (both ranks must agree).
inline bool tp_verify_split_head_enabled() noexcept {
    return strix::envcfg::flag("STRIX_HY4_TP_VERIFY_SPLIT_HEAD", true);
}

// TP2 cross-node Engram ordinal sharding (Rank 0 -> {0,2}, Rank 1 -> {1,3} piggybacked on L0/L10 joins, 0 extra RTTs).
// Off switch: STRIX_HY4_ENGRAM_TP_SHARD=0 (both ranks must agree).
inline bool tp_engram_shard_enabled() noexcept {
    return strix::envcfg::flag("STRIX_HY4_ENGRAM_TP_SHARD", true);
}

// TP2 sharded DFly2 block drafter: split rank_head + lc_out across vocab halves between Rank 0 & Rank 1
// with 8 B/slot FinitePick swaps. Default on; clean rollback STRIX_HY4_TP_DFLY_SHARD=0 (both ranks must agree).
inline bool tp_dfly_shard_enabled() {
    return strix::envcfg::strict_flag("STRIX_HY4_TP_DFLY_SHARD", true);
}

// TP2 Push-2 85-collective column-split AllReduce plan (128 -> 85 joins on 42L Hy4: column-split attn_output,
// dense ffn_down, and MoE ffn_down_shexp + local routed pre-combine into 1 [R, hidden] AllReduce per sub-block).
// Default follows `fast_or_turbo` (off in EXACT so exact 128-gather parity stays bitwise untouched; on in FAST and TURBO,
// rollback STRIX_HY4_TP_ALLREDUCE85=0; opt-in STRIX_HY4_TP_ALLREDUCE85=1; both ranks must agree).
inline bool tp_allreduce85_enabled(bool fast_or_turbo = false) noexcept {
    return strix::envcfg::flag("STRIX_HY4_TP_ALLREDUCE85", fast_or_turbo, strix::EnvFlagMatch::exact);
}

// TP2/EP2 expert-ID sharding (IdEp2Plan: Rank 0 -> [0, experts/2), Rank 1 -> [experts/2, experts)).
// Opt-in safe (default false until gated/benchmarked; both ranks must agree). Halves resident routed expert RAM
// (-36.75 GiB/node on Hy4.1-INT4) and eliminates cross-rank duplicate expert reads on R=2..8 verify windows.
inline bool tp_ep2_enabled() {
    return strix::envcfg::strict_flag("STRIX_HY4_TP_EP2", false);
}

// TP2 INT8_G256 wire compression (strix/pair/int8_g256_wire.hpp).
// Precedence: STRIX_TP2_WIRE_INT8 (canonical shared lever) > STRIX_TP_INT8_WIRE (alias) > `turbo` default
// (off in EXACT/FAST so exact BF16/FP32 wire parity stays bitwise untouched; on in TURBO with =0 rollback).
inline bool tp_int8_wire_enabled(bool turbo = false) noexcept {
    if (const char* v = strix::envcfg::text("STRIX_TP2_WIRE_INT8"); v != nullptr && *v != '\0') {
        return strix::envcfg::parse_flag(v, turbo, strix::EnvFlagMatch::exact);
    }
    if (const char* v = strix::envcfg::text("STRIX_TP_INT8_WIRE"); v != nullptr && *v != '\0') {
        return strix::envcfg::parse_flag(v, turbo, strix::EnvFlagMatch::exact);
    }
    return turbo;
}

// Verify-row attention same-input Q8_0 projection group (attn_gate, attn_q_a, attn_kv_a_mqa, indexer.attn_k in one
// launch per <= 8-row window; bitwise == separate launches). Off switch: STRIX_HY4_VERIFY_ATTN_GROUP=0.
inline bool verify_attn_group_enabled() noexcept {
    return strix::envcfg::flag("STRIX_HY4_VERIFY_ATTN_GROUP", true);
}

// Verify-row FFN Q8_0 paired GLU + optional plain projection (ffn_routed_down + ffn_gate_shexp + ffn_up_shexp, or
// dense ffn_gate + ffn_up; bitwise == separate launches). Off switch: STRIX_HY4_VERIFY_Q8_GLU=0.
inline bool verify_q8_glu_enabled() noexcept {
    return strix::envcfg::flag("STRIX_HY4_VERIFY_Q8_GLU", true, strix::EnvFlagMatch::exact);
}

// O(1) incremental DualSam suffix-tail extension on Hy4 / Hy4.1-flash (default on; rollback: STRIX_HY4_SPEC_SUFFIX_TAIL=0).
inline bool suffix_tail_enabled() noexcept {
    return strix::envcfg::flag("STRIX_HY4_SPEC_SUFFIX_TAIL", true);
}

// Miss-budget width gating hook (default off, opt-in via STRIX_SPEC_MISS_BUDGET=1).
inline bool miss_budget_enabled() noexcept {
    return strix::envcfg::flag("STRIX_SPEC_MISS_BUDGET", false);
}

// Default-safe WP-5 suffix-tail adapter for Hy4 draft chains.
// Returns 0 when the chain is empty, on non-matching text, or when
// `max_total_rows` leaves no room beyond the anchor + existing chain.
[[nodiscard]] inline unsigned extend_hy4_suffix_tail(
    const spec::DualSam& sam, std::vector<std::uint32_t>& chain, unsigned max_total_rows,
    std::span<const double> verify_ms = {}, double survival = 1.0, double expected = 1.0, double prior = 1.0,
    unsigned min_match = 3U, unsigned wide_match = 8U, unsigned max_tail = spec::kSamMaxDraft) {
    const unsigned cap = std::min(max_total_rows, spec::kSpecMaxVerifyRows);
    if (chain.empty() || cap <= chain.size() + 1U || max_tail == 0U) return 0U;
    std::vector<double> costs;
    std::span<const double> cost_span;
    if (verify_ms.size() >= cap) {
        costs.resize(std::size_t{cap} + 1U, 0.0);
        for (unsigned r = 1U; r <= cap; ++r) costs[r] = verify_ms[r - 1U];
        cost_span = costs;
    } else {
        costs.resize(std::size_t{cap} + 1U, 0.0);
        const double denom = static_cast<double>(std::max(1U, cap - 1U));
        for (std::size_t r = 1U; r < costs.size(); ++r)
            costs[r] = 1.0 + static_cast<double>(r - 1U) / denom;
        cost_span = costs;
    }
    spec::SuffixTailPolicy policy{cost_span};
    policy.survival = survival;
    policy.expected = expected;
    policy.prior = prior;
    policy.max_total_rows = cap;
    policy.min_match = min_match;
    policy.wide_match = wide_match;
    policy.max_tail = max_tail;
    return spec::append_suffix_tail(sam, chain, policy);
}

// Default-safe wrapper around spec::MissBudgetController for Hy4's draft/verify path.
// When disabled, limit() returns `room` untouched and observe() is a no-op.
class Hy4MissBudgetHook {
public:
    explicit Hy4MissBudgetHook(bool enabled = false) noexcept : enabled_(enabled) {}
    [[nodiscard]] bool enabled() const noexcept { return enabled_; }
    [[nodiscard]] unsigned limit(unsigned room) const noexcept {
        return enabled_ ? controller_.limit(room) : room;
    }
    void observe(spec::MissSample sample, unsigned rows, unsigned accepted, double plain_ms) noexcept {
        if (!enabled_) return;
        controller_.observe(sample, rows, accepted, plain_ms);
    }

private:
    bool enabled_ = false;
    spec::MissBudgetController controller_{};
};

// The decode step's device position words of a row at position p: {position, rope slot of its group, closing group, 0}.
[[nodiscard]] constexpr std::array<std::uint32_t, 4> position_words(std::uint32_t p, std::uint32_t ratio) {
    return {p, p / ratio * ratio, p / ratio, 0U};
}
// A row at position p closes its indexer group when p is the group's last slot: only those rows pool / rotate / store a
// group key; every row stores its token key. The verify window issues the token keys of all R rows as one launch set and
// runs the group tail for the closing rows only, in row order (the per-row loop's order).
[[nodiscard]] constexpr bool closes_group(std::uint32_t p, std::uint32_t ratio) {
    return (p + 1U) % ratio == 0U;
}
// A window has an Engram row that is masked (pad token) when any of its tokens[p0 .. p0 + R) is the pad: masked rows leave
// the stream untouched, so such a window keeps the per-row path (the batched launch has no per-row skip).
[[nodiscard]] inline bool window_has_pad(std::span<const std::uint32_t> tokens, std::uint32_t p0, std::uint32_t R, std::uint32_t pad) {
    for (std::uint32_t r = 0; r < R; ++r)
        if (tokens[std::size_t{p0} + r] == pad) return true;
    return false;
}
// Rows form of a next-token block call (Forward::nextn_rows): the call's rows run in chunks through the verify rows form;
// the chunk starting at row `off` of an R-row call holds min(R - off, verify_rows) rows (verify_rows < 2: one row per
// chunk = the per-row loop). Every row r of the call keeps its own pinned position slot r (no host sync inside a call).
[[nodiscard]] constexpr std::uint32_t nextn_chunk(std::uint32_t off, std::uint32_t R, std::uint32_t verify_rows) {
    return off >= R ? 0U : std::min(R - off, std::max(1U, verify_rows));
}
// Rows one launch / one pass may write ahead of the oldest live key: the caches are sized for the larger of the batched
// prompt window and the verify rows.
[[nodiscard]] constexpr std::uint32_t cache_rows(std::uint32_t prompt_rows, std::uint32_t verify_rows) {
    return std::max({1U, prompt_rows, verify_rows});
}

// Host replay of every ring a layer keeps (sliding latent ring: window keys; indexer token-key ring: the own group's
// keys, which the group pool also reads): plain decode up to p0, one verify pass of R rows (all rows stored before any
// row reads, the order of forward_rows), commit k, then the following plain positions until every rejected slot has
// been rewritten. Every read must find the key of the position it asks for. Returns "" or the first clobber.
[[nodiscard]] inline std::string check_rewind(const Config& c, std::uint32_t layer, std::uint32_t context, std::uint32_t max_rows,
                                              std::uint32_t verify_rows) {
    const auto k = layer_caches(c, layer, context, max_rows);
    struct Ring { std::uint32_t slots; std::uint32_t span; const char* name; };  // span: keys a read covers ending at q
    std::vector<Ring> rings;
    if (c.indexed.at(layer) == 0U) rings.push_back({k.latent.ring, c.window, "latent window ring"});
    else rings.push_back({k.token_keys.ring, 0U, "indexer token ring"});
    for (const auto& ring : rings) {
        if (ring.slots == 0U) continue;  // indexed by position: a rejected row is rewritten before any later read
        const std::uint32_t ratio = c.index_ratio == 0U ? 1U : c.index_ratio;
        const auto first_read = [&](std::uint32_t q) {
            return ring.span ? (q + 1U > ring.span ? q + 1U - ring.span : 0U) : q / ratio * ratio;
        };
        for (std::uint32_t R = 1; R <= verify_rows; ++R)
            for (std::uint32_t kept = 1; kept <= R; ++kept)
                for (std::uint32_t p0 : {2U * ring.slots + 1U, 2U * ring.slots + 2U, 2U * ring.slots + 3U, 2U * ring.slots + 4U}) {
                    if (p0 + 2U * R + 1U >= context) return "context too small for the replay";
                    std::vector<std::uint32_t> owner(ring.slots, ~0U);
                    const auto write = [&](std::uint32_t q) { owner[q % ring.slots] = q; };
                    const auto read = [&](std::uint32_t q) -> std::string {
                        for (std::uint32_t x = first_read(q); x <= q; ++x)
                            if (owner[x % ring.slots] != x)
                                return std::string(ring.name) + ": layer " + std::to_string(layer) + " R " + std::to_string(R) +
                                       " kept " + std::to_string(kept) + " query " + std::to_string(q) + " key " +
                                       std::to_string(x) + " clobbered by " + std::to_string(owner[x % ring.slots]);
                        return {};
                    };
                    for (std::uint32_t q = 0; q < p0; ++q) write(q);
                    for (std::uint32_t r = 0; r < R; ++r) write(p0 + r);  // the pass stores every row first
                    for (std::uint32_t r = 0; r < R; ++r)
                        if (auto e = read(p0 + r); !e.empty()) return e;
                    for (std::uint32_t q = p0 + kept; q < p0 + R + 1U; ++q) {  // after commit: the plain redo
                        write(q);
                        if (auto e = read(q); !e.empty()) return e;
                    }
                }
    }
    return {};
}

// ---- shared speculative layer over a forward with the rows contract ------------------------------------------------
// ---- native MTP drafter: the shared MtpChain (strix/spec/mtp_chain.hpp) over a forward with the next-token block ----
// Fwd additionally: config().hidden, kNextnRows, nextn_rows(tokens, hidden, rows, pos0, want_top, outputs) -> {top, hidden_pre,
// hidden_post}, read_ids(top, n, host) (synchronises), rows_hidden() (device rows of the last forward_rows pass: the
// target's output_norm hidden = the teacher input), set_prompt_hidden(sink), alloc_f32 / free_f32 / copy_f32_async.
template <class Fwd>
class MtpEngine {
public:
    struct Cfg { std::uint32_t hidden = 0; };
    struct Rows {
        const std::uint32_t* top = nullptr;
        const float* hidden_pre = nullptr;
        const float* hidden_post = nullptr;
    };
    using MtpOut = Rows;
    explicit MtpEngine(Fwd& f) : f_(f) { cfg_.hidden = f.config().hidden; }
    [[nodiscard]] const Cfg& config() const { return cfg_; }
    void read_top(const Rows& r, std::uint32_t n, std::uint32_t* host) { f_.read_ids(r.top, n, host); }
    MtpOut mtp_forward(const std::uint32_t* next, const float* hidden, std::uint32_t rows, std::uint32_t pos0, bool want_top) {
        const auto o = f_.nextn_rows(next, hidden, rows, pos0, want_top);
        return {o.top, o.hidden_pre, o.hidden_post};
    }
    // MtpKvRowsEngine (strix/spec/mtp_chain.hpp): only the trailing `outputs` rows' top / hidden are read.
    MtpOut mtp_forward(const std::uint32_t* next, const float* hidden, std::uint32_t rows, std::uint32_t pos0, bool want_top,
                       std::uint32_t outputs) {
        const auto o = f_.nextn_rows(next, hidden, rows, pos0, want_top, outputs);
        return {o.top, o.hidden_pre, o.hidden_post};
    }
    float* alloc_f32(std::size_t n) { return f_.alloc_f32(n); }
    void free_f32(float* p) { f_.free_f32(p); }
    void copy_f32_async(float* d, const float* src, std::size_t n) { f_.copy_f32_async(d, src, n); }

private:
    Fwd& f_;
    Cfg cfg_;
};
template <class Fwd>
using MtpDrafter = spec::MtpChain<MtpEngine<Fwd>, spec::EngineChainDev>;

// ---- multi-slot: the engine contract of the shared packed slot cohort (strix/serve/packed_slot_cohort.hpp, with the
// shared per-lane MTP drafts strix/serve/slot_mtp_drafts.hpp) over a forward with slots. Fwd additionally:
// configure_slots(n, prefill_cap), reset_slot, forward_slots(groups, n, tokens, eager) -> device output_norm rows,
// commit_slots(accept), bind_slot (the MTP chain's slot), rows_greedy() (the rows pass's ids, host), rows_logits_device(),
// slot_prompt_logits() (host logits of a lone prompt piece's last row), read_f32, has_nextn(), config().vocab. A lone
// prompt piece keeps the ordinary prefill path. When eligible, prompt groups may use the same rows pass as decode.
// A slot pass's Rows carry no device ids (top == nullptr: read_top answers from the pass's host ids); the
// next-token block's rows carry its device ids. Glue only: the schedule, acceptance and drafting are the shared cohort's.
template <class Fwd>
class SlotEngine {
public:
    static constexpr std::uint32_t kMaxSlotWindow = kMaxVerifyRows;
    struct Cfg { std::uint32_t hidden = 0, vocab = 0; };
    using Rows = typename MtpEngine<Fwd>::Rows;
    using MtpOut = Rows;

    SlotEngine(Fwd& f, std::uint32_t prefill_cap) : f_(f), mtp_(f), prefill_cap_(prefill_cap) {
        cfg_.hidden = f.config().hidden;
        cfg_.vocab = f.config().vocab;
    }
    [[nodiscard]] const Cfg& config() const { return cfg_; }
    [[nodiscard]] std::uint32_t vocab() const { return cfg_.vocab; }
    [[nodiscard]] std::uint32_t max_positions() const { return f_.max_positions(); }
    [[nodiscard]] std::uint32_t prefill_cap() const { return prefill_cap_; }
    [[nodiscard]] Fwd& forward() { return f_; }
    [[nodiscard]] bool lone_slot(std::uint32_t slot) const { return live_ == 1U && active_.at(slot); }
    void configure_slots(std::uint32_t n) {
        f_.configure_slots(n, prefill_cap_);
        active_.assign(n, false);
    }
    void reset_slot(std::uint32_t slot) {
        f_.reset_slot(slot);
        if (active_.at(slot)) return;
        active_[slot] = true;
        if (++live_ == 2U && f_.has_dfly() && !reported_decline_) {
            ::strix::profile::record_decline({"dfly", "on", "off", ::strix::profile::DeclineOrigin::request,
                ::strix::profile::decline_regime("decode", max_positions(), live_), dfly_live_decline}, std::cerr);
            reported_decline_ = true;
        }
    }
    void release_slot(std::uint32_t slot) {
        if (active_.at(slot)) --live_;
        active_[slot] = false;
    }
    // `prompts` leading groups committed at once, then decode groups pending until commit_slots; picks = every row's
    // greedy id (a prompt piece: its last row's, from the piece's last-row logits by the first-max rule).
    void forward_slots(std::span<const session::SlotRows> groups, std::span<const std::uint32_t> ids, std::uint32_t prompts,
                       std::span<std::uint32_t> picks) {
        const auto n = static_cast<std::uint32_t>(groups.size());
        const float* hidden = f_.forward_slots(groups.data(), n, ids.data(), prompts);
        rows_ = {nullptr, hidden, hidden};
        prompt_ = prompts == 1U && n == 1U;
        if (prompt_) {
            const auto& logits = f_.slot_prompt_logits();
            if (logits.size() != cfg_.vocab) throw std::logic_error("hy4 slots: prompt piece logits");
            std::fill(picks.begin(), picks.end(), 0U);
            picks.back() = static_cast<std::uint32_t>(std::ranges::max_element(logits) - logits.begin());
            return;
        }
        const auto greedy = f_.rows_greedy();
        if (greedy.size() < picks.size()) throw std::logic_error("hy4 slots: greedy rows of the slot pass");
        std::copy_n(greedy.begin(), picks.size(), picks.begin());
    }
    [[nodiscard]] Rows slot_rows() const { return rows_; }
    void read_slot_logits(std::uint32_t row, std::span<float> out) {
        if (prompt_) {  // only the piece's last row is asked (PackedSlotCohort::read_final_logits)
            const auto& logits = f_.slot_prompt_logits();
            std::copy_n(logits.begin(), std::min(out.size(), logits.size()), out.begin());
            return;
        }
        f_.read_f32(f_.rows_logits_device() + std::size_t{row} * cfg_.vocab, std::min<std::size_t>(out.size(), cfg_.vocab), out.data());
    }
    // GPU sampling hook for PackedSlotCohort (--slots > 1): avoids R x vocab D2H logit copies on sampled requests.
    std::uint32_t sample_slot_row(std::uint32_t row, TokenSampler& sampler, std::uint64_t position)
        requires requires(Fwd& f, std::span<std::uint32_t> ids) { f.sample_verify_rows(row, sampler, position, ids); } {
        if (prompt_) {
            return sampler.decide(f_.slot_prompt_logits(), position, nullptr).token;
        }
        std::uint32_t id{};
        if (!f_.sample_verify_rows(row, sampler, position, std::span(&id, 1))) {
            std::vector<float> host(cfg_.vocab);
            read_slot_logits(row, host);
            return sampler.decide(host, position, nullptr).token;
        }
        sampler.count(TokenDecision{id});
        return id;
    }
    bool sample_slot_window(std::uint32_t row, TokenSampler& sampler, std::uint64_t first,
                            std::span<std::uint32_t> ids)
        requires requires(Fwd& f) { f.sample_verify_rows(row, sampler, first, ids); } {
        if (prompt_) return false;
        return f_.sample_verify_rows(row, sampler, first, ids);
    }
    void commit_slots(std::span<const std::uint32_t> keep) {
        f_.commit_slots(keep.data());
    }
    void read_top(const Rows& r, std::uint32_t n, std::uint32_t* host) {
        if (r.top != nullptr) return f_.read_ids(r.top, n, host);
        const auto greedy = f_.rows_greedy();
        if (greedy.size() < n) throw std::logic_error("hy4 slots: greedy rows of the slot pass");
        std::copy_n(greedy.begin(), n, host);
    }
    [[nodiscard]] bool has_mtp() const { return f_.has_nextn(); }
    using MtpSlotRow = Forward::MtpSlotRow;
    static constexpr std::uint32_t kMtpRoundFeed = Forward::kMtpRoundFeed;
    void mtp_slot_rows(const MtpSlotRow* input, std::uint32_t count, bool post)
        requires requires(Fwd& f) { f.mtp_slot_rows(std::span(input, count), post); } {
        f_.mtp_slot_rows(std::span(input, count), post);
    }
    std::uint32_t* mtp_round_feed() requires requires(Fwd& f) { f.mtp_round_feed(); } { return f_.mtp_round_feed(); }
    void mtp_round_read(std::uint32_t count, std::uint32_t* host)
        requires requires(Fwd& f) { f.mtp_round_read(count, host); } {
        f_.mtp_round_read(count, host);
    }
    void select_mtp_slot(std::uint32_t slot) { f_.bind_slot(slot); }
    MtpOut mtp_forward(const std::uint32_t* next, const float* hidden, std::uint32_t rows, std::uint32_t pos0, bool want_top) {
        return mtp_.mtp_forward(next, hidden, rows, pos0, want_top);
    }
    MtpOut mtp_forward(const std::uint32_t* next, const float* hidden, std::uint32_t rows, std::uint32_t pos0, bool want_top,
                       std::uint32_t outputs) {
        return mtp_.mtp_forward(next, hidden, rows, pos0, want_top, outputs);
    }
    float* alloc_f32(std::size_t n) { return f_.alloc_f32(n); }
    void free_f32(float* p) { f_.free_f32(p); }
    void copy_f32_async(float* d, const float* src, std::size_t n) { f_.copy_f32_async(d, src, n); }

private:
    Fwd& f_;
    MtpEngine<Fwd> mtp_;
    std::uint32_t prefill_cap_;
    Cfg cfg_;
    Rows rows_{};
    bool prompt_ = false;
    std::vector<bool> active_;
    std::uint32_t live_ = 0;
    bool reported_decline_ = false;
};

// The MTP drafter of one sequence. The teacher pass over the prompt rides on prefill: install(prompt) before
// f.prefill(prompt) routes every prompt row's hidden into the chain's ring (row i's successor = prompt[i + 1]); the last
// row waits for the anchor (finish_prompt). Teacher = the target's output_norm hidden, chain = the block's own
// shared_head_norm output (the numerics the host oracle selected by acceptance: hy4_dfly mtp).
// The prompt pass's view of a drafter fed by the prompt rows' hidden (MtpSource, DflySource): install(prompt) before the
// prefill routes the rows' output_norm hidden through Forward::set_prompt_hidden; finish_prompt(anchor) after it.
class PromptFeed {
public:
    virtual ~PromptFeed() = default;
    virtual void install(std::span<const std::uint32_t> prompt) = 0;
    virtual void finish_prompt(std::uint32_t anchor) = 0;
    virtual void defer_prompt(std::size_t) {}
};

template <class Fwd>
class MtpSource final : public PromptFeed {
public:
    explicit MtpSource(Fwd& f, bool defer_wide = false)
        : f_(f), eng_(f), chain_(eng_, false, Fwd::kNextnRows), defer_wide_(defer_wide) {}
    ~MtpSource() override {
        f_.set_prompt_hidden({});
        if (last_) f_.free_f32(last_);
    }
    MtpSource(const MtpSource&) = delete;
    MtpSource& operator=(const MtpSource&) = delete;
    void install(std::span<const std::uint32_t> prompt) override {
        prepare(prompt);
        f_.set_prompt_hidden([this](const float* rows, std::uint32_t p0, std::uint32_t n) { feed(rows, p0, n); });
    }
    // install() without the sink (a shared sink calls feed(); ArmsFeed).
    void prepare(std::span<const std::uint32_t> prompt) {
        if (prompt.empty()) throw std::invalid_argument("hy4 rows: MTP prompt is empty");
        prompt_.assign(prompt.begin(), prompt.end());
        base_ = f_.position();
        fed_ = 0;
        if (!last_) last_ = f_.alloc_f32(f_.config().hidden);
        // The prompt windows write the block's K/V themselves when the chain's positions are the prompt's.
        if constexpr (requires { f_.set_prompt_kv(true, true); })
            f_.set_prompt_kv(chain_.mtp_position() == base_, defer_wide_);
        else if constexpr (requires { f_.set_prompt_kv(true); })
            f_.set_prompt_kv(chain_.mtp_position() == base_);
    }
    // After f.prefill(prompt): anchor = the greedy id after the prompt (the last prompt row's successor).
    void finish_prompt(std::uint32_t anchor) override {
        if (fed_ != prompt_.size()) throw std::logic_error("hy4 rows: MTP prompt rows not all fed by prefill");
        if constexpr (requires { f_.settle_prompt_kv(); }) f_.settle_prompt_kv();
        f_.set_prompt_hidden({});
        const typename MtpEngine<Fwd>::Rows o{nullptr, nullptr, last_};
        chain_.observe_prefill(o, 1U, &prompt_.back(), anchor);
    }
    [[nodiscard]] MtpDrafter<Fwd>& chain() { return chain_; }
    void defer_prompt(std::size_t rows) override { (void)chain_.defer_prompt(rows); }
    void feed(const float* rows, std::uint32_t p0, std::uint32_t n) {
        if (p0 != base_ + fed_ || std::size_t{fed_} + n > prompt_.size()) throw std::logic_error("hy4 rows: MTP prompt rows out of order");
        const std::uint32_t* toks = prompt_.data() + fed_;
        const bool tail = std::size_t{fed_} + n == prompt_.size();
        const std::uint32_t head = tail ? n - 1U : n;  // rows whose successor is known now
        std::uint32_t written = 0;  // leading rows whose block K/V the prompt window wrote (Forward::set_prompt_kv)
        if constexpr (requires { f_.prompt_kv_rows(); }) written = f_.prompt_kv_rows();
        if (written != 0U && written != head) throw std::logic_error("hy4 rows: MTP prompt K/V rows differ from the known successors");
        if (written != 0U) {
            chain_.skip_prefill_rows(written);
        } else if (head) {
            const typename MtpEngine<Fwd>::Rows o{nullptr, nullptr, rows};
            chain_.observe_prefill(o, head, toks, prompt_[fed_ + head]);
        }
        if (tail) f_.copy_f32_async(last_, rows + std::size_t{n - 1U} * f_.config().hidden, f_.config().hidden);
        fed_ += n;
    }

private:
    Fwd& f_;
    MtpEngine<Fwd> eng_;
    MtpDrafter<Fwd> chain_;
    std::vector<std::uint32_t> prompt_;
    bool defer_wide_;
    std::uint32_t base_ = 0, fed_ = 0;
    float* last_ = nullptr;
};

// ---- DFly2 block drafter: the shared ParallelBlockDrafter (strix/spec/block_parallel.hpp, preset hy4_dfly2) over
// Forward::dfly_block. Fwd additionally: dfly_block(anchor, pos, k, out) (synchronises), dfly_hidden(device row, predecessor position),
// rows_hidden(), set_prompt_hidden(sink), position(). The drafter changes which rows are verified, never an emitted id.
template <class Fwd>
[[nodiscard]] inline spec::BlockPolicy resolve_dfly_policy(const Fwd& f) {
    if constexpr (requires { f.dfly_policy(); }) return f.dfly_policy();
    else return spec::hy4_dfly2();
}

template <class Fwd, bool Slotted = false>
class DflyForward final : public spec::BlockForward {
public:
    explicit DflyForward(Fwd& f, std::uint32_t slot = 0U) : f_(f), slot_(slot) {}
    void set_pair_leader(spec::pair_round::PairVerifyLeader* lead) noexcept { pair_leader_ = lead; }
    void forward(const spec::BlockRequest& req, std::vector<std::uint32_t>& proposals, std::vector<float>& confidence) override {
        const auto policy = resolve_dfly_policy(f_);
        if (req.prefix != 0U && !policy.prefix_in_block)
            throw std::logic_error("hy4 dfly: block rows (no prefix rows)");
        const std::size_t expected_rows = req.k == 0U ? 0U : std::size_t{spec::rows_needed(policy, req.prefix, req.k)};
        if (req.k == 0U || req.ids.size() != expected_rows || req.ids.size() < std::size_t{1U} + req.prefix)
            throw std::logic_error("hy4 dfly: block rows");
        proposals.resize(req.k);
        if constexpr (Slotted) f_.bind_slot(slot_);
        if (f_.dfly_confidence()) confidence.resize(req.k);
        float* const conf = confidence.empty() ? nullptr : confidence.data();
        const auto prefix = req.prefix != 0U ? req.ids.subspan(1U, req.prefix) : std::span<const std::uint32_t>{};
        if (pair_leader_ != nullptr)
            pair_leader_->announce_block_draft(req.ids[0], req.anchor_pos, prefix, req.k);
        if (req.prefix != 0U) {
            if constexpr (requires {
                    f_.dfly_block(req.ids[0], static_cast<std::uint32_t>(req.anchor_pos), req.k, proposals.data(), conf, prefix);
                }) {
                f_.dfly_block(req.ids[0], static_cast<std::uint32_t>(req.anchor_pos), req.k, proposals.data(), conf, prefix);
            } else {
                throw std::logic_error("hy4 dfly: forward does not accept prefix rows");
            }
        } else {
            f_.dfly_block(req.ids[0], static_cast<std::uint32_t>(req.anchor_pos), req.k, proposals.data(), conf);
        }
        if (pair_leader_ != nullptr)
            pair_leader_->record_draft_hash(proposals);
    }
    // KV share: the new anchor's predecessor is row emitted.size() - 1 of the last verify pass (its output_norm hidden)
    void accept(std::span<const std::uint32_t> emitted) override {
        if (emitted.empty()) throw std::logic_error("hy4 dfly: accept without emitted ids");
        // Packed commit already retained this lane's final accepted row, including when a different arm ran.
        if constexpr (!Slotted) {
            if constexpr (requires { f_.dfly_hidden(f_.rows_hidden(), f_.position()); })
                f_.dfly_hidden(f_.rows_hidden() + (emitted.size() - 1U) * std::size_t{f_.config().hidden}, f_.position() - 1U);
            else
                throw std::logic_error("hy4 dfly: non-slotted forward requires dfly_hidden/rows_hidden/position");
        }
    }

private:
    Fwd& f_;
    std::uint32_t slot_;
    spec::pair_round::PairVerifyLeader* pair_leader_ = nullptr;
};

template <class Fwd>
[[nodiscard]] inline spec::BlockPolicy dfly_policy_for(const Fwd& f, std::uint32_t block = 0U) {
    return spec::block_chain::override_block_policy(resolve_dfly_policy(f), block, kMaxVerifyRows);
}

// The DFly2 drafter of one sequence: the prompt pass hands it the last prompt row's hidden (Forward::set_prompt_hidden,
// rows in prompt order), finish_prompt(anchor) starts the block drafter at the anchor's position.
template <class Fwd>
class DflySource final : public PromptFeed {
public:
    DflySource(Fwd& f, std::uint32_t block) : f_(f), policy_(dfly_policy_for(f, block)), fwd_(f), drafter_(policy_, fwd_) {}
    ~DflySource() override {
        if constexpr (requires { f_.set_prompt_hidden({}); }) f_.set_prompt_hidden({});
    }
    DflySource(const DflySource&) = delete;
    DflySource& operator=(const DflySource&) = delete;
    // Preset v4.0 policy with `block` rows (0: the preset's); kept for callers without a bound Forward.
    [[nodiscard]] static spec::BlockPolicy policy(std::uint32_t block) {
        return spec::block_chain::override_block_policy(spec::hy4_dfly2(), block, kMaxVerifyRows);
    }
    void install(std::span<const std::uint32_t> prompt) override {
        if constexpr (requires { f_.set_prompt_hidden({}); f_.position(); f_.dfly_hidden(nullptr, 0U); }) {
            prepare(prompt);
            f_.set_prompt_hidden([this](const float* rows, std::uint32_t p0, std::uint32_t n) { feed(rows, p0, n); });
        } else {
            throw std::logic_error("hy4 dfly: DflySource requires prompt-hidden forward");
        }
    }
    void prepare(std::span<const std::uint32_t> prompt) {
        if (prompt.empty()) throw std::invalid_argument("hy4 dfly: prompt is empty");
        size_ = static_cast<std::uint32_t>(prompt.size());
        base_ = f_.position();
        fed_ = 0;
    }
    void feed(const float* rows, std::uint32_t p0, std::uint32_t n) {
        if (p0 != base_ + fed_ || fed_ + n > size_) throw std::logic_error("hy4 dfly: prompt rows out of order");
        fed_ += n;
        if (fed_ == size_) f_.dfly_hidden(rows + std::size_t{n - 1U} * f_.config().hidden, p0 + n - 1U);
    }
    void finish_prompt(std::uint32_t anchor) override {
        if constexpr (requires { f_.set_prompt_hidden({}); }) f_.set_prompt_hidden({});
        if (fed_ != size_) throw std::logic_error("hy4 dfly: prompt rows not all fed by prefill");
        drafter_.start(anchor, std::uint64_t{base_} + size_);
    }
    [[nodiscard]] spec::ParallelBlockDrafter& chain() { return drafter_; }
    [[nodiscard]] DflyForward<Fwd>& forward() noexcept { return fwd_; }

private:
    Fwd& f_;
    spec::BlockPolicy policy_;
    DflyForward<Fwd> fwd_;
    spec::ParallelBlockDrafter drafter_;
    std::uint32_t size_ = 0, base_ = 0, fed_ = 0;
};

// Both drafters fed by one prompt pass (the forward has one prompt-hidden sink): the per-regime selector's arms.
template <class Fwd>
class ArmsFeed final : public PromptFeed {
public:
    ArmsFeed(Fwd& f, MtpSource<Fwd>& mtp, DflySource<Fwd>& dfly) : f_(f), mtp_(mtp), dfly_(dfly) {}
    ~ArmsFeed() override { f_.set_prompt_hidden({}); }
    ArmsFeed(const ArmsFeed&) = delete;
    ArmsFeed& operator=(const ArmsFeed&) = delete;
    void install(std::span<const std::uint32_t> prompt) override {
        mtp_.prepare(prompt);
        dfly_.prepare(prompt);
        f_.set_prompt_hidden([this](const float* rows, std::uint32_t p0, std::uint32_t n) {
            mtp_.feed(rows, p0, n);
            dfly_.feed(rows, p0, n);
        });
    }
    void finish_prompt(std::uint32_t anchor) override {
        mtp_.finish_prompt(anchor);
        dfly_.finish_prompt(anchor);
    }
    void defer_prompt(std::size_t rows) override { mtp_.defer_prompt(rows); }

private:
    Fwd& f_;
    MtpSource<Fwd>& mtp_;
    DflySource<Fwd>& dfly_;
};

// The next-token block tensor-parallel for one decode (Forward::set_nextn_tp), the one-node form again after it.
template <class Fwd>
class NextnTp {
public:
    NextnTp(Fwd& f, bool on) : f_(f), on_(on) {
        if (on_) f_.set_nextn_tp(true);
    }
    ~NextnTp() {
        if (on_) f_.set_nextn_tp(false);
    }
    NextnTp(const NextnTp&) = delete;
    NextnTp& operator=(const NextnTp&) = delete;

private:
    Fwd& f_;
    bool on_;
};

// Sharded DFly2 across TP2 ranks for one decode (Forward::set_dfly_tp), restored to one-node form after it.
template <class Fwd>
class DflyTp {
public:
    DflyTp(Fwd& f, bool on) : f_(f), on_(on) {
        if (on_) {
            if constexpr (requires { f_.set_dfly_tp(true); }) f_.set_dfly_tp(true);
        }
    }
    ~DflyTp() {
        if (on_) {
            if constexpr (requires { f_.set_dfly_tp(false); }) f_.set_dfly_tp(false);
        }
    }
    DflyTp(const DflyTp&) = delete;
    DflyTp& operator=(const DflyTp&) = delete;

private:
    Fwd& f_;
    bool on_;
};

template <class Fwd>
class DflyPairBind {
public:
    DflyPairBind(DflyForward<Fwd>& df, spec::pair_round::PairVerifyLeader* lead) : df_(df), bound_(lead != nullptr) {
        if (bound_) df_.set_pair_leader(lead);
    }
    ~DflyPairBind() {
        if (bound_) df_.set_pair_leader(nullptr);
    }
    DflyPairBind(const DflyPairBind&) = delete;
    DflyPairBind& operator=(const DflyPairBind&) = delete;

private:
    DflyForward<Fwd>& df_;
    bool bound_;
};

template <class Fwd>
[[nodiscard]] inline spec::pair_round::BlockFollow make_dfly_block_follow(Fwd& f) {
    spec::pair_round::BlockFollow bf;
    bf.on_commit = [&f](std::uint32_t committed) {
        if constexpr (requires { f.dfly_hidden(f.rows_hidden(), f.position()); }) {
            f.dfly_hidden(f.rows_hidden() + std::size_t{committed - 1U} * std::size_t{f.config().hidden},
                          f.position() - 1U);
        }
    };
    bf.draft = [&f](std::uint32_t anchor, std::uint64_t anchor_pos, std::span<const std::uint32_t> prefix,
                    std::uint32_t k, std::vector<std::uint32_t>& out) {
        out.resize(k);
        if (!prefix.empty()) {
            if constexpr (requires {
                    f.dfly_block(anchor, static_cast<std::uint32_t>(anchor_pos), k, out.data(), nullptr, prefix);
                }) {
                f.dfly_block(anchor, static_cast<std::uint32_t>(anchor_pos), k, out.data(), nullptr, prefix);
            } else {
                throw std::logic_error("hy4 dfly: follower forward does not accept prefix rows");
            }
        } else {
            f.dfly_block(anchor, static_cast<std::uint32_t>(anchor_pos), k, out.data(), nullptr);
        }
    };
    return bf;
}

// Verify target of the chain arm: the rows contract plus the chain's view of each pass (the committed rows' hidden).
template <class Fwd>
class RowsTarget final : public spec::VerifyTarget {
public:
    explicit RowsTarget(Fwd& f, MtpDrafter<Fwd>* chain = nullptr) : f_(f), chain_(chain) {}
    [[nodiscard]] bool supports_row_rule(bool sampled) const override { return !sampled || kScores; }
    void set_row_rule(const spec::RowRule& rule) override {
        rule_ = rule;
        if constexpr (kDeviceSampling) {
            if (rule_.sampled()) sampler_.emplace(rule_.make_sampler());
            else sampler_.reset();
        }
    }
    void set_first_position(std::uint64_t position) override { first_position_ = position; }
    void verify(std::span<const std::uint32_t> tokens, std::vector<std::uint32_t>& greedy) override {
        verify_rows(tokens, greedy, false, rule_.sampled());
        if (rule_.sampled()) {
            if constexpr (kDeviceSampling) {
                if (f_.sample_verify_rows(0U, *sampler_, first_position_, greedy)) return;
            }
            spec::select_linear_rows(tokens.subspan(1), greedy, [&](std::uint32_t row) {
                return rule_.row_token(logits(row), first_position_ + row);
            });
        }
    }
    void verify_rows(std::span<const std::uint32_t> tokens, std::vector<std::uint32_t>& greedy, bool scores,
                     bool device_scores = false) {
        const auto t0 = std::chrono::steady_clock::now();
        if constexpr (requires { f_.forward_rows(tokens, scores, device_scores); })
            f_.forward_rows(tokens, scores, device_scores);  // synchronises
        else
            f_.forward_rows(tokens, scores);  // synchronises
        verify_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        const auto g = f_.rows_greedy();
        const auto R = static_cast<std::uint32_t>(tokens.size());
        if (g.size() < R) throw std::logic_error("hy4 rows: verify greedy rows");
        greedy.assign(g.begin(), g.begin() + R);
        if constexpr (requires { f_.rows_hidden(); f_.free_f32(nullptr); })
            if (chain_) chain_->observe_verify(typename MtpEngine<Fwd>::Rows{nullptr, nullptr, f_.rows_hidden()}, R);
    }
    std::span<const float> logits(std::uint32_t row) {
        if constexpr (kScores) {
            logits_.resize(f_.config().vocab);
            f_.read_f32(f_.rows_logits_device() + std::size_t(row) * logits_.size(), logits_.size(), logits_.data());
            return logits_;
        }
        throw std::logic_error("Hy4 target cannot read verification logits");
    }
    void commit(std::uint32_t k) override { f_.commit_rows(k); }
    [[nodiscard]] double verify_ms() const noexcept { return verify_ms_; }  // wall of the verify passes (receipt)

private:
    static constexpr bool kDeviceSampling = requires(Fwd& f, TokenSampler& sampler, std::span<std::uint32_t> ids) {
        f.sample_verify_rows(0U, sampler, std::uint64_t{}, ids);
    };
    static constexpr bool kScores = requires(Fwd& f, float* host) {
        f.read_f32(f.rows_logits_device(), std::size_t{}, host);
        f.config().vocab;
    };
    Fwd& f_;
    MtpDrafter<Fwd>* chain_;
    spec::RowRule rule_;
    std::optional<TokenSampler> sampler_;
    std::uint64_t first_position_ = 0;
    std::vector<float> logits_;
    double verify_ms_ = 0.0;
};

struct SpecOptions {
    spec::RowRule row_rule;
    std::uint32_t max_rows = kMaxVerifyRows;  // anchor + drafts per pass
    std::vector<double> verify_ms;            // seeds ms[R - 1], R = 1 .. max_rows
    std::uint32_t trace = 0;                  // first steps printed by the caller from SpecResult::steps
    // chain arm (spec_decode with an MtpSource): the drafter's wall seeds (block row + head; the first step after a pass
    // also flushes the committed rows) and its stated confidence, conditional survival by depth (the host oracle's
    // acceptance) weighted as pseudo-observations; the Arbiter refines both online and prices the copy / chain / hybrid arms.
    double chain_step_ms = 6.1, chain_flush_ms = 9.6;
    std::vector<double> chain_survival;
    double survival_weight = 8.0;
    bool copy = draft_data::lookup;  // the copy source (and the hybrid copy + chain block); false = chain only
    // tensor-parallel pair: the next-token block runs on both ranks with their shares (Forward::set_nextn_tp; rank 1 replays
    // the draft rounds on its own chain); false = the one-node block on rank 0 while rank 1 waits. Both ranks must agree.
    bool draft_tp = true;
    // tensor-parallel pair: sharded DFly2 splits rank_head + lc_out across vocab halves between Rank 0 & Rank 1
    // (Forward::set_dfly_tp; rank 1 replays kBlockDraft rounds). Default false until enabled by TP2 launcher when
    // STRIX_HY4_TP_DFLY_SHARD=1 and dfly_supports_tp_shard(). Both ranks must agree.
    bool dfly_tp = false;
    // O(1) incremental DualSam suffix-tail extension (default on; rollback: STRIX_HY4_SPEC_SUFFIX_TAIL=0) and
    // miss-budget width gating (STRIX_SPEC_MISS_BUDGET=1, default off).
    bool suffix_tail = suffix_tail_enabled();
    bool miss_budget = miss_budget_enabled();
    std::optional<spec::MoeVerifyCost> online_seed{};
    bool estimated_verify = false;  // Let live observations refine startup estimates, including TP at context zero.
};
// Exact prompt rows are a Hy4 adapter over the same target used by both launchers.
template <class Fwd>
std::vector<float> prefill_verify_rows(Fwd& f, std::span<const std::uint32_t> prompt, std::uint32_t width, bool feed) {
    const auto& c = f.config();
    struct Staging {
        Fwd& f;
        float* rows;
        ~Staging() { if (rows) f.free_f32(rows); }
    } staged{f, feed ? f.alloc_f32(std::size_t{width} * c.hidden) : nullptr};
    std::vector<float> last;
    const auto size = static_cast<std::uint32_t>(prompt.size());
    for (std::uint32_t pos = 0; pos < size;) {
        const auto n = std::min(width, size - pos);
        const bool tail = pos + n == size;
        f.forward_rows(prompt.subspan(pos, n), tail);
        if (feed) f.copy_f32_async(staged.rows, f.rows_hidden(), std::size_t{n} * c.hidden);
        if (tail) {
            const auto& logits = f.rows_logits();
            last.assign(logits.end() - static_cast<std::ptrdiff_t>(c.vocab), logits.end());
        }
        f.commit_rows(n);
        if (feed) f.feed_prompt_hidden(staged.rows, pos, n);
        pos += n;
    }
    return last;
}

inline std::vector<double> parse_verify_seeds(const std::string& text) {
    std::vector<double> seeds;
    std::string_view remaining(text);
    for (;;) {
        const auto comma = remaining.find(',');
        const auto part = remaining.substr(0, comma);
        double ms = 0;
        const auto result = std::from_chars(part.data(), part.data() + part.size(), ms);
        if (result.ec != std::errc{} || result.ptr != part.data() + part.size() || !std::isfinite(ms) || ms <= 0)
            throw std::invalid_argument("--verify-ms requires eight positive finite costs in milliseconds");
        seeds.push_back(ms);
        if (comma == std::string_view::npos) break;
        remaining.remove_prefix(comma + 1U);
    }
    if (seeds.size() != kMaxVerifyRows) throw std::invalid_argument("--verify-ms requires eight costs (rows 1..8)");
    return seeds;
}

inline void seed_spec_options(SpecOptions& options, double plain_ms, std::uint32_t ranks = 1U, double trip_ms = 0.0,
                              std::uint32_t gathers = 0U, std::span<const double> measured = {},
                              bool int4_experts = false, bool online_fit = false) {
    options.online_seed.reset();
    options.chain_survival.assign(kChainSurvival.begin(), kChainSurvival.end());
    options.estimated_verify = measured.empty();
    if (!measured.empty()) {
        options.verify_ms.assign(measured.begin(), measured.end());
        return;
    }
    const auto bytes = int4_experts ? spec::hy4_int4_verify_bytes() : spec::hy4_verify_bytes();
    const double gbps = int4_experts ? kVerifySeedInt4Gbps : kVerifySeedGbps;
    const auto cost = spec::moe_verify_cost(bytes, plain_ms, gbps, ranks, trip_ms, gathers);
    if (online_fit) options.online_seed = cost;
    options.verify_ms.clear();
    for (std::uint32_t r = 1; r <= options.max_rows; ++r) options.verify_ms.push_back(spec::seed_ms(cost, r));
}

struct SpecResult final : spec::RoundSink {
    std::vector<std::uint32_t> ids;
    std::vector<spec::StepRecord> steps;
    std::array<std::uint64_t, kMaxVerifyRows + 1> rows_hist{};
    std::uint64_t proposed = 0, accepted = 0;
    double wall_ms = 0;
    void round(const spec::RoundRecord& row) override {
        spec::StepRecord step;
        step.source = row.source;
        step.rows = row.rows;
        step.proposed = row.k;
        step.accepted = row.accepted;
        step.copy = row.copy;
        step.ext = row.ext;
        step.emitted = static_cast<std::uint32_t>(row.emitted.size());
        step.verify_ms = row.verify_ms;
        step.draft_ms = row.draft_ms;
        steps.push_back(step);
        ++rows_hist.at(row.rows);
        proposed += row.k;
        accepted += row.accepted;
    }
    // chain arm: next-token block calls / rows, chain drafts, their wall (ms) and synchronising id reads
    std::uint64_t chain_calls = 0, chain_rows = 0, chain_drafts = 0, chain_reads = 0;
    double chain_ms = 0;
    double verify_ms = 0;  // chain arm: wall of the verify passes (forward_rows, synchronised)
    // per-regime selector (spec_decode with both drafters): per arm [0 next-token block, 1 DFly2] passes / tokens / wall /
    // probes / probe passes / wins, switches, probe ledger (ms of realised probe losses)
    struct Arm {
        std::uint64_t passes = 0, tokens = 0, probes = 0, probe_passes = 0, wins = 0;
        double ms = 0.0;
    };
    std::array<Arm, 2> arms{};
    std::uint64_t switches = 0, fallbacks = 0, dfly_calls = 0;
    double probe_ledger_ms = 0.0, dfly_ms = 0.0;
    bool selector = false;
    bool block_first = false;  // the selector started with the DFly2 arm (ordered_arms), else with the next-token block
};

// The launchers supply the same target prices and arm settings to the shared
// block setup. Device-specific inputs here describe the drafter and its taps.
inline void tune_drafter(spec::BlockConfig& config, const SpecOptions& o) {
    if (o.max_rows < 1U || o.max_rows > kMaxVerifyRows) throw std::invalid_argument("hy4 rows: spec max rows outside 1..8");
    config.arbiter.windows.clear();
    for (std::uint32_t w = 1; w <= o.max_rows; ++w) config.arbiter.windows.push_back(w);
    config.copy = o.copy;
    config.hybrid = o.copy;
    config.chain_max_k = std::max(1U, o.max_rows - 1U);
    config.chain_seed_step_ms = o.chain_step_ms;
    config.chain_seed_flush_ms = o.chain_flush_ms;
    if (o.online_seed) config.arbiter.learn_costs = false;  // fit owns verify prices, chain learning stays live
    config.fixed_costs = !o.estimated_verify && !o.verify_ms.empty();
    config.suffix_tail.enabled = o.suffix_tail;
    config.suffix_tail.min_match = 3U;
}
inline void seed_drafter(spec::BlockDrafter& d, const SpecOptions& o, std::span<const double> survival) {
    d.seed_verify_curve(std::span(o.verify_ms), o.max_rows);
    if (o.online_seed) d.bind_moe_fit(*o.online_seed);
    if (!survival.empty()) d.seed_chain_survival(survival, o.survival_weight);
}

// Arm order of the MTP + DFly2 selector: from drafter.policy.block_first_min_context prompt tokens the DFly2 arm starts
// (arm 0: the incumbent and the fast-exit base) and MTP is its challenger; below it MTP starts. A probe from MTP into
// DFly2 pays its cold first passes. The model data sets the threshold from a measured order A/B (models/hy4-flash.toml;
// k-hy4-t1: MTP first won at 8K and 32.5K, so 0 = never). Scheduling only: ids are the verify's. STRIX_HY4_DFLY_FIRST=0 off.
// min_context: the policy threshold (model data; 0 = never).
[[nodiscard]] inline bool dfly_first(std::uint64_t prompt_tokens, bool pair,
                                     std::int64_t min_context = draft_data::block_first_min_context) {
    static const bool on = strix::envcfg::flag("STRIX_HY4_DFLY_FIRST", true);
    return on && !pair && min_context > 0 && prompt_tokens >= static_cast<std::uint64_t>(min_context);
}
// The narrowest window a block arm drafts: the anchor plus one draft. The shared selector never asks an arm for fewer
// rows (ArmSelector skips room < 2) and the DFly2 room predicate (Forward::dfly_room) refuses R < 2, so availability is
// asked at this width: asked at one row it was always false and the DFly2-first order never took effect.
inline constexpr std::uint32_t kBlockMinRows = 2U;
// The two-arm list in that order; the challenger keeps its own gate (DFly2: probe_min_tokens; MTP: none).
inline std::array<spec::ChainArm, 2> ordered_arms(spec::ChainArm mtp, spec::ChainArm block, std::uint64_t prompt_tokens, bool pair,
                                                  std::int64_t min_context = draft_data::block_first_min_context) {
    if (!dfly_first(prompt_tokens, pair, min_context) || (block.available && !block.available(prompt_tokens, kBlockMinRows)))
        return {std::move(mtp), std::move(block)};
    block.probe_min_tokens = 0.0;
    return {std::move(block), std::move(mtp)};
}

// pair: the TP2 route, where a block pass costs more bundled-head tokens (kDflyProbeMinTokensPair).
inline spec::ChainArm block_arm(spec::ChainDrafter& chain, const spec::BlockPolicy& policy,
                               const SpecOptions& options, spec::ArmSelector::Available room, bool with_mtp, bool pair = false) {
    const double pair_gate = policy.logit_correction ? kDflyV41ProbeMinTokensPair : kDflyProbeMinTokensPair;
    const double single_gate = policy.logit_correction ? kDflyV41ProbeMinTokens : kDflyProbeMinTokens;
    const double gate = !with_mtp ? 0.0 : pair ? pair_gate : single_gate;
    spec::ChainArm arm{&chain, "dfly", gate, draft_data::block_wins_ties};
    arm.available = [room = std::move(room), policy](std::uint64_t position, std::uint32_t width) {
        const std::uint32_t draft_rows = spec::block_chain::arm_draft_rows(policy, width);
        return draft_rows != 0U && room(position, draft_rows);
    };
    arm.tune = [options, policy](spec::BlockConfig& c) {
        tune_drafter(c, options);
        const double flush_ms = policy.logit_correction && options.chain_flush_ms == kDflySeedFlushMs
            ? kDflyV41SeedFlushMs : options.chain_flush_ms;
        const double step_ms = policy.logit_correction && options.chain_step_ms == kDflySeedStepMs
            ? kDflyV41SeedStepMs : options.chain_step_ms;
        c = spec::parallel_block_config(policy, flush_ms, std::move(c), step_ms);
        c.learn_chain_costs = true;
    };
    arm.seed = [options, policy](spec::BlockDrafter& d) {
        auto seeded = options;
        // DFly2 v4.1 spans low-acceptance prose through high-acceptance code: a light 2-trial prior starts wide enough
        // to observe deep slots while letting online counts unlock R8 on code and drop to R2/R3 on prose quickly.
        if (policy.logit_correction && seeded.chain_survival.empty() && seeded.survival_weight == 8.0)
            seeded.survival_weight = 2.0;
        seed_drafter(d, seeded, seeded.chain_survival.empty() ? std::span<const double>(kDflySurvival)
                                                              : std::span<const double>(seeded.chain_survival));
    };
    return arm;
}

inline SpecOptions block_options(const SpecOptions& base) {
    auto options = base;
    options.chain_survival.clear();
    options.chain_step_ms = kDflySeedStepMs;
    options.chain_flush_ms = kDflySeedFlushMs;
    return options;
}

// If DFly2 is the only resident model drafter, start there (keeping DFly2 as
// arm 0 / base_ so uncalibrated runs never retire it or interrupt winning passes
// with a serial lookup probe) and keep lookup available whenever the block
// cannot read its shared KV. Because fallback.available is conditional,
// LaneSpeculator keeps c.copy enabled inside DFly2 during normal decode.
inline spec::ChainArm block_lookup_fallback(const spec::ChainArm& block) {
    spec::ChainArm fallback{nullptr, "lookup"};
    if (block.available) {
        fallback.available = [room = block.available](std::uint64_t position, std::uint32_t width) {
            return !room(position, width);
        };
    }
    fallback.probe_max_tokens = 1.5;
    return fallback;
}

namespace detail {
inline SpecResult spec_run(std::uint64_t position, std::span<const std::uint32_t> prompt, std::uint32_t anchor,
    std::uint32_t n, const SpecOptions& options, spec::VerifyTarget& target, std::span<const spec::ChainArm> arms,
    const spec::ArmSelectorConfig& cfg = {}) {
    std::vector<std::optional<spec::BlockDrafter>> drafters(arms.size());
    spec::ArmSelectorConfig effective_cfg = cfg;
    for (std::size_t i = 1; i < arms.size(); ++i) {
        if (arms[i].base) {
            effective_cfg.retire_after = 0U;
            break;
        }
    }
    spec::ArmSelector selector(effective_cfg);
    for (std::size_t i = 0; i < arms.size(); ++i) {
        const auto& arm = arms[i];
        spec::BlockSetup setup;
        setup.max_rows = options.max_rows;
        setup.tune = [&](spec::BlockConfig& c) { tune_drafter(c, options); };
        setup.seed = [&](spec::BlockDrafter& d) {
            seed_drafter(d, options, arm.chain && !arm.seed ? std::span<const double>(options.chain_survival)
                                                          : std::span<const double>{});
        };
        spec::bind_chain_arm(setup, arm, arm.chain);
        auto& drafter = spec::make_block_drafter(drafters[i], setup);
        const auto index = selector.add(drafter, arm.name, arm.probe_min_tokens, arm.available, arm.wins_ties, arm.probe_max_tokens);
        if (arm.base) selector.set_base(index);
    }
    SpecResult result;
    // This runner uses a fixed token budget and lets the last ID remain pending.
    constexpr auto no_eos = std::numeric_limits<std::uint32_t>::max();
    const SerialTokenContinuationRequest request{anchor, position, std::uint64_t{no_eos} + 1U,
        position + n, n, no_eos};
    const auto start = std::chrono::steady_clock::now();
    result.ids = spec::execute_block_token_continuation(
        request, prompt, selector, target, options.max_rows, {}, options.row_rule, &result).generated_tokens;
    result.wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    // Receipt slots by name (mtp first) whatever the start order (ordered_arms).
    result.selector = arms.size() == 2U && (arms[0].name == "mtp" || arms[1].name == "mtp");
    const bool swapped = result.selector && arms[0].name != "mtp";
    result.block_first = swapped;
    for (std::size_t i = 0; i < arms.size(); ++i) {
        const auto& st = selector.stats(i);
        result.arms.at(swapped ? 1U - i : i) = {st.passes, st.tokens, st.probes, st.probe_passes, st.wins, st.ms};
    }
    result.switches = selector.switches();
    result.fallbacks = selector.fallbacks();
    result.probe_ledger_ms = selector.probe_ledger_ms();
    return result;
}
}  // namespace detail

// Speculative greedy decode of n ids after a prompt already in `f` (position == prompt.size()); anchor = the greedy
// id after the prompt (ids[0]). Copy proposer; the Arbiter decides the rows of every pass.
// Output ids are those of plain greedy decode when forward_rows rows == step (the shared controller emits only the
// target's own greedy ids: accepted drafts equal them, the first mismatch is replaced by the target's id).
template <class Fwd>
SpecResult spec_decode(Fwd& f, std::span<const std::uint32_t> prompt, std::uint32_t anchor, std::uint32_t n, const SpecOptions& o,
                       const spec::pair_round::Exchange* pair = nullptr) {
    RowsTarget<Fwd> target(f);
    const spec::ChainArm copy[]{ {nullptr, "lookup"} };
    if (pair == nullptr) return detail::spec_run(f.position(), prompt, anchor, n, o, target, copy);
    spec::pair_round::PairVerifyLeader lead(target, *pair, [&f] { return std::uint64_t{f.position()}; });
    auto res = detail::spec_run(f.position(), prompt, anchor, n, o, lead, copy);
    lead.finish();
    return res;
}
// The same with the next-token block chain (`mtp` installed before the prefill and finished with the anchor): the copy,
// chain and hybrid arms (copy and hybrid unless o.copy is false). The chain changes which rows are verified, never an id.
template <class Fwd>
SpecResult spec_decode(Fwd& f, std::span<const std::uint32_t> prompt, std::uint32_t anchor, std::uint32_t n, const SpecOptions& o,
                       MtpSource<Fwd>& mtp, const spec::pair_round::Exchange* pair = nullptr) {
    auto& ch = mtp.chain();
    RowsTarget<Fwd> target(f, &ch);
    SpecResult res;
    ch.settle_prompt();
    spec::ChainArm arm[]{ {&ch, "mtp"} };
    if (pair == nullptr) res = detail::spec_run(f.position(), prompt, anchor, n, o, target, arm);
    else {  // tensor-parallel pair, rank 0: the drafter here, every verify also on rank 1 (spec_follow); with draft_tp every
            // chain draft too (rank 1 runs the same draft calls on its own chain: draft rounds)
        spec::pair_round::PairVerifyLeader lead(target, *pair, [&f] { return std::uint64_t{f.position()}; });
        const NextnTp tp(f, o.draft_tp);
        if (o.draft_tp) arm[0].chain = &lead.chain(ch);
        res = detail::spec_run(f.position(), prompt, anchor, n, o, lead, arm);
        lead.finish();
    }
    res.chain_calls = ch.calls();
    res.chain_rows = ch.rows();
    res.chain_drafts = ch.drafts();
    res.chain_reads = ch.host_reads();
    res.chain_ms = ch.draft_wall_ms();
    res.verify_ms = target.verify_ms();
    return res;
}

// The same with the DFly2 block drafter (`dfly` installed before the prefill and finished with the anchor) as the chain of
// the shared BlockDrafter: the Arbiter prices copy / block / hybrid rows (a block pass costs one forward for any k: flush =
// the block wall, step ~ one chain slot). Pair: the drafter runs on rank 0 alone (rank 1 replays the verify passes).
template <class Fwd>
SpecResult spec_decode(Fwd& f, std::span<const std::uint32_t> prompt, std::uint32_t anchor, std::uint32_t n, const SpecOptions& o,
                       DflySource<Fwd>& dfly, const spec::pair_round::Exchange* pair = nullptr) {
    // ParallelBlockDrafter::price_verify honors STRIX_DRAFT_ROW_PRIOR and tracks the live context.
    auto& ch = dfly.chain();
    RowsTarget<Fwd> target(f);
    const auto blocks0 = f.dfly_blocks();
    const double ms0 = f.dfly_ms();
    SpecResult res;
    const auto block = block_arm(ch, ch.policy(), o, [&f](std::uint64_t p, std::uint32_t width) { return f.dfly_room(p, width); }, false);
    const spec::ChainArm arms[]{block, block_lookup_fallback(block)};
    if (pair == nullptr) res = detail::spec_run(f.position(), prompt, anchor, n, o, target, arms);
    else {
        spec::pair_round::PairVerifyLeader lead(target, *pair, [&f] { return std::uint64_t{f.position()}; });
        const DflyTp dtp(f, o.dfly_tp);
        const DflyPairBind dpb(dfly.forward(), o.dfly_tp ? &lead : nullptr);
        res = detail::spec_run(f.position(), prompt, anchor, n, o, lead, arms);
        lead.finish();
    }
    res.chain_calls = f.dfly_blocks() - blocks0;
    res.chain_drafts = ch.passes();
    res.chain_ms = f.dfly_ms() - ms0;
    res.verify_ms = target.verify_ms();
    return res;
}

// Both drafters under the shared per-regime selector (spec::ArmSelector): an ArmsFeed installed before the prefill (one
// prompt pass feeds both) and finished with the anchor. Arm 0 = the next-token block with `mto` (its chain survival, seeds,
// draft_tp), arm 1 = DFly2 with `dfo` (its block seeds). The verify target is the chain arm's (it hands every pass's rows
// to the next-token chain, which follows the stream while DFly2 drafts); ids are the plain ones whatever arm runs.
// Pair: the next-token block keeps its draft rounds on both ranks (draft_tp), DFly2 runs on rank 0; rank 1 follows with
// spec_follow(f, pair, mtp) (its chain gets every accept with the round messages). chain_calls / chain_ms: next-token
// block calls and wall; dfly_calls / dfly_ms: DFly2 blocks and wall.
template <class Fwd>
SpecResult spec_decode(Fwd& f, std::span<const std::uint32_t> prompt, std::uint32_t anchor, std::uint32_t n, const SpecOptions& mto,
                       const SpecOptions& dfo, MtpSource<Fwd>& mtp, DflySource<Fwd>& dfly,
                       const spec::pair_round::Exchange* pair = nullptr, const spec::ArmSelectorConfig& cfg = {}) {
    auto& mc = mtp.chain();
    mc.settle_prompt();
    auto& dc = dfly.chain();
    RowsTarget<Fwd> target(f, &mc);
    const auto blocks0 = f.dfly_blocks();
    const double dms0 = f.dfly_ms();
    SpecResult res;
    auto arms = ordered_arms({&mc, "mtp"},
        block_arm(dc, dc.policy(), dfo, [&f](std::uint64_t p, std::uint32_t width) { return f.dfly_room(p, width); }, true,
                  pair != nullptr),
        f.position(), pair != nullptr);
    if (pair == nullptr) res = detail::spec_run(f.position(), prompt, anchor, n, mto, target, arms, cfg);
    else {
        spec::pair_round::PairVerifyLeader lead(target, *pair, [&f] { return std::uint64_t{f.position()}; });
        const NextnTp tp(f, mto.draft_tp);
        const DflyTp dtp(f, dfo.dfly_tp);
        const DflyPairBind dpb(dfly.forward(), dfo.dfly_tp ? &lead : nullptr);
        if (mto.draft_tp) arms[arms[0].name == "mtp" ? 0U : 1U].chain = &lead.chain(mc);
        res = detail::spec_run(f.position(), prompt, anchor, n, mto, lead, arms, cfg);
        lead.finish();
    }
    res.chain_calls = mc.calls();
    res.chain_rows = mc.rows();
    res.chain_drafts = mc.drafts();
    res.chain_reads = mc.host_reads();
    res.chain_ms = mc.draft_wall_ms();
    res.dfly_calls = f.dfly_blocks() - blocks0;
    res.dfly_ms = f.dfly_ms() - dms0;
    res.verify_ms = target.verify_ms();
    return res;
}

// Tensor-parallel pair, rank 1 (Forward::enable_tp on both ranks): no drafter; replays rank 0's verify passes and commits
// (strix/spec/pair_round.hpp) until its end message, which carries rank 0's position (checked).
template <class Fwd>
spec::pair_round::FollowResult spec_follow(Fwd& f, const spec::pair_round::Exchange& pair, bool dfly_tp = false) {
    RowsTarget<Fwd> target(f);
    const DflyTp dtp(f, dfly_tp);
    const auto bf = dfly_tp ? std::optional(make_dfly_block_follow(f)) : std::nullopt;
    return spec::pair_round::pair_follow(target, pair, [&f] { return std::uint64_t{f.position()}; },
                                         nullptr, nullptr, nullptr, bf ? &*bf : nullptr);
}
// The same with rank 0's drafter on both ranks (SpecOptions::draft_tp on both): `mtp` installed before this rank's prefill
// of the same prompt and finished with the same anchor; its chain replays rank 0's draft rounds (draft ids cross-checked).
template <class Fwd>
spec::pair_round::FollowResult spec_follow(Fwd& f, const spec::pair_round::Exchange& pair, MtpSource<Fwd>& mtp,
                                           bool dfly_tp = false) {
    auto& ch = mtp.chain();
    RowsTarget<Fwd> target(f, &ch);
    ch.settle_prompt();
    const NextnTp tp(f, true);
    const DflyTp dtp(f, dfly_tp);
    const auto bf = dfly_tp ? std::optional(make_dfly_block_follow(f)) : std::nullopt;
    return spec::pair_round::pair_follow(target, pair, [&f] { return std::uint64_t{f.position()}; },
                                         &ch, nullptr, nullptr, bf ? &*bf : nullptr);
}

}  // namespace strix::hy4::hipbind::rows
