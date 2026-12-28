// Host test of the Hy4 slot binding (src/hy4/hip/hy4_hip_rows.hpp rows::SlotEngine over a forward with the slot contract,
// driven by the shared packed slot cohort strix/serve/packed_slot_cohort.hpp with prompt passes of their own
// (PackedPromptPasses), the shared per-lane MTP drafts strix/serve/slot_mtp_drafts.hpp and the shared multi-request
// decoder, select_by_live on as served): with a
// deterministic host forward that keeps the slot contract of hipbind::Forward (prompt pieces commit, rows passes keep a
// window until commit_slots, greedy on the slot's own history, next-token block rows with device-style ids), every
// request's ids at C1 / C4 / C8, drafts off and on (MTP chain per lane), equal its greedy reference; the slot pass's
// greedy ids reach the decoder through read_top (top == nullptr) and the MTP rows' through their own ids.
#include "hy4/hip/cohort_backend.hpp"
#include "strix/serve/cohort_lane_store.hpp"
#include "strix/serve/packed_slot_cohort.hpp"
#include "strix/serve/slot_mtp_drafts.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <functional>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#define CHECK(c) do { if (!(c)) { std::fprintf(stderr, "FAIL %s:%d %s\n", __FILE__, __LINE__, #c); std::exit(1); } } while (0)

namespace {
namespace ss = strix::session;
namespace sv = strix::serve;
namespace rows = strix::hy4::hipbind::rows;

constexpr std::uint32_t kVocab = 1000, kHidden = 4, kVerifyRows = 8, kContext = 2048, kSwaRing = 512;

// The host "model": the next greedy id after a history. Most positions follow the pattern the fake drafter predicts
// ((last * 7 + 3) % vocab), every fourth (by history hash) does not, so drafts are accepted and rejected.
std::uint32_t model_next(std::span<const std::uint32_t> h) {
    std::uint64_t x = 1469598103934665603ULL;
    for (const auto t : h) x = (x ^ t) * 1099511628211ULL;
    if (x % 4U == 0U) return static_cast<std::uint32_t>((x >> 17U) % kVocab);
    return (h.back() * 7U + 3U) % kVocab;
}

class FakeForward {
public:
    struct Cfg { std::uint32_t hidden = kHidden, vocab = kVocab; };
    struct NextnOut {
        const std::uint32_t* top = nullptr;
        const float* hidden_pre = nullptr;
        const float* hidden_post = nullptr;
    };
    static constexpr std::uint32_t kNextnRows = 32;
    explicit FakeForward(bool wide = false) : wide_(wide) {}

    [[nodiscard]] const Cfg& config() const { return cfg_; }
    [[nodiscard]] std::uint32_t max_positions() const { return kContext; }
    void configure_slots(std::uint32_t n, std::uint32_t cap) {
        hist_.assign(n, {});
        swa_ring_.assign(n, std::vector<std::uint32_t>(kSwaRing, ~0U));
        mtp_kv_.assign(n, {});
        dfly_pred_.assign(n, ~0U);
        dfly_hid_.assign(n, std::vector<float>(kHidden, 0.0F));
        book_.configure(n, kContext, wide_ ? rows::serve_verify_rows(n) : kVerifyRows);
        cap_ = cap;
        ++configured;
    }
    void reset_slot(std::uint32_t s) {
        book_.reset(s);
        hist_.at(s).clear();
        std::fill(swa_ring_.at(s).begin(), swa_ring_.at(s).end(), ~0U);
        mtp_kv_.at(s).clear();
        dfly_pred_.at(s) = ~0U;
        std::fill(dfly_hid_.at(s).begin(), dfly_hid_.at(s).end(), 0.0F);
    }
    const float* forward_slots(const ss::SlotRows* g, std::uint32_t n, const std::uint32_t* toks, std::uint32_t eager) {
        CHECK(book_.pending().empty());
        const bool prompt = n == 1U && eager == 1U;
        if (n > 1U && eager == n) ++grouped_prompts;
        if (eager != 0U && eager < n) ++mixed_passes;
        const auto& plan = book_.plan(std::span(g, n), prompt ? cap_ : 0U, prompt ? 0U : rows::kMaxVerifyRows);
        const auto R = book_.planned_rows();
        if (!prompt) {
            ++passes;
            if (n > 1U) ++multi_passes;
            max_groups = std::max<std::uint32_t>(max_groups, n);
        }
        if (prompt) ++prompt_passes;
        widest_prompt = prompt ? std::max(widest_prompt, R) : widest_prompt;
        if (eager == 0U) widest_verify = std::max(widest_verify, R);
        greedy_.assign(R, 0U);
        hidden_.assign(std::size_t{R} * kHidden, 0.0F);
        logits_.assign(std::size_t{R} * kVocab, 0.0F);
        for (const auto& gr : plan) {
            auto& h = hist_.at(gr.slot);
            auto& ring = swa_ring_.at(gr.slot);
            CHECK(h.size() == gr.pos0);
            for (std::uint32_t i = 0; i < gr.rows; ++i) {
                const std::uint32_t r = gr.row0 + i;
                const std::uint32_t p = gr.pos0 + i;
                CHECK(toks[r] < kVocab);
                // Verify SWA window ring integrity across all visible prior positions [max(0, p - 511), p - 1].
                const std::uint32_t lo = p >= kSwaRing ? p - (kSwaRing - 1U) : 0U;
                for (std::uint32_t q = lo; q < p; ++q) CHECK(ring[q % kSwaRing] == h[q]);
                ring[p % kSwaRing] = toks[r];
                h.push_back(toks[r]);
                greedy_[r] = model_next(h);
                logits_[std::size_t{r} * kVocab + greedy_[r]] = 1.0F;
                hidden_[std::size_t{r} * kHidden] = static_cast<float>(gr.slot);
                hidden_[std::size_t{r} * kHidden + 1U] = static_cast<float>(p);
                hidden_[std::size_t{r} * kHidden + 2U] = static_cast<float>(toks[r]);
                hidden_[std::size_t{r} * kHidden + 3U] = static_cast<float>(greedy_[r]);
            }
            if (dfly && eager != 0U) {
                const std::uint32_t last_r = gr.row0 + gr.rows - 1U;
                dfly_pred_.at(gr.slot) = gr.pos0 + gr.rows - 1U;
                std::copy_n(hidden_.data() + std::size_t{last_r} * kHidden, kHidden, dfly_hid_.at(gr.slot).data());
            }
        }
        if (prompt) slot_last_.assign(logits_.end() - kVocab, logits_.end());
        book_.finish_eager(eager);
        return hidden_.data();
    }
    void commit_slots(const std::uint32_t* accept) {
        book_.check_accept(accept);
        const auto& p = book_.pending();
        for (std::size_t i = 0; i < p.size(); ++i) {
            const auto slot = p[i].slot;
            const auto kept = p[i].pos0 + accept[i];
            hist_.at(slot).resize(kept);
            // Restore SWA ring slots for any rejected positions that wrapped over older keys.
            auto& ring = swa_ring_.at(slot);
            std::fill(ring.begin(), ring.end(), ~0U);
            const std::uint32_t lo = kept > kSwaRing ? kept - kSwaRing : 0U;
            for (std::uint32_t q = lo; q < kept; ++q) ring[q % kSwaRing] = hist_[slot][q];
            if (dfly && accept[i] != 0U) {
                const std::uint32_t last_r = p[i].row0 + accept[i] - 1U;
                dfly_pred_.at(slot) = kept - 1U;
                std::copy_n(hidden_.data() + std::size_t{last_r} * kHidden, kHidden, dfly_hid_.at(slot).data());
            }
        }
        book_.commit(accept);
    }
    void bind_slot(std::uint32_t s) { bound = s; }
    void mtp_slot_rows(std::span<const strix::hy4::hipbind::Forward::MtpSlotRow> input, bool post) {
        CHECK(post);
        const auto capacity = wide_ ? rows::serve_verify_rows(book_.slots()) : kVerifyRows;
        const auto limit = std::min(capacity, strix::hy4::hipbind::Forward::kMtpPassRows);
        ss::for_each_slot_row_pass(input, limit, rows::kMaxVerifyRows, [&](auto pass) {
            ++round_draft_passes;
            CHECK(pass.size() <= limit);
            float tokens[strix::hy4::hipbind::Forward::kMtpPassRows]{};
            float next[strix::hy4::hipbind::Forward::kMtpPassRows]{};
            for (std::size_t i = 0; i < pass.size(); ++i)
                tokens[i] = static_cast<float>(pass[i].dev_id ? *pass[i].dev_id : pass[i].host_id);
            strix::decode::for_q8_windows(static_cast<std::uint32_t>(pass.size()), tokens, 1U, next, 1U,
                []<unsigned R>(const float* x, float* y) {
                    for (unsigned i = 0; i < R; ++i)
                        y[i] = static_cast<float>((static_cast<std::uint32_t>(x[i]) * 7U + 3U) % kVocab);
                });
            for (std::size_t i = 0; i < pass.size(); ++i) {
                const auto& row = pass[i];
                auto& kv = mtp_kv_.at(row.slot);
                CHECK(kv.size() >= row.pos);
                if (kv.size() <= row.pos) kv.resize(std::size_t{row.pos} + 1U, ~0U);
                kv[row.pos] = static_cast<std::uint32_t>(tokens[i]);
                if (row.top_out) *row.top_out = static_cast<std::uint32_t>(next[i]);
                if (row.hidden_out && row.hidden_out != row.hidden)
                    std::copy_n(row.hidden, kHidden, row.hidden_out);
            }
        });
    }
    const auto& history(std::uint32_t slot) const { return hist_.at(slot); }
    std::uint32_t* mtp_round_feed() { return feed_; }
    void mtp_round_read(std::uint32_t count, std::uint32_t* host) {
        std::copy_n(feed_, count, host);
    }
    [[nodiscard]] std::span<const std::uint32_t> rows_greedy() const { return greedy_; }
    [[nodiscard]] const float* rows_logits_device() const { return logits_.data(); }
    [[nodiscard]] const std::vector<float>& slot_prompt_logits() const { return slot_last_; }
    bool nextn = true, dfly = false;
    strix::spec::BlockPolicy dfly_pol = strix::spec::hy4_dfly2();
    std::vector<std::uint32_t> block_slots;
    [[nodiscard]] bool has_nextn() const { return nextn; }
    [[nodiscard]] bool has_dfly() const { return dfly; }
    [[nodiscard]] const strix::spec::BlockPolicy& dfly_policy() const noexcept { return dfly_pol; }
    [[nodiscard]] bool dfly_confidence() const { return false; }
    [[nodiscard]] std::uint32_t position() const { return static_cast<std::uint32_t>(hist_.at(bound).size()); }
    [[nodiscard]] const float* rows_hidden() const { return hidden_.data(); }
    void dfly_hidden(const float* device_row, std::uint32_t pos) {
        dfly_pred_.at(bound) = pos;
        std::copy_n(device_row, kHidden, dfly_hid_.at(bound).data());
    }
    void set_prompt_hidden(std::function<void(const float*, std::uint32_t, std::uint32_t)>) {}
    [[nodiscard]] std::uint32_t slot_committed(std::uint32_t lane) const { return book_.committed(lane); }
    [[nodiscard]] bool dfly_room(std::uint64_t position, std::uint32_t width) const {
        const std::uint32_t min_rows = dfly_pol.anchor_proposes ? 1U : 2U;
        return dfly && width >= min_rows && width <= kVerifyRows && position != 0U &&
               position == hist_.at(bound).size() && dfly_pred_.at(bound) == position - 1U && position + width <= kContext;
    }
    void dfly_block(std::uint32_t anchor, std::uint32_t pos, std::uint32_t k, std::uint32_t* tokens, float*,
                    std::span<const std::uint32_t> prefix = {}) {
        const std::uint32_t R = strix::spec::rows_needed(dfly_pol, static_cast<std::uint32_t>(prefix.size()), k);
        CHECK(dfly_room(pos, R));
        auto history = hist_.at(bound);
        CHECK(anchor == model_next(history));
        // Verify restored/live DFly2 predecessor hidden matches the target hidden at pos - 1.
        CHECK(dfly_hid_.at(bound)[1] == static_cast<float>(pos - 1U));
        CHECK(dfly_hid_.at(bound)[2] == static_cast<float>(history.back()));
        block_slots.push_back(bound);
        history.push_back(anchor);
        history.insert(history.end(), prefix.begin(), prefix.end());
        for (std::uint32_t i = 0; i < k; ++i) {
            tokens[i] = model_next(history);
            history.push_back(tokens[i]);
        }
    }
    NextnOut nextn_rows(const std::uint32_t* tokens, const float* hidden, std::uint32_t n, std::uint32_t pos0, bool, std::uint32_t = ~0U) {
        CHECK(n >= 1U && n <= kNextnRows);
        auto& kv = mtp_kv_.at(bound);
        // Every prior MTP KV position [0, pos0) must already be populated (checks MTP flush + restore integrity!).
        CHECK(kv.size() >= pos0);
        if (kv.size() < std::size_t{pos0} + n) kv.resize(std::size_t{pos0} + n, ~0U);
        auto& o = nextn_.emplace_back();  // stable until the test ends (a chain reads its rows later)
        o.top.resize(n);
        o.post.assign(hidden, hidden + std::size_t{n} * kHidden);
        for (std::uint32_t r = 0; r < n; ++r) {
            kv[pos0 + r] = tokens[r];
            o.top[r] = (tokens[r] * 7U + 3U) % kVocab;
        }
        ++nextn_calls;
        return {o.top.data(), o.post.data(), o.post.data()};
    }
    float* alloc_f32(std::size_t n) { return buffers_.emplace_back(std::make_unique<float[]>(n)).get(); }
    void free_f32(float*) noexcept {}
    void copy_f32_async(float* d, const float* s, std::size_t n) { std::memcpy(d, s, n * sizeof(float)); }
    void read_ids(const std::uint32_t* d, std::uint32_t n, std::uint32_t* h) { std::memcpy(h, d, n * sizeof(std::uint32_t)); }
    void read_f32(const float* d, std::size_t n, float* h) { std::memcpy(h, d, n * sizeof(float)); }
    void write_f32(float* d, const float* h, std::size_t n) { std::memcpy(d, h, n * sizeof(float)); }
    [[nodiscard]] std::string slot_state_layout() const {
        return "fake-hy4-slot/v1 nx=" + std::to_string(nextn ? 1 : 0) + " df=" + std::to_string(dfly ? 1 : 0);
    }
    [[nodiscard]] std::size_t slot_state_bytes(std::uint32_t rows) const {
        const std::size_t ring_rows = std::min<std::uint32_t>(rows, kSwaRing);
        std::size_t bytes = (std::size_t{rows} + ring_rows) * sizeof(std::uint32_t);
        if (nextn) bytes += std::size_t{rows} * sizeof(std::uint32_t);  // MTP KV slots [0, rows)
        if (dfly) bytes += sizeof(std::uint32_t) + kHidden * sizeof(float);  // predecessor + hidden
        return bytes;
    }
    void export_slot_state(std::uint32_t lane, std::uint32_t rows, std::span<std::byte> state) {
        CHECK(state.size() == slot_state_bytes(rows) && book_.committed(lane) == rows && book_.pending().empty());
        std::byte* out = state.data();
        const auto put = [&](const void* src, std::size_t n) {
            if (n != 0U) std::memcpy(out, src, n);
            out += n;
        };
        put(hist_.at(lane).data(), std::size_t{rows} * sizeof(std::uint32_t));
        const std::size_t ring_rows = std::min<std::uint32_t>(rows, kSwaRing);
        put(swa_ring_.at(lane).data(), ring_rows * sizeof(std::uint32_t));
        if (nextn) {
            std::vector<std::uint32_t> kv(rows, ~0U);
            const auto& src = mtp_kv_.at(lane);
            for (std::uint32_t i = 0; i < rows && i < src.size(); ++i) kv[i] = src[i];
            put(kv.data(), std::size_t{rows} * sizeof(std::uint32_t));
        }
        if (dfly) {
            put(&dfly_pred_.at(lane), sizeof(std::uint32_t));
            put(dfly_hid_.at(lane).data(), kHidden * sizeof(float));
        }
    }
    void import_slot_state(std::uint32_t lane, std::uint32_t rows, std::span<const std::byte> state) {
        CHECK(state.size() == slot_state_bytes(rows) && book_.pending().empty());
        reset_slot(lane);
        const std::byte* in = state.data();
        const auto take = [&](void* dst, std::size_t n) {
            if (n != 0U) std::memcpy(dst, in, n);
            in += n;
        };
        hist_.at(lane).resize(rows);
        take(hist_[lane].data(), std::size_t{rows} * sizeof(std::uint32_t));
        const std::size_t ring_rows = std::min<std::uint32_t>(rows, kSwaRing);
        take(swa_ring_.at(lane).data(), ring_rows * sizeof(std::uint32_t));
        if (nextn) {
            mtp_kv_.at(lane).resize(rows);
            take(mtp_kv_[lane].data(), std::size_t{rows} * sizeof(std::uint32_t));
        }
        if (dfly) {
            take(&dfly_pred_.at(lane), sizeof(std::uint32_t));
            take(dfly_hid_.at(lane).data(), kHidden * sizeof(float));
        }
        book_.set_committed(lane, rows);
    }
    bool sample_verify_rows(std::uint32_t row, strix::TokenSampler& sampler, std::uint64_t first,
                            std::span<std::uint32_t> ids) {
        if (!strix::token_sampling_enabled(sampler.policy())) return false;
        ++device_samples;
        for (std::size_t i = 0; i < ids.size(); ++i) {
            const auto off = std::size_t{row + i} * kVocab;
            ids[i] = sampler.decide(std::span<const float>(logits_.data() + off, kVocab), first + i, nullptr).token;
        }
        return true;
    }

    std::uint32_t bound = 0, configured = 0, passes = 0, multi_passes = 0, max_groups = 0, nextn_calls = 0;
    std::uint32_t prompt_passes = 0, widest_prompt = 0, round_draft_passes = 0, widest_verify = 0;
    std::uint32_t grouped_prompts = 0, mixed_passes = 0, device_samples = 0;

private:
    struct NextnRows {
        std::vector<std::uint32_t> top;
        std::vector<float> post;
    };
    Cfg cfg_;
    ss::SlotBook book_;
    std::uint32_t cap_ = 0;
    std::vector<std::vector<std::uint32_t>> hist_, swa_ring_, mtp_kv_;
    std::vector<std::uint32_t> dfly_pred_;
    std::vector<std::vector<float>> dfly_hid_;
    std::vector<std::uint32_t> greedy_;
    std::vector<float> hidden_, logits_, slot_last_;
    std::vector<NextnRows> nextn_;
    bool wide_;
    std::uint32_t feed_[strix::hy4::hipbind::Forward::kMtpRoundFeed]{};
    std::vector<std::unique_ptr<float[]>> buffers_;
};

std::vector<std::uint32_t> reference(std::vector<std::uint32_t> h, std::uint32_t n) {
    std::vector<std::uint32_t> out;
    for (std::uint32_t i = 0; i < n; ++i) {
        out.push_back(model_next(h));
        h.push_back(out.back());
    }
    return out;
}

constexpr std::string_view kArms[] = {"mtp", "lookup"};
using Engine = rows::SlotEngine<FakeForward>;
using Drafts = strix::hy4::hipbind::CohortDrafts<FakeForward>;
using Backend = sv::PackedSlotCohort<Engine, Drafts>;
constexpr std::uint32_t kPromptRows = 256;

void block_liveness() {
    auto& declines = strix::profile::process_declines();
    declines.clear();
    FakeForward f;
    f.dfly = true;
    Engine engine(f, kPromptRows);
    Backend be(engine, 4U, kVerifyRows, kContext, Drafts::Declared{FakeForward::kNextnRows, kArms});
    const std::vector<std::uint32_t> prompt{1,2,3}, other{9,8,7};
    be.prefill(2U,prompt,true);
    const auto anchor = be.prefill_top(2U);
    const auto arms = be.lane_chain_arms(2U,anchor,prompt.size());
    CHECK(arms.size() == 2U && arms[0].name == "mtp" && arms[1].name == "dfly");
    CHECK(arms[1].available(prompt.size(),3U) && declines.snapshot().empty());
    be.prefill(0U,other,true);
    CHECK(!arms[1].available(prompt.size(),3U));
    const auto events = declines.snapshot();
    CHECK(events.size() == 1U && events.front().reason == strix::hy4::dfly_live_decline &&
          events.front().regime.find("lanes=2") != std::string::npos);
    be.release(0U);
    CHECK(arms[1].available(prompt.size(),3U));
    f.bind_slot(0U);
    std::vector<std::uint32_t> proposed;
    arms[1].chain->draft({},2U,proposed);
    CHECK(proposed.size() == 2U && f.block_slots.back() == 2U);
    be.release(2U);
    be.prefill(2U,other,true);
    const auto reused = be.lane_chain_arms(2U,be.prefill_top(2U),other.size());
    CHECK(reused[1].available(other.size(),3U));
    reused[1].chain->draft({},2U,proposed);
    be.drafts().set_drafting(false);
    for (const auto& arm : be.lane_chain_arms(2U,be.prefill_top(2U),other.size())) CHECK(arm.name != "dfly");
    be.release(2U);
    declines.clear();
}

// Avoid wall-clock-dependent decisions on a microsecond mock. Keep Hy4's
// arm ordering, availability and probe threshold, pricing both fake chains
// cheaply enough to exercise multi-token verification.
struct PricedDrafts : Drafts {
    using Drafts::Drafts;
    std::vector<strix::spec::ChainArm> lane_chain_arms(std::uint32_t slot, std::uint32_t anchor) {
        auto arms = Drafts::lane_chain_arms(slot, anchor);
        for (auto& arm : arms) {
            arm.tune = [tune = arm.tune](strix::spec::BlockConfig& c) {
                if (tune) tune(c);
                c.fixed_costs = true;
                c.chain_seed_step_ms = c.chain_seed_flush_ms = 0.01;
            };
            arm.seed = [](strix::spec::BlockDrafter& d) {
                for (std::uint32_t r = 1U; r <= kVerifyRows; ++r) d.seed_verify_ms(r, 100.0 + 0.01 * r);
                std::array<double, kVerifyRows> survival;
                survival.fill(0.99);
                d.seed_chain_survival(survival, 1024.0);
            };
        }
        return arms;
    }
};

void block_after_drain(bool with_mtp, strix::spec::BlockPolicy policy = strix::spec::hy4_dfly2()) {
    FakeForward f;
    f.dfly = true;
    f.dfly_pol = policy;
    f.nextn = with_mtp;
    Engine engine(f,kPromptRows);
    sv::PackedSlotCohort<Engine, PricedDrafts> be(engine, 4U, kVerifyRows, kContext,
                                                   Drafts::Declared{FakeForward::kNextnRows, kArms});
    be.set_prompt_passes({.rows = kPromptRows, .group_rows = kVerifyRows});
    sv::CohortConfig cfg;
    cfg.context_draft = true;
    cfg.lane_speculation.enabled = true;
    cfg.lane_speculation.select_by_live = true;
    double clock = 0.0;
    cfg.lane_speculation.arm_selector.clock_ms = [&clock] { return ++clock; };
    cfg.prompt_slice = kPromptRows;
    cfg.burst_admission = true;
    sv::CohortDecoder decoder(be,cfg);
    decoder.set_fake_clock(1.0);
    const std::vector<sv::CohortRequest> requests{
        {0, {2,7,4}, 4, {}}, {1, {6,2,5}, 256, {}}, {2, {3,8,7}, 12, {}}};
    decoder.submit(requests[0]);
    decoder.submit(requests[1]);
    while (f.block_slots.empty() && !decoder.idle()) decoder.step();
    CHECK(!f.block_slots.empty());
    // Interrupt a lone block drafter with a second burst. Both its anchor and
    // its position must catch up with the packed commits when it resumes.
    const auto before = f.block_slots.size();
    decoder.submit(requests[2]);
    decoder.run();
    const auto finished = decoder.take_finished();
    CHECK(finished.size() == requests.size() && f.multi_passes > 0U);
    for (const auto& result : finished) {
        const auto& request = requests.at(result.id);
        CHECK(result.error.empty() && result.ids == reference(request.prompt,static_cast<std::uint32_t>(request.max_tokens)));
    }
    CHECK(f.block_slots.size() > before && std::ranges::all_of(f.block_slots, [](auto slot) { return slot == 1U; }));
    CHECK((f.nextn_calls != 0U) == with_mtp);
}

// The shared hook alone: by default a prompt shares the decode forward's rows and may ride in it; with prompt passes
// of their own a lone prompt group takes up to their rows, a verify forward keeps the row limit, prompts do not ride.
void prompt_passes_contract() {
    FakeForward f;
    Engine engine(f, kPromptRows);
    Backend be(engine, 4U, kVerifyRows, kContext, Drafts::Declared{FakeForward::kNextnRows, kArms});
    CHECK(be.forward_prompt_rows().enabled() && be.prompt_group_capacity().rows == kVerifyRows);
    std::vector<std::uint32_t> wide(kVerifyRows + 1U, 5U);
    bool refused = false;
    try {
        be.prefill(0U, wide, true);
    } catch (const std::invalid_argument&) {
        refused = true;
    }
    CHECK(refused);  // unchanged default: a prompt wider than the forward is refused
    be.set_prompt_passes({kPromptRows, 1U, false});
    CHECK(!be.forward_prompt_rows().enabled());
    CHECK(be.prompt_group_capacity().rows == kPromptRows && be.prompt_group_capacity().members == 1U);
    be.prefill(1U, wide, true);
    CHECK(f.widest_prompt == kVerifyRows + 1U && be.prefill_top(1U) == model_next(wide));
    refused = false;
    try {
        be.set_prompt_passes({kVerifyRows - 1U, 1U, false});
    } catch (const std::invalid_argument&) {
        refused = true;
    }
    CHECK(refused);  // narrower than the forward
}

void grouped_prompt_and_continuous_admission() {
    FakeForward f;
    Engine engine(f, kPromptRows);
    Backend be(engine, 4U, kVerifyRows, kContext, Drafts::Declared{FakeForward::kNextnRows, kArms});
    be.set_prompt_passes({.rows = kPromptRows, .group_rows = kVerifyRows});
    sv::CohortConfig cfg;
    cfg.context_draft = false;
    cfg.prompt_slice = kPromptRows;
    cfg.burst_admission = true;
    sv::CohortDecoder decoder(be, cfg);
    std::vector<sv::CohortRequest> requests = {
        {0, {22, 7, 9}, 18, {}}, {1, {9, 6, 8, 5}, 20, {}}, {2, {4, 3, 2, 1, 0, 7, 8, 3, 5}, 17, {}}};
    decoder.submit(requests[0]);
    decoder.submit(requests[1]);
    decoder.step();
    CHECK(f.grouped_prompts == 1U && decoder.grouped_prompts() == 2U && f.prompt_passes == 0U);
    while (decoder.decode_passes() == 0U) decoder.step();
    decoder.submit(requests[2]);
    decoder.run();
    const auto finished = decoder.take_finished();
    CHECK(finished.size() == requests.size());
    for (const auto& result : finished) {
        const auto& request = requests.at(result.id);
        CHECK(result.error.empty() && result.ids == reference(request.prompt, static_cast<std::uint32_t>(request.max_tokens)));
    }
    CHECK(f.mixed_passes >= 2U && f.prompt_passes == 0U);
}

void packed_verify_boundaries() {
    for (const unsigned total : {8U, 9U, 15U, 16U, 17U, 32U, 39U}) {
        FakeForward f(true);
        Engine engine(f, kPromptRows);
        const unsigned lanes = total - 7U;
        Backend backend(engine, lanes, total, kContext, Drafts::Declared{16U, kArms});
        backend.drafts().set_drafting(false);
        CHECK(backend.max_window(0U) == 8U && backend.max_batch_verify_rows() == total);
        std::vector<sv::CohortGroup> groups;
        std::vector<std::uint32_t> ids, keep, expected;
        std::vector<std::vector<std::uint32_t>> committed(lanes);
        // Reverse lane order. The last lane's eight rows can straddle two Q8 sites.
        for (unsigned i = lanes; i > 0U; --i) {
            const auto lane = i - 1U;
            const auto n = lane ? 1U : 8U;
            committed[lane] = {23U, lane + 1U};
            backend.prefill(lane, committed[lane], true);
            groups.push_back({lane, n});
            keep.push_back(lane ? lane % 2U : 3U);
            auto history = committed[lane];
            for (unsigned r = 0; r < n; ++r) {
                ids.push_back(30U + lane + r);
                history.push_back(ids.back());
                expected.push_back(model_next(history));
                if (r < keep.back()) committed[lane].push_back(ids.back());
            }
        }
        std::vector<std::uint32_t> top(total);
        backend.verify(groups, ids, top);
        CHECK(top == expected && f.passes == 1U);
        backend.discard_verify();
        for (unsigned lane = 0; lane < lanes; ++lane) CHECK(f.history(lane).size() == 2U);
        backend.verify(groups, ids, top);
        CHECK(top == expected && f.passes == 2U);
        unsigned off = 0U;
        for (const auto& group : groups)
            for (unsigned r = 0; r < group.rows; ++r)
                CHECK(backend.read_row_logits(group.lane, r)[expected[off++]] == 1.0F);
        backend.commit(keep);
        for (unsigned lane = 0; lane < lanes; ++lane) CHECK(f.history(lane) == committed[lane]);
    }
}

void wide_native_round() {
    for (const std::uint32_t width : {1U, 2U, 4U, 7U, 8U, 9U, 16U, 32U, 64U}) {
        for (const bool draft : {false, true}) {
            FakeForward f(true);
            Engine engine(f, kPromptRows);
            const auto row_limit = rows::serve_verify_rows(width);
            const auto mtp_rows = std::min(row_limit, strix::hy4::hipbind::Forward::kMtpPassRows);
            Backend backend(engine, width, row_limit, kContext, Drafts::Declared{mtp_rows, kArms});
            backend.set_prompt_passes({kPromptRows, 1U, false});
            backend.drafts().set_drafting(draft);
            backend.drafts().set_round_verify_rows(row_limit);
            sv::CohortConfig cfg;
            cfg.context_draft = false;
            cfg.price_mixed_rows = true;
            cfg.prior = {.fixed_ms = 100.0, .row_ms = 0.0};  // fake device pricing
            cfg.learn_cost = false;
            cfg.round_arms.enabled = false;
            cfg.prompt_slice = kPromptRows;
            cfg.burst_admission = true;
            sv::CohortDecoder decoder(backend, cfg);
            std::vector<sv::CohortRequest> requests;
            for (std::uint32_t lane = 0; lane < width; ++lane) {
                requests.push_back({lane, {lane + 7U, lane + 8U, lane + 3U}, 48U, {}});
                decoder.submit(requests.back());
            }
            decoder.run();
            const auto results = decoder.take_finished();
            CHECK(results.size() == width);
            for (const auto& result : results)
                CHECK(result.error.empty() && result.ids == reference(requests[result.id].prompt, 48U));
            if (draft) CHECK(f.widest_verify > width);
            if (width > 1U) CHECK((f.round_draft_passes != 0U) == draft);
            std::printf("hy4 wide round C%u draft=%d verified=%u ids=%zu/%u\n",
                        width, int(draft), f.widest_verify, results.size(), width);
        }
    }
}

void one_node_retention_mtp_dfly_tests() {
    using RetEngine = strix::hy4::hipbind::RetainingSlotEngine<FakeForward>;
    using RetDrafts = strix::hy4::hipbind::CohortDrafts<FakeForward, RetEngine>;
    using RetBackend = sv::PackedSlotCohort<RetEngine, RetDrafts>;

    // Build a > 512 token shared prefix (600 tokens) + 120 token suffix = 720 tokens
    // so both the 512-token SWA ring AND the 512-row MtpChain ring are crossed!
    std::vector<std::uint32_t> prefix(600U);
    for (std::uint32_t i = 0; i < prefix.size(); ++i) prefix[i] = (i * 37U + 11U) % kVocab;
    std::vector<std::uint32_t> extended = prefix;
    for (std::uint32_t i = 0; i < 120U; ++i) extended.push_back((i * 53U + 19U) % kVocab);
    const auto expected_prefix = reference(prefix, 24U);
    const auto expected_extended = reference(extended, 24U);

    for (const bool with_mtp : {false, true}) {
        for (const bool with_dfly : {false, true}) {
            FakeForward f;
            f.nextn = with_mtp;
            f.dfly = with_dfly;
            RetEngine engine(f, kContext);
            RetBackend be(engine, 2U, kVerifyRows, kContext, RetDrafts::Declared{FakeForward::kNextnRows, kArms});
            be.set_prompt_passes({kContext, 1U, false});
            CHECK(be.lane_state_supported() && be.decode_rows_reusable() && be.lane_state_files());

            sv::CohortRetention retention;
            retention.identity = {"hy4-test", "exact",
                                  std::string("hy4-ret-") + (with_mtp ? "mtp" : "no") + "-" + (with_dfly ? "dfly" : "no"), 1U};
            retention.policy.max_entries = 16U;
            retention.policy.max_bytes = 64ULL << 20U;
            retention.policy.completed_turns = true;
            retention.prefixes_with_turns = true;
            sv::CohortLaneStore home(be, retention);

            sv::CohortConfig cfg;
            cfg.context_draft = true;
            cfg.lane_speculation.enabled = with_mtp || with_dfly;
            cfg.lane_speculation.select_by_live = with_mtp || with_dfly;
            cfg.prompt_slice = kContext;
            cfg.prompt_leaf_replay = true;
            cfg.lane_home = &home;
            sv::CohortDecoder dec(be, cfg);
            dec.set_fake_clock(1.0);

            // 1. Cold 600-token prompt (> 512 tokens) -> captures prompt leaf + checkpoint.
            sv::CohortRequest r1;
            r1.id = 1;
            r1.prompt = prefix;
            r1.max_tokens = 24;
            dec.submit(std::move(r1));
            dec.run();
            const auto res1 = dec.take_finished();
            CHECK(res1.size() == 1U && res1[0].error.empty() && res1[0].ids == expected_prefix);
            CHECK(home.stats().checkpoints >= 1U);

            // 2. Restore 600-token prefix + continue 120-token suffix = 720 tokens (must match cold full prompt!).
            sv::CohortRequest r2;
            r2.id = 2;
            r2.prompt = extended;
            r2.max_tokens = 24;
            dec.submit(std::move(r2));
            dec.run();
            const auto res2 = dec.take_finished();
            CHECK(res2.size() == 1U && res2[0].error.empty() && res2[0].ids == expected_extended);
            CHECK(res2[0].restored == prefix.size());

            // 3. Exact prompt leaf hit (600 tokens, 0 suffix tokens -> immediate decode with MTP/DFly2!).
            sv::CohortRequest r3;
            r3.id = 3;
            r3.prompt = prefix;
            r3.max_tokens = 24;
            dec.submit(std::move(r3));
            dec.run();
            const auto res3 = dec.take_finished();
            CHECK(res3.size() == 1U && res3[0].error.empty() && res3[0].ids == expected_prefix);
            CHECK(res3[0].restored == prefix.size() && res3[0].leaf_replayed);

            // 4. Named session completed-turn capture & restore + disk save_turn / load_turn round trip!
            auto turn = std::make_shared<sv::CohortTurn>(
                sv::CohortTurn{{"session-gt512", "hy4-chat", "one-node", {}}, 16ULL << 20U});
            sv::CohortRequest t1;
            t1.id = 4;
            t1.prompt = prefix;
            t1.max_tokens = 16;
            t1.turn = turn;
            dec.submit(std::move(t1));
            dec.run();
            const auto tres1 = dec.take_finished();
            CHECK(tres1.size() == 1U && tres1[0].error.empty() && tres1[0].ids == reference(prefix, 16U));
            CHECK(home.stats().turn_admitted == 1U);

            std::vector<std::uint32_t> turn2_prompt = prefix;
            turn2_prompt.insert(turn2_prompt.end(), tres1[0].ids.begin(), tres1[0].ids.end());
            for (std::uint32_t i = 0; i < 40U; ++i) turn2_prompt.push_back((i * 29U + 7U) % kVocab);
            const auto expected_turn2 = reference(turn2_prompt, 20U);

            const auto turn_dir = std::filesystem::temp_directory_path() /
                                  ("strix-hy4-turn-" + std::to_string(with_mtp ? 1 : 0) + std::to_string(with_dfly ? 1 : 0));
            std::error_code ignored;
            std::filesystem::remove_all(turn_dir, ignored);
            CHECK(home.save_turn(*turn, turn_dir.string()));

            // Load into a brand-new CohortLaneStore + CohortDecoder and continue turn 2!
            sv::CohortLaneStore home2(be, retention);
            CHECK(home2.load_turn(*turn, turn_dir.string()));
            sv::CohortConfig cfg2 = cfg;
            cfg2.lane_home = &home2;
            sv::CohortDecoder dec2(be, cfg2);
            dec2.set_fake_clock(1.0);
            sv::CohortRequest t2;
            t2.id = 5;
            t2.prompt = turn2_prompt;
            t2.max_tokens = 20;
            t2.turn = turn;
            dec2.submit(std::move(t2));
            dec2.run();
            const auto tres2 = dec2.take_finished();
            CHECK(tres2.size() == 1U && tres2[0].error.empty() && tres2[0].ids == expected_turn2);
            CHECK(tres2[0].restored == prefix.size() + 15U);  // 600 prompt + 15 consumed reply inputs
            std::filesystem::remove_all(turn_dir, ignored);
            std::printf("hy4 retention mtp=%d dfly=%d: PASS (restored=%llu, turn_restored=%llu, leaf=%d)\n",
                        with_mtp ? 1 : 0, with_dfly ? 1 : 0,
                        static_cast<unsigned long long>(res2[0].restored),
                        static_cast<unsigned long long>(tres2[0].restored),
                        res3[0].leaf_replayed ? 1 : 0);
        }
    }
}

void block_v41_cohort() {
    // Direct arm test: v4.1 policy (anchor_proposes=true, k rows instead of k+1) must match DflyForward without throwing.
    {
        FakeForward f;
        f.dfly = true;
        f.dfly_pol = strix::spec::hy4_dfly2_v41();
        Engine engine(f, kPromptRows);
        Backend be(engine, 4U, kVerifyRows, kContext, Drafts::Declared{FakeForward::kNextnRows, kArms});
        const std::vector<std::uint32_t> prompt{11, 22, 33};
        be.prefill(1U, prompt, true);
        const auto anchor = be.prefill_top(1U);
        const auto arms = be.lane_chain_arms(1U, anchor, prompt.size());
        CHECK(arms.size() == 2U && arms[0].name == "mtp" && arms[1].name == "dfly");
        CHECK(arms[1].available(prompt.size(), 2U));
        std::vector<std::uint32_t> proposed;
        arms[1].chain->draft({}, 2U, proposed);
        CHECK(proposed.size() == 2U && f.block_slots.size() == 1U && f.block_slots.back() == 1U);
        be.release(1U);
    }
    // Multi-slot drain + resume with v4.1 policy (both without and with MTP).
    block_after_drain(false, strix::spec::hy4_dfly2_v41());
    block_after_drain(true, strix::spec::hy4_dfly2_v41());

    // Prefix-cache retention cohort with v4.1 DFly2 active (restore + leaf replay).
    {
        using RetEngine = strix::hy4::hipbind::RetainingSlotEngine<FakeForward>;
        using RetDrafts = strix::hy4::hipbind::CohortDrafts<FakeForward, RetEngine>;
        struct PricedRetDrafts : RetDrafts {
            using RetDrafts::RetDrafts;
            std::vector<strix::spec::ChainArm> lane_chain_arms(std::uint32_t slot, std::uint32_t anchor) {
                auto arms = RetDrafts::lane_chain_arms(slot, anchor);
                for (auto& arm : arms) {
                    arm.tune = [tune = arm.tune](strix::spec::BlockConfig& c) {
                        if (tune) tune(c);
                        c.fixed_costs = true;
                        c.chain_seed_step_ms = c.chain_seed_flush_ms = 0.01;
                    };
                    arm.seed = [](strix::spec::BlockDrafter& d) {
                        for (std::uint32_t r = 1U; r <= kVerifyRows; ++r) d.seed_verify_ms(r, 100.0 + 0.01 * r);
                        std::array<double, kVerifyRows> survival;
                        survival.fill(0.99);
                        d.seed_chain_survival(survival, 1024.0);
                    };
                }
                return arms;
            }
        };
        using RetBackend = sv::PackedSlotCohort<RetEngine, PricedRetDrafts>;

        FakeForward f;
        f.nextn = false;
        f.dfly = true;
        f.dfly_pol = strix::spec::hy4_dfly2_v41();
        RetEngine engine(f, kContext);
        RetBackend be(engine, 2U, kVerifyRows, kContext, PricedRetDrafts::Declared{FakeForward::kNextnRows, kArms});
        be.set_prompt_passes({kContext, 1U, false});
        sv::CohortRetention retention;
        retention.identity = {"hy4-test", "exact", "hy4-ret-dfly-v41", 1U};
        retention.policy.max_entries = 8U;
        retention.policy.max_bytes = 32ULL << 20U;
        sv::CohortLaneStore home(be, retention);

        sv::CohortConfig cfg;
        cfg.context_draft = true;
        cfg.lane_speculation.enabled = true;
        cfg.lane_speculation.select_by_live = true;
        double clock = 0.0;
        cfg.lane_speculation.arm_selector.clock_ms = [&clock] { return ++clock; };
        cfg.prompt_slice = kContext;
        cfg.prompt_leaf_replay = true;
        cfg.lane_home = &home;
        sv::CohortDecoder dec(be, cfg);
        dec.set_fake_clock(1.0);

        const std::vector<std::uint32_t> prefix{5, 11, 17, 23, 29, 31, 37, 41};
        const auto expected = reference(prefix, 32U);
        dec.submit({10, prefix, 32, {}});
        dec.run();
        const auto r1 = dec.take_finished();
        CHECK(r1.size() == 1U && r1[0].error.empty() && r1[0].ids == expected && !f.block_slots.empty());
        const auto blocks_before = f.block_slots.size();

        dec.submit({11, prefix, 32, {}});
        dec.run();
        const auto r2 = dec.take_finished();
        CHECK(r2.size() == 1U && r2[0].error.empty() && r2[0].ids == expected &&
              r2[0].restored == prefix.size() && r2[0].leaf_replayed && f.block_slots.size() > blocks_before);
    }
    std::printf("hy4 dfly v4.1 cohort tests: PASS\n");
}

}  // namespace

int main() {
    block_liveness();
    block_after_drain(false);
    block_after_drain(true);
    block_v41_cohort();
    one_node_retention_mtp_dfly_tests();
    prompt_passes_contract();
    grouped_prompt_and_continuous_admission();
    packed_verify_boundaries();
    wide_native_round();
    FakeForward f;
    Engine engine(f, kPromptRows);
    Backend be(engine, 8U, kVerifyRows, kContext, Drafts::Declared{FakeForward::kNextnRows, kArms});
    be.set_prompt_passes({kPromptRows, 1U, false});  // as src/hy4/hip/cohort_backend.hpp declares
    be.drafts().set_round_drafts(false);
    CHECK(f.configured == 1U && be.lanes() == 8U && be.max_positions() == kContext);
    // read_top: a slot pass answers from its host ids, an MTP row from its own ids
    {
        const std::uint32_t dev[2] = {7U, 9U};
        std::uint32_t host[2] = {};
        engine.read_top({dev, nullptr, nullptr}, 2U, host);
        CHECK(host[0] == 7U && host[1] == 9U);
    }
    std::vector<sv::CohortRequest> reqs;
    for (std::uint32_t i = 0; i < 8U; ++i) {
        sv::CohortRequest r;
        r.id = i;
        for (std::uint32_t k = 0; k < 20U + 13U * i; ++k) r.prompt.push_back((i * 131U + k * 17U + 5U) % kVocab);
        r.max_tokens = 40U;
        reqs.push_back(r);
    }
    std::uint32_t arms_run = 0;
    for (const bool draft : {false, true})
        for (const std::uint32_t conc : {1U, 4U, 8U}) {
            be.drafts().set_drafting(draft);
            sv::CohortConfig cfg;
            cfg.context_draft = draft;
            cfg.lane_speculation.enabled = draft;
            cfg.lane_speculation.select_by_live = draft;  // as served with --slots N > 1
            cfg.prompt_slice = kPromptRows;               // whole prompts: one prompt pass each
            sv::CohortDecoder dec(be, cfg);
            // Exercise overlapping lanes, not host CPU speed: prompt debt and arm costs
            // use deterministic time in this synthetic forward, just as in the planner tests.
            dec.set_fake_clock(1.0);
            const auto multi0 = f.multi_passes;
            for (std::uint32_t i = 0; i < conc; ++i) dec.submit(reqs[i]);
            dec.run();
            std::uint32_t equal = 0;
            for (auto& r : dec.take_finished()) {
                CHECK(r.error.empty());
                const auto& p = reqs.at(r.id).prompt;
                equal += r.ids == reference(p, static_cast<std::uint32_t>(r.ids.size())) && r.ids.size() == 40U ? 1U : 0U;
            }
            std::printf("draft=%d C=%u ids_equal=%u/%u multi_passes=%u\n", draft ? 1 : 0, conc, equal, conc, f.multi_passes - multi0);
            CHECK(equal == conc);
            if (conc > 1U) CHECK(f.multi_passes > multi0);  // lanes share passes
            ++arms_run;
        }
    CHECK(arms_run == 6U && f.max_groups >= 4U && f.nextn_calls > 0U);
    CHECK(be.samples_on_device());
    {
        strix::TokenSamplingPolicy sp;
        sp.temperature = 0.8F;
        sp.seed = 42U;
        strix::TokenSampler sampler(sp);
        std::vector<std::uint32_t> prompt{1, 2, 3};
        be.prefill(0U, prompt, true);
        std::uint32_t tok = 5U, top = 0U;
        const sv::CohortGroup g{0U, 1U};
        be.verify(std::span(&g, 1U), std::span(&tok, 1U), std::span(&top, 1U));
        const auto prev_samples = f.device_samples;
        const auto sampled = be.sample_row(0U, 0U, sampler, 3U);
        CHECK(f.device_samples == prev_samples + 1U && sampled < kVocab);
        const std::uint32_t keep = 1U;
        be.commit(std::span(&keep, 1U));
        be.release(0U);
    }
    CHECK(f.prompt_passes == 2U * (1U + 4U + 8U) + 1U && f.widest_prompt == 20U + 13U * 7U);  // one pass per whole prompt
    std::printf("hy4 slot engine prompt passes %u, widest prompt %u rows\n", f.prompt_passes, f.widest_prompt);
    std::printf("hy4 slot engine tests: PASS (passes %u, multi-group %u, widest %u groups, nextn calls %u)\n", f.passes,
                f.multi_passes, f.max_groups, f.nextn_calls);
    return 0;
}
