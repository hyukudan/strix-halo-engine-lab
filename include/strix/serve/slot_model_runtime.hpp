#pragma once

// Backend-agnostic slot/verify/drafter runtime adapters shared across HIP and CUDA models.
//
// Extracted from the device-neutral template contracts originally living in src/hy4/hip/hy4_hip_rows.hpp
// and src/hy4/hip/cohort_backend.hpp so any model forward (`Fwd`) implementing the rows/slot/drafter
// interface automatically inherits:
//   - MtpEngine<Fwd> / MtpDrafter<Fwd>        : native MTP chain binding over Fwd
//   - SlotEngine<Fwd>                         : multi-slot packed forward + optional device sampling / MTP rounds
//   - RetainingSlotEngine<Fwd>                : per-slot KV / draft state capture, restore, and binary codec
//   - RowsTarget<Fwd>                         : spec::VerifyTarget binding over forward_rows / commit_rows
//   - PromptFeed                              : abstract prompt-hidden observer interface
//   - DflyForward<Fwd, Slotted>               : spec::BlockForward binding over parallel block drafters
//   - DflySource<Fwd>                         : single-sequence prompt-hidden feeder + ParallelBlockDrafter
//   - CohortDrafts<Fwd, Engine>               : SlotMtpDrafts + lone-lane parallel block drafter arm selection
//
// Vendor-free, host-only: zero HIP, CUDA, or model-specific headers.

#include "strix/decode_head_rows.hpp"
#include "strix/profile/decline.hpp"
#include "strix/serve/packed_slot_cohort.hpp"
#include "strix/serve/slot_mtp_drafts.hpp"
#include "strix/session/kv.hpp"
#include "strix/session/slot_rows.hpp"
#include "strix/spec/block/block_chain.hpp"
#include "strix/spec/block/block_parallel.hpp"
#include "strix/spec/lane/draft_width.hpp"
#include "strix/spec/mtp/mtp_chain.hpp"
#include "strix/spec/selector/arm_selector.hpp"
#include "strix/spec/selector/chain_arm.hpp"
#include "strix/spec/verify/row_rule.hpp"
#include "strix/token_sampling.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <iostream>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace strix::serve {

inline constexpr std::uint32_t kDefaultMaxVerifyRows = ::strix::decode::kQ8WindowRows;
inline constexpr std::uint32_t kMaxServeSlots = 64U;

// Keep at least one full verification window beyond the live anchors.
[[nodiscard]] constexpr std::uint32_t serve_verify_rows(
    std::uint32_t slots, std::uint32_t max_verify_rows = kDefaultMaxVerifyRows) noexcept {
    return std::max(max_verify_rows, slots + max_verify_rows - 1U);
}

namespace detail {

struct UnusedMtpSlotRow {};

template <class Fwd>
struct MtpSlotRowTrait {
    using Type = UnusedMtpSlotRow;
};

template <class Fwd>
    requires requires { typename Fwd::MtpSlotRow; }
struct MtpSlotRowTrait<Fwd> {
    using Type = typename Fwd::MtpSlotRow;
};

template <class Fwd>
inline constexpr std::uint32_t kMtpRoundFeedOrZero = 0U;

template <class Fwd>
    requires requires { Fwd::kMtpRoundFeed; }
inline constexpr std::uint32_t kMtpRoundFeedOrZero<Fwd> = static_cast<std::uint32_t>(Fwd::kMtpRoundFeed);

template <class Fwd>
inline constexpr std::uint32_t kSlotWindowOrDefault = kDefaultMaxVerifyRows;

template <class Fwd>
    requires requires { Fwd::kMaxSlotWindow; }
inline constexpr std::uint32_t kSlotWindowOrDefault<Fwd> = static_cast<std::uint32_t>(Fwd::kMaxSlotWindow);

template <class Fwd>
[[nodiscard]] inline bool forward_has_dfly(const Fwd& f) noexcept {
    if constexpr (requires { { f.has_dfly() } -> std::convertible_to<bool>; }) {
        return static_cast<bool>(f.has_dfly());
    } else {
        return false;
    }
}

template <class Fwd>
[[nodiscard]] inline bool forward_has_nextn(const Fwd& f) noexcept {
    if constexpr (requires { { f.has_nextn() } -> std::convertible_to<bool>; }) {
        return static_cast<bool>(f.has_nextn());
    } else {
        return false;
    }
}

template <class Fwd>
[[nodiscard]] inline bool forward_dfly_confidence(const Fwd& f) noexcept {
    if constexpr (requires { { f.dfly_confidence() } -> std::convertible_to<bool>; }) {
        return static_cast<bool>(f.dfly_confidence());
    } else {
        return false;
    }
}

template <class Fwd>
inline constexpr bool kForwardHasMtpOps =
    requires(Fwd& f, const std::uint32_t* next, const float* hidden, float* dst, std::size_t n) {
        f.nextn_rows(next, hidden, std::uint32_t{}, std::uint32_t{}, bool{});
        { f.alloc_f32(n) } -> std::convertible_to<float*>;
        f.free_f32(dst);
        f.copy_f32_async(dst, hidden, n);
    };

// Lightweight base for CohortDrafts when Fwd has no native MTP / NextN methods (e.g. DFly-only forwards).
template <class Engine>
class NoMtpSlotDrafts {
public:
    using Rows = typename Engine::Rows;
    static constexpr bool kDraftState = false;
    struct DraftSnapshot {};
    struct Declared {
        std::uint32_t mtp_rows = 16U;
        std::span<const std::string_view> arms{};
    };
    struct Staged {
        std::uint32_t lane = 0U, row0 = 0U, rows = 0U;
    };

    NoMtpSlotDrafts(Engine&, std::uint32_t, Declared declared) : d_(declared) {}

    void set_drafting(bool enabled) noexcept { drafting_ = enabled; }
    void set_round_drafts(bool, bool = false) noexcept {}
    void set_round_verify_rows(std::uint32_t) noexcept {}
    [[nodiscard]] bool on() const noexcept { return false; }

    [[nodiscard]] Rows at(Rows rows, std::size_t) const noexcept { return rows; }
    void prompt(std::uint32_t, bool, const Rows&, std::span<const std::uint32_t>) noexcept {}
    void stage(const Rows&, std::span<const Staged>, std::span<const std::uint32_t>,
               std::span<const std::uint32_t>) noexcept {}
    void select_successors(std::span<const std::uint32_t>, std::span<const std::uint32_t>) noexcept {}
    void commit(std::span<const std::uint32_t>) noexcept {}
    void propose(std::uint32_t, std::uint32_t, std::vector<std::uint32_t>& tokens,
                 std::vector<double>& probability) noexcept {
        tokens.clear();
        probability.clear();
    }
    void propose_round(std::span<const CohortProposal>) noexcept {}
    [[nodiscard]] ::strix::spec::ChainDrafter* lane_chain_drafter(std::uint32_t, std::uint32_t) noexcept {
        return nullptr;
    }
    [[nodiscard]] std::vector<::strix::spec::ChainArm> lane_chain_arms(std::uint32_t, std::uint32_t) {
        if (!drafting_) return {};
        return ::strix::spec::bind_declared_arms(d_.arms, [](std::string_view) -> ::strix::spec::ChainDrafter* {
            return nullptr;
        });
    }
    void release(std::uint32_t) noexcept {}

private:
    Declared d_;
    bool drafting_ = true;
};

template <class Fwd, class Engine>
using CohortDraftsBase = std::conditional_t<
    kForwardHasMtpOps<Fwd>,
    SlotMtpDrafts<Engine, ::strix::spec::EngineChainDev>,
    NoMtpSlotDrafts<Engine>>;

}  // namespace detail

// ---- Native MTP engine adapter over any backend forward ------------------------------------------------------------
// Fwd supplies: config().hidden, read_ids(top, n, host), nextn_rows(next, hidden, rows, pos0, want_top[, outputs]),
// alloc_f32 / free_f32 / copy_f32_async.
template <class Fwd>
class MtpEngine {
public:
    struct Cfg {
        std::uint32_t hidden = 0;
    };
    struct Rows {
        const std::uint32_t* top = nullptr;
        const float* hidden_pre = nullptr;
        const float* hidden_post = nullptr;
    };
    using MtpOut = Rows;

    explicit MtpEngine(Fwd& f) : f_(f) { cfg_.hidden = f.config().hidden; }

    [[nodiscard]] const Cfg& config() const noexcept { return cfg_; }

    void read_top(const Rows& r, std::uint32_t n, std::uint32_t* host) {
        if constexpr (requires(Fwd& f) { f.read_ids(r.top, n, host); }) {
            f_.read_ids(r.top, n, host);
        } else {
            (void)r;
            (void)n;
            (void)host;
            throw std::logic_error("slot runtime: MtpEngine::read_top requires Fwd::read_ids");
        }
    }

    MtpOut mtp_forward(const std::uint32_t* next, const float* hidden, std::uint32_t rows,
                       std::uint32_t pos0, bool want_top) {
        if constexpr (requires(Fwd& f) { f.nextn_rows(next, hidden, rows, pos0, want_top); }) {
            const auto o = f_.nextn_rows(next, hidden, rows, pos0, want_top);
            return {o.top, o.hidden_pre, o.hidden_post};
        } else {
            (void)next;
            (void)hidden;
            (void)rows;
            (void)pos0;
            (void)want_top;
            throw std::logic_error("slot runtime: MtpEngine::mtp_forward requires Fwd::nextn_rows");
        }
    }

    // MtpKvRowsEngine optional hook: only the trailing `outputs` rows' top / hidden are read.
    MtpOut mtp_forward(const std::uint32_t* next, const float* hidden, std::uint32_t rows,
                       std::uint32_t pos0, bool want_top, std::uint32_t outputs)
        requires requires(Fwd& f) { f.nextn_rows(next, hidden, rows, pos0, want_top, outputs); } {
        const auto o = f_.nextn_rows(next, hidden, rows, pos0, want_top, outputs);
        return {o.top, o.hidden_pre, o.hidden_post};
    }

    float* alloc_f32(std::size_t n) {
        if constexpr (requires(Fwd& f) { { f.alloc_f32(n) } -> std::convertible_to<float*>; }) {
            return f_.alloc_f32(n);
        } else {
            (void)n;
            throw std::logic_error("slot runtime: MtpEngine::alloc_f32 requires Fwd::alloc_f32");
        }
    }
    void free_f32(float* p) {
        if constexpr (requires(Fwd& f) { f.free_f32(p); }) {
            f_.free_f32(p);
        } else {
            (void)p;
        }
    }
    void copy_f32_async(float* d, const float* src, std::size_t n) {
        if constexpr (requires(Fwd& f) { f.copy_f32_async(d, src, n); }) {
            f_.copy_f32_async(d, src, n);
        } else {
            (void)d;
            (void)src;
            (void)n;
            throw std::logic_error("slot runtime: MtpEngine::copy_f32_async requires Fwd::copy_f32_async");
        }
    }

private:
    Fwd& f_;
    Cfg cfg_;
};

template <class Fwd>
using MtpDrafter = ::strix::spec::MtpChain<MtpEngine<Fwd>, ::strix::spec::EngineChainDev>;

// ---- Multi-slot engine adapter for PackedSlotCohort ----------------------------------------------------------------
template <class Fwd>
class SlotEngine {
public:
    static constexpr std::uint32_t kMaxSlotWindow = detail::kSlotWindowOrDefault<Fwd>;
    static constexpr std::string_view kDefaultBlockDeclineReason =
        "parallel block drafter requires a single active slot";

    struct Cfg {
        std::uint32_t hidden = 0;
        std::uint32_t vocab = 0;
    };
    using Rows = typename MtpEngine<Fwd>::Rows;
    using MtpOut = Rows;
    using MtpSlotRow = typename detail::MtpSlotRowTrait<Fwd>::Type;
    static constexpr std::uint32_t kMtpRoundFeed = detail::kMtpRoundFeedOrZero<Fwd>;

    SlotEngine(Fwd& f, std::uint32_t prefill_cap,
               std::string_view block_decline_reason = kDefaultBlockDeclineReason)
        : f_(f),
          mtp_(f),
          prefill_cap_(prefill_cap),
          block_decline_reason_(block_decline_reason) {
        cfg_.hidden = f.config().hidden;
        cfg_.vocab = f.config().vocab;
    }

    [[nodiscard]] const Cfg& config() const noexcept { return cfg_; }
    [[nodiscard]] std::uint32_t vocab() const noexcept { return cfg_.vocab; }
    [[nodiscard]] std::uint32_t max_positions() const { return f_.max_positions(); }
    [[nodiscard]] std::uint32_t prefill_cap() const noexcept { return prefill_cap_; }
    [[nodiscard]] Fwd& forward() noexcept { return f_; }
    [[nodiscard]] const Fwd& forward() const noexcept { return f_; }
    [[nodiscard]] std::uint32_t live_slots() const noexcept { return live_; }
    [[nodiscard]] bool lone_slot(std::uint32_t slot) const { return live_ == 1U && active_.at(slot); }

    void configure_slots(std::uint32_t n) {
        f_.configure_slots(n, prefill_cap_);
        active_.assign(n, false);
        live_ = 0U;
    }

    void reset_slot(std::uint32_t slot) {
        f_.reset_slot(slot);
        if (active_.at(slot)) return;
        active_[slot] = true;
        if (++live_ == 2U && detail::forward_has_dfly(f_) && !reported_decline_) {
            const std::string_view reason = block_decline_reason_.empty()
                                                ? kDefaultBlockDeclineReason
                                                : std::string_view(block_decline_reason_);
            ::strix::profile::record_decline(
                {"dfly", "on", "off", ::strix::profile::DeclineOrigin::request,
                 ::strix::profile::decline_regime("decode", max_positions(), live_),
                 std::string(reason)},
                std::cerr);
            reported_decline_ = true;
        }
    }

    void release_slot(std::uint32_t slot) {
        if (active_.at(slot)) --live_;
        active_[slot] = false;
    }

    // `prompts` leading groups committed at once, then decode groups pending until commit_slots;
    // `picks` receives every row's greedy id (for a lone prompt piece: its last row's argmax).
    void forward_slots(std::span<const ::strix::session::SlotRows> groups,
                       std::span<const std::uint32_t> ids,
                       std::uint32_t prompts,
                       std::span<std::uint32_t> picks) {
        const auto n = static_cast<std::uint32_t>(groups.size());
        const float* hidden = f_.forward_slots(groups.data(), n, ids.data(), prompts);
        rows_ = {nullptr, hidden, hidden};
        prompt_ = (prompts == 1U && n == 1U);
        if (prompt_) {
            const auto& logits = f_.slot_prompt_logits();
            if (logits.size() != cfg_.vocab) {
                throw std::logic_error("slot runtime: prompt piece logits size mismatch");
            }
            std::fill(picks.begin(), picks.end(), 0U);
            if (!picks.empty()) {
                picks.back() = static_cast<std::uint32_t>(std::ranges::max_element(logits) - logits.begin());
            }
            return;
        }
        const auto greedy = f_.rows_greedy();
        if (greedy.size() < picks.size()) {
            throw std::logic_error("slot runtime: greedy rows shorter than picks");
        }
        std::copy_n(greedy.begin(), picks.size(), picks.begin());
    }

    [[nodiscard]] Rows slot_rows() const noexcept { return rows_; }

    void read_slot_logits(std::uint32_t row, std::span<float> out)
        requires requires(Fwd& f, float* dst) {
            f.slot_prompt_logits();
            f.rows_logits_device();
            f.read_f32(f.rows_logits_device(), std::size_t{}, dst);
        } {
        if (prompt_) {
            const auto& logits = f_.slot_prompt_logits();
            std::copy_n(logits.begin(), std::min(out.size(), logits.size()), out.begin());
            return;
        }
        f_.read_f32(f_.rows_logits_device() + std::size_t{row} * cfg_.vocab,
                    std::min<std::size_t>(out.size(), cfg_.vocab), out.data());
    }

    // Optional device-side sampling hook for PackedSlotCohort (--slots > 1).
    std::uint32_t sample_slot_row(std::uint32_t row, ::strix::TokenSampler& sampler, std::uint64_t position)
        requires requires(Fwd& f, std::span<std::uint32_t> ids) {
            f.sample_verify_rows(row, sampler, position, ids);
        } {
        if (prompt_) {
            return sampler.decide(f_.slot_prompt_logits(), position, nullptr).token;
        }
        std::uint32_t id{};
        if (!f_.sample_verify_rows(row, sampler, position, std::span(&id, 1))) {
            if constexpr (requires(SlotEngine& self, std::span<float> host) { self.read_slot_logits(row, host); }) {
                std::vector<float> host(cfg_.vocab);
                read_slot_logits(row, host);
                return sampler.decide(host, position, nullptr).token;
            }
            throw std::logic_error("slot runtime: device sampling declined without host logits fallback");
        }
        sampler.count(::strix::TokenDecision{id});
        return id;
    }

    bool sample_slot_window(std::uint32_t row, ::strix::TokenSampler& sampler, std::uint64_t first,
                            std::span<std::uint32_t> ids)
        requires requires(Fwd& f) { f.sample_verify_rows(row, sampler, first, ids); } {
        if (prompt_) return false;
        return f_.sample_verify_rows(row, sampler, first, ids);
    }

    void commit_slots(std::span<const std::uint32_t> keep) { f_.commit_slots(keep.data()); }

    void read_top(const Rows& r, std::uint32_t n, std::uint32_t* host) {
        if (r.top != nullptr) {
            if constexpr (requires(Fwd& f) { f.read_ids(r.top, n, host); }) {
                f_.read_ids(r.top, n, host);
                return;
            }
            throw std::logic_error("slot runtime: read_top requires Fwd::read_ids for device ids");
        }
        const auto greedy = f_.rows_greedy();
        if (greedy.size() < n) {
            throw std::logic_error("slot runtime: greedy rows shorter than requested top count");
        }
        std::copy_n(greedy.begin(), n, host);
    }

    [[nodiscard]] bool has_mtp() const noexcept {
        if constexpr (detail::kForwardHasMtpOps<Fwd>) {
            return detail::forward_has_nextn(f_);
        } else {
            return false;
        }
    }

    void mtp_slot_rows(const MtpSlotRow* input, std::uint32_t count, bool post)
        requires requires(Fwd& f) { f.mtp_slot_rows(std::span(input, count), post); } {
        f_.mtp_slot_rows(std::span(input, count), post);
    }

    std::uint32_t* mtp_round_feed()
        requires requires(Fwd& f) { { f.mtp_round_feed() } -> std::convertible_to<std::uint32_t*>; } {
        return f_.mtp_round_feed();
    }

    void mtp_round_read(std::uint32_t count, std::uint32_t* host)
        requires requires(Fwd& f) { f.mtp_round_read(count, host); } {
        f_.mtp_round_read(count, host);
    }

    void select_mtp_slot(std::uint32_t slot) {
        if constexpr (requires(Fwd& f) { f.bind_slot(slot); }) {
            f_.bind_slot(slot);
        }
    }

    MtpOut mtp_forward(const std::uint32_t* next, const float* hidden, std::uint32_t rows,
                       std::uint32_t pos0, bool want_top) {
        if constexpr (requires(Fwd& f) { f.nextn_rows(next, hidden, rows, pos0, want_top); }) {
            return mtp_.mtp_forward(next, hidden, rows, pos0, want_top);
        } else {
            (void)next;
            (void)hidden;
            (void)rows;
            (void)pos0;
            (void)want_top;
            throw std::logic_error("slot runtime: SlotEngine::mtp_forward requires Fwd::nextn_rows");
        }
    }

    MtpOut mtp_forward(const std::uint32_t* next, const float* hidden, std::uint32_t rows,
                       std::uint32_t pos0, bool want_top, std::uint32_t outputs)
        requires requires(MtpEngine<Fwd>& m) { m.mtp_forward(next, hidden, rows, pos0, want_top, outputs); } {
        return mtp_.mtp_forward(next, hidden, rows, pos0, want_top, outputs);
    }

    float* alloc_f32(std::size_t n) {
        if constexpr (requires(Fwd& f) { { f.alloc_f32(n) } -> std::convertible_to<float*>; }) {
            return f_.alloc_f32(n);
        } else {
            (void)n;
            throw std::logic_error("slot runtime: SlotEngine::alloc_f32 requires Fwd::alloc_f32");
        }
    }
    void free_f32(float* p) {
        if constexpr (requires(Fwd& f) { f.free_f32(p); }) {
            f_.free_f32(p);
        } else {
            (void)p;
        }
    }
    void copy_f32_async(float* d, const float* src, std::size_t n) {
        if constexpr (requires(Fwd& f) { f.copy_f32_async(d, src, n); }) {
            f_.copy_f32_async(d, src, n);
        } else {
            (void)d;
            (void)src;
            (void)n;
            throw std::logic_error("slot runtime: SlotEngine::copy_f32_async requires Fwd::copy_f32_async");
        }
    }

private:
    Fwd& f_;
    MtpEngine<Fwd> mtp_;
    std::uint32_t prefill_cap_;
    std::string block_decline_reason_;
    Cfg cfg_;
    Rows rows_{};
    bool prompt_ = false;
    std::vector<bool> active_;
    std::uint32_t live_ = 0U;
    bool reported_decline_ = false;
};

// ---- RetainingSlotEngine<Fwd>: adds per-slot state capture/restore and serialization -------------------------------
template <class Fwd>
class RetainingSlotEngine : public SlotEngine<Fwd> {
    using Base = SlotEngine<Fwd>;

public:
    RetainingSlotEngine(Fwd& f, std::uint32_t prefill_cap,
                        std::string_view block_decline_reason = Base::kDefaultBlockDeclineReason)
        : Base(f, prefill_cap, block_decline_reason), forward_ref_(f) {}

    void release_slot(std::uint32_t lane) {
        if constexpr (requires { this->forward().clear_slot_image(lane); }) {
            this->forward().clear_slot_image(lane);
        }
        Base::release_slot(lane);
    }

    [[nodiscard]] bool slot_state_includes_mtp() const noexcept {
        if constexpr (requires(const Fwd& f) { { f.slot_state_includes_mtp() } -> std::convertible_to<bool>; }) {
            return static_cast<bool>(forward_ref_.slot_state_includes_mtp());
        } else {
            return true;
        }
    }

    void read_f32(const float* device, std::size_t floats, float* host)
        requires requires(Fwd& f) { f.read_f32(device, floats, host); } {
        this->forward().read_f32(device, floats, host);
    }

    void write_f32(float* device, const float* host, std::size_t floats)
        requires requires(Fwd& f) { f.write_f32(device, host, floats); } {
        this->forward().write_f32(device, host, floats);
    }

    [[nodiscard]] ::strix::session::RankState capture_slot(std::uint32_t lane, std::uint32_t rows)
        requires requires(Fwd& f, std::vector<std::byte>& img) {
            { f.slot_state_bytes(rows) } -> std::convertible_to<std::size_t>;
            f.export_slot_state(lane, rows, img);
        } {
        auto& f = this->forward();
        auto image = std::make_shared<std::vector<std::byte>>(f.slot_state_bytes(rows));
        f.export_slot_state(lane, rows, *image);
        return {image, image->size()};
    }

    [[nodiscard]] bool restore_slot(std::uint32_t lane, const ::strix::session::RankState& state,
                                    std::uint32_t rows)
        requires requires(Fwd& f, const std::vector<std::byte>& img) {
            { f.slot_state_bytes(rows) } -> std::convertible_to<std::size_t>;
            f.import_slot_state(lane, rows, img);
        } {
        auto& f = this->forward();
        const auto* image = static_cast<const std::vector<std::byte>*>(state.owner.get());
        if (!image || image->size() != f.slot_state_bytes(rows)) return false;
        Base::reset_slot(lane);
        try {
            f.import_slot_state(lane, rows, *image);
        } catch (...) {
            Base::release_slot(lane);
            throw;
        }
        return true;
    }

    [[nodiscard]] std::string slot_state_layout() const
        requires requires(const Fwd& f) { { f.slot_state_layout() } -> std::convertible_to<std::string>; } {
        return forward_ref_.slot_state_layout();
    }

    [[nodiscard]] std::vector<std::uint8_t> encode_slot_state(const ::strix::session::RankState& state) const {
        const auto* image = static_cast<const std::vector<std::byte>*>(state.owner.get());
        if (!image) throw std::invalid_argument("slot runtime: empty slot state payload");
        std::vector<std::uint8_t> out(image->size());
        if (!out.empty()) std::memcpy(out.data(), image->data(), out.size());
        return out;
    }

    [[nodiscard]] ::strix::session::RankState decode_slot_state(std::span<const std::uint8_t> raw) const {
        auto image = std::make_shared<std::vector<std::byte>>(raw.size());
        if (!raw.empty()) std::memcpy(image->data(), raw.data(), raw.size());
        return {image, image->size()};
    }

private:
    const Fwd& forward_ref_;
};

// ---- Prompt-hidden observer interface ------------------------------------------------------------------------------
class PromptFeed {
public:
    virtual ~PromptFeed() = default;
    virtual void install(std::span<const std::uint32_t> prompt) = 0;
    virtual void finish_prompt(std::uint32_t anchor) = 0;
    virtual void defer_prompt(std::size_t) {}
};

// ---- Parallel block drafter adapters (DflyForward / DflySource) ----------------------------------------------------
template <class Fwd>
[[nodiscard]] inline ::strix::spec::BlockPolicy resolve_dfly_policy(const Fwd& f) {
    if constexpr (requires { { f.dfly_policy() } -> std::convertible_to<::strix::spec::BlockPolicy>; }) {
        return f.dfly_policy();
    } else {
        return ::strix::spec::hy4_dfly2();
    }
}

template <class Fwd>
[[nodiscard]] inline ::strix::spec::BlockPolicy dfly_policy_for(
    const Fwd& f, std::uint32_t block = 0U, std::uint32_t max_verify_rows = kDefaultMaxVerifyRows) {
    return ::strix::spec::block_chain::override_block_policy(resolve_dfly_policy(f), block, max_verify_rows);
}

template <class Fwd, bool Slotted = false>
class DflyForward final : public ::strix::spec::BlockForward {
public:
    explicit DflyForward(Fwd& f, std::uint32_t slot = 0U) : f_(f), slot_(slot) {}

    void forward(const ::strix::spec::BlockRequest& req,
                 std::vector<std::uint32_t>& proposals,
                 std::vector<float>& confidence) override {
        const auto policy = resolve_dfly_policy(f_);
        if (req.prefix != 0U && !policy.prefix_in_block) {
            throw std::logic_error("slot runtime dfly: prefix rows disallowed by policy");
        }
        const std::size_t expected_rows =
            req.k == 0U ? 0U : std::size_t{::strix::spec::rows_needed(policy, req.prefix, req.k)};
        if (req.k == 0U || req.ids.size() != expected_rows || req.ids.size() < std::size_t{1U} + req.prefix) {
            throw std::logic_error("slot runtime dfly: invalid block request row count");
        }
        proposals.resize(req.k);
        if constexpr (Slotted) {
            if constexpr (requires { f_.bind_slot(slot_); }) {
                f_.bind_slot(slot_);
            }
        }
        if (detail::forward_dfly_confidence(f_)) confidence.resize(req.k);
        float* const conf = confidence.empty() ? nullptr : confidence.data();
        if (req.prefix != 0U) {
            const auto prefix = req.ids.subspan(1U, req.prefix);
            if constexpr (requires {
                              f_.dfly_block(req.ids[0], static_cast<std::uint32_t>(req.anchor_pos), req.k,
                                            proposals.data(), conf, prefix);
                          }) {
                f_.dfly_block(req.ids[0], static_cast<std::uint32_t>(req.anchor_pos), req.k,
                              proposals.data(), conf, prefix);
            } else {
                throw std::logic_error("slot runtime dfly: forward does not accept prefix rows");
            }
        } else {
            f_.dfly_block(req.ids[0], static_cast<std::uint32_t>(req.anchor_pos), req.k, proposals.data(), conf);
        }
    }

    void accept(std::span<const std::uint32_t> emitted) override {
        if (emitted.empty()) throw std::logic_error("slot runtime dfly: accept without emitted ids");
        if constexpr (!Slotted) {
            if constexpr (requires { f_.dfly_hidden(f_.rows_hidden(), f_.position()); }) {
                f_.dfly_hidden(f_.rows_hidden() + (emitted.size() - 1U) * std::size_t{f_.config().hidden},
                               f_.position() - 1U);
            } else {
                throw std::logic_error(
                    "slot runtime dfly: non-slotted forward requires dfly_hidden/rows_hidden/position");
            }
        }
    }

private:
    Fwd& f_;
    std::uint32_t slot_;
};

template <class Fwd>
class DflySource final : public PromptFeed {
public:
    explicit DflySource(Fwd& f, std::uint32_t block = 0U,
                        std::uint32_t max_verify_rows = kDefaultMaxVerifyRows)
        : f_(f),
          policy_(dfly_policy_for(f, block, max_verify_rows)),
          fwd_(f),
          drafter_(policy_, fwd_) {}

    ~DflySource() override {
        if constexpr (requires { f_.set_prompt_hidden({}); }) {
            f_.set_prompt_hidden({});
        }
    }

    DflySource(const DflySource&) = delete;
    DflySource& operator=(const DflySource&) = delete;

    [[nodiscard]] static ::strix::spec::BlockPolicy policy(
        std::uint32_t block, std::uint32_t max_verify_rows = kDefaultMaxVerifyRows) {
        return ::strix::spec::block_chain::override_block_policy(::strix::spec::hy4_dfly2(), block, max_verify_rows);
    }

    void install(std::span<const std::uint32_t> prompt) override {
        if constexpr (requires {
                          f_.set_prompt_hidden({});
                          f_.position();
                          f_.dfly_hidden(nullptr, 0U);
                      }) {
            prepare(prompt);
            f_.set_prompt_hidden([this](const float* rows, std::uint32_t p0, std::uint32_t n) {
                feed(rows, p0, n);
            });
        } else {
            throw std::logic_error("slot runtime dfly: DflySource requires prompt-hidden forward");
        }
    }

    void prepare(std::span<const std::uint32_t> prompt) {
        if (prompt.empty()) throw std::invalid_argument("slot runtime dfly: prompt is empty");
        size_ = static_cast<std::uint32_t>(prompt.size());
        base_ = f_.position();
        fed_ = 0U;
    }

    void feed(const float* rows, std::uint32_t p0, std::uint32_t n) {
        if (p0 != base_ + fed_ || std::size_t{fed_} + n > size_) {
            throw std::logic_error("slot runtime dfly: prompt rows out of order");
        }
        if (n == 0U) return;
        fed_ += n;
        if (fed_ == size_) {
            f_.dfly_hidden(rows + std::size_t{n - 1U} * f_.config().hidden, p0 + n - 1U);
        }
    }

    void finish_prompt(std::uint32_t anchor) override {
        if constexpr (requires { f_.set_prompt_hidden({}); }) {
            f_.set_prompt_hidden({});
        }
        if (fed_ != size_) {
            throw std::logic_error("slot runtime dfly: prompt rows not all fed by prefill");
        }
        drafter_.start(anchor, std::uint64_t{base_} + size_);
    }

    [[nodiscard]] ::strix::spec::ParallelBlockDrafter& chain() noexcept { return drafter_; }
    [[nodiscard]] const ::strix::spec::BlockPolicy& active_policy() const noexcept { return policy_; }

    void price_confidence(std::span<const double> verify_ms, double draft_ms) {
        if (detail::forward_dfly_confidence(f_) && !verify_ms.empty()) {
            drafter_.bind_row_prior_curve(verify_ms, {.draft_ms = draft_ms});
        }
    }

private:
    Fwd& f_;
    ::strix::spec::BlockPolicy policy_;
    DflyForward<Fwd> fwd_;
    ::strix::spec::ParallelBlockDrafter drafter_;
    std::uint32_t size_ = 0U;
    std::uint32_t base_ = 0U;
    std::uint32_t fed_ = 0U;
};

// ---- Verify target adapter over forward_rows / commit_rows ---------------------------------------------------------
template <class Fwd>
class RowsTarget final : public ::strix::spec::VerifyTarget {
public:
    explicit RowsTarget(Fwd& f, MtpDrafter<Fwd>* chain = nullptr) : f_(f), chain_(chain) {}

    [[nodiscard]] bool supports_row_rule(bool sampled) const override { return !sampled || kScores; }

    void set_row_rule(const ::strix::spec::RowRule& rule) override {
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
            ::strix::spec::select_linear_rows(tokens.subspan(1), greedy, [&](std::uint32_t row) {
                return rule_.row_token(logits(row), first_position_ + row);
            });
        }
    }

    void verify_rows(std::span<const std::uint32_t> tokens, std::vector<std::uint32_t>& greedy,
                     bool scores, bool device_scores = false) {
        const auto t0 = std::chrono::steady_clock::now();
        if constexpr (requires { f_.forward_rows(tokens, scores, device_scores); }) {
            f_.forward_rows(tokens, scores, device_scores);
        } else {
            f_.forward_rows(tokens, scores);
        }
        verify_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        const auto g = f_.rows_greedy();
        const auto R = static_cast<std::uint32_t>(tokens.size());
        if (g.size() < R) {
            throw std::logic_error("slot runtime rows: verify greedy rows shorter than token count");
        }
        greedy.assign(g.begin(), g.begin() + R);
        if constexpr (kMtpObserve) {
            if (chain_) {
                chain_->observe_verify(typename MtpEngine<Fwd>::Rows{nullptr, nullptr, f_.rows_hidden()}, R);
            }
        }
    }

    std::span<const float> logits(std::uint32_t row) {
        if constexpr (kScores) {
            logits_.resize(f_.config().vocab);
            f_.read_f32(f_.rows_logits_device() + std::size_t{row} * logits_.size(), logits_.size(), logits_.data());
            return logits_;
        }
        throw std::logic_error("slot runtime rows: target cannot read verification logits");
    }

    void commit(std::uint32_t k) override { f_.commit_rows(k); }
    [[nodiscard]] double verify_ms() const noexcept { return verify_ms_; }

private:
    static constexpr bool kDeviceSampling =
        requires(Fwd& f, ::strix::TokenSampler& sampler, std::span<std::uint32_t> ids) {
            f.sample_verify_rows(0U, sampler, std::uint64_t{}, ids);
        };
    static constexpr bool kScores = requires(Fwd& f, float* host) {
        f.read_f32(f.rows_logits_device(), std::size_t{}, host);
        f.config().vocab;
    };
    static constexpr bool kMtpObserve = requires(Fwd& f, const std::uint32_t* next, const float* hidden) {
        f.rows_hidden();
        f.alloc_f32(std::size_t{});
        f.free_f32(static_cast<float*>(nullptr));
        f.copy_f32_async(static_cast<float*>(nullptr), hidden, std::size_t{});
        f.nextn_rows(next, hidden, std::uint32_t{}, std::uint32_t{}, bool{});
    };

    Fwd& f_;
    MtpDrafter<Fwd>* chain_;
    ::strix::spec::RowRule rule_;
    std::optional<::strix::TokenSampler> sampler_;
    std::uint64_t first_position_ = 0U;
    std::vector<float> logits_;
    double verify_ms_ = 0.0;
};

// ---- Policy-driven parallel block arm construction (zero model/device hardcodes) -----------------------------------
struct BlockArmPolicy {
    static constexpr double kV40SeedFlushMs = 8.0;
    static constexpr double kV40SeedStepMs = 0.5;
    static constexpr double kV40SurvivalWeight = 8.0;
    static constexpr double kV41SeedFlushMs = 5.0;
    static constexpr double kV41SeedStepMs = 0.05;
    static constexpr double kV41SurvivalWeight = 2.0;

    std::string name = "dfly";
    std::uint32_t max_rows = kDefaultMaxVerifyRows;
    double probe_min_tokens = 2.5;
    double probe_max_tokens_fallback = 1.5;
    bool wins_ties = true;
    bool copy = true;
    bool suffix_tail = true;
    std::uint32_t suffix_min_match = 3U;
    std::optional<double> seed_flush_ms;
    std::optional<double> seed_step_ms;
    std::optional<double> survival_weight;
    std::int64_t block_first_min_context = 0;
    std::vector<double> verify_ms;
    std::vector<double> survival{0.80, 0.80, 0.80, 0.80, 0.80, 0.80, 0.80};

    [[nodiscard]] double effective_seed_flush_ms(bool logit_correction) const noexcept {
        return seed_flush_ms.value_or(logit_correction ? kV41SeedFlushMs : kV40SeedFlushMs);
    }
    [[nodiscard]] double effective_seed_step_ms(bool logit_correction) const noexcept {
        return seed_step_ms.value_or(logit_correction ? kV41SeedStepMs : kV40SeedStepMs);
    }
    [[nodiscard]] double effective_survival_weight(bool logit_correction) const noexcept {
        return survival_weight.value_or(logit_correction ? kV41SurvivalWeight : kV40SurvivalWeight);
    }
};

[[nodiscard]] inline ::strix::spec::ChainArm make_block_arm(
    ::strix::spec::ChainDrafter& chain,
    const ::strix::spec::BlockPolicy& block_policy,
    const BlockArmPolicy& arm_policy,
    ::strix::spec::ArmSelector::Available room,
    bool with_mtp) {
    const double gate = with_mtp ? arm_policy.probe_min_tokens : 0.0;
    ::strix::spec::ChainArm arm{&chain, arm_policy.name, gate, arm_policy.wins_ties};
    arm.available = [room = std::move(room), block_policy](std::uint64_t position, std::uint32_t width) {
        const std::uint32_t draft_rows = ::strix::spec::block_chain::arm_draft_rows(block_policy, width);
        return draft_rows != 0U && room(position, draft_rows);
    };
    arm.tune = [arm_policy, block_policy](::strix::spec::BlockConfig& c) {
        const std::uint32_t max_r = std::max(1U, arm_policy.max_rows);
        c.arbiter.windows.clear();
        for (std::uint32_t w = 1U; w <= max_r; ++w) c.arbiter.windows.push_back(w);
        c.copy = arm_policy.copy;
        c.hybrid = arm_policy.copy;
        c.chain_max_k = std::max(1U, max_r - 1U);
        c.fixed_costs = !arm_policy.verify_ms.empty();
        c.suffix_tail.enabled = arm_policy.suffix_tail;
        c.suffix_tail.min_match = arm_policy.suffix_min_match;
        c = ::strix::spec::parallel_block_config(
            block_policy,
            arm_policy.effective_seed_flush_ms(block_policy.logit_correction),
            std::move(c),
            arm_policy.effective_seed_step_ms(block_policy.logit_correction));
        c.learn_chain_costs = true;
    };
    arm.seed = [arm_policy, logit_correction = block_policy.logit_correction](::strix::spec::BlockDrafter& d) {
        const std::uint32_t max_r = std::max(1U, arm_policy.max_rows);
        if (!arm_policy.verify_ms.empty()) {
            d.seed_verify_curve(std::span<const double>(arm_policy.verify_ms), max_r);
        }
        if (!arm_policy.survival.empty()) {
            d.seed_chain_survival(std::span<const double>(arm_policy.survival),
                                  arm_policy.effective_survival_weight(logit_correction));
        }
    };
    return arm;
}

[[nodiscard]] inline ::strix::spec::ChainArm make_block_lookup_fallback(
    const ::strix::spec::ChainArm& block, double probe_max_tokens = 1.5) {
    ::strix::spec::ChainArm fallback{nullptr, "lookup"};
    if (block.available) {
        fallback.available = [room = block.available](std::uint64_t position, std::uint32_t width) {
            return !room(position, width);
        };
    }
    fallback.probe_max_tokens = probe_max_tokens;
    return fallback;
}

[[nodiscard]] inline std::array<::strix::spec::ChainArm, 2> order_chain_arms(
    ::strix::spec::ChainArm primary,
    ::strix::spec::ChainArm block,
    std::uint64_t prompt_tokens,
    std::int64_t block_first_min_context = 0) {
    constexpr std::uint32_t kBlockMinRows = 2U;
    const bool block_first = block_first_min_context > 0 &&
                             prompt_tokens >= static_cast<std::uint64_t>(block_first_min_context) &&
                             (!block.available || block.available(prompt_tokens, kBlockMinRows));
    if (!block_first) return {std::move(primary), std::move(block)};
    block.probe_min_tokens = 0.0;
    return {std::move(block), std::move(primary)};
}

// ---- Multi-lane drafts adapter (SlotMtpDrafts + optional lone-lane parallel block arm) -----------------------------
template <class Fwd, class Engine = SlotEngine<Fwd>>
class CohortDrafts : public detail::CohortDraftsBase<Fwd, Engine> {
    using Base = detail::CohortDraftsBase<Fwd, Engine>;

    static constexpr bool kSupportsBlockDrafter = requires(Fwd& f, std::uint32_t lane, std::uint64_t pos,
                                                           std::uint32_t width, std::uint32_t* out, float* conf) {
        { f.has_dfly() } -> std::convertible_to<bool>;
        { f.slot_committed(lane) } -> std::convertible_to<std::uint64_t>;
        { f.dfly_room(pos, width) } -> std::convertible_to<bool>;
        f.dfly_block(std::uint32_t{}, std::uint32_t{}, width, out, conf);
    };

    struct Block {
        DflyForward<Fwd, true> forward;
        ::strix::spec::ParallelBlockDrafter chain;
        Block(Fwd& f, std::uint32_t lane, std::uint32_t max_verify_rows)
            : forward(f, lane), chain(dfly_policy_for(f, 0U, max_verify_rows), forward) {}
    };

public:
    CohortDrafts(Engine& engine, std::uint32_t lanes, typename Base::Declared declared,
                 BlockArmPolicy block_policy = {})
        : Base(engine, lanes, declared),
          engine_(engine),
          block_policy_(std::move(block_policy)),
          blocks_(lanes) {}

    void set_drafting(bool on) {
        Base::set_drafting(on);
        enabled_ = on;
    }

    void set_block_arm_policy(BlockArmPolicy policy) { block_policy_ = std::move(policy); }
    [[nodiscard]] const BlockArmPolicy& block_arm_policy() const noexcept { return block_policy_; }

    void release(std::uint32_t lane) {
        Base::release(lane);
        if (lane < blocks_.size()) blocks_[lane].reset();
    }

    bool restore_lane_state(std::uint32_t lane, const typename Base::DraftSnapshot& snap, std::uint32_t rows)
        requires Base::kDraftState {
        if (lane < blocks_.size()) blocks_[lane].reset();
        return Base::restore_lane_state(lane, snap, rows);
    }

    [[nodiscard]] std::vector<::strix::spec::ChainArm> lane_chain_arms(std::uint32_t lane, std::uint32_t anchor) {
        if constexpr (kSupportsBlockDrafter) {
            auto& f = engine_.forward();
            if (!enabled_ || !f.has_dfly()) return Base::lane_chain_arms(lane, anchor);
            auto* mtp = Base::lane_chain_drafter(lane, anchor);
            const auto position = static_cast<std::uint64_t>(f.slot_committed(lane));
            auto& state = blocks_.at(lane);
            state = std::make_unique<Block>(f, lane, block_policy_.max_rows);
            state->chain.start(anchor, position);
            auto block = make_block_arm(
                state->chain, state->chain.policy(), block_policy_,
                [this, lane](std::uint64_t p, std::uint32_t width) {
                    if (!engine_.lone_slot(lane) || ::strix::spec::ChainDraftWidthScope::live_lanes() > 1U) {
                        return false;
                    }
                    auto& forward = engine_.forward();
                    if constexpr (requires { forward.bind_slot(lane); }) {
                        forward.bind_slot(lane);
                    }
                    return static_cast<bool>(forward.dfly_room(p, width));
                },
                mtp != nullptr);
            if (!mtp) {
                return {block, make_block_lookup_fallback(block, block_policy_.probe_max_tokens_fallback)};
            }
            auto arms = order_chain_arms(
                {mtp, "mtp"}, std::move(block), position, block_policy_.block_first_min_context);
            return {std::move(arms[0]), std::move(arms[1])};
        } else {
            return Base::lane_chain_arms(lane, anchor);
        }
    }

private:
    Engine& engine_;
    BlockArmPolicy block_policy_;
    std::vector<std::unique_ptr<Block>> blocks_;
    bool enabled_ = true;
};

}  // namespace strix::serve
